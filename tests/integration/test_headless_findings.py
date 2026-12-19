"""Exercise findings enforcement using the actual native provider request path."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize(("output_format", "expected", "exit_code"), [("json", 2, 0), ("jsonl", 3, 12)])
def test_headless_findings_publish_from_returned_source_and_replay(tmp_path, output_format, expected, exit_code):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = b"prior line\nanswer = 42\n"
    (workspace / "source.py").write_bytes(source)
    contract = {
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(source).hexdigest(), "start": 2, "end": 2}],
        "checks": [{"id": "line", "question": "What line defines answer?", "ranges": [1], "expected_value": expected}],
    }
    manifest = tmp_path / "findings.json"
    manifest.write_text(json.dumps(contract))
    response = {"findings": [{"id": "line", "claim": "The assignment is on line two.",
                              "value": 2, "citation": {"range": 1, "line": 2, "quote": "answer = 42"}}]}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert "What line defines answer?" in body["messages"][0]["content"]
            if len(self.requests) == 1:
                return "numbered", "read_file_lines", {"path": "source.py", "offset": 2, "limit": 1}
            assert len(self.requests) == 2
            _, feedback = fixture.native_feedback(body["messages"], "numbered")
            assert json.loads(feedback[1])["lines"] == ["2|answer = 42"]
            return json.dumps(response)

    entry = ["-c", "from wairu.cli.main import main; main()"]
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await add(self, kind, *args, **body)
    if kind == 'attempt.settled' and body['step'] == 1:
        os._exit(74)

CodingReceipts.add = stop
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('[providers.deepseek]', '[providers.openrouter]')
                          .replace('default_provider="deepseek"', 'default_provider="openrouter"'))
        common = [*flags[:2], "--model", f"openrouter:{fixture.MODEL}", "--allowed-tools", "read_file_lines",
                  "--output-format", output_format]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *common, "--require-findings", str(manifest), "-p", "Audit the source."],
            env, workspace, 40,
        )
        assert code == 74 and not expired and not script.failures, (output, error, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        resume = ["--resume-turn", stream["id"]]
        contract["checks"][0]["expected_value"] = 99
        manifest.write_text(json.dumps(contract))
        code, expired, output, error = fixture.invoke(
            sys.executable, [*entry, *common, *resume, "--require-findings", str(manifest)], env, workspace, 40,
        )
        assert code == 1 and not expired and b"originally recorded findings manifest" in output + error
        manifest.unlink()
        verdicts = []
        for replayed in (False, True):
            code, expired, output, error = fixture.invoke(sys.executable, [*entry, *common, *resume], env, workspace, 40)
            assert code == exit_code and not expired, (output, error)
            result = json.loads(output.splitlines()[-1])
            if output_format == "jsonl":
                assert result["replayed"] is replayed and result["status"] == "required_findings_missing"
                result = result["result"]
            assert json.loads(result["response"]) == response
            verdict = result["required_findings"]
            assert verdict["observed_lines"] == 1
            assert verdict["status"] == ("verified" if not exit_code else "incomplete")
            assert verdict["issue_counts"] == ({"expected_value_mismatch": 1} if exit_code else {})
            verdicts.append(verdict)
        assert len(script.requests) == 2 and verdicts[0] == verdicts[1]
