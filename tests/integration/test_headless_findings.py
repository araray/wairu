"""Exercise findings enforcement using the actual native provider request path."""

import asyncio
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize(("output_format", "expected", "repairs", "blank", "structured", "exit_code"), [
    ("json", 2, 0, False, False, 0), ("jsonl", 3, 0, False, False, 12),
    ("jsonl", 2, 1, False, False, 0), ("jsonl", 2, 1, True, False, 0),
    ("jsonl", 2, 1, False, True, 0),
    ("jsonl", "42", 0, False, False, 0),
], ids=["buffered", "wrong-value", "corrected", "empty-redraft", "after-schema-repair", "citation-literal"])
def test_headless_findings_publish_from_returned_source_and_replay(
    tmp_path, output_format, expected, repairs, blank, structured, exit_code,
):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = b"prior line\nanswer = 42\n"
    (workspace / "source.py").write_bytes(source)
    citation_only = isinstance(expected, str)
    check_key = "citation_literal" if citation_only else "expected_value"
    question = "Cite the value assigned to answer." if citation_only else "What line defines answer?"
    contract = {
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(source).hexdigest(), "start": 2, "end": 2}],
        "checks": [{"id": "line", "question": question, "ranges": [1], check_key: expected}],
    }
    manifest = tmp_path / "findings.json"
    response = {"findings": [{"id": "line", "claim": "The assignment is on line two.",
                              "citation": {"range": 1, "line": 2, "quote": "answer = 42"}}]}
    if not citation_only:
        response["findings"][0]["value"] = 2
    if repairs:
        contract["checks"].append({"id": "definition", "question": "What is assigned?", "ranges": [1], "literal": "answer = 42"})
        response["findings"].append({"id": "definition", "claim": "The assignment.",
                                     "value": "answer = 42", "citation": {"range": 1, "line": 2, "quote": "answer = 42"}})
    manifest.write_text(json.dumps(contract))
    schema_options = []
    if structured:
        schema = tmp_path / "schema.json"
        schema.write_text(json.dumps({"type": "object", "properties": {"findings": {"type": "array"}},
                                      "required": ["findings"], "additionalProperties": False}))
        schema_options = ["--response-schema", str(schema)]
    draft_request = 3 if structured else 2

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            assert question in body["messages"][0]["content"]
            if request == 1:
                return "numbered", "read_file_lines", {"path": "source.py", "offset": 2, "limit": 1}
            if request == 2:
                _, feedback = fixture.native_feedback(body["messages"], "numbered")
                assert json.loads(feedback[1])["lines"] == ["2|answer = 42"]
                if structured:
                    return "The assignment is on line two."
            if request == draft_request and repairs:
                return json.dumps(response).replace('"value": 2', '"value": 7')
            prompt = body["messages"][-1]["content"]
            if request == draft_request + 1:
                assert repairs and not body.get("tools")
                assert "expected_value_mismatch" in prompt and "Recompute" in prompt
                assert '"text":"answer = 42"' in prompt
                assert '"value":2' not in prompt and '"value": 2' not in prompt
                if blank:
                    return ""
            elif request > draft_request + 1:
                assert request == draft_request + 2 and blank and not body.get("tools")
                assert "findings correction returned no complete answer" in prompt
            if repairs:
                return json.dumps(response).replace('"The assignment."', '"Changed a verified finding."')
            return json.dumps(response)

    entry = ["-c", "from wairu.cli.main import main; main()"]
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await add(self, kind, *args, **body)
    if (kind == 'findings.repair_requested' if REPAIRS else kind == 'attempt.settled' and body['step'] == 1):
        os._exit(74)

CodingReceipts.add = stop
main()
""".replace("REPAIRS", str(repairs))
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('[providers.deepseek]', '[providers.openrouter]')
                          .replace('default_provider="deepseek"', 'default_provider="openrouter"'))
        common = [*flags[:2], "--model", f"openrouter:{fixture.MODEL}", "--allowed-tools", "read_file_lines",
                  "--max-tool-rounds", "1",
                  "--output-format", output_format]
        repair_options = [] if repairs else ["--findings-repairs", "0"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *common, "--require-findings", str(manifest),
                             *repair_options, *schema_options, "-p", "Audit the source."],
            env, workspace, 40,
        )
        assert code == 74 and not expired and not script.failures, (output, error, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        resume = ["--resume-turn", stream["id"]]
        assert len(script.requests) == draft_request
        if output_format == "json":
            from wairu.sessions.coding_receipts import CodingReceipts
            from wairu.sessions.tool_outcomes import TOOL_SYNTHESIS_EMPTY
            from wairu.sessions.turn_findings import read_required_turn_findings

            turn = CodingReceipts(journal, str(workspace), stream["id"])
            turn.load()
            tail = turn.tail
            payload = {"response": json.dumps(response), "tool_stop": TOOL_SYNTHESIS_EMPTY,
                       "findings_repair_attempts": 0}
            payload["required_findings"] = read_required_turn_findings(turn, payload)
            with pytest.raises(ValueError, match="differs from the tool failure receipt"):
                asyncio.run(turn.add("turn.closed", "", **payload))
            turn.load()
            assert turn.tail == tail and turn.closed is None
        contract["checks"][0][check_key] = "99" if citation_only else 99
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
                assert result["replayed"] is replayed
                assert result["status"] == ("required_findings_missing" if exit_code else "ok")
                result = result["result"]
            assert json.loads(result["response"]) == response
            assert result["findings_repair_attempts"] == repairs
            if structured:
                assert result["response_validation"]["repair_attempts"] == 1
            verdict = result["required_findings"]
            assert verdict["observed_lines"] == 1
            assert verdict["status"] == ("verified" if not exit_code else "incomplete")
            assert verdict["issue_counts"] == ({"expected_value_mismatch": 1} if exit_code else {})
            if citation_only:
                [checked] = verdict["report"]["findings"]
                assert checked["value"] == "42"
                assert checked["literal_extraction"] == {"line_byte_offset": 9, "line_byte_end": 11}
            verdicts.append(verdict)
        assert not script.failures and len(script.requests) == draft_request + repairs + blank and verdicts[0] == verdicts[1]
        if output_format == "json":
            turn.load()
            tail = turn.tail
            asyncio.run(turn.add("turn.closed", "", **turn.closed))
            assert turn.tail == tail


def test_headless_findings_recover_a_citation_across_observed_pages(tmp_path):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    path = checkout / "settings.txt"
    literal = "enabled=true"
    line = f"café; mode=x; {literal}; retained"
    source = f"{line}\n".encode()
    path.write_bytes(source)
    revision = "sha256:" + sha256(source).hexdigest()
    manifest = tmp_path / "findings.json"
    checks = [{"id": "enabled", "question": "What is the exact enable setting?", "ranges": [1], "literal": literal}]
    contract = {"ranges": [{"path": path.name, "revision": revision, "start": 1, "end": 1}], "checks": checks}
    manifest.write_text(json.dumps(contract))
    response = {"findings": [{"id": "enabled", "claim": "Enabled is true.", "value": literal,
                              "citation": {"range": 1, "line": 1, "quote": literal,
                                           "byte_offset": len(line[:line.index(literal)].encode())}}]}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            if step == 1:
                return "prefix", "read_file_lines", {"path": path.name, "limit": 1, "max_chars": 22}
            if step == 2:
                _, feedback = fixture.native_feedback(body["messages"], "prefix")
                page = json.loads(feedback[1])
                assert page["lines"] == ["1|" + line[:20]] and page["revision"] == revision
                [cue] = [line for message in body["messages"] if message["role"] == "user"
                         for line in message["content"].splitlines()
                         if line.startswith("The numbered source page stopped mid-line.")]
                arguments = json.loads(cue.split("continuation arguments: ", 1)[1])
                assert arguments == {**page["next_read"], "path": path.name}
                return "suffix", "read_file_lines", arguments
            assert step == 3
            _, feedback = fixture.native_feedback(body["messages"], "suffix")
            page = json.loads(feedback[1])
            assert page["lines"] == ["1|" + line[20:]] and not page.get("next_read")
            assert all("The numbered source page stopped mid-line." not in message.get("content", "")
                       for message in body["messages"] if message["role"] == "user")
            [joined] = [json.loads(item) for message in body["messages"] if message["role"] == "user"
                        and "Joined numbered source excerpts" in message["content"]
                        for item in message["content"].splitlines() if item.startswith('{"range"')]
            assert joined == {"range": 1, "line": 1, "text": line, "complete_line": True}
            return json.dumps(response)

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await add(self, kind, *args, **body)
    if kind == "tool.result" and body["step"] == 0 and os.environ.get("WAIRU_TEST_CUT_FRAGMENT"):
        os._exit(73)
    if kind == "tool.result" and body["step"] == 1 and os.environ.get("WAIRU_TEST_CUT_SUFFIX"):
        os._exit(75)
    if kind == "attempt.settled" and body["step"] == 2:
        os._exit(74)
CodingReceipts.add = stop
main()
"""
    entry = Path(sys.executable).with_name("wairu")
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('[providers.deepseek]', '[providers.openrouter]')
                          .replace('default_provider="deepseek"', 'default_provider="openrouter"'))
        common = [*flags[:2], "--model", f"openrouter:{fixture.MODEL}", "--allowed-tools", "read_file_lines",
                  "--max-tool-rounds", "2", "--findings-repairs", "0", "--output-format", "json"]
        launch = [*common, "--require-findings", str(manifest), "-p", "Audit the recorded source."]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *launch], {**env, "WAIRU_TEST_CUT_FRAGMENT": "1"}, checkout, 45,
        )
        assert code == 73 and not expired and not script.failures and len(script.requests) == 1, (output, error)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(checkout), "coding")
        resumed = [*common, "--resume-turn", stream["id"]]
        with config.open("a") as file:
            file.write("numbered_read_guidance=false\nheadless_findings_synthesis_excerpt_bytes=0\n")
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *resumed], {**env, "WAIRU_TEST_CUT_SUFFIX": "1"}, checkout, 45,
        )
        assert code == 75 and not expired and not script.failures and len(script.requests) == 2, (output, error)
        code, expired, output, error = fixture.invoke(sys.executable, ["-c", crash, *resumed], env, checkout, 45)
        assert code == 74 and not expired and not script.failures, (output, error, script.failures)
        assert len(script.requests) == 3
        path.write_text("unrelated live content\n")
        manifest.write_text(json.dumps({**contract, "join_numbered_fragments": False}))
        code, expired, output, error = fixture.invoke(entry, [*resumed, "--require-findings", str(manifest)],
                                                      env, checkout, 45)
        assert code == 1 and not expired and b"originally recorded findings manifest" in output + error
        for _ in range(2):
            code, expired, output, error = fixture.invoke(entry, resumed, env, checkout, 45)
            assert code == 0 and not expired, (output, error)
            result = json.loads(output)
            verified = result["required_findings"]
            assert verified["verified"] == verified["observed_lines"] == 1
            [finding] = verified["report"]["findings"]
            assert len(finding["read_receipts"]) == 2
            assert finding["line_byte_offset"] == response["findings"][0]["citation"]["byte_offset"]
        assert len(script.requests) == 3 and not script.failures

    inspect = [*flags[:2], "turn", "verify-findings", stream["id"], str(manifest), "--json"]
    for settings, expected_code in (({"join_numbered_fragments": True}, 0), ({"join_numbered_fragments": False}, 1)):
        manifest.write_text(json.dumps({**contract, **settings}))
        code, expired, output, error = fixture.invoke(entry, inspect, env, checkout, 45)
        assert code == expected_code and not expired, (output, error)
        verdict = json.loads(output)
        assert verdict["verified"] == verdict["observed_lines"] == int(expected_code == 0)
