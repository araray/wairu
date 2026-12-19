"""Start a new headless repair from a settled verifier and its archived output."""

import json
import os
import shlex
import sys
from pathlib import Path
from threading import Lock

from wairu.sessions.journal import SessionJournal


def test_headless_repair_reuses_verified_output_scope_and_route(tmp_path):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("old\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'print("diagnostic before the recorded tail")\n'
        'print("secret=example-token-for-redaction")\n'
        'print("last verifier line")\n'
        'raise SystemExit(0 if Path("answer.txt").read_text() == "new\\n" else 3)\n'
    )
    command = f"{shlex.quote(sys.executable)} verify.py"
    verify = {"command": command, "output_tail_lines": 1}
    tools = "patch_file,read_file_lines,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return "read", "read_file_lines", {"path": "answer.txt"}
            if request == 4:
                text = json.dumps(body["messages"])
                assert "diagnostic before the recorded tail" in text
                assert "example-token-for-redaction" not in text
                return "patch", "patch_file", {"path": "answer.txt", "old_string": "old", "new_string": "new"}
            if request in (2, 5):
                return f"check-{request}", "run_command", verify
            assert request in (3, 6)
            return "The verifier passed." if request == 6 else "The verifier failed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def run(args, expected):
            code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 60)
            assert code == expected and not expired and not script.failures, (stdout, stderr, script.failures)
            return stdout, stderr

        output, _ = run(["-p", "Make the verifier pass.", "--model", f"deepseek:{fixture.MODEL}", "--record-turn",
                         "--output-format", "json", "--allowed-tools", tools, "--tool-scope", tools,
                         "--require-check", command, "--check-tail-lines", "1", "--reserve-check-round",
                         "--max-tool-rounds", "2"], 9)
        original = json.loads(output)["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        before = list(journal.replay(str(workspace), "coding", original))
        plan, _ = run(["turn", "repair", original, "--plan"], 0)
        plan = json.loads(plan)
        assert plan["source"]["turn_id"] == original and plan["check"]["command"] == command
        assert "diagnostic before the recorded tail" in plan["prompt"] and "example-token-for-redaction" not in plan["prompt"]
        compact, _ = run(["turn", "repair", original, "--plan", "--diagnostic-bytes", "0"], 0)
        assert "diagnostic before the recorded tail" not in json.loads(compact)["prompt"]
        assert len(script.requests) == 3 and (workspace / "answer.txt").read_text() == "old\n"
        hint, _ = run(["turn", "recovery", original], 0)
        assert f"turn repair {original} --plan" in hint.decode()

        with fixture.serve(other := Script()) as changed_endpoint:
            config = profile.read_text()
            profile.write_text(config.replace(endpoint, changed_endpoint))
            _, error = run(["turn", "repair", original, "--max-tool-rounds", "4"], 1)
            assert b"saved provider configuration changed" in error and not other.requests
            profile.write_text(config)

        output, _ = run(["turn", "repair", original, "--max-tool-rounds", "4", "--output-format", "jsonl"], 0)
        frames = [json.loads(line) for line in output.splitlines()]
        opened = next(row for row in frames if row["type"] == "turn.opened")
        assert opened["repair_source"] == plan["source"]
        assert opened["turn_id"] != original
        assert (workspace / "answer.txt").read_text() == "new\n"
        assert frames[-1]["result"]["required_check"]["status"] == "passed"
        assert list(journal.replay(str(workspace), "coding", original)) == before
        output, _ = run(["--resume-turn", opened["turn_id"], "--output-format", "json"], 0)
        assert json.loads(output)["required_check"]["status"] == "passed" and len(script.requests) == 6
