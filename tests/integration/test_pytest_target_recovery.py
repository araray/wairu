"""Exercise pytest target errors through the recorded headless coding loop."""

import json
import shlex
import sys
from pathlib import Path

import pytest

from benchmarks import replacement as fixture
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("mode", ["inline", "retained", "changed-output", "corrected"])
def test_pytest_target_failure_preserves_actionable_feedback_across_restart(tmp_path, mode):
    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "test_working.py").write_text("def test_working():\n    assert 1 + 1 == 2\n")
    (workspace / "conftest.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "import pytest\n\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_collection(session):\n"
        "    time.sleep(0.08 if Path('runs').read_text().count('ran') == 1 else 0.30)\n"
    )
    (workspace / "preflight.py").write_text(
        "from pathlib import Path\n"
        "runs = Path('runs')\n"
        f"if {mode in {'retained', 'changed-output'}!r}:\n"
        f"    detail = 'b' if {mode == 'changed-output'!r} and runs.exists() else 'a'\n"
        "    print('x' * 48000 + detail + 'y' * 48000)\n"
        "with runs.open('a') as log:\n"
        "    log.write('ran\\n')\n"
    )
    missing = "absent_test_target.py"
    invocation = shlex.join((sys.executable, "-B", "preflight.py")) + " && " + shlex.join(
        (sys.executable, "-B", "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider"),
    )
    cutoff = 1 if mode == "corrected" else 2

    class TargetScript(Script):
        def answer(self, body):
            messages = body["messages"]
            feedback = [row for row in messages if row["role"] == "tool"]
            if len(feedback) == 2:
                return "The corrected target passed." if mode == "corrected" else "The verifier still failed."
            target = "test_working.py" if mode == "corrected" and feedback else missing
            return f"pytest-{len(feedback)}", "run_command", {
                "command": f"{invocation} {target}", "output_tail_lines": 30 if feedback else 50,
            }

    cut = f"""
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add_call

async def add(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == "tool.result" and body["result"]["tool_name"] == "run_command":
        if len(Path("runs").read_text().splitlines()) == {cutoff}:
            os._exit(75)

CodingReceipts.add_call = add
main()
"""
    with fixture.serve(script := TargetScript()) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        entry = Path(sys.executable).with_name("wairu")
        root = ["--config", str(tmp_path / "wairu.toml")]
        flags = ["--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
                 "--output-format", "json", "--allowed-tools", "run_command"]
        status, timed_out, _, stderr = fixture.invoke(
            sys.executable, ["-P", "-c", cut, *root, *flags, "--record-turn", "-p", "Verify the local project."],
            env, workspace, 80,
        )
        assert status == 75 and not timed_out, (status, stderr.decode(), script.failures)
        assert (workspace / "runs").read_text().splitlines() == ["ran"] * cutoff
        status, timed_out, stdout, stderr = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
        assert status == 0 and not timed_out, stderr.decode()
        [turn] = json.loads(stdout)
        resume = [*root, *flags, "--resume-turn", turn["id"]]
        status, timed_out, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 60)
        result = json.loads(stdout)
        stall = mode in {"inline", "retained"}
        assert not timed_out and status == (6 if stall else 0), (result, stderr.decode(), script.failures)
        assert result.get("tool_stop") == ("repeated_tool_failure" if stall else None)
        assert len(script.requests) == (2 if stall else 3)
        feedback = fixture.native_feedback(script.requests[1]["body"]["messages"], "pytest-0")
        assert "Pytest could not resolve the test target" in feedback[-1][1]
        assert missing in feedback[-1][1]
        if mode == "corrected":
            assert result["response"] == "The corrected target passed."
        assert (workspace / "runs").read_text().splitlines() == ["ran", "ran"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        events = journal.events(str(workspace.resolve()), "coding", turn["id"])
        commands = [row["body"]["result"]["result"] for row in events if row["kind"] == "tool.result"]
        assert [row["returncode"] for row in commands] == [4, 0 if mode == "corrected" else 4]
        if mode != "corrected":
            assert commands[0]["stdout"] != commands[1]["stdout"]
        assert not script.failures
