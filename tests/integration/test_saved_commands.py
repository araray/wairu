"""Recover approved shell evidence through the installed AVUI and native tool loop."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize(("scope", "reopen", "foreground"), [
    pytest.param("interactive", False, False, id="ordinary-compaction"),
    pytest.param("interactive", True, False, id="interactive"),
    pytest.param("headless", True, False, id="headless"),
    pytest.param("interactive", True, True, id="foreground"),
])
def test_reuse_build_command_after_restart(tmp_path, monkeypatch, scope, reopen, foreground):
    if scope == "interactive":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file() or shutil.which("g++") is None:
        pytest.skip("Requires installed Wairu NEXT and a C++ compiler")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "engine.cpp"
    original = '#include <iostream>\nint main() { std::cout << "revision one\\n"; }\n'
    source.write_text(original)
    (workspace / "checkpoint.txt").write_text("Review the recorded build command.\n")
    build = "g++ -std=c++20 engine.cpp -o engine && sh finish-build.sh"
    (workspace / "finish-build.sh").write_text(
        '#!/bin/sh\nset -e\necho built >> builds.txt\n./engine\n'
        'python3 -B -c \'print("Build transcript. " * 800)\'\n',
    )
    expected = "revision one\n" if reopen else "revision two\n"
    build_count = 1 if reopen else 2
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nimport subprocess\n'
        f'assert subprocess.check_output(["./engine"], text=True) == {expected!r}\n'
        f'assert Path("builds.txt").read_text().splitlines() == ["built"] * {build_count}\n'
        'with Path("verifier-runs.txt").open("a") as record: record.write("verified\\n")\n'
        'print("Independent build check passed.")\n',
    )
    verifier = "python3 -B verify.py"
    task = "Build the engine. Recover the recorded build command after compaction, then verify."
    crash = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
record = CodingReceipts.add
async def stop_after_publishing(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == CUT_EVENT:
        os._exit(76)

CodingReceipts.add = stop_after_publishing
next_main()
""".replace("CUT_EVENT", repr(f"context.{scope}_compacted"))

    class Script(fixture.CodingScript):
        ref = None

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            try:
                return self._answer(messages, body)
            except AssertionError as error:
                raise ValueError(str(error)) from error

        def _answer(self, messages, body):
            tools = {tool["function"]["name"] for tool in body.get("tools") or []}
            step = len(self.checks)
            self.checks.append(step)
            def feedback(call):
                return fixture.native_feedback(messages, call)[-1][1]

            if step == 0:
                assert ("read_saved_command" in tools) is reopen
                return "first-build", "run_command", {"command": build}
            if step == 1:
                assert "revision one" in feedback("first-build")
                return "next-read", "read_file_lines", {"path": "checkpoint.txt", "limit": 1}
            if step == 2:
                assert not fixture.native_feedback(messages, "first-build")
                [handoff] = [m["content"] for m in messages if m["role"] == "assistant"
                             and (m.get("content") or "").startswith("Handoff from settled")]
                assert build not in handoff
                assert "Review the recorded build command." in feedback("next-read")
                [quote] = [row for line in handoff.splitlines() if line.startswith("{")
                           and (row := json.loads(line)).get("result_for") == "first-build"]
                if reopen:
                    self.ref = quote["saved_command"]
                    return "saved-build", "read_saved_command", {"ref": self.ref}
                assert "saved_command" not in quote
                return "repeat-build", "run_command", {"command": build}
            if step == 3:
                if reopen:
                    page = json.loads(feedback("saved-build"))
                    assert page["data"] == build and page["cwd"] == str(workspace)
                    assert page["exit_code"] == 0 and page["timed_out"] is False
                    assert (workspace / "builds.txt").read_text() == "built\n"
                    return "saved-result", "read_saved_command", {"ref": self.ref, "part": "feedback", "limit": 160}
                assert "revision two" in feedback("repeat-build")
                return "exact-verifier", "run_command", {"command": verifier}
            if step == 4 and reopen:
                page = json.loads(feedback("saved-result"))
                assert "revision one" in page["data"] and "revision two" not in page["data"]
                return "exact-verifier", "run_command", {"command": verifier}
            assert "Independent build check passed." in feedback("exact-verifier")
            return fixture.FINAL

    script = Script("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = Path(flags[1])
        settings = (f'\n[wairu.compaction]\n{scope}_threshold_bytes=5500\nkeep_recent=2\n'
                    f'{scope}_reopen_shell_commands={str(reopen).lower()}\n')
        if foreground:
            settings += '\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n'
        profile.write_text(profile.read_text() + settings)
        traces = tmp_path / "traces"
        traces.mkdir()
        limits = ["--max-tool-rounds", "7", "--require-check", verifier, "--reserve-check-round"]
        if scope == "interactive":
            command = [*flags[:2], "run", "--engine", "lite", "--tui-backend", "avui",
                       "--trace-dir", str(traces), "--trace-context"]
            launch = [*command, "--session", "owner", "--provider", "deepseek", "--model", fixture.MODEL, *limits]
            with Peer([sys.executable, "-B", "-c", crash, *launch], env, workspace, 65, tmp_path / "first.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(task.encode() + b"\r")
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                assert peer.process.wait(timeout=35) == 76, script.failures
        else:
            command = [*flags[:2], "--engine", "lite", "--output-format", "json",
                       "--allowed-tools", "run_command,read_file_lines,read_saved_command"]
            launch = [*command, "--trace-file", str(traces / "first.jsonl"), "--record-turn", "-p", task, *limits]
            code, expired, _, stderr = fixture.invoke(sys.executable, ["-B", "-c", crash, *launch], env, workspace, 40)
            assert code == 76 and not expired, (stderr, script.failures)
        assert script.checks == [0, 1]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"], parent=stream["parent"])
        turn.load()
        cut = turn.rolling_cut
        assert cut["step"] == 2 and cut["after_bytes"] < cut["before_bytes"]
        assert len(cut.get("saved_commands", ())) == int(reopen)
        assert bool(turn.effects[turn.call_key(0, "first-build")]["proof"].get("foreground_job")) is foreground
        source.write_text(original.replace("revision one", "revision two"))

        if scope == "interactive":
            with Peer([str(entry), *command, "--resume-turn", turn.id], env, workspace, 70, tmp_path / "resumed.log") as peer:
                if not reopen:
                    peer.terminal(b"/allow 2")
                    peer.send(b"/allow 2\r")
                approval = b"/allow 2" if reopen else b"/allow 3"
                peer.terminal(approval)
                peer.send(approval + b"\r")
                peer.terminal(b"Required shell check passed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0, script.failures
        else:
            resume = [*command, "--trace-file", str(traces / "resumed.jsonl"), "--resume-turn", turn.id]
            code, expired, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 50)
            assert code == 0 and not expired, (stderr, stdout, script.failures)

    turn.load()
    assert turn.closed["required_check"]["status"] == "passed"
    assert len(script.checks) == (6 if reopen else 5) and not script.failures
    assert (workspace / "builds.txt").read_text().splitlines() == ["built"] * build_count
    assert (workspace / "verifier-runs.txt").read_text() == "verified\n"
    assert sum(item["result"]["tool_name"] == "run_command" for item in turn.results.values()) == build_count + 1
    assert all(build not in path.read_text() for path in traces.glob("*.jsonl"))
