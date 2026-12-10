"""Verify an interactive Darwin edit at the terminal model boundary."""

import json
import re
import shlex
import sys
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.trace import inspect_trace


@pytest.mark.parametrize("mode", ["enabled", "disabled", "iteration_limit"])
def test_avui_progress_stall_after_an_approved_edit(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger = tmp_path / "checks"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "assert Path('candidate.txt').read_text() == 'AFTER\\n'\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('verified', file=log)\n"
    )
    command = f"{shlex.quote(sys.executable)} -B ../verify.py"
    trace_dir = tmp_path / "captures"
    observed = []
    provider = Script()

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Repair the fixture.\n2. Report the result."
        if "progress_stall_finalized" in messages:
            observed.append("finalize")
            assert "AFTER" in messages
            assert all(tool["function"]["name"] in {"finish", "final_answer"} for tool in body.get("tools", []))
            return "The saved patch restored the fixture."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.0"
        if not observed:
            observed.append("patch")
            return "patch", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        observed.append("read")
        return "read", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + f"""
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[agents.circuit_breaker]
progress_stall_threshold = 1
max_iterations = {1 if mode == "iteration_limit" else 10}
[wairu.darwin]
repl_max_iterations = 6
repl_synthesis_on_progress_stall = {str(mode != "disabled").lower()}
""")
        args = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--trace-dir", str(trace_dir),
                "--session", "stall-fixture", "--tui-backend", "avui", "--require-check", command]
        with Peer(args, env, workspace, 50, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Repair and verify the fixture.\r")
            peer.terminal(b"/allow 1")
            assert target.read_text() == "BEFORE\n" and not ledger.exists()
            peer.send(b"/allow 1\r")
            marker = peer.terminal(b"/allow 2", b"Darwin stopped")
            assert target.read_text() == "AFTER\n" and not ledger.exists()
            if mode == "enabled":
                assert marker == b"/allow 2"
                attempts = len(provider.requests)
                peer.send(b"/allow 2\r")
                peer.terminal(b"Required shell check passed")
                peer.terminal(b"The saved patch restored the fixture.")
                assert len(provider.requests) == attempts
            else:
                assert marker == b"Darwin stopped"
                peer.terminal(b"Progress stalled" if mode == "disabled" else b"Iteration limit reached")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not provider.failures
    [capture] = trace_dir.glob("darwin-*.jsonl")
    report = inspect_trace(capture)
    terminal = report["darwin_timeline"]["updates"][-1]
    if mode == "enabled":
        assert observed == ["patch", "read", "read", "finalize"]
        assert terminal["reason"] == "progress_stall_finalized"
        assert report["exit_code"] == 0 and ledger.read_text().splitlines() == ["verified"]
        check = next(call for call in report["tool_calls"] if call["tool"] == "run_command")
        assert terminal["calls"] == [check["call"]] and check["last_observation"] == "effect.succeeded"
    else:
        assert observed == (["patch", "read", "read"] if mode == "disabled" else ["patch"])
        assert terminal["reason"] == "circuit_breaker"
        assert terminal["breaker_reason"] == ("progress_stall" if mode == "disabled" else "max_iterations")
        assert report["exit_code"] == 1 and not ledger.exists()


@pytest.mark.parametrize(("case", "backend"), [
    ("passed", "avui"), ("passed", "classic"), ("failed", "avui"), ("denied", "avui"), ("unavailable", "avui"),
])
def test_installed_interactive_darwin_verifies_its_final_edit(tmp_path, monkeypatch, case, backend):
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    verifier = tmp_path / "verify.py"
    ledger = tmp_path / "checks"
    verifier.write_text(
        "from pathlib import Path\n"
        "candidate = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(candidate, file=log)\n"
        "assert candidate == 'AFTER'\n"
        f"raise SystemExit({7 if case == 'failed' else 0})\n"
    )
    command = f"{shlex.quote(sys.executable)} -B ../verify.py"
    traces = tmp_path / "captures"
    traces.mkdir()
    provider = Script()
    decisions = 0
    answer_text = "The candidate edit is ready."

    def answer(body):
        nonlocal decisions
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert "Leave this exact command for the host" in messages
            return "1. Edit the fixture.\n2. Report the result."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if body.get("tools"):
            decisions += 1
            if decisions == 1:
                return "premature-verifier", "run_command", {"command": command, "output_tail_lines": 1}
            if decisions == 2:
                return "final-iteration-edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return f"Final Answer: {answer_text}"

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + """
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[wairu.darwin]
repl_max_iterations = 2
""" + ('\n[wairu.plugins.shell]\npipefail = "invalid"\n' if case == "unavailable" else ""))
        args = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--trace-dir", str(traces),
                "--session", "same-turn-check"]
        if backend == "avui":
            args.extend(["--tui-backend", "avui", "--require-check", command, "--check-tail-lines", "1"])
        else:
            args.append("--no-tui")
        with Peer(args, env, workspace, 50, tmp_path / "terminal.log") as peer:
            if backend == "classic":
                peer.terminal(b"wairu [same-turn-check]>")
                peer.send(f"/verify {command}\r".encode())
                peer.terminal(b"Required shell check for new turns")
                peer.terminal(b"wairu [same-turn-check]>")
            else:
                peer.terminal(b"Enter sends")
            peer.send(b"Edit and verify the fixture in this turn.\r")
            if case == "unavailable":
                peer.terminal(b"required check needs the local native shell")
            else:
                peer.terminal(b"/allow 1" if backend == "avui" else b"Approve patch_file?")
                assert target.read_text() == "BEFORE\n" and not ledger.exists()
                peer.send(b"/allow 1\r" if backend == "avui" else b"y\r")
                peer.terminal(b"/allow 2" if backend == "avui" else b"Approve run_command?")
                assert target.read_text() == "AFTER\n" and not ledger.exists()
                attempts_before_check = len(provider.requests)
                peer.send(b"/deny 2\r" if case == "denied" else b"/allow 2\r" if backend == "avui" else b"y\r")
                verdict = {"passed": "passed (exit 0)", "failed": "failed (exit 7)", "denied": "denied"}[case]
                peer.terminal(b"Required shell check passed" if backend == "classic" else f"Required shell check {verdict}.".encode())
                peer.terminal(answer_text.encode())
                assert len(provider.requests) == attempts_before_check
                if backend == "classic":
                    peer.terminal(b"wairu [same-turn-check]>")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not provider.failures
    if case == "unavailable":
        assert not provider.requests and not ledger.exists()
        return
    assert (ledger.read_text().splitlines() if ledger.exists() else []) == ([] if case == "denied" else ["AFTER"])
    [capture] = traces.glob("darwin-*.jsonl")
    report = inspect_trace(capture)
    assert report["closed"] and report["exit_code"] == (0 if case == "passed" else 9)
    [early, final] = [call for call in report["tool_calls"] if call["tool"] == "run_command"]
    assert early["approval_wait_ns"] is None and early["last_observation"] == "call.denied"
    assert final["approval_wait_ns"] is not None
    timeline = report["darwin_timeline"]
    assert timeline["updates"][-1]["calls"] == [final["call"]] and timeline["unassigned_activity"] == 0


@pytest.mark.parametrize("boundary", ["approval", "admitted", "settled"])
def test_avui_recovers_the_saved_darwin_verifier(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from tests.integration.test_recorded_darwin import hold_after_shell_exit, profile_for

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger = tmp_path / "checks"
    barrier = tmp_path / "native-exit"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "candidate = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(candidate, file=log)\n"
        "assert candidate == 'AFTER'\n"
        + ("import time\ntime.sleep(20)\n" if boundary == "admitted" else "")
    )
    command = f"{shlex.quote(sys.executable)} -B ../verify.py"
    answer_text = "The fixture has been repaired."
    provider = Script()

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Repair the candidate.\n2. Report the result."
        if target.read_text() == "BEFORE\n":
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return f"Final Answer: {answer_text}"

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_verifier = true\nrepl_max_iterations = 3\n")
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "recover-verifier",
                   "--tui-backend", "avui"]
        launch = hold_after_shell_exit(barrier) if boundary == "settled" else [str(entry)]
        with Peer([*launch, *options, "--require-check", command], env, workspace, 55, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Repair the candidate and verify it.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            assert target.read_text() == "AFTER\n" and not ledger.exists()
            if boundary != "approval":
                peer.send(b"/allow 2\r")
                ready = barrier if boundary == "settled" else ledger
                while not ready.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert ready.is_file()
            peer.kill()
        attempts = len(provider.requests)

        if boundary == "settled":
            # Disable the original provider. Reading an exit receipt is offline.
            profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        with Peer([str(entry), *options], env, workspace, 45, tmp_path / "recovered.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            marker = {"approval": b"Ready for shell approval", "admitted": b"Outcome unknown",
                      "settled": b"view the saved answer"}[boundary]
            peer.terminal(marker)
            if boundary == "admitted":
                cursor_marker = re.compile(rb"/recovery abandon ([a-f0-9]{8}/[0-9]+)")
                while not (match := cursor_marker.search((tmp_path / "recovered.log").read_bytes())):
                    peer.read("the abandon cursor")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The verifier outcome is unknown")
                peer.send(b"/recovery abandon " + match[1] + b"\r")
                peer.terminal(b"Verifier abandoned")
            else:
                peer.send(b"/resume-turn\r")
                if boundary == "approval":
                    peer.terminal(b"/allow 1")
                    assert not ledger.exists()
                    peer.send(b"/allow 1\r")
                peer.terminal(b"Required shell check passed")
                peer.terminal(answer_text.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert target.read_text() == "AFTER\n"
    assert ledger.read_text().splitlines() == ["AFTER"]
    assert len(provider.requests) == attempts and not provider.failures
