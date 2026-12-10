"""Verify an interactive Darwin edit at the terminal model boundary."""

import json
import shlex
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.trace import inspect_trace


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
