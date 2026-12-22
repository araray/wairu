"""Verify an interactive Darwin edit at the terminal model boundary."""

import asyncio
import json
import os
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
            assert "parallel_tool_calls" not in body
            return "1. Edit the fixture.\n2. Report the result."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if body.get("tools"):
            assert body["parallel_tool_calls"] is False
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


@pytest.mark.parametrize("drift", [False, True], ids=["without-edits", "changed-edit"])
def test_recorded_avui_adopts_the_supervised_darwin_verifier_after_exit(tmp_path, monkeypatch, drift):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from tests.integration.test_recorded_darwin import hold_verifier_job_checkpoint, invoke, profile_for

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    if drift:
        target.write_text("BEFORE\n")
    ledger, barrier = tmp_path / "verification", tmp_path / "checkpoint"
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as out: print('verified', file=out)\n"
        "print('Original verifier output')\n"
        + ("assert Path('candidate.txt').read_text() == 'AFTER\\n'\n" if drift else "")
    )
    provider = Script()
    edited = False

    def answer(body):
        nonlocal edited
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Edit the fixture.\n2. Answer." if drift else "1. Answer the fixture."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 1.0"
        if drift and body.get("tools") and not edited:
            edited = True
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return "Final Answer: The recovered terminal answer."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_max_iterations = 3\n")
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "recover-job", "--tui-backend", "avui"]
        command = shlex.join([sys.executable, "-B", "verify.py"])
        launcher = hold_verifier_job_checkpoint(barrier)
        launcher[1] = "-B"
        with Peer([*launcher, *options, "--require-check", command],
                  env, workspace, 55, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Answer the fixture and run its check.\r")
            number = 1
            if drift:
                peer.terminal(b"/allow 1")
                assert target.read_text() == "BEFORE\n"
                peer.send(b"/allow 1\r")
                number += 1
            peer.terminal(f"/allow {number}".encode())
            assert not ledger.exists()
            peer.send(f"/allow {number}\r".encode())
            while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.05)
            assert barrier.is_file()
            peer.kill()
        attempts = len(provider.requests)
        [saved] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        turn = saved["id"]
        endpoint = tmp_path / "host.sock"
        mixed = ["--conversation", "--include-darwin"] if drift else []
        with local_host(workspace, env["HOME"], endpoint, "--read-only", command=(str(entry), "host"), env=env) as listener:
            async def job_id():
                async with ready_socket(listener, endpoint, workspace) as client:
                    assert client.hello["darwin_jobs"] == 1
                    [job] = await client.list_jobs(turn, conversation=drift)
                    assert job["state"] == "exited" and job["returncode"] == 0
                    return job["id"]

            job = asyncio.run(job_id())
            command = [str(entry), "turn", "attach", turn, "--socket", str(endpoint), *mixed]
            connected = "Mixed transcript connected" if drift else "Shared Darwin"
            with Peer(command, env, workspace, 35, tmp_path / "companion.log", screen=True) as observer:
                observer.visible(connected)
                observer.send(f"/jobs follow {job}\r".encode())
                observer.visible("Original verifier output", "exited · exit 0")
                observer.send(b"\x1b")
                observer.visible(connected)
                observer.send(b"/quit\r")
                assert observer.process.wait(timeout=10) == 0
        if drift:
            assert target.read_text() == "AFTER\n"
            target.write_text("CHANGED\n")
        profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        with Peer([str(entry), *options], env, workspace, 55, tmp_path / "recovered.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"Supervised shell job")
            peer.terminal(b"exit 0")
            peer.send(b"/resume-turn\r")
            expected = b"Required shell check superseded" if drift else b"Required shell check passed"
            assert peer.terminal(expected, b"Required shell check passed") == expected
            peer.terminal(b"The recovered terminal answer.")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
    assert ledger.read_text() == "verified\n"
    assert len(provider.requests) == attempts and not provider.failures


@pytest.mark.parametrize("boundary", [
    "approval", "approval-offline", "approval-offline-denied", "approval-legacy-offline",
    "approval-legacy-offline-denied", "admitted", "settled", "settled-conflict", "settled-structured",
])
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
    conflict = boundary == "settled-conflict"
    structured = boundary == "settled-structured"
    legacy = boundary.startswith("approval-legacy-offline")
    offline = legacy or boundary.startswith("approval-offline")
    denied = offline and boundary.endswith("-denied")
    if conflict or structured:
        boundary = "settled"
    elif offline:
        boundary = "approval"
    schema = tmp_path / "answer.schema.json"
    if structured:
        schema.write_text('{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}')
    (tmp_path / "verify.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "assert 'WAIRU_TEST_SAVED_VERIFIER_DORMANT_TOKEN' not in os.environ\n"
        "candidate = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(candidate, file=log)\n"
        "assert candidate == 'AFTER'\n"
        + ("import time\ntime.sleep(20)\n" if boundary == "admitted" else "")
        + ("print('FAIL\\texample.org/fixture\\t0.004s\\nFAIL')\n" if conflict else "")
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
        return "Final Answer: " + (json.dumps({"answer": answer_text}) if structured else answer_text)

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_verifier = true\nrepl_max_iterations = 3\n")
        key_variable = "WAIRU_TEST_INTERACTIVE_CHECK_KEY"
        if offline:
            profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"'))
            env[key_variable] = replacement.KEY
        if structured or (offline and not legacy):
            with profile.open("a") as output:
                output.write("repl_record_turns = true\n")
        if legacy:
            env["WAIRU_TEST_SAVED_VERIFIER_DORMANT_TOKEN"] = replacement.KEY
            with profile.open("a") as output:
                output.write('\n[providers.dormant]\ntype="deepseek"\napi_key_env_var="WAIRU_TEST_SAVED_VERIFIER_DORMANT_TOKEN"\n'
                             '\n[wairu.grimoire]\nrune_id_prefix="wairu/fixture-verifier"\n')
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "recover-verifier",
                   "--tui-backend", "avui"]
        launch = hold_after_shell_exit(barrier) if boundary == "settled" else [str(entry)]
        schema_flags = ["--response-schema", str(schema)] if structured else []
        with Peer([*launch, *options, "--require-check", command, "--check-tail-lines", "1", *schema_flags], env, workspace, 55,
                  tmp_path / "original.log") as peer:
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
        if structured:
            schema.unlink()
        if offline:
            env.pop(key_variable)
        if legacy and not denied:
            original = profile.read_text()
            profile.write_text(original.replace("wairu/fixture-verifier", "wairu/changed-verifier"))
            with Peer([str(entry), *options], env, workspace, 35, tmp_path / "changed-authority.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                expected = b"persona or tool policy changed"
                assert peer.terminal(expected, b"/allow 1", b"needs an available Darwin tool bridge") == expected
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            profile.write_text(original)
            assert not ledger.exists()
        traces = tmp_path / "verifier-traces"
        trace_flags = ["--trace-dir", str(traces)] if offline else []
        with Peer([str(entry), *options, *trace_flags], env, workspace, 45, tmp_path / "recovered.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            marker = {"approval": b"to run its required shell check" if offline and not legacy else b"Ready for shell approval", "admitted": b"Outcome unknown",
                      "settled": b"continue with the saved route" if structured else b"view the saved answer"}[boundary]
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
                    assert peer.terminal(b"/allow 1", b"needs an available Darwin tool bridge",
                                         b"persona or tool policy changed") == b"/allow 1"
                    assert not ledger.exists()
                    peer.send(b"/deny 1\r" if denied else b"/allow 1\r")
                verdict = b"denied" if denied else b"inconsistent" if conflict else b"passed"
                peer.terminal(b"Required shell check " + verdict)
                peer.terminal(answer_text.encode())
                if legacy:
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"Required shell check " + verdict)
                    peer.terminal(answer_text.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert target.read_text() == "AFTER\n"
    assert (ledger.read_text().splitlines() if ledger.exists() else []) == ([] if denied else ["AFTER"])
    assert len(provider.requests) == attempts and not provider.failures
    if offline:
        [trace] = traces.glob("darwin-*.jsonl")
        kinds = [row["kind"] for row in map(json.loads, trace.read_text().splitlines())]
        assert "call.proposed" in kinds and "attempt.started" not in kinds
        assert ("approval.denied" if denied else "effect.succeeded") in kinds
    if structured:
        from wairu.sessions.darwin_recording import find_darwin_recording
        from wairu.sessions.journal import SessionJournal

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "darwin-interactive")
        recording = find_darwin_recording(turn["id"], journal=journal, workspace=str(workspace), include_interactive=True)
        recording.load()
        assert recording.completed["structured_response"] == {"answer": answer_text}
        assert recording.completed["response_validation"]["repair_attempts"] == 0


@pytest.mark.parametrize("boundary", [
    "repair", "approval-cut", "exit-cut", "failed-exit-cut", "stale", "denied", "partial",
    "queued-job", "queued-stale-job", "job-exit", "failed-job-exit", "restored-job", "post-hook-due", "guard-approval",
    "offline-approval-cut", "offline-denied",
])
def test_recorded_darwin_verifies_exact_named_edits_before_synthesis(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from tests.integration.test_recorded_darwin import profile_for

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    for name in ("first.txt", "second.txt"):
        (workspace / name).write_text("BEFORE\n")
    ledger, cut = tmp_path / "checks", tmp_path / "exit"
    (tmp_path / "verifier.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert Path('first.txt').read_text().strip() == 'READY'\n"
        "candidate = Path('second.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(candidate, file=log)\n"
        "if candidate != 'READY':\n"
        "    print('WRONG_CANDIDATE_REVISION', file=sys.stderr)\n"
        "    raise SystemExit(7)\n"
        + ("Path('second.txt').write_text('CHANGED DURING CHECK\\n')\n" if boundary == "restored-job" else "")
    )
    command = f"{shlex.quote(sys.executable)} -B ../verifier.py"
    repairing = boundary in ("repair", "failed-exit-cut", "failed-job-exit")
    queued = boundary in ("queued-job", "queued-stale-job")
    offline_approval = boundary.startswith("offline-") or boundary == "guard-approval"
    approval_cut = offline_approval or boundary in ("approval-cut", "guard-approval")
    job_cut = queued or boundary in ("job-exit", "failed-job-exit", "restored-job")
    exit_cut = job_cut or boundary in ("exit-cut", "failed-exit-cut", "post-hook-due")
    start = [str(entry)]
    if exit_cut:
        cut_status = "superseded" if boundary == "restored-job" else "failed" if repairing else "passed"
        start = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
write = DarwinRecording.checkpoint
async def checkpoint(self, *, extra, **kwargs):
    at_exit = extra.get("edit_verdict", {{}}).get("report", {{}}).get("status") == {cut_status!r}
    if {job_cut and not queued!r} and at_exit:
        Path({str(cut)!r}).touch()
        await asyncio.sleep(30)
    await write(self, extra=extra, **kwargs)
    if (({queued!r} and extra.get("pending_verifier")) or (not {job_cut!r} and at_exit)
            or ({boundary!r} == "post-hook-due" and extra.get("verifier_post_hook"))):
        Path({str(cut)!r}).touch()
        await asyncio.sleep(30)
DarwinRecording.checkpoint = checkpoint
main()
"""]

    provider = Script()
    decisions = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert not decisions
            return "1. Update the first file.\n2. Update the second file.\n3. Report verified delivery."
        if not decisions:
            decisions.append("first")
            return "first-edit", "patch_file", {"path": "first.txt", "old_string": "BEFORE", "new_string": "READY"}
        if decisions == ["first"]:
            assert not ledger.exists()
            if boundary == "partial":
                return "Final Answer: The edit is complete."
            decisions.append("second")
            return "second-edit", "patch_file", {
                "path": "second.txt", "old_string": "BEFORE", "new_string": "WRONG" if repairing else "READY",
            }
        if repairing:
            assert "WRONG_CANDIDATE_REVISION" in messages
            assert ledger.read_text().splitlines() == ["WRONG"]
            if decisions == ["first", "second"]:
                decisions.append("read")
                return "read-candidate", "read_file_lines", {"path": "second.txt", "offset": 1, "limit": 1}
            if decisions == ["first", "second", "read"]:
                decisions.append("repair")
                return "repair-edit", "patch_file", {"path": "second.txt", "old_string": "WRONG", "new_string": "READY"}
        if boundary == "restored-job":
            assert decisions == ["first", "second"] and "superseded" in messages
            decisions.append("answer")
            return "Final Answer: The restored files are ready."
        raise AssertionError("A verified candidate did not complete before model synthesis")

    provider.answer = answer
    delivered = b"Verified native edits to first.txt, second.txt."

    def approve_repair(peer, number):
        peer.terminal(f"/allow {number}".encode())
        peer.terminal(b"+READY")
        assert ledger.read_text().splitlines() == ["WRONG"]
        peer.send(f"/allow {number}\r".encode())
        peer.terminal(f"/allow {number + 1}".encode())
        peer.terminal(b"verifier.py")
        attempts = len(provider.requests)
        peer.send(f"/allow {number + 1}\r".encode())
        return attempts

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + """
repl_record_turns = true
repl_max_iterations = 6
repl_finish_on_verified_edits = ["first.txt", "second.txt"]
""")
        if boundary == "post-hook-due":
            hook = tmp_path / "observe.py"
            hook.write_text(
                "import os, sys\nfrom pathlib import Path\n"
                "if os.environ['WAIRU_TOOL_NAME'] == 'run_command':\n"
                f"    with Path({str(tmp_path / 'hook.jsonl')!r}).open('a') as out: out.write(sys.stdin.read() + '\\n')\n"
            )
            profile.write_text(profile.read_text() + f"\n[wairu.hooks]\npost_tool = {json.dumps([sys.executable, str(hook)])}\n")
        if boundary == "guard-approval":
            hook = tmp_path / "guard.py"
            hook.write_text(
                "import os, sys\nfrom pathlib import Path\n"
                "if os.environ['WAIRU_TOOL_NAME'] == 'run_command':\n"
                f"    with Path({str(tmp_path / 'guard.jsonl')!r}).open('a') as out: out.write(sys.stdin.read() + '\\n')\n"
            )
            profile.write_text(
                profile.read_text() + "\n[wairu.hooks]\nrequire_pre_tool = true\n"
                f"pre_tool = {json.dumps([sys.executable, str(hook)])}\n"
            )
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "verify-named-edits"]
        with Peer([*start, *options, "--tui-backend", "avui", "--require-check", command],
                  env, workspace, 60, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Repair the two files and deliver the verified result.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            if boundary == "partial":
                peer.terminal(b"Required shell check missing")
                peer.terminal(b"The required verifier did not confirm edits")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                assert (workspace / "second.txt").read_text() == "BEFORE\n" and not ledger.exists()
                assert len(provider.requests) == 3 and not provider.failures
                return
            peer.terminal(b"/allow 2")
            assert not ledger.exists() and (workspace / "second.txt").read_text() == "BEFORE\n"
            peer.send(b"/allow 2\r")
            peer.terminal(b"/allow 3")
            peer.terminal(b"verifier.py")
            attempts = len(provider.requests)
            assert not ledger.exists() and decisions == ["first", "second"]
            if approval_cut:
                peer.kill()
            elif boundary == "stale":
                (workspace / "second.txt").write_text("OWNER CHANGED\n")
                peer.send(b"/allow 3\r")
                peer.terminal(b"The edits changed before the required verifier could run")
            elif boundary == "denied":
                peer.send(b"/deny 3\r")
                peer.terminal(b"Required shell check denied")
            else:
                peer.send(b"/allow 3\r")
                if exit_cut:
                    while not cut.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                        time.sleep(0.025)
                    assert cut.is_file()
                    peer.kill()
                else:
                    attempts = approve_repair(peer, 4)
                    peer.terminal(b"Required shell check passed")
                    peer.terminal(delivered)
            if not approval_cut and not exit_cut:
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        if approval_cut or exit_cut:
            if boundary == "post-hook-due":
                assert not (tmp_path / "hook.jsonl").exists()
            if boundary in ("exit-cut", "job-exit"):
                profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
            if offline_approval:
                profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
            if boundary == "restored-job":
                assert (workspace / "second.txt").read_text() == "CHANGED DURING CHECK\n"
                (workspace / "second.txt").write_text("READY\n")
            if queued:
                assert not ledger.exists()
            if boundary == "queued-stale-job":
                (workspace / "second.txt").write_text("OWNER CHANGED BEFORE RESTART\n")
            resume_entry = entry.with_name("wairu-next") if offline_approval else entry
            dimensions = (24, 80) if offline_approval else (32, 120)
            with Peer([str(resume_entry), *options, "--tui-backend", "avui"], env, workspace, 55,
                      tmp_path / "resumed.log", dimensions=dimensions) as peer:
                peer.terminal(b"Enter sends")
                if boundary == "guard-approval":
                    peer.send(b"/recovery\r")
                    peer.terminal(b"The verifier pre-tool guard allowed the call")
                    (workspace / "second.txt").write_text("OWNER CHANGED AFTER GUARD\n")
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"The named edits changed after the saved verifier guard")
                    assert not ledger.exists() and len(provider.requests) == attempts
                    (workspace / "second.txt").write_text("READY\n")
                if boundary == "post-hook-due":
                    peer.send(b"/recovery\r")
                    peer.terminal(b"The verifier shell finished")
                if offline_approval:
                    peer.send(b"/recovery\r")
                    peer.terminal(b"The verifier pre-tool guard allowed the call" if boundary == "guard-approval"
                                  else b"The edits have saved revisions")
                    peer.send(b"/resume-turn\x1bv")
                    peer.terminal(b"FAROL")
                    peer.send(b"\r")
                else:
                    peer.send(b"/resume-turn\r")
                if boundary == "queued-stale-job":
                    peer.terminal(b"The named edits changed before the queued Darwin verifier could start")
                    assert not ledger.exists() and len(provider.requests) == attempts
                    (workspace / "second.txt").write_text("READY\n")
                    peer.send(b"/resume-turn\r")
                if approval_cut:
                    peer.terminal(b"/allow 1")
                    peer.terminal(b"verifier.py")
                    assert not ledger.exists()
                    peer.send(b"/deny 1\r" if boundary == "offline-denied" else b"/allow 1\r")
                if boundary in ("failed-exit-cut", "failed-job-exit"):
                    attempts = approve_repair(peer, 1)
                if boundary == "restored-job":
                    peer.terminal(b"Required shell check superseded")
                    peer.terminal(b"The required verifier did not confirm edits")
                    attempts += 1
                elif boundary == "offline-denied":
                    peer.terminal(b"Required shell check denied")
                    peer.terminal(b"The required verifier did not confirm edits")
                else:
                    assert peer.terminal(b"Required shell check passed", b"verifier has an unknown outcome") == b"Required shell check passed"
                    peer.terminal(delivered)
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
            if boundary in {"offline-approval-cut", "guard-approval"}:
                with Peer([str(entry), *options, "--no-tui"], env, workspace, 35,
                          tmp_path / "classic-check.log", dimensions=dimensions) as peer:
                    peer.terminal(b"wairu [")
                    peer.send(b"/resume-turn\r")
                    peer.terminal(delivered)
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
        assert len(provider.requests) == attempts and not provider.failures

    grades = {
        "repair": ["WRONG", "READY"], "failed-exit-cut": ["WRONG", "READY"],
        "approval-cut": ["READY"], "exit-cut": ["READY"], "stale": [], "denied": [],
        "queued-job": ["READY"], "queued-stale-job": ["READY"], "job-exit": ["READY"], "failed-job-exit": ["WRONG", "READY"],
        "restored-job": ["READY"], "post-hook-due": ["READY"], "guard-approval": ["READY"],
        "offline-approval-cut": ["READY"], "offline-denied": [],
    }
    assert (ledger.read_text().splitlines() if ledger.exists() else []) == grades[boundary]
    if boundary == "post-hook-due":
        [observed] = [json.loads(line) for line in (tmp_path / "hook.jsonl").read_text().splitlines()]
        assert observed["success"] is True and observed["tool"] == "run_command"
    if boundary == "guard-approval":
        [observed] = [json.loads(line) for line in (tmp_path / "guard.jsonl").read_text().splitlines()]
        assert observed["command"] == command
