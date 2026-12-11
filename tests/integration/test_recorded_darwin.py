"""Exercise the installed headless Darwin recorder across process loss."""

import json
import subprocess
import sys
import time
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]


def invoke(workspace, env, profile, *args, timeout=35):
    return subprocess.run([*CLI, "--config", str(profile), *args], cwd=workspace, env=env,
                          capture_output=True, text=True, timeout=timeout)


def cut(workspace, env, profile, args, stopped, *, cli=CLI):
    with subprocess.Popen([*cli, "--config", str(profile), *args], cwd=workspace, env=env,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
        try:
            for _ in range(300):
                if stopped() or owner.poll() is not None:
                    break
                time.sleep(0.07)
            reached = stopped() and owner.poll() is None
        finally:
            if owner.poll() is None:
                owner.kill()
            stdout, stderr = owner.communicate(timeout=6)
        assert reached, stdout + stderr
    opened = next(row for line in stdout.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
    return opened["turn_id"]


def hold_after_shell_exit(marker):
    """Cut the CLI after the native exit callback but before any result returns."""
    return [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins.builtin import shell

receipt = shell.shell_exit_receipt

class ExitGate:
    set = staticmethod(receipt.set)
    reset = staticmethod(receipt.reset)

    def get(self):
        callback = receipt.get()
        if callback is None:
            return None

        async def record(payload):
            await callback(payload)
            Path({str(marker)!r}).touch()
            await asyncio.sleep(30)

        return record

shell.shell_exit_receipt = ExitGate()
main()
"""]


def profile_for(tmp_path, endpoint):
    env, _ = replacement.configure("wairu", tmp_path, endpoint)
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text() + """
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[wairu.darwin]
headless_max_iterations = 6
headless_max_model_attempts = 12
""")
    return env, profile


@pytest.mark.parametrize("allowed", [["read_file_lines"], []], ids=["read-only", "no-tools"])
def test_recorded_darwin_provider_catalog_follows_the_persona(tmp_path, allowed):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "datum.txt"
    trace = tmp_path / "role.trace.jsonl"
    target.write_text("private-probe-value\n")
    rule = "Keep the headless fixture workspace within its admitted scope."
    (workspace / "AGENTS.md").write_text(rule)
    provider = Script()
    decisions = []
    reflections = []

    def answer(body):
        messages = json.dumps(body)
        if "strategic planning agent" in messages:
            return "1. Inspect the problem.\n2. Answer."
        if "You are a reflective AI agent" in messages:
            reflections.append(messages)
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        schemas = [tool["function"]["name"] for tool in body.get("tools", [])]
        if allowed and not schemas:
            return "Continue to the next decision."
        decisions.append((schemas, messages))
        if allowed and len(decisions) == 1:
            return "disallowed", "write_file", {"path": target.name, "content": "changed"}
        if allowed and len(decisions) == 2:
            return "allowed", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}
        return "Final Answer: Scope checked."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + '\n[wairu.persona]\ndefault = "scope-fixture"\n'
                           + '[wairu.personas.scope-fixture]\ntool_allow = ' + json.dumps(allowed) + "\n")
        with profile.open("a") as config:
            config.write("\n[wairu.project]\nscoped_instructions = true\n")
        run = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--output-format", "json",
                     "--permission-mode", "approve-all", "--trace-file", str(trace), "--trace-http", "--trace-context",
                     "-p", "Answer from the permitted workspace evidence.", timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        assert target.read_text() == "private-probe-value\n"
        result = json.loads(run.stdout)
        assert result["response"] == "Scope checked." and result["native_effects"] == []
        assert [schemas for schemas, _ in decisions] == [allowed] * (3 if allowed else 1)
        assert "write_file" not in decisions[0][1]
        if allowed:
            assert "private-probe-value" in decisions[2][1]
            assert reflections and all(text.count(rule) == 1 for text in reflections)
        else:
            assert not reflections
        assert provider.failures == []
    catalogs = [row["wire_tool_catalog"] for line in trace.read_text().splitlines()
                if "wire_tool_catalog" in (row := json.loads(line))]
    assert catalogs and all(row["state"] == "observed" and row["additional_count"] == 0 for row in catalogs)
    offered = [row for row in catalogs if row["wire_count"]]
    assert len(offered) == (3 if allowed else 0)
    assert all(row["checks"] == [{"tool": allowed[0], "status": "matched", "position": 1}] for row in offered)


@pytest.mark.parametrize("mode", ["enabled", "disabled", "cap"])
def test_recorded_darwin_finalizes_progress_stall_within_the_original_limits(tmp_path, mode):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "draft.txt"
    target.write_text("BEFORE\n")
    count = tmp_path / "checks"
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        f"with Path({str(count)!r}).open('a') as f: print('verified', file=f)\n"
        "assert Path('draft.txt').read_text() == 'AFTER\\n'\n"
    )
    trace = tmp_path / "stall.trace.jsonl"
    provider = Script()
    observed = []

    def answer(body):
        messages = json.dumps(body)
        if "strategic planning agent" in messages:
            return "1. Patch the fixture.\n2. Confirm the fixture."
        if "progress_stall_finalized" in messages:
            observed.append("finalize")
            assert "AFTER" in messages
            assert all(tool["function"]["name"] in {"finish", "final_answer"} for tool in body.get("tools", []))
            return "The saved patch restored the fixture."
        if not observed:
            observed.append("patch")
            return "patch", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        observed.append("read")
        return "read", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        settings = profile.read_text()
        if mode == "cap":
            settings = settings.replace("headless_max_model_attempts = 12", "headless_max_model_attempts = 4")
        if mode == "disabled":
            settings += "\nheadless_synthesis_on_progress_stall = false\n"
        profile.write_text(settings + "\n[agents.circuit_breaker]\nprogress_stall_threshold = 1\n")
        result = invoke(
            workspace, env, profile, "--engine", "darwin", "--record-turn", "--output-format", "json",
            "--allowed-tools", "patch_file,run_command", "--require-check", f"{sys.executable} -B ../verify.py",
            "--trace-file", str(trace), "-p", "Repair and verify the fixture.",
        )
        payload = json.loads(result.stdout)
        assert target.read_text() == "AFTER\n"
        assert len(payload["native_effects"]) == 1
        assert not provider.failures
        if mode != "enabled":
            assert result.returncode != 0 and not count.exists()
            assert observed == ["patch", "read", "read"]
            assert payload["termination_reason"] == ("circuit_breaker" if mode == "disabled" else "model_attempt_limit")
            assert payload["usage"]["model_attempts"] == len(provider.requests) == 4
            return

        assert result.returncode == 0, result.stdout + result.stderr
        assert observed == ["patch", "read", "read", "finalize"]
        assert payload["termination_reason"] == "progress_stall_finalized" and payload["terminal_mode"] == "forced"
        assert payload["iterations"] == 3
        assert payload["required_check"]["status"] == "passed"
        assert payload["usage"]["model_attempts"] == len(provider.requests) == 5
        assert count.read_text() == "verified\n"

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    replay = invoke(workspace, env, profile, "--resume-turn", payload["turn_id"], "--output-format", "json")
    assert replay.returncode == 0 and json.loads(replay.stdout) == payload
    assert count.read_text() == "verified\n"


def test_recorded_darwin_recovers_native_edit_and_replays_verified_result(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    effect_settled = tmp_path / "effect-settled"
    guard_calls = tmp_path / "guard-calls"
    opening_trace, resumed_trace = tmp_path / "opening.jsonl", tmp_path / "resume.jsonl"
    guard = tmp_path / "guard.py"
    guard.write_text(
        "import os\nfrom pathlib import Path\n"
        "if os.environ['WAIRU_TOOL_NAME'] == 'patch_file':\n"
        f"    with Path({str(guard_calls)!r}).open('a') as f: print('patch admitted', file=f)\n"
    )
    hook = tmp_path / "hook.py"
    hook.write_text(
        "import json, os, sys, time\nfrom pathlib import Path\n"
        "result = json.load(sys.stdin)\n"
        "if os.environ['WAIRU_TOOL_NAME'] == 'patch_file' and result['success']:\n"
        f"    Path({str(effect_settled)!r}).touch()\n"
        "    parent = os.getppid()\n"
        "    while os.getppid() == parent: time.sleep(0.05)\n"
    )
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        'from pathlib import Path\n'
        'with Path("../verifications").open("a") as f: f.write(Path("candidate.txt").read_text())\n'
        'assert Path("candidate.txt").read_text() == "AFTER\\n"\n'
    )
    tool = {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
    provider = Script()
    first_proposal = True
    malformed_value = "fixture-malformed-value-withheld-from-diagnostics"
    retry_evidence = []

    def answer(body):
        nonlocal first_proposal
        messages = json.dumps(body)
        if "strategic planning agent" in messages:
            return "1. Patch the fixture.\n2. Verify the fixture."
        if not body.get("tools"):
            return "Continue to the next tool decision."
        if first_proposal:
            first_proposal = False
            return "malformed-patch", "patch_file", {"path": target.name, "unsupported": malformed_value}
        if "`old_string` is required." not in messages or "`new_string` is required." not in messages:
            return "Final Answer: The patch could not be corrected."
        retry_evidence.append(True)
        return "patch", "patch_file", tool

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + "\n[wairu.hooks]\n"
                           + "pre_tool=" + json.dumps([sys.executable, "-B", str(guard)]) + "\n"
                           + "post_tool=" + json.dumps([sys.executable, "-B", str(hook)]) + "\n")
        options = ["--engine", "darwin", "--record-turn", "--allowed-tools", "patch_file,run_command",
                   "--require-check", f"{sys.executable} -B ../verify.py", "--output-format", "jsonl",
                   "--trace-file", str(opening_trace), "--trace-http", "--trace-context",
                   "-p", "Repair and verify the fixture."]

        turn = cut(workspace, env, profile, options, effect_settled.is_file)
        assert retry_evidence == [True]
        assert target.read_text() == "AFTER\n"
        assert guard_calls.read_text() == "patch admitted\n"
        before = invoke(workspace, env, profile, "turn", "show", turn)
        status = json.loads(before.stdout)
        assert status["effect"]["state"] == "succeeded"
        initial = len(provider.requests)
        dispatched = []

        def resume(body):
            serialized = json.dumps(body)
            if "strategic planning agent" in serialized:
                return "1. Read the previously edited file.\n2. Answer."
            if not dispatched:
                dispatched.append("read")
                return "verify-read", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}
            assert "AFTER" in serialized
            return "Final Answer: Recovered the verified fixture."

        provider.answer = resume
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="unavailable-fixture"', 1,
        ))
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json",
                         "--trace-file", str(resumed_trace), "--trace-http", "--trace-context")
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        assert payload["engine"] == "darwin" and payload["turn_id"] == turn
        assert payload["response"] == "Recovered the verified fixture."
        assert payload["required_check"]["status"] == "passed"
        assert (tmp_path / "verifications").read_text() == "AFTER\n"
        assert payload["usage"]["model_attempts"] == len(provider.requests) > initial
        assert payload["native_effects"] == [{**status["effect"], "recovered": True}]
        assert not provider.failures

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert replay.returncode == 0 and json.loads(replay.stdout) == payload
    assert (tmp_path / "verifications").read_text() == "AFTER\n"

    timeline = invoke(workspace, env, profile, "trace", "timeline", "--turn", turn)
    assert timeline.returncode == 0, timeline.stdout + timeline.stderr
    observed = json.loads(timeline.stdout)
    assert observed["engine"] == "darwin" and observed["turn_id"] == turn
    assert [(row["path"], row["closed"]) for row in observed["captures"]] == [
        (str(opening_trace), False), (str(resumed_trace), True),
    ]
    assert observed["darwin"]["native_effects"] == payload["native_effects"]
    blocked, patch = [row for row in observed["captures"][0]["tool_calls"] if row["tool"] == "patch_file"]
    assert blocked["last_observation"] == "call.blocked" and blocked["approval_wait_ns"] is None
    assert blocked["argument_issue"] == {
        "code": "argument_schema", "call": 1, "tool": "patch_file", "violations": [
            {"path": ["new_string"], "rule": "required"},
            {"path": ["old_string"], "rule": "required"},
        ],
    }
    assert malformed_value not in timeline.stdout and malformed_value not in opening_trace.read_text()
    assert patch["last_observation"] == "effect.started"
    assert patch["invocation_ns"] is None
    attempts = [row for row in observed["events"] if row["kind"] == "attempt.started"]
    assert [row["attempt"] for row in attempts] == list(range(1, len(provider.requests) + 1))
    assert [row["observed_in"][0]["capture"] for row in attempts] == [1] * initial + [2] * (len(attempts) - initial)
    assert all(row["observed_in"][0]["routes"][0]["messages"] > 0 for row in attempts)
    assert all(row["observed_in"][0]["routes"][0]["http"]["exchanges"] for row in attempts)
    assert "Repair and verify the fixture." not in timeline.stdout

    tree = invoke(workspace, env, profile, "trace", "timeline", "--turn", turn, "--tree")
    assert tree.returncode == 0 and "Darwin turn timeline · 2 captures" in tree.stdout
    assert "Darwin iterations" in tree.stdout and "HTTP exchange 1" in tree.stdout
    assert "patch_file · succeeded · recovered" in tree.stdout
    assert "`old_string` is required." in tree.stdout

    moved = opening_trace.rename(tmp_path / "original.jsonl")
    opening_trace.write_bytes(moved.read_bytes())
    replaced = invoke(workspace, env, profile, "trace", "timeline", "--turn", turn,
                      "--capture", str(opening_trace))
    assert replaced.returncode == 0, replaced.stdout + replaced.stderr
    filtered = json.loads(replaced.stdout)
    assert filtered["catalog"]["unavailable"] == [{"run": observed["captures"][0]["run"], "state": "unavailable"}]
    assert [row["registered"] for row in filtered["captures"]] == [True, False]
    assert len(filtered["captures"][1]["unlinked_routes"]) == initial
    assert all("observed_in" not in row for row in filtered["events"] if row.get("attempt", len(attempts)) <= initial)


def test_recorded_darwin_requires_explicit_continuation_after_unconfirmed_send(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    arrived, release = Event(), Event()
    provider = Script()

    def held():
        arrived.set()
        release.wait(25)
        return "1. Give a short answer."

    provider.answer = lambda _body: held
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        trace = tmp_path / "interrupted.jsonl"
        try:
            turn = cut(workspace, env, profile, ["--engine", "darwin", "--record-turn", "--output-format", "jsonl",
                                                 "--trace-file", str(trace),
                                                 "-p", "Answer the fixture question."], arrived.is_set)
        finally:
            release.set()
        refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "jsonl")
        assert refused.returncode == 1 and "--retry-provider-at 1" in refused.stderr
        assert len(provider.requests) == 1
        timeline = invoke(workspace, env, profile, "trace", "timeline", "--turn", turn)
        assert timeline.returncode == 0, timeline.stdout + timeline.stderr
        report = json.loads(timeline.stdout)
        assert report["darwin"]["pending_provider_at"] == 1 and report["darwin"]["state"] == "open"
        assert len(report["captures"]) == 1 and report["captures"][0]["closed"] is False
        provider.answer = lambda body: ("1. Answer the question." if "strategic planning agent" in json.dumps(body)
                                        else "Final Answer: Recovered the interrupted request.")
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--retry-provider-at", "1", "--output-format", "json")
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        assert payload["response"] == "Recovered the interrupted request."
        assert payload["usage"]["model_attempts"] == len(provider.requests)
        assert payload["usage"]["unmetered_attempts"] == 1 and not provider.failures


def test_recorded_darwin_does_not_repeat_an_unconfirmed_terminal_verifier(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "verification-started"
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\nimport os, time\n"
        f"with Path({str(ledger)!r}).open('a') as f: print('started', file=f)\n"
        "time.sleep(8)\n"
    )
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: Verify this answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "--check-timeout", "12", "-p", "Answer the fixture.",
        ], ledger.is_file)
        before = len(provider.requests)
        refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "jsonl")
        assert refused.returncode == 1 and "verifier has an unknown outcome" in refused.stderr
        assert ledger.read_text() == "started\n" and len(provider.requests) == before
        inspected = invoke(workspace, env, profile, "turn", "show", turn)
        assert json.loads(inspected.stdout)["pending_verifier"] is True


def test_recorded_darwin_publishes_settled_answer_offline_after_process_cut(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "verification"
    publishing = tmp_path / "publishing"
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as f: print('verified', file=f)\n"
    )
    # Delay only the final journal write. The actual CLI has already committed
    # the terminal engine snapshot and verifier result by this boundary.
    launcher = [
        sys.executable, "-c",
        "import asyncio\nfrom pathlib import Path\n"
        "from wairu.cli.main import main\n"
        "from wairu.sessions.darwin_recording import DarwinRecording\n"
        "async def delay(self, result):\n"
        f"    Path({str(publishing)!r}).touch()\n"
        "    await asyncio.sleep(30)\n"
        "DarwinRecording.complete = delay\n"
        "main()\n",
    ]
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: A settled answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + "headless_resume_snapshot = { max_string_chars = 8 }\n")
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "-p", "Answer the fixture.",
        ], publishing.is_file, cli=launcher)
        assert ledger.read_text() == "verified\n"
        assert not provider.failures

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    payload = json.loads(recovered.stdout)
    assert payload["response"] == "A settled answer."
    assert payload["required_check"]["status"] == "passed"
    assert payload["usage"]["model_attempts"] == len(provider.requests)
    assert payload["native_effects"] == []
    status = invoke(workspace, env, profile, "turn", "show", turn)
    assert json.loads(status.stdout)["state"] == "completed"
    assert ledger.read_text() == "verified\n"


def test_recorded_darwin_can_review_verifier_again_before_the_shell_starts(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "waiting-for-approval"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('verified', file=log)\n"
    )
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import darwin_headless

async def wait_for_approval(callback, tool, arguments):
    assert tool.name == "run_command"
    Path({str(barrier)!r}).touch()
    await asyncio.sleep(30)

darwin_headless._invoke_policy_approval = wait_for_approval
main()
"""]
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: Ready for verification.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "-p", "Answer the fixture.",
        ], barrier.is_file, cli=launcher)
        assert not ledger.exists()
        before = len(provider.requests)
        inspected = invoke(workspace, env, profile, "turn", "show", turn)
        assert inspected.returncode == 0, inspected.stderr
        saved = json.loads(inspected.stdout)
        assert saved["state"] == "open" and saved["pending_verifier"] is False
        assert saved["required_check"] is None

        recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        payload = json.loads(recovered.stdout)
        assert payload["response"] == "Ready for verification."
        assert payload["required_check"]["status"] == "passed"
        assert payload["usage"]["model_attempts"] == before == len(provider.requests)
        assert ledger.read_text().splitlines() == ["verified"]
        assert not provider.failures


@pytest.mark.parametrize("exit_code", [0, 7])
def test_recorded_darwin_reopens_native_terminal_exit_before_tool_return(tmp_path, exit_code):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "native-exit"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('verified', file=log)\n"
        f"raise SystemExit({exit_code})\n"
    )
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The verifier ran.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "-p", "Answer the fixture.",
        ], barrier.is_file, cli=hold_after_shell_exit(barrier))
        assert not provider.failures

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    inspected = invoke(workspace, env, profile, "turn", "show", turn)
    assert inspected.returncode == 0, inspected.stderr
    saved = json.loads(inspected.stdout)
    assert saved["state"] == "open" and saved["pending_verifier"] is False
    assert saved["required_check"]["exit_code"] == exit_code
    recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert recovered.returncode == (9 if exit_code else 0), recovered.stdout + recovered.stderr
    payload = json.loads(recovered.stdout)
    assert payload["response"] == "The verifier ran."
    assert payload["required_check"]["status"] == ("failed" if exit_code else "passed")
    assert payload["usage"]["model_attempts"] == len(provider.requests)
    assert payload["tool_calls"] == [{"name": "run_command", "approved": True, "ok": exit_code == 0,
                                      "exit_code": exit_code, "timed_out": False}]
    replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert replay.returncode == recovered.returncode and json.loads(replay.stdout) == payload
    assert ledger.read_text() == "verified\n"

    shown = invoke(workspace, env, profile, "turn", "show", turn)
    assert shown.returncode == 0, shown.stderr
    cursor = json.loads(shown.stdout)["through_seq"]
    watched = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--after", str(cursor), "--json")
    assert watched.returncode == 0, watched.stderr
    [state] = map(json.loads, watched.stdout.splitlines())
    assert state["type"] == "watch.state" and state["state"] == "closed"
    assert state["completion"]["required_check"] == {
        "status": "failed" if exit_code else "passed", "exit_code": exit_code,
    }
    assert "verify.py" not in watched.stdout and "The verifier ran." not in watched.stdout


def test_recorded_darwin_resumes_with_saved_verifier_diagnosis(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "native-exit"
    secret_marker = "sk-fixtureOnlyNeverSendThisText"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(value, file=log)\n"
        "if value != 'AFTER':\n"
        f"    print('Set candidate to AFTER. token={secret_marker}')\n"
        "    raise SystemExit(7)\n"
    )
    provider = Script()

    def answer(body):
        messages = json.dumps(body)
        if "strategic planning agent" in messages:
            return "1. Read the candidate.\n2. Repair if needed.\n3. Answer."
        if not barrier.exists():
            return "read", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}
        if target.read_text() == "BEFORE\n":
            assert "Set candidate to AFTER. token=[REDACTED]" in messages and secret_marker not in messages
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return "Final Answer: Repaired the candidate."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + "headless_check_after_iterations = 1\n")
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl",
            "--allowed-tools", "read_file_lines,patch_file,run_command", "--require-check", f"{sys.executable} -B ../verify.py",
            "-p", "Repair the candidate if necessary.",
        ], barrier.is_file, cli=hold_after_shell_exit(barrier))
        assert ledger.read_text() == "BEFORE\n"
        before = len(provider.requests)
        recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert not provider.failures
        assert len(provider.requests) > before and secret_marker not in json.dumps(provider.requests)

    payload = json.loads(recovered.stdout)
    assert payload["response"] == "Repaired the candidate."
    assert payload["required_check"]["checkpoint"]["exit_code"] == 7
    assert payload["required_check"]["status"] == "passed"
    assert [row["exit_code"] for row in payload["tool_calls"] if row["name"] == "run_command"] == [7, 0]
    assert target.read_text() == "AFTER\n" and ledger.read_text() == "BEFORE\nAFTER\n"
