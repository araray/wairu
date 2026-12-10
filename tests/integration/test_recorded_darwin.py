"""Exercise the installed headless Darwin recorder across process loss."""

import json
import subprocess
import sys
import time
from threading import Event

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]


def invoke(workspace, env, profile, *args):
    return subprocess.run([*CLI, "--config", str(profile), *args], cwd=workspace, env=env,
                          capture_output=True, text=True, timeout=35)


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


def test_recorded_darwin_recovers_native_edit_and_replays_verified_result(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    effect_settled = tmp_path / "effect-settled"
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

    def answer(body):
        if "strategic planning agent" in json.dumps(body):
            return "1. Patch the fixture.\n2. Verify the fixture."
        return "patch", "patch_file", tool

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + '\n[wairu.hooks]\npost_tool=' + json.dumps([sys.executable, "-B", str(hook)]) + '\n')
        options = ["--engine", "darwin", "--record-turn", "--allowed-tools", "patch_file,run_command",
                   "--require-check", f"{sys.executable} -B ../verify.py", "--output-format", "jsonl",
                   "-p", "Repair and verify the fixture."]

        turn = cut(workspace, env, profile, options, effect_settled.is_file)
        assert target.read_text() == "AFTER\n"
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
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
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
        try:
            turn = cut(workspace, env, profile, ["--engine", "darwin", "--record-turn", "--output-format", "jsonl",
                                                 "-p", "Answer the fixture question."], arrived.is_set)
        finally:
            release.set()
        refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "jsonl")
        assert refused.returncode == 1 and "--retry-provider-at 1" in refused.stderr
        assert len(provider.requests) == 1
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
