"""Exercise the installed headless Darwin recorder across process loss."""

import asyncio
import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryFile
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]


def invoke(workspace, env, profile, *args, timeout=35, cli=CLI):
    return subprocess.run([*cli, "--config", str(profile), *args], cwd=workspace, env=env,
                          capture_output=True, text=True, timeout=timeout)


def cut(workspace, env, profile, args, stopped, *, cli=CLI, timeout=60):
    # The child can write progress while this thread waits for its journal boundary.
    with (TemporaryFile(mode="w+t", encoding="utf-8", dir=workspace.parent) as output,
          TemporaryFile(mode="w+t", encoding="utf-8", dir=workspace.parent) as errors):
        with subprocess.Popen([*cli, "--config", str(profile), *args], cwd=workspace, env=env,
                              stdin=subprocess.DEVNULL, stdout=output, stderr=errors) as owner:
            try:
                deadline = time.monotonic() + timeout
                while not stopped() and owner.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.07)
                reached = stopped() and owner.poll() is None
            finally:
                if owner.poll() is None:
                    owner.kill()
                owner.wait(timeout=6)
        output.seek(0)
        errors.seek(0)
        stdout = output.read()
        assert reached, stdout + errors.read()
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


def hold_verifier_job_checkpoint(marker, *, queued=False, early=False, before_post_hook=False):
    return [sys.executable, "-IB", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

original = DarwinRecording.checkpoint

async def checkpoint(self, *, extra, **kwargs):
    settled = bool(extra.get("check_feedback")) if {early!r} else extra.get("terminal_verified")
    if {before_post_hook!r}:
        settled = extra.get("verifier_post_hook")
    if not {queued!r} and settled and self.extra.get("pending_verifier"):
        Path({str(marker)!r}).touch()
        await asyncio.sleep(30)
    await original(self, extra=extra, **kwargs)
    if {queued!r} and extra.get("pending_verifier"):
        Path({str(marker)!r}).touch()
        await asyncio.sleep(30)

DarwinRecording.checkpoint = checkpoint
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


@pytest.mark.parametrize("terminal", [False, True], ids=["headless", "classic-to-next"])
def test_recorded_darwin_keeps_separate_history_limits_after_restart(tmp_path, monkeypatch, terminal):
    if terminal:
        pytest.importorskip("avui")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    sources = ("alpha", "beta", "gamma")
    for name in sources:
        (workspace / f"{name}.txt").write_text(f"{name}_start " + name[0] * 900 + f" {name}_end\n")

    prompt = "Read each of the three numbered exhibits before reporting."
    final = "All three exhibits were read."
    phases = []
    provider = Script()

    def answer(body):
        messages = "\n".join(row.get("content") or "" for row in body["messages"])
        if "strategic planning agent" in messages:
            return "1. Read the exhibits.\n2. Report the evidence."
        tools = {tool["function"]["name"] for tool in body.get("tools", [])}
        assert prompt in messages
        if not tools or tools == {"finish"}:
            assert phases == ["alpha", "beta", "gamma"]
            assert all(f"{name}_end" in messages for name in sources), [
                name for name in sources if f"{name}_end" not in messages
            ]
            phases.append("finalize")
            return final
        index = len(phases)
        assert "read_file_lines" in tools and index < len(sources)
        if index:
            previous = sources[index - 1]
            assert f"{previous}_start" in messages and f"{previous}_end" not in messages
        if index == 2:
            assert "alpha_start" not in messages
        name = sources[index]
        phases.append(name)
        return name, "read_file_lines", {"path": f"{name}.txt", "offset": 1, "limit": 1}

    provider.answer = answer
    barrier = tmp_path / "second-read-saved"
    launcher = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

saved = DarwinRecording.checkpoint

async def checkpoint(self, *, extra, **options):
    await saved(self, extra=extra, **options)
    if extra.get("iteration") == 2 and len(extra.get("state", {{}}).get("iterations", [])) == 2:
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()

DarwinRecording.checkpoint = checkpoint
main()
"""]
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        config = (profile.read_text().replace("finalize_when_remaining = 0", "finalize_when_remaining = 1")
                  .replace("headless_max_iterations = 6", "headless_max_iterations = 4"))
        config += """
repl_max_iterations = 4
repl_record_turns = true
retire_stale_tool_sources = false

[wairu.darwin.history_limits]
"""
        limits = {"iterations": 1, "excerpt_chars": 500, "finalize_iterations": 3, "finalize_excerpt_chars": 2000}
        profile.write_text(config + "".join(f"{key} = {value}\n" for key, value in limits.items()))
        terminal_flags = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner"]
        if terminal:
            with Peer([*launcher, *terminal_flags, "--no-tui"], env, workspace, 45,
                      tmp_path / "classic.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(prompt.encode() + b"\r")
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.is_file(), provider.failures
                peer.kill()
            [recorded] = json.loads(invoke(workspace, env, profile, "turn", "list", cli=[str(entry)]).stdout)
            turn = recorded["id"]
        else:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", "read_file_lines",
                "--output-format", "jsonl", "-p", prompt,
            ], barrier.is_file, cli=launcher, timeout=45)
        assert phases == ["alpha", "beta"] and not provider.failures
        profile.write_text(config + """iterations = 3
excerpt_chars = 2000
finalize_iterations = 1
finalize_excerpt_chars = 200
""")

        if terminal:
            with Peer([str(entry.with_name("wairu-next")), *terminal_flags], env, workspace, 55,
                      tmp_path / "next.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\x1bv")
                peer.terminal(b"FAROL")
                peer.send(b"\r")
                assert peer.terminal(final.encode(), b"Darwin stopped") == final.encode(), provider.failures
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Decision history \xc2\xb7 1 iteration")
                peer.terminal(b"Synthesis history \xc2\xb7 3 iterations")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=12) == 0
            with Peer([str(entry), *terminal_flags, "--no-tui"], env, workspace, 35,
                      tmp_path / "classic-inspect.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Decision history \xc2\xb7 1 iteration")
                peer.terminal(b"Synthesis history \xc2\xb7 3 iterations")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            result = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json",
                            cli=[str(entry)])
            assert result.returncode == 0 and final in result.stdout, (provider.failures, result.stdout, result.stderr)

        assert phases == [*sources, "finalize"] and not provider.failures
        shown = invoke(workspace, env, profile, "turn", "show", turn, cli=[str(entry)])
        saved = json.loads(shown.stdout)
        assert saved["state"] == "completed" and saved["history_limits"] == limits
        assert saved["native_input_summary"]["measured_attempts"] == 5


def hold_verifier_pre_guard(marker, boundary):
    return [sys.executable, "-IB", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.hooks import HookRunner

checkpoint_original = DarwinRecording.checkpoint
hook_original = HookRunner.check_pre_tool
marker = Path({str(marker)!r})

async def checkpoint(self, *, extra, **kwargs):
    await checkpoint_original(self, extra=extra, **kwargs)
    outcome = (extra.get("verifier_pre_hook") or {{}}).get("outcome")
    if ({boundary!r} in ("allowed", "denied") and outcome is not None
            or {boundary!r} == "queued" and extra.get("terminal_verifier_job")):
        marker.touch()
        await asyncio.sleep(30)

async def guard(self, name, *args):
    outcome = await hook_original(self, name, *args)
    if name == "run_command" and {boundary!r} == "unknown":
        marker.touch()
        await asyncio.sleep(30)
    return outcome

DarwinRecording.checkpoint = checkpoint
HookRunner.check_pre_tool = guard
main()
"""]


@pytest.mark.parametrize("stream_decisions", [False, True], ids=["buffered", "streamed"])
def test_recorded_darwin_resumes_exact_structured_repair_across_process_cuts(tmp_path, stream_decisions):
    import asyncio

    from wairu.host.client import connect_host
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.response_schema import ResponseSchema

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("EVIDENCE_FROM_ORIGINAL_READ\n")
    verifier = tmp_path / "verify.py"
    verifier.write_text("with open('../verifications', 'a') as log:\n    log.write('verified\\n')\n")
    schema_file = workspace / "answer.schema.json"
    schema = ResponseSchema({"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]})
    schema_file.write_text(schema.text)
    expected = {"finding": "GOAL_COMPLETE is literal JSON text."}
    provider = Script()
    wire = []
    repair_dispatched, release_repair = Event(), Event()

    def lose_repair_reply():
        repair_dispatched.set()
        release_repair.wait(timeout=120)
        return None

    def answer(body):
        messages = body["messages"]
        rendered = json.dumps(messages)
        wire.append(body.get("response_format"))
        if "strategic planning agent" in rendered:
            return "1. Read the evidence.\n2. Summarize it."
        if "The previous final answer did not satisfy the JSON Schema" in rendered:
            assert not body.get("tools") and "EVIDENCE_FROM_ORIGINAL_READ" in rendered
            assert "settled required check" in rendered and "passed" in rendered
            assert body["response_format"] == schema.native_repair_format()
            return lose_repair_reply if wire.count(schema.native_repair_format()) == 1 else json.dumps(expected)
        assert "validates against the following JSON Schema" in rendered
        if "EVIDENCE_FROM_ORIGINAL_READ" not in rendered:
            return "source", "read_file_lines", {"path": "evidence.txt", "limit": 1}
        return 'Final Answer: {"finding":7}'

    cut_program = """\
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
base = DarwinRecording.checkpoint
async def checkpoint(self, *, extra, **kwargs):
    await base(self, extra=extra, **kwargs)
    if os.environ['WAIRU_TEST_CUT'] in extra:
        os._exit(72)
DarwinRecording.checkpoint = checkpoint
main()
"""
    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = profile.read_text().replace('default_provider="deepseek"', 'default_provider="schema-peer"')
        config = config.replace('[providers.deepseek]', '[providers.schema-peer]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536')
        config = config.replace('tool_loop="coding"', 'tool_loop="coding"\nheadless_native_response_repair=true')
        if stream_decisions:
            config += "headless_stream_decision_bytes = 4096\n"
        profile.write_text(config)
        common = ["--config", str(profile), "--output-format", "jsonl"]
        program = [sys.executable, "-B", "-c", cut_program, *common]
        first = subprocess.run([*program, "--engine", "darwin", "--record-turn", "--response-schema", str(schema_file),
                                "--allowed-tools", "read_file_lines,run_command", "--require-check", f"{sys.executable} -B ../verify.py",
                                "-p", "Read the source and report a finding."],
                               cwd=workspace, env={**env, "WAIRU_TEST_CUT": "response_repair"}, capture_output=True, text=True, timeout=140)
        assert first.returncode == 72, first.stdout + first.stderr + repr(provider.failures)
        assert [frame["type"] for frame in map(json.loads, first.stdout.splitlines())].count("turn.opened") == 1
        [opened] = [frame for frame in map(json.loads, first.stdout.splitlines()) if frame["type"] == "turn.opened"]
        turn_id = opened["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        recording = find_darwin_recording(turn_id, journal=journal, workspace=str(workspace))
        recording.load()
        assert recording.extra["response_repair"]["response_format"] == schema.native_repair_format()
        assert wire == [None, None, None]
        assert any(request["body"].get("stream") for request in provider.requests) is stream_decisions
        schema_file.unlink()
        profile.write_text(config.replace("headless_native_response_repair=true", "headless_native_response_repair=false"))
        (workspace / "evidence.txt").write_text("CHANGED_AFTER_APPROVED_READ\n")
        with subprocess.Popen([*CLI, *common, "--resume-turn", turn_id], cwd=workspace, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
            try:
                deadline = time.monotonic() + 100
                while not repair_dispatched.is_set() and owner.poll() is None and time.monotonic() < deadline:
                    repair_dispatched.wait(timeout=0.1)
            finally:
                if owner.poll() is None:
                    owner.kill()
                stdout, stderr = owner.communicate(timeout=8)
                release_repair.set()
        assert repair_dispatched.is_set(), stdout + stderr + repr(provider.failures)
        refused = invoke(workspace, env, profile, "--resume-turn", turn_id, "--output-format", "jsonl", timeout=100)
        assert refused.returncode == 1 and "Darwin model attempt 4 is unconfirmed" in refused.stderr
        assert len(wire) == 4

        trace = tmp_path / "correction.jsonl"
        second = subprocess.run([*program, "--resume-turn", turn_id, "--retry-provider-at", "4", "--trace-file", str(trace)], cwd=workspace,
                                env={**env, "WAIRU_TEST_CUT": "structured_outcome"}, capture_output=True, text=True, timeout=120)
        assert second.returncode == 72, second.stdout + second.stderr + repr(provider.failures)
        recording.load()
        assert recording.extra["structured_outcome"]["structured_response"] == expected
        assert recording.completed is None and recording.usage_summary()["model_attempts"] == 5
        assert wire == [None, None, None, schema.native_repair_format(), schema.native_repair_format()]
        assert provider.requests[-2]["body"] == provider.requests[-1]["body"]
        assert "CHANGED_AFTER_APPROVED_READ" not in json.dumps(provider.requests[-1]["body"])
        assert any(row.get("darwin_phase") == "response_repair" for row in map(json.loads, trace.read_text().splitlines()))

    profile.write_text('[llmcore]\ndefault_provider="unavailable"\n')
    recovered = invoke(workspace, env, profile, "--resume-turn", turn_id, "--output-format", "jsonl", timeout=100)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    [result] = [frame for frame in map(json.loads, recovered.stdout.splitlines()) if frame["type"] == "result"]
    payload = result["result"]
    assert payload["structured_response"] == expected and payload["engine"] == "darwin"
    assert payload["response_validation"] == {"status": "valid", "repair_attempts": 1, "schema_sha256": schema.digest}
    assert payload["usage"]["model_attempts"] == 5
    assert [row["name"] for row in payload["tool_calls"]] == ["read_file_lines", "run_command"]
    assert (tmp_path / "verifications").read_text() == "verified\n" and payload["required_check"]["status"] == "passed"
    assert not provider.failures
    recording.load()
    closing = recording.writer.tail
    answer = invoke(workspace, env, profile, "turn", "text", turn_id, str(closing))
    assert answer.returncode == 0 and json.loads(answer.stdout) == expected

    async def read_saved():
        async with connect_host(workspace, command=(*CLI, "host"), env=env, read_only=True, request_timeout=45) as client:
            snapshot = await client.turn_transcript_snapshot(turn_id, after=closing - 1, through=closing, limit=1)
            [reply] = snapshot["records"]
            assert snapshot["turn_state"] == "closed" and reply["required_check"]["status"] == "passed"
            assert reply["seq"] == closing and json.loads(reply["text"]) == expected
            activity = await client.darwin_activity(turn_id, after=closing - 1)
            assert activity["interactive"] is False and activity["review"] is None and activity["state"] == "closed"

    asyncio.run(read_saved())


@pytest.mark.parametrize("case", ["valid-null", "still-invalid", "attempt-limit", "cutoff"])
def test_unrecorded_darwin_validates_without_exposing_a_draft(tmp_path, case, monkeypatch):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    schema_file = workspace / "answer.schema.json"
    schema_file.write_text('{"type":"null"}')
    provider = Script()
    answers = []

    def answer(body):
        rendered = json.dumps(body["messages"])
        if "strategic planning agent" in rendered:
            return "1. Answer the question."
        if "The previous final answer did not satisfy the JSON Schema" in rendered:
            assert not body.get("tools") and "response_format" not in body
            answers.append("correction")
            return "null" if case == "cutoff" else "INVALID_PRIVATE_CORRECTION"
        answers.append("draft")
        return "Final Answer: null" if case in ("valid-null", "cutoff") else "Final Answer: INVALID_PRIVATE_DRAFT"

    if case == "cutoff":
        normal = replacement.completion

        def cut_reply(body, text):
            kind, raw = normal(body, text)
            if text in ("Final Answer: null", "null"):
                reply = json.loads(raw)
                reply["choices"][0]["finish_reason"] = "length"
                raw = json.dumps(reply)
            return kind, raw

        monkeypatch.setattr(replacement, "completion", cut_reply)

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        if case == "attempt-limit":
            profile.write_text(profile.read_text().replace("headless_max_model_attempts = 12", "headless_max_model_attempts = 2"))
        result = invoke(workspace, env, profile, "--engine", "darwin", "--response-schema", str(schema_file),
                        "--output-format", "json", "-p", "Return the JSON answer.", timeout=140)
    assert not provider.failures
    valid, corrected = case == "valid-null", case in ("still-invalid", "cutoff")
    assert result.returncode == (0 if valid else 4), result.stdout + result.stderr
    assert "INVALID_PRIVATE" not in result.stdout
    payload = json.loads(result.stdout)
    assert "turn_id" not in payload and payload["engine"] == "darwin"
    assert answers == (["draft", "correction"] if corrected else ["draft"])
    assert payload["usage"]["model_attempts"] == len(provider.requests) == (3 if corrected else 2)
    validation = payload["response_validation"]
    assert validation["repair_attempts"] == int(corrected)
    if valid:
        assert payload["structured_response"] is None and payload["response"] == "null"
        assert validation["status"] == "valid"
    else:
        assert "structured_response" not in payload and payload["response"] == ""
        assert validation["status"] == "invalid_response"
        assert validation["reason"] == ("output_limit" if case == "cutoff" else "invalid_json")
        assert payload.get("output_truncated", False) is (case == "cutoff")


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
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text() + "headless_observe_file_edits = false\n\n[wairu.hooks]\n"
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

    usage = invoke(workspace, env, profile, "turn", "usage", turn, "--json")
    assert usage.returncode == 0, usage.stderr
    report = json.loads(usage.stdout)
    assert (report["engine"], report["scope"], report["state"]) == ("darwin", "headless", "completed")
    assert report["usage"] == payload["usage"]
    attempts = payload["usage"]["model_attempts"]
    assert 0 < report["token_coverage"]["input"] <= attempts
    assert 0 < report["token_coverage"]["output"] <= attempts
    assert {effect["tool"] for effect in report["native_effects"]} >= {"patch_file"}

    page = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--limit", "2", "--json")
    assert page.returncode == 0, page.stderr
    first_page = json.loads(page.stdout)
    assert [row["number"] for row in first_page["requests"]] == [attempts, attempts - 1]
    assert first_page["next_before"] == attempts - 1
    page = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--limit", "2", "--before",
                  str(first_page["next_before"]), "--json")
    assert page.returncode == 0, page.stderr
    assert [row["number"] for row in json.loads(page.stdout)["requests"]] == [attempts - 2, attempts - 3]
    foreign = invoke(tmp_path, env, profile, "turn", "usage", turn, "--json")
    assert foreign.returncode != 0 and not foreign.stdout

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
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        offer = json.loads(recovery.stdout)
        assert offer["pending_provider_at"] == 1 and offer["coordinator_active"] is False
        assert offer["recovery"]["kind"] == "retry_provider"
        assert offer["recovery"]["command"] == ["wairu", "--config", str(profile), "--resume-turn", turn,
                                               "--retry-provider-at", "1"]
        unexpected_trace = tmp_path / "no-private-council.jsonl"
        refused_trace = invoke(workspace, env, profile, "--resume-turn", turn, "--trace-file",
                               str(unexpected_trace), "--trace-council")
        assert refused_trace.returncode == 1 and "requires a recorded private Council grant" in refused_trace.stderr
        assert not unexpected_trace.exists()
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


@pytest.mark.parametrize("mode", ["live-disconnect", "legacy-failed-receipt", "changed-input", "after-read", "changed-file"])
def test_recorded_darwin_requires_consent_after_provider_reads_a_request_and_disconnects(tmp_path, mode):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    legacy = mode == "legacy-failed-receipt"
    prior_read = mode in {"after-read", "changed-file"}
    failed_attempt = 3 if prior_read else 2
    evidence = "Recorded source survives the provider disconnect."
    if prior_read:
        (workspace / "source.txt").write_text(evidence + "\n")

    class Disconnect(Script):
        def answer(self, body):
            if len(self.requests) == failed_attempt:
                return None
            if "strategic planning agent" in json.dumps(body["messages"]):
                return "PLAN:\n1. Answer the fixture question.\nREASONING:\nUse the saved context.\nRISKS:\n- Missing evidence."
            if prior_read and len(self.requests) == 2:
                return "read-source", "read_file_lines", {"path": "source.txt", "limit": 1}
            return "Final Answer: The authorized continuation completed."

    with replacement.serve(provider := Disconnect()) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        args = ("--engine", "darwin", "--record-turn", "--output-format", "json", "-p", "Answer the fixture question.")
        if prior_read:
            profile.write_text(profile.read_text() + "headless_read_observation_bytes = 4096\n")
            args += ("--allowed-tools", "read_file_lines")
        if mode == "changed-input":
            profile.write_text(profile.read_text() + "headless_buffered_retry_bytes = 0\n")
        if legacy:
            profile.write_text(profile.read_text() + "headless_pin_buffered_requests = false\n")
            program = """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts

init, finish = FlyDarwinAttempts.__init__, FlyDarwinAttempts.finish

def legacy_init(self, *args, **kwargs):
    init(self, *args, **{**kwargs, 'recorded_turn': False})

async def cut_after_failed_receipt(self, number, record, **kwargs):
    await finish(self, number, record, **kwargs)
    if record['outcome'] == 'failed' and record['failure']['kind'] == 'transport_connection':
        os._exit(76)

FlyDarwinAttempts.__init__ = legacy_init
FlyDarwinAttempts.finish = cut_after_failed_receipt
main()
"""
            opening = subprocess.run([sys.executable, "-B", "-c", program, "--config", str(profile), *args],
                                     cwd=workspace, env=env, capture_output=True, text=True, timeout=35)
            assert opening.returncode == 76, opening.stdout + opening.stderr
            [saved] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            turn = saved["id"]
        else:
            opening = invoke(workspace, env, profile, *args)
            assert opening.returncode == 1, opening.stdout + opening.stderr
            payload = json.loads(opening.stdout)
            assert payload["termination_reason"] == "provider_reply_unconfirmed"
            assert payload["provider_failure"] == {"kind": "transport_connection"}
            turn = payload["turn_id"]
        assert len(provider.requests) == failed_attempt
        if prior_read:
            journal = Path(env["XDG_DATA_HOME"]) / "wairu/journal/sessions.sqlite3"
            with closing(sqlite3.connect(journal)) as db:
                [retained] = db.execute("SELECT attempt, payload FROM darwin_headless_stream_requests WHERE turn=?",
                                        (turn,)).fetchall()
            assert retained[0] == failed_attempt and evidence in retained[1].decode()

        offer = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
        assert offer["pending_provider_at"] == failed_attempt and offer["recovery"]["kind"] == "retry_provider"
        failure = offer["provider_failure"]
        assert (failure["attempt"], failure["phase"], failure["diagnosis"]) == (
            failed_attempt, "think", {"kind": "transport_connection"},
        )
        guidance = invoke(workspace, env, profile, "turn", "recovery", turn)
        assert f"Provider request #{failure['request_sequence']}" in guidance.stdout
        retry_option = f"--retry-provider-at {failed_attempt}"
        assert "Provider connection failed" in guidance.stdout and retry_option in guidance.stdout

        plain = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert plain.returncode == 1 and retry_option in plain.stderr and len(provider.requests) == failed_attempt
        recovery = (*offer["recovery"]["command"][3:], "--output-format", "json")
        if mode == "changed-input":
            program = """
from wairu.cli.main import main
from wairu.sessions.darwin_stream import _MeteredDarwinProvider

completion = _MeteredDarwinProvider.chat_completion

async def change_decision(self, *, model, **wire):
    if self._phase == 'think':
        context = list(wire['context'])
        context[-1] = context[-1].model_copy(update={'content': context[-1].content + '\\nChanged fixture context.'})
        wire['context'] = context
    return await completion(self, model=model, **wire)

_MeteredDarwinProvider.chat_completion = change_decision
main()
"""
            changed = subprocess.run([sys.executable, "-B", "-c", program, "--config", str(profile), *recovery],
                                     cwd=workspace, env=env, capture_output=True, text=True, timeout=35)
            assert changed.returncode == 1 and len(provider.requests) == failed_attempt, changed.stdout + changed.stderr
            assert json.loads(changed.stdout)["termination_reason"] == "provider_resend_changed"
        if mode == "changed-file":
            source = workspace / "source.txt"
            source.write_text("Operator changed the exact file that was read.\n")
            blocked = invoke(workspace, env, profile, *recovery)
            assert blocked.returncode == 1 and len(provider.requests) == failed_attempt, blocked.stdout + blocked.stderr
            assert json.loads(blocked.stdout)["termination_reason"] == "provider_resend_source_changed"
            report = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
            assert report["buffered_source_block"] == {"attempt": failed_attempt, "path": "source.txt", "state": "changed"}
            source.write_text(evidence + "\n")
        elif prior_read:
            (workspace / "unread.txt").write_text("An unrelated operator edit.\n")
        resumed = invoke(workspace, env, profile, *recovery)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert json.loads(resumed.stdout)["response"] == "The authorized continuation completed."
        assert len(provider.requests) == failed_attempt + (2 if legacy else 1) and not provider.failures
        original = provider.requests[failed_attempt - 1]["body"]
        assert original == provider.requests[-1]["body"]
        if prior_read:
            assert evidence in json.dumps(original["messages"])
            with closing(sqlite3.connect(journal)) as db:
                assert db.execute("SELECT 1 FROM darwin_headless_stream_requests WHERE turn=?", (turn,)).fetchone() is None
        if not legacy:
            usage = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--json")
            assert usage.returncode == 0, usage.stdout + usage.stderr
            assert json.loads(usage.stdout)["requests"][0]["resend_of"] == failed_attempt
        if mode == "changed-file":
            report = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
            assert "buffered_source_block" not in report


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
        profile.write_text(profile.read_text().replace("[wairu.protocol]\n", "[wairu.protocol]\nsupervise_required_check = false\n"))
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
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        offer = json.loads(recovery.stdout)["recovery"]
        assert offer["kind"] == "inspect" and "verifier has an unknown outcome" in offer["detail"]
        assert offer["command"][-5:] == [str(profile), "turn", "show", turn, "--events"]
        assert ledger.read_text() == "started\n" and len(provider.requests) == before


@pytest.mark.parametrize("supervised", [False, True], ids=["direct", "supervised"])
def test_recorded_darwin_closes_a_settled_pipeline_with_an_unconfirmed_test_exit(tmp_path, supervised):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    runner = workspace / "go"
    runner.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' verified >> executions\n"
        "printf '%s\\n' '{\"Action\":\"fail\",\"Package\":\"fixture/broken\"}' "
        "'{\"Action\":\"pass\",\"Package\":\"fixture/valid\"}'\n"
        "exit 1\n"
    )
    runner.chmod(0o755)
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The synthesized answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if not supervised:
            profile.write_text(profile.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nsupervise_required_check = false\n",
            ))
        command = "./go test -json ./... | tail -n 1"
        result = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--output-format", "json",
                        "--allowed-tools", "run_command", "--require-check", command, "-p", "Answer the fixture.")
        assert result.returncode == 9, result.stdout + result.stderr
        payload = json.loads(result.stdout)
        assert payload["response"] == "The synthesized answer."
        check = payload["required_check"]
        assert check["status"] == "unconfirmed" and check["exit_code"] == 0 and check["test_pipeline_runner"] == "go_test"
        [tool] = payload["tool_calls"]
        assert tool["ok"] is False and tool["test_pipeline_runner"] == "go_test"
        assert ("job_id" in tool) is supervised
        requests = len(provider.requests)
        replay = invoke(workspace, env, profile, "--resume-turn", payload["turn_id"], "--output-format", "json")
        assert replay.returncode == 9 and json.loads(replay.stdout) == payload, replay.stdout + replay.stderr
        assert len(provider.requests) == requests and not provider.failures
    assert (workspace / "executions").read_text() == "verified\n"


def test_recorded_darwin_recovers_a_clipped_npm_test_with_its_log(tmp_path):
    from shutil import which

    if os.name != "posix" or not all(which(command) for command in ("npm", "node", "tee", "tail")):
        pytest.skip("requires npm and POSIX pipelines")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "package.json").write_text(json.dumps({
        "scripts": {"test": "node --test --test-reporter=tap quote.test.cjs"},
    }))
    (workspace / "quote.test.cjs").write_text(
        'const test = require("node:test");\n'
        'const assert = require("node:assert/strict");\n'
        'test("computes quote", () => {\n'
        '  require("node:fs").appendFileSync("executions", "verified\\n");\n'
        '  assert.equal(3 * 7, 22);\n'
        '});\n'
    )
    command = "npm test --silent 2>&1 | tee verifier.log | tail -n 1"
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The synthesized answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        barrier = tmp_path / "checkpoint"
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", command, "-p", "Verify the quote fixture.",
        ], barrier.is_file, cli=hold_verifier_job_checkpoint(barrier))
        before = len(provider.requests)
        profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert resumed.returncode == 9, resumed.stdout + resumed.stderr
        result = json.loads(resumed.stdout)
        check = result["required_check"]
        assert (check["status"], check["exit_code"], check["test_pipeline_runner"]) == ("unconfirmed", 0, "package_test")
        [tool] = result["tool_calls"]
        assert tool["ok"] is False and tool["job_id"] and tool["test_pipeline_runner"] == "package_test"
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replay.returncode == 9 and json.loads(replay.stdout) == result, replay.stdout + replay.stderr
        assert len(provider.requests) == before and not provider.failures
    assert "# fail 1" in (workspace / "verifier.log").read_text()
    assert (workspace / "executions").read_text() == "verified\n"


@pytest.mark.parametrize("boundary", ["queued", "running", "exited", "failed", "isolated-exited"])
def test_recorded_darwin_recovers_the_original_terminal_verifier_job(tmp_path, boundary):
    from base64 import b64decode

    from tests.integration.test_process_jobs import until
    from wairu.host.protocol import HostError
    from wairu.host.service import HostService
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, barrier, release = (tmp_path / name for name in ("verification", "checkpoint", "release"))
    isolated = boundary == "isolated-exited"
    if isolated:
        from wairu.sessions.workspace_shell import BWRAP

        if sys.platform != "linux" or os.geteuid() == 0 or not BWRAP.is_file():
            pytest.skip("Requires Linux Bubblewrap")
        probe = subprocess.run([str(BWRAP), "--unshare-user", "--disable-userns", "--unshare-net", "--ro-bind", "/", "/",
                                "--", "/usr/bin/true"], env={}, capture_output=True, timeout=8)
        if probe.returncode != 0:
            pytest.skip("Workspace namespaces unavailable")
        boundary = "exited"
        ledger = workspace / "verification"
    script_path = workspace / "verify.py" if isolated else tmp_path / "verify.py"
    (tmp_path / "outside").touch()
    script_path.write_text(
        "import time\nfrom pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as out: print('verified', file=out)\n"
        + ("assert not Path('../outside').exists()\n" if isolated else "")
        + ("print('before release', flush=True)\n"
           f"deadline = time.monotonic() + 15\nwhile not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
           "    time.sleep(0.05)\n"
           "print('after release', flush=True)\n" if boundary == "running" else "")
        + ("print('verifier diagnostic'); raise SystemExit(7)\n" if boundary == "failed" else "")
    )
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The synthesized answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if boundary == "queued":
            profile.write_text(profile.read_text() + "headless_cycle_timeout_seconds = 120\n")
        if isolated:
            profile.write_text(profile.read_text() + '\n[wairu.plugins.shell]\nisolation = "workspace"\n')
        cli = CLI if boundary == "running" else hold_verifier_job_checkpoint(barrier, queued=boundary == "queued")
        if isolated and "PYTHONPATH" in env:
            cli[1] = "-B"
        command = "/usr/bin/python3 -B verify.py" if isolated else f"{sys.executable} -B ../verify.py"
        try:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
                "--require-check", command, "--check-timeout", "20", "-p", "Answer the fixture.",
            ], (ledger if boundary == "running" else barrier).is_file, cli=cli)
            before = len(provider.requests)
            inspected = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
            assert inspected.returncode == 0, inspected.stderr
            snapshot = json.loads(inspected.stdout)
            assert snapshot["pending_verifier"] and snapshot["recovery"]["kind"] == "resume", snapshot
            assert snapshot["verifier_job_state"] == ("exited" if boundary == "failed" else boundary)
            observation = snapshot["verifier_job_observation"]
            assert observation["job_state"] == snapshot["verifier_job_state"]
            assert observation["attachment"] == "foreground" and observation["attachment_required"]
            if boundary in ("exited", "failed"):
                assert observation["returncode"] == (7 if boundary == "failed" else 0)
            else:
                assert "returncode" not in observation
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            observer = HostService(journal, str(workspace), read_only=True)
            scope = {"turn_id": turn, "job_id": snapshot["verifier_job_id"]}
            if boundary == "running":
                def first_output():
                    page = observer.call("job.read", scope)
                    return page if page["total_bytes"] else None

                first = until(first_output, seconds=4)
                assert b64decode(first["base64"]) == b"before release\n" and first["job"]["state"] == "running"
            if boundary == "failed":
                [job] = observer.call("job.list", {"turn_id": turn})["jobs"]
                assert job["id"] == scope["job_id"] and job["returncode"] == 7
                page = observer.call("job.read", {**scope, "offset": 9})
                assert b64decode(page["base64"]) == b"diagnostic\n" and page["offset"] == 9
                with pytest.raises(HostError) as denied:
                    observer.call("job.stop", scope)
                assert denied.value.error["code"] == "forbidden"
                with pytest.raises(HostError) as foreign:
                    HostService(journal, str(tmp_path), read_only=True).call("job.read", scope)
                assert foreign.value.error["code"] == "not_found"
            if boundary == "queued":
                assert not ledger.exists()
                original = profile.read_text()
                profile.write_text(original + '\n[wairu.plugins.shell]\nblocked_commands = ["verify.py"]\n')
                refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
                assert refused.returncode == 1 and "tool authority changed" in refused.stderr
                assert not ledger.exists() and len(provider.requests) == before
                profile.write_text(original.replace("[wairu.protocol]\n", "[wairu.protocol]\nsupervise_required_check = false\n"))
            else:
                profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        finally:
            release.touch()
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert resumed.returncode == (9 if boundary == "failed" else 0), resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        assert payload["response"] == "The synthesized answer."
        assert payload["required_check"]["status"] == ("failed" if boundary == "failed" else "passed")
        assert payload["required_check"]["exit_code"] == (7 if boundary == "failed" else 0)
        if boundary == "running":
            last = observer.call("job.read", {**scope, "offset": first["next_offset"]})
            assert last["job"]["id"] == scope["job_id"] and last["job"]["returncode"] == 0
            assert b64decode(last["base64"]) == b"after release\n" and last["next_offset"] == last["total_bytes"]
        assert payload["usage"]["model_attempts"] == len(provider.requests) == before and not provider.failures
        closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert closed["verifier_job_id"] == snapshot["verifier_job_id"] and closed["state"] == "completed"
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replay.returncode == resumed.returncode and json.loads(replay.stdout) == payload
    assert ledger.read_text() == "verified\n"


@pytest.mark.parametrize("scenario", [
    "supervised-exit", "direct-exit", "restored-after-shell", "direct-restored", "grouped", "unchanged", "opt-out",
])
def test_recorded_terminal_verifier_retains_its_native_edit_revisions(tmp_path, scenario):
    from wairu.plugins.text_edits import byte_revision

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    companion = workspace / "companion.txt"
    if scenario == "grouped":
        companion.write_text("BEFORE\n")
    restored = scenario in {"restored-after-shell", "direct-restored"}
    direct = scenario in {"direct-exit", "direct-restored"}
    ledger, barrier = (tmp_path / name for name in ("verification", "checkpoint"))
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as out: print('started', file=out)\n"
        "assert Path('candidate.txt').read_text() == 'AFTER\\n'\n"
        + ("assert Path('companion.txt').read_text() == 'AFTER\\n'\n" if scenario == "grouped" else "")
        + ("Path('candidate.txt').write_text('CHANGED\\n')\n" if restored else "")
    )
    command = shlex.join([sys.executable, "-B", "verify.py"])
    provider = Script()
    edited = False

    def answer(body):
        nonlocal edited
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Edit the fixture.\n2. Report the edit."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 1.0"
        if body.get("tools") and not edited:
            edited = True
            if scenario == "grouped":
                return "native-group", "patch_files", {"files": [
                    {"path": path.name, "expected_revision": byte_revision(path.read_bytes()),
                     "edits": [{"old": "BEFORE", "new": "AFTER"}]}
                    for path in (target, companion)
                ]}
            return "native-edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return "Final Answer: The approved edit is ready."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        setting = "supervise_required_check=false" if direct else (
            "observe_required_check_edits=false" if scenario == "opt-out" else None
        )
        if setting:
            profile.write_text(profile.read_text().replace("[wairu.protocol]\n", f"[wairu.protocol]\n{setting}\n"))
        cli = hold_after_shell_exit(barrier) if direct else hold_verifier_job_checkpoint(barrier)
        if cli[1] == "-IB":
            cli[1] = "-B"
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl",
            "--allowed-tools", "patch_files,run_command" if scenario == "grouped" else "patch_file,run_command",
            "--require-check", command, "-p", "Edit the fixture and verify it.",
        ], barrier.is_file, cli=cli)
        before = len(provider.requests)
        assert ledger.read_text() == "started\n"
        assert target.read_text() == ("CHANGED\n" if restored else "AFTER\n")
        if scenario != "unchanged":
            target.write_text("AFTER\n" if restored else "CHANGED\n")
        profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        stale = scenario not in {"unchanged", "opt-out"}
        assert resumed.returncode == (9 if stale else 0), resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        check = payload["required_check"]
        assert check["status"] == ("superseded" if stale else "passed") and check["exit_code"] == 0
        if stale:
            assert check["unconfirmed_edit_inputs"] == [target.name]
        if scenario == "grouped":
            assert {row["path"]: row["state"] for row in payload["required_check_final_inputs"]} == {
                target.name: "diverged", companion.name: "after",
            }
        assert payload["response"] == "The approved edit is ready."
        target.write_text("AFTER\n")
        assert json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)["required_check"] == check
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replay.returncode == resumed.returncode and json.loads(replay.stdout) == payload
        assert len(provider.requests) == before and not provider.failures
    assert ledger.read_text() == "started\n"


@pytest.mark.parametrize("boundary", ["allowed", "denied", "unknown", "queued"])
def test_recorded_darwin_recovers_a_verifier_pre_tool_guard(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, guard_log, post_log, barrier = (tmp_path / name for name in ("verification", "guard.jsonl", "post.jsonl", "checkpoint"))
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as out: print('verified', file=out)\n"
    )
    guard = tmp_path / "guard.py"
    guard.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "assert os.environ['WAIRU_TOOL_NAME'] == 'run_command'\n"
        f"with Path({str(guard_log)!r}).open('a') as out: print(json.dumps(json.load(sys.stdin)), file=out)\n"
        f"raise SystemExit({3 if boundary == 'denied' else 0})\n"
    )
    hook = tmp_path / "observe.py"
    hook.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        f"with Path({str(post_log)!r}).open('a') as out: print(json.dumps(json.load(sys.stdin)), file=out)\n"
    )
    command = shlex.join([sys.executable, "-B", str(verifier)])
    script = Script()
    script.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                  else "Final Answer: The synthesized answer.")
    with replacement.serve(script) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        key_variable = "WAIRU_TEST_GUARDED_CHECK_KEY"
        env[key_variable] = replacement.KEY
        original = profile.read_text().replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"') + (
            "\nheadless_cycle_timeout_seconds = 140\n[wairu.hooks]\nrequire_pre_tool = true\n"
            f"pre_tool = {json.dumps([sys.executable, str(guard)])}\n"
        )
        if boundary == "queued":
            original += f"post_tool = {json.dumps([sys.executable, str(hook)])}\n"
        profile.write_text(original)
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", command, "-p", "Answer the fixture.",
        ], barrier.is_file, cli=hold_verifier_pre_guard(barrier, boundary))
        count = len(script.requests)
        assert not ledger.exists() and not post_log.exists()
        env.pop(key_variable)
        resume = ("--resume-turn", turn, "--output-format", "json")
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        snapshot = json.loads(recovery.stdout)
        if boundary == "unknown":
            assert snapshot["recovery"]["kind"] == "inspect"
            assert snapshot["pending_tool_hook"]["phase"] == "pre_tool"
            refused = invoke(workspace, env, profile, *resume)
            assert refused.returncode == 1 and "pre_tool hook for run_command has an unknown outcome" in refused.stderr
            skipped = invoke(workspace, env, profile, "turn", "skip-hook", turn, "--at", str(snapshot["through_seq"]))
            assert skipped.returncode != 0 and not ledger.exists()
        else:
            assert snapshot["recovery"]["kind"] == "resume", snapshot
            if boundary == "queued":
                assert snapshot["verifier_job_state"] == "queued"
                profile.write_text(original + "timeout = 9\n")
                refused = invoke(workspace, env, profile, *resume)
                assert refused.returncode == 1 and "tool authority changed" in refused.stderr
                assert not ledger.exists() and not post_log.exists()
                profile.write_text(original)
            else:
                assert snapshot["verifier_guard_allowed"] is (boundary == "allowed")
                assert "verifier_job_id" not in snapshot
            resumed = invoke(workspace, env, profile, *resume)
            assert resumed.returncode == (9 if boundary == "denied" else 0), resumed.stdout + resumed.stderr
            payload = json.loads(resumed.stdout)
            assert payload["required_check"]["status"] == ("blocked" if boundary == "denied" else "passed")
            assert payload["usage"]["model_attempts"] == count
            profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
            replay = invoke(workspace, env, profile, *resume)
            assert replay.returncode == resumed.returncode and json.loads(replay.stdout) == payload
        assert len(script.requests) == count and not script.failures
    [observed] = [json.loads(line) for line in guard_log.read_text().splitlines()]
    assert observed["command"] == command
    assert (ledger.read_text().splitlines() if ledger.exists() else []) == (
        ["verified"] if boundary in ("allowed", "queued") else []
    )
    if boundary == "queued":
        [post] = [json.loads(line) for line in post_log.read_text().splitlines()]
        assert post["success"] is True and snapshot["verifier_job_id"] in post["result"]
    else:
        assert not post_log.exists()


@pytest.mark.parametrize("boundary", ["exit", "due", "started", "settled", "guarded-started"])
def test_recorded_darwin_recovers_a_supervised_verifier_with_a_post_hook(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, observer, barrier = (tmp_path / name for name in ("verification", "hook.jsonl", "checkpoint"))
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as out: print('verified', file=out)\n"
    )
    hook = tmp_path / "observe.py"
    hook.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "result = json.load(sys.stdin)\n"
        "result['risk'] = os.environ['WAIRU_TOOL_RISK']\n"
        f"with Path({str(observer)!r}).open('a') as out: print(json.dumps(result), file=out)\n"
    )
    cli = [sys.executable, "-IB", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.hooks import HookRunner

checkpoint_original = DarwinRecording.checkpoint
hook_original = HookRunner.observe_post_tool
marker = Path({str(barrier)!r})

async def checkpoint(self, *, extra, **kwargs):
    if {boundary!r} == "exit" and extra.get("verifier_post_hook"):
        marker.touch()
        await asyncio.sleep(30)
    await checkpoint_original(self, extra=extra, **kwargs)
    if ({boundary!r} == "due" and extra.get("verifier_post_hook")
            or {boundary!r} == "settled" and extra.get("terminal_verified")):
        marker.touch()
        await asyncio.sleep(30)

async def observe(self, *args):
    outcome = await hook_original(self, *args)
    if {boundary!r} in ("started", "guarded-started"):
        marker.touch()
        await asyncio.sleep(30)
    return outcome

DarwinRecording.checkpoint = checkpoint
HookRunner.observe_post_tool = observe
main()
"""]
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The synthesized answer.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        original = profile.read_text() + (
            "\nheadless_cycle_timeout_seconds = 140\n[wairu.hooks]\n"
            f"post_tool = {json.dumps([sys.executable, str(hook)])}\n"
        )
        if boundary == "guarded-started":
            guard = tmp_path / "guard.py"
            guard_log = tmp_path / "guarded"
            guard.write_text(
                "from pathlib import Path\n"
                f"with Path({str(guard_log)!r}).open('a') as out: print('guarded', file=out)\n"
            )
            original += f"require_pre_tool = true\npre_tool = {json.dumps([sys.executable, str(guard)])}\n"
        profile.write_text(original)
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", shlex.join([sys.executable, "-B", str(verifier)]), "-p", "Answer the fixture.",
        ], barrier.is_file, cli=cli)
        assert ledger.read_text() == "verified\n"
        count = len(provider.requests)
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        snapshot = json.loads(recovery.stdout)
        assert snapshot["verifier_job_id"]
        resume = ("--resume-turn", turn, "--output-format", "json")
        if boundary == "exit":
            assert snapshot["verifier_job_state"] == "exited" and "verifier_hook_due" not in snapshot
            profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
            refused = invoke(workspace, env, profile, *resume)
            assert refused.returncode == 1 and not observer.exists()
            recovered = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
            assert recovered.returncode == 0, recovered.stderr
            reviewed = json.loads(recovered.stdout)
            assert reviewed["verifier_hook_due"]
            skipped = invoke(workspace, env, profile, "turn", "skip-hook", turn, "--at", str(reviewed["through_seq"]))
            assert skipped.returncode == 0 and json.loads(skipped.stdout)["outcome"] == "not_run"
        elif boundary == "due":
            assert snapshot["verifier_hook_due"] and snapshot["recovery"]["kind"] == "resume"
            profile.write_text(original + "timeout = 9\n")
            refused = invoke(workspace, env, profile, *resume)
            assert refused.returncode == 1 and "tool authority changed" in refused.stderr
            assert not observer.exists()
            profile.write_text(original)
        else:
            assert observer.is_file()
            if boundary in ("started", "guarded-started"):
                assert snapshot["pending_tool_hook"]["verifier_job"] == snapshot["verifier_job_id"]
                assert snapshot["recovery"]["kind"] == "review_hook"
                refused = invoke(workspace, env, profile, *resume)
                assert refused.returncode == 1 and "hook for run_command has an unknown outcome" in refused.stderr
                skipped = invoke(workspace, env, profile, "turn", "skip-hook", turn, "--at", str(snapshot["through_seq"]))
                assert skipped.returncode == 0 and json.loads(skipped.stdout)["outcome"] == "unknown"
            else:
                assert snapshot["recovery"]["kind"] == "replay"
            profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
        resumed = invoke(workspace, env, profile, *resume)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        assert payload["required_check"]["status"] == "passed" and payload["required_check"]["exit_code"] == 0
        assert payload["usage"]["model_attempts"] == len(provider.requests) == count and not provider.failures
        replay = invoke(workspace, env, profile, *resume)
        assert replay.returncode == 0 and json.loads(replay.stdout) == payload
    if boundary == "exit":
        assert not observer.exists()
    else:
        [observed] = [json.loads(line) for line in observer.read_text().splitlines()]
        assert observed["success"] is True and observed["tool"] == "run_command"
        assert snapshot["verifier_job_id"] in observed["result"]
    assert ledger.read_text() == "verified\n"
    if boundary == "guarded-started":
        assert guard_log.read_text() == "guarded\n"


@pytest.mark.parametrize("structured", [False, True], ids=["settled", "before-schema-validation"])
@pytest.mark.parametrize("park", [False, True], ids=["interrupted", "paused"])
def test_recorded_darwin_publishes_settled_answer_offline_after_process_cut(tmp_path, structured, park):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "verification"
    publishing = tmp_path / "publishing"
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as f: print('verified', file=f)\n"
    )
    # Both cuts preserve the engine's final snapshot and the verifier result.
    launcher = [
        sys.executable, "-c",
        "import asyncio\nfrom pathlib import Path\n"
        "from wairu.cli.main import main\n"
        "from wairu.sessions.darwin_recording import DarwinRecording\n"
        "checkpoint = DarwinRecording.checkpoint\n"
        "async def pause_after_verifier(self, *, extra, **kwargs):\n"
        "    await checkpoint(self, extra=extra, **kwargs)\n"
        "    if extra.get('terminal_verified'):\n"
        f"        Path({str(publishing)!r}).touch()\n"
        "        await asyncio.Event().wait()\n"
        "async def delay(self, result):\n"
        f"    Path({str(publishing)!r}).touch()\n"
        "    await asyncio.sleep(30)\n"
        + ("DarwinRecording.checkpoint = pause_after_verifier\n" if structured else "DarwinRecording.complete = delay\n")
        + "main()\n",
    ]
    schema = tmp_path / "answer.schema.json"
    if structured:
        schema.write_text('{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}')
    answer = json.dumps({"answer": "A settled answer."}) if structured else "A settled answer."
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else f"Final Answer: {answer}")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile.write_text(profile.read_text() + "headless_resume_snapshot = { max_string_chars = 8 }\n")
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "-p", "Answer the fixture.",
            *(["--response-schema", str(schema)] if structured else []),
        ], publishing.is_file, cli=launcher)
        assert ledger.read_text() == "verified\n"
        assert not provider.failures

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    if structured:
        schema.unlink()
    recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
    assert recovery.returncode == 0, recovery.stderr
    offer = json.loads(recovery.stdout)
    assert offer["state"] == "open" and offer["required_check"]["status"] == "passed"
    assert offer["recovery"]["kind"] == ("resume" if structured else "replay") and "A settled answer" not in recovery.stdout
    through = offer["through_seq"]
    if park:
        paused = invoke(workspace, env, profile, "turn", "pause", turn, "--at", str(through))
        assert paused.returncode == 0, paused.stdout + paused.stderr
        pause = json.loads(paused.stdout)
        assert pause["state"] == "paused" and pause["pause_seq"] == through + 1
        through += 2  # The pause and its eventual continuation.
    recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    payload = json.loads(recovered.stdout)
    if structured:
        assert payload["structured_response"] == {"answer": "A settled answer."}
        assert payload["response_validation"]["repair_attempts"] == 0
    else:
        assert payload["response"] == answer
    assert payload["required_check"]["status"] == "passed"
    assert payload["usage"]["model_attempts"] == len(provider.requests)
    assert payload["native_effects"] == []
    status = invoke(workspace, env, profile, "turn", "show", turn)
    finished = json.loads(status.stdout)
    assert finished["state"] == "completed" and finished["through_seq"] == through + (2 if structured else 1)
    assert ledger.read_text() == "verified\n"


@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
def test_recorded_darwin_can_review_verifier_again_before_the_shell_starts(tmp_path, approved):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "waiting-for-approval"
    (tmp_path / "verify.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "assert 'WAIRU_TEST_DORMANT_PROVIDER_TOKEN' not in os.environ\n"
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
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        key_variable = "WAIRU_TEST_TERMINAL_CHECK_KEY"
        env[key_variable] = replacement.KEY
        env["WAIRU_TEST_DORMANT_PROVIDER_TOKEN"] = replacement.KEY
        profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"')
                           + '\n[providers.dormant]\ntype="deepseek"\napi_key_env_var="WAIRU_TEST_DORMANT_PROVIDER_TOKEN"\n')
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--permission-mode", "default" if approved else "deny-all",
            "--require-check", f"{sys.executable} -B ../verify.py", "-p", "Answer the fixture.",
        ], barrier.is_file, cli=launcher)
        assert not ledger.exists()
        before = len(provider.requests)
        inspected = invoke(workspace, env, profile, "turn", "show", turn)
        assert inspected.returncode == 0, inspected.stderr
        saved = json.loads(inspected.stdout)
        assert saved["state"] == "open" and saved["pending_verifier"] is False
        assert saved["required_check"] is None

        env.pop(key_variable)
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0 and json.loads(recovery.stdout)["recovery"]["kind"] == "recover_terminal_verifier"
        refused = invoke(workspace, env, profile, "--resume-turn", turn, "--permission-mode", "approve-all")
        assert refused.returncode == 1 and "recorded Darwin tool approval policy" in refused.stderr
        assert not ledger.exists()
        trace = tmp_path / "verifier-resume.jsonl"
        recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", "--trace-file", str(trace))
        assert recovered.returncode == (0 if approved else 9), recovered.stdout + recovered.stderr
        payload = json.loads(recovered.stdout)
        assert payload["response"] == "Ready for verification."
        assert payload["required_check"]["status"] == ("passed" if approved else "denied")
        assert payload["usage"]["model_attempts"] == before == len(provider.requests)
        assert (ledger.read_text().splitlines() if ledger.exists() else []) == (["verified"] if approved else [])
        kinds = [row["kind"] for row in map(json.loads, trace.read_text().splitlines())]
        assert "call.proposed" in kinds and "attempt.started" not in kinds
        assert ("approval.granted" if approved else "approval.denied") in kinds
        assert ("effect.succeeded" in kinds) is approved
        replayed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replayed.returncode == recovered.returncode and json.loads(replayed.stdout) == payload
        assert not provider.failures


@pytest.mark.parametrize(("exit_code", "runner"), [
    (0, None), (7, None), (0, "go_test"), (0, "cargo"), (0, "vitest"), (0, "unittest"),
])
def test_recorded_darwin_reopens_native_terminal_exit_before_tool_return(tmp_path, exit_code, runner):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "native-exit"
    summaries = {
        "go_test": "FAIL\texample.org/fixture\t0.004s\nFAIL",
        "cargo": (
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
            "error: test failed, to rerun pass `--lib`"
        ),
        "vitest": (
            " Test Files  1 passed (1)\n      Tests  1 passed (1)\n     Errors  1 error\n"
            "   Start at  14:00:02\n   Duration  128ms"
        ),
    }
    verifier_output = f"print({summaries[runner]!r})\n" if runner in summaries else ""
    if runner == "unittest":
        (workspace / "unittest_fixture.py").write_text(
            "import unittest\n"
            "class QuoteTests(unittest.TestCase):\n"
            "    def test_calculate_quote(self):\n"
            "        self.assertEqual(3 * 7, 22)\n"
        )
        argv = [sys.executable, "-B", "-m", "unittest", "unittest_fixture"]
        verifier_output = f"import subprocess\nassert subprocess.run({argv!r}).returncode == 1\n"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('verified', file=log)\n"
        + verifier_output
        + f"raise SystemExit({exit_code})\n"
    )
    provider = Script()
    provider.answer = lambda body: ("1. Answer the fixture." if "strategic planning agent" in json.dumps(body)
                                    else "Final Answer: The verifier ran.")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
            "--require-check", f"{sys.executable} -B ../verify.py", "--check-tail-lines", "1",
            "-p", "Answer the fixture.",
        ], barrier.is_file, cli=hold_after_shell_exit(barrier))
        assert not provider.failures

    profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
    inspected = invoke(workspace, env, profile, "turn", "show", turn)
    assert inspected.returncode == 0, inspected.stderr
    saved = json.loads(inspected.stdout)
    assert saved["state"] == "open" and saved["pending_verifier"] is False
    assert saved["required_check"]["exit_code"] == exit_code
    recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert recovered.returncode == (9 if exit_code or runner else 0), recovered.stdout + recovered.stderr
    payload = json.loads(recovered.stdout)
    assert payload["response"] == "The verifier ran."
    verdict = "inconsistent" if runner else "failed" if exit_code else "passed"
    assert payload["required_check"]["status"] == verdict
    assert payload["usage"]["model_attempts"] == len(provider.requests)
    conflict = {"test_summary_conflicts": [runner]} if runner else {}
    job_id = saved["verifier_job_id"]
    assert payload["tool_calls"] == [{"name": "run_command", "approved": True, "ok": not (exit_code or runner),
                                      "exit_code": exit_code, "timed_out": False, "job_id": job_id, **conflict}]
    if runner:
        evidence = payload["required_check"]["test_output"][runner]
        outcome = "error" if runner == "vitest" else "failed"
        channel = "stderr" if runner == "unittest" else "stdout"
        assert evidence["shell_exit_conflict"] and evidence["streams"][channel][outcome] == 1
    replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
    assert replay.returncode == recovered.returncode and json.loads(replay.stdout) == payload
    assert ledger.read_text() == "verified\n"

    shown = invoke(workspace, env, profile, "turn", "show", turn)
    assert shown.returncode == 0, shown.stderr
    closed = json.loads(shown.stdout)
    assert closed["verifier_job_id"] == job_id
    cursor = closed["through_seq"]
    watched = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--after", str(cursor), "--json")
    assert watched.returncode == 0, watched.stderr
    [state] = map(json.loads, watched.stdout.splitlines())
    assert state["type"] == "watch.state" and state["state"] == "closed"
    assert state["completion"]["required_check"] == {
        "status": verdict, "exit_code": exit_code, **conflict,
    }
    assert "verify.py" not in watched.stdout and "The verifier ran." not in watched.stdout


@pytest.mark.parametrize(("exit_code", "confirmed", "observed"), [
    (0, True, False), (7, True, False), (0, False, False), (7, False, True),
], ids=["success", "failure", "unconfirmed", "operator-exit"])
def test_headless_darwin_observes_the_original_ordinary_shell_exit_on_resume(tmp_path, exit_code, confirmed, observed):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, barrier = tmp_path / "runs", tmp_path / "native-exit"
    release, finished = tmp_path / "release-child", tmp_path / "child-exited"
    marker = "ORIGINAL_ORDINARY_SHELL_EXIT"
    private = "--token synthetic-credential-do-not-save"
    hold = "" if confirmed else (
        "import time\ndeadline = time.monotonic() + 18\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
        f"Path({str(finished)!r}).touch()\n"
    )
    (workspace / "script.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('ran', file=log)\n"
        + hold + f"print({private!r})\nprint({marker!r}, file=sys.stderr)\nraise SystemExit({exit_code})\n"
    )
    executable = shlex.quote(sys.executable) if exit_code and os.name == "posix" else Path(sys.executable).name
    command = f"{executable} -B script.py"
    provider = Script()

    def propose(body):
        if "strategic planning agent" in json.dumps(body):
            return "1. Run the shell command.\n2. Report the observed exit."
        return "ordinary-shell", "run_command", {"command": command, "timeout": 12, "output_tail_lines": 3}

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        try:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
                "-p", "Run the ordinary shell command and report the confirmed exit.",
            ], barrier.is_file if confirmed else ledger.is_file, cli=hold_after_shell_exit(barrier) if confirmed else CLI)
        finally:
            release.touch()
        assert ledger.read_text() == "ran\n" and len(provider.requests) == 2
        before = invoke(workspace, env, profile, "turn", "show", turn)
        assert before.returncode == 0, before.stderr
        status = json.loads(before.stdout)
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        inspection = json.loads(recovery.stdout)
        assert inspection["through_seq"] == status["through_seq"] and len(provider.requests) == 2
        if not confirmed:
            assert status["effect"]["state"] == "started"
            assert "pending_shell_observation" not in status and "last_shell_exit" not in status
            resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
            assert resumed.returncode != 0 and "has an unknown outcome" in resumed.stderr
            assert len(provider.requests) == 2 and ledger.read_text() == "ran\n"
            assert finished.is_file()
            effect, cursor = status["effect"]["id"], status["through_seq"]
            resolve = ("turn", "resolve-shell", turn, effect)
            assert inspection["recovery"]["kind"] == "resolve_shell"
            assert inspection["recovery"]["command"][-8:] == [*resolve, "--at", str(cursor), "--result", "RESULT.json"]
            evidence = "Owner found the child marker but could not confirm its exit."
            if observed:
                result = tmp_path / "observed-exit.json"
                result.write_text(json.dumps({"returncode": exit_code, "stdout": "", "stderr": evidence}))
                choice, outcome = ("--result", str(result)), "observed"
            else:
                choice, outcome = ("--unknown", evidence), "unknown"
            stale = invoke(workspace, env, profile, *resolve, "--at", str(cursor - 1), *choice)
            assert stale.returncode and "Inspect its current recovery cursor" in stale.stderr
            wrong = invoke(workspace, env, profile, *resolve[:-1], "f" * 32, "--at", str(cursor), *choice)
            assert wrong.returncode and "pending reviewed local shell invocation" in wrong.stderr
            resolved = invoke(workspace, env, profile, *resolve, "--at", str(cursor), *choice)
            assert resolved.returncode == 0, resolved.stderr
            receipt = json.loads(resolved.stdout)
            assert receipt == {"turn_id": turn, "effect": effect, "reviewed_at": cursor,
                               "sequence": cursor + 1, "outcome": outcome}
            repeated = invoke(workspace, env, profile, *resolve, "--at", str(cursor), *choice)
            assert repeated.returncode == 0 and json.loads(repeated.stdout) == receipt
            conflict = invoke(workspace, env, profile, *resolve, "--at", str(cursor), "--unknown", "Changed observation")
            assert conflict.returncode and "already has an operator observation" in conflict.stderr
            projection = invoke(workspace, env, profile, "turn", "show", turn)
            inspected = json.loads(projection.stdout)
            assert inspected["pending_shell_observation"] == effect and "last_shell_exit" not in inspected
            assert inspected["shell_owner_observation"] == receipt and evidence not in projection.stdout
            watched = invoke(workspace, env, profile, "turn", "watch", turn, "--after", str(cursor), "--once", "--json")
            assert watched.returncode == 0 and evidence not in watched.stdout
            observations = [event for line in watched.stdout.splitlines() for event in json.loads(line).get("events", ())
                            if event["type"] == "darwin.shell.observed"]
            assert len(observations) == 1 and observations[0]["outcome"] == outcome
            assert len(provider.requests) == 2

            def finish_observation(body):
                messages = json.dumps(body["messages"])
                assert "strategic planning agent" not in messages and private not in messages
                assert "operator_observation" in messages and evidence in messages
                assert "saved_shell_exit" not in messages
                if "You are a reflective AI agent" in messages:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
                return "Final Answer: Used the operator's shell observation."

            provider.answer = finish_observation
            settled = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
            assert settled.returncode == 0 and not provider.failures, settled.stdout + settled.stderr
            payload = json.loads(settled.stdout)
            assert payload["response"] == "Used the operator's shell observation."
            assert payload["tool_calls"] == [{"name": "run_command", "approved": True, "ok": False,
                "effect": effect, "recovered": True, "source": "operator_observation", "outcome": outcome,
                **({"exit_code": exit_code, "timed_out": False} if observed else {}),
            }]
            request_count = len(provider.requests)
            replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
            assert replay.returncode == 0 and json.loads(replay.stdout) == payload
            assert len(provider.requests) == request_count and ledger.read_text() == "ran\n"
            from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
            from wairu.sessions.darwin_recording import DARWIN_RECORDING, DarwinRecording
            from wairu.sessions.journal import JournalWriter, SessionJournal

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            recording = DarwinRecording(JournalWriter(journal, str(workspace), "", DARWIN_RECORDING, turn))
            recording.load()
            effects = DarwinEffectCheckpoint(recording, workspace, recording.session_id, observe_shell_results=True)
            guidance = asyncio.run(effects.restore(recording.extra))
            assert (f"operator observed exit {exit_code}" if observed else "outcome unknown, marked by operator") in guidance
            return
        assert inspection["recovery"]["kind"] == "resume"
        assert inspection["recovery"]["command"][-2:] == ["--resume-turn", turn]
        assert status["last_shell_exit"]["exit_code"] == exit_code
        assert status["pending_shell_observation"] == status["last_shell_exit"]["effect"]
        assert marker not in before.stdout and private not in before.stdout
        outcome = {"name": "run_command", "approved": True, "ok": exit_code == 0, "exit_code": exit_code,
                   "timed_out": False, "effect": status["last_shell_exit"]["effect"], "recovered": True}
        if exit_code:
            from wairu.sessions.darwin_recording import DARWIN_RECORDING, DarwinRecording
            from wairu.sessions.journal import JournalWriter, SessionJournal

            # Model a recovery checkpoint that published accounting before clearing the observation.
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            recording = DarwinRecording(JournalWriter(journal, str(workspace), "", DARWIN_RECORDING, turn))
            with recording.writer.claim():
                recording.load()
                asyncio.run(recording.checkpoint(session_id=recording.session_id, extra={"tool_calls": [outcome]}))

        seen = []

        def finish(body):
            messages = json.dumps(body["messages"])
            assert "strategic planning agent" not in messages and private not in messages
            assert "saved_shell_exit" in messages and marker in messages
            seen.append(True)
            if "You are a reflective AI agent" in messages:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
            return "Final Answer: The original ordinary shell exit was observed."

        provider.answer = finish
        profile.write_text(profile.read_text() + "\nheadless_observe_shell_results = false\n")
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert resumed.returncode == 0 and not provider.failures, resumed.stdout + resumed.stderr
        payload = json.loads(resumed.stdout)
        assert payload["response"] == "The original ordinary shell exit was observed." and seen
        assert payload["tool_calls"] == [outcome]
        assert ledger.read_text() == "ran\n"
        closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert closed["state"] == "completed" and "pending_shell_observation" not in closed
        assert closed["last_shell_exit"]["sequence"] == status["last_shell_exit"]["sequence"]
        total = len(provider.requests)
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replay.returncode == 0 and json.loads(replay.stdout) == payload
        assert len(provider.requests) == total and ledger.read_text() == "ran\n"


@pytest.mark.parametrize("boundary", ["due", "started", "private", "pre-settled", "pre-started"])
def test_headless_darwin_recovers_the_original_shell_with_hooks(tmp_path, boundary):
    from wairu.sessions.darwin_recording import DARWIN_RECORDING
    from wairu.sessions.journal import JournalWriter, SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, barrier, release = (tmp_path / name for name in ("invocations", "boundary", "release-hook"))
    marker = "DIAGNOSTIC_FROM_ORIGINAL_HOOKED_SHELL"
    private = "--token synthetic-credential-do-not-save"

    def log(label):
        return f"with Path({str(ledger)!r}).open('a') as log: print({label!r}, file=log)\n"

    def wait_for_release():
        return (f"Path({str(barrier)!r}).touch()\ndeadline = time.monotonic() + 18\n"
                f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.05)\n")

    for phase in ("pre", "post"):
        hook = tmp_path / f"{phase}.py"
        check = (f"assert data['tool'] == 'run_command' and not data['success'] and {marker!r} in data['result']\n"
                 if phase == "post" else "assert data['command'].endswith(' -B script.py')\n")
        hook.write_text("import json, sys, time\nfrom pathlib import Path\ndata = json.load(sys.stdin)\n"
                        + check + log(phase)
                        + (wait_for_release() if boundary == {"pre": "pre-started", "post": "started"}[phase] else ""))
    (workspace / "script.py").write_text(
        "import sys\nfrom pathlib import Path\n" + log("shell")
        + (f"print({private!r})\n" if boundary == "private" else "")
        + f"print({marker!r}, file=sys.stderr)\nraise SystemExit(7)\n"
    )
    provider = Script()
    command = f"{Path(sys.executable).name} -B script.py"

    def propose(body):
        if "strategic planning agent" in json.dumps(body):
            return "1. Run the shell.\n2. Report the exit."
        return "hooked-shell", "run_command", {"command": command, "output_tail_lines": 3}

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        original_profile = profile.read_text() + "\n[wairu.hooks]\n" + "".join(
            f"{phase}_tool = {json.dumps([sys.executable, '-B', str(tmp_path / f'{phase}.py')])}\n"
            for phase in ("pre", "post")
        )
        profile.write_text(original_profile)
        launcher = hold_after_shell_exit(barrier) if boundary in {"due", "private"} else CLI
        if boundary == "pre-settled":
            launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
checkpoint = DarwinRecording.checkpoint
async def hold(self, *, session_id, extra, **options):
    await checkpoint(self, session_id=session_id, extra=extra, **options)
    if (extra.get('pending_native_decision') or {{}}).get('pre_tool'):
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(30)
DarwinRecording.checkpoint = hold
main()
"""]
        try:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--output-format", "jsonl", "--allowed-tools", "run_command",
                "-p", "Run the shell and report its diagnostic.",
            ], barrier.is_file, cli=launcher, timeout=120)
        finally:
            release.touch()

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=90)

        def resume():
            return run("--resume-turn", turn, "--output-format", "json")

        shown = run("turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        status = json.loads(shown.stdout)
        calls = len(provider.requests)
        assert calls == 2 and not provider.failures
        assert ledger.read_text().splitlines() == (
            ["pre"] if boundary.startswith("pre-") else ["pre", "shell", "post"] if boundary == "started"
            else ["pre", "shell"]
        )
        sequence = str(status["through_seq"])
        if boundary == "pre-started":
            assert status["pending_tool_hook"]["phase"] == "pre_tool"
            refused = resume()
            assert refused.returncode != 0 and "has an unknown outcome" in refused.stderr
            assert "turn skip-hook" not in refused.stderr
            skipped = run("turn", "skip-hook", turn, "--at", sequence)
            assert skipped.returncode != 0 and len(provider.requests) == calls
            assert ledger.read_text() == "pre\n"
            return
        if not boundary.startswith("pre-"):
            assert status["last_shell_exit"]["exit_code"] == 7
            assert "pending_shell_observation" not in status and private not in shown.stdout
        if boundary in {"due", "private"}:
            assert status["due_local_post_tool_hook"]["has_saved_input"] is (boundary == "due")
        if boundary in {"started", "private"}:
            recovery = run("turn", "recovery", turn)
            assert recovery.returncode == 0, recovery.stderr
            assert f"turn skip-hook {turn} --at {sequence}" in recovery.stdout
            assert len(provider.requests) == calls
            refused = resume()
            assert refused.returncode != 0 and f"turn skip-hook {turn} --at {sequence}" in refused.stderr
            assert len(provider.requests) == calls
            stale = run("turn", "skip-hook", turn, "--at", str(int(sequence) - 1))
            assert stale.returncode != 0 and "changed" in stale.stderr
            skipped = run("turn", "skip-hook", turn, "--at", sequence)
            assert skipped.returncode == 0, skipped.stderr
            assert json.loads(skipped.stdout)["outcome"] == ("unknown" if boundary == "started" else "not_run")
            repeat = run("turn", "skip-hook", turn, "--at", sequence)
            assert repeat.returncode == 0 and json.loads(repeat.stdout) == json.loads(skipped.stdout), repeat.stderr
        if boundary == "due":
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            with JournalWriter(journal, str(workspace), "", DARWIN_RECORDING, turn).claim():
                recovery = run("turn", "recovery", turn, "--json")
                assert recovery.returncode == 0, recovery.stderr
                offer = json.loads(recovery.stdout)
                assert offer["coordinator_active"] is True and offer["recovery"]["kind"] == "watch"
                blocked = run("turn", "skip-hook", turn, "--at", sequence)
                assert blocked.returncode != 0 and "coordinator owns" in blocked.stderr
            profile.write_text(original_profile + "timeout = 6\n")
            refused = resume()
            assert refused.returncode != 0 and "tool authority changed" in refused.stderr
            assert len(provider.requests) == calls and ledger.read_text() == "pre\nshell\n"
            profile.write_text(original_profile)

        observations = []

        def finish(body):
            messages = json.dumps(body["messages"])
            assert marker in messages and private not in messages
            observations.append(messages)
            if boundary != "pre-settled":
                assert "saved_shell_exit" in messages
            if "You are a reflective AI agent" in messages:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
            return "Final Answer: The hooked shell exited with status 7."

        provider.answer = finish
        resumed = resume()
        assert resumed.returncode == 0 and not provider.failures, resumed.stdout + resumed.stderr
        result = json.loads(resumed.stdout)
        assert result["response"] == "The hooked shell exited with status 7."
        assert len(result["tool_calls"]) == 1
        if boundary != "pre-settled":
            assert result["tool_calls"][0]["exit_code"] == 7 and result["tool_calls"][0]["recovered"]
        if boundary == "started":
            assert any("Its outcome remains unknown." in messages for messages in observations)
        elif boundary == "private":
            assert any("The hook did not run." in messages for messages in observations)
        assert ledger.read_text().splitlines() == (["pre", "shell"] if boundary == "private" else ["pre", "shell", "post"])
        calls = len(provider.requests)
        assert json.loads(resume().stdout) == result and len(provider.requests) == calls


@pytest.mark.parametrize("boundary", [
    "post-image", "diverged", "partial", "create", "review", "due-hook", "started-hook", "post-image-hook",
    "stream-decision", "matching-external", "matching-no-undo", "before-publication", "before-creation",
    "before-reproposal",
])
def test_headless_darwin_continues_a_policy_approved_file_edit(tmp_path, boundary):
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.undo import UndoManager

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    before_publication = boundary.startswith("before-")
    repropose = boundary == "before-reproposal"
    if boundary not in {"create", "before-creation"}:
        target.write_bytes(b"BEFORE\r\n" if boundary == "post-image" else b"BEFORE\n")
        target.chmod(0o640)
    barrier, hook_ledger, release = (tmp_path / name for name in ("edit", "hook-calls", "release-hook"))
    tool, arguments = "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
    if boundary in {"create", "before-creation"}:
        tool, arguments = "write_file", {"path": target.name, "content": "AFTER\n"}
    elif boundary == "partial":
        tool, arguments = "edit_file", {"path": target.name, "atomic": False, "edits": [
            {"old": "BEFORE", "new": "AFTER"},
            {"old": "ABSENT", "new": "DO NOT APPLY"},
        ]}
    settled = boundary in {"due-hook", "partial", "create"}
    during_review = boundary == "review"
    stream_decision = boundary == "stream-decision"
    matching = boundary.startswith("matching-")
    launcher = [sys.executable, "-c", f"""
import asyncio
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins.patch_files import _Target
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.file_publication import FilePublication
original_settle = DarwinEffectCheckpoint.settle
original_checkpoint = DarwinRecording.checkpoint
publish = _Target.publish
observe = FilePublication.inspect

def stop_before_publish(self, stage, **options):
    if self.path.name == {target.name!r}:
        Path({str(barrier)!r}).touch()
        time.sleep(120)
    return publish(self, stage, **options)

def stop_after_observation(self):
    state = observe(self)
    Path({str(tmp_path / 'publication-observed')!r}).write_text(state or "missing")
    time.sleep(120)

if {matching or before_publication!r}:
    _Target.publish = stop_before_publish
    FilePublication.inspect = stop_after_observation

async def stop():
    Path({str(barrier)!r}).touch()
    await asyncio.sleep(60)

async def settle(self, receipt, result, **options):
    at_edit = receipt['tool'] == {tool!r} and {not during_review and not stream_decision and boundary != 'started-hook'!r}
    if at_edit and not {settled!r}:
        await stop()
    await original_settle(self, receipt, result, **options)
    if at_edit and {settled!r}:
        await stop()

async def checkpoint(self, *, extra, **options):
    await original_checkpoint(self, extra=extra, **options)
    if {during_review!r} and extra.get('pending_approval'):
        await stop()
    if {stream_decision!r} and extra.get('pending_native_decision'):
        await stop()

DarwinEffectCheckpoint.settle = settle
DarwinRecording.checkpoint = checkpoint
main()
"""]
    provider = Script()

    def propose(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Edit the candidate.\n2. Report the verified edit."
        return "original-file-call", tool, arguments

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if stream_decision:
            profile.write_text(profile.read_text() + "headless_stream_decision_bytes = 4096\n")
        if boundary == "matching-no-undo":
            profile.write_text(profile.read_text() + "reviewed_file_undo_bytes = 0\n")
        if during_review:
            guard = tmp_path / "guard.py"
            guard.write_text("from pathlib import Path\n"
                             f"with Path({str(hook_ledger)!r}).open('a') as log: print('guard', file=log)\n")
            profile.write_text(profile.read_text() + "\n[wairu.hooks]\npre_tool = "
                               + json.dumps([sys.executable, "-B", str(guard)]) + "\n")
        elif boundary.endswith("hook"):
            hook = tmp_path / "post.py"
            hook.write_text(
                "import json, sys, time\nfrom pathlib import Path\ndata = json.load(sys.stdin)\n"
                f"assert data['tool'] == {tool!r} and data['success']\n"
                f"with Path({str(hook_ledger)!r}).open('a') as log: print('post', file=log)\n"
                + (f"Path({str(barrier)!r}).touch()\ndeadline = time.monotonic() + 18\n"
                   f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
                   if boundary == "started-hook" else "")
            )
            profile.write_text(profile.read_text() + "headless_observe_shell_results = false\n\n[wairu.hooks]\npost_tool = "
                               + json.dumps([sys.executable, "-B", str(hook)]) + "\n")
        allowed_tools = f"{tool},run_command" if boundary == "post-image" else tool
        if repropose:
            allowed_tools += ",read_file_lines,run_command"
        options = ["--engine", "darwin", "--record-turn", "--allowed-tools", allowed_tools, "--output-format", "jsonl"]
        if boundary == "post-image" or repropose:
            verifier, verifier_ledger = tmp_path / "verify.py", tmp_path / "verified"
            verifier.write_text("from pathlib import Path\nassert Path('candidate.txt').read_text() == 'AFTER\\n'\n"
                                f"with Path({str(verifier_ledger)!r}).open('a') as log: print('verified', file=log)\n")
            options.extend(["--require-check", f"{sys.executable} -B ../verify.py"])

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=90)

        undo = UndoManager(workspace, journal=SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"))

        def resolve(path, *, write):
            assert path == str(target) and write
            return target

        try:
            turn = cut(workspace, env, profile, [*options, "-p", "Edit the candidate and report the result."],
                       barrier.is_file, cli=launcher, timeout=120)
        finally:
            release.touch()
        assert len(provider.requests) == 2 and not provider.failures
        original = None if boundary == "before-creation" else b"BEFORE\n"
        published = b"AFTER\r\n" if boundary == "post-image" else b"AFTER\n"
        after_cut = target.read_bytes() if target.exists() else None
        assert after_cut == (original if during_review or stream_decision or matching or before_publication else published)
        shown = run("turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        status = json.loads(shown.stdout)
        if stream_decision:
            assert status["effect"] is None and status["pending_provider_at"] is None
            assert status["pending_native_decision"] == {"tool": tool, "attempt": 2}
            assert status["native_decision_stream_bytes"] == 4096
            assert [request["body"].get("stream", False) for request in provider.requests] == [False, True]
            profile.write_text(profile.read_text().replace("headless_stream_decision_bytes = 4096",
                                                            "headless_stream_decision_bytes = 0"))
        elif during_review:
            assert status["effect"] is None and status["pending_approval"]["tool"] == tool
            assert hook_ledger.read_text() == "guard\n"
        elif boundary.endswith("hook"):
            assert "pending_file_observation" not in status
            if boundary == "due-hook":
                assert status["due_local_post_tool_hook"]["has_saved_input"] and not hook_ledger.exists()
            elif boundary == "started-hook":
                assert status["pending_tool_hook"] == {"tool": tool, "phase": "post_tool"}
            else:
                assert status["effect"]["state"] == "started" and not hook_ledger.exists()
        else:
            assert status["pending_file_observation"] == {"effect": status["effect"]["id"], "tool": tool, "iteration": 1}
        if boundary in {"post-image", "diverged", "matching-external"}:
            unresolved = undo.undo_last(resolve_single=lambda _: resolve)
            assert not unresolved.ok and "Settle the recorded Darwin edit" in unresolved.message

        resume = ("--resume-turn", turn, "--output-format", "json")
        if matching:
            target.write_bytes(b"AFTER\n")
            independent_mtime = target.stat().st_mtime_ns
        if boundary in {"matching-external", "before-publication"}:
            observed = tmp_path / "publication-observed"
            with subprocess.Popen([*launcher, "--config", str(profile), *resume], cwd=workspace, env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                try:
                    deadline = time.monotonic() + 60
                    while not observed.is_file() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    reached = observed.is_file() and process.poll() is None
                finally:
                    if process.poll() is None:
                        process.kill()
                    _, stderr = process.communicate(timeout=6)
                assert reached, stderr.decode()
            assert observed.read_text() == ("unconfirmed" if matching else "before")
            assert not list(workspace.glob(".wairu-patch-*")) and len(provider.requests) == 2
        if boundary == "diverged":
            target.write_text("EXTERNAL CHANGE\n")
            refused = run(*resume)
            assert refused.returncode != 0 and "has an unknown outcome" in refused.stderr
            assert len(provider.requests) == 2 and target.read_text() == "EXTERNAL CHANGE\n"
            return
        if boundary in {"started-hook", "post-image-hook"}:
            refused = run(*resume)
            reason = "has an unknown outcome" if boundary == "started-hook" else "hook input could not be retained"
            assert refused.returncode != 0 and reason in refused.stderr
            assert len(provider.requests) == 2
            reviewed = json.loads(run("turn", "show", turn).stdout)
            if boundary == "post-image-hook":
                assert reviewed["due_local_post_tool_hook"]["has_saved_input"] is False
            skipped = run("turn", "skip-hook", turn, "--at", str(reviewed["through_seq"]))
            expected = "unknown" if boundary == "started-hook" else "not_run"
            assert skipped.returncode == 0 and json.loads(skipped.stdout)["outcome"] == expected, skipped.stderr

        repair = []

        def finish(body):
            messages = json.dumps(body["messages"])
            assert "strategic planning agent" not in messages and target.name in messages
            if boundary != "review" and not stream_decision:
                assert "saved_file_edit" in messages
            if matching:
                assert "publication_unconfirmed" in messages
            if before_publication:
                assert "pre_image_observed" in messages and "Re-read the target" in messages
                assert "Publication remains unconfirmed" in messages
            if boundary == "partial":
                assert "Only part of the approved edit applied" in messages
            if "You are a reflective AI agent" in messages:
                if repropose and repair != ["read", "patch"]:
                    return "STEP_COMPLETED: no\nPROGRESS: 0.25"
                return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
            if repropose and not repair:
                assert target.read_bytes() == original
                repair.append("read")
                return "read-unpublished", "read_file_lines", {"path": target.name, "limit": 1}
            if repropose and repair == ["read"]:
                assert "1|BEFORE" in messages
                repair.append("patch")
                return "review-again", tool, arguments
            return "Final Answer: The original file edit was observed."

        provider.answer = finish
        if boundary == "post-image":
            profile.write_text(profile.read_text() + "headless_observe_file_edits = false\n")
        resumed = run(*resume)
        assert resumed.returncode == 0 and not provider.failures, resumed.stdout + resumed.stderr
        outcome = json.loads(resumed.stdout)
        assert outcome["response"] == "The original file edit was observed."
        call, *replacements = [row for row in outcome["tool_calls"] if row["name"] == tool]
        failed = boundary == "partial" or matching or before_publication
        assert call["name"] == tool and call["approved"] and call["ok"] is not failed
        effect, *later_effects = [row for row in outcome["native_effects"] if row["tool"] == tool]
        assert effect["tool"] == tool and effect["state"] == ("failed" if failed else "succeeded")
        if boundary != "review" and not stream_decision:
            assert call["effect"] == status["effect"]["id"] and call["recovered"]
        if stream_decision:
            assert effect["state"] == "succeeded" and len(provider.requests) == 3
            assert provider.requests[-1]["body"]["stream"] is True
            assert json.loads(run(*resume).stdout) == outcome and len(provider.requests) == 3
        if boundary in {"due-hook", "started-hook"}:
            assert hook_ledger.read_text() == "post\n"
        elif boundary == "post-image-hook":
            assert not hook_ledger.exists()
        elif during_review:
            assert hook_ledger.read_text() == "guard\n"
        if repropose:
            [replacement_call], [replacement_effect] = replacements, later_effects
            assert replacement_call["approved"] and replacement_call["ok"]
            assert replacement_effect["state"] == "succeeded" and replacement_effect["id"] != effect["id"]
            assert outcome["required_check"]["status"] == "passed" and verifier_ledger.read_text() == "verified\n"
        else:
            assert not replacements and not later_effects
        assert (target.read_bytes() if target.exists() else None) == (original if before_publication and not repropose
                                                                      else published)
        if before_publication:
            saved = run("turn", "diff", turn, "--operation", "1", "--json")
            assert saved.returncode == 0, saved.stderr
            edit = json.loads(saved.stdout)["selected"]
            assert edit["state"] == "pre-image observed" and not edit["single_file_undo"]
            if repropose:
                fresh = json.loads(run("turn", "diff", turn, "--operation", "2", "--json").stdout)["selected"]
                assert fresh["state"] == "applied" and fresh["single_file_undo"]
            assert not list(workspace.glob(".wairu-patch-*"))
            calls = len(provider.requests)
            assert json.loads(run(*resume).stdout) == outcome and len(provider.requests) == calls
        if matching:
            saved = run("turn", "diff", turn, "--json")
            assert saved.returncode == 0, saved.stderr
            edit = json.loads(saved.stdout)["selected"]
            assert edit["state"] == "publication unconfirmed" and not edit["single_file_undo"]
            assert not undo.undo_last(resolve_single=lambda _: resolve).ok
            with pytest.raises(ValueError, match="confirmed effects"):
                undo.undo_patch_at(turn, resolve_tool=lambda _: resolve, operation=1)
            assert target.read_bytes() == b"AFTER\n" and target.stat().st_mtime_ns == independent_mtime
            assert not list(workspace.glob(".wairu-patch-*"))
        if boundary == "post-image":
            assert outcome["required_check"]["status"] == "passed" and verifier_ledger.read_text() == "verified\n"
            calls = len(provider.requests)
            replay = run(*resume)
            assert replay.returncode == 0 and json.loads(replay.stdout) == outcome
            assert len(provider.requests) == calls and verifier_ledger.read_text() == "verified\n"
        if boundary in {"post-image", "partial", "create"}:
            saved = run("turn", "diff", turn, "--json")
            assert saved.returncode == 0, saved.stderr
            assert json.loads(saved.stdout)["selected"]["single_file_undo"]
            calls = len(provider.requests)
            if boundary == "create":
                assert undo.undo_last(resolve_single=lambda _: resolve).ok
                assert not target.exists()
            else:
                preview = undo.undo_patch_at(turn, resolve_tool=lambda _: resolve, operation=1)
                assert preview["state"] == "ready" and preview["tool"] == tool
                result = undo.undo_patch_at(turn, resolve_tool=lambda _: resolve, operation=1, expected=preview["digest"])
                assert result["state"] == "applied"
                assert target.read_bytes() == (b"BEFORE\r\n" if boundary == "post-image" else b"BEFORE\n")
                if os.name != "nt":
                    assert target.stat().st_mode & 0o777 == 0o640
            assert len(provider.requests) == calls
            finished = json.loads(run("turn", "diff", turn, "--json").stdout)
            assert not finished["selected"]["single_file_undo"]
            assert finished["through_seq"] == json.loads(saved.stdout)["through_seq"]


@pytest.mark.parametrize("interrupt_stale", [False, True], ids=["changed-source", "restored-source"])
def test_headless_darwin_replaces_an_invalidated_file_review(tmp_path, interrupt_stale):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("BEFORE\n")
    previous = "BEFORE\nEXTERNAL CHANGE\n"
    observed = "BEFORE\n" if interrupt_stale else previous
    revision = "sha256:" + hashlib.sha256(observed.encode()).hexdigest()
    barrier = tmp_path / "review-saved"
    guard_calls = tmp_path / "guard-calls"
    verifier_calls = tmp_path / "verifier-calls"
    guard = tmp_path / "guard.py"
    guard.write_text("import os\nfrom pathlib import Path\n"
                     f"with Path({str(guard_calls)!r}).open('a') as log: print(os.environ['WAIRU_TOOL_NAME'], file=log)\n")
    verifier = tmp_path / "verify.py"
    verifier.write_text("from pathlib import Path\n"
                        f"assert Path('candidate.txt').read_text() == {observed.replace('BEFORE', 'REPAIRED')!r}\n"
                        f"with Path({str(verifier_calls)!r}).open('a') as log: print('verified', file=log)\n")
    launcher = [sys.executable, "-c", f"""
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
checkpoint = DarwinRecording.checkpoint

async def interrupt(self, *, extra, **options):
    await checkpoint(self, extra=extra, **options)
    if extra.get('last_stale_file_review'):
        os._exit(85)
    if extra.get('pending_approval'):
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(60)

DarwinRecording.checkpoint = interrupt
main()
"""]
    provider = Script()
    original = {"path": source.name, "old_string": "BEFORE", "new_string": "UNEXECUTED"}
    stages = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert not stages
            return "1. Edit the candidate.\n2. Verify the result."
        if not stages:
            stages.append("original proposal")
            return "original-edit", "patch_file", original
        if "You are a reflective AI agent" in messages:
            assert "stale_target" in messages
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if stages[-1] == "original proposal":
            assert "stale_target" in messages and "No edit was applied" in messages
            assert source.read_text() == observed
            stages.append("read")
            return "fresh-read", "read_file_lines", {"path": source.name, "offset": 1, "limit": 2}
        if stages[-1] == "read":
            assert revision in messages and source.read_text() == observed
            stages.append("replacement proposal")
            return "replacement-edit", "patch_file", {**original, "new_string": "REPAIRED", "expected_revision": revision}
        return "Final Answer: Verified the replacement."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        profile.write_text(profile.read_text() + "\n[wairu.hooks]\npre_tool = "
                           + json.dumps([sys.executable, "-B", str(guard)]) + "\n")
        options = ["--engine", "darwin", "--record-turn", "--allowed-tools", "patch_file,read_file_lines,run_command",
                   "--output-format", "jsonl", "--require-check", f"{sys.executable} -B ../verify.py"]
        turn = cut(workspace, env, profile, [*options, "-p", "Edit and verify the candidate."],
                   barrier.is_file, cli=launcher, timeout=120)
        assert source.read_text() == "BEFORE\n" and len(provider.requests) == 2
        original_receipt = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert original_receipt["pending_approval"]["tool"] == "patch_file" and original_receipt["effect"] is None
        assert not verifier_calls.exists() and guard_calls.read_text() == "patch_file\n"
        source.write_text(previous)
        resume = ("--resume-turn", turn, "--output-format", "json")
        if interrupt_stale:
            stopped = subprocess.run([*launcher, "--config", str(profile), *resume], cwd=workspace, env=env,
                                     capture_output=True, text=True, timeout=90)
            assert stopped.returncode == 85, stopped.stdout + stopped.stderr
            inspected = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
            assert inspected.returncode == 0, inspected.stderr
            status = json.loads(inspected.stdout)
            assert status["last_stale_file_review"]["tool"] == "patch_file" and status["effect"] is None
            assert status["recovery"]["kind"] == "resume" and "stale file review" in status["recovery"]["detail"]
            assert source.read_text() == previous and len(provider.requests) == 2
            source.write_text(observed)
        resumed = invoke(workspace, env, profile, *resume, timeout=90)
        assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
        outcome = json.loads(resumed.stdout)
        assert source.read_text() == observed.replace("BEFORE", "REPAIRED")
        assert stages == ["original proposal", "read", "replacement proposal"]
        assert outcome["required_check"]["status"] == "passed" and verifier_calls.read_text() == "verified\n"
        assert guard_calls.read_text().splitlines() == ["patch_file", "read_file_lines", "patch_file", "run_command"]
        rejected, replacement_edit = [row for row in outcome["tool_calls"] if row["name"] == "patch_file"]
        assert rejected["error_code"] == "stale_target" and not rejected["approved"] and replacement_edit["ok"]
        [effect] = [row for row in outcome["native_effects"] if row["tool"] == "patch_file"]
        assert effect["state"] == "succeeded"
        watched = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--json")
        assert watched.returncode == 0, watched.stderr
        events = [event for line in watched.stdout.splitlines() for event in json.loads(line).get("events", ())]
        [invalidated] = [row for row in events if row["type"] == "darwin.approval" and row["state"] == "stale"]
        [original_wait] = [row for row in events if row["type"] == "darwin.approval" and row.get("model_call") == 2
                           and row["state"] == "waiting"]
        assert invalidated["tool"] == "patch_file" and invalidated["review_at"] == original_wait["review_at"]
        requests = len(provider.requests)
        assert json.loads(invoke(workspace, env, profile, *resume).stdout) == outcome
        assert len(provider.requests) == requests and verifier_calls.read_text() == "verified\n"


@pytest.mark.parametrize("boundary", ["partial", "external-write", "legacy-external", "early-external", "all",
                                      "stale-review", "post-hook", "skip-hook"])
def test_headless_darwin_recovers_a_grouped_patch(tmp_path, boundary):
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.patch_undo import PatchUndo
    from wairu.sessions.undo import UndoManager

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    first, second = (workspace / name for name in ("first.py", "second.py"))
    initial = "API = 1\n"
    for source in (first, second):
        source.write_text(initial)
    marker = tmp_path / "cut"
    independent_write = boundary in {"external-write", "legacy-external", "early-external"}
    partial = boundary == "partial" or independent_write
    stopped_at = first.name if partial else second.name if boundary in {"all", "skip-hook"} else None
    launcher = [sys.executable, "-c", f"""
import asyncio
import json
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins.patch_files import _Target
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.patch_undo import PatchUndo

install = _Target.install
checkpoint = DarwinRecording.checkpoint
settle = DarwinEffectCheckpoint.settle
retain = PatchUndo.record
observe = PatchUndo.observe
marker = Path({str(marker)!r})

def retain_legacy(self, token, plan, *, darwin_turn=None, **options):
    return retain(self, token, plan, **options)

if {boundary == 'legacy-external'!r}:
    PatchUndo.record = retain_legacy

def stop_after_observation(self, proof, resolve):
    rows = observe(self, proof, resolve)
    Path({str(tmp_path / 'observed.json')!r}).write_text(json.dumps(rows))
    time.sleep(120)

if {boundary == 'early-external'!r}:
    PatchUndo.observe = stop_after_observation

def install_file(self, *args, **kwargs):
    install(self, *args, **kwargs)
    if self.path.name == {stopped_at!r}:
        marker.touch()
        time.sleep(120)

async def save_review(self, *, extra, **options):
    await checkpoint(self, extra=extra, **options)
    if {boundary == 'stale-review'!r} and extra.get('pending_approval'):
        marker.touch()
        await asyncio.sleep(120)

async def save_result(self, receipt, result, **options):
    await settle(self, receipt, result, **options)
    if {boundary == 'post-hook'!r} and receipt['tool'] == 'patch_files':
        marker.touch()
        await asyncio.sleep(120)

_Target.install = install_file
DarwinRecording.checkpoint = save_review
DarwinEffectCheckpoint.settle = save_result
main()
"""]
    external_line = "# preserved operator note\n" if boundary == "stale-review" else ""
    expected = "API = 2\n"
    verifier, verdicts, post_calls = (tmp_path / name for name in ("verify.py", "verdicts", "post-calls"))
    verifier.write_text("from pathlib import Path\n"
                        f"assert Path('first.py').read_text() == {expected!r}\n"
                        f"assert Path('second.py').read_text() == {expected + external_line!r}\n"
                        f"with Path({str(verdicts)!r}).open('a') as log: print('verified', file=log)\n")
    provider = Script()
    actions = []
    resumed_messages = []

    def propose_patch(call, paths):
        actions.append(call)
        return call, "patch_files", {"files": [
            {"path": path.name, "expected_revision": byte_revision(path.read_bytes()),
             "edits": [{"old": "API = 1", "new": "API = 2"}]}
            for path in paths
        ]}

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert not actions
            return "1. Update both modules consistently.\n2. Verify them."
        if not actions:
            assert "patch_files" in {item["function"]["name"] for item in body["tools"]}
            return propose_patch("original-group", (first, second))
        resumed_messages.append(messages)
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.33"
        if independent_write and actions == ["original-group"]:
            assert "saved_patch_files" in messages and "stopped" in messages
            if boundary == "early-external":
                assert "diverged" in messages and second.read_text() == expected
            else:
                assert second.read_text() == initial
                second.write_text(expected)
            actions.append("independent-write")
            return "Final Answer: Ready to verify both modules."
        if boundary == "partial" and actions[-1] == "original-group":
            assert "saved_patch_files" in messages and "stopped" in messages
            actions.append("refresh-second")
            return "refresh-second", "read_file_lines", {"path": second.name, "offset": 1, "limit": 2}
        if boundary == "stale-review" and actions[-1] == "original-group":
            assert "stale_target" in messages
            actions.append("refresh-second")
            return "refresh-second", "read_file_lines", {"path": second.name, "offset": 1, "limit": 2}
        if actions[-1] == "refresh-second":
            assert byte_revision(second.read_bytes()) in messages
            return propose_patch("replacement-group", (second,) if boundary == "partial" else (first, second))
        return "Final Answer: Verified both modules."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        undo = UndoManager(workspace, journal=journal)

        def resolve(path, *, write):
            assert write and Path(path) in {first, second}
            return Path(path)

        if boundary in {"post-hook", "skip-hook"}:
            hook = tmp_path / "post.py"
            hook.write_text("import json, sys\nfrom pathlib import Path\nsummary = json.load(sys.stdin)\n"
                            "assert summary['success']\n"
                            f"with Path({str(post_calls)!r}).open('a') as log: print(summary['tool'], file=log)\n")
            profile.write_text(profile.read_text() + "\n[wairu.hooks]\npost_tool = "
                               + json.dumps([sys.executable, "-B", str(hook)]) + "\n")
        options = ["--engine", "darwin", "--record-turn", "--output-format", "jsonl",
                   "--allowed-tools", "patch_files,run_command", "--require-check", f"{sys.executable} -B ../verify.py"]
        turn = cut(workspace, env, profile, [*options, "-p", "Keep both modules consistent and verify them."],
                   marker.is_file, cli=launcher, timeout=120)
        assert len(provider.requests) == 2 and not verdicts.exists() and not post_calls.exists()
        if boundary == "stale-review":
            assert first.read_text() == second.read_text() == initial
            second.write_text(initial + external_line)
        else:
            assert first.read_text() == expected
            assert second.read_text() == (initial if partial else expected)
        first_mtime = first.stat().st_mtime_ns
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
        assert recovery.returncode == 0, recovery.stderr
        status = json.loads(recovery.stdout)
        assert status["recovery"]["kind"] == "resume"
        if boundary == "stale-review":
            assert status["effect"] is None and status["pending_approval"]["tool"] == "patch_files"
        elif boundary == "post-hook":
            assert status["due_local_post_tool_hook"]["tool"] == "patch_files"
        elif boundary != "skip-hook":
            assert status["pending_file_observation"]["tool"] == "patch_files"
            assert "approved patch image" in status["recovery"]["detail"]
        if independent_write:
            with journal.transaction() as db:
                indexed = PatchUndo.darwin_sources(db, str(workspace))
            assert indexed == ({} if boundary == "legacy-external" else {status["effect"]["id"]: turn})
            pending = undo.undo_last(resolve_patch=resolve)
            assert not pending.ok and "Settle the recorded Darwin edit" in pending.message
            assert first.read_text() == expected and second.read_text() == initial
        resume = ("--resume-turn", turn, "--output-format", "json")
        if boundary == "early-external":
            second.write_text(expected)
            observed = tmp_path / "observed.json"
            with subprocess.Popen([*launcher, "--config", str(profile), *resume], cwd=workspace, env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                try:
                    deadline = time.monotonic() + 60
                    while not observed.is_file() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    reached = observed.is_file() and process.poll() is None
                finally:
                    if process.poll() is None:
                        process.kill()
                    _, stderr = process.communicate(timeout=6)
                assert reached, stderr.decode()
            assert [row["state"] for row in json.loads(observed.read_text())] == ["after", "diverged"]
            assert not list(workspace.glob(".wairu-patch-*")) and len(provider.requests) == 2
        if boundary == "all":
            profile.write_text(profile.read_text() + "headless_grouped_patches = false\n")
        if boundary == "skip-hook":
            pending = invoke(workspace, env, profile, *resume)
            assert pending.returncode != 0 and "hook input could not be retained" in pending.stderr
            assert len(provider.requests) == 2 and not post_calls.exists()
            reviewed = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
            assert reviewed["recovery"]["kind"] == "review_hook"
            skipped = invoke(workspace, env, profile, "turn", "skip-hook", turn, "--at", str(reviewed["through_seq"]))
            assert skipped.returncode == 0 and json.loads(skipped.stdout)["outcome"] == "not_run", skipped.stderr
        result = invoke(workspace, env, profile, *resume, timeout=100)
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        outcome = json.loads(result.stdout)
        assert first.read_text() == expected and second.read_text() == expected + external_line
        assert outcome["required_check"]["status"] == "passed" and verdicts.read_text() == "verified\n"
        effects = [effect for effect in outcome["native_effects"] if effect["tool"] == "patch_files"]
        if boundary == "partial":
            recovered, replacement_effect = effects
            assert recovered == {"id": status["effect"]["id"], "tool": "patch_files", "state": "failed", "recovered": True}
            assert replacement_effect["state"] == "succeeded"
        else:
            [effect] = effects
            assert effect["state"] == ("failed" if independent_write else "succeeded")
        if boundary != "stale-review":
            assert first.stat().st_mtime_ns == first_mtime
            assert any("saved_patch_files" in messages for messages in resumed_messages)
        if boundary == "post-hook":
            assert post_calls.read_text().splitlines() == ["patch_files", "run_command"]
        if boundary == "skip-hook":
            assert post_calls.read_text() == "run_command\n"
        assert not list(workspace.glob(".wairu-patch-*"))
        attempts = len(provider.requests)
        assert json.loads(invoke(workspace, env, profile, *resume).stdout) == outcome
        assert len(provider.requests) == attempts and verdicts.read_text() == "verified\n"
        if independent_write:
            if boundary == "early-external":
                diff = json.loads(invoke(workspace, env, profile, "turn", "diff", turn, "--json").stdout)
                assert [row["state"] for row in diff["selected"]["files"]] == ["post-image confirmed", "diverged"]
            second_mtime = second.stat().st_mtime_ns
            restored = undo.undo_last(resolve_patch=resolve)
            assert restored.ok, restored.message
            assert first.read_text() == initial and second.read_text() == expected
            assert second.stat().st_mtime_ns == second_mtime
            assert restored.message == "Reverted patch across 1 file."


@pytest.mark.parametrize("permission", ["no-grant", "deny-all", "disabled"])
def test_headless_darwin_advertises_grouped_patches_only_when_allowed(tmp_path, permission):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    advertised = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert "- patch_files:" not in messages
            return "1. Inspect the available tools.\n2. Report readiness."
        advertised.append({item["function"]["name"] for item in body.get("tools", ())})
        return "Final Answer: The session is ready."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        options = ["--engine", "darwin", "--record-turn", "--output-format", "json"]
        if permission != "no-grant":
            options.extend(("--allowed-tools", "patch_files"))
        if permission == "deny-all":
            options.extend(("--permission-mode", "deny-all"))
        if permission == "disabled":
            profile.write_text(profile.read_text() + "headless_grouped_patches = false\n")
        result = invoke(workspace, env, profile, *options, "-p", "Report readiness.")
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        assert any("read_file_lines" in names for names in advertised)
        assert all("patch_files" not in names for names in advertised)


def test_headless_darwin_plans_a_grouped_edit_with_recovered_source(tmp_path):
    from wairu.plugins.text_edits import byte_revision

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    names = ("first.py", "second.py", "third.py")
    lines = {name: f"{Path(name).stem.upper()}_VALUE = 1" for name in names}
    originals = {name: f"# {'source content ' * 16}\n{line}\n".encode() for name, line in lines.items()}
    for name, original in originals.items():
        (workspace / name).write_bytes(original)
    verifier = tmp_path / "verify.py"
    expected = {name: old.replace(b"VALUE = 1", b"VALUE = 2") for name, old in originals.items()}
    verifier.write_text("from pathlib import Path\n"
                        f"assert all(Path(name).read_bytes() == value for name, value in {expected!r}.items())\n")
    provider = Script()
    planned = []
    revisions = {name: byte_revision(original) for name, original in originals.items()}

    def answer(body):
        messages = "\n".join(str(item.get("content") or "") for item in body["messages"])
        if "strategic planning agent" in messages:
            assert "- read_file_ranges:" in messages and "- patch_files:" in messages
            assert "An anchor alone returns only its matching line." in messages
            planned.append(messages)
            if len(planned) == 2:
                return "PLAN:\n1. Use patch_files with the revisions from the saved batch."
            return "PLAN:\n1. Read the definitions with read_file_ranges.\n\n2. Use patch_files for the exact edits."
        catalog = {item["function"]["name"] for item in body.get("tools", ())}
        assert {"read_file_ranges", "patch_files"} <= catalog
        if len(planned) == 1:
            return "batch", "read_file_ranges", {"ranges": [{"path": name, "offset": 1, "limit": 2} for name in names]}
        assert "Current plan step: Use patch_files" in messages
        for name, line in lines.items():
            assert line in messages and revisions[name] in messages
        return "patch", "patch_files", {"files": [
            {"path": name, "expected_revision": revisions[name], "edits": [{"old": line, "new": line.replace("1", "2")}]}
            for name, line in lines.items()
        ]}

    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

checkpoint = DarwinRecording.checkpoint
async def stop(self, *, extra, **kwargs):
    if extra.get('iteration') == 1:
        extra['state']['working_memory']['plan_needs_update'] = True
    await checkpoint(self, extra=extra, **kwargs)
    if extra.get('iteration') == 1:
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""]
    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text().replace("headless_max_iterations = 6", "headless_max_iterations = 4")
        files = "\n[wairu.plugins.files]\nbatch_reads = true\n"
        profile.write_text(config + files)
        flags = ["--engine", "darwin", "--output-format", "jsonl", "--allowed-tools",
                 "read_file_ranges,patch_files,patch_file,run_command",
                 *(part for name in names for part in ("--require-edit", name)),
                 "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
                 "-p", "Update the constants in first.py, second.py and third.py from one to two, then verify."]
        code, expired, stdout, stderr = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), *flags,
        ], env, workspace, 65)
        assert (code, expired) == (74, False), (provider.failures, stdout, stderr)
        assert len(planned) == 1 and all((workspace / name).read_bytes() == old for name, old in originals.items())
        turn = next(row["turn_id"] for line in stdout.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        profile.write_text(config + "plan_tool_guidance = false\npreserve_snapshot_history = false\n"
                           "headless_resume_snapshot = {max_observation_chars = 600}\n" + files)
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=65)
    assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
    assert len(planned) == 2
    result = json.loads(resumed.stdout)
    assert result["termination_reason"] == "verified_edits"
    assert result["required_check"]["status"] == "passed"
    assert [call["name"] for call in result["tool_calls"]] == ["read_file_ranges", "patch_files", "run_command"]


@pytest.mark.parametrize("retention", ["paged", "disabled", "credential-context", "no-undo"])
def test_headless_darwin_diff_retains_only_allowed_review_text(tmp_path, retention):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "input.txt"
    credential = "synthetic-review-value-fixture"
    context = credential if retention == "credential-context" else "padding " * 850
    target.write_text(f"BEFORE\n{context}\n")
    provider = Script()
    proposed = False

    def answer(body):
        nonlocal proposed
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Update the first line.\n2. Report the edit."
        if not proposed:
            proposed = True
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return "Final Answer: Updated the first line."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env["WAIRU_REVIEW_FIXTURE_SECRET"] = credential
        if retention == "disabled":
            profile.write_text(profile.read_text() + "reviewed_edit_preview_bytes = 0\n")
        if retention == "no-undo":
            profile.write_text(profile.read_text() + "reviewed_file_undo_bytes = 0\n")
        result = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--allowed-tools", "patch_file",
                        "--output-format", "json", "-p", "Change the first line and keep the rest.")
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        turn = json.loads(result.stdout)["turn_id"]
        assert target.read_text() == f"AFTER\n{context}\n"
        target.write_text("Independent change\n")
        options = ("turn", "diff", turn, "--json")
        first = invoke(workspace, env, profile, *options)
        assert first.returncode == 0 and credential not in first.stdout, first.stderr
        original = json.loads(first.stdout)["selected"]
        assert original["state"] == "applied" and original["files"][0]["state"] == "post-image confirmed"
        assert original["single_file_undo"] == (retention in {"paged", "disabled"})
        if retention in {"paged", "no-undo"}:
            assert original["page_count"] == 2 and original["has_reviewed_diff"]
            second = json.loads(invoke(workspace, env, profile, *options, "--page", "2").stdout)["selected"]
            diff = original["reviewed_diff"] + second["reviewed_diff"]
            assert "-BEFORE\n+AFTER\n" in diff and context in diff and "Independent change" not in diff
        else:
            assert original["reviewed_diff"] is None and not original["has_reviewed_diff"]


def test_headless_darwin_stops_before_dispatch_when_a_native_stream_exceeds_its_limit(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    provider = Script()

    def answer(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Edit the candidate.\n2. Report the result."
        return "oversized-native-edit", "patch_file", {
            "path": target.name, "old_string": "BEFORE", "new_string": "AFTER",
        }

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text() + "headless_stream_decision_bytes = 8\n")
        run = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn",
                     "--allowed-tools", "patch_file", "--output-format", "jsonl", "-p", "Edit the candidate.", timeout=90)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        turn = next(row["turn_id"] for row in rows if row["type"] == "turn.opened")
        assert run.returncode != 0 and not provider.failures
        assert [request["body"].get("stream", False) for request in provider.requests] == [True]
        shown = invoke(workspace, env, profile, "turn", "show", turn)
        status = json.loads(shown.stdout)
        assert status["pending_provider_at"] == 1 and status["native_effects_count"] == 0
        assert status["native_decision_stream_bytes"] == 8 and "pending_native_decision" not in status

        profile.write_text(profile.read_text().replace("headless_stream_decision_bytes = 8",
                                                        "headless_stream_decision_bytes = 0"))
        refused = invoke(workspace, env, profile, "--resume-turn", turn)
        assert refused.returncode != 0 and "attempt 1 is unconfirmed" in refused.stderr
        assert len(provider.requests) == 1 and target.read_text() == "BEFORE\n"


@pytest.mark.parametrize("prior_read,retain_request,source_change", [
    (False, True, None), (True, True, None), (True, False, None), (True, True, "changed"),
    (True, True, "legacy-unverified"),
], ids=["after-plan", "after-read", "fingerprint-only", "changed-source", "legacy-unverified"])
def test_headless_darwin_retries_the_exact_unconfirmed_native_stream(
    tmp_path, monkeypatch, prior_read, retain_request, source_change,
):
    import sqlite3
    from contextlib import closing

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    untouched = workspace / "untouched.txt"
    untouched.write_text("BEFORE\n")
    provider = Script()
    completion = replacement.completion
    failed_body = None
    planning_calls = 0

    def answer(body):
        nonlocal planning_calls
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            planning_calls += 1
            return "1. Read and correct the candidate.\n2. Report the edit." if planning_calls == 1 else (
                "1. Reconsider the earlier plan.\n2. Make a different decision."
            )
        if target.read_text() == "AFTER\n":
            return "Final Answer: The recovered edit is complete."
        if prior_read and "BEFORE" not in messages:
            return "saved-read", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}
        return "retried-edit", "patch_file", {
            "path": target.name, "old_string": "BEFORE", "new_string": "AFTER",
        }

    def cut_stream(body, selected):
        nonlocal failed_body
        edit = isinstance(selected, tuple) and selected[1] == "patch_file"
        if edit:
            selected = [selected, ("unused-edit", "patch_file", {
                "path": untouched.name, "old_string": "BEFORE", "new_string": "EXTRA_PROPOSAL_MARKER",
            })]
        mime, payload = completion(body, selected, fragment_tools=edit)
        if failed_body is None and body.get("stream") and edit:
            failed_body = body
            return mime, payload.split("\n\n", 1)[0] + "\n\n"
        return mime, payload

    monkeypatch.setattr(replacement, "completion", cut_stream)
    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text() + "headless_stream_decision_bytes = 4096\n"
        if source_change:
            config += "headless_observe_file_edits = true\nheadless_read_observation_bytes = 4096\n"
        cli = CLI
        if source_change == "legacy-unverified":
            config += "withhold_unverified_restored_sources = true\nsource_live_max_bytes = 128\n"
            cli = [sys.executable, "-c", """
from wairu.cli.main import main
from wairu.sessions import darwin_recording

# The previous writer kept the exact stream payload without a source pin.
darwin_recording._DARWIN_STREAM_SOURCE_OFFSET = 0
main()
"""]
        if not retain_request:
            config += "headless_stream_retry_bytes = 0\n"
        profile.write_text(config)
        allowed = "read_file_lines,patch_file" if prior_read else "patch_file"
        run = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--allowed-tools", allowed,
                     "--output-format", "jsonl", "-p", "Edit the candidate and report the result.", timeout=100, cli=cli)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        turn = next(row["turn_id"] for row in rows if row["type"] == "turn.opened")
        attempt = len(provider.requests)
        assert run.returncode != 0 and failed_body is not None and not provider.failures
        assert target.read_text() == "BEFORE\n" and provider.requests[-1]["body"] == failed_body
        assert failed_body["parallel_tool_calls"] is False

        journal = Path(env["XDG_DATA_HOME"]) / "wairu/journal/sessions.sqlite3"
        with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as database:
            if retain_request:
                assert database.execute("SELECT attempt FROM darwin_headless_stream_requests WHERE turn=?",
                                        (turn,)).fetchall() == [(attempt,)]
            else:
                assert not database.execute("SELECT 1 FROM sqlite_schema WHERE name='darwin_headless_stream_requests'").fetchone()

        profile.write_text(profile.read_text() + "single_native_proposal = false\n")
        retry = ("--resume-turn", turn, "--retry-provider-at", str(attempt), "--output-format", "json")
        if source_change:
            start = len(provider.requests)
            legacy_unverified = source_change == "legacy-unverified"
            new_text = "Operator change\nBEFORE\n"
            if legacy_unverified:
                new_text += "Outside the source scan budget\n" * 8
            target.write_text(new_text)
            refused = invoke(workspace, env, profile, *retry, timeout=100)
            assert refused.returncode != 0 and len(provider.requests) == start
            assert target.read_text() == new_text
            if legacy_unverified:
                assert json.loads(refused.stdout)["termination_reason"] == "provider_resend_changed"
            else:
                assert json.loads(refused.stdout)["termination_reason"] == "provider_resend_source_changed"
                recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
                assert recovery.returncode == 0, recovery.stderr
                assert json.loads(recovery.stdout)["stream_source_block"] == {
                    "attempt": attempt, "path": target.name, "state": "changed",
                }
            target.write_text("BEFORE\n")
        resumed = invoke(workspace, env, profile, *retry, timeout=100)
        if not retain_request:
            assert resumed.returncode != 0 and target.read_text() == "BEFORE\n"
            assert json.loads(resumed.stdout)["termination_reason"] == "provider_resend_changed"
            assert len(provider.requests) == attempt
            return
        assert resumed.returncode == 0 and not provider.failures, resumed.stdout + resumed.stderr
        assert provider.requests[attempt]["body"] == failed_body
        assert planning_calls == 1 and target.read_text() == "AFTER\n"
        assert untouched.read_text() == "BEFORE\n"
        outcome = json.loads(resumed.stdout)
        assert [effect["tool"] for effect in outcome["native_effects"]] == ["patch_file"]
        usage = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--json")
        assert usage.returncode == 0, usage.stderr
        attempts = {row["number"]: row for row in json.loads(usage.stdout)["requests"]}
        assert "native_proposal_count" not in attempts[attempt]
        assert attempts[attempt + 1]["native_proposal_count"] == 2
        with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as database:
            assert not database.execute("SELECT 1 FROM events WHERE stream=? AND body LIKE ?",
                                        (turn, "%EXTRA_PROPOSAL_MARKER%")).fetchall()
            assert database.execute("SELECT COUNT(*) FROM darwin_headless_stream_requests").fetchone() == (0,)
            assert database.execute("""
                SELECT json_extract(body, '$.darwin_provider_resend_of') FROM events
                WHERE stream=? AND json_type(body, '$.darwin_provider_resend_of') IS NOT NULL
            """, (turn,)).fetchall() == [(attempt,)]


@pytest.mark.parametrize("markdown, replan", [(False, False), (True, False), (True, True)],
                         ids=["legacy", "markdown", "budgeted-replan"])
def test_headless_darwin_retains_the_next_numbered_plan_step_after_restart(tmp_path, markdown, replan):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "datum.txt"
    target.write_text("BEFORE\n")
    verifier = tmp_path / "verify.py"
    verifier.write_text("from pathlib import Path\nassert Path('datum.txt').read_text() == 'AFTER\\n'\n")
    provider = Script()
    decisions = []
    allowances = []
    next_step = "Patch the admitted implementation value."

    def answer(body):
        messages = "\n".join(item.get("content") or "" for item in body["messages"])
        if "strategic planning agent" in messages:
            allowance = next((line for line in messages.splitlines() if "remaining execution allowance" in line), "")
            allowances.append(allowance)
            if replan and len(allowances) == 2:
                return f"PLAN:\n1. {next_step}\n\nREASONING:\nThe saved native read is sufficient."
            return (
                "PLAN:\n1. Read the declaration line.\n\n"
                "   Use the line returned by the native file tool.\n\n"
                f"2. {next_step}\n\n3. Deliver the checked change.\n\n"
                "REASONING:\nThe approved patch must match the current source."
            )
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        decision = len(decisions)
        decisions.append(messages)
        if decision == 0:
            assert "Current plan step: Read the declaration line." in messages
            return "read", "read_file_lines", {"path": "datum.txt", "offset": 1, "limit": 1}
        if decision == 1:
            assert (f"Current plan step: {next_step}" in messages) is markdown
            if not markdown:
                return "reread", "read_file_lines", {"path": "datum.txt", "offset": 1, "limit": 1}
        return "patch", "patch_file", {"path": "datum.txt", "old_string": "BEFORE", "new_string": "AFTER"}

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", f"""
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

saved = DarwinRecording.checkpoint
async def stop(self, *, extra, **kwargs):
    if {replan!r} and extra.get("iteration") == 1:
        extra["state"]["working_memory"]["plan_needs_update"] = True
    await saved(self, extra=extra, **kwargs)
    if extra.get("iteration") == 1:
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text() + "headless_named_edit_progress = false\n"
        if replan:
            config = config.replace("finalize_when_remaining = 0", "finalize_when_remaining = 2")
        profile.write_text(config + f"markdown_plan_steps = {str(markdown).lower()}\n"
                           f"plan_action_budget = {str(replan).lower()}\n")
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
            "--require-edit", target.name, "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
            "--allowed-tools", "patch_file,run_command", "-p", "Fix the declaration in datum.txt and verify.",
        ], env, workspace, 65)
        assert (code, expired) == (74, False), (provider.failures, output, error)
        assert len(decisions) == 1
        turn = next(row["turn_id"] for line in output.splitlines()
                    if (row := json.loads(line))["type"] == "turn.opened")
        profile.write_text(config + f"markdown_plan_steps = {str(not markdown).lower()}\n"
                           f"plan_action_budget = {str(not replan).lower()}\n")
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=65)
        assert resumed.returncode == 0 and not provider.failures, (provider.failures, resumed.stdout, resumed.stderr)
        outcome = json.loads(resumed.stdout)
        assert outcome["termination_reason"] == "verified_edits"
        assert target.read_text() == "AFTER\n"
        assert len(decisions) == (2 if markdown else 3)
        if replan:
            assert len(allowances) == 2
            assert "allowance is 4 action" in allowances[0]
            assert "allowance is 3 action" in allowances[1]
        else:
            assert allowances == [""]


@pytest.mark.parametrize("boundary", [
    "repair", "partial-edit", "queued", "guarded-queued", "passed-exit", "failed-exit", "stale-final", "missing", "bad-check",
    "before-job", "guarded-before-job", "stale-before-job", "failure-before-job", "before-edit-observation",
])
def test_headless_darwin_stops_at_the_named_edit_verifier(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    for name in ("first.txt", "second.txt"):
        (workspace / name).write_text("BEFORE\n")
    ledger = tmp_path / "checks"
    verifier = tmp_path / "verify.py"
    verifier.write_text(
        "from pathlib import Path\n"
        "assert Path('first.txt').read_text() == 'READY\\n'\n"
        "second = Path('second.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(second, file=log)\n"
        "if second != 'READY':\n"
        "    print('WRONG_SECOND_REVISION')\n"
        "    raise SystemExit(7)\n"
    )
    repairing = boundary in {"repair", "failed-exit", "failure-before-job"}
    queued = boundary in {"queued", "guarded-queued"}
    before_job = boundary.endswith("before-job")
    before_observation = boundary == "before-edit-observation"
    cut = queued or before_job or before_observation or boundary in {"partial-edit", "passed-exit", "failed-exit", "stale-final"}
    expected_exit = "failed" if repairing else "passed"
    provider = Script()
    decisions = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Update the first file.\n2. Update the second file.\n3. Deliver the checked result."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"

        assert "Leave the verifier to Wairu" in messages
        if not decisions:
            decisions.append("first")
            return "first", "patch_file", {"path": "first.txt", "old_string": "BEFORE", "new_string": "READY"}
        if decisions == ["first"]:
            assert (workspace / "first.txt").read_text() == "READY\n" and not ledger.exists()
            assert any(json.dumps({"confirmed_edits": ["first.txt"], "pending_edits": ["second.txt"]})
                       in (message["content"] or "") for message in body["messages"])
            if boundary == "missing":
                return "Final Answer: Finished."
            decisions.append("second")
            return "second", "patch_file", {"path": "second.txt", "old_string": "BEFORE",
                                            "new_string": "WRONG" if repairing or boundary == "bad-check" else "READY"}
        assert (repairing or boundary == "bad-check") and decisions == ["first", "second"]
        assert "WRONG_SECOND_REVISION" in messages and ledger.read_text() == "WRONG\n"
        if boundary == "bad-check":
            return "Final Answer: I could not repair the check."
        decisions.append("repair")
        return "repair", "patch_file", {"path": "second.txt", "old_string": "WRONG", "new_string": "READY"}

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", f"""
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.darwin_verifier_job import EDIT_VERIFIER_JOB

saved = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    if {boundary in {"passed-exit", "failed-exit"}!r} and extra.get("edit_verdict", {{}}).get("report", {{}}).get("status") == {expected_exit!r}:
        os._exit(74)
    await saved(self, extra=extra, **options)
    if {boundary == "partial-edit"!r} and extra.get("iteration") == 1:
        os._exit(74)
    if {before_job!r} and extra.get("iteration") == 2 and "state" in extra:
        os._exit(74)
    if {before_observation!r} and self.extra.get("iteration") == 1 and (extra.get("darwin_effect") or {{}}).get("state") == "succeeded":
        os._exit(74)
    if {queued!r} and EDIT_VERIFIER_JOB in extra:
        os._exit(74)
    if {boundary == "stale-final"!r} and extra.get("final_ready") and extra["state"]["termination_reason"] == "verified_edits":
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""] if cut else CLI
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        budget = None
        if boundary in {"guarded-queued", "guarded-before-job"}:
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.spending import BudgetLedger

            spending = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
            budget = spending.create(500_000_000, 256)
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
            "--require-edit", "first.txt", "--require-edit", "second.txt",
            "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
            "--allowed-tools", "patch_file,run_command", *(["--budget", budget] if budget else []),
            "-p", "Change both files to READY and verify.",
        ], env, workspace, 65)
        expected_code = {"missing": 11, "bad-check": 9}.get(boundary, 74 if cut else 0)
        assert (code, expired) == (expected_code, False), (
            provider.failures, output, error,
        )
        rows = [json.loads(line) for line in output.splitlines()]
        turn = next(row["turn_id"] for row in rows if row["type"] == "turn.opened")
        if cut:
            assert decisions == (["first"] if boundary == "partial-edit" else ["first", "second"])
            if queued or before_job or before_observation or boundary == "partial-edit":
                assert not ledger.exists()
            else:
                assert ledger.read_text() == ("WRONG\n" if repairing else "READY\n")
            if boundary == "stale-final":
                (workspace / "second.txt").write_text("EXTERNAL\n")
            initial = len(provider.requests)
            config = profile.read_text()
            if before_job or before_observation:
                profile.write_text(config.replace(f'api_key="{replacement.KEY}"\n', ""))
            elif queued or boundary in {"passed-exit", "stale-final"}:
                profile.write_text('[llmcore]\ndefault_provider = "unavailable-fixture"\n')
            elif boundary == "partial-edit":
                profile.write_text(profile.read_text() + "headless_named_edit_progress = false\n")
            if before_job or before_observation:
                recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json")
                assert recovery.returncode == 0, recovery.stderr
                offer = json.loads(recovery.stdout)["recovery"]
                if before_observation:
                    assert offer["kind"] != "recover_named_verifier"
                    refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
                    assert refused.returncode and not ledger.exists()
                    profile.write_text(config)
                else:
                    assert offer["kind"] == "recover_named_verifier"
            if boundary == "stale-before-job":
                (workspace / "second.txt").write_text("EXTERNAL\n")
                refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
                assert refused.returncode and not ledger.exists()
                assert (workspace / "second.txt").read_text() == "EXTERNAL\n"
                (workspace / "second.txt").write_text("READY\n")
            if boundary == "failure-before-job":
                refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
                assert refused.returncode and ledger.read_text() == "WRONG\n"
                assert len(provider.requests) == initial
                profile.write_text(config)
            resume_format = "jsonl" if boundary == "before-job" else "json"
            continued = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", resume_format, timeout=65)
            if boundary == "stale-final":
                assert continued.returncode and "verified edit images changed" in continued.stderr
                assert len(provider.requests) == initial
                assert ledger.read_text() == "READY\n" and (workspace / "second.txt").read_text() == "EXTERNAL\n"
                return
            assert continued.returncode == 0, (provider.failures, continued.stdout, continued.stderr)
            if resume_format == "jsonl":
                logs = [json.loads(line) for line in continued.stdout.splitlines()]
                [check_result] = [row for row in logs if row["type"] == "check.checkpoint_result"]
                assert check_result["exit_code"] == 0 and check_result["iteration"] == 2
                payload = next(row["result"] for row in logs if row["type"] == "result")
            else:
                payload = json.loads(continued.stdout)
            if not repairing and boundary != "partial-edit":
                assert len(provider.requests) == initial
        else:
            payload = next(row["result"] for row in rows if row["type"] == "result")

        assert not provider.failures
        if boundary == "missing":
            assert not ledger.exists() and payload["required_check"]["status"] == "missing"
            assert payload["required_edits"]["missing"] == ["second.txt"]
            assert payload["termination_reason"] == "unverified_edits"
            return
        if boundary == "bad-check":
            assert payload["required_edits"]["status"] == "passed"
            assert payload["required_check"]["status"] == "failed"
            assert payload["termination_reason"] == "unverified_edits" and ledger.read_text() == "WRONG\n"
            return

        assert payload["termination_reason"] == "verified_edits"
        assert payload["required_check"]["status"] == "passed"
        assert payload["required_edits"]["status"] == "passed"
        assert [edit["path"] for edit in payload["required_edits"]["edits"]] == ["first.txt", "second.txt"]
        assert payload["response"] == "Verified native edits to first.txt, second.txt."
        assert ledger.read_text().splitlines() == (["WRONG", "READY"] if repairing else ["READY"])
        assert [call["name"] for call in payload["tool_calls"]].count("run_command") == (2 if repairing else 1)
        assert (workspace / "second.txt").read_text() == "READY\n"
        if budget:
            attempts = spending.status(budget, attempts=True)["attempts"]
            assert len(attempts) == len(provider.requests) == 3
            assert all(attempt["state"] == "settled" for attempt in attempts)


@pytest.mark.parametrize("enabled,cut,attempts,repair_bytes,grouped,changed", [
    (True, True, 12, 1536, True, False),
    (True, False, 12, None, False, False),
    (None, True, 12, 0, True, False),
    (True, True, 3, 1536, False, False),
    (None, True, 12, 1536, False, True),
    (None, True, 12, 64, True, False),
])
def test_named_edit_failure_gives_the_repair_plan_saved_source_evidence(
    tmp_path, enabled, cut, attempts, repair_bytes, grouped, changed,
):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "datum.txt"
    target.write_text("BEFORE\n")
    (workspace / "contract.txt").write_text("CONTRACT_FROM_ADMITTED_READ\n")
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = Path('datum.txt').read_text().strip()\n"
        "with open('../checks', 'a') as log: print(value, file=log)\n"
        "assert value == 'READY', 'NAMED_CHECK_REJECTED_VALUE'\n"
    )
    provider = Script()
    phases = []
    expect_plan = enabled is True and attempts >= 4
    expect_context = repair_bytes not in (0, 64) and not changed

    def check_repair_context(body):
        content = "\n".join(message["content"] or "" for message in body["messages"])
        if not expect_context:
            assert "The following replacement text and revisions are already confirmed" not in content
            return
        postimage = "sha256:" + hashlib.sha256(b"WRONG\n").hexdigest()
        evidence = [{"path": target.name, "expected_revision": postimage, "written_text": "WRONG"}]
        assert json.dumps(evidence) in content

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert expect_plan and phases == ["read", "edit"]
            assert "NAMED_CHECK_REJECTED_VALUE" in messages
            assert "Recent execution evidence" in messages and "CONTRACT_FROM_ADMITTED_READ" in messages
            check_repair_context(body)
            phases.append("plan")
            return "PLAN:\n1. Repair the value to satisfy the contract."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        if not phases:
            phases.append("read")
            return "read", "read_file_lines", {"path": "contract.txt", "limit": 1}
        if phases == ["read"]:
            phases.append("edit")
            if grouped:
                return "edit", "patch_files", {"files": [{
                    "path": target.name, "expected_revision": "sha256:" + hashlib.sha256(b"BEFORE\n").hexdigest(),
                    "edits": [{"old": "BEFORE", "new": "WRONG"}],
                }]}
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "WRONG"}
        if changed and phases == ["read", "edit"]:
            check_repair_context(body)
            phases.append("recheck")
            return "recheck", "read_file_lines", {"path": target.name, "limit": 1}
        if changed:
            assert phases == ["read", "edit", "recheck"] and "EXTERNAL_REVISION" in messages
            phases.append("repair")
            return "repair", "patch_file", {"path": target.name, "old_string": "EXTERNAL_REVISION", "new_string": "READY"}
        assert phases == (["read", "edit", "plan"] if expect_plan else ["read", "edit"])
        assert "NAMED_CHECK_REJECTED_VALUE" in messages and "CONTRACT_FROM_ADMITTED_READ" in messages
        check_repair_context(body)
        phases.append("repair")
        return "repair", "patch_file", {"path": target.name, "old_string": "WRONG", "new_string": "READY"}

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

save = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    await save(self, extra=extra, **options)
    if extra.get('edit_verdict', {}).get('report', {}).get('status') == 'failed':
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""] if cut else CLI
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text().replace("[agents.reflection]", '[agents.planning]\nmode = "on_failure"\n[agents.reflection]')
        config = config.replace("headless_max_model_attempts = 12", f"headless_max_model_attempts = {attempts}")
        options = "" if enabled is None else f"plan_repair_evidence = {str(enabled).lower()}\n"
        if repair_bytes is not None:
            options += f"headless_named_edit_repair_bytes = {repair_bytes}\n"
        profile.write_text(config + options)
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
            "--require-edit", target.name, "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
            "--allowed-tools", "read_file_lines,patch_file,patch_files,run_command", "-p", "Repair datum.txt and verify it.",
        ], env, workspace, 65)
        assert (code, expired) == (74 if cut else 0, False), (provider.failures, output, error)
        rows = [json.loads(line) for line in output.splitlines()]
        if cut:
            assert phases == ["read", "edit"] and (tmp_path / "checks").read_text() == "WRONG\n"
            turn = next(row["turn_id"] for row in rows if row["type"] == "turn.opened")
            if changed:
                target.write_text("EXTERNAL_REVISION\n")
            profile.write_text(config + f"plan_repair_evidence = {str(not enabled).lower()}\n"
                               f"headless_named_edit_repair_bytes = {1536 if repair_bytes == 0 else 0}\n")
            resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=65)
            assert resumed.returncode == 0, (provider.failures, resumed.stdout, resumed.stderr)
            result = json.loads(resumed.stdout)
        else:
            result = next(row["result"] for row in rows if row["type"] == "result")
        assert not provider.failures
        assert result["termination_reason"] == "verified_edits"
        assert phases == ["read", "edit", *(["plan"] if expect_plan else []), *(["recheck"] if changed else []), "repair"]
        assert (tmp_path / "checks").read_text() == "WRONG\nREADY\n"


@pytest.mark.parametrize("outside", [False, True], ids=["repair", "out-of-scope"])
@pytest.mark.parametrize("scoped_schema", [False, True], ids=["ordinary-schema", "scoped-schema"])
def test_named_edit_focus_recovers_one_scoped_decision_per_failed_candidate(tmp_path, outside, scoped_schema):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    for name in ("first.txt", "second.txt", "outside.txt"):
        (workspace / name).write_text("BEFORE\n")
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "values = [Path(name).read_text().strip() for name in ('first.txt', 'second.txt')]\n"
        "with open('../checks', 'a') as log: print(*values, file=log)\n"
        "assert values[0] == 'READY', 'REPAIR_FIRST'\n"
        "assert values[1] == 'READY', 'REPAIR_SECOND'\n"
    )
    provider = Script()
    decisions = []
    all_tools = {"read_file_lines", "patch_file", "patch_files", "run_command"}
    patch_tools = {"patch_file", "patch_files"}
    correct_rejection = scoped_schema and outside
    initial_revision = "sha256:" + hashlib.sha256(b"BEFORE\n").hexdigest()
    wrong_revision = "sha256:" + hashlib.sha256(b"WRONG\n").hexdigest()
    ready_revision = "sha256:" + hashlib.sha256(b"READY\n").hexdigest()

    def answer(body):
        messages = json.dumps(body["messages"])
        if "You are a reflective AI agent" in messages:
            assert not correct_rejection
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        if "strategic planning agent" in messages:
            assert outside and not correct_rejection and decisions[-1] == "focus-first"
            return "PLAN:\n1. Repair first.txt using the named verifier's evidence."
        catalog = {tool["function"]["name"]: tool["function"] for tool in body["tools"]}
        focused = "Wairu reserved this decision" in messages
        assert set(catalog) == (patch_tools if focused else all_tools)
        single = catalog["patch_file"]["parameters"]
        group = catalog["patch_files"]["parameters"]["properties"]["files"]["items"]
        if focused and scoped_schema:
            revisions = [ready_revision, wrong_revision] if decisions[-1] == "read-second" else [wrong_revision]
            for schema in (single, group):
                assert schema["properties"]["path"]["enum"] == ["first.txt", "second.txt"]
                assert schema["properties"]["expected_revision"]["enum"] == revisions
                assert "expected_revision" in schema["required"]
            assert single["properties"]["old_string"]["minLength"] == 1
            assert set(group["properties"]) == {"path", "expected_revision", "edits"}
            assert "edits" in group["required"]
            assert group["properties"]["edits"]["items"]["properties"]["old"]["minLength"] == 1
        else:
            assert "enum" not in single["properties"]["path"] and "content" in group["properties"]
        if not decisions:
            assert not focused
            decisions.append("seed")
            return "seed", "patch_files", {"files": [
                {"path": name, "expected_revision": initial_revision, "edits": [{"old": "BEFORE", "new": "WRONG"}]}
                for name in ("first.txt", "second.txt")
            ]}
        if decisions == ["seed"]:
            assert not focused and "REPAIR_FIRST" in messages
            decisions.append("read-first")
            return "read-first", "read_file_lines", {"path": "first.txt", "limit": 1}
        if decisions == ["seed", "read-first"]:
            assert focused and "REPAIR_FIRST" in messages
            decisions.append("focus-first")
            return "focus-first", "patch_file", {
                "path": "outside.txt" if outside else "first.txt", "old_string": "BEFORE" if outside else "WRONG",
                "new_string": "READY", "expected_revision": initial_revision if outside else wrong_revision,
            }
        if outside and decisions[-1] == "focus-first":
            assert focused == correct_rejection and "REPAIR_FIRST" in messages
            if correct_rejection:
                assert "The previous patch was refused before dispatch" in messages
            assert (workspace / "outside.txt").read_text() == "BEFORE\n"
            decisions.append("recover-first")
            return "recover-first", "patch_file", {"path": "first.txt", "old_string": "WRONG", "new_string": "READY"}
        if decisions[-1] in {"focus-first", "recover-first"}:
            assert not focused and "REPAIR_SECOND" in messages
            decisions.append("read-second")
            return "read-second", "read_file_lines", {"path": "second.txt", "limit": 1}
        assert focused and "REPAIR_SECOND" in messages and decisions[-1] == "read-second"
        decisions.append("focus-second")
        if scoped_schema:
            return "focus-second", "patch_files", {"files": [
                {"path": "second.txt", "expected_revision": wrong_revision, "edits": [{"old": "WRONG", "new": "READY"}]},
            ]}
        return "focus-second", "patch_file", {"path": "second.txt", "old_string": "WRONG", "new_string": "READY"}

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

save = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    await save(self, extra=extra, **options)
    action = (extra.get('pending_native_decision') or {}).get('proposal', {}).get('action', {})
    if action.get('id') == 'focus-first':
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text().replace("headless_max_iterations = 6", "headless_max_iterations = 8")
        config = config.replace("[agents.reflection]", '[agents.planning]\nmode = "on_failure"\n[agents.reflection]')
        persona = ('\n[wairu.persona]\ndefault = "repair"\n[wairu.personas.repair]\n'
                   'system_prompt = "Repair the named files."\n'
                   f'tool_allow = {json.dumps(sorted(all_tools))}\n')
        config += "headless_named_edit_focus_after = 1\n"
        config += f"headless_named_edit_correct_rejection = {str(correct_rejection).lower()}\n"
        profile.write_text(config + f"headless_named_edit_scope_schema = {str(scoped_schema).lower()}\n" + persona)
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
            "--require-edit", "first.txt", "--require-edit", "second.txt",
            "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
            "--allowed-tools", ",".join(sorted(all_tools)), "-p", "Repair first.txt and second.txt.",
        ], env, workspace, 65)
        assert (code, expired) == (74, False), (provider.failures, output, error)
        assert (tmp_path / "checks").read_text() == "WRONG WRONG\n"
        turn = next(row["turn_id"] for line in output.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        profile.write_text(config + f"headless_named_edit_scope_schema = {str(not scoped_schema).lower()}\n" + persona)
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=65)
        assert resumed.returncode == 0 and not provider.failures, (provider.failures, resumed.stdout, resumed.stderr)
        assert json.loads(resumed.stdout)["termination_reason"] == "verified_edits"
    assert decisions == ["seed", "read-first", "focus-first", *(["recover-first"] if outside else []),
                         "read-second", "focus-second"]
    assert (workspace / "outside.txt").read_text() == "BEFORE\n"
    assert (tmp_path / "checks").read_text() == "WRONG WRONG\nREADY WRONG\nREADY READY\n"


@pytest.mark.parametrize("scenario", [
    "resume", "settlement", "guarded-settlement", "guarded-correction", "no-refocus", "last-slot", "last-attempt", "disabled",
])
def test_focused_edit_decline_reopens_ordinary_tools_with_remaining_work(tmp_path, scenario):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "datum.txt").write_text("BEFORE\n")
    (workspace / "policy.txt").write_text("EXPECTED_VALUE=READY\n")
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "actual = Path('datum.txt').read_text().strip()\n"
        "expected = Path('policy.txt').read_text().strip().split('=')[1]\n"
        "with open('../checks', 'a') as log: print(actual, file=log)\n"
        "assert actual == expected, 'VALUE_DIFFERS_FROM_POLICY'\n"
    )
    provider = Script()
    decisions = []
    all_tools = {"read_file_lines", "patch_file", "run_command"}
    correction = scenario == "guarded-correction"
    scoped_schema = scenario in {"guarded-settlement", "guarded-correction"}
    settlement_cut = scoped_schema or scenario == "settlement"
    continues = settlement_cut or scenario in {"resume", "no-refocus"}

    def answer(body):
        messages = json.dumps(body["messages"])
        names = {tool["function"]["name"] for tool in body["tools"]}
        patch = next(tool["function"]["parameters"] for tool in body["tools"] if tool["function"]["name"] == "patch_file")
        assert patch["properties"]["path"].get("enum") == (["datum.txt"] if scoped_schema and names == {"patch_file"} else None)
        if not decisions:
            assert names == all_tools
            decisions.append("seed")
            return "seed", "patch_file", {"path": "datum.txt", "old_string": "BEFORE", "new_string": "WRONG"}
        if decisions == ["seed"]:
            assert names == all_tools and "VALUE_DIFFERS_FROM_POLICY" in messages
            decisions.append("initial-read")
            return "initial-read", "read_file_lines", {"path": "datum.txt", "limit": 1}
        if decisions[-1] == "initial-read":
            assert names == {"patch_file"} and "Wairu reserved this decision" in messages
            decisions.append("decline")
            return "Final Answer: NEED_POLICY_VALUE. Read policy.txt to learn the intended value."
        assert continues and "VALUE_DIFFERS_FROM_POLICY" in messages
        if decisions[-1] == "decline":
            assert names == all_tools
            assert "NEED_POLICY_VALUE" in messages and "ordinary admitted tools are available again" in messages
            decisions.append("read-policy")
            return "read-policy", "read_file_lines", {"path": "policy.txt", "limit": 1}
        assert decisions[-1] in {"read-policy", "invalid-patch"} and "EXPECTED_VALUE=READY" in messages
        assert names == ({"patch_file"} if scenario != "no-refocus" else all_tools)
        if correction and decisions[-1] == "read-policy":
            decisions.append("invalid-patch")
            return "invalid-patch", "patch_file", {"path": "policy.txt", "old_string": "", "new_string": ""}
        if correction:
            assert "The previous patch was refused before dispatch" in messages
        decisions.append("repair")
        return "repair", "patch_file", {"path": "datum.txt", "old_string": "WRONG", "new_string": "READY"}

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

save = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    await save(self, extra=extra, **options)
    cut = os.environ['WAIRU_TEST_CUT_STEP']
    settled = 'settled_focused_edit_decline' in extra
    if ((cut == 'settlement' and settled) or
            (cut == 'correction' and 'focused_edit_correction' in extra) or
            (cut.isdigit() and not settled and extra.get('iteration') == int(cut))):
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""] if continues else CLI
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text().replace("[agents.reflection]", '[agents.planning]\nmode = "on_failure"\n[agents.reflection]')
        if scenario == "last-slot":
            config = config.replace("headless_max_iterations = 6", "headless_max_iterations = 3")
        if scenario == "last-attempt":
            config = config.replace("headless_max_model_attempts = 12", "headless_max_model_attempts = 3")
        if correction:
            config = config.replace("headless_max_iterations = 6", "headless_max_iterations = 8")
        config += "headless_named_edit_focus_after = 1\n"
        if scenario == "no-refocus":
            config += "headless_named_edit_refocus_after_read = false\n"
        persona = ('\n[wairu.persona]\ndefault = "repair"\n[wairu.personas.repair]\n'
                   'system_prompt = "Repair the named file."\n'
                   f'tool_allow = {json.dumps(sorted(all_tools))}\n')
        off = "headless_named_edit_continue_after_decline = false\n"
        schema_option = "headless_named_edit_scope_schema = true\n"
        profile.write_text(config + (schema_option if scoped_schema else "") +
                           ("headless_named_edit_correct_rejection = true\n" if correction else "") +
                           (off if scenario == "disabled" else "") + persona)
        env["WAIRU_TEST_CUT_STEP"] = "settlement" if settlement_cut else "3"
        budget_args = []
        if scoped_schema:
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
            budget_id = ledger.create(500_000_000, 256)
            budget_args = ["--budget", budget_id]
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
            "--require-edit", "datum.txt", "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py",
            "--allowed-tools", ",".join(sorted(all_tools)), *budget_args, "-p", "Repair datum.txt under the saved policy.",
        ], env, workspace, 65)
        assert (code, expired) == (74 if continues else 9, False), (provider.failures, output, error)
        assert decisions == ["seed", "initial-read", "decline"]
        assert (tmp_path / "checks").read_text() == "WRONG\n"
        if continues:
            turn = next(row["turn_id"] for line in output.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
            profile.write_text(config + off + persona)
            if settlement_cut or scenario == "resume":
                env["WAIRU_TEST_CUT_STEP"] = "4"
                code, expired, output, error = replacement.invoke(launcher[0], [
                    *launcher[1:], "--config", str(profile), "--resume-turn", turn, "--output-format", "jsonl",
                ], env, workspace, 65)
                assert (code, expired) == (74, False), (provider.failures, output, error)
                assert decisions == ["seed", "initial-read", "decline", "read-policy"]
            if correction:
                env["WAIRU_TEST_CUT_STEP"] = "correction"
                code, expired, output, error = replacement.invoke(launcher[0], [
                    *launcher[1:], "--config", str(profile), "--resume-turn", turn, "--output-format", "jsonl",
                ], env, workspace, 65)
                assert (code, expired) == (74, False), (provider.failures, output, error)
                assert decisions[-1] == "invalid-patch"
                assert (workspace / "policy.txt").read_text() == "EXPECTED_VALUE=READY\n"
            result = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=65)
            assert result.returncode == 0, (provider.failures, result.stdout, result.stderr)
            assert json.loads(result.stdout)["termination_reason"] == "verified_edits"
            assert decisions == ["seed", "initial-read", "decline", "read-policy",
                                 *(["invalid-patch"] if correction else []), "repair"]
            assert (tmp_path / "checks").read_text() == "WRONG\nREADY\n"
            if budget_args:
                attempts = ledger.status(budget_id, attempts=True)["attempts"]
                assert len(attempts) == len(decisions) and all(attempt["state"] == "settled" for attempt in attempts)
        assert not provider.failures


@pytest.mark.parametrize(
    "recorded,preference,schemas,single",
    [(True, None, True, True), (True, False, True, True), (True, True, False, True),
     (False, None, True, True), (True, None, True, False)],
    ids=["recorded-native-default", "recorded-react", "recorded-no-schemas", "unrecorded-native-default", "opt-out"],
)
def test_headless_darwin_matches_its_decision_prompt_to_the_wire_catalog(tmp_path, recorded, preference, schemas, single):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "datum.txt").write_text("checked file contents\n")
    provider = Script()
    catalog = None
    decisions = []

    def answer(body):
        nonlocal catalog
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert "parallel_tool_calls" not in body
            return "1. Read the requested file.\n2. Answer from its contents."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        native = schemas and preference is not False
        assert bool(body.get("tools")) is schemas
        assert body.get("parallel_tool_calls") is (False if schemas and single else None)
        assert ("send one native function call" in messages) is native
        assert ("Use the ReAct format" in messages) is not native
        decisions.append(native)
        if len(decisions) == 1:
            catalog = body.get("tools")
            arguments = {"path": "datum.txt", "offset": 1, "limit": 1}
            if schemas:
                assert any(tool["function"]["name"] == "read_file_lines" for tool in catalog)
                return [("read-datum", "read_file_lines", arguments),
                        ("extra-read", "read_file_lines", {**arguments, "path": "extra.txt"})]
            return "Thought: Read the file\nAction: read_file_lines\nAction Input: " + json.dumps(arguments)
        assert body.get("tools") == catalog
        assert "checked file contents" in messages
        return "Final Answer: checked file contents"

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

save = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    await save(self, extra=extra, **options)
    if extra.get("iteration") == 1:
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text()
        inventory = "" if schemas else "\n[agents.tool_inventory]\nmax_native_tool_schemas = 0\n"
        policy = "" if preference is None else f"headless_native_decision_prompt = {str(preference).lower()}\n"
        profile.write_text(config + policy + ("" if single else "single_native_proposal = false\n") + inventory)
        prompt = ["--engine", "darwin", "--allowed-tools", "read_file_lines", "-p", "Read datum.txt and quote it."]
        if recorded:
            code, expired, output, error = replacement.invoke(launcher[0], [
                *launcher[1:], "--config", str(profile), "--record-turn", "--output-format", "jsonl", *prompt,
            ], env, workspace, 55)
            assert (code, expired) == (74, False), (provider.failures, output, error)
            turn = next(row["turn_id"] for line in output.splitlines()
                        if (row := json.loads(line))["type"] == "turn.opened")
            flipped = str(preference is False).lower()
            profile.write_text(config + f"headless_native_decision_prompt = {flipped}\n"
                               f"single_native_proposal = {str(not single).lower()}\n" + inventory)
            prompt = ["--resume-turn", turn]
        outcome = invoke(workspace, env, profile, *prompt, "--output-format", "json", timeout=60)
        assert outcome.returncode == 0 and not provider.failures, (provider.failures, outcome.stdout, outcome.stderr)
        payload = json.loads(outcome.stdout)
        assert payload["response"] == "checked file contents"
        assert decisions == [schemas and preference is not False] * 2
        if recorded:
            usage = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--json")
            assert usage.returncode == 0, usage.stderr
            counts = [row["native_proposal_count"] for row in json.loads(usage.stdout)["requests"]
                      if "native_proposal_count" in row]
            assert counts == ([2] if schemas and single else [])


@pytest.mark.parametrize("typed", [False, True], ids=["legacy-history", "typed-history"])
def test_darwin_grouped_argument_repair_keeps_types_across_process_loss(tmp_path, typed):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.txt").write_text("heading\nverified-second-line\n")
    repaired = {"path": "source.txt", "offset": 2, "limit": 1}
    decisions = []
    provider = Script()

    def answer(body):
        messages = body["messages"]
        text = json.dumps(messages)
        if "strategic planning agent" in text:
            return "1. Read the second line.\n2. Report what it says."
        if "You are a reflective AI agent" in text:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        if replacement.TITLE in text and not body.get("tools"):
            return "Grouped argument recovery"
        if not decisions:
            decisions.append("malformed")
            return "malformed", "read_file_ranges", {"ranges": [{"file": "source.txt", "offset": 2, "limit": 1}]}

        prefix = '{"recent_iterations"'
        history, = [content[content.index(prefix):] for message in messages
                    if prefix in (content := message.get("content") or "")]
        iterations, _ = json.JSONDecoder().raw_decode(history)
        by_call = {(row.get("action") or {}).get("id"): row for row in iterations["recent_iterations"]}
        if "copy" not in by_call:
            [previous] = by_call["malformed"]["action"]["arguments"]["ranges"]
            assert by_call["malformed"]["tool_result"]["is_error"]
            assert [type(previous[key]) for key in ("offset", "limit")] == [int if typed else str] * 2
            decisions.append("copy")
            return "copy", "read_file_ranges", {"ranges": [{"path": previous["file"], "offset": previous["offset"],
                                                           "limit": previous["limit"]}]}
        if not typed and "retry" not in by_call:
            assert by_call["copy"]["tool_result"]["is_error"]
            assert "JSON type `integer`" in by_call["copy"]["tool_result"]["content"]
            decisions.append("retry")
            return "retry", "read_file_ranges", {"ranges": [repaired]}
        last = by_call["copy" if typed else "retry"]["tool_result"]
        assert not last["is_error"] and "verified-second-line" in last["content"]
        decisions.append("finished")
        return "Final Answer: verified-second-line"

    provider.answer = answer
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

saved = DarwinRecording.checkpoint
async def stop(self, *, extra, **options):
    await saved(self, extra=extra, **options)
    if any((row.get("action") or {}).get("id") == "malformed"
           for row in (extra.get("state") or {}).get("iterations", ())):
        os._exit(74)

DarwinRecording.checkpoint = stop
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text()
        files = "\n[wairu.plugins.files]\nbatch_reads = true\n"
        profile.write_text(config + f"typed_history_arguments = {str(typed).lower()}\n" + files)
        code, expired, output, error = replacement.invoke(launcher[0], [
            *launcher[1:], "--config", str(profile), "--engine", "darwin", "--record-turn",
            "--output-format", "jsonl", "--allowed-tools", "read_file_ranges", "-p", "Read line 2 and give its exact text.",
        ], env, workspace, 50)
        assert (code, expired) == (74, False), (provider.failures, output, error)
        turn = next(row["turn_id"] for line in output.splitlines()
                    if (row := json.loads(line))["type"] == "turn.opened")
        assert decisions == ["malformed"]
        profile.write_text(config + f"typed_history_arguments = {str(not typed).lower()}\n" + files)
        outcome = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=60)
        assert outcome.returncode == 0 and not provider.failures, (provider.failures, outcome.stdout, outcome.stderr)
        assert json.loads(outcome.stdout)["response"] == "verified-second-line"
        assert decisions == (["malformed", "copy", "finished"] if typed else ["malformed", "copy", "retry", "finished"])


@pytest.mark.parametrize(("surface", "reader"), [
    ("headless", "numbered"), ("interactive", "numbered"),
    ("headless", "plain"), ("interactive", "plain"), ("headless", "plain-recovered"),
    ("headless", "grep-lines"), ("interactive", "grep-grouped"), ("headless", "grep-recovered"),
    ("headless", "numbered-external"), ("interactive", "numbered-external"),
    ("headless", "plain-external"), ("headless", "grep-external"), ("headless", "numbered-observe-external"),
    ("headless", "numbered-delete-external"), ("headless", "numbered-repeat-external"),
    ("headless", "search-external"), ("interactive", "search-external"),
    ("headless", "search-dependency-external"),
    ("headless", "numbered-unverified-external"), ("interactive", "numbered-unverified-external"),
    ("headless", "numbered-preserve-external"), ("headless", "grep-unverified-external"),
    ("headless", "plain-unverified-external"),
], ids=["numbered-headless", "numbered-interactive", "plain-headless", "plain-interactive", "plain-recovered",
        "grep-lines", "grep-grouped", "grep-recovered", "external-headless", "external-avui",
        "external-plain", "external-grep", "external-observe", "external-delete", "external-repeat",
        "external-search", "external-search-avui", "external-search-dependency", "unverified-headless",
        "unverified-avui", "unverified-legacy", "unverified-grep", "unverified-plain"])
def test_foreground_darwin_refreshes_superseded_source_after_edit_recovery(tmp_path, monkeypatch, surface, reader):
    import select

    from tests.integration.test_process_jobs import until

    interactive = surface == "interactive"
    plain = reader.startswith("plain")
    grep = reader.startswith("grep")
    search = reader.startswith("search")
    dependency = reader == "search-dependency-external"
    external = reader.endswith("-external")
    recover_observe = reader == "numbered-observe-external"
    recover_read = reader.endswith("-recovered")
    deleted = reader == "numbered-delete-external"
    repeat = reader == "numbered-repeat-external"
    withhold_unverified = "-unverified-" in reader
    exhaust_source_budget = withhold_unverified or "-preserve-" in reader
    test_reflection = external and reader == "numbered-external" and not interactive
    retain_raw = recover_read or recover_observe or (grep and external)
    if interactive:
        pytest.importorskip("avui")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

    if search:
        pytest.importorskip("semantiscan")
    if dependency:
        pytest.importorskip("tree_sitter_javascript")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    edited = workspace / ("candidate.js" if dependency else "candidate.txt")
    neighbor = workspace / "neighbor.txt"
    old, new, other = "ORIGINAL-NUMBERED-ROW", "CURRENT-NUMBERED-ROW", "UNCHANGED-NEIGHBOR-ROW"
    ending = "\r\n" if plain else "\n"
    nearby = "EDITED-FILE-NEARBY-CONTEXT"
    original_bytes = (old + ending + (nearby + ending if grep else "")
                      + ("padding " * 85 + ending if not interactive else "")).encode()
    if dependency:
        original_bytes = b"import './dependency';\nimport './stable';\n"
        (workspace / "dependency.js").write_text("export const dependency = 1;\n")
        (workspace / "stable.js").write_text("export const stable = 1;\n")
    edited.write_bytes(original_bytes)
    neighbor.write_text(other + "\n" + ("EXTRA-LATER-MATCH-ROW\n" if grep else ""), encoding="utf-8")
    final = "Verified the revised numbered source."
    prompt = "Check the source, change the selected line, and read it again."
    seen, observations = [], []
    dependency_query = {"query": "what does candidate.js import?", "strategy": "dependency"}
    edit_step = 2 if plain else 1
    reread_step = edit_step + int(not external)

    def answer(body):
        messages = body["messages"]
        text = json.dumps(messages)
        if "strategic planning agent" in text:
            return "1. Inspect both source files.\n2. Edit the candidate and verify its current revision."
        if "You are a reflective AI agent" in text:
            if recover_observe:
                observations.append(text)
                if len(observations) == 1:
                    assert "source_revision_superseded" in text and "read_current" in text
                    assert old not in text
            if test_reflection and len(seen) == 1:
                return f"STEP_COMPLETED: no\nPROGRESS: 0.5\nNEXT_FOCUS: Inspect {old}"
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        if replacement.TITLE in text and not body.get("tools"):
            return "Darwin source freshness"
        step = len(seen)
        seen.append(step)
        if step == 0:
            if plain:
                return "original", "read_file", {"path": edited.name}
            if grep:
                view = "lines" if reader == "grep-lines" else "grouped"
                return "original", "grep", {"pattern": "-ROW", "view": view, "max_results": 2, "after": 1}
            if search:
                if dependency:
                    return "original", "search_code", dependency_query
                return "original", "search_code", {"query": "ROW", "strategy": "lexical", "top_k": 2}
            return "original", "read_file_ranges", {"ranges": [{"path": edited.name}, {"path": neighbor.name}]}
        prefix = '{"recent_iterations"'
        history, = [content[content.index(prefix):] for message in messages
                    if prefix in (content := message.get("content") or "")]
        data, _ = json.JSONDecoder().raw_decode(history)
        if repeat and step == reread_step + 2:
            [duplicate] = [row for row in data["recent_iterations"] if (row.get("action") or {}).get("id") == "duplicate"]
            assert duplicate["tool_result"] is None and "REPEATED ACTION" in duplicate["observation"]["content"]
            return f"Final Answer: {final}"
        if step == reread_step + 1:
            [current] = [row for row in data["recent_iterations"] if (row.get("action") or {}).get("id") == "current"]
            if dependency:
                assert current["tool_result"]["execution_success"]
                assert "import './stable';" in current["tool_result"]["content"]
                assert "import './dependency';" not in current["tool_result"]["content"]
                return f"Final Answer: {final}"
            assert current["tool_result"]["execution_success"] and new in current["tool_result"]["content"]
            if not (plain and withhold_unverified):
                assert "sha256:" + hashlib.sha256(edited.read_bytes()).hexdigest() in current["tool_result"]["content"]
            if repeat:
                return "duplicate", "read_file_lines", current["action"]["arguments"]
            return f"Final Answer: {final}"
        [read] = [row for row in data["recent_iterations"] if (row.get("action") or {}).get("id") == "original"]
        result = read["tool_result"]["content"]
        if dependency:
            report = json.loads(result)
            assert report["repeat_search"] is True
            hits = report.get("results", report.get("search_results", []))
            assert [edge["imported"] for hit in hits for edge in hit.get("relationships", [])] == ["stable.js"]
            [stale] = [hit for hit in hits if hit.get("dependency_evidence_superseded")]
            assert stale["file_path"] == edited.name and "source_revision_superseded" not in stale
            return "current", "search_code", dependency_query
        if step == 1 and plain:
            assert old in result and "EXTERNAL-UNAPPROVED-EDIT" not in result
            if recover_read:
                edited.write_bytes(original_bytes)
            return "neighbor", "read_file", {"path": neighbor.name}
        if step == edit_step and not external:
            assert old in result
            if grep:
                assert nearby in result and "next_search" in result
                assert "EXTERNAL-UNAPPROVED-EDIT" not in result
                if recover_read:
                    edited.write_bytes(original_bytes)
            return "edit", "patch_file", {"path": edited.name, "old_string": old, "new_string": new}
        if exhaust_source_budget:
            assert step == reread_step
            if not withhold_unverified:
                assert old in result and "source_state" not in result
                return f"Final Answer: {final}"
            assert old not in json.dumps(read) and nearby not in result
            marker = {"path": str(edited), "source_state": "unavailable"}
            report = json.loads(result)
            if plain:
                assert report == marker
                [unaffected] = [row for row in data["recent_iterations"] if (row.get("action") or {}).get("id") == "neighbor"]
                assert other in unaffected["tool_result"]["content"]
            elif grep:
                assert report["source_verification_incomplete"] and report["rerun_search"]
                assert report["unverified_or_superseded_files"] == [marker]
                assert "next_search" not in report
                assert other in result or report["read_again"][0]["path"] == str(neighbor)
            else:
                changed, unaffected = report["results"]
                assert changed == marker
                assert other in json.dumps(unaffected) or unaffected["read_again"]["path"] == str(neighbor)
            assert "read_current" not in result
            if plain:
                return "current", "read_file", {"path": edited.name}
            return "current", "read_file_lines", {"path": edited.name, "limit": 1}
        assert "source_revision_superseded" in result, "Darwin carried stale source through the edit"
        assert old not in json.dumps(read)
        if plain:
            changed = json.loads(result)
            [unaffected] = [row for row in data["recent_iterations"] if (row.get("action") or {}).get("id") == "neighbor"]
            assert other in unaffected["tool_result"]["content"]
        elif grep:
            report = json.loads(result)
            assert "next_search" not in report and nearby not in result
            [changed] = report["superseded_files"]
            if interactive:
                [unaffected] = report["files"]
                assert other in json.dumps(unaffected)
            else:
                [read_again] = report["read_again"]
                assert read_again["path"] == str(neighbor)
        elif search:
            report = json.loads(result)
            assert report["repeat_search"] is True
            rows = {row["file_path"]: row for row in report.get("results", report.get("search_results", []))}
            changed, unchanged = rows[edited.name], rows[neighbor.name]
            if "content" in unchanged:
                assert other == unchanged["content"]
            else:
                assert unchanged["next_read"]["path"] == str(neighbor)
        else:
            changed, unaffected = json.loads(result)["results"]
            if "read_again" in unaffected:
                assert unaffected["read_again"]["path"] == str(neighbor)
            else:
                assert other in json.dumps(unaffected)
        assert step == reread_step
        if deleted:
            assert changed == {"source_revision_superseded": True, "source_state": "missing", "path": str(edited)}
            return f"Final Answer: {final}"
        cursor = changed["read_current"]
        assert cursor["path"] == str(edited)
        assert cursor["expected_revision"] == "sha256:" + hashlib.sha256(edited.read_bytes()).hexdigest()
        return "current", "read_file_lines", {**cursor, "limit": 1}

    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
from wairu.sessions.darwin_recording import DarwinRecording

original = DarwinEffectCheckpoint.settle
async def stop_after_edit(self, receipt, result, **options):
    await original(self, receipt, result, **options)
    if receipt["tool"] == "patch_file" and result.get("success"):
        os._exit(74)

checkpoint = DarwinRecording.checkpoint
async def stop_after_original_read(self, *, extra, **options):
    await checkpoint(self, extra=extra, **options)
    saved = extra.get("pending_read_observation") or {}
    if os.environ.get("STOP_AFTER_READ") and saved.get("act", {}).get("action", {}).get("id") == "original":
        os._exit(75)
    if (os.environ.get("STOP_AFTER_COMPLETED_READ") == str(extra.get("iteration"))
            and (extra.get("numbered_source_history") or os.environ.get("STOP_WITHOUT_SOURCE_HISTORY"))):
        os._exit(74)

DarwinRecording.checkpoint = stop_after_original_read
DarwinEffectCheckpoint.settle = stop_after_edit
main()
"""]
    provider = Script()
    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        before = profile.read_text() + "repl_record_turns = true\n"
        if not interactive:
            before += "headless_resume_snapshot = {max_observation_chars = 560}\n"
        if retain_raw:
            before += "headless_read_observation_bytes = 8192\n"
        if recover_observe or test_reflection:
            before = before.replace('mode = "on_failure"', 'mode = "always"')
        if recover_read:
            before += "source_live_max_paths = 0\n"
        batch = "\n[wairu.plugins.files]\nbatch_reads = true\n"
        if search:
            batch += '\n[wairu.plugins.semantiscan]\nenabled = true\nstrategy = "lexical"\n'
        source_budget = "source_live_max_bytes = 4096\n" if exhaust_source_budget else ""
        policy = f"withhold_unverified_restored_sources = {str(withhold_unverified).lower()}\n" if exhaust_source_budget else ""
        profile.write_text(before + source_budget + policy + batch)
        entry = Path(sys.executable).with_name("wairu")
        common = ["--config", str(profile)]
        initial_env = {**env, "STOP_AFTER_COMPLETED_READ": str(edit_step)} if external else env
        if search:
            initial_env["STOP_WITHOUT_SOURCE_HISTORY"] = "1"
        if interactive:
            command = [*common, "run", "--engine", "darwin", "--session", "source-history", "--tui-backend", "avui"]
            with Peer([*launcher, *command], initial_env, workspace, 75, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                if not external:
                    peer.terminal(b"/allow 1")
                    peer.send(b"/allow 1\r")

                def stopped():
                    outcome = peer.process.poll()
                    if outcome is None and select.select([peer.output], [], [], 0)[0]:
                        try:
                            peer.read("the Darwin process cut")
                        except ValueError:
                            outcome = peer.process.wait(timeout=2)
                    return None if outcome is None else (outcome,)

                assert until(stopped, seconds=25) == (74,), provider.failures
        else:
            initial_tool = "read_file" if plain else "grep" if grep else "search_code" if search else "read_file_ranges"
            tools = f"{initial_tool},read_file_lines,patch_file"
            code, expired, output, error = replacement.invoke(launcher[0], [
                *launcher[1:], *common, "--engine", "darwin", "--record-turn", "--output-format", "jsonl",
                "--allowed-tools", tools, "-p", prompt,
            ], {**env, "STOP_AFTER_READ": "1"} if recover_read or recover_observe else initial_env, workspace, 75)
            assert (code, expired) == (75 if recover_read or recover_observe else 74, False), (provider.failures, output, error)
            turn = next(row["turn_id"] for line in output.splitlines()
                        if (row := json.loads(line))["type"] == "turn.opened")
            if recover_read:
                assert seen == [0] and edited.read_bytes() == original_bytes
                edited.write_text("EXTERNAL-UNAPPROVED-EDIT", encoding="utf-8")
                code, expired, output, error = replacement.invoke(
                    launcher[0], [*launcher[1:], *common, "--resume-turn", turn, "--output-format", "jsonl"], env, workspace, 75,
                )
                assert (code, expired) == (74, False), (provider.failures, output, error)
        assert seen == list(range(reread_step))
        assert not observations
        if external:
            assert edited.read_bytes() == original_bytes
            if dependency:
                (workspace / "dependency.ts").write_text("export const dependency = 2;\n")
            elif deleted:
                edited.unlink()
            else:
                edited.write_bytes(original_bytes.replace(old.encode(), new.encode()))
                if exhaust_source_budget:
                    with edited.open("ab") as stream:
                        stream.write(b"padding beyond the source check budget\n" * 300)
        if dependency:
            assert edited.read_bytes() == original_bytes
        else:
            assert not edited.exists() if deleted else new in edited.read_text()
        option = "retire_whole_file_sources" if plain else "retire_grep_sources" if grep else "retire_stale_tool_sources"
        if search:
            option = "retire_workspace_search_sources"
        resume_policy = "withhold_unverified_restored_sources = false\n" if exhaust_source_budget else ""
        profile.write_text(before + f"{option} = false\n" + ("source_live_max_paths = 0\n" if external else "")
                           + resume_policy + batch)
        if interactive:
            with Peer([str(entry), *command], env, workspace, 75, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                assert peer.terminal(final.encode(), b"Progress stalled.") == final.encode(), provider.failures
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            code, expired, output, error = replacement.invoke(
                entry, [*common, "--resume-turn", turn, "--output-format", "json"], env, workspace, 75,
            )
            assert (code, expired) == (0, False), (provider.failures, output, error)
            assert final.encode() in output
        finish_steps = 1 if deleted or (exhaust_source_budget and not withhold_unverified) else 2 + int(repeat)
        assert not provider.failures and seen == list(range(reread_step + finish_steps))
        if recover_observe:
            assert len(observations) >= 2

    db = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as connection:
        checkpoints = [json.loads(value) for (value,) in connection.execute(
            "SELECT body FROM events WHERE kind = 'darwin.checkpoint' ORDER BY seq",
        )]
    [read] = next(row["numbered_source_history"] for row in checkpoints if row.get("numbered_source_history"))
    assert old not in json.dumps(read) and read["call"] == "original"
    if search:
        assert read["tool"] == "search_code"
    if dependency:
        def targets(receipt):
            return [edge["imported"] for hit in receipt["cursors"] for edge in hit["relationships"]]

        refreshed = next(receipt for row in checkpoints for receipt in (row.get("numbered_source_history") or [])
                         if receipt["call"] == "current")
        assert targets(read) == ["dependency.js", "stable.js"]
        assert targets(refreshed) == ["stable.js"]
    if plain:
        assert read["cursors"] == [{"path": str(edited), "expected_revision": "sha256:" + hashlib.sha256(original_bytes).hexdigest()}]
        assert edited.read_bytes().startswith((new + ending).encode())
        if withhold_unverified:
            refreshed = next(receipt for row in checkpoints for receipt in (row.get("numbered_source_history") or [])
                             if receipt["call"] == "current")
            assert refreshed["cursors"] == [{"path": str(edited),
                                             "expected_revision": "sha256:" + hashlib.sha256(edited.read_bytes()).hexdigest()}]
    if retain_raw:
        pending = next(row["pending_read_observation"] for row in checkpoints if row.get("pending_read_observation"))
        assert old in pending["result"]["content"]
        from wairu.sessions.journal import contract_digest

        assert read["digest"] == contract_digest(pending["result"]["content"])
        if plain:
            assert pending["plain"] == read
    original_result = next(row["state"]["iterations"][0]["tool_result"] for row in checkpoints
                           if row.get("numbered_source_history") and row.get("state", {}).get("iterations"))
    if grep and retain_raw:
        prefix = original_result["content"].removesuffix("...[truncated]")
        assert pending["result"]["content"].startswith(prefix)
    elif not dependency:
        assert old in original_result["content"]
    if test_reflection:
        original_reflection = next(row["state"]["iterations"][0]["reflection"] for row in checkpoints
                                   if row.get("numbered_source_history") and row.get("state", {}).get("iterations"))
        assert old in original_reflection["next_focus"]


@pytest.mark.parametrize("surface,pre_hook", [("headless", False), ("headless", True), ("avui", False)],
                         ids=["headless", "pre-hook", "avui"])
def test_darwin_reopens_a_native_read_selected_before_dispatch(tmp_path, monkeypatch, surface, pre_hook):
    if surface == "avui":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("BEFORE_READ\n")
    barrier, ledger = tmp_path / "reader-admitted", tmp_path / "pre-tool.log"
    stop_before_read = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import tool_dispatch

execute_tool = tool_dispatch.execute_tool

async def hold(definition, arguments, **options):
    if definition.name == "read_file_lines":
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(60)
    return await execute_tool(definition, arguments, **options)

tool_dispatch.execute_tool = hold
main()
"""]
    provider = Script()

    def propose(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Read the candidate.\n2. Report the line."
        return "original-read", "read_file_lines", {"path": source.name, "offset": 1, "limit": 1}

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "recover_read_decisions = true\n"
                           + f"{'repl' if surface == 'avui' else 'headless'}_read_observation_bytes = 4096\n"
                           + "headless_observe_shell_results = false\nheadless_observe_file_edits = false\n"
                           + "repl_record_turns = true\n")
        if pre_hook:
            hook = tmp_path / "pre.py"
            hook.write_text(f"with open({str(ledger)!r}, 'a') as stream: print('pre-tool', file=stream)\n")
            with profile.open("a") as config:
                config.write("max_phase_input_tokens = 65536\n")
                config.write(f"\n[wairu.hooks]\npre_tool = {json.dumps([sys.executable, '-B', str(hook)])}\n")
        prompt = "Read the candidate and report its contents."
        if surface == "headless":
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", "read_file_lines",
                "--output-format", "jsonl", "-p", prompt,
            ], barrier.is_file, cli=stop_before_read)
        else:
            terminal = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner", "--tui-backend", "avui"]
            with Peer([*stop_before_read, *terminal], env, workspace, 70, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.exists()
                peer.kill()
            [recorded] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            turn = recorded["id"]
        assert len(provider.requests) == 2 and not provider.failures
        expected_hooks = ["pre-tool"] if pre_hook else []
        assert (ledger.read_text().splitlines() if ledger.exists() else []) == expected_hooks
        saved = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert saved["pending_native_decision"]["tool"] == "read_file_lines" and saved["iterations"] == 0
        assert "pending_read_observation" not in saved
        source.write_text("AFTER_READ_RESUME\n")

        def answer(body):
            context = json.dumps(body["messages"])
            assert "AFTER_READ_RESUME" in context and "BEFORE_READ" not in context
            assert "strategic planning agent" not in context
            return "Final Answer: The original read continued."

        provider.answer = answer
        profile.write_text(profile.read_text().replace("recover_read_decisions = true", "recover_read_decisions = false"))
        if surface == "headless":
            done = invoke(workspace, env, profile, "--resume-turn", turn, timeout=70)
            assert done.returncode == 0 and "The original read continued." in done.stdout, (done.stderr, provider.failures)
        else:
            entry = Path(sys.executable).with_name("wairu")
            with Peer([str(entry), *terminal], env, workspace, 70, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The original read continued.")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
        assert len(provider.requests) == 3 and not provider.failures
        assert (ledger.read_text().splitlines() if ledger.exists() else []) == expected_hooks
        shown = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert shown["state"] == "completed" and shown["native_effects_count"] == 0
        assert "pending_read_observation" not in shown and "pending_native_decision" not in shown


@pytest.mark.parametrize("case", ["saved-grep", "live-glob", "stale-cursor", "avui-grep"])
def test_darwin_recovers_workspace_search_without_losing_its_scope(tmp_path, monkeypatch, case):
    import re

    if case == "avui-grep":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    original = workspace / "original.txt"
    original.write_text("NEEDLE original search match\nNEEDLE second match\n")
    original_revision = hashlib.sha256(original.read_bytes()).hexdigest()
    barrier = tmp_path / "search-cut"
    saved_result = case.endswith("grep")
    target = "glob" if case == "live-glob" else "grep"
    pause = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from llmcore.agents.cognitive.phases import cycle
from wairu.cli.main import main
from wairu.sessions import tool_dispatch

execute, act = tool_dispatch.execute_tool, cycle.act_phase
marker = Path({str(barrier)!r})

async def before_search(tool, arguments, **options):
    if tool.name == {target!r} and ({case!r} == 'live-glob' or arguments.get('cursor')):
        marker.touch()
        await asyncio.sleep(60)
    return await execute(tool, arguments, **options)

async def after_search(*args, **kwargs):
    result = await act(*args, **kwargs)
    if kwargs['act_input'].tool_call.name == 'grep' and result.success:
        marker.touch()
        await asyncio.sleep(60)
    return result

if {saved_result!r}:
    cycle.act_phase = after_search
else:
    tool_dispatch.execute_tool = before_search
main()
"""]
    provider = Script()
    search = {"pattern": "*.txt" if target == "glob" else "NEEDLE", "path": ".", "max_results": 1}

    def propose(body):
        context = json.dumps(body["messages"])
        if "strategic planning agent" in context:
            return "1. Search the checkout.\n2. Report the result."
        if case == "stale-cursor" and (cursor := re.search(r"v1\.1\.[a-f0-9]{64}\.[a-f0-9]{64}", context)):
            return "next-page", target, {**search, "cursor": cursor[0]}
        return "first-search", target, search

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        surface = "repl" if case == "avui-grep" else "headless"
        profile.write_text(profile.read_text() + "recover_read_decisions = true\n"
                           + f"{surface}_read_observation_bytes = 8192\n"
                           + "headless_observe_shell_results = false\nheadless_observe_file_edits = false\n"
                           + "repl_record_turns = true\n")
        prompt = "Run the workspace search and report the evidence."
        if case == "avui-grep":
            terminal = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner", "--tui-backend", "avui"]
            with Peer([*pause, *terminal], env, workspace, 75, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.exists()
                peer.kill()
            [recorded] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            turn = recorded["id"]
        else:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", target, "--output-format", "jsonl", "-p", prompt,
            ], barrier.is_file, cli=pause, timeout=75)

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=75)

        initial = json.loads(run("turn", "show", turn).stdout)
        if saved_result:
            assert initial["pending_read_observation"]["tool"] == "grep" and "pending_native_decision" not in initial
        else:
            assert initial["pending_native_decision"]["tool"] == target and "pending_read_observation" not in initial
        assert len(provider.requests) == (3 if case == "stale-cursor" else 2) and not provider.failures
        original.rename(workspace / "replacement.txt")
        (workspace / "replacement.txt").write_text("NEEDLE replacement content\n")
        with profile.open("a") as config:
            config.write("observe_workspace_searches = false\n")

        def finish(body):
            context = json.dumps(body["messages"])
            assert "strategic planning agent" not in context
            if case == "avui-grep":
                assert all(marker in context for marker in ("original.txt", "source_revision_superseded", "missing", "rerun_search"))
                assert all(excerpt not in context for excerpt in ("original search match", "replacement content"))
            elif saved_result:
                assert "original search match" in context and original_revision in context
                assert "replacement content" not in context
            elif case == "live-glob":
                assert "replacement.txt" in context and "original.txt" not in context
            else:
                assert "Earlier matches changed" in context and "replacement content" not in context
                if "You are a reflective AI agent" in context:
                    return "STEP_COMPLETED: no\nPROGRESS: 0.5"
            return "Final Answer: The workspace search settled."

        provider.answer = finish
        if case == "avui-grep":
            entry = Path(sys.executable).with_name("wairu")
            with Peer([str(entry), *terminal], env, workspace, 75, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The workspace search settled.")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            completed = run("--resume-turn", turn)
            assert completed.returncode == 0 and "The workspace search settled." in completed.stdout, (completed.stderr, provider.failures)
        assert not provider.failures
        status = json.loads(run("turn", "show", turn).stdout)
        assert status["state"] == "completed" and status["native_effects_count"] == 0
        with sqlite3.connect(Path(env["XDG_DATA_HOME"]).joinpath("wairu/journal/sessions.sqlite3").as_uri() + "?mode=ro",
                             uri=True) as database:
            observations = [(seq, observation) for seq, body in database.execute(
                "SELECT seq, body FROM events WHERE stream=? AND kind='darwin.checkpoint'", (turn,),
            ) if (observation := json.loads(body).get("pending_read_observation"))]
        [(sequence, observation)] = observations  # Only the completed first page is retained after a stale continuation.
        if saved_result:
            content = observation["result"]["content"]
            assert "original search match" in content and original_revision in content
        detail = run("turn", "receipt", turn, str(sequence), "--json")
        assert detail.returncode == 0, detail.stderr
        receipt = json.loads(detail.stdout)
        assert (receipt["tool"], receipt["state"], receipt["source_read"]) == (target, "succeeded", True)
        assert receipt["receipts"] == {"result": sequence} and receipt["turn_id"] == turn


@pytest.mark.parametrize("boundary", ["due", "running", "settled", "unretained", "unretained-live", "avui"])
def test_darwin_recovers_a_read_and_its_post_tool_hook_in_order(tmp_path, monkeypatch, boundary):
    if boundary == "avui":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("ORIGINAL_READ_FOR_HOOK\n")
    barrier, ledger = tmp_path / "hook-boundary", tmp_path / "hook.jsonl"
    hook = tmp_path / "hook.py"
    hook.write_text(f"import sys\nwith open({str(ledger)!r}, 'a') as log: log.write(sys.stdin.read().strip() + '\\n')\n")
    edge = "due" if boundary == "avui" else boundary
    stop = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_read_observation import READ_OBSERVATION, READ_POST_HOOK
from wairu.sessions.darwin_recording import DarwinRecording

checkpoint = DarwinRecording.checkpoint

async def hold(self, *, extra, **kwargs):
    completing = "pending_tool_hook" in extra and extra["pending_tool_hook"] is None and self.extra.get(READ_POST_HOOK)
    if {edge!r} == "running" and completing:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(60)
    await checkpoint(self, extra=extra, **kwargs)
    if ({edge!r} == "due" and extra.get(READ_OBSERVATION)) or ({edge!r} in ("settled", "unretained") and completing):
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(60)

DarwinRecording.checkpoint = hold
main()
"""]
    provider = Script()

    def propose(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Read the candidate.\n2. Report the line."
        if boundary == "unretained-live" and "ORIGINAL_READ_FOR_HOOK" in messages:
            return "Final Answer: The live read and hook settled."
        return "hooked-read", "read_file_lines", {"path": source.name, "offset": 1, "limit": 1}

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        limit = 32 if boundary.startswith("unretained") else 4096
        surface = "repl" if boundary == "avui" else "headless"
        command = [sys.executable, "-B", str(hook)]
        profile.write_text(profile.read_text() + f"recover_read_decisions = true\n{surface}_read_observation_bytes = {limit}\n"
                           + "headless_observe_shell_results = false\nheadless_observe_file_edits = false\nrepl_record_turns = true\n"
                           + f"\n[wairu.hooks]\npost_tool = {json.dumps(command)}\n")
        prompt = "Read the candidate and report its contents."
        if boundary == "unretained-live":
            complete = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--allowed-tools",
                              "read_file_lines", "--output-format", "jsonl", "-p", prompt, timeout=75)
            assert complete.returncode == 0 and "The live read and hook settled." in complete.stdout
            turn = next(row["turn_id"] for line in complete.stdout.splitlines()
                        if (row := json.loads(line))["type"] == "turn.opened")
            shown = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
            assert shown["state"] == "completed" and "unretained_hooked_read" not in shown
            assert len(provider.requests) == 3 and len(ledger.read_text().splitlines()) == 1 and not provider.failures
            return
        if boundary == "avui":
            terminal = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner", "--tui-backend", "avui"]
            with Peer([*stop, *terminal], env, workspace, 70, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.exists()
                peer.kill()
            [recorded] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            turn = recorded["id"]
        else:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", "read_file_lines",
                "--output-format", "jsonl", "-p", prompt,
            ], barrier.is_file, cli=stop, timeout=75)

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=75)

        saved = json.loads(run("turn", "show", turn).stdout)
        assert len(provider.requests) == 2 and not provider.failures
        assert ledger.exists() == (edge != "due")
        assert ("pending_read_observation" in saved) == (edge != "unretained")
        assert ("pending_tool_hook" in saved) == (edge == "running")
        assert ("unretained_hooked_read" in saved) == (edge == "unretained")
        assert "pending_native_decision" not in saved
        resume = ("--resume-turn", turn)
        if edge == "running":
            blocked = run(*resume)
            assert blocked.returncode != 0 and "has an unknown outcome" in blocked.stderr
            assert len(provider.requests) == 2
            skipped = run("turn", "skip-hook", turn, "--at", str(saved["through_seq"]))
            assert skipped.returncode == 0 and json.loads(skipped.stdout)["outcome"] == "unknown"
        elif edge == "unretained":
            blocked = run(*resume)
            assert blocked.returncode != 0 and "read result was not retained" in blocked.stderr
            assert len(provider.requests) == 2 and len(ledger.read_text().splitlines()) == 1
            return
        elif boundary == "due":
            original = profile.read_text()
            profile.write_text(original.replace(json.dumps(command), json.dumps([*command, "changed-scope"])))
            blocked = run(*resume)
            assert blocked.returncode != 0 and len(provider.requests) == 2 and not ledger.exists()
            profile.write_text(original)
        source.write_text("CHANGED_AFTER_READ\n")

        def answer(body):
            messages = json.dumps(body["messages"])
            assert "ORIGINAL_READ_FOR_HOOK" in messages and "CHANGED_AFTER_READ" not in messages
            assert "strategic planning agent" not in messages
            return "Final Answer: The saved read and hook settled."

        provider.answer = answer
        if boundary == "avui":
            entry = Path(sys.executable).with_name("wairu")
            with Peer([str(entry), *terminal], env, workspace, 70, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The saved read and hook settled.")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            completed = run(*resume)
            assert completed.returncode == 0 and "The saved read and hook settled." in completed.stdout, completed.stderr
        assert len(provider.requests) == 3 and not provider.failures
        [summary] = [json.loads(row) for row in ledger.read_text().splitlines()]
        assert summary["tool"] == "read_file_lines" and "ORIGINAL_READ_FOR_HOOK" in summary["result"]


@pytest.mark.parametrize("case", [
    "lines", "ranges", "stale-edit", "over-limit", "private", "interrupted-hook", "plain-interrupted-hook",
])
def test_headless_darwin_recovers_an_original_source_read(tmp_path, case):
    import sqlite3

    from llmcore.agents.cognitive.models import ObserveResumeCheckpoint

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    original = "private-value-only-for-the-read-fixture-782371" if case == "private" else "LINE_FROM_ORIGINAL_READ"
    changed = "LINE_CHANGED_WHILE_DARWIN_WAS_STOPPED"
    source.write_text(original + "\n", encoding="utf-8")
    original_revision = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    barrier, ledger, release = (tmp_path / name for name in ("read-returned", "hooks", "release-hook"))
    read = {"path": source.name, "offset": 1, "limit": 1}
    interrupted_hook = case.endswith("interrupted-hook")
    tool = "read_file_ranges" if case == "ranges" else "read_file_lines"
    args = read
    if case == "plain-interrupted-hook":
        tool, args = "read_file", {"path": source.name}
    elif case == "ranges":
        other = workspace / "auxiliary.txt"
        other.write_text("ORIGINAL_AUXILIARY_RANGE\n", encoding="utf-8")
        args = {"ranges": [read, {**read, "path": other.name}]}
    before_observe = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from llmcore.agents.cognitive.phases import cycle
from wairu.cli.main import main
act = cycle.act_phase
async def stop(*args, **kwargs):
    output = await act(*args, **kwargs)
    if kwargs['act_input'].tool_call.name == {tool!r} and output.success:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(60)
    return output
cycle.act_phase = stop
main()
"""]
    hook = tmp_path / "post.py"
    hook.write_text(
        "import os, time\nfrom pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(os.environ['WAIRU_TOOL_NAME'], file=log)\n"
        + (f"Path({str(barrier)!r}).touch()\ndeadline = time.monotonic() + 18\n"
           f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
           if interrupted_hook else "")
    )
    provider = Script()

    def propose(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Inspect the selected file.\n2. Report the observed source."
        return "original-read", tool, args

    provider.answer = propose
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if case == "private":
            env["WAIRU_READ_FIXTURE_TOKEN"] = original
        budget = 32 if case == "over-limit" else 4096
        observe_edits = case in {"stale-edit", "plain-interrupted-hook"}
        profile.write_text(profile.read_text() + f"headless_read_observation_bytes = {budget}\n"
                           + "headless_observe_shell_results = false\n"
                           + f"headless_observe_file_edits = {'true' if observe_edits else 'false'}\n"
                           + ("\n[wairu.plugins.files]\nbatch_reads = true\n" if case == "ranges" else "")
                           + f"\n[wairu.hooks]\npost_tool = {json.dumps([sys.executable, '-B', str(hook)])}\n")
        allowed_tools = f"{tool},patch_file" if case == "stale-edit" else tool
        try:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", allowed_tools, "--output-format", "jsonl",
                "-p", "Read the candidate and act only on verified source.",
            ], barrier.is_file, cli=CLI if interrupted_hook else before_observe, timeout=120)
        finally:
            release.touch()

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=180 if case == "stale-edit" else 90)

        shown = run("turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        status = json.loads(shown.stdout)
        assert status["state"] == "open" and status["iterations"] == 0 and original not in shown.stdout
        assert len(provider.requests) == 2 and ledger.read_text().splitlines() == [tool]
        journal = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
        resume = ("--resume-turn", turn, "--output-format", "json")
        if case in {"over-limit", "private"} or interrupted_hook:
            assert "pending_read_observation" not in status
            if case in {"over-limit", "private"}:
                with sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True) as database:
                    assert not any(original in body for (body,) in database.execute("SELECT body FROM events"))
            if interrupted_hook:
                assert status["pending_tool_hook"] == {"tool": tool, "phase": "post_tool"}
                refused = run(*resume)
                assert refused.returncode != 0 and "has an unknown outcome" in refused.stderr
                assert len(provider.requests) == 2 and ledger.read_text().splitlines() == [tool]
            return
        pending = status["pending_read_observation"]
        assert pending["tool"] == tool and pending["iteration"] == 1 and len(original) < pending["bytes"] <= budget
        source.write_text(changed + "\n", encoding="utf-8")
        if case == "ranges":
            other.write_text("CHANGED_AUXILIARY_RANGE\n", encoding="utf-8")
        changed_revision = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
        profile.write_text(profile.read_text().replace(f"headless_read_observation_bytes = {budget}",
                                                       "headless_read_observation_bytes = 0"))
        decisions = []

        def finish(body):
            messages = json.dumps(body["messages"])
            if case == "stale-edit":
                with (tmp_path / "edit-request-messages.jsonl").open("a", encoding="utf-8") as wire:
                    print(messages, file=wire)
            assert "strategic planning agent" not in messages
            if "You are a reflective AI agent" in messages:
                return "STEP_COMPLETED: no\nPROGRESS: 0.5"
            if not decisions:
                assert original in messages and original_revision in messages and changed not in messages
                if case == "ranges":
                    assert "ORIGINAL_AUXILIARY_RANGE" in messages and "CHANGED_AUXILIARY_RANGE" not in messages
            if case == "stale-edit":
                if not decisions:
                    decisions.append("stale")
                    return "stale-edit", "patch_file", {"path": source.name, "old_string": changed, "new_string": "REPAIRED",
                                                        "expected_revision": original_revision}
                if decisions == ["stale"]:
                    assert source.read_text() == changed + "\n"
                    assert "Stale file revision" in messages
                    decisions.append("fresh-read")
                    return "fresh-read", tool, read
                if decisions == ["stale", "fresh-read"]:
                    assert changed in messages and changed_revision in messages
                    decisions.append("duplicate-read")
                    return "duplicate-read", tool, read
                if decisions == ["stale", "fresh-read", "duplicate-read"]:
                    assert "REPEATED ACTION" in messages
                    decisions.append("current-edit")
                    return "current-edit", "patch_file", {"path": source.name, "old_string": changed, "new_string": "REPAIRED",
                                                          "expected_revision": changed_revision}
            decisions.append("answer")
            return "Final Answer: The original source observation was recovered."

        provider.answer = finish
        resumed = run(*resume)
        assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
        result = json.loads(resumed.stdout)
        assert result["response"] == "The original source observation was recovered."
        recovered = [item for item in result["tool_calls"] if item.get("recovered")]
        assert len(recovered) == 1 and recovered[0]["name"] == tool and recovered[0]["ok"]
        if "tool_call_already_counted" in ObserveResumeCheckpoint.model_fields:
            with sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True) as database:
                states = [payload["state"] for (body,) in database.execute(
                    "SELECT body FROM events WHERE kind='darwin.checkpoint' ORDER BY seq"
                ) if (payload := json.loads(body)).get("final_ready")]
            assert states[-1]["metrics"]["total_tool_calls"] == len(result["tool_calls"])
        closed = json.loads(run("turn", "show", turn).stdout)
        assert closed["state"] == "completed" and "pending_read_observation" not in closed
        if case == "stale-edit":
            assert decisions == ["stale", "fresh-read", "duplicate-read", "current-edit", "answer"]
            assert source.read_text() == "REPAIRED\n" and ledger.read_text().splitlines() == [tool, tool, "patch_file"]
        else:
            assert len(provider.requests) == 3 and source.read_text() == changed + "\n"
            assert ledger.read_text().splitlines() == [tool]
            assert decisions == ["answer"] and closed["iterations"] == 2
            calls = len(provider.requests)
            assert json.loads(run(*resume).stdout) == result and len(provider.requests) == calls
            if case == "ranges":
                watch = run("turn", "watch", turn, "--once", "--json")
                assert watch.returncode == 0 and original not in watch.stdout
                [observed] = [event for line in watch.stdout.splitlines() for event in json.loads(line).get("events", ())
                              if event["type"] == "darwin.read_observation_committed"]
                assert observed["tool"] == tool and observed["iteration"] == 1 and observed["bytes"] == pending["bytes"]


@pytest.mark.parametrize("masked_runner,boundary", [
    pytest.param(None, "saved", id="nonzero"),
    pytest.param("go_test", "saved", id="masked-go"),
    pytest.param("vitest", "saved", id="masked-vitest"),
    pytest.param(None, "exit", id="exit-before-receipt"),
    pytest.param("vitest", "exit", id="masked-exit-before-receipt"),
    pytest.param("go_test", "queued", id="queued-checkpoint"),
    pytest.param(None, "hook-due", id="checkpoint-post-hook"),
    pytest.param(None, "guard-ready", id="checkpoint-pre-guard"),
    pytest.param(None, "guard-isolated", id="checkpoint-isolated-guard"),
    pytest.param("vitest", "lost-output", id="missing-checkpoint-output"),
])
def test_recorded_darwin_resumes_with_saved_verifier_diagnosis(tmp_path, masked_runner, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger = tmp_path / "invocations"
    barrier = tmp_path / "native-exit"
    secret_marker = "sk-fixtureOnlyNeverSendThisText"
    failed_exit = 0 if masked_runner else 7
    has_guard = boundary in {"guard-ready", "guard-isolated"}
    isolated = boundary == "guard-isolated"
    failures = {
        "go_test": "FAIL\texample.org/fixture\t0.004s\nFAIL",
        "vitest": " Test Files  1 failed (1)\n      Tests  no tests\n   Start at  14:00:02\n   Duration  128ms",
    }
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(value, file=log)\n"
        "if value != 'AFTER':\n"
        f"    print('Set candidate to AFTER. token={secret_marker}')\n"
        + (f"    print({failures[masked_runner]!r})\n" if masked_runner else "")
        + f"    raise SystemExit({failed_exit})\n"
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
            if masked_runner:
                assert masked_runner in messages and "inconsistent" in messages
            return "edit", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
        return "Final Answer: Repaired the candidate."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text() + "headless_check_after_iterations = 1\n")
        if boundary == "hook-due":
            hook = tmp_path / "observe.py"
            hooks = tmp_path / "hook-results"
            hook.write_text(
                "import json, os, sys\nfrom pathlib import Path\n"
                "if os.environ['WAIRU_TOOL_NAME'] == 'run_command':\n"
                f"    with Path({str(hooks)!r}).open('a') as out: print(json.load(sys.stdin)['success'], file=out)\n"
            )
            profile.write_text(profile.read_text() + f"\n[wairu.hooks]\npost_tool = {json.dumps([sys.executable, str(hook)])}\n")
        if has_guard:
            guard = tmp_path / "guard.py"
            guards = tmp_path / "guard-results"
            guard.write_text(
                "import os\nfrom pathlib import Path\n"
                "if os.environ['WAIRU_TOOL_NAME'] == 'run_command':\n"
                f"    with Path({str(guards)!r}).open('a') as out: print('guard', file=out)\n"
            )
            profile.write_text(
                profile.read_text() + "\n[wairu.hooks]\nrequire_pre_tool = true\n"
                f"pre_tool = {json.dumps([sys.executable, str(guard)])}\n"
            )
        launcher = (hold_after_shell_exit(barrier) if boundary == "saved" else
                    hold_verifier_job_checkpoint(
                        barrier, queued=boundary == "queued", early=True, before_post_hook=boundary == "hook-due",
                    ))
        if has_guard:
            launcher = hold_verifier_pre_guard(barrier, "allowed")
        source = ()
        if isolated:
            key_file = tmp_path / "fixture-credentials.env"
            parked_key_file = tmp_path / "fixture-credentials.parked"
            key_file.write_text(f"DARWIN_KEY={replacement.KEY}\n")
            profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
            source = ("--key-from-dotenv", str(key_file), "DARWIN_KEY")
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--record-turn", "--output-format", "jsonl",
            "--allowed-tools", "read_file_lines,patch_file,run_command", "--require-check", f"{sys.executable} -B ../verify.py",
            *(["--provider", "deepseek", "--model", replacement.MODEL, *source] if isolated else []),
            "-p", "Repair the candidate if necessary.",
        ], barrier.is_file, cli=launcher)
        if boundary == "queued" or has_guard:
            assert not ledger.exists()
        else:
            assert ledger.read_text() == "BEFORE\n"
        if boundary == "hook-due":
            assert not hooks.exists()
        snapshot = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
        if has_guard:
            assert snapshot["verifier_guard_allowed"] and snapshot["recovery"]["kind"] == "resume", snapshot
            assert "--key-from-dotenv" not in snapshot["recovery"]["command"]
            job_id = snapshot["verifier_guard_job_id"]
        elif boundary != "saved":
            assert snapshot["pending_verifier"] and snapshot["recovery"]["kind"] == "resume", snapshot
            assert snapshot["verifier_job_state"] == ("queued" if boundary == "queued" else "exited")
        if not has_guard:
            job_id = snapshot["checkpoint_verifier_job_id"]
        if boundary == "queued":
            profile.write_text(profile.read_text().replace("headless_check_after_iterations = 1", "headless_check_after_iterations = 0"))
        before = len(provider.requests)
        if has_guard or boundary == "queued":
            online = profile.read_text()
            if isolated:
                key_file.rename(parked_key_file)
            else:
                profile.write_text(online.replace(f'api_key="{replacement.KEY}"\n', ""))
            offline = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
            assert offline.returncode != 0
            if isolated:
                assert "recorded Darwin credential loading mode" in offline.stderr
                next_step = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout)
                assert next_step["requires_dotenv_key"] and "--key-from-dotenv" in next_step["recovery"]["command"]
                parked_key_file.rename(key_file)
            else:
                assert json.loads(offline.stdout)["state"] == "provider_credentials_required"
                profile.write_text(online)
            assert len(provider.requests) == before and ledger.read_text().splitlines() == ["BEFORE"]
            saved = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
            assert saved["checkpoint_verifier_job_id"] == job_id
            assert saved["required_check"]["checkpoint"]["exit_code"] == failed_exit
        if boundary == "lost-output":
            jobs_path = Path(env["XDG_DATA_HOME"]) / "wairu/journal/process-jobs/sessions.sqlite3"
            with sqlite3.connect(jobs_path) as db:
                assert db.execute("DELETE FROM local_job_bytes WHERE job=?", (job_id,)).rowcount > 0
        recovered = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", *source)
        if boundary == "lost-output":
            assert recovered.returncode == 1 and "verifier's stdout evidence is no longer retained" in recovered.stderr
            assert ledger.read_text() == "BEFORE\n" and len(provider.requests) == before
            return
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert not provider.failures
        assert len(provider.requests) > before and secret_marker not in json.dumps(provider.requests)
        closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert closed["checkpoint_verifier_job_id"] == job_id and closed["verifier_job_id"] != job_id
        watch = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--json")
        [event] = [event for line in watch.stdout.splitlines() for event in json.loads(line).get("events", ())
                   if event.get("job_id") == job_id and event.get("state") in {"failed", "inconsistent"}]
        assert event["iteration"] == 1 and event["exit_code"] == failed_exit

    payload = json.loads(recovered.stdout)
    assert payload["response"] == "Repaired the candidate."
    checkpoint = payload["required_check"]["checkpoint"]
    assert checkpoint["exit_code"] == failed_exit
    assert checkpoint["status"] == ("inconsistent" if masked_runner else "failed")
    assert payload["required_check"]["status"] == "passed"
    checks = [row for row in payload["tool_calls"] if row["name"] == "run_command"]
    assert [row["exit_code"] for row in checks] == [failed_exit, 0]
    assert [row["ok"] for row in checks] == [False, True]
    assert target.read_text() == "AFTER\n" and ledger.read_text() == "BEFORE\nAFTER\n"
    if boundary == "hook-due":
        assert hooks.read_text().splitlines() == ["False", "True"]
    if has_guard:
        assert guards.read_text().splitlines() == ["guard", "guard"]
