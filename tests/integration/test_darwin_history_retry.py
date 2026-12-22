"""Qualify a shorter Darwin decision on the installed native transport."""

import json
import sys
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script


def hold_after_history_rejection(barrier):
    return [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_history_retry import HISTORY_RETRY
from wairu.sessions.darwin_recording import DarwinRecording
saved = DarwinRecording.checkpoint

async def checkpoint(self, *, extra, **options):
    await saved(self, extra=extra, **options)
    if HISTORY_RETRY in extra:
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()

DarwinRecording.checkpoint = checkpoint
main()
"""]


@pytest.mark.parametrize("surface", ["headless", "classic-to-next", "ordinary-400", "retry-400", "local-limit"])
def test_darwin_retries_only_a_definitively_rejected_decision(tmp_path, monkeypatch, surface):
    from llmcore.context.native_input import measure_native_input

    terminal = surface == "classic-to-next"
    recover = surface in {"headless", "classic-to-next"}
    if terminal:
        pytest.importorskip("avui")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "first.txt").write_text("FIRST_EVIDENCE " + "x" * 700 + "\n")
    (workspace / "second.txt").write_text("SECOND_EVIDENCE " + "y" * 700 + "\n")
    prompt = "Read the two evidence files before reporting."
    final = "Both evidence files were read."
    rejected = []
    provider = Script()
    calibrating = surface == "local-limit"

    def answer(body):
        messages = "\n".join(row.get("content") or "" for row in body["messages"])
        if "strategic planning agent" in messages:
            return "1. Read both evidence files.\n2. Report the result."
        assert prompt in messages
        if "SECOND_EVIDENCE" not in messages:
            path = "second.txt" if "FIRST_EVIDENCE" in messages else "first.txt"
            return path, "read_file_lines", {"path": path, "offset": 1, "limit": 1}
        if "FIRST_EVIDENCE" in messages:
            if calibrating:
                return "Final Answer: " + final
            assert not rejected, "Darwin repeated the original oversized request."
            rejected.append(body)
            error = "invalid_request_error" if surface == "ordinary-400" else "context_length_exceeded"
            return replacement.HttpFailure(400, {"code": error, "message": "Fixture request rejected."})
        [original] = rejected
        assert body["tools"] == original["tools"]
        assert body["messages"][:-1] == original["messages"][:-1]
        assert all(new < old for new, old in zip(measure_native_input(body), measure_native_input(original), strict=True))
        if surface == "retry-400":
            return replacement.HttpFailure(400, {"code": "context_length_exceeded", "message": "Still too large."})
        return "Final Answer: " + final

    provider.answer = answer
    barrier = tmp_path / "rejection-saved"
    restart = hold_after_history_rejection(barrier)

    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        config = profile.read_text().replace(
            "finalize_when_remaining = 0", "finalize_when_remaining = 0\nsynthesis_on_exhaustion = false",
        ).replace("headless_max_iterations = 6", "headless_max_iterations = 3")
        config += "repl_record_turns = true\nretry_history_iterations = 1\n"
        profile.write_text(config)
        headless = [
            "--engine", "darwin", "--record-turn", "--allowed-tools", "read_file_lines",
            "--output-format", "jsonl", "-p", prompt,
        ]
        command = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner"]
        if calibrating:
            baseline = invoke(workspace, env, profile, *headless, cli=[str(entry)])
            assert baseline.returncode == 0 and final in baseline.stdout
            inputs = [request["body"] for request in provider.requests]
            counts = [measure_native_input(body)[0] for body in inputs]
            assert len(counts) == 4 and counts[-1] > max(counts[:-1])
            cap = (max(counts[:-1]) + counts[-1]) // 2
            profile.write_text(config + f"max_phase_input_tokens = {cap}\n")
            rejected.append(inputs[-1])
            provider.requests.clear()
            calibrating = False
            done = invoke(workspace, env, profile, *headless, cli=[str(entry)])
            assert done.returncode == 0 and final in done.stdout, (done.stdout, done.stderr, provider.failures)
            turn = next(row["turn_id"] for line in done.stdout.splitlines()
                        if (row := json.loads(line))["type"] == "turn.opened")
            shown = invoke(workspace, env, profile, "turn", "show", turn, cli=[str(entry)])
            status = json.loads(shown.stdout)
            assert status["last_context_preflight"]["request_not_sent"] is True
            assert status["history_retry"]["retry_attempt"] == 5
            assert status["history_retry"]["outcome"] == "completed"
            assert status["native_input_summary"]["measured_attempts"] == 4
            assert len(provider.requests) == 4 and not provider.failures
            return
        if terminal:
            with Peer([*restart, *command, "--no-tui"], env, workspace, 45,
                      tmp_path / "classic.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(prompt.encode() + b"\r")
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.is_file(), provider.failures
                peer.kill()
        elif recover:
            cut(workspace, env, profile, headless, barrier.is_file, cli=restart, timeout=45)
        else:
            failed = invoke(workspace, env, profile, *headless, cli=[str(entry)])
            assert failed.returncode == 1, (failed.stdout, failed.stderr)
        assert len(rejected) == 1 and not provider.failures
        assert len(provider.requests) == (5 if surface == "retry-400" else 4)
        [row] = json.loads(invoke(workspace, env, profile, "turn", "list", cli=[str(entry)]).stdout)
        turn = row["id"]

        def status():
            shown = invoke(workspace, env, profile, "turn", "show", turn, cli=[str(entry)])
            assert shown.returncode == 0, (shown.stdout, shown.stderr)
            return json.loads(shown.stdout)

        if surface == "ordinary-400":
            assert "history_retry" not in status()
            return
        if surface == "retry-400":
            assert status()["history_retry"]["outcome"] == "failed"
            denied = invoke(workspace, env, profile, "--resume-turn", turn, cli=[str(entry)])
            assert denied.returncode and "shorter Darwin decision" in denied.stderr
            assert len(provider.requests) == 5
            return

        assert "retry_attempt" not in status()["history_retry"]
        profile.write_text(config.replace("retry_history_iterations = 1", "retry_history_iterations = 0"))
        if terminal:
            with Peer([str(entry.with_name("wairu-next")), *command], env, workspace, 45,
                      tmp_path / "next.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Replacement awaiting recovery")
                peer.send(b"/resume-turn\x1bv")
                peer.terminal(b"FAROL")
                peer.send(b"\r")
                assert peer.terminal(final.encode(), b"The shorter Darwin", b"Darwin stopped") == final.encode()
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Replacement request #5")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
            with Peer([str(entry), *command, "--no-tui"], env, workspace, 35,
                      tmp_path / "classic-inspect.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Replacement request #5 \xc2\xb7 completed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            done = invoke(workspace, env, profile, "--resume-turn", turn, cli=[str(entry)])
            assert done.returncode == 0 and final in done.stdout, (done.stdout, done.stderr, provider.failures)
        assert len(provider.requests) == 5 and not provider.failures
        saved = status()
        assert saved["state"] == "completed"
        assert saved["history_retry"]["attempt"] == 4
        assert saved["history_retry"]["retry_attempt"] == 5
        assert saved["history_retry"]["outcome"] == "completed"


@pytest.mark.parametrize("terminal", [False, True], ids=["headless", "classic-to-next"])
def test_retry_excerpts_keep_the_only_read_and_its_verifier_tail(tmp_path, monkeypatch, terminal):
    from llmcore.context.native_input import measure_native_input

    from wairu.sessions.darwin_read_observation import READ_OBSERVATION

    if terminal:
        pytest.importorskip("avui")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    start, middle, end = "CHECK_START", "FULL_RECEIPT_ONLY", "VERIFY_FAILURE_AT_END"
    (workspace / "output.txt").write_text(start + "λ" * 540 + middle + "λ" * 640 + end + "\n")
    prompt = "Read output.txt and report the verifier outcome."
    final = "The verifier failed."
    args = {"path": "output.txt", "offset": 1, "limit": 1}
    provider = Script()

    def answer(body):
        text = "\n".join(row.get("content") or "" for row in body["messages"])
        if "strategic planning agent" in text:
            return "1. Read the verifier log.\n2. Report the verdict."
        assert prompt in text
        if len(provider.requests) == 2:
            return "read-verdict", "read_file_lines", args
        assert start in text and end in text
        if len(provider.requests) == 3:
            assert middle in text
            return replacement.HttpFailure(400, {"code": "context_length_exceeded", "message": "Fixture input limit."})
        assert len(provider.requests) == 4 and middle not in text
        assert '"older_iterations_omitted":0' in text and "[... omitted ...]" in text
        assert '"tool_call_id":"read-verdict"' in text and '"execution_success":true' in text
        original = provider.requests[2]["body"]
        assert body["tools"] == original["tools"] and body["messages"][:-1] == original["messages"][:-1]
        assert all(new < old for new, old in zip(measure_native_input(body), measure_native_input(original), strict=True))
        return "Final Answer: " + final

    provider.answer = answer
    barrier = tmp_path / "rejection-saved"
    launcher = hold_after_history_rejection(barrier)
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        config = profile.read_text() + """
repl_record_turns = true
retry_history_iterations = 1
headless_read_observation_bytes = 8192
repl_read_observation_bytes = 8192

[wairu.darwin.history_limits]
retry_excerpt_chars = 1024
"""
        profile.write_text(config)
        command = ["--config", str(profile), "run", "--engine", "darwin", "--session", "owner"]
        if terminal:
            with Peer([*launcher, *command, "--no-tui"], env, workspace, 45,
                      tmp_path / "classic.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(prompt.encode() + b"\r")
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.is_file(), provider.failures
                peer.kill()
            [row] = json.loads(invoke(workspace, env, profile, "turn", "list", cli=[str(entry)]).stdout)
            turn = row["id"]
        else:
            turn = cut(workspace, env, profile, [
                "--engine", "darwin", "--record-turn", "--allowed-tools", "read_file_lines",
                "--output-format", "jsonl", "-p", prompt,
            ], barrier.is_file, cli=launcher, timeout=45)
        assert len(provider.requests) == 3 and not provider.failures
        profile.write_text(config.replace("retry_excerpt_chars = 1024", "retry_excerpt_chars = 8"))
        if terminal:
            with Peer([str(entry.with_name("wairu-next")), *command], env, workspace, 45,
                      tmp_path / "next.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Retry history \xc2\xb7 1 iteration \xc2\xb7 1,024 characters per excerpt")
                peer.send(b"/resume-turn\x1bv")
                peer.terminal(b"FAROL")
                peer.send(b"\r")
                assert peer.terminal(final.encode(), b"could not reproduce", b"Darwin stopped") == final.encode()
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
            with Peer([str(entry), *command, "--no-tui"], env, workspace, 35,
                      tmp_path / "classic-inspect.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Retry history \xc2\xb7 1 iteration \xc2\xb7 1,024 characters per excerpt")
                peer.terminal(b"Replacement request #4 \xc2\xb7 completed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        else:
            done = invoke(workspace, env, profile, "--resume-turn", turn, cli=[str(entry)])
            assert done.returncode == 0 and final in done.stdout, (done.stdout, done.stderr, provider.failures)
        inspect_turn = ["turn", "show", turn]
        status = json.loads(invoke(workspace, env, profile, *inspect_turn, cli=[str(entry)]).stdout)
        assert status["history_limits"] == {"retry_excerpt_chars": 1024}
        assert status["retry_history_iterations"] == 1
        assert status["history_retry"]["outcome"] == "completed"
        events = json.loads(invoke(workspace, env, profile, *inspect_turn, "--events", cli=[str(entry)]).stdout)
        read = next(row["seq"] for row in events if READ_OBSERVATION in row["body"])
        receipt = invoke(workspace, env, profile, "turn", "receipt", turn, str(read), "--output", "--json", cli=[str(entry)])
        assert receipt.returncode == 0 and all(part in receipt.stdout for part in (start, middle, end))
        assert len(provider.requests) == 4 and not provider.failures
