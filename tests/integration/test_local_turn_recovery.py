"""Recover a killed provider request using only its owner terminal."""

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl.recovery import TurnRecovery
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_submissions import operator_parent


@pytest.mark.parametrize(("lost", "backend"), [
    ("direct", "avui"), ("routed", "avui"), ("startup", "avui"), ("direct", "classic"),
])
def test_terminal_recovers_the_recorded_provider_and_keeps_the_draft(tmp_path, monkeypatch, lost, backend):
    from wairu.router import TIER_NAMES
    from wairu.sessions.turn_recovery import read_turn_recovery

    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started, release = threading.Event(), threading.Event()
    credentials = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                credentials.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)

    class UnansweredRequest(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                def hold():
                    started.set()
                    release.wait(20)
                    return None

                return hold
            return "The recorded request completed." if len(self.requests) == 2 else "The restored draft completed."

    script = UnansweredRequest()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        key_variable = "WAIRU_RECOVERY_FIXTURE_KEY"
        startup_key = "WAIRU_STARTUP_FIXTURE_KEY"
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   DBUS_SESSION_BUS_ADDRESS=f"unix:path={tmp_path / 'missing-vault-bus'}",
                   **{key_variable: replacement.KEY, startup_key: replacement.KEY})
        config = tmp_path / "wairu.toml"
        profile = config.read_text() + "stream_tools=false\n"
        routed = lost != "direct"
        lost_key = startup_key if routed else key_variable
        profile = profile.replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{lost_key}"')
        provider = "review-route" if routed else "deepseek"
        if routed:
            model = "deepseek-v4-flash"
            profile += (
                '\n[providers.review-route]\ntype="deepseek"\n'
                f'api_key_env_var="{key_variable}"\nbase_url="{base}/routed/v1"\ndefault_model="{model}"\n'
                'thinking="disabled"\n[wairu.router]\nenabled=true\n'
                + "".join(f'[wairu.model_tiers.{tier}]\nprovider="{provider}"\nmodel="{model}"\n' for tier in TIER_NAMES)
            )
        if lost == "routed":
            lost_key = key_variable
        required_provider = "deepseek" if lost == "startup" else provider
        config.write_text(profile)
        command = [str(entry), "--config", str(config), "run", "--engine", "lite"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        with Peer([*command, "--no-tui", "--session", "owner", "--record-turns"], env, tmp_path, 65,
                  tmp_path / "original.log") as peer:
            try:
                peer.terminal(b"wairu [")
                peer.send(b"Recover this same request after reconnecting.\r")
                assert started.wait(12)
                identifier = pending_interactive(journal, workspace, "owner")
                assert identifier and len(script.requests) == 1
                turn = CodingReceipts(journal, workspace, identifier, parent="owner")
                turn.load()
                assert turn.inflight == 0 and turn.provider_retry_eligible
                peer.kill()
            finally:
                release.set()

        report = read_turn_recovery(journal, workspace, identifier)
        assert report["recorded_route"]["provider"] == provider
        if routed:
            assert report["recorded_route"]["model"] == model
            assert report["startup_provider"] == "deepseek"
        del env[lost_key]
        terminal = tmp_path / "recovery.log"
        new_key = b"test-only-rotated-loopback-key"
        flags = ["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"]
        draft = b"This draft belongs after the recorded reply."
        with Peer([*command, *flags, "--resume-turn", identifier], env, tmp_path, 95, terminal) as peer:
            peer.terminal(f"API key required for {required_provider}".encode())
            assert len(script.requests) == 1
            turn.load()
            assert turn.blocked["state"] == "provider_credentials_required" and turn.pending_provider_retry is None
            cursor = turn.tail
            if backend == "classic":
                peer.terminal(b"wairu [")
            peer.send(draft + b"\r")
            if backend == "avui":
                peer.terminal(f"Set key for {required_provider}".encode())
                peer.terminal(lost_key.encode())
                peer.send(b"\r")
            else:
                peer.terminal(b"Draft kept.")
                peer.terminal(draft)
                peer.send(b"\x15/recovery pick\r")
                peer.terminal(f"1. Set key for {required_provider}".encode())
                peer.terminal(b"Choose an action")
                peer.send(b"1\r")
            peer.terminal(f"API key for {required_provider}".encode())
            peer.send(b"\r")
            peer.terminal(f"Enter session-only key for {required_provider}".encode())
            peer.send(new_key + b"\r")
            peer.terminal(f"Key available for {required_provider}".encode())
            turn.load()
            assert turn.tail == cursor and not turn.pending_provider_retry and len(script.requests) == 1
            if backend == "avui":
                peer.send(b"\r")
                peer.terminal(b"Authorize one resend")
                peer.send(b"\x1b[B\r")
            else:
                peer.terminal(draft)
                peer.send(b"\x15/recovery pick\r")
                peer.terminal(f"review through #{cursor}".encode())
                peer.terminal(b"4. Authorize resend and resume")
                peer.terminal(b"Choose an action")
                peer.send(b"4\r")
            if backend == "avui":
                peer.terminal(b"Resend authorized")
                assert len(script.requests) == 1
                peer.send(b"\r")
            peer.terminal(b"The recorded request completed.")
            if backend == "classic":
                peer.terminal(b"Draft restored.")
            peer.terminal(draft)
            assert len(script.requests) == 2
            peer.send(b"\r")
            peer.terminal(b"The restored draft completed.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        turn.load()
        assert turn.closed["response"] == "The recorded request completed."
        assert len(script.requests) == 3 and script.requests[0]["body"] == script.requests[1]["body"]
        assert script.requests[-1]["body"]["messages"][-1]["content"] == draft.decode()
        endpoint = "/routed/v1" if routed else "/v1"
        assert [row["path"] for row in script.requests[:2]] == [f"{endpoint}/chat/completions"] * 2
        expected_key = replacement.KEY if lost == "startup" else new_key.decode()
        assert credentials[:2] == [f"Bearer {replacement.KEY}", f"Bearer {expected_key}"]
        assert new_key not in terminal.read_bytes()


@pytest.mark.parametrize(("action", "picker", "classic_picker"), [
    ("retry", False, False), ("archive", False, False), ("retry", True, False),
    ("archive", True, False), ("archive", False, True),
], ids=["typed-retry", "typed-archive", "picker-retry", "picker-archive", "classic-picker-archive"])
def test_owner_terminal_recovers_a_killed_native_request(tmp_path, monkeypatch, action, picker, classic_picker):
    if action == "retry" or picker:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started, release = threading.Event(), threading.Event()
    baseline_prompt = "Keep the settled fixture context."
    stalled_prompt = "This exact fixture request is interrupted."
    later_prompt = "Check the next reviewer now."
    success = "Fixture response delivered."
    later_success = "Next reviewer response delivered."

    class UnansweredRequest(Script):
        def answer(self, body):
            prompt = [message["content"] for message in body["messages"] if message["role"] == "user"][-1]
            if prompt.endswith(stalled_prompt) and not started.is_set():
                def hold():
                    started.set()
                    release.wait(20)
                    return None

                return hold
            if prompt.endswith(later_prompt):
                return later_success
            return success

    script = UnansweredRequest()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        jobs_config = "\n[wairu.plugins.jobs]\nenabled=true\n" if action == "retry" else ""
        profile.write_text(profile.read_text() + "stream_tools=false\n" + jobs_config)
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite",
                   "--session", "owner", "--record-turns"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        batch = uuid4().hex
        review_stream = {"stream": batch, "workspace": workspace, "category": "swarm", "parent": operator_parent(workspace)}

        with Peer([*command, "--no-tui"], env, tmp_path, 50, tmp_path / "original.log") as peer:
            try:
                peer.terminal(b"wairu [")
                peer.send((baseline_prompt + "\r").encode())
                peer.terminal(success.encode())
                peer.terminal(b"wairu [")
                if action == "retry":
                    digest = "a" * 64
                    job = ProcessJobs(journal, workspace, "owner").start(
                        [sys.executable, "-c", "pass"], swarm_review={"batch": batch, "sha256": digest},
                    )["job_id"]
                    journal.append(**review_stream, expected_tail=0, command="open", kind="batch.opened",
                                   body={"operator_submission": {"version": 1, "sha256": digest}, "items": ["one", "two"]})
                    journal.append(**review_stream, expected_tail=1, command="one", kind="member.result",
                                   body={"generation": 1, "ordinal": 1, "result": {"ok": True}})
                peer.send((stalled_prompt + "\r").encode())
                assert started.wait(10)
                turn_id = pending_interactive(journal, workspace, "owner")
                assert turn_id
                turn = CodingReceipts(journal, workspace, turn_id, parent="owner")
                turn.load()
                assert turn.inflight == 0 and turn.provider_retry_eligible and turn.claimed()
                assert len(script.requests) == 2
                if action == "retry":
                    [sent] = turn.provider_attempt["review_notices"]["records"]
                    assert sent["job_id"] == job and sent["member"] == 1
                    journal.append(**review_stream, expected_tail=2, command="two", kind="member.result",
                                   body={"generation": 1, "ordinal": 2, "result": {"ok": True}})
                with monkeypatch.context() as local:
                    local.setenv("HOME", env["HOME"])
                    local.chdir(workspace)
                    inspector = TurnRecovery(SimpleNamespace(session_id="owner"))
                    review = asyncio.run(inspector.command("recovery", ""))
                    assert "Another coordinator owns this turn." in review and "/retry-provider" not in review
                peer.kill()
            finally:
                release.set()
        turn.load()
        original_cursor = turn.tail
        avui = action == "retry" or picker
        backend = ["--tui-backend", "avui"] if avui else ["--no-tui"]
        ready = b"Enter sends" if avui else b"wairu ["
        down, enter = b"\x1b[B", b"\r"
        with Peer([*command, *backend], env, tmp_path, 70, tmp_path / "recovery.log") as peer:
            peer.terminal(ready)
            if action == "retry":
                if picker:
                    peer.send(b"/recovery pick\r")
                    peer.terminal(b"Review provider resend")
                    peer.send(enter)
                    peer.terminal(b"The earlier request may have incurred charges.")
                    peer.send(b"\x1b")
                    peer.terminal(b"Resume saved turn")
                    assert len(script.requests) == 2
                    turn.load()
                    assert turn.tail == original_cursor and not turn.pending_provider_retry
                    peer.send(enter)
                    peer.terminal(b"Authorize one resend")
                else:
                    peer.send(f"/retry-provider {original_cursor}\r".encode())
                    peer.terminal(b"Use /recovery to inspect the exact cursor first.")
                    peer.send(b"/recovery\r")
                    peer.terminal(f"/retry-provider {original_cursor} authorizes one resend".encode())

                asyncio.run(turn.add("recovery.blocked", "fixture-review", state="provider_outcome_unknown",
                                     detail="The fixture owner recorded a new inspection."))
                peer.send(down + enter if picker else f"/retry-provider {original_cursor} --resume\r".encode())
                peer.terminal(b"Turn changed.")
                assert len(script.requests) == 2

                if picker:
                    peer.send(b"\x1b")
                    peer.terminal(b"Refresh recovery")
                    peer.send(down * 3 + enter)
                    peer.terminal(b"Last recovery stop")
                    peer.send(enter)
                    peer.terminal(b"Authorize one resend")
                    peer.send(down + enter)
                    peer.terminal(b"Resend authorized")
                    turn.load()
                    assert turn.pending_provider_retry and len(script.requests) == 2
                    peer.send(enter)
                else:
                    peer.send(b"/recovery\r")
                    peer.terminal(f"/retry-provider {turn.tail} authorizes one resend".encode())
                    peer.send(f"/retry-provider {turn.tail} --resume\r".encode())
                peer.terminal(b"Reopening recorded turn")
                peer.terminal(success.encode())
                deadline = time.monotonic() + 15
                while True:
                    turn.load()
                    if turn.closed:
                        break
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(.02)
                assert script.requests[-1]["body"] == script.requests[-2]["body"]
                assert turn.review_notice_cursor == sent["sequence"]
                peer.send(b"/usage last\r")
                peer.terminal("Model requests · 2 recorded · 1 settled · 1 unconfirmed".encode())
                peer.send((later_prompt + "\r").encode())
                peer.terminal(later_success.encode())
                message = script.requests[-1]["body"]["messages"][-1]["content"]
                assert f"Job {job}, member 2, generation 1: completed" in message
                assert "member 1, generation 1" not in message
            else:
                if picker:
                    peer.send(b"/recovery pick\r")
                    peer.terminal(b"Review archive")
                    peer.send(down * 2 + enter)
                    peer.terminal(b"Workspace effects stay in place.")
                    peer.terminal(b"Unconfirmed model step 1.")
                    assert len(script.requests) == 2
                    peer.send(down + enter)
                elif classic_picker:
                    peer.send(b"/recovery pick\r")
                    peer.terminal(b"3. Review archive")
                    peer.terminal(b"Choose an action")
                    peer.send(b"3\r")
                    peer.terminal(b"Unconfirmed model step 1.")
                    peer.terminal(b"Type archive to continue from the verified prefix")
                    turn.load()
                    assert turn.tail == original_cursor and len(script.requests) == 2
                    peer.send(b"archive\r")
                else:
                    peer.send(b"/archive-review\r")
                    peer.terminal(b"Unconfirmed model step 1.")
                    peer.terminal(f"/archive {original_cursor} continues from the verified prefix.".encode())
                    peer.terminal(ready)
                    peer.send(f"/archive {original_cursor}\r".encode())
                peer.terminal(b"The next prompt uses" if picker else b"Turn archived.")
                if picker:
                    peer.send(b"\x1b")
                peer.terminal(ready)
                turn.load()
                assert turn.archived and turn.archived["message_count"] >= 2
                archived_tail = turn.tail
                if not (picker or classic_picker):
                    peer.send(f"/archive {original_cursor}\r".encode())
                    peer.terminal(b"Turn archived.")
                    peer.terminal(ready)
                turn.load()
                assert turn.tail == archived_tail
                assert len(script.requests) == 2
                peer.send(b"Continue from the verified fixture.\r")
                peer.terminal(success.encode())
                peer.terminal(b"turn 2" if picker else ready)
                messages = script.requests[-1]["body"]["messages"]
                assert any(message["content"] == baseline_prompt for message in messages)
                assert all(message["content"] != stalled_prompt for message in messages)
                assert pending_interactive(journal, workspace, "owner") is None
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == (4 if action == "retry" else 3) and not script.failures
