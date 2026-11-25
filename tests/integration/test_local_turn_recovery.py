"""Recover a killed provider request using only its owner terminal."""

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl.recovery import TurnRecovery
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("action", ["retry", "archive"])
def test_owner_terminal_recovers_a_killed_native_request(tmp_path, monkeypatch, action):
    if action == "retry":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started, release = threading.Event(), threading.Event()
    baseline_prompt = "Keep the settled fixture context."
    stalled_prompt = "This exact fixture request is interrupted."
    success = "Fixture response delivered."

    class UnansweredRequest(Script):
        def answer(self, body):
            prompt = [message["content"] for message in body["messages"] if message["role"] == "user"][-1]
            if prompt == stalled_prompt and not started.is_set():
                def hold():
                    started.set()
                    release.wait(20)
                    return None

                return hold
            return success

    script = UnansweredRequest()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + "stream_tools=false\n")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite",
                   "--session", "owner", "--record-turns"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        with Peer([*command, "--no-tui"], env, tmp_path, 50, tmp_path / "original.log") as peer:
            try:
                peer.terminal(b"wairu [")
                peer.send((baseline_prompt + "\r").encode())
                peer.terminal(success.encode())
                peer.terminal(b"wairu [")
                peer.send((stalled_prompt + "\r").encode())
                assert started.wait(10)
                turn_id = pending_interactive(journal, workspace, "owner")
                assert turn_id
                turn = CodingReceipts(journal, workspace, turn_id, parent="owner")
                turn.load()
                assert turn.inflight == 0 and turn.provider_retry_eligible and turn.claimed()
                assert len(script.requests) == 2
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
        backend = ["--tui-backend", "avui"] if action == "retry" else ["--no-tui"]
        with Peer([*command, *backend], env, tmp_path, 55, tmp_path / "recovery.log") as peer:
            peer.terminal(b"Enter sends" if action == "retry" else b"wairu [")
            if action == "retry":
                peer.send(f"/retry-provider {original_cursor}\r".encode())
                peer.terminal(b"Use /recovery to inspect the exact cursor first.")
                peer.send(b"/recovery\r")
                peer.terminal(f"/retry-provider {original_cursor} authorizes one resend".encode())

                asyncio.run(turn.add("recovery.blocked", "fixture-review", state="provider_outcome_unknown",
                                     detail="The fixture owner recorded a new inspection."))
                peer.send(f"/retry-provider {original_cursor}\r".encode())
                peer.terminal(b"Turn changed.")
                assert len(script.requests) == 2

                peer.send(b"/recovery\r")
                peer.terminal(f"/retry-provider {turn.tail} authorizes one resend".encode())
                peer.send(f"/retry-provider {turn.tail}\r".encode())
                peer.terminal(b"Resend authorized")
                turn.load()
                assert turn.pending_provider_retry and len(script.requests) == 2
                peer.send(b"/resume-turn\r")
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
            else:
                peer.send(b"/archive-review\r")
                peer.terminal(b"Unconfirmed model step 1.")
                peer.terminal(f"/archive {original_cursor} continues from the verified prefix.".encode())
                peer.terminal(b"wairu [")
                peer.send(f"/archive {original_cursor}\r".encode())
                peer.terminal(b"Turn archived.")
                peer.terminal(b"wairu [")
                turn.load()
                assert turn.archived and turn.archived["message_count"] >= 2
                archived_tail = turn.tail
                peer.send(f"/archive {original_cursor}\r".encode())
                peer.terminal(b"Turn archived.")
                peer.terminal(b"wairu [")
                turn.load()
                assert turn.tail == archived_tail
                assert len(script.requests) == 2
                peer.send(b"Continue from the verified fixture.\r")
                peer.terminal(success.encode())
                peer.terminal(b"wairu [")
                messages = script.requests[-1]["body"]["messages"]
                assert any(message["content"] == baseline_prompt for message in messages)
                assert all(message["content"] != stalled_prompt for message in messages)
                assert pending_interactive(journal, workspace, "owner") is None
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 3 and not script.failures
