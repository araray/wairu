"""Inspect recorded context while AVUI is busy and after an offline reopen."""

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal


def test_installed_terminals_inspect_a_live_context_receipt_and_offline_reopen(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started, release = threading.Event(), threading.Event()

    class HeldTurn(Script):
        def answer(self, body):
            def finish():
                started.set()
                return "Recorded context fixture returned." if release.wait(20) else None

            return finish

    script = HeldTurn()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        config = tmp_path / "wairu.toml"
        config.write_text(config.read_text() + '\n[wairu.compaction]\nauto="literal"\n')
        command = [str(entry), "--config", str(config), "run", "--engine", "lite",
                   "--session", "owner", "--record-turns"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        with Peer([*command, "--tui-backend", "avui"], env, tmp_path, 50, tmp_path / "live.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send(b"Hold the fixture model response.\r")
                assert started.wait(10)
                peer.send(b"/context --recovery\r")
                peer.terminal(b"Context recovery")
                peer.terminal(b"Automatic compaction \xc2\xb7 no settled source")
                peer.terminal(b"Step 1 is awaiting a verified model result.")
                assert len(script.requests) == 1
                [row] = journal.streams(workspace, "coding")
                turn = CodingReceipts(journal, workspace, row["id"], parent="owner")
            finally:
                release.set()
            peer.terminal(b"Recorded context fixture returned.")
            deadline = time.monotonic() + 15
            while True:
                turn.load()
                if turn.closed:
                    break
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.02)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    with Peer([*command, "--no-tui", "--provider", "offline-startup"], env, tmp_path, 35,
              tmp_path / "offline.log") as peer:
        peer.terminal(b"wairu [")
        peer.send(f"/context --recovery {turn.id}\r".encode())
        peer.terminal(b"Context recovery")
        peer.terminal(f"Turn {turn.id} \u00b7 settled".encode())
        peer.terminal(b"Automatic compaction \xc2\xb7 no settled source")
        peer.terminal(b"wairu [")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 1 and not script.failures


@pytest.mark.parametrize("capture", [True, False], ids=["wire-counts", "disabled"])
def test_darwin_context_reopens_a_saved_phase_after_the_owner_exits(tmp_path, monkeypatch, capture):
    pytest.importorskip("avui")
    from llmcore.context.native_input import measure_native_input

    from tests.integration.test_recorded_darwin import profile_for
    from wairu.repl.context_recovery import inspect_context_recovery
    from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.journal import JournalWriter

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started, release = threading.Event(), threading.Event()
    script = Script()
    task = "Keep PRIVATE_DARWIN_CONTEXT_MARKER out of the context report."

    def answer(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Provide the requested answer."

        def hold():
            started.set()
            release.wait(25)
            return None

        return hold

    script.answer = answer
    workspace = str(tmp_path.resolve())
    with replacement.serve(script) as base:
        env, config = profile_for(tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        with config.open("a") as profile:
            profile.write(f"repl_record_turns = true\nnative_context_receipts = {str(capture).lower()}\n")
        args = [str(entry), "--config", str(config), "run", "--engine", "darwin",
                "--session", "context-owner"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        with Peer([*args, "--tui-backend", "avui"], env, tmp_path, 45, tmp_path / "darwin-live.log") as owner:
            try:
                owner.terminal(b"Enter sends")
                owner.send(f"{task}\r".encode())
                assert started.wait(12)
                [stream] = journal.streams(workspace, INTERACTIVE_DARWIN_RECORDING)
                turn_id = stream["id"]
                turn = DarwinRecording(JournalWriter(
                    journal, workspace, "context-owner", INTERACTIVE_DARWIN_RECORDING, turn_id,
                ))
                turn.load()
                original_tail = turn.writer.tail
                marker = b"tokens by character estimate" if capture else b"No prepared wire input is recorded"
                owner.send(b"/context --recovery\r")
                owner.terminal(b"Context recovery")
                owner.terminal(marker)
                if capture:
                    owner.terminal(b"Measured input")
                    owner.terminal(b"1/2 attempts")
                owner.terminal(b"Request #2 is awaiting a verified model result.")
                owner.process.kill()
                owner.process.wait(timeout=10)
            finally:
                release.set()

    turn.load()
    assert turn.writer.tail == original_tail
    assert turn.unconfirmed_provider_attempt == 2
    assert turn.opening["darwin_config"]["native_context_receipts"] is capture
    if capture:
        assert set(turn.native_inputs) == {1}
        tokens, size = measure_native_input(script.requests[0]["body"])
        status = turn.status()
        assert status["last_native_input"]["estimate"] == {
            "version": 1, "exchange": 1, "input_tokens": tokens, "input_bytes": size,
        }
        assert status["native_input_summary"] == {
            "measured_attempts": 1, "recorded_attempts": 2,
            "input_bytes": size, "estimated_input_tokens": tokens,
            "peak": status["last_native_input"],
        }
    else:
        assert not turn.native_inputs
        assert "native_input_summary" not in turn.status()
    with pytest.raises(ValueError, match="Unknown recorded turn"):
        inspect_context_recovery(journal, workspace, "other-parent", "other-parent", turn_id)

    with Peer([*args, "--no-tui", "--provider", "offline-startup"], env, tmp_path, 35,
              tmp_path / "darwin-offline.log") as observer:
        observer.terminal(b"wairu [")
        observer.send(f"/context --recovery {turn_id}\r".encode())
        observer.terminal(b"Context recovery")
        observer.terminal(marker)
        observer.terminal(b"wairu [")
        observer.send(b"/context\r")
        observer.terminal(b"Context recovery")
        observer.terminal(marker)
        observer.terminal(b"wairu [")
        observer.send(b"/quit\r")
        assert observer.process.wait(timeout=10) == 0

    turn.load()
    assert turn.writer.tail == original_tail and len(script.requests) == 2 and not script.failures
    assert b"PRIVATE_DARWIN_CONTEXT_MARKER" not in (tmp_path / "darwin-offline.log").read_bytes()
