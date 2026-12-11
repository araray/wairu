"""Inspect recorded context while AVUI is busy and after an offline reopen."""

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
