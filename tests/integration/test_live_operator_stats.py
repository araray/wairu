"""Inspect a live budgeted turn through its installed AVUI terminal."""

import json
import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger, format_usd


def test_avui_status_and_usage_are_read_only_during_dispatch_and_approval(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "quote.py"
    source.write_text(fixture.ORIGINAL)
    entered, release = Event(), Event()
    tool_id = "usage-fixture-edit"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                def first_reply():
                    entered.set()
                    if not release.wait(30):
                        raise ValueError("The first reply was not released")
                    return (tool_id, *fixture.tool_steps("wairu")[1])

                return first_reply
            feedback = fixture.native_feedback(body["messages"], tool_id)
            if (len(self.requests) != 2 or len(feedback) != 2 or feedback[0] != ("call", "edit_file")
                    or feedback[1][0] != "reply" or feedback[1][2] or source.read_text() != fixture.EXPECTED):
                raise ValueError("The approved edit was not settled through native tool feedback")
            return "FIXTURE-TURN-DONE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        launch = ["--config", str(tmp_path / "wairu.toml")]
        code, expired, output, error = fixture.invoke(
            entry, [*launch, "budget", "create", "--usd", "1", "--max-output-tokens", "768"], env, workspace, 20,
        )
        assert code == 0 and not expired, error.decode(errors="replace")
        budget = json.loads(output)["budget_id"]
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"), str(workspace))

        def verify_budget_line(peer, *, waiting):
            balance = ledger.status(budget)
            assert (balance["held"] > 0) is waiting
            assert (balance["settled"] == 0) is waiting
            values = " · ".join(f"{format_usd(balance[key])} {key}" for key in ("available", "held", "settled"))
            peer.terminal(f"Workspace spending · USD · {values}".encode())

        command = [
            str(entry), *launch, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
            "--session", "owner", "--budget", budget, "--record-turns", "--tui-backend", "avui",
        ]
        with Peer(command, env, workspace, 65, tmp_path / "stats.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Please make the test change to quote.py.\r")
            try:
                assert entered.wait(20)
                peer.send(b"/usage last\r")
                peer.terminal(b"No settled Lite usage observed yet")
                peer.send(b"/usage run\r")
                verify_budget_line(peer, waiting=True)
                assert len(model.requests) == 1 and source.read_text() == fixture.ORIGINAL
            finally:
                release.set()
            peer.terminal(b"edit_file")
            peer.terminal(b"/allow 1")
            peer.send(b"/s\r")
            peer.terminal("Activity · Waiting for approval · /allow 1 or /deny 1".encode())
            peer.send(b"/usage last\r")
            peer.terminal("Current turn · Lite · in 20 / out 5 · 1 calls".encode())
            peer.send(b"/usage run\r")
            verify_budget_line(peer, waiting=False)
            assert len(model.requests) == 1 and source.read_text() == fixture.ORIGINAL
            peer.send(b"/allow 1\r")
            peer.terminal(b"FIXTURE-TURN-DONE")
            peer.terminal(b"turn 1")
            peer.send(b"/usage last\r")
            peer.terminal("Last turn · Lite · in 40 / out 10 · 2 calls".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert source.read_text() == fixture.EXPECTED and not model.failures and len(model.requests) == 2
