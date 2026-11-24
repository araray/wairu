"""Conversation task discovery uses recorded scope and coordinator liveness."""

from types import SimpleNamespace

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.tasks import ConversationTasks


async def test_tasks_finds_current_parent_and_reports_orphaned_generations(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    active = SwarmReceipts(journal, str(tmp_path), "destination")
    foreign = SwarmReceipts(journal, str(tmp_path), "another-user")
    for batch, label in ((active, "Current review"), (foreign, "Foreign review")):
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": batch.parent, "description": label,
            "items": ["Read parser", "Read tests"],
        })
    session = SimpleNamespace(
        session_id="conversation", llmcore_session_id="destination", _swarm=SimpleNamespace(journal=journal),
    )
    store = ConversationTasks.for_session(session)
    before = list(journal.replay(str(tmp_path), "swarm", active.id))
    assert [row["id"] for row in store.rows()] == [active.id]
    assert store.rows()[0]["state"] == "needs recovery"
    with active.claim():
        assert store.rows()[0]["state"] == "running"
        assert await REPLCommandHandler(session).handle("/task")
    text = " ".join(capsys.readouterr().out.split())
    assert active.id in text and "running" in text and "2 queued" in text
    assert "Foreign review" not in text
    with pytest.raises(ValueError, match="this conversation"):
        store.swarm(foreign.id)
    assert list(journal.replay(str(tmp_path), "swarm", active.id)) == before
