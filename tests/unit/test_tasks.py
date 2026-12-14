"""Conversation task discovery uses recorded scope and coordinator liveness."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.process_jobs import ProcessJobs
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


@pytest.mark.parametrize(("outcome", "label"), [
    ("unknown", "Swarm launch outcome unknown"),
    ("cancelled", "Swarm launch stopped before admission"),
])
async def test_repl_status_reports_only_this_conversations_unadmitted_job(tmp_path, monkeypatch, capsys, outcome, label):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(ProcessJobs, "_launch_supervisor", lambda *_, **__: None)
    owner = REPLCommandHandler(SimpleNamespace(session_id="owner"))
    jobs = ProcessJobs(default_journal(), tmp_path, "owner")
    batch = uuid4().hex
    job = jobs.start(["unused"], swarm_review={"batch": batch, "sha256": "0" * 64})["job_id"]
    command = f"/swarm status {batch}"
    assert await owner.handle(command)
    assert "Waiting for swarm admission" in capsys.readouterr().out

    if outcome == "unknown":
        assert jobs.begin(job)  # A running record with no supervisor lease after an interruption.
    else:
        jobs.stop(job)
    assert await owner.handle(command)
    shown = capsys.readouterr().out
    assert label in shown and f"· {outcome}" in shown
    assert f"/jobs read {job} stderr" in shown

    other = REPLCommandHandler(SimpleNamespace(session_id="other"))
    assert await other.handle(command)
    assert job not in capsys.readouterr().out
    (tmp_path / "other-workspace").mkdir()
    monkeypatch.chdir(tmp_path / "other-workspace")
    assert await owner.handle(command)
    assert job not in capsys.readouterr().out
