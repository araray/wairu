"""Conversation task discovery uses recorded scope and coordinator liveness."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.process_jobs import START_GRACE, ProcessJobs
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


async def test_repl_relaunches_only_an_unstarted_background_swarm(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    launches = []
    monkeypatch.setattr(ProcessJobs, "_launch_supervisor", lambda _, job_id, **__: launches.append(job_id))
    owner = REPLCommandHandler(SimpleNamespace(session_id="owner"))
    other = REPLCommandHandler(SimpleNamespace(session_id="other"))
    jobs = ProcessJobs(default_journal(), tmp_path, "owner")

    def queue():
        batch = uuid4().hex
        job = jobs.start(["unused"], swarm_review={"batch": batch, "sha256": "0" * 64})["job_id"]
        return batch, job

    def expire(job):
        with jobs.journal.transaction(write=True) as db:
            # A dispatched job gets a fresh grace period at launch_retry_at.
            age = 2 * START_GRACE
            db.execute(
                "UPDATE local_jobs SET created=created-?, launch_retry_at=launch_retry_at-? WHERE id=?",
                (age, age, job),
            )

    batch, job = queue()
    expire(job)
    assert await owner.handle(f"/swarm status {batch}")
    assert f"/swarm relaunch {batch}" in capsys.readouterr().out

    command = f"/swarm relaunch {batch}"
    assert await other.handle(command)
    assert job not in capsys.readouterr().out
    with jobs.worker_lease(job):
        assert await owner.handle(command)
        assert "already queued or running" in capsys.readouterr().out
    assert launches == [job]
    assert await owner.handle(command)
    assert "Relaunched background swarm" in capsys.readouterr().out
    assert await owner.handle(command)
    assert "already queued or running" in capsys.readouterr().out
    assert launches == [job, job]

    started_batch, started = queue()
    assert jobs.begin(started)
    assert await owner.handle(f"/swarm relaunch {started_batch}")
    assert "only relaunch an unstarted" in capsys.readouterr().out

    stopped_batch, stopped = queue()
    expire(stopped)
    assert jobs.stop(stopped)["state"] == "cancelled"
    assert await owner.handle(f"/swarm relaunch {stopped_batch}")
    assert "only relaunch an unstarted" in capsys.readouterr().out
    assert launches == [job, job, started, stopped]

    concurrent_batch, concurrent_job = queue()
    expire(concurrent_job)
    results = await asyncio.gather(
        asyncio.to_thread(jobs.relaunch_swarm, concurrent_job, concurrent_batch),
        asyncio.to_thread(jobs.relaunch_swarm, concurrent_job, concurrent_batch),
    )
    assert sorted(results) == [False, True]
    assert launches[-2:] == [concurrent_job, concurrent_job]
