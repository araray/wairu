"""Stable operator addresses share the worker's durable admission boundary."""

import asyncio
import json
import time
from threading import Event

import pytest

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_addresses import (
    WORKER_MESSAGE_HISTORY,
    WORKER_MESSAGE_PAGE_SIZE,
    inspect_worker_address,
    read_worker_messages,
    submit_worker_message,
)
from wairu.sessions.swarm_continuations import WorkerAddress
from wairu.sessions.swarm_control import member_stops, request_worker_stop
from wairu.sessions.swarm_inbox import WorkerInbox, read_message
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.tasks import ConversationTasks


async def open_batch(journal, workspace="project", parent="owner"):
    batch = SwarmReceipts(journal, workspace, parent)
    await batch.record("open", "batch.opened", {
        "version": 1, "items": ["first", "second"], "session_id": parent, "description": "review",
        "steering": 1, "member_control": 1, "generation_deadline": time.time() + 300,
    })
    return batch


def continuation(source, worker):
    return {
        "version": 3, "items": ["first"], "session_id": source.parent, "description": "continue",
        "steering": 1, "member_control": 1, "generation_deadline": time.time() + 300,
        "member_prompts": ["follow up"],
        "member_routes": [{"grant": "fixture/review", "provider": "fixture", "instance": "fixture"}],
        "continuations": [{
            "agent_id": worker, "source_id": f"{source.id}/1", "generation": 1,
            "through_seq": source.tail, "authority": "session",
            "history": {"session_id": worker, "messages": 2, "digest": "0" * 64},
        }],
    }


async def test_message_identity_is_scoped_to_worker_and_repeated_submissions_commit_once(tmp_path):
    journal = SessionJournal(tmp_path)
    batch = await open_batch(journal)
    unrelated = await open_batch(journal, workspace="other")
    first, second = (f"{batch.id}/{ordinal}" for ordinal in (1, 2))
    with pytest.raises(ValueError, match="Unknown worker"):
        inspect_worker_address(journal, batch.workspace, batch.parent, f"{unrelated.id}/1")

    async def queue(worker, text):
        return await asyncio.to_thread(
            submit_worker_message, journal, batch.workspace, batch.parent,
            worker, worker, 1, "common-id", text,
        )

    left, duplicate, right = await asyncio.gather(
        queue(first, "one"), queue(first, "one"), queue(second, "two"),
    )
    assert left == duplicate and left["sequence"] != right["sequence"]
    with pytest.raises(JournalConflict, match="different addressed submission"):
        await queue(first, "changed")
    with pytest.raises(JournalConflict, match="generation 1"):
        submit_worker_message(journal, batch.workspace, batch.parent, first, first, 2,
                              "wrong-generation", "must not queue")
    roster = read_swarm(journal, batch.workspace, batch.id)
    for member, text in zip(roster["members"], ("one", "two"), strict=True):
        [message] = member["messages"]
        assert message["client_message_id"] == "common-id"
        assert message["worker_id"] == member["agent_id"]
        # The batch-position reader still accepts its own published message ID.
        stored = read_message(journal, batch.workspace, batch.parent, batch.id, message["message_id"])
        assert stored["text"] == text


async def test_addressed_message_history_keeps_receipts_across_transfers_and_retries(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.host.service import HostService

    journal = SessionJournal(tmp_path)
    origin = await open_batch(journal, workspace=str(tmp_path))
    worker = f"{origin.id}/1"
    scope = journal, origin.workspace, origin.parent
    first = submit_worker_message(*scope, worker, worker, 1, "original", "private instruction")
    sibling = f"{origin.id}/2"
    submit_worker_message(*scope, sibling, sibling, 1, "sibling", "private instruction")
    successor = SwarmReceipts(*scope)
    await successor.record("open", "batch.opened", continuation(origin, worker))
    target = f"{successor.id}/1"
    receipts = [submit_worker_message(*scope, worker, target, 1, f"msg-{n}", "private instruction")
                for n in range(WORKER_MESSAGE_PAGE_SIZE)]
    newest = receipts[-1]["sequence"]
    await successor.member_event(1, None)
    inbox = WorkerInbox(*scope, successor.id, 1, 1, lambda service: None)
    inbox._record_dispatch(newest, {"private": "checkpoint"})
    inbox.confirm()
    successor.generation = 2
    await successor.record("resume", "batch.resumed", {
        "ordinals": [1], "retry_unknown": True, "steering": 1, "member_control": 1,
        "generation_deadline": time.time() + 300,
    })
    retry = WorkerInbox(*scope, successor.id, 1, 2, lambda service: None)
    retry._record_dispatch(newest, {"private": "checkpoint"})

    page = read_worker_messages(*scope, worker)
    assert [row["sequence"] for row in page["entries"]] == [row["sequence"] for row in reversed(receipts)]
    assert page["entries"][0]["delivery"] == {
        "state": "delivered", "confirmed_generation": 1, "latest": {"generation": 2, "state": "unconfirmed"},
    }
    older = read_worker_messages(*scope, worker, before=page["next_before"])
    assert older["entries"] == [{**first, "delivery": {"state": "queued"}}]
    assert older["next_before"] is None
    assert "private" not in str(page) and "private" not in str(older)
    with pytest.raises(ValueError, match="Unknown worker"):
        read_worker_messages(journal, origin.workspace, "other-owner", worker)
    host = HostService(journal, origin.workspace, read_only=True)
    assert host.call(WORKER_MESSAGE_HISTORY, {"worker_id": worker, "batch_id": origin.id}) == page
    foreign = await open_batch(journal, workspace=origin.workspace, parent="other-owner")
    with pytest.raises(ValueError, match="outside the inspected parent"):
        host.call(WORKER_MESSAGE_HISTORY, {"worker_id": worker, "batch_id": foreign.id})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.cli.commands.swarm.default_journal", lambda: journal)
    result = CliRunner().invoke(app, [
        "swarm", "worker-messages", worker, "--parent", origin.parent, "--before", str(page["next_before"]),
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == older


async def test_transfer_wins_journal_race_and_invalid_lineage_never_admits_a_message(tmp_path, monkeypatch):
    from wairu.sessions import swarm_receipts

    journal = SessionJournal(tmp_path)
    origin = await open_batch(journal)
    worker = f"{origin.id}/1"
    expected = inspect_worker_address(journal, origin.workspace, origin.parent, worker)
    assert expected["accepts_messages"]

    # Hold the actual continuation transaction while the sender tries to
    # enter the same ordered write boundary from its earlier preview.
    claimed, release, sending = Event(), Event(), Event()
    claim = swarm_receipts.claim_sources

    def hold_claim(*args, **kwargs):
        claim(*args, **kwargs)
        claimed.set()
        assert release.wait(5)

    monkeypatch.setattr(swarm_receipts, "claim_sources", hold_claim)
    successor = SwarmReceipts(journal, origin.workspace, origin.parent)
    transfer = asyncio.create_task(successor.record("open", "batch.opened", continuation(origin, worker)))

    def queue():
        sending.set()
        return submit_worker_message(
            journal, origin.workspace, origin.parent, worker, expected["target"],
            expected["generation"], "old-preview", "must not migrate",
        )

    try:
        assert await asyncio.to_thread(claimed.wait, 5)
        request = asyncio.create_task(asyncio.to_thread(queue))
        assert await asyncio.to_thread(sending.wait, 5)
    finally:
        release.set()
    await transfer
    with pytest.raises(JournalConflict, match="Stale worker address"):
        await request
    target = f"{successor.id}/1"
    assert inspect_worker_address(journal, origin.workspace, origin.parent, worker)["target"] == target
    # A corrupted predecessor must not silently make this agent address routable.
    with journal.transaction(write=True) as db:
        db.execute("UPDATE swarm_continuations SET member=2 WHERE agent=?", (worker,))
    with pytest.raises(ValueError, match="Invalid worker continuation chain"):
        submit_worker_message(journal, origin.workspace, origin.parent, worker, target, 1,
                              "bad-chain", "must not be delivered")
    with journal.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM swarm_messages").fetchone()[0] == 0


async def test_stop_requires_current_stable_worker_address_and_never_retargets(tmp_path):
    journal = SessionJournal(tmp_path)
    origin = await open_batch(journal)
    worker = f"{origin.id}/1"
    successor = SwarmReceipts(journal, origin.workspace, origin.parent)
    await successor.record("open", "batch.opened", continuation(origin, worker))
    target = f"{successor.id}/1"

    with pytest.raises(JournalConflict, match="Worker moved"):
        request_worker_stop(journal, origin.workspace, origin.parent, WorkerAddress(worker, worker, 1))
    with pytest.raises(ValueError, match="Unknown worker"):
        request_worker_stop(journal, origin.workspace, "other-parent", WorkerAddress(worker, target, 1))
    with pytest.raises(JournalConflict, match="Stale generation"):
        request_worker_stop(journal, origin.workspace, origin.parent, WorkerAddress(worker, target, 2))
    assert member_stops(journal, origin.workspace, origin.id) == {}
    assert member_stops(journal, origin.workspace, successor.id) == {}

    address = WorkerAddress(worker, target, 1)
    receipt = request_worker_stop(journal, origin.workspace, origin.parent, address)
    assert request_worker_stop(journal, origin.workspace, origin.parent, address) == receipt
    assert receipt["batch_id"] == successor.id and receipt["member"] == 1
    assert receipt["worker_id"] == worker and receipt["target"] == target
    assert member_stops(journal, origin.workspace, origin.id) == {}
    assert [m["state"] for m in read_swarm(journal, origin.workspace, successor.id)["members"]] == ["stop_requested"]


async def test_task_message_draft_keeps_the_reviewed_address_after_transfer(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    origin = await open_batch(journal, workspace=str(tmp_path))
    tasks = ConversationTasks(journal, tmp_path, "conversation", origin.parent)
    worker = f"{origin.id}/1"
    reviewed = tasks.swarm(origin.id)["message_targets"][worker]
    successor = SwarmReceipts(journal, origin.workspace, origin.parent)
    await successor.record("open", "batch.opened", continuation(origin, worker))

    with pytest.raises(JournalConflict, match="Stale worker address"):
        tasks.message_worker(reviewed, "draft", "Review the error handling")
    target = f"{successor.id}/1"
    assert worker not in tasks.swarm(origin.id)["message_targets"]
    current = tasks.swarm(successor.id)["message_targets"][target]
    assert current.worker_id == worker and current.position == target
    assert not read_swarm(journal, origin.workspace, successor.id)["members"][0].get("messages")
    receipt = tasks.message_worker(current, "new-address", "Review the error handling")
    assert receipt["target"] == target
