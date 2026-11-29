import asyncio
import json
import sqlite3
import time

import pytest

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_broadcast import broadcast_message, read_broadcast
from wairu.sessions.swarm_control import StopBeforeDispatch, request_member_stop
from wairu.sessions.swarm_inbox import (
    QueuedInstructionWithdrawn, WorkerInbox, next_queued_message, read_message, submit_message, withdraw_message,
)
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm


async def open_inbox(tmp_path):
    db = SessionJournal(tmp_path)
    receipt = SwarmReceipts(db, "tree", "parent")
    await receipt.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "steering": 1,
            "member_control": 1,
            "session_id": "parent",
            "description": "review",
            "items": ["a", "b"],
            "generation_deadline": time.time() + 300,
        },
    )
    return db, receipt


async def test_inbox_identity_scope_order_stop_and_old_generation_fence(tmp_path):
    db, receipt = await open_inbox(tmp_path)
    args = (db, "tree", "parent", receipt.id, 1, 1)
    first, duplicate = await asyncio.gather(
        *(asyncio.to_thread(submit_message, *args, "one", "private") for _ in range(2))
    )
    assert first == duplicate
    for scope, content, pattern in [
        (args, "changed", "different submission"),
        ((db, "tree", "other", receipt.id, 1, 1), "private", "Unknown swarm"),
        ((db, "other", "parent", receipt.id, 1, 1), "private", "Unknown swarm"),
        ((*args[:4], 2, 1), "private", "different submission"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            submit_message(*scope, "one", content)
    with pytest.raises(ValueError, match="Stale generation"):
        submit_message(*args[:5], 2, "new", "valid")
    for token, content in [("a/b", "text"), ("large", "🪶" * 4097), ("empty", "  ")]:
        with pytest.raises(ValueError):
            submit_message(*args, token, content)
    assert submit_message(*args, "two", "next")["sequence"] > first["sequence"]
    request_member_stop(db, "tree", receipt.id, 1, 1)
    stopped = WorkerInbox(*args, lambda service: None)
    with pytest.raises(StopBeforeDispatch):
        stopped._record_dispatch(first["sequence"], {})
    with pytest.raises(StopBeforeDispatch):
        stopped.close_if_empty()
    assert read_message(db, "tree", "parent", receipt.id, "one")["text"] == "private"
    with pytest.raises(ValueError, match="Unknown swarm"):
        read_message(db, "tree", "other", receipt.id, "one")
    assert submit_message(*args, "one", "private") == first
    with pytest.raises(ValueError, match="stopped"):
        submit_message(*args, "three", "later")
    messages = read_swarm(db, "tree", receipt.id)["members"][0]["messages"]
    assert [m["state"] for m in messages] == ["parked", "parked"]
    assert "private" not in json.dumps(messages)
    receipt.generation = 2
    with pytest.raises(sqlite3.IntegrityError, match="steering support"):
        await receipt.record("resume", "batch.resumed", {"ordinals": [2]})


async def test_withdrawal_fences_a_stale_selection_and_preserves_the_other_messages(tmp_path):
    from wairu.sessions.swarm_streams import RecordedWorker, RecordedWorkerTurn
    from wairu.sessions.turn_steering import SteeringAdvanced

    journal, batch = await open_inbox(tmp_path)
    scope = (journal, "tree", "parent", batch.id)
    first = submit_message(*scope, 1, 1, "discard", "Private correction")["sequence"]
    second = submit_message(*scope, 1, 1, "keep", "Next correction")["sequence"]
    inbox = WorkerInbox(*scope, 1, 1, lambda *_: None)
    turn = RecordedWorkerTurn(RecordedWorker(*scope, 1, 1, 1, None, None, steering=True), 0)
    selected, _ = turn.steering_input(0)
    assert selected["sequence"] == first
    with journal.transaction() as db:
        assert next_queued_message(db, batch.id, 1)["seq"] == first
    with pytest.raises(ValueError, match="Stale generation"):
        withdraw_message(*scope, 1, 2, first)
    with pytest.raises(ValueError, match="Unknown message"):
        withdraw_message(*scope, 2, 1, first)
    with pytest.raises(ValueError, match="Unknown swarm"):
        withdraw_message(journal, "tree", "foreign", batch.id, 1, 1, first)
    cancelled = withdraw_message(*scope, 1, 1, first)
    assert cancelled == withdraw_message(*scope, 1, 1, first)
    assert cancelled["state"] == "withdrawn"
    assert submit_message(*scope, 1, 1, "discard", "Private correction")["sequence"] == first
    with pytest.raises(QueuedInstructionWithdrawn):
        inbox._record_dispatch(first, {})
    with pytest.raises(SteeringAdvanced, match="changed before model admission"):
        with journal.transaction(write=True) as db:
            turn._reserve_input(db, 0, selected)
    with pytest.raises(sqlite3.IntegrityError, match="withdrawn"):
        with journal.transaction(write=True) as db:
            db.execute("INSERT INTO swarm_deliveries(message,generation,checkpoint) VALUES(?,?,?)", (first, 1, "{}"))
    with journal.transaction() as db:
        assert next_queued_message(db, batch.id, 1)["seq"] == second
    assert turn.steering_input(0)[0]["sequence"] == second
    inbox._record_dispatch(second, {})
    with pytest.raises(ValueError, match="already bound"):
        withdraw_message(*scope, 1, 1, second)
    inbox.confirm()
    assert inbox.close_if_empty()
    message = read_message(*scope, sequence=first)
    assert message["text"] == "Private correction"
    assert message["delivery"] == {"state": "withdrawn", "withdrawn_generation": 1}
    states = read_swarm(journal, "tree", batch.id)["members"][0]["messages"]
    assert [row["state"] for row in states] == ["withdrawn", "delivered"]
    assert "Private correction" not in json.dumps(states)


async def test_empty_worker_input_is_rechecked_until_the_step_is_admitted(tmp_path):
    from wairu.sessions.swarm_streams import RecordedWorker, RecordedWorkerTurn
    from wairu.sessions.turn_steering import SteeringAdvanced

    journal, batch = await open_inbox(tmp_path)
    scope = (journal, "tree", "parent", batch.id)
    turn = RecordedWorkerTurn(RecordedWorker(*scope, 1, 1, 1, None, None, steering=True), 0)
    binding, _ = turn.steering_input(0)
    assert binding == {}
    first = submit_message(*scope, 1, 1, "arrived", "First request correction")
    with pytest.raises(SteeringAdvanced, match="changed before model admission"):
        with journal.transaction(write=True) as db:
            turn._reserve_input(db, 0, binding)
    selected, instructions = turn.steering_input(0)
    assert selected["sequence"] == first["sequence"]
    assert instructions[0]["text"] == "First request correction"

    # A previous admission can already have frozen an empty selection for this step.
    turn._step_inputs[0] = {}
    assert turn.steering_input(0) == ({}, [])
    with journal.transaction(write=True) as db:
        turn._reserve_input(db, 0, {})
        assert db.execute("SELECT COUNT(*) FROM swarm_deliveries").fetchone()[0] == 0
    assert turn.steering_input(1)[0] == selected


async def test_atomic_close_and_submission_have_one_winner(tmp_path):
    db, receipt = await open_inbox(tmp_path)
    args = (db, "tree", "parent", receipt.id, 1, 1)
    inbox = WorkerInbox(*args, lambda service: None)
    closed, sent = await asyncio.gather(
        asyncio.to_thread(inbox.close_if_empty),
        asyncio.to_thread(submit_message, *args, "one", "hello"),
        return_exceptions=True,
    )
    if closed:
        assert isinstance(sent, ValueError)
        with pytest.raises(ValueError, match="finished"):
            request_member_stop(db, "tree", receipt.id, 1, 1)
    else:
        assert sent["sequence"] and not inbox.close_if_empty()


async def test_lookup_by_receipt_sequence_preserves_message_scope(tmp_path):
    journal, batch = await open_inbox(tmp_path)
    _, other_batch = await open_inbox(tmp_path)
    scope = (journal, "tree", "parent", batch.id)
    saved = submit_message(*scope, 1, 1, "2", "Saved observation")
    sent_elsewhere = submit_message(journal, "tree", "parent", other_batch.id, 1, 1, "other", "Other text")
    assert read_message(*scope, sequence=saved["sequence"]) == read_message(*scope, "2")
    with pytest.raises(ValueError, match="Unknown message"):
        read_message(*scope, sequence=sent_elsewhere["sequence"])
    for wrong_scope in ((journal, "elsewhere", "parent", batch.id), (journal, "tree", "other", batch.id)):
        with pytest.raises(ValueError, match="Unknown swarm"):
            read_message(*wrong_scope, sequence=saved["sequence"])
    with pytest.raises(ValueError, match="Provide a message ID or use --sequence"):
        read_message(*scope)
    with pytest.raises(ValueError, match="Provide a message ID or use --sequence"):
        read_message(*scope, "2", sequence=saved["sequence"])
    for invalid in (0, -1, True, 2**63):
        with pytest.raises(ValueError, match="Invalid inbox receipt sequence"):
            read_message(*scope, sequence=invalid)


async def test_broadcast_deduplicates_across_a_close_and_generation_change(tmp_path):
    journal, swarm = await open_inbox(tmp_path)
    scope = (journal, "tree", "parent", swarm.id)
    first = WorkerInbox(*scope, 1, 1, lambda service: None)
    second = WorkerInbox(*scope, 2, 1, lambda service: None)
    closed, sent, replay = await asyncio.gather(
        asyncio.to_thread(second.close_if_empty),
        asyncio.to_thread(broadcast_message, *scope, 1, "exact", "New instruction"),
        asyncio.to_thread(broadcast_message, *scope, 1, "exact", "New instruction"),
    )
    assert sent == replay
    a, b = sent["recipients"]
    assert (a["member"], a["state"], b["member"], b["state"]) == (1, "queued", 2, "skipped" if closed else "queued")
    with pytest.raises(JournalConflict, match="different instruction"):
        broadcast_message(*scope, 1, "exact", "Modified text")
    with pytest.raises(ValueError, match="Unknown swarm"):
        read_broadcast(journal, "tree", "unrelated", swarm.id, "exact")
    first._record_dispatch(a["sequence"], {})
    first.confirm()
    assert read_broadcast(*scope, "exact")["recipients"][0]["delivered_generation"] == 1
    swarm.generation = 2
    await swarm.record("resume", "batch.resumed", {
        "ordinals": [2], "steering": 1, "member_control": 1, "generation_deadline": time.time() + 300,
    })
    assert broadcast_message(*scope, 1, "exact", "New instruction") == sent
    assert [row["state"] for row in read_broadcast(*scope, "exact")["recipients"]] == [
        "delivered", "skipped" if closed else "parked",
    ]
    with pytest.raises(ValueError, match="Stale generation"):
        broadcast_message(*scope, 1, "new", "New instruction")
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM swarm_messages").fetchone()[0] == (1 if closed else 2)


async def test_withdrawing_one_broadcast_recipient_keeps_the_other_queued(tmp_path):
    journal, batch = await open_inbox(tmp_path)
    scope = (journal, "tree", "parent", batch.id)
    first, second = broadcast_message(*scope, 1, "revise", "Review the new scope")["recipients"]
    withdraw_message(*scope, 1, 1, first["sequence"])
    states = read_broadcast(*scope, "revise")["recipients"]
    assert [(row["sequence"], row["state"]) for row in states] == [
        (first["sequence"], "withdrawn"), (second["sequence"], "queued"),
    ]
