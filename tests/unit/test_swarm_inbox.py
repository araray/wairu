import asyncio
import json
import sqlite3
import time

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_control import StopBeforeDispatch, request_member_stop
from wairu.sessions.swarm_inbox import WorkerInbox, read_message, submit_message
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
