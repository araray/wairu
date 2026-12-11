import asyncio
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import WorkerInbox, read_message, submit_message
from wairu.sessions.swarm_peers import PeerMessenger, peer_grant, revoke_peers
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm


async def open_batch(root, parent="parent"):
    journal = SessionJournal(root)
    batch = SwarmReceipts(journal, "workspace", parent)
    grant = peer_grant([1, 2, 3])
    await batch.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "steering": 1,
            "member_control": 1,
            "peer_messages": grant,
            "generation_deadline": time.time() + 600,
            "items": ["left", "right", "waiting"],
            "description": "reviews",
            "session_id": parent,
        },
    )
    await batch.member_event(1, None)
    await batch.member_event(2, None)
    return batch, grant


def messenger(batch, grant, ordinal=2, parent="parent", workspace="workspace"):
    # Each source gets an independent connection to the same journal.
    inbox = WorkerInbox(
        SessionJournal(batch.journal.path.parent),
        workspace,
        parent,
        batch.id,
        ordinal,
        batch.generation,
        lambda service: None,
    )
    return PeerMessenger(inbox, grant, lambda: True)


async def test_peer_identity_quotas_and_atomic_stop(tmp_path):
    batch, grant = await open_batch(tmp_path)
    peer = messenger(batch, grant)
    for principal in [
        messenger(batch, grant, parent="other"),
        messenger(batch, grant, workspace="other"),
    ]:
        with pytest.raises(ValueError, match="Unknown swarm"):
            principal.admit("req", "id", 1, 1, "finding")
    with pytest.raises(ValueError, match="different reviewer"):
        peer.admit("req", "id", 2, 1, "self")
    with pytest.raises(ValueError, match="not started"):
        peer.admit("req", "id", 3, 1, "queued")
    receipts = await asyncio.gather(
        *(asyncio.to_thread(peer.admit, "req", "id", 1, 1, "same") for _ in range(2))
    )
    assert receipts[0] == receipts[1]
    with pytest.raises(ValueError, match="Conflicting replay"):
        peer.admit("req", "id", 1, 1, "different")
    for i in range(1, grant["pending_limit"]):
        peer.admit(str(i), "id", 1, 1, "same")
    with pytest.raises(ValueError, match="quota"):
        peer.admit("overflow", "id", 1, 1, "same")
    # Operator admission is independent of peer quotas and shares the order.
    op = submit_message(batch.journal, "workspace", "parent", batch.id, 1, 1, "note", "owner")
    status = read_swarm(batch.journal, "workspace", batch.id)
    msgs = status["members"][0]["messages"]
    sent = status["members"][1]["sent_messages"]
    assert [m["sequence"] for m in sent] == [m["sequence"] for m in msgs[:-1]]
    assert all(m["member"] == 1 and m["state"] == "queued" for m in sent)
    assert len(msgs) == 9 and msgs[-1]["sequence"] == op["sequence"]
    assert all(m["source"] == {"kind": "peer", "member": 2, "generation": 1} for m in msgs[:-1])
    assert "same" not in repr(msgs)
    assert (
        read_message(batch.journal, "workspace", "parent", batch.id, msgs[0]["message_id"])["text"]
        == "same"
    )
    target = messenger(batch, grant, 1).inbox
    target._record_dispatch(receipts[0]["sequence"], {})
    with pytest.raises(ValueError, match="quota"):
        peer.admit("overflow", "id", 1, 1, "same")
    target.confirm()
    assert peer.admit("overflow", "id", 1, 1, "same")["sequence"] > op["sequence"]
    request_member_stop(batch.journal, "workspace", batch.id, 2, 1)
    with pytest.raises(ValueError, match="stopped"):
        peer.admit("after", "id", 1, 1, "no send")


async def test_revoke_races_admission_and_fences_older_coordinators(tmp_path):
    batch, grant = await open_batch(tmp_path)
    peer = messenger(batch, grant)
    gate = Barrier(2)

    def send():
        gate.wait()
        try:
            return peer.admit("req", "id", 1, 1, "accepted before revoke")
        except ValueError as exc:
            assert "inactive" in str(exc)
            return None

    def revoke():
        gate.wait()
        return revoke_peers(batch.journal, "workspace", "parent", batch.id, 1)

    with ThreadPoolExecutor(2) as pool:
        send_task = pool.submit(send)
        revoke_task = pool.submit(revoke)
        accepted = send_task.result(timeout=5)
        assert revoke_task.result(timeout=5)["peer_messages"] == "revoked"
    assert peer.get_tool_definitions() == []
    with pytest.raises(ValueError, match="inactive"):
        peer.admit("new", "id", 1, 1, "no send")
    roster = read_swarm(batch.journal, "workspace", batch.id)
    assert roster["peer_messages_revoked"]
    assert len(roster["members"][0].get("messages", [])) == int(accepted is not None)
    batch.generation = 2
    with pytest.raises(sqlite3.IntegrityError, match="original peer messaging"):
        await batch.record("resume", "batch.resumed", {"ordinals": [1, 2], "steering": 1})
    await batch.record(
        "resume",
        "batch.resumed",
        {
            "ordinals": [1, 2],
            "steering": 1,
            "peer_messages": grant,
            "generation_deadline": time.time() + 600,
        },
    )
    with pytest.raises(ValueError):
        peer.admit("old", "call", 1, 1, "stale")
    with pytest.raises(ValueError, match="Stale generation"):
        revoke_peers(batch.journal, "workspace", "parent", batch.id, 1)


async def test_async_owner_lookup_rechecks_grant_and_rejects_untrusted_arguments(tmp_path):
    from types import SimpleNamespace

    batch, grant = await open_batch(tmp_path)
    source = messenger(batch, grant)
    entered, release = asyncio.Event(), asyncio.Event()
    args = {"member": 1, "generation": 1, "text": "Check {{ secrets }}."}

    class Store:
        async def get_session(self, session):
            entered.set()
            await release.wait()
            return SimpleNamespace(
                messages=[
                    SimpleNamespace(
                        id="stored",
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "wire",
                                "function": {"name": "send_peer_message", "arguments": args},
                            }
                        ],
                    )
                ]
            )

    client = Store()
    with pytest.raises(ValueError, match="exactly"):
        await source.send(client, "session", "wire", {**args, "sender": 3})
    task = asyncio.create_task(source.send(client, "session", "wire", args))
    await asyncio.wait_for(entered.wait(), 3)
    revoke_peers(batch.journal, "workspace", "parent", batch.id, 1)
    release.set()
    with pytest.raises(ValueError, match="inactive"):
        await task
    with pytest.raises(ValueError, match="differs from"):
        await source.send(client, "session", "wire", {**args, "text": "another value"})
    with pytest.raises(ValueError, match="No matching"):
        await source.send(client, "session", "invented", args)
    with pytest.raises(ValueError, match="no longer owns"):
        await source.send(client, "session", "wire", args, expected_request_id="replaced")
    assert "messages" not in read_swarm(batch.journal, "workspace", batch.id)["members"][0]


async def test_peer_generation_cap_counts_acknowledged_messages(tmp_path):
    batch, grant = await open_batch(tmp_path)
    source = messenger(batch, grant)
    target = messenger(batch, grant, 1).inbox
    for i in range(grant["generation_limit"]):
        receipt = source.admit(str(i), "same-wire-id", 1, 1, "repeatable observation")
        target._record_dispatch(receipt["sequence"], {})
        target.confirm()
    with pytest.raises(ValueError, match="quota"):
        source.admit("new-response", "same-wire-id", 1, 1, "repeatable observation")
    assert len(read_swarm(batch.journal, "workspace", batch.id)["members"][0]["messages"]) == 128


async def test_operator_records_survive_peer_schema_migration(tmp_path):
    journal = SessionJournal(tmp_path)
    legacy = SwarmReceipts(journal, "workspace", "owner")
    await legacy.record("open", "batch.opened", {
        "version": 1, "steering": 1, "description": "old reviews", "session_id": "owner",
        "items": ["check old", "check new"], "generation_deadline": time.time() + 300,
    })
    receipt = submit_message(journal, "workspace", "owner", legacy.id, 1, 1, "owner-note", "details")
    before = read_message(journal, "workspace", "owner", legacy.id, "owner-note")
    with journal.transaction() as db:
        assert "peer_sender" not in {row["name"] for row in db.execute("PRAGMA table_info(swarm_messages)")}
    await open_batch(tmp_path)
    assert read_message(journal, "workspace", "owner", legacy.id, "owner-note") == before
    assert submit_message(journal, "workspace", "owner", legacy.id, 1, 1, "owner-note", "details") == receipt
    roster = read_swarm(journal, "workspace", legacy.id)
    assert "peer_messages" not in roster and "source" not in roster["members"][0]["messages"][0]
    assert messenger(legacy, peer_grant([1, 2]), parent="owner").get_tool_definitions() == []


async def test_peer_admission_serializes_with_recipient_completion(tmp_path):
    batch, grant = await open_batch(tmp_path)
    peer = messenger(batch, grant)
    target = messenger(batch, grant, 1).inbox
    barrier = Barrier(2)

    def admit():
        barrier.wait()
        try:
            return peer.admit("req", "id", 1, 1, "found a mismatch")
        except ValueError as exc:
            assert "closed its inbox" in str(exc)

    def finish():
        barrier.wait()
        return target.close_if_empty()

    accepted, closed = await asyncio.gather(asyncio.to_thread(admit), asyncio.to_thread(finish))
    assert (accepted is None) == closed
    if accepted:
        target._record_dispatch(accepted["sequence"], {})
        target.confirm()
        assert target.close_if_empty()
    with pytest.raises(ValueError, match="closed its inbox"):
        peer.admit("late", "id", 1, 1, "too late")
