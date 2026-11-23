"""Cross-batch grants, independent generations and atomic inbox admission."""

import asyncio
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_peer_groups import (
    PENDING_LIMIT,
    admit_cross_peer,
    admit_peer_broadcast,
    create_peer_group,
    discover_peer_workers,
    link_peer_workers,
    revoke_peer_group,
)
from wairu.sessions.swarm_peers import GuardedPeerInvocation, PeerMessenger
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.subagents import SubagentResult


async def controlled_workers(tmp_path, *, broadcast=False):
    journal = SessionJournal(tmp_path)
    workspace, parent = "project", "owner"
    group = create_peer_group(journal, workspace, parent)
    batches = [SwarmReceipts(journal, workspace, parent) for _ in range(2)]
    marker = {"peer_broadcast": 1} if broadcast else {}
    for batch in batches:
        await batch.record("open", "batch.opened", {
            "version": 1, "description": "review", "session_id": parent, "items": ["one", "two"],
            "steering": 1, "member_control": 1, "peer_group": group,
            "generation_deadline": time.time() + 300, **marker,
        })
    sending, receiving = batches
    receiving.generation = 2
    await receiving.record("resume", "batch.resumed", {
        "ordinals": [1, 2] if broadcast else [1], "steering": 1, "member_control": 1, "peer_group": group,
        "generation_deadline": time.time() + 300, **marker,
    })
    await sending.member_event(1, None)
    await receiving.member_event(1, None)
    if broadcast:
        await receiving.member_event(2, None)
    sender = SimpleNamespace(
        journal=journal, workspace=workspace, parent=parent, batch=sending.id, member=1, generation=1,
    )
    return journal, group, sender, receiving


async def test_peer_broadcast_charges_only_linked_inboxes_and_replays_after_revocation(tmp_path):
    journal, group, source, receiving = await controlled_workers(tmp_path, broadcast=True)
    worker = f"{source.batch}/1"
    first, second = (f"{receiving.id}/{member}" for member in (1, 2))
    for recipient in (first, second):
        link_peer_workers(journal, source.workspace, source.parent, group, worker, recipient)
    one = {"worker": first, "target": first, "generation": 2, "text": "Earlier observation"}
    for call in range(PENDING_LIMIT):
        admit_cross_peer(source, group, worker, "assistant", str(call), one, lambda: True)
    foreign = "a" * 32 + "/1"
    arguments = {"recipients": [{"worker_id": target, "target": target, "generation": 2}
                                for target in (second, first, foreign)], "text": "Shared evidence"}
    checked = []

    def require_spend(db):
        assert db.in_transaction
        checked.append(True)

    def send(call, args=arguments):
        return admit_peer_broadcast(source, group, worker, "assistant", call, args, lambda: True,
                                    guarded=GuardedPeerInvocation(1, require_spend, {}))

    repeated = {**arguments, "recipients": [arguments["recipients"][0]] * 2}
    with pytest.raises(ValueError, match="distinct"):
        send("malformed", repeated)
    assert not checked
    receipt, duplicate = await asyncio.gather(asyncio.to_thread(send, "shared"), asyncio.to_thread(send, "shared"))
    assert receipt == duplicate and len(checked) == 2
    accepted, saturated, denied = receipt["recipients"]
    assert accepted["worker_id"] == second and accepted["state"] == "queued"
    assert saturated["state"] == "skipped" and "quota" in saturated["reason"]
    assert denied["state"] == "skipped" and "directed grant" in denied["reason"]
    revoke_peer_group(journal, source.workspace, source.parent, group)
    assert send("shared") == receipt
    with pytest.raises(JournalConflict, match="Conflicting replay"):
        send("shared", {**arguments, "text": "Changed"})
    with pytest.raises(ValueError, match="revoked"):
        send("new")
    roster = read_swarm(journal, source.workspace, receiving.id)
    assert [len(row["messages"]) for row in roster["members"]] == [PENDING_LIMIT, 1]
    assert roster["members"][1]["messages"][0]["sequence"] == accepted["sequence"]
    receiving.generation = 3
    with pytest.raises(sqlite3.IntegrityError, match="original peer broadcast catalog"):
        await receiving.record("resume", "batch.resumed", {"ordinals": [2], "steering": 1, "peer_group": group})


async def test_cross_peer_uses_directed_scope_and_independent_generations(tmp_path):
    journal, group, sender, receiving = await controlled_workers(tmp_path)
    worker = f"{sender.batch}/1"
    target = f"{receiving.id}/1"
    args = {"worker": target, "target": target, "generation": 2, "text": "Evidence"}

    def send(call, **changes):
        return admit_cross_peer(sender, group, worker, "assistant", call, {**args, **changes}, lambda: True)

    assert discover_peer_workers(sender, group, worker)["recipients"] == []
    with pytest.raises(ValueError, match="outside the directed grant"):
        send("ungranted")
    link_peer_workers(journal, sender.workspace, sender.parent, group, worker, target)
    with pytest.raises(ValueError, match="Unknown peer group"):
        link_peer_workers(journal, "other", sender.parent, group, worker, target)
    [address] = discover_peer_workers(sender, group, worker)["recipients"]
    assert address == {"worker_id": target, "target": target, "generation": 2}
    with pytest.raises(JournalConflict, match="generation 2"):
        send("wrong-generation", generation=1)
    left, duplicate = await asyncio.gather(
        asyncio.to_thread(send, "valid"), asyncio.to_thread(send, "valid"),
    )
    assert left == duplicate and left["generation"] == 2 and left["sender"]["generation"] == 1
    with pytest.raises(JournalConflict, match="Conflicting replay"):
        send("valid", text="Changed")
    source_roster = read_swarm(journal, sender.workspace, sender.batch)
    target_roster = read_swarm(journal, sender.workspace, receiving.id)
    [outgoing] = source_roster["members"][0]["sent_messages"]
    [incoming] = target_roster["members"][0]["messages"]
    assert outgoing["sequence"] == incoming["sequence"] == left["sequence"]
    assert outgoing["generation"] == 1 and outgoing["target_generation"] == 2
    assert incoming["source"]["worker_id"] == worker and incoming["source"]["batch_id"] == sender.batch
    assert "sent_messages" not in target_roster["members"][0]
    assert "Evidence" not in str(incoming) and "Evidence" not in str(outgoing)
    revoke_peer_group(journal, sender.workspace, sender.parent, group)
    with pytest.raises(ValueError, match="revoked"):
        send("after-revoke")
    assert read_swarm(journal, sender.workspace, receiving.id)["peer_group_revoked"]
    assert len(read_swarm(journal, sender.workspace, receiving.id)["members"][0]["messages"]) == 1


async def test_cross_peer_quota_stop_and_legacy_retry_fence(tmp_path):
    journal, group, sender, receiving = await controlled_workers(tmp_path)
    worker, target = f"{sender.batch}/1", f"{receiving.id}/1"
    link_peer_workers(journal, sender.workspace, sender.parent, group, worker, target)
    args = {"worker": target, "target": target, "generation": 2, "text": "Evidence"}

    for call in range(PENDING_LIMIT):
        admit_cross_peer(sender, group, worker, "assistant", str(call), args, lambda: True)
    with pytest.raises(ValueError, match="quota reached"):
        admit_cross_peer(sender, group, worker, "assistant", "overflow", args, lambda: True)
    request_member_stop(journal, sender.workspace, sender.batch, 1, 1)
    with pytest.raises(ValueError, match="Worker has stopped"):
        admit_cross_peer(sender, group, worker, "assistant", "stopped", args, lambda: True)

    receiving.generation = 3
    with pytest.raises(sqlite3.IntegrityError, match="original peer group"):
        await receiving.record("resume", "batch.resumed", {"ordinals": [1], "steering": 1})
    assert read_swarm(journal, sender.workspace, receiving.id)["generation"] == 2


async def test_sender_cannot_admit_after_revocation_during_native_request_lookup(tmp_path):
    journal, group, source, receiving = await controlled_workers(tmp_path)
    worker, target = f"{source.batch}/1", f"{receiving.id}/1"
    link_peer_workers(journal, source.workspace, source.parent, group, worker, target)
    messenger = PeerMessenger(
        source, None, lambda: False, group=group, worker_id=worker, group_enabled=lambda: True,
    )
    args = {"worker": target, "target": target, "generation": 2, "text": "Must stay private"}
    entered, release = asyncio.Event(), asyncio.Event()

    class Client:
        async def get_session(self, session_id):
            entered.set()
            await release.wait()
            request = SimpleNamespace(id="assistant", role="assistant", tool_calls=[{
                "id": "cross", "function": {"name": messenger.cross_tool.name, "arguments": json.dumps(args)},
            }])
            return SimpleNamespace(messages=[request])

    requested = asyncio.create_task(messenger.send(
        Client(), "worker-session", "cross", args,
        expected_request_id="assistant", tool_name=messenger.cross_tool.name,
    ))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        revoke_peer_group(journal, source.workspace, source.parent, group)
    finally:
        release.set()
    with pytest.raises(ValueError, match="revoked"):
        await requested
    assert messenger.get_tool_definitions() == []
    assert "messages" not in read_swarm(journal, source.workspace, receiving.id)["members"][0]


async def test_moves_fence_both_ends_of_a_peer_link(tmp_path):
    from tests.unit.test_swarm_addresses import continuation

    journal, group, source, receiving = await controlled_workers(tmp_path)
    worker, target = f"{source.batch}/1", f"{receiving.id}/1"
    link_peer_workers(journal, source.workspace, source.parent, group, worker, target)
    args = {"worker": target, "target": target, "generation": 2, "text": "Finding"}
    await receiving.member_event(1, SubagentResult(ok=True))
    next_target = SwarmReceipts(journal, source.workspace, source.parent)
    manifest = continuation(receiving, target)
    manifest["continuations"][0]["generation"] = receiving.generation
    await next_target.record("open", "batch.opened", {**manifest, "peer_group": group})
    await next_target.member_event(1, None)
    with pytest.raises(JournalConflict, match="Stale peer target"):
        admit_cross_peer(source, group, worker, "assistant", "old-target", args, lambda: True)
    resolved = f"{next_target.id}/1"
    assert discover_peer_workers(source, group, worker)["recipients"] == [
        {"worker_id": target, "target": resolved, "generation": 1},
    ]

    sending = SwarmReceipts(journal, source.workspace, source.parent, source.batch)
    sending.tail = read_swarm(journal, source.workspace, source.batch)["through_seq"]
    await sending.member_event(1, SubagentResult(ok=True))
    next_source = SwarmReceipts(journal, source.workspace, source.parent)
    await next_source.record("open", "batch.opened", {**continuation(sending, worker), "peer_group": group})
    await next_source.member_event(1, None)
    with pytest.raises(ValueError, match="no longer owns this worker address"):
        admit_cross_peer(source, group, worker, "assistant", "old-source",
                         {**args, "target": resolved, "generation": 1}, lambda: True)
    assert "messages" not in read_swarm(journal, source.workspace, next_target.id)["members"][0]
