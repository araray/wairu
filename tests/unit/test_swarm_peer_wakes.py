"""Fence native wake authority at the same cutoff that claims the parked worker."""

import asyncio
import sqlite3
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tests.unit.test_swarm_addresses import continuation
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_peer_groups import (
    create_peer_group,
    link_peer_workers,
    read_peer_group,
    revoke_peer_group,
)
from wairu.sessions.swarm_peer_wakes import (
    discover_parked_peers,
    grant_peer_wake,
    queue_peer_wake,
    revoke_peer_wake,
)
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_wake import list_wakes, read_wake, request_wake
from wairu.sessions.swarm_wake_history import PAGE_SIZE, read_batch_wakes
from wairu.subagents import SubagentResult


async def branches(tmp_path, *, journal=None, workspace="project"):
    journal = journal or SessionJournal(tmp_path)
    scope = journal, workspace, "owner"
    budget = BudgetLedger(journal, scope[1]).create(50_000_000, 200)
    group = create_peer_group(*scope)
    source, parked = (SwarmReceipts(*scope) for _ in range(2))
    for batch in (source, parked):
        await batch.record("open", "batch.opened", {
            "version": 1, "description": "Review", "session_id": batch.parent, "items": ["first", "second"],
            "steering": 1, "member_control": 1, "peer_group": group, "budget_id": budget,
            "generation_deadline": time.time() + 300,
        })
    await source.member_event(1, None)
    await source.member_event(2, None)
    await parked.member_event(1, SubagentResult(ok=True, last_service={
        "configured_instance": "fixture", "model": "review", "provider": "fixture",
    }, transcript={"session_id": "saved", "messages": 2, "digest": "0" * 64, "instruction_digest": "f" * 64}))
    await parked.member_event(2, SubagentResult(ok=True))
    await parked.record("close", "batch.closed", {"state": "completed"})
    return scope, budget, group, source, parked


def sender(batch, ordinal):
    return SimpleNamespace(
        journal=batch.journal, workspace=batch.workspace, parent=batch.parent,
        batch=batch.id, member=ordinal, generation=1,
    )


def native(source, group, ordinal, target, call="send", text="Quoted finding", **changes):
    worker = f"{source.id}/{ordinal}"
    args = {"worker": target, "target": target, "generation": 1, "text": text, **changes}
    return queue_peer_wake(sender(source, ordinal), group, worker, "assistant-request", call, args, lambda: True)


def authorize(scope, group, source, ordinal, target, count=1):
    worker = f"{source.id}/{ordinal}"
    link_peer_workers(*scope, group, worker, target)
    return grant_peer_wake(*scope, group, worker, target, count, 60)


async def activate(scope, budget, group, parked, target, request):
    dest = SwarmReceipts(*scope)
    await dest.record("open", "batch.opened", {
        **continuation(parked, target), "peer_group": group, "budget_id": budget,
        "wake_request": request,
    })
    return dest


async def test_native_wakes_share_one_atomic_owner_activation(tmp_path):
    scope, budget, group, source, parked = await branches(tmp_path)
    target, left_sender = f"{parked.id}/1", f"{source.id}/1"
    link_peer_workers(*scope, group, left_sender, target)
    assert discover_parked_peers(sender(source, 1), group, left_sender)["recipients"] == []
    with pytest.raises(ValueError, match="outside the directed wake grant"):
        native(source, group, 1, target)
    with pytest.raises(ValueError, match="Unknown peer group"):
        grant_peer_wake(scope[0], scope[1], "another parent", group, left_sender, target, 1, 60)
    left_grant = grant_peer_wake(*scope, group, left_sender, target, 1, 60)
    right_grant = authorize(scope, group, source, 2, target)
    assert discover_parked_peers(sender(source, 1), group, left_sender)["recipients"] == [
        {"worker_id": target, "target": target, "generation": 1},
    ]
    with pytest.raises(JournalConflict, match="Stale wake generation"):
        native(source, group, 1, target, generation=2)

    left, dupe = await asyncio.gather(*(
        asyncio.to_thread(native, source, group, 1, target) for _ in range(2)
    ))
    assert left == dupe and left["grant_id"] == left_grant["id"]
    with pytest.raises(JournalConflict, match="Conflicting replay"):
        native(source, group, 1, target, text="different")
    owner = request_wake(*scope, target, target, 1, "owner", "Inspect intent")
    right = native(source, group, 2, target, text="Other finding")
    extra = native(source, group, 1, target, call="second", text="Another left finding")
    assert extra["sequence"] > right["sequence"] > owner["sequence"] > left["sequence"]
    await source.member_event(2, SubagentResult(ok=True))
    winners = await asyncio.gather(
        activate(scope, budget, group, parked, target, left["id"]),
        activate(scope, budget, group, parked, target, right["id"]),
        return_exceptions=True,
    )
    [destination] = [batch for batch in winners if isinstance(batch, SwarmReceipts)]
    [rejected] = [exc for exc in winners if isinstance(exc, Exception)]
    assert isinstance(rejected, JournalConflict)
    roster = read_swarm(scope[0], scope[1], destination.id)
    messages = roster["members"][0]["messages"]
    ordered = [left, owner, right, extra]
    assert [row["wake_id"] for row in messages] == [row["id"] for row in ordered]
    assert "source" not in messages[1]
    for message, receipt in zip(messages, ordered, strict=True):
        saved = read_wake(*scope, receipt["id"])
        assert saved["destination"] == destination.id and saved["message_sequence"] == message["sequence"]
        if "sender" in receipt:
            assert message["source"] == receipt["sender"]
    assert right_grant["id"] == right["grant_id"]
    assert {row["activations"] for row in read_peer_group(*scope, group)["wake_grants"]} == {1}
    assert native(source, group, 1, target)["destination"] == destination.id
    assert discover_parked_peers(sender(source, 1), group, left_sender)["recipients"] == []

    destination.generation = 2
    resume = {"ordinals": [1], "steering": 1, "peer_group": group, "wake_request": roster["wake_request"],
              "generation_deadline": time.time() + 300}
    with pytest.raises(sqlite3.IntegrityError, match="native peer recovery"):
        await destination.record("resume", "batch.resumed", resume)
    await destination.record("resume", "batch.resumed", {**resume, "wake_protocol": 1})

    # The model can have confirmed the original delivery before a later generation becomes uncertain.
    with scope[0].transaction(write=True) as db:
        for generation, delivered in ((1, True), (2, False)):
            db.execute("INSERT INTO swarm_deliveries VALUES (?,?,?,?)",
                       (messages[0]["sequence"], generation, "{}", delivered))
    for batch, direction, expected in (
        (source, "sender", [extra, right, left]),
        (parked, "parked", [extra, right, owner, left]),
        (destination, "activated", [extra, right, owner, left]),
    ):
        rows = read_batch_wakes(scope[0], scope[1], batch.id)["entries"]
        assert [row["id"] for row in rows] == [row["id"] for row in expected]
        assert all(row["direction"] == [direction] and row["destination"] == destination.id for row in rows)
        assert rows[0]["delivery"] == {"state": "queued"}
        assert rows[-1]["state"] == "admitted" and rows[-1]["grant_id"] == left_grant["id"]
        assert rows[-1]["delivery"] == {
            "state": "delivered", "confirmed_generation": 1,
            "latest": {"generation": 2, "state": "unconfirmed"},
        }


async def test_wake_pages_exclude_new_writes_and_foreign_batches(tmp_path):
    journal, workspace, parent = SessionJournal(tmp_path), "project", "owner"
    _, _, _, source, parked = await branches(tmp_path, journal=journal, workspace=workspace)
    target = f"{parked.id}/1"
    requests = [
        request_wake(journal, workspace, parent, target, target, 1, f"repeat-{i}", "private follow-up request")
        for i in range(PAGE_SIZE + 2)
    ]
    first = read_batch_wakes(journal, workspace, parked.id)
    request_wake(journal, workspace, parent, target, target, 1, "new", "private new request")
    second = read_batch_wakes(journal, workspace, parked.id, before=first["next_before"])
    rows = first["entries"] + second["entries"]
    assert [row["id"] for row in rows] == [row["id"] for row in reversed(requests)]
    assert second["next_before"] is None and all(row["state"] == "queued" for row in rows)
    assert "private follow-up" not in str(rows)
    assert read_batch_wakes(journal, workspace, source.id)["entries"] == []
    with pytest.raises(ValueError, match="Unknown swarm"):
        read_batch_wakes(journal, "other-workspace", parked.id)
    with pytest.raises(ValueError, match="cursor"):
        read_batch_wakes(journal, workspace, parked.id, before=True)


async def test_shared_peer_permissions_bind_review_to_heads_and_replay_one_grant(tmp_path):
    scope, budget, group, source, parked = await branches(tmp_path)
    journal, workspace, _ = scope
    host = HostService(journal, workspace)
    read_only = HostService(journal, workspace, read_only=True)
    preview, apply = "swarm.peer_authority.preview", "swarm.peer_authority.apply"
    lookup = "swarm.peer_authority.receipt"
    assert lookup in read_only.capabilities
    sender, recipient = f"{source.id}/1", f"{parked.id}/1"
    link = {"batch_id": source.id, "request": {"action": "link", "sender": sender, "recipient": recipient}}
    plan = read_only.call(preview, link)
    assert plan["group_id"] == group and not plan["already_linked"]
    assert plan["recipient"] == {"worker_id": recipient, "target": recipient, "generation": 1}
    command = {**link, "expected": plan["digest"], "command_id": uuid4().hex}
    with pytest.raises(HostError) as denied:
        read_only.call(apply, command)
    assert denied.value.error["code"] == "forbidden" and read_peer_group(*scope, group)["links"] == []

    assert read_only.call(lookup, command) == {"receipt": None}
    linked = host.call(apply, command)
    assert linked["sender"] == sender
    assert read_only.call(lookup, command) == {"receipt": linked}
    assert read_peer_group(*scope, group)["links"] == [{"sender": sender, "recipient": recipient}]
    grant = {**link, "request": {**link["request"], "action": "wake", "activation_limit": 2, "ttl_seconds": 90}}
    wake = host.call(preview, grant)
    assert wake["budget_id"] == budget and read_peer_group(*scope, group)["wake_grants"] == []
    args = {**grant, "expected": wake["digest"], "command_id": uuid4().hex}
    assert read_only.call(lookup, args) == {"receipt": None}
    first, second = await asyncio.gather(*(asyncio.to_thread(host.call, apply, args) for _ in range(2)))
    assert first == second and first["activation_limit"] == 2
    [saved] = read_peer_group(*scope, group)["wake_grants"]
    assert saved["id"] == first["id"] and saved["budget_id"] == budget
    with pytest.raises(HostError, match="different peer permission"):
        host.call(apply, {**args, "expected": "0" * 64})
    with pytest.raises(HostError, match="different peer permission"):
        read_only.call(lookup, {**args, "expected": "0" * 64})
    revoke_peer_wake(*scope, group, first["id"])
    assert read_only.call(lookup, args) == {"receipt": first}
    assert host.call(apply, args) == first and read_peer_group(*scope, group)["wake_grants"][0]["revoked"]

    other_link = {**link, "request": {**link["request"], "sender": f"{source.id}/2"}}
    reviewed = host.call(preview, other_link)
    successor = SwarmReceipts(*scope)
    await successor.record("open", "batch.opened", {
        **continuation(parked, recipient), "peer_group": group, "budget_id": budget,
    })
    with pytest.raises(HostError, match="changed since review"):
        host.call(apply, {**other_link, "expected": reviewed["digest"], "command_id": uuid4().hex})
    assert read_peer_group(*scope, group)["links"] == [{"sender": sender, "recipient": recipient}]
    assert host.call(preview, other_link)["recipient"]["target"] == f"{successor.id}/1"
    with pytest.raises(HostError):
        HostService(journal, "different-workspace").call(preview, link)
    with pytest.raises(HostError):
        HostService(journal, "different-workspace", read_only=True).call(lookup, args)


async def test_shared_peer_group_creation_recovers_the_same_id(tmp_path):
    scope, _, _, batch, _ = await branches(tmp_path)
    journal, workspace, _ = scope
    host = HostService(journal, workspace)
    args = {"batch_id": batch.id, "request": {"action": "create_group"}}
    preview = host.call("swarm.peer_authority.preview", args)
    command = {**args, "expected": preview["digest"], "command_id": uuid4().hex}
    first = host.call("swarm.peer_authority.apply", command)
    assert HostService(journal, workspace).call("swarm.peer_authority.apply", command) == first
    assert read_peer_group(*scope, first["group_id"])["links"] == []
    assert read_swarm(journal, workspace, batch.id)["peer_group"] != first["group_id"]


async def test_revoked_and_moved_senders_cannot_contribute_even_to_an_owner_wake(tmp_path):
    scope, budget, group, source, parked = await branches(tmp_path)
    target = f"{parked.id}/1"
    moved_grant = authorize(scope, group, source, 1, target)
    revoked_grant = authorize(scope, group, source, 2, target)
    moved = native(source, group, 1, target)
    revoked = native(source, group, 2, target)
    owner = request_wake(*scope, target, target, 1, "owner", "Owner review")
    assert revoke_peer_wake(*scope, group, revoked_grant["id"])["revoked"]
    [outgoing] = read_swarm(scope[0], scope[1], source.id)["members"][1]["sent_messages"]
    assert outgoing["wake_id"] == revoked["id"] and outgoing["state"] == "blocked"
    with pytest.raises(ValueError, match="revoked"):
        await activate(scope, budget, group, parked, target, revoked["id"])
    await source.member_event(1, SubagentResult(ok=True))
    successor = SwarmReceipts(*scope)
    await successor.record("open", "batch.opened", {
        **continuation(source, f"{source.id}/1"), "peer_group": group, "budget_id": budget,
    })
    dest = await activate(scope, budget, group, parked, target, owner["id"])
    receipts = {row["id"]: row for row in list_wakes(*scope)}
    assert receipts[moved["id"]]["state"] == "blocked"
    assert "moved after queueing" in receipts[moved["id"]]["detail"]
    assert receipts[revoked["id"]]["state"] == "blocked"
    assert "revoked" in receipts[revoked["id"]]["detail"]
    [message] = read_swarm(scope[0], scope[1], dest.id)["members"][0]["messages"]
    assert message["wake_id"] == owner["id"] and "source" not in message
    assert moved_grant["id"] != revoked_grant["id"]
    assert {row["activations"] for row in read_peer_group(*scope, group)["wake_grants"]} == {0}


async def test_group_revocation_blocks_pending_native_wakes_without_a_coordinator(tmp_path):
    scope, budget, group, source, parked = await branches(tmp_path)
    target = f"{parked.id}/1"
    grant = authorize(scope, group, source, 1, target)
    queued = native(source, group, 1, target)
    revoke_peer_group(*scope, group)
    saved = read_wake(*scope, queued["id"])
    assert saved["state"] == "blocked" and saved["destination"] is None
    assert "group has been revoked" in saved["detail"]
    with pytest.raises(ValueError, match="revoked"):
        await activate(scope, budget, group, parked, target, queued["id"])
    assert read_peer_group(*scope, group)["wake_grants"][0]["id"] == grant["id"]
    assert len(scope[0].streams(scope[1], "swarm")) == 2
