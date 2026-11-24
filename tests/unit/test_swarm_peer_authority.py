"""Keep live peer selection bounded and fence confirmation against the chosen heads."""

import time
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_peer_groups import create_peer_group, read_peer_group
from wairu.sessions.swarm_receipts import SwarmReceipts


async def test_live_link_picker_pages_and_rejects_a_stopped_head(tmp_path):
    workspace, parent = str(tmp_path), "owner"
    journal = SessionJournal(tmp_path / "journal")
    group = create_peer_group(journal, workspace, parent)
    sender_batch, recipient_batch = (SwarmReceipts(journal, workspace, parent) for _ in range(2))
    live = []
    for batch, count in ((sender_batch, 33), (recipient_batch, 2)):
        await batch.record("open", "batch.opened", {
            "version": 1, "description": "Review", "session_id": parent,
            "items": [f"item {index}" for index in range(1, count + 2)],
            "steering": 1, "member_control": 1, "peer_group": group,
            "generation_deadline": time.time() + 300,
        })
        for ordinal in range(1, count + 1):
            await batch.member_event(ordinal, None)
            live.append(f"{batch.id}/{ordinal}")

    observer = HostService(journal, workspace, read_only=True)
    owner = HostService(journal, workspace)
    params = {"batch_id": sender_batch.id}
    candidates = "swarm.peer_authority.candidates"
    page = observer.call(candidates, params)
    following = observer.call(candidates, {**params, "after": page["next_after"]})
    workers = [row["worker_id"] for row in page["candidates"] + following["candidates"]]
    assert len(page["candidates"]) == 32 and following["next_after"] is None
    assert workers == sorted(live, key=member_ref)

    sender, recipient = f"{sender_batch.id}/1", f"{recipient_batch.id}/1"
    preview = {**params, "request": {
        "action": "link", "sender": sender, "recipient": recipient,
        "heads": {"sender": {"target": sender, "generation": 1},
                  "recipient": {"target": recipient, "generation": 1}},
    }}
    selected = observer.call("swarm.peer_authority.preview", preview)
    confirm = {**preview, "expected": selected["digest"], "command_id": uuid4().hex}
    with pytest.raises(HostError, match="read-only"):
        observer.call("swarm.peer_authority.apply", confirm)
    request_member_stop(journal, workspace, recipient_batch.id, 1, 1)
    with pytest.raises(HostError, match="changed since review"):
        owner.call("swarm.peer_authority.apply", confirm)

    [remaining] = owner.call(candidates, {**params, "exclude": sender})["candidates"]
    assert remaining["worker_id"] == f"{recipient_batch.id}/2"
    assert read_peer_group(journal, workspace, parent, group)["links"] == []
