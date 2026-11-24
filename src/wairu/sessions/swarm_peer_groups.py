"""Operator grants and native message admission across local swarm batches."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import member_ref, stable_worker_head

SENDER_LIMIT = 128
PENDING_LIMIT = 8
PEER_BROADCAST_VERSION = 1


def bind_peer_broadcast(db):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_broadcasts (
        invocation TEXT PRIMARY KEY, digest TEXT NOT NULL, receipt TEXT NOT NULL
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_broadcast_links (
        message INTEGER PRIMARY KEY REFERENCES swarm_messages(seq),
        broadcast_id TEXT NOT NULL REFERENCES swarm_peer_broadcasts(invocation)
    )""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_peer_broadcast BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(
          SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
          AND json_extract(e.body,'$.peer_broadcast')=1
          AND json_extract(e.body,'$.peer_broadcast') IS NOT json_extract(NEW.body,'$.peer_broadcast'))
        BEGIN SELECT RAISE(ABORT,'This batch requires its original peer broadcast catalog'); END""")


def _initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_groups (
        id TEXT PRIMARY KEY, workspace TEXT NOT NULL, parent TEXT NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0)""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_links (
        group_id TEXT NOT NULL REFERENCES swarm_peer_groups(id),
        sender TEXT NOT NULL, recipient TEXT NOT NULL,
        PRIMARY KEY(group_id,sender,recipient))""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_cross_peer_messages (
        message INTEGER PRIMARY KEY REFERENCES swarm_messages(seq),
        group_id TEXT NOT NULL REFERENCES swarm_peer_groups(id),
        invocation TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
        sender_worker TEXT NOT NULL, sender_batch TEXT NOT NULL REFERENCES streams(id),
        sender_member INTEGER NOT NULL, sender_generation INTEGER NOT NULL,
        recipient_worker TEXT NOT NULL)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_cross_peer_sender ON swarm_cross_peer_messages
                  (sender_batch,sender_generation,sender_member)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_peer_group BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(
          SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
          AND json_type(e.body,'$.peer_group')='text'
          AND json_extract(e.body,'$.peer_group') IS NOT json_extract(NEW.body,'$.peer_group'))
        BEGIN SELECT RAISE(ABORT,'This batch requires its original peer group'); END""")


def has_cross_peer_messages(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_cross_peer_messages'"
    ).fetchone() is not None


def has_peer_broadcast_links(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='swarm_peer_broadcast_links'"
    ).fetchone() is not None


def _group(db, workspace, parent, group, *, active=False):
    group = UUID(group).hex
    if not has_cross_peer_messages(db):
        raise ValueError("Unknown peer group in this parent session and workspace")
    row = db.execute(
        "SELECT * FROM swarm_peer_groups WHERE id=? AND workspace=? AND parent=?",
        (group, workspace, parent),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown peer group in this parent session and workspace")
    if active and row["revoked"]:
        raise ValueError("Peer group has been revoked")
    return row


def create_peer_group(journal, workspace, parent):
    if not parent.strip():
        raise ValueError("A peer group requires its original parent session")
    with journal.transaction(write=True) as db:
        return _insert_group(db, workspace, parent)


def _insert_group(db, workspace, parent):
    group = uuid4().hex
    _initialize(db)
    db.execute("INSERT INTO swarm_peer_groups (id,workspace,parent) VALUES(?,?,?)",
               (group, workspace, parent))
    return group


def read_peer_group(journal, workspace, parent, group):
    from wairu.sessions.swarm_peer_wakes import group_wake_grants

    with journal.transaction() as db:
        db.execute("BEGIN")
        row = _group(db, workspace, parent, group)
        links = db.execute(
            "SELECT sender,recipient FROM swarm_peer_links WHERE group_id=? ORDER BY sender,recipient",
            (row["id"],),
        )
        return {**dict(row), "revoked": bool(row["revoked"]), "links": [dict(link) for link in links],
                "sender_limit": SENDER_LIMIT, "pending_limit": PENDING_LIMIT,
                "wake_grants": group_wake_grants(db, row["id"])}


def bind_peer_group(db, workspace, parent, group, *, active=True):
    if UUID(group).hex != group:
        raise ValueError("Use the peer group ID from Wairu")
    _group(db, workspace, parent, group, active=active)


def peer_group_active(journal, workspace, parent, group):
    with journal.transaction() as db:
        return not _group(db, workspace, parent, group)["revoked"]


def revoke_peer_group(journal, workspace, parent, group):
    from wairu.sessions.swarm_peer_wakes import block_revoked_group_wakes

    with journal.transaction(write=True) as db:
        row = _group(db, workspace, parent, group)
        db.execute("UPDATE swarm_peer_groups SET revoked=1 WHERE id=?", (row["id"],))
        block_revoked_group_wakes(db, row["id"])
    return {"group_id": row["id"], "revoked": True}


def peer_tree(db, batch, group):
    row = db.execute(
        """SELECT coalesce(json_extract(body,'$.parent_effect.root_batch'),
                           json_extract(body,'$.wake_ancestry.root_batch'), stream)
           FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'
           AND (json_extract(body,'$.nested_peer_group')=? OR json_extract(body,'$.wake_ancestry.native_group')=?)""",
        (batch, group, group),
    ).fetchone()
    return row[0] if row else None


def require_link_scope(db, group, sender_batch, recipient_batch, *, anchor=None):
    root = peer_tree(db, sender_batch, group)
    if root != peer_tree(db, recipient_batch, group) or (
        anchor is not None and root != peer_tree(db, anchor, group)
    ):
        raise ValueError("Peer links in a review tree require the same approved root batch")


def _enrolled_head(db, workspace, parent, group, worker):
    from wairu.sessions.swarm_inbox import _scope

    head = stable_worker_head(db, workspace, parent, worker)
    batch, member = member_ref(head)
    admission = _scope(db, workspace, parent, batch)
    if admission.get("peer_group") != group:
        raise ValueError("Worker's current batch has not joined this peer group")
    origin, _ = member_ref(worker)
    if origin != batch and peer_tree(db, origin, group) != peer_tree(db, batch, group):
        raise ValueError("Peer membership cannot move into or out of an approved review tree")
    return batch, member, admission


def link_peer_workers(journal, workspace, parent, group, sender, recipient):
    if sender == recipient:
        raise ValueError("Choose two distinct stable workers")
    with journal.transaction(write=True) as db:
        group = _group(db, workspace, parent, group, active=True)["id"]
        sender_batch, _, _ = _enrolled_head(db, workspace, parent, group, sender)
        recipient_batch, _, _ = _enrolled_head(db, workspace, parent, group, recipient)
        require_link_scope(db, group, sender_batch, recipient_batch)
        return _insert_link(db, group, sender, recipient)


def _insert_link(db, group, sender, recipient):
    db.execute("INSERT OR IGNORE INTO swarm_peer_links VALUES(?,?,?)", (group, sender, recipient))
    return {"group_id": group, "sender": sender, "recipient": recipient}


def _live(db, journal, batch, member, generation, admission):
    from wairu.sessions.swarm_inbox import _active
    from wairu.sessions.swarm_nested import require_nested_message_target

    _active(db, batch, member, generation, admission)
    if not db.execute(
        "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (batch, f"{generation}:start-{member}"),
    ).fetchone():
        raise ValueError("Peer worker has not started")
    require_nested_message_target(db, journal, batch)


def _sender_head(db, source, group, worker):
    batch, member, admission = _enrolled_head(db, source.workspace, source.parent, group, worker)
    if (batch, member, admission["generation"]) != (source.batch, source.member, source.generation):
        raise ValueError("The native sender no longer owns this worker address")
    _live(db, source.journal, batch, member, source.generation, admission)


def discover_peer_workers(source, group, worker, *, guarded=None):
    with source.journal.transaction() as db:
        db.execute("BEGIN")
        if guarded:
            guarded.require_spend(db)
            if guarded.generation != source.generation:
                raise ValueError("Discover peers in the current generation")
        _group(db, source.workspace, source.parent, group, active=True)
        _sender_head(db, source, group, worker)
        recipients = []
        for row in db.execute(
            "SELECT recipient FROM swarm_peer_links WHERE group_id=? AND sender=? ORDER BY recipient",
            (group, worker),
        ):
            recipient = row["recipient"]
            try:
                batch, member, admission = _enrolled_head(
                    db, source.workspace, source.parent, group, recipient,
                )
                generation = admission["generation"]
                if batch == source.batch:
                    continue
                require_link_scope(db, group, source.batch, batch)
                _live(db, source.journal, batch, member, generation, admission)
            except ValueError:
                continue
            recipients.append({"worker_id": recipient, "target": f"{batch}/{member}", "generation": generation})
        return {"group_id": group, "recipients": recipients}


def _invocation(source, group, worker, request_id, wire_id, guarded):
    return contract_digest({
        "group": group, "worker": worker, "batch": source.batch, "member": source.member,
        "generation": guarded.generation if guarded else source.generation, "request": request_id, "call": wire_id,
    })


def _require_live_sender(db, source, group, worker, enabled):
    _group(db, source.workspace, source.parent, group, active=True)
    if not enabled():
        raise ValueError("Peer group is inactive in this coordinator")
    _sender_head(db, source, group, worker)


def _require_link(db, group, sender, recipient):
    if not db.execute(
        "SELECT 1 FROM swarm_peer_links WHERE group_id=? AND sender=? AND recipient=?", (group, sender, recipient),
    ).fetchone():
        raise ValueError("Peer recipient is outside the directed grant")


def _queue_cross_peer(db, source, group, worker, arguments, identity, digest, text):
    recipient, target, generation = (arguments[key] for key in ("worker", "target", "generation"))
    _require_link(db, group, worker, recipient)
    batch, member, admission = _enrolled_head(db, source.workspace, source.parent, group, recipient)
    if batch == source.batch:
        raise ValueError("Cross-batch delivery requires a worker in another batch")
    if (f"{batch}/{member}", admission["generation"]) != (target, generation):
        raise JournalConflict(f"Stale peer target. Current target {batch}/{member} generation {admission['generation']}")
    require_link_scope(db, group, source.batch, batch)
    _live(db, source.journal, batch, member, generation, admission)
    sent = db.execute(
        """SELECT COUNT(*) FROM swarm_cross_peer_messages
           WHERE sender_batch=? AND sender_generation=? AND sender_member=?""",
        (source.batch, source.generation, source.member),
    ).fetchone()[0]
    pending = db.execute(
        """SELECT COUNT(*) FROM swarm_cross_peer_messages p JOIN swarm_messages m ON m.seq=p.message
           WHERE m.batch=? AND m.member=? AND m.origin=?
           AND NOT EXISTS(SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq AND d.delivered=1)""",
        (batch, member, generation),
    ).fetchone()[0]
    if sent >= SENDER_LIMIT or pending >= PENDING_LIMIT:
        raise ValueError("Cross-batch peer quota reached")
    seq = db.execute(
        "INSERT INTO swarm_messages(batch,member,origin,message_id,text) VALUES(?,?,?,?,?)",
        (batch, member, generation, f"cross-peer:{identity}", text),
    ).lastrowid
    db.execute(
        "INSERT INTO swarm_cross_peer_messages VALUES(?,?,?,?,?,?,?,?,?)",
        (seq, group, identity, digest, worker, source.batch, source.member, source.generation, recipient),
    )
    return {"batch": batch, "member": member, "origin": generation, "seq": seq}


def _sender(source, worker, guarded):
    return {"worker_id": worker, "batch_id": source.batch, "member": source.member,
            "generation": guarded.generation if guarded else source.generation}


def _acceptance(row, recipient, identity):
    batch, member = row["batch"], row["member"]
    return {
        "batch_id": batch, "member": member, "generation": row["origin"], "sequence": row["seq"],
        "message_id": f"cross-peer:{identity}", "worker_id": recipient, "target": f"{batch}/{member}",
    }


def admit_cross_peer(source, group, worker, request_id, wire_id, arguments, enabled, *, guarded=None):
    recipient, text = arguments["worker"], arguments["text"]
    identity = _invocation(source, group, worker, request_id, wire_id, guarded)
    digest = contract_digest(arguments)
    with source.journal.transaction(write=True) as db:
        if guarded:
            guarded.require_spend(db)
        else:
            _require_live_sender(db, source, group, worker, enabled)
            _require_link(db, group, worker, recipient)
        prior = db.execute(
            """SELECT p.digest,m.seq,m.batch,m.member,m.origin FROM swarm_cross_peer_messages p
               JOIN swarm_messages m ON m.seq=p.message WHERE p.invocation=?""",
            (identity,),
        ).fetchone()
        if prior:
            if prior["digest"] != digest:
                raise JournalConflict("Conflicting replay of a cross-batch peer invocation")
            row = prior
        else:
            if guarded:
                if guarded.generation != source.generation:
                    raise ValueError("The cross-batch send belongs to an earlier generation")
                _require_live_sender(db, source, group, worker, enabled)
            row = _queue_cross_peer(db, source, group, worker, arguments, identity, digest, text)
    return {**_acceptance(row, recipient, identity), "sender": _sender(source, worker, guarded)}


def _broadcast_recipients(arguments):
    from wairu.sessions.swarm_inbox import validate_message_text

    if set(arguments) != {"recipients", "text"}:
        raise ValueError("Specify recipients from peer discovery and one observation")
    recipients = arguments["recipients"]
    if not isinstance(recipients, list) or not 1 <= len(recipients) <= SENDER_LIMIT:
        raise ValueError(f"Choose between 1 and {SENDER_LIMIT} distinct peer recipients")
    workers = set()
    for item in recipients:
        if not isinstance(item, dict) or set(item) != {"worker_id", "target", "generation"}:
            raise ValueError("Use each peer's worker_id, target and generation from discovery")
        if type(item["generation"]) is not int or item["generation"] < 1:
            raise ValueError("Peer generation must be a positive integer")
        member_ref(item["worker_id"])
        member_ref(item["target"])
        if item["worker_id"] in workers:
            raise ValueError("Each broadcast recipient must be distinct")
        workers.add(item["worker_id"])
    validate_message_text(arguments["text"])
    return recipients


def admit_peer_broadcast(source, group, worker, request_id, wire_id, arguments, enabled, *, guarded=None):
    from wairu.sessions.swarm_inbox import _scope

    recipients = _broadcast_recipients(arguments)
    identity = _invocation(source, group, worker, request_id, wire_id, guarded)
    digest = contract_digest(arguments)
    with source.journal.transaction(write=True) as db:
        admission = _scope(db, source.workspace, source.parent, source.batch)
        if admission.get("peer_broadcast") != PEER_BROADCAST_VERSION or admission.get("peer_group") != group:
            raise ValueError("This batch did not admit the peer broadcast tool")
        if guarded:
            guarded.require_spend(db)
        else:
            _require_live_sender(db, source, group, worker, enabled)
        saved = db.execute("SELECT digest,receipt FROM swarm_peer_broadcasts WHERE invocation=?", (identity,)).fetchone()
        if saved:
            if saved["digest"] != digest:
                raise JournalConflict("Conflicting replay of a peer broadcast")
            return json.loads(saved["receipt"])
        if guarded:
            if guarded.generation != source.generation:
                raise ValueError("The peer broadcast belongs to an earlier generation")
            _require_live_sender(db, source, group, worker, enabled)
        results = []
        for target in recipients:
            recipient = target["worker_id"]
            child = contract_digest({"broadcast": identity, "worker": recipient})
            try:
                accepted = _queue_cross_peer(db, source, group, worker, {**target, "worker": recipient},
                                             child, digest, arguments["text"])
            except ValueError as exc:
                results.append({"worker_id": recipient, "target": target["target"], "generation": target["generation"],
                                "state": "skipped", "reason": str(exc)})
            else:
                results.append({**_acceptance(accepted, recipient, child), "state": "queued"})
        receipt = {"broadcast_id": identity, "sender": _sender(source, worker, guarded), "recipients": results}
        db.execute("INSERT INTO swarm_peer_broadcasts VALUES(?,?,?)", (identity, digest, json.dumps(receipt)))
        db.executemany("INSERT INTO swarm_peer_broadcast_links VALUES(?,?)",
                       [(row["sequence"], identity) for row in results if row["state"] == "queued"])
        return receipt
