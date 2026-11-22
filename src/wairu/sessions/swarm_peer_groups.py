"""Operator grants and native message admission across local swarm batches."""

from __future__ import annotations

from uuid import UUID, uuid4

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import member_ref, stable_worker_head

SENDER_LIMIT = 128
PENDING_LIMIT = 8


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


def bind_peer_group(db, workspace, parent, group):
    if UUID(group).hex != group:
        raise ValueError("Use the peer group ID from Wairu")
    _group(db, workspace, parent, group, active=True)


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


def _enrolled_head(db, workspace, parent, group, worker):
    from wairu.sessions.swarm_inbox import _scope

    head = stable_worker_head(db, workspace, parent, worker)
    batch, member = member_ref(head)
    admission = _scope(db, workspace, parent, batch)
    if admission.get("peer_group") != group:
        raise ValueError("Worker's current batch has not joined this peer group")
    return batch, member, admission


def link_peer_workers(journal, workspace, parent, group, sender, recipient):
    if sender == recipient:
        raise ValueError("Choose two distinct stable workers")
    with journal.transaction(write=True) as db:
        group = _group(db, workspace, parent, group, active=True)["id"]
        for worker in (sender, recipient):
            _enrolled_head(db, workspace, parent, group, worker)
        return _insert_link(db, group, sender, recipient)


def _insert_link(db, group, sender, recipient):
    db.execute("INSERT OR IGNORE INTO swarm_peer_links VALUES(?,?,?)", (group, sender, recipient))
    return {"group_id": group, "sender": sender, "recipient": recipient}


def _live(db, batch, member, generation, admission):
    from wairu.sessions.swarm_inbox import _active

    _active(db, batch, member, generation, admission)
    if not db.execute(
        "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (batch, f"{generation}:start-{member}"),
    ).fetchone():
        raise ValueError("Peer worker has not started")


def _sender_head(db, source, group, worker):
    batch, member, admission = _enrolled_head(db, source.workspace, source.parent, group, worker)
    if (batch, member, admission["generation"]) != (source.batch, source.member, source.generation):
        raise ValueError("The native sender no longer owns this worker address")
    _live(db, batch, member, source.generation, admission)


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
                _live(db, batch, member, generation, admission)
            except ValueError:
                continue
            recipients.append({"worker_id": recipient, "target": f"{batch}/{member}", "generation": generation})
        return {"group_id": group, "recipients": recipients}


def admit_cross_peer(source, group, worker, request_id, wire_id, arguments, enabled, *, guarded=None):
    recipient, target, generation, text = (
        arguments[key] for key in ("worker", "target", "generation", "text")
    )
    identity = contract_digest({
        "group": group, "worker": worker, "batch": source.batch, "member": source.member,
        "generation": guarded.generation if guarded else source.generation, "request": request_id, "call": wire_id,
    })
    digest = contract_digest(arguments)
    message_id = f"cross-peer:{identity}"

    def require_live_grant(db):
        _group(db, source.workspace, source.parent, group, active=True)
        if not enabled():
            raise ValueError("Peer group is inactive in this coordinator")
        _sender_head(db, source, group, worker)
        if not db.execute(
            "SELECT 1 FROM swarm_peer_links WHERE group_id=? AND sender=? AND recipient=?",
            (group, worker, recipient),
        ).fetchone():
            raise ValueError("Peer recipient is outside the directed grant")

    with source.journal.transaction(write=True) as db:
        if guarded:
            guarded.require_spend(db)
        else:
            require_live_grant(db)
        prior = db.execute(
            """SELECT p.digest,m.seq,m.batch,m.member,m.origin FROM swarm_cross_peer_messages p
               JOIN swarm_messages m ON m.seq=p.message WHERE p.invocation=?""",
            (identity,),
        ).fetchone()
        if prior:
            if prior["digest"] != digest:
                raise JournalConflict("Conflicting replay of a cross-batch peer invocation")
            seq, batch, member, generation = (prior[k] for k in ("seq", "batch", "member", "origin"))
        else:
            if guarded:
                if guarded.generation != source.generation:
                    raise ValueError("The cross-batch send belongs to an earlier generation")
                require_live_grant(db)
            batch, member, admission = _enrolled_head(db, source.workspace, source.parent, group, recipient)
            if batch == source.batch:
                raise ValueError("Cross-batch delivery requires a worker in another batch")
            if (f"{batch}/{member}", admission["generation"]) != (target, generation):
                raise JournalConflict(
                    f"Stale peer target. Current target {batch}/{member} generation {admission['generation']}"
                )
            _live(db, batch, member, generation, admission)
            sent = db.execute(
                """SELECT COUNT(*) FROM swarm_cross_peer_messages
                   WHERE sender_batch=? AND sender_generation=? AND sender_member=?""",
                (source.batch, source.generation, source.member),
            ).fetchone()[0]
            pending = db.execute(
                """SELECT COUNT(*) FROM swarm_cross_peer_messages p
                   JOIN swarm_messages m ON m.seq=p.message
                   WHERE m.batch=? AND m.member=? AND m.origin=?
                   AND NOT EXISTS(SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq AND d.delivered=1)""",
                (batch, member, generation),
            ).fetchone()[0]
            if sent >= SENDER_LIMIT or pending >= PENDING_LIMIT:
                raise ValueError("Cross-batch peer quota reached")
            seq = db.execute(
                "INSERT INTO swarm_messages(batch,member,origin,message_id,text) VALUES(?,?,?,?,?)",
                (batch, member, generation, message_id, text),
            ).lastrowid
            db.execute(
                "INSERT INTO swarm_cross_peer_messages VALUES(?,?,?,?,?,?,?,?,?)",
                (seq, group, identity, digest, worker, source.batch, source.member, source.generation, recipient),
            )
    return {
        "batch_id": batch, "member": member, "generation": generation, "sequence": seq,
        "message_id": message_id, "worker_id": recipient, "target": f"{batch}/{member}",
        "sender": {"worker_id": worker, "batch_id": source.batch,
                   "member": source.member, "generation": guarded.generation if guarded else source.generation},
    }
