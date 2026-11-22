"""Durable instructions and activation admission for settled reviewers."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_digest
from wairu.sessions.swarm_continuations import member_ref, stable_worker_head


def has_wakes(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_wakes'"
    ).fetchone() is not None


def _initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_wakes (
        sequence INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
        workspace TEXT NOT NULL, parent TEXT NOT NULL, worker TEXT NOT NULL,
        client_id TEXT NOT NULL, source TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL,
        generation INTEGER NOT NULL, seal TEXT NOT NULL, text TEXT NOT NULL,
        destination TEXT REFERENCES streams(id), message INTEGER UNIQUE REFERENCES swarm_messages(seq),
        detail TEXT, UNIQUE(workspace,parent,worker,client_id))""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_wake_head
        ON swarm_wakes(workspace,parent,source,member,generation,sequence)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_wake_destination ON swarm_wakes(destination,sequence)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_wake_protocol BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(
          SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
          AND json_type(e.body,'$.wake_request')='text'
          AND json_extract(e.body,'$.wake_request') IS NOT json_extract(NEW.body,'$.wake_request'))
        BEGIN SELECT RAISE(ABORT,'This batch requires its original wake admission'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_wake_source_transport BEFORE INSERT ON events
        WHEN NEW.kind='batch.opened' AND EXISTS(
          SELECT 1 FROM swarm_wakes w JOIN events e ON e.stream=w.source AND e.kind='batch.opened'
          WHERE w.destination=NEW.stream
          AND json_extract(e.body,'$.worker_transport') IS NOT json_extract(NEW.body,'$.worker_transport'))
        BEGIN SELECT RAISE(ABORT,'Wake requires the original worker transport'); END""")
    _guard_wake_compaction(db)


def _guard_wake_compaction(db):
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_wake_source_compaction BEFORE INSERT ON events
        WHEN NEW.kind='batch.opened' AND EXISTS(
          SELECT 1 FROM swarm_wakes w JOIN events e ON e.stream=w.source AND e.kind='batch.opened'
          WHERE w.destination=NEW.stream
          AND json_extract(e.body,'$.worker_compaction_binding')
              IS NOT json_extract(NEW.body,'$.worker_compaction_binding'))
        BEGIN SELECT RAISE(ABORT,'Wake requires the original worker compaction'); END""")


def _member_admission(db, batch, member):
    return db.execute(
        """SELECT body FROM events WHERE stream=? AND
           (kind='batch.opened' OR (kind='batch.resumed' AND EXISTS
             (SELECT 1 FROM json_each(events.body,'$.ordinals') WHERE value=?)))
           ORDER BY seq DESC LIMIT 1""",
        (batch, member),
    ).fetchone()


def _settled(db, workspace, parent, worker):
    head = stable_worker_head(db, workspace, parent, worker)
    batch, member = member_ref(head)
    selected = _member_admission(db, batch, member)
    generation = json.loads(selected["body"])["generation"]
    row = db.execute(
        "SELECT body,digest FROM events WHERE stream=? AND kind='member.result' AND command=?",
        (batch, f"{generation}:result-{member}"),
    ).fetchone()
    result = json.loads(row["body"])["result"] if row else {}
    service = result.get("last_service") or {}
    transcript = result.get("transcript")
    if (
        not result.get("ok") or result.get("cancelled") or not isinstance(transcript, dict)
        or not all(transcript.get(key) for key in ("session_id", "digest", "messages", "instruction_digest"))
        or not all(service.get(key) for key in ("configured_instance", "provider", "model"))
    ):
        raise ValueError("Wake requires a completed worker with sealed history and a confirmed route")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_member_stops'"
    ).fetchone() and db.execute(
        "SELECT 1 FROM swarm_member_stops WHERE batch=? AND member=? AND generation<=?",
        (batch, member, generation),
    ).fetchone():
        raise ValueError("Stopped workers require separate operator recovery")
    return batch, member, generation, row["digest"]


def wake_address(db, workspace, parent, worker):
    try:
        _, _, generation, _ = _settled(db, workspace, parent, worker)
    except ValueError as exc:
        return {"can_wake": False, "wake_reason": str(exc)}
    return {"can_wake": True, "wake_generation": generation}


def _receipt(row):
    return {
        "id": row["id"], "worker_id": row["worker"], "sequence": row["sequence"],
        "message_id": row["client_id"],
        "source": f"{row['source']}/{row['member']}", "source_generation": row["generation"],
        "state": ("admitted" if row["destination"] else "blocked" if row["detail"] else "queued"),
        "destination": row["destination"], "message_sequence": row["message"], "detail": row["detail"],
    }


def validate_wake_address(worker, target, generation, text):
    from wairu.sessions.swarm_inbox import validate_message_text

    member_ref(worker)
    member_ref(target)
    validate_message_text(text)
    if type(generation) is not int or generation < 1:
        raise ValueError("Wake generation must be a positive integer")


def _observed_head(db, workspace, parent, worker, target, generation):
    head = stable_worker_head(db, workspace, parent, worker)
    if target != head:
        raise JournalConflict(f"Stale wake address. Current target {head}")
    observed = _settled(db, workspace, parent, worker)
    if observed[2] != generation:
        raise JournalConflict(f"Stale wake generation. Current generation {observed[2]}")
    return observed


def _queue(db, workspace, parent, worker, client_id, observed, text):
    sequence = db.execute(
        """INSERT INTO swarm_wakes (id,workspace,parent,worker,client_id,source,member,generation,seal,text)
           VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (uuid4().hex, workspace, parent, worker, client_id, *observed, text),
    ).lastrowid
    return db.execute("SELECT * FROM swarm_wakes WHERE sequence=?", (sequence,)).fetchone()


def request_wake(journal, workspace, parent, worker, target, generation, message_id, text):
    from wairu.sessions.swarm_inbox import enable_inbox, validate_message_id

    validate_wake_address(worker, target, generation, text)
    validate_message_id(message_id)
    with journal.transaction(write=True) as db:
        enable_inbox(db)
        _initialize(db)
        prior = db.execute(
            """SELECT * FROM swarm_wakes WHERE workspace=? AND parent=? AND worker=? AND client_id=?""",
            (workspace, parent, worker, message_id),
        ).fetchone()
        if prior:
            if (f"{prior['source']}/{prior['member']}", prior["generation"], prior["text"]) != (
                target, generation, text,
            ):
                raise JournalConflict("Message ID already used for a different wake")
            return _receipt(prior)

        observed = _observed_head(db, workspace, parent, worker, target, generation)
        return _receipt(_queue(db, workspace, parent, worker, message_id, observed, text))


def _find(db, workspace, parent, request):
    if not has_wakes(db):
        raise ValueError("Unknown wake request in this parent session and workspace")
    row = db.execute(
        "SELECT * FROM swarm_wakes WHERE workspace=? AND parent=? AND id=?",
        (workspace, parent, UUID(request).hex),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown wake request in this parent session and workspace")
    return row


def read_wake(journal, workspace, parent, request):
    from wairu.sessions.swarm_peer_wakes import actor_receipt
    from wairu.sessions.swarm_receipts import read_swarm

    with journal.transaction() as db:
        record = _find(db, workspace, parent, request)
        receipt = {**_receipt(record), **actor_receipt(db, record["sequence"])}
        source = _source_manifest(db, record["source"])
        for field in ("worker_transport", "budget_id"):
            if field in source:
                receipt[field] = source[field]
    if receipt["destination"]:
        roster = read_swarm(journal, workspace, receipt["destination"])
        delivery = next(
            (m for m in roster["members"][0].get("messages", [])
             if m["sequence"] == receipt["message_sequence"]), None,
        )
        if delivery:
            receipt.update(delivery=delivery["state"], attempts=delivery["attempts"])
    return receipt


def list_wakes(journal, workspace, parent, *, pending=False, transport=None, budget=None):
    from wairu.sessions.swarm_peer_wakes import actor_receipt

    try:
        with journal.transaction() as db:
            if not has_wakes(db):
                return []
            if pending:
                query = """SELECT w.* FROM swarm_wakes w JOIN events e ON e.stream=w.source AND e.kind='batch.opened'
                           WHERE workspace=? AND parent=? AND destination IS NULL AND detail IS NULL
                           AND json_extract(e.body,'$.worker_transport') IS ?
                           AND json_extract(e.body,'$.budget_id') IS ? ORDER BY w.sequence LIMIT 1"""
                args = (workspace, parent, transport, budget)
            else:
                query = """SELECT * FROM swarm_wakes WHERE workspace=? AND parent=?
                           ORDER BY sequence DESC LIMIT 100"""
                args = (workspace, parent)
            return [{**_receipt(row), **actor_receipt(db, row["sequence"])}
                    for row in db.execute(query, args)]
    except (FileNotFoundError, UninitializedJournal):
        return []


def block_wake(journal, workspace, parent, request, detail):
    with journal.transaction(write=True) as db:
        row = _find(db, workspace, parent, request)
        db.execute(
            "UPDATE swarm_wakes SET detail=? WHERE id=? AND destination IS NULL", (detail, row["id"]),
        )


def _source_manifest(db, batch):
    row = db.execute("SELECT body FROM events WHERE stream=? AND kind='batch.opened'", (batch,)).fetchone()
    return json.loads(row["body"])


def wake_compaction(journal, workspace, parent, request):
    with journal.transaction() as db:
        row = _find(db, workspace, parent, request)
        return _source_manifest(db, row["source"]).get("worker_compaction")


def admit_wake(db, journal, workspace, parent, destination, request, source, budget, *, transport, compaction):
    from wairu.sessions.swarm_peer_wakes import (
        activation_cohort,
        record_native_delivery,
    )

    row = _find(db, workspace, parent, request)
    if row["destination"]:
        raise JournalConflict("This wake already has a continuation")
    observed = (row["source"], row["member"], row["generation"], row["seal"])
    if (
        (source["agent_id"], source["source_id"], source["generation"])
        != (row["worker"], f"{row['source']}/{row['member']}", row["generation"])
        or _settled(db, workspace, parent, row["worker"]) != observed
    ):
        raise JournalConflict("The original wake source changed")
    opened = _source_manifest(db, row["source"])
    if opened.get("worker_transport") != transport:
        raise ValueError("Wake this reviewer using its original worker transport")
    if opened.get("budget_id") != budget:
        raise ValueError("Wake this reviewer with its original spending budget")
    if opened.get("worker_compaction") != compaction:
        raise ValueError("Wake this reviewer using its original worker compaction")
    _guard_wake_compaction(db)
    pending = db.execute(
        """SELECT * FROM swarm_wakes WHERE workspace=? AND parent=? AND source=? AND member=?
           AND generation=? AND seal=? AND destination IS NULL ORDER BY sequence""",
        (workspace, parent, *observed),
    ).fetchall()
    for message, actor in activation_cohort(db, journal, pending, row["sequence"], budget):
        inbox_id = "wake:" + contract_digest({"id": message["id"]})
        inbox = db.execute(
            "INSERT INTO swarm_messages(batch,member,origin,message_id,text) VALUES(?,1,1,?,?)",
            (destination, inbox_id, message["text"]),
        ).lastrowid
        if actor is not None:
            record_native_delivery(db, inbox, message, actor)
        db.execute(
            "UPDATE swarm_wakes SET destination=?,message=?,detail=NULL WHERE sequence=?",
            (destination, inbox, message["sequence"]),
        )
