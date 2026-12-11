"""Publish operator instructions and read operator and peer broadcast receipts."""

import json
from uuid import uuid4

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_inbox import (
    _operator_target,
    _scope,
    _store_operator_message,
    validate_message_id,
    validate_message_text,
    withdrawal_generation,
)
from wairu.sessions.swarm_peer_groups import has_peer_broadcast_links


def _receipt(db, batch, broadcast_id):
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_broadcasts' AND type='table'").fetchone():
        return db.execute("SELECT digest,receipt FROM swarm_broadcasts WHERE batch=? AND id=?", (batch, broadcast_id)).fetchone()
    return None


def _peer_receipt(db, batch, broadcast_id):
    if not has_peer_broadcast_links(db):
        return None
    row = db.execute(
        "SELECT receipt FROM swarm_peer_broadcasts WHERE invocation=? AND json_extract(receipt,'$.sender.batch_id')=?",
        (broadcast_id, batch),
    ).fetchone()
    if row:
        receipt = json.loads(row["receipt"])
        return {**receipt, "batch_id": batch, "generation": receipt["sender"]["generation"]}
    return None


def broadcast_message(journal, workspace, parent, batch, generation, broadcast_id, text):
    validate_message_id(broadcast_id)
    validate_message_text(text)
    if type(generation) is not int or generation < 1:
        raise ValueError("Generation must be a positive integer")
    digest = contract_digest({"generation": generation, "text": text})
    with journal.transaction(write=True) as db:
        admission = _scope(db, workspace, parent, batch)
        if saved := _receipt(db, batch, broadcast_id):
            if saved["digest"] != digest:
                raise JournalConflict("Broadcast ID already used for a different instruction or generation")
            return json.loads(saved["receipt"])
        if admission["generation"] != generation:
            raise ValueError(f"Stale generation. This swarm is on generation {admission['generation']}")
        members = admission["ordinals"] if "ordinals" in admission else range(1, len(admission["items"]) + 1)
        recipients = []
        for member in sorted(members):
            message_id = uuid4().hex
            try:
                sequence = _store_operator_message(db, journal, batch, member, generation, message_id, text, admission)
            except ValueError as exc:
                recipients.append({"member": member, "state": "skipped", "reason": str(exc)})
            else:
                recipients.append({"member": member, "state": "queued", "message_id": message_id, "sequence": sequence})
        receipt = {"batch_id": batch, "generation": generation, "broadcast_id": broadcast_id, "recipients": recipients}
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_broadcasts (
            batch TEXT NOT NULL REFERENCES streams(id), id TEXT NOT NULL,
            digest TEXT NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(batch,id)
        ) WITHOUT ROWID""")
        db.execute("INSERT INTO swarm_broadcasts VALUES(?,?,?,?)", (batch, broadcast_id, digest, json.dumps(receipt)))
        return receipt


def read_broadcast(journal, workspace, parent, batch, broadcast_id):
    validate_message_id(broadcast_id)
    with journal.transaction() as db:
        db.execute("BEGIN")
        admission = _scope(db, workspace, parent, batch)
        saved = _receipt(db, batch, broadcast_id)
        receipt = json.loads(saved["receipt"]) if saved else _peer_receipt(db, batch, broadcast_id)
        if receipt is None:
            raise ValueError("Unknown broadcast in this swarm")
        for recipient in receipt["recipients"]:
            if recipient["state"] == "skipped":
                continue
            attempt = db.execute("""SELECT generation, json_extract(checkpoint,'$.budget_denied') AS denied,
                max(CASE WHEN delivered=1 THEN generation END) OVER () AS delivered_generation
                FROM swarm_deliveries WHERE message=? ORDER BY generation DESC LIMIT 1""",
                (recipient["sequence"],),
            ).fetchone()
            if attempt:
                recipient["attempt_generation"] = attempt["generation"]
                if (generation := attempt["delivered_generation"]) is not None:
                    recipient.update(state="delivered", delivered_generation=generation)
                else:
                    recipient["state"] = "budget_denied" if attempt["denied"] else "unconfirmed"
            elif (generation := withdrawal_generation(db, recipient["sequence"])) is not None:
                recipient.update(state="withdrawn", withdrawn_generation=generation)
            else:
                try:
                    target = recipient.get("batch_id", batch)
                    generation = recipient.get("generation", receipt["generation"])
                    target_admission = admission if target == batch else _scope(db, workspace, parent, target)
                    _operator_target(db, journal, target, recipient["member"], generation, target_admission)
                except ValueError:
                    recipient["state"] = "parked"
        return receipt


def format_broadcast(receipt):
    counts = {}
    for recipient in receipt["recipients"]:
        state = recipient["state"].replace("_", " ")
        counts[state] = counts.get(state, 0) + 1
    states = ", ".join(f"{count} {state}" for state, count in counts.items())
    return f"Broadcast {receipt['broadcast_id']} · {states or 'no recipients'}"
