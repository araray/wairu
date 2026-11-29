"""Stable operator addresses for live workers that continue across batches."""

from __future__ import annotations

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import member_ref, stable_worker_head
from wairu.sessions.swarm_inbox import (
    _operator_target,
    _scope,
    _store_operator_message,
    has_addressed_messages,
    message_delivery_summary,
    validate_message_id,
    validate_message_text,
)

WORKER_MESSAGE_HISTORY = "swarm.steer.history"
WORKER_MESSAGE_HISTORY_SCHEMA = "wairu.swarm.steer.history.v1"
WORKER_MESSAGE_PAGE_SIZE = 12


def _address(db, workspace, parent, worker):
    head = stable_worker_head(db, workspace, parent, worker)
    batch, member = member_ref(head)
    admission = _scope(db, workspace, parent, batch, require_steering=False)
    return {
        "worker_id": worker, "target": head, "batch_id": batch, "member": member,
        "generation": admission["generation"], "parent": parent, "workspace": workspace,
    }, admission


def inspect_worker_address(journal, workspace, parent, worker):
    from wairu.sessions.swarm_wake import wake_address

    with journal.transaction() as db:
        db.execute("BEGIN")
        address, admission = _address(db, workspace, parent, worker)
        reason = None
        if admission.get("steering") != 1:
            reason = "This swarm generation does not support steering"
        else:
            try:
                _operator_target(db, journal, address["batch_id"], address["member"], address["generation"], admission)
            except ValueError as exc:
                reason = str(exc)
        return {
            **address, "accepts_messages": reason is None,
            **({"reason": reason, **wake_address(db, workspace, parent, worker)} if reason else {"can_wake": False}),
        }


def _find_message(db, workspace, parent, worker, message_id):
    if not has_addressed_messages(db):
        return None
    return db.execute(
        """SELECT a.digest,m.batch,m.member,m.origin,m.seq,m.text
           FROM swarm_addressed_messages a JOIN swarm_messages m ON m.seq=a.message
           WHERE a.workspace=? AND a.parent=? AND a.worker=? AND a.client_id=?""",
        (workspace, parent, worker, message_id),
    ).fetchone()


def _receipt(worker, message_id, row):
    return {
        "worker_id": worker, "target": f"{row['batch']}/{row['member']}",
        "batch_id": row["batch"], "member": row["member"], "generation": row["origin"],
        "message_id": message_id, "sequence": row["seq"],
    }


def submit_worker_message(journal, workspace, parent, worker, target, generation, message_id, text):
    member_ref(worker)
    member_ref(target)
    validate_message_id(message_id)
    validate_message_text(text)
    if type(generation) is not int or generation < 1:
        raise ValueError("Generation must be a positive integer")

    identity = {"workspace": workspace, "parent": parent, "worker": worker, "message_id": message_id}
    digest = contract_digest({**identity, "generation": generation, "target": target, "text": text})
    with journal.transaction(write=True) as db:
        if prior := _find_message(db, workspace, parent, worker, message_id):
            if prior["digest"] != digest:
                raise JournalConflict("Message ID already used for a different addressed submission")
            return _receipt(worker, message_id, prior)

        address, admission = _address(db, workspace, parent, worker)
        if (address["target"], address["generation"]) != (target, generation):
            raise JournalConflict(
                f"Stale worker address. Current target {address['target']} generation {address['generation']}"
            )
        if admission.get("steering") != 1:
            raise ValueError("This swarm generation does not support steering")
        batch, member = address["batch_id"], address["member"]
        sequence = _store_operator_message(
            db, journal, batch, member, generation, "worker:" + contract_digest(identity), text, admission,
        )
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_addressed_messages (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, worker TEXT NOT NULL,
            client_id TEXT NOT NULL, digest TEXT NOT NULL,
            message INTEGER NOT NULL UNIQUE REFERENCES swarm_messages(seq),
            PRIMARY KEY(workspace,parent,worker,client_id)
        )""")
        db.execute("""CREATE INDEX IF NOT EXISTS swarm_addressed_worker_page
                      ON swarm_addressed_messages(workspace,parent,worker,message DESC)""")
        db.execute(
            "INSERT INTO swarm_addressed_messages VALUES (?,?,?,?,?,?)",
            (workspace, parent, worker, message_id, digest, sequence),
        )
        return _receipt(worker, message_id, {"batch": batch, "member": member, "origin": generation, "seq": sequence})


def read_worker_message(journal, workspace, parent, worker, message_id):
    from wairu.sessions.swarm_receipts import read_swarm

    member_ref(worker)
    validate_message_id(message_id)
    with journal.transaction() as db:
        row = _find_message(db, workspace, parent, worker, message_id)
        if row is None:
            raise ValueError("Unknown addressed message in this parent session and workspace")
    receipt = _receipt(worker, message_id, row)
    roster = read_swarm(journal, workspace, receipt["batch_id"])
    member = roster["members"][receipt["member"] - 1]
    delivery = next(
        (m for m in member.get("messages", []) if m["sequence"] == receipt["sequence"]), None,
    )
    if delivery is None:
        raise ValueError("Addressed message delivery receipt is unavailable")
    return {**receipt, "text": row["text"], "state": delivery["state"], "attempts": delivery["attempts"],
            **({"withdrawn_generation": delivery["withdrawn_generation"]} if delivery["state"] == "withdrawn" else {})}


def read_worker_messages(journal, workspace, parent, worker, *, before=None):
    """Read addressed receipts across the worker's positions in one snapshot."""
    if before is not None and (type(before) is not int or not 1 <= before <= 2**63 - 1):
        raise ValueError("Invalid worker message history cursor")
    page = {"schema": WORKER_MESSAGE_HISTORY_SCHEMA, "worker_id": worker, "entries": [], "next_before": None}
    with journal.transaction() as db:
        db.execute("BEGIN")
        stable_worker_head(db, workspace, parent, worker)
        if not has_addressed_messages(db):
            return page
        rows = db.execute(
            """SELECT a.client_id,m.seq,m.batch,m.member,m.origin
               FROM swarm_addressed_messages a JOIN swarm_messages m ON m.seq=a.message
               JOIN streams s ON s.id=m.batch AND s.workspace=a.workspace AND s.parent=a.parent AND s.category='swarm'
               WHERE a.workspace=? AND a.parent=? AND a.worker=? AND a.message<=?
               ORDER BY a.message DESC LIMIT ?""",
            (workspace, parent, worker, 2**63 - 1 if before is None else before - 1, WORKER_MESSAGE_PAGE_SIZE + 1),
        ).fetchall()
        page["entries"] = [
            {**_receipt(worker, row["client_id"], row), "delivery": message_delivery_summary(db, row["seq"])}
            for row in rows[:WORKER_MESSAGE_PAGE_SIZE]
        ]
        if len(rows) > WORKER_MESSAGE_PAGE_SIZE:
            page["next_before"] = page["entries"][-1]["sequence"]
    return page


def format_worker_messages(page):
    heading = f"Worker {page['worker_id']}"
    lines = [heading]
    for receipt in page["entries"]:
        delivery = receipt["delivery"]
        state = delivery["state"].replace("_", " ")
        lines.extend([
            "",
            f"Message #{receipt['sequence']} · {state}",
            f"ID {receipt['message_id']}",
            f"Accepted at {receipt['target']} · generation {receipt['generation']}",
        ])
        if latest := delivery.get("latest"):
            lines.append(f"Latest attempt g{latest['generation']} · {latest['state'].replace('_', ' ')}")
        if (confirmed := delivery.get("confirmed_generation")) is not None:
            lines.append(f"Confirmed in generation {confirmed}")
    if not page["entries"]:
        lines.append("No addressed messages for this worker.")
    return "\n".join(lines)


def worker_message_args(command):
    parts = command.split(maxsplit=3)
    if len(parts) != 4 or not parts[2].isascii() or not parts[2].isdecimal():
        raise ValueError("Enter WORKER TARGET GENERATION MESSAGE")
    return parts[0], parts[1], int(parts[2]), parts[3]
