"""Private host receipts for built-in file reads made by one native swarm worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_inbox import WorkerInbox, _scope


_PAIR_BOUNDARY = "completed_adapter_tool_pair"


def prepare_reads(inbox: WorkerInbox, session: str, request: str, results, messages) -> dict:
    """Bind successful local read results to the freshly constructed native tool messages."""
    pending = {}
    for result, message in zip(results, messages, strict=True):
        page = result.get("result")
        if (
            result["tool_name"] != "read_file_lines"
            or not result["success"]
            or not isinstance(page, dict)
        ):
            continue
        rows = page.get("lines")
        if not rows or not page.get("revision") or not page.get("path"):
            continue
        try:
            source = Path(page["path"]).relative_to(inbox.workspace).as_posix()
        except ValueError:
            continue
        first, column = page["offset"], page.get("column_offset", 0)
        last = first + len(rows) - 1
        body = {
            "schema": "wairu.swarm.line-read.v1",
            "workspace": inbox.workspace,
            "batch": inbox.batch,
            "generation": inbox.generation,
            "member": inbox.member,
            "session": session,
            "request": request,
            "call": result["call_id"],
            "feedback": message.id,
            "source": source,
            "revision": page["revision"],
            "first": first,
            "last": last,
            "first_column": column,
            "end_column": len(rows[-1].partition("|")[2]) + (column if first == last else 0),
            "rows_sha256": contract_digest({"lines": rows}),
            "feedback_sha256": hashlib.sha256(message.content.encode()).hexdigest(),
        }
        pending[message.id] = {**body, "id": contract_digest(body)}
    if not pending:
        return pending
    with inbox.journal.transaction(write=True) as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch)
        if (
            admission["generation"] != inbox.generation
            or not db.execute(
                "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
                (inbox.batch, f"{inbox.generation}:start-{inbox.member}"),
            ).fetchone()
        ):
            raise ValueError("Read receipt does not belong to an admitted worker generation")
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_file_reads (
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, batch TEXT NOT NULL REFERENCES streams(id),
            member INTEGER NOT NULL, generation INTEGER NOT NULL, body TEXT NOT NULL, confirmation TEXT
        )""")
        db.execute(
            "CREATE INDEX IF NOT EXISTS swarm_file_reads_by_batch ON swarm_file_reads(batch,seq)"
        )
        for record in pending.values():
            db.execute(
                "INSERT INTO swarm_file_reads(id,batch,member,generation,body) VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
                (record["id"], inbox.batch, inbox.member, inbox.generation, json.dumps(record)),
            )
    return pending


def confirm_reads(inbox, pending, observations, response_id, service):
    """A completed adapter context must contain the exact message ID, wire ID and result bytes."""
    matched = [
        record["id"]
        for observed in observations
        if (record := pending.get(observed.message_id)) is not None
        and record["request"] == getattr(observed, "request_id", None)
        and (record["call"], record["feedback_sha256"])
        == (observed.call_id, observed.content_sha256)
    ]
    if (
        not matched
        or not response_id
        or not service
        or not all(service.get(k) for k in ("provider", "model"))
    ):
        return
    with inbox.journal.transaction(write=True) as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch)
        if admission["generation"] != inbox.generation:
            return
        confirmation = json.dumps({"boundary": _PAIR_BOUNDARY, "response": response_id, **service})
        db.executemany(
            "UPDATE swarm_file_reads SET confirmation=? WHERE id=? AND batch=? AND member=? AND generation=? AND confirmation IS NULL",
            [(confirmation, key, inbox.batch, inbox.member, inbox.generation) for key in matched],
        )


def read_counts(journal, workspace, batch):
    """Aggregate observed and unconfirmed reads without loading private receipt bodies."""
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_file_reads'"
        ).fetchone():
            return {}
        rows = db.execute(
            """SELECT r.member,r.generation,COUNT(CASE WHEN json_extract(r.confirmation,'$.boundary')=?
                                      THEN 1 END) AS confirmed, COUNT(*) AS total
               FROM swarm_file_reads r JOIN streams s ON s.id=r.batch
               WHERE r.batch=? AND s.workspace=? AND s.category='swarm'
               GROUP BY r.member,r.generation""",
            (_PAIR_BOUNDARY, batch, workspace),
        )
        return {
            (row["member"], row["generation"]): {
                "confirmed": row["confirmed"],
                "unconfirmed": row["total"] - row["confirmed"],
            }
            for row in rows
        }


def read_receipts(
    journal, workspace, batch, *, member=None, generation=None, after=0, limit=100, identifier=None
):
    if after < 0 or not 1 <= limit <= 500:
        raise ValueError("Invalid read receipt cursor or limit")
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='swarm'",
            (batch, workspace),
        ).fetchone():
            raise ValueError("Unknown swarm in this workspace")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_file_reads'"
        ).fetchone():
            return []
        where, args = ["batch=?", "seq>?"], [batch, after]
        for column, value in (("member", member), ("generation", generation), ("id", identifier)):
            if value is not None:
                where.append(column + "=?")
                args.append(value)
        rows = db.execute(
            f"SELECT seq,body,confirmation FROM swarm_file_reads WHERE {' AND '.join(where)} ORDER BY seq LIMIT ?",
            (*args, limit),
        )
        receipts = []
        for row in rows:
            receipt = {**json.loads(row["body"]), "sequence": row["seq"], "confirmation": None}
            if row["confirmation"]:
                observed = json.loads(row["confirmation"])
                if observed.get("boundary") == _PAIR_BOUNDARY:
                    receipt["confirmation"] = observed
                else:
                    # Early preview writers observed the result without certifying its request.
                    receipt["legacy_observation"] = observed
            receipts.append(receipt)
        return receipts
