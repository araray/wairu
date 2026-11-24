"""Generation-bound operator stop requests, shared by the CLI and live coordinator."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_continuations import member_ref, stable_worker_head

# Task.cancel preserves this identity in CancelledError.args. Parent shutdown
# and whole-batch cancellation must continue to propagate independently.
MEMBER_STOP = object()


class StopBeforeDispatch(Exception):
    """A worker's stop already committed when its queued call reached admission."""


def ensure_stop_table(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_member_stops (
        batch TEXT NOT NULL REFERENCES streams(id), generation INTEGER NOT NULL,
        member INTEGER NOT NULL, requested_at REAL NOT NULL,
        PRIMARY KEY(batch,generation,member))""")


def request_member_stop(
    journal: SessionJournal, workspace: str, batch: str, member: int, generation: int | None = None
) -> dict:
    """Fence a stop against the latest admission and committed member outcome."""
    with journal.transaction(write=True) as db:
        return _record_stop(db, workspace, batch, member, generation)


@dataclass(frozen=True)
class WorkerStopTarget:
    worker_id: str
    position: str
    generation: int


def request_worker_stop(journal: SessionJournal, workspace: str, parent: str, target: WorkerStopTarget) -> dict:
    """Resolve the stable worker and fence the displayed head inside stop admission."""
    batch, member = member_ref(target.position)
    if type(target.generation) is not int or target.generation < 1:
        raise ValueError("Use the positive generation displayed in the worker address")
    with journal.transaction(write=True) as db:
        head = stable_worker_head(db, workspace, parent, target.worker_id)
        if head != target.position:
            raise JournalConflict(f"Worker moved to {head}. Inspect the current address before requesting a stop.")
        receipt = _record_stop(db, workspace, batch, member, target.generation)
    return {**receipt, "worker_id": target.worker_id, "target": target.position}


def _record_stop(db, workspace, batch, member, generation):
    admission = db.execute(
        """SELECT e.kind,e.body FROM events e JOIN streams s ON s.id=e.stream
        WHERE s.workspace=? AND s.category='swarm' AND s.id=?
          AND e.kind IN ('batch.opened','batch.resumed') ORDER BY e.seq DESC LIMIT 1""",
        (workspace, batch),
    ).fetchone()
    if admission is None:
        raise ValueError("Unknown swarm in this workspace")
    body = json.loads(admission["body"])
    current = body["generation"]
    if generation is not None and generation != current:
        raise JournalConflict(
            f"Stale generation {generation}. This swarm is on generation {current}"
        )
    if body.get("member_control") != 1:
        raise ValueError("This generation does not support selected-member stops")
    members = (
        body["ordinals"]
        if admission["kind"] == "batch.resumed"
        else range(1, len(body["items"]) + 1)
    )
    if member not in members:
        raise ValueError("Member was not admitted in this generation")
    ensure_stop_table(db)
    key = (batch, current, member)
    prior = db.execute(
        "SELECT requested_at FROM swarm_member_stops WHERE batch=? AND generation=? AND member=?",
        key,
    ).fetchone()
    if prior:
        when = prior["requested_at"]
    else:
        terminal = db.execute(
            "SELECT kind FROM events WHERE stream=? AND command IN (?,?) LIMIT 1",
            (batch, f"{current}:result-{member}", f"{current}:close"),
        ).fetchone()
        if body.get("steering") == 1 and not terminal:
            terminal = db.execute(
                "SELECT 1 FROM swarm_inbox_closed WHERE batch=? AND generation=? AND member=?",
                key,
            ).fetchone()
        if terminal:
            raise ValueError("This member or its batch already finished")
        when = time.time()
        db.execute("INSERT INTO swarm_member_stops VALUES(?,?,?,?)", (*key, when))
    return {"batch_id": batch, "generation": current, "member": member, "requested_at": when}


def member_stops(
    journal: SessionJournal, workspace: str, batch: str
) -> dict[tuple[int, int], float]:
    """Return durably requested generation/member pairs in this workspace."""
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_member_stops'"
        ).fetchone():
            return {}
        rows = db.execute(
            """SELECT generation,member,requested_at FROM swarm_member_stops
            JOIN streams ON streams.id=swarm_member_stops.batch
            WHERE batch=? AND streams.workspace=? AND streams.category='swarm'""",
            (batch, workspace),
        )
        return {(r["generation"], r["member"]): r["requested_at"] for r in rows}
