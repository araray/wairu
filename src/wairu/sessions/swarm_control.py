"""Generation-bound operator controls shared by terminal clients and the coordinator."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from uuid import UUID

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_continuations import WorkerAddress, member_ref, stable_worker_head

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


def ensure_dispatch_control(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_dispatch_control (
        batch TEXT PRIMARY KEY REFERENCES streams(id), generation INTEGER NOT NULL, paused_at REAL)""")


def dispatch_hold_in(db, batch) -> float | None:
    row = db.execute("SELECT paused_at FROM swarm_dispatch_control WHERE batch=?", (batch,)).fetchone()
    return row["paused_at"] if row else None


def read_dispatch_control(journal, batch) -> dict | None:
    with journal.transaction() as db:
        if _has_dispatch_control(db):
            row = db.execute("SELECT generation,paused_at FROM swarm_dispatch_control WHERE batch=?", (batch,)).fetchone()
            return dict(row) if row is not None else None
    return None


def read_dispatch_hold(journal, batch) -> float | None:
    control = read_dispatch_control(journal, batch)
    return control["paused_at"] if control is not None else None


def format_dispatch_hold(receipt: dict) -> str:
    if receipt["paused_at"] is not None:
        return "Dispatch paused. Admitted model requests can finish."
    return "Dispatch hold cleared."


def _has_dispatch_control(db) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='swarm_dispatch_control' AND type='table'").fetchone() is not None


def set_dispatch_hold(journal, workspace, batch, generation, *, pause: bool) -> dict:
    """Commit a dispatch hold and update the generation's queued tickets atomically."""
    from wairu.sessions.swarm_scheduling import _local_capacity_wakes

    if type(generation) is not int or generation < 1:
        raise ValueError("Use the generation displayed in the swarm roster")
    batch = UUID(batch).hex
    wakes = _local_capacity_wakes(journal)
    with wakes.publish_after_commit() as wake, journal.transaction(write=True) as db:
        _, body = _current_admission(db, workspace, batch, generation)
        row = db.execute(
            "SELECT generation,paused_at FROM swarm_dispatch_control WHERE batch=?", (batch,),
        ).fetchone() if _has_dispatch_control(db) else None
        if row is None or row["generation"] != generation:
            raise ValueError("This swarm generation has no dispatch pause control")
        if pause and db.execute(
            "SELECT 1 FROM events WHERE stream=? AND command=?", (batch, f"{generation}:close"),
        ).fetchone():
            raise ValueError("This swarm generation already finished")
        paused_at = row["paused_at"]
        if pause != (paused_at is not None):
            paused_at = time.time() if pause else None
            if not pause:
                # An older coordinator may have recorded the stop without retiring its ticket.
                stopped = [row["member"] for row in db.execute(
                    "SELECT DISTINCT member FROM swarm_member_stops WHERE batch=? AND generation<=?", (batch, generation),
                )]
                _retire_stopped_waiters(db, workspace, batch, generation, stopped, wakes, wake)
            db.execute("UPDATE swarm_dispatch_control SET paused_at=? WHERE batch=?", (paused_at, batch))
            source, target = ("queued", "held") if pause else ("held", "queued")
            db.execute(
                "UPDATE swarm_slots SET state=? WHERE batch=? AND generation=? AND state=?",
                (target, batch, generation, source),
            )
            wake.add((workspace, None, batch))
        return {"batch_id": batch, "generation": body["generation"], "paused_at": paused_at}


def request_member_stop(
    journal: SessionJournal, workspace: str, batch: str, member: int, generation: int | None = None
) -> dict:
    """Fence a stop against the latest admission and committed member outcome."""
    with _stop_transaction(journal) as (db, wakes, wake):
        receipt = _stop_one(db, workspace, batch, member, generation)
        _retire_stopped_waiters(db, workspace, batch, receipt["generation"], [member], wakes, wake)
        return receipt


def request_members_stop(
    journal: SessionJournal, workspace: str, batch: str, generation: int, members: list[int] | None = None
) -> dict:
    """Request stops for exact positions in one generation. None selects the whole admission."""
    if type(generation) is not int or generation < 1:
        raise ValueError("Use the generation displayed in the swarm roster")
    if members is not None and (
        not members or any(type(member) is not int or member < 1 for member in members)
        or len(set(members)) != len(members)
    ):
        raise ValueError("Choose unique positive member ordinals")
    with _stop_transaction(journal) as (db, wakes, wake):
        current, admitted, steering = _stop_admission(db, workspace, batch, generation)
        selected = admitted if members is None else sorted(members)
        if any(member not in admitted for member in selected):
            raise ValueError("A selected member was not admitted in this generation")
        ensure_stop_table(db)
        requested, finished = [], []
        for member in selected:
            receipt = _record_stop(db, batch, current, member, steering)
            if receipt is None:
                finished.append(member)
            else:
                requested.append(receipt)
        _retire_stopped_waiters(db, workspace, batch, current, [row["member"] for row in requested], wakes, wake)
        return {"batch_id": batch, "generation": current, "requested": requested, "finished": finished}


def format_members_stop(receipt: dict) -> str:
    if "member" in receipt:
        return f"Stop requested for member {receipt['member']} in generation {receipt['generation']}."
    requested = ", ".join(str(row["member"]) for row in receipt["requested"])
    lines = [f"Generation {receipt['generation']} · stop requested for members {requested}"] if requested else []
    if receipt["finished"]:
        lines.append("Already finished · " + ", ".join(map(str, receipt["finished"])))
    return "\n".join(lines)


def prepare_active_stop(swarm, tokens):
    """Capture the live batch before its command handler yields to the coordinator."""
    if tokens == ["all"]:
        return swarm.stop_active_members(None)
    if not tokens or not all(value.isascii() and value.isdecimal() for value in tokens):
        raise ValueError("Use /swarm stop MEMBER [MEMBER …] or /swarm stop all.")
    members = [int(value) for value in tokens]
    return swarm.stop_active_member(members[0]) if len(members) == 1 else swarm.stop_active_members(members)


def request_worker_stop(journal: SessionJournal, workspace: str, parent: str, target: WorkerAddress) -> dict:
    """Resolve the stable worker and fence the displayed head inside stop admission."""
    batch, member = member_ref(target.position)
    if type(target.generation) is not int or target.generation < 1:
        raise ValueError("Use the positive generation displayed in the worker address")
    with _stop_transaction(journal) as (db, wakes, wake):
        head = stable_worker_head(db, workspace, parent, target.worker_id)
        if head != target.position:
            raise JournalConflict(f"Worker moved to {head}. Inspect the current address before requesting a stop.")
        receipt = _stop_one(db, workspace, batch, member, target.generation)
        _retire_stopped_waiters(db, workspace, batch, receipt["generation"], [member], wakes, wake)
    return {**receipt, "worker_id": target.worker_id, "target": target.position}


@contextmanager
def _stop_transaction(journal):
    from wairu.sessions.swarm_scheduling import _local_capacity_wakes

    wakes = _local_capacity_wakes(journal)
    with wakes.publish_after_commit() as wake, journal.transaction(write=True) as db:
        yield db, wakes, wake


def _retire_stopped_waiters(db, workspace, batch, generation, members, wakes, wake):
    """Close only pre-dispatch tickets, in the same transaction as their stops."""
    if not members:
        return
    wake.update((workspace, batch, member) for member in members)
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_slots' AND type='table'").fetchone():
        return
    selection = "workspace=? AND batch=? AND generation=? AND member IN (SELECT value FROM json_each(?))"
    key = (workspace, batch, generation, json.dumps(members))
    routes = db.execute(
        f"SELECT DISTINCT provider,model FROM swarm_slots WHERE {selection} AND state='queued' AND started_at IS NULL",
        key,
    ).fetchall()
    db.execute(
        f"""UPDATE swarm_slots SET state='cancelled',ended_at=? WHERE {selection}
        AND state IN ('queued','held') AND started_at IS NULL""",
        (time.time(), *key),
    )
    for route in routes:
        wake.update(wakes.release_keys(db, workspace, route["provider"], route["model"]))


def _current_admission(db, workspace, batch, generation):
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
    return admission["kind"], body


def _stop_admission(db, workspace, batch, generation):
    kind, body = _current_admission(db, workspace, batch, generation)
    if body.get("member_control") != 1:
        raise ValueError("This generation does not support selected-member stops")
    members = (
        body["ordinals"]
        if kind == "batch.resumed"
        else range(1, len(body["items"]) + 1)
    )
    return body["generation"], members, body.get("steering") == 1


def _stop_one(db, workspace, batch, member, generation):
    current, members, steering = _stop_admission(db, workspace, batch, generation)
    if member not in members:
        raise ValueError("Member was not admitted in this generation")
    ensure_stop_table(db)
    receipt = _record_stop(db, batch, current, member, steering)
    if receipt is None:
        raise ValueError("This member or its batch already finished")
    return receipt


def _record_stop(db, batch, current, member, steering):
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
        if steering and not terminal:
            terminal = db.execute(
                "SELECT 1 FROM swarm_inbox_closed WHERE batch=? AND generation=? AND member=?",
                key,
            ).fetchone()
        if terminal:
            return None
        when = time.time()
        db.execute("INSERT INTO swarm_member_stops VALUES(?,?,?,?)", (*key, when))
    return {"batch_id": batch, "generation": current, "member": member, "requested_at": when}


def member_stops(
    journal: SessionJournal, workspace: str, batch: str
) -> dict[tuple[int, int], float]:
    """Return durably requested generation/member pairs in this workspace."""
    with journal.transaction() as db:
        return member_stops_in(db, workspace, batch)


def member_stops_in(db, workspace: str, batch: str) -> dict[tuple[int, int], float]:
    """Read stop receipts in the caller's roster snapshot."""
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
