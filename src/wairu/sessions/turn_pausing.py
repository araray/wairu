"""Request a cooperative stop at the next admission boundary of a headless turn."""

import asyncio

from wairu.sessions.journal import CoordinatorBusy, JournalConflict
from wairu.sessions.turn_cancellation import PROTECTED_ADMISSIONS, cancellation_requested_in, require_no_cancel

EXIT_HEADLESS_PAUSED = 10
PAUSE_FENCED = PROTECTED_ADMISSIONS - {"attempt.owner_retry"}


class HeadlessPauseQueued(JournalConflict):
    """An operator pause fenced off a new unit of work."""


def _install(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS headless_turn_pauses (
            workspace TEXT NOT NULL, turn_id TEXT NOT NULL, command_id TEXT NOT NULL, at INTEGER NOT NULL,
            pause_seq INTEGER, resume_seq INTEGER,
            PRIMARY KEY (workspace,turn_id,command_id)
        ) WITHOUT ROWID
    """)
    db.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS one_pending_headless_pause
        ON headless_turn_pauses(workspace,turn_id) WHERE resume_seq IS NULL
    """)


def _record(db, workspace, turn_id, *, command_id=None, pending=False):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='headless_turn_pauses'").fetchone():
        return None
    select = "SELECT * FROM headless_turn_pauses WHERE workspace=? AND turn_id=?"
    if command_id is not None:
        return db.execute(select + " AND command_id=?", (workspace, turn_id, command_id)).fetchone()
    if pending:
        return db.execute(select + " AND resume_seq IS NULL", (workspace, turn_id)).fetchone()
    return db.execute(select + " ORDER BY at DESC LIMIT 1", (workspace, turn_id)).fetchone()


def _terminal(db, turn_id):
    return db.execute("SELECT 1 FROM events WHERE stream=? AND kind IN ('turn.closed','turn.cancelled') LIMIT 1",
                      (turn_id,)).fetchone()


def _receipt(row, *, terminal=False):
    if row["resume_seq"] is not None:
        state = "resumed"
    elif terminal:
        state = "superseded"
    else:
        state = "paused" if row["pause_seq"] is not None else "queued"
    return {key: row[key] for key in ("turn_id", "command_id", "at", "pause_seq", "resume_seq")} | {"state": state}


def pause_receipt_in(db, workspace, turn_id, *, command_id=None, pending=False):
    if row := _record(db, workspace, turn_id, command_id=command_id, pending=pending):
        return _receipt(row, terminal=_terminal(db, turn_id))
    return None


def require_no_pause(db, workspace, turn_id):
    if _record(db, workspace, turn_id, pending=True):
        raise HeadlessPauseQueued("Operator pause queued for this turn")


def require_effect_continuation(turn):
    with turn.journal.transaction() as db:
        require_no_pause(db, turn.workspace, turn.id)


def _scope(db, workspace, turn_id):
    return db.execute("""
        SELECT s.tail FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND s.category='coding' AND s.parent=''
        AND e.kind='turn.opened' AND json_type(e.body,'$.headless_pause')='true'
    """, (workspace, turn_id)).fetchone()


def pause_target(db, workspace, turn_id):
    scope = _scope(db, workspace, turn_id)
    if scope is None or _terminal(db, turn_id) or cancellation_requested_in(db, workspace, turn_id):
        return {"turn_id": None, "at": None, "state": "idle"}
    pending = pause_receipt_in(db, workspace, turn_id, pending=True)
    return {"turn_id": turn_id, "at": scope["tail"], "state": pending["state"] if pending else "ready"}


def _queue(journal, workspace, turn_id, command_id, at):
    with journal.transaction(write=True) as db:
        scope = _scope(db, workspace, turn_id)
        if scope is None:
            raise ValueError("Choose a recorded headless turn with pause support")
        prior = pause_receipt_in(db, workspace, turn_id, command_id=command_id)
        if prior:
            if prior["at"] != at:
                raise JournalConflict("The pause command ID already names a different cursor")
            return prior
        if scope["tail"] != at or _terminal(db, turn_id):
            raise JournalConflict("Turn changed. Refresh before pausing")
        require_no_cancel(db, workspace, turn_id, "attempt.started")
        if _record(db, workspace, turn_id, pending=True):
            raise JournalConflict("A different pause is already recorded for this turn")
        _install(db)
        db.execute("INSERT INTO headless_turn_pauses VALUES (?,?,?,?,NULL,NULL)", (workspace, turn_id, command_id, at))
        return pause_receipt_in(db, workspace, turn_id, command_id=command_id)


def pending_pause(turn):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        return pause_receipt_in(db, turn.workspace, turn.id, pending=True)


def _bind_transition(db, turn, expected):
    require_no_cancel(db, turn.workspace, turn.id, "attempt.started")
    current = pause_receipt_in(db, turn.workspace, turn.id, pending=True)
    if current != expected:
        raise JournalConflict("The observed pause changed")
    prior = expected["pause_seq"]
    db.execute("UPDATE headless_turn_pauses SET pause_seq=?,resume_seq=? WHERE workspace=? AND turn_id=? AND command_id=?",
               (prior or turn.tail + 1, turn.tail + 1 if prior is not None else None,
                turn.workspace, turn.id, expected["command_id"]))


async def record_pause(turn):
    """Stamp the pending pause after the coordinator has drained its active work."""
    await asyncio.to_thread(turn.load)
    pause = await asyncio.to_thread(pending_pause, turn)
    if pause and pause["state"] == "queued":
        await turn.add("turn.paused", pause["command_id"], command_id=pause["command_id"], at=pause["at"],
                       before_insert=lambda db: _bind_transition(db, turn, pause))
        pause = await asyncio.to_thread(pending_pause, turn)
    return pause


async def resume_paused_turn(turn):
    pause = await asyncio.to_thread(pending_pause, turn)
    if not pause or pause["state"] != "paused" or pause["pause_seq"] != (turn.paused or {}).get("sequence"):
        raise JournalConflict("The saved pause changed before continuation")
    await turn.add("turn.resumed", pause["command_id"], command_id=pause["command_id"], pause_seq=pause["pause_seq"],
                   before_insert=lambda db: _bind_transition(db, turn, pause))


async def pause_headless_turn(journal, workspace, turn_id, command_id, at):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_cancellation import CancellationQueued

    pause = await asyncio.to_thread(_queue, journal, workspace, turn_id, command_id, at)
    if pause["state"] == "queued":
        turn = CodingReceipts(journal, workspace, turn_id)
        try:
            with turn.claim():
                await record_pause(turn)
        except (CoordinatorBusy, CancellationQueued):
            pass  # The live coordinator or the durable cancellation owns this boundary.
        with journal.transaction() as db:
            db.execute("BEGIN")
            pause = pause_receipt_in(db, workspace, turn_id, command_id=command_id)
    return pause
