"""Request a pause at an exact recorded turn boundary."""

import asyncio

from wairu.sessions.journal import CoordinatorBusy, JournalConflict
from wairu.sessions.turn_cancellation import PROTECTED_ADMISSIONS, cancellation_requested_in, require_no_cancel

EXIT_HEADLESS_PAUSED = 10
PAUSE_FENCED = PROTECTED_ADMISSIONS - {"attempt.owner_retry"}
SHARED_DARWIN_PAUSE = "darwin_shared_pause"
DARWIN_PAUSE_CATEGORIES = ("darwin-interactive", "darwin-headless")
DARWIN_PAUSED = "darwin_paused"
DARWIN_RESUMED = "darwin_resumed"
DARWIN_PAUSED_EVENT = "darwin.paused"
DARWIN_RESUMED_EVENT = "darwin.resumed"
DARWIN_PAUSE_FENCE = "A Darwin pause is queued for this turn"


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
    return db.execute("SELECT 1 FROM events WHERE stream=? AND kind IN "
                      "('turn.closed','turn.cancelled','darwin.completed','darwin.abandoned') LIMIT 1",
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
        SELECT s.tail,s.category,s.parent FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND (
            (s.category='coding' AND s.parent='' AND e.kind='turn.opened' AND json_type(e.body,'$.headless_pause')='true')
            OR (s.category IN ('darwin-interactive','darwin-headless')
                AND (s.category='darwin-interactive' OR s.parent='')
                AND e.kind='darwin.opened' AND json_type(e.body,'$.darwin_shared_pause')='true')
        )
    """, (workspace, turn_id)).fetchone()


def pause_target(db, workspace, turn_id):
    scope = _scope(db, workspace, turn_id)
    if scope is None or _terminal(db, turn_id) or cancellation_requested_in(db, workspace, turn_id):
        return {"turn_id": None, "at": None, "state": "idle"}
    pending = pause_receipt_in(db, workspace, turn_id, pending=True)
    return {"turn_id": turn_id, "at": scope["tail"], "state": pending["state"] if pending else "ready"}


def _install_darwin_pause_fence(db, category):
    # Install a separate headless trigger so existing interactive triggers stay valid.
    if category == "darwin-interactive":
        trigger, scoped_category = "protect_darwin_pause", "darwin-interactive"
    else:
        trigger, scoped_category = "protect_headless_darwin_pause", "darwin-headless"
    db.execute(f"""
        CREATE TRIGGER IF NOT EXISTS {trigger} BEFORE INSERT ON events
        WHEN (NEW.kind='darwin.completed' OR (NEW.kind='darwin.checkpoint' AND (
            json_extract(NEW.body,'$.darwin_model_attempts.recent[#-1].outcome')='started'
            OR json_extract(NEW.body,'$.darwin_effect.state')='started'
            OR json_extract(NEW.body,'$.darwin_editor_idempotent_tool.state')='started'
            OR json_type(NEW.body,'$.pending_tool_hook')='object'
            OR json_type(NEW.body,'$.pending_verifier')='true'
            OR json_extract(NEW.body,'$.session_start')='started'
        ))) AND EXISTS (
            SELECT 1 FROM headless_turn_pauses p JOIN streams s ON s.id=p.turn_id
            WHERE p.turn_id=NEW.stream AND p.workspace=s.workspace
            AND s.category='{scoped_category}' AND p.resume_seq IS NULL
        ) BEGIN SELECT RAISE(ABORT,'{DARWIN_PAUSE_FENCE}'); END
    """)


def queue_pause(journal, workspace, turn_id, command_id, at, *, darwin=False):
    with journal.transaction(write=True) as db:
        scope = _scope(db, workspace, turn_id)
        if scope is None or (scope["category"] in DARWIN_PAUSE_CATEGORIES) != darwin:
            raise ValueError("Choose a recorded turn with pause support enabled")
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
        if darwin:
            _install_darwin_pause_fence(db, scope["category"])
        db.execute("INSERT INTO headless_turn_pauses VALUES (?,?,?,?,NULL,NULL)", (workspace, turn_id, command_id, at))
        return pause_receipt_in(db, workspace, turn_id, command_id=command_id)


def pending_pause(turn):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        return pause_receipt_in(db, turn.workspace, turn.id, pending=True)


def _bind_transition(db, workspace, turn_id, expected, sequence):
    require_no_cancel(db, workspace, turn_id, "attempt.started")
    current = pause_receipt_in(db, workspace, turn_id, pending=True)
    if current != expected:
        raise JournalConflict("The observed pause changed")
    prior = expected["pause_seq"]
    db.execute("UPDATE headless_turn_pauses SET pause_seq=?,resume_seq=? WHERE workspace=? AND turn_id=? AND command_id=?",
               (prior or sequence, sequence if prior is not None else None, workspace, turn_id, expected["command_id"]))


async def record_pause(turn):
    """Stamp the pending pause after the coordinator has drained its active work."""
    await asyncio.to_thread(turn.load)
    pause = await asyncio.to_thread(pending_pause, turn)
    if pause and pause["state"] == "queued":
        await turn.add("turn.paused", pause["command_id"], command_id=pause["command_id"], at=pause["at"],
                       before_insert=lambda db: _bind_transition(db, turn.workspace, turn.id, pause, turn.tail + 1))
        pause = await asyncio.to_thread(pending_pause, turn)
    return pause


async def resume_paused_turn(turn):
    pause = await asyncio.to_thread(pending_pause, turn)
    if not pause or pause["state"] != "paused" or pause["pause_seq"] != (turn.paused or {}).get("sequence"):
        raise JournalConflict("The saved pause changed before continuation")
    await turn.add("turn.resumed", pause["command_id"], command_id=pause["command_id"], pause_seq=pause["pause_seq"],
                   before_insert=lambda db: _bind_transition(db, turn.workspace, turn.id, pause, turn.tail + 1))


async def pause_headless_turn(journal, workspace, turn_id, command_id, at):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_cancellation import CancellationQueued

    pause = await asyncio.to_thread(queue_pause, journal, workspace, turn_id, command_id, at)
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


def advance_darwin_pause(journal, workspace, turn_id, *, resume=False):
    """Record the transition under the original Darwin coordinator's lease."""
    with journal.transaction(write=True) as db:
        scope = _scope(db, workspace, turn_id)
        if scope is None or scope["category"] not in DARWIN_PAUSE_CATEGORIES:
            return None
        pause = pause_receipt_in(db, workspace, turn_id, pending=True)
        state = "paused" if resume else "queued"
        if pause is None or pause["state"] != state:
            return pause
        key = DARWIN_RESUMED if resume else DARWIN_PAUSED
        body = {"command_id": pause["command_id"], **({"pause_seq": pause["pause_seq"]} if resume else {"at": pause["at"]})}
        tail = scope["tail"]
        journal.append_in_transaction(
            db, stream=turn_id, workspace=workspace, parent=scope["parent"], category=scope["category"],
            expected_tail=tail, command=f"{key}/{pause['command_id']}", kind="darwin.checkpoint", body={key: body},
        )
        _bind_transition(db, workspace, turn_id, pause, tail + 1)
        return pause_receipt_in(db, workspace, turn_id, command_id=pause["command_id"])


def pause_darwin_turn(journal, workspace, turn_id, command_id, at):
    from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
    from wairu.sessions.journal import JournalWriter

    pause = queue_pause(journal, workspace, turn_id, command_id, at, darwin=True)
    if pause["state"] == "queued":
        with journal.transaction() as db:
            scope = _scope(db, workspace, turn_id)
        owner = (DarwinVerifierReceipts(scope["parent"], journal=journal, workspace=workspace).writer
                 if scope["category"] == "darwin-interactive"
                 else JournalWriter(journal, workspace, "", scope["category"], turn_id))
        try:
            with owner.claim():
                advance_darwin_pause(journal, workspace, turn_id)
        except CoordinatorBusy:
            pass
        with journal.transaction() as db:
            db.execute("BEGIN")
            pause = pause_receipt_in(db, workspace, turn_id, command_id=command_id)
    return pause
