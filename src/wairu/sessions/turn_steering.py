"""Ordered, revision-bound operator guidance for recorded interactive turns."""

import json

from wairu.sessions.journal import CoordinatorBusy, JournalConflict
from wairu.sessions.turn_cancellation import require_no_cancel

MAX_STEERS_PER_TURN = 8
MAX_STEER_BYTES = 4096
MAX_GUIDANCE_BYTES = 65536
CONTINUE_STEERED_TURN = "Continue this turn in light of the operator's latest steering."

_TERMINAL = """
    SELECT 1 FROM events WHERE stream=? AND kind IN
    ('turn.closed','turn.cancelled','archive.requested','turn.archived') LIMIT 1
"""


class SteeringAdvanced(JournalConflict):
    """The owner must take another snapshot before dispatch or settlement."""


def _installed(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_turn_steering'").fetchone()


def install_steering_inbox(db):
    if _installed(db):
        return
    db.execute("""
        CREATE TABLE coding_turn_steering (
            workspace TEXT NOT NULL, turn_id TEXT NOT NULL, command_id TEXT NOT NULL,
            position INTEGER NOT NULL, at INTEGER NOT NULL, text TEXT NOT NULL,
            step INTEGER, attempt_seq INTEGER,
            PRIMARY KEY (workspace,turn_id,command_id),
            UNIQUE (workspace,turn_id,position)
        ) WITHOUT ROWID
    """)
    # An earlier writer cannot dispatch for this profile or close with input queued.
    db.execute("""
        CREATE TRIGGER protect_queued_turn_steering BEFORE INSERT ON events
        WHEN (NEW.kind='attempt.started' AND json_type(NEW.body,'$.steering') IS NULL AND EXISTS (
             SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
             AND json_type(e.body,'$.attached_steering')='true'
         )) OR (NEW.kind='turn.closed' AND EXISTS (
             SELECT 1 FROM coding_turn_steering m JOIN streams s ON s.id=NEW.stream
             WHERE s.workspace=m.workspace AND m.turn_id=NEW.stream AND m.attempt_seq IS NULL
         ))
        BEGIN SELECT RAISE(ABORT,'Recorded turn steering requires a compatible owner'); END
    """)


def validate_steer_text(text):
    if not isinstance(text, str) or not text.strip() or "\x00" in text or len(text.encode()) > MAX_STEER_BYTES:
        raise ValueError("Steering must contain between 1 and 4096 UTF-8 bytes of text")


def _row(db, workspace, turn, command):
    if _installed(db):
        return db.execute(
            "SELECT * FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND command_id=?",
            (workspace, turn, command),
        ).fetchone()
    return None


def _receipt(db, row):
    step, attempt = row["step"], row["attempt_seq"]
    if attempt is not None and db.execute(
        "SELECT 1 FROM events WHERE stream=? AND seq>? AND kind IN ('attempt.settled','attempt.reconciled') "
        "AND json_extract(body,'$.step')=? LIMIT 1", (row["turn_id"], attempt, step),
    ).fetchone():
        state = "delivered"
    elif db.execute(_TERMINAL, (row["turn_id"],)).fetchone():
        state = "unconfirmed" if attempt is not None else "undelivered"
    else:
        state = "admitted" if attempt is not None else "queued"
    return {field: row[field] for field in ("turn_id", "command_id", "at", "position", "step", "attempt_seq")} | {
        "state": state,
    }


def queue_steering(journal, workspace, turn, command, at, text):
    validate_steer_text(text)
    with journal.transaction(write=True) as db:
        install_steering_inbox(db)
        if prior := _row(db, workspace, turn, command):
            if (prior["at"], prior["text"]) != (at, text):
                raise JournalConflict("The steering command ID already names different input")
            return _receipt(db, prior)
        target = db.execute(
            """SELECT s.tail,json_extract(e.body,'$.attached_steering') AS enabled
               FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
               WHERE s.workspace=? AND s.id=? AND s.category='coding' AND e.kind='turn.opened'""",
            (workspace, turn),
        ).fetchone()
        if target is None or target["enabled"] != 1:
            raise JournalConflict("The recorded owner has not enabled attached steering")
        if target["tail"] != at or db.execute(_TERMINAL, (turn,)).fetchone():
            raise JournalConflict("Turn changed. Refresh before steering")
        require_no_cancel(db, workspace, turn, "attempt.started")
        position = db.execute(
            "SELECT coalesce(max(position),0)+1 FROM coding_turn_steering WHERE workspace=? AND turn_id=?",
            (workspace, turn),
        ).fetchone()[0]
        if position > MAX_STEERS_PER_TURN:
            raise CoordinatorBusy("The turn reached its steering limit")
        db.execute("INSERT INTO coding_turn_steering VALUES (?,?,?,?,?,?,NULL,NULL)",
                   (workspace, turn, command, position, at, text))
        return _receipt(db, _row(db, workspace, turn, command))


def steering_status(db, workspace, turn, command):
    if row := _row(db, workspace, turn, command):
        return _receipt(db, row)
    return None


def delivered_steering(db, workspace, turns):
    """Return operator text whose original selection reached a settled model step."""
    if not turns or not _installed(db):
        return {}
    rows = db.execute("""
        SELECT m.turn_id,m.command_id,m.text,settled.at AS timestamp
        FROM coding_turn_steering m JOIN events entered ON entered.stream=m.turn_id AND entered.seq=m.attempt_seq
        JOIN events settled ON settled.stream=m.turn_id AND settled.seq=(
            SELECT e.seq FROM events e WHERE e.stream=m.turn_id AND e.seq>m.attempt_seq
            AND e.kind IN ('attempt.settled','attempt.reconciled') AND json_extract(e.body,'$.step')=m.step
            ORDER BY e.seq LIMIT 1
        )
        JOIN events closed ON closed.stream=m.turn_id AND closed.kind='turn.closed' AND settled.seq<closed.seq
        WHERE m.workspace=? AND m.turn_id IN (SELECT value FROM json_each(?))
          AND entered.kind='attempt.started' AND json_extract(entered.body,'$.step')=m.step
          AND EXISTS (SELECT 1 FROM json_each(entered.body,'$.steering') item
                      WHERE json_extract(item.value,'$.command_id')=m.command_id
                        AND json_extract(item.value,'$.text')=m.text)
        ORDER BY m.turn_id,m.position
    """, (workspace, json.dumps(turns)))
    delivered = {}
    for row in rows:
        entry = dict(row)
        delivered.setdefault(entry.pop("turn_id"), []).append(entry)
    return delivered


def _queued(db, workspace, turn):
    if _installed(db):
        return [dict(row) for row in db.execute(
            "SELECT command_id,text FROM coding_turn_steering "
            "WHERE workspace=? AND turn_id=? AND attempt_seq IS NULL ORDER BY position",
            (workspace, turn),
        )]
    return []


def queued_steering(receipts):
    with receipts.journal.transaction() as db:
        db.execute("BEGIN")
        return _queued(db, receipts.workspace, receipts.id)


def has_queued_steering(receipts):
    with receipts.journal.transaction() as db:
        return db.execute(
            "SELECT 1 FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND attempt_seq IS NULL LIMIT 1",
            (receipts.workspace, receipts.id),
        ).fetchone() is not None


def bind_steering(db, receipts, step, selected):
    if selected != _queued(db, receipts.workspace, receipts.id):
        raise SteeringAdvanced("Operator steering advanced before dispatch")
    if selected:
        db.executemany(
            "UPDATE coding_turn_steering SET step=?,attempt_seq=? "
            "WHERE workspace=? AND turn_id=? AND command_id=? AND attempt_seq IS NULL",
            [(step, receipts.tail + 1, receipts.workspace, receipts.id, row["command_id"]) for row in selected],
        )


def require_steering_drained(db, receipts):
    if _queued(db, receipts.workspace, receipts.id):
        raise SteeringAdvanced("Operator steering arrived before turn closure")


def with_steering_guidance(options, selected):
    if not selected:
        return options
    operator = "Operator steering for this turn, in submission order:\n" + "\n\n".join(
        f"{number}. {row['text']}" for number, row in enumerate(selected, 1)
    )
    existing = options.get("request_guidance")
    return {**options, "request_guidance": f"{existing}\n\n{operator}" if existing else operator}
