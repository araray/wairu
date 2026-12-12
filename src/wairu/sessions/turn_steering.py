"""Ordered, revision-bound operator guidance for recorded coding turns."""

import json
from hashlib import sha256

from wairu.sessions.journal import CoordinatorBusy, JournalConflict
from wairu.sessions.turn_cancellation import cancellation_requested_in, require_no_cancel

MAX_STEERS_PER_TURN = 8
MAX_STEER_BYTES = 4096
MAX_GUIDANCE_BYTES = 65536
CONTINUE_STEERED_TURN = "Continue this turn in light of the operator's latest steering."

_TERMINAL = """
    SELECT 1 FROM events WHERE stream=? AND kind IN
    ('turn.closed','turn.cancelled','archive.requested','turn.archived') LIMIT 1
"""
_STEERING_SETTLEMENT_JOINS = """
    JOIN events entered ON entered.stream=m.turn_id AND entered.seq=m.attempt_seq
         AND entered.kind='attempt.started' AND json_extract(entered.body,'$.step')=m.step
         AND EXISTS (SELECT 1 FROM json_each(entered.body,'$.steering') item
                     WHERE json_extract(item.value,'$.command_id')=m.command_id
                       AND json_extract(item.value,'$.text')=m.text)
    JOIN events settled ON settled.stream=m.turn_id AND settled.seq=(
        SELECT e.seq FROM events e WHERE e.stream=m.turn_id AND e.seq>m.attempt_seq
        AND e.kind IN ('attempt.settled','attempt.reconciled') AND json_extract(e.body,'$.step')=m.step
        ORDER BY e.seq LIMIT 1
    )
"""
DELIVERED_STEERING_JOINS = _STEERING_SETTLEMENT_JOINS + """
    JOIN events closed ON closed.stream=m.turn_id AND closed.kind='turn.closed' AND settled.seq<closed.seq
"""


class SteeringAdvanced(JournalConflict):
    """The owner must take another snapshot before dispatch or settlement."""


def has_steering_inbox(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_turn_steering'").fetchone()


def valid_steering_command_id(command):
    """A steering command ID is exactly 32 lowercase ASCII hex characters."""
    return isinstance(command, str) and len(command) == 32 and all(c in "0123456789abcdef" for c in command)


def _eligible_command_id(column="command_id"):
    """SQLite mirror of valid_steering_command_id for legacy queue rows."""
    return (
        f"typeof({column})='text' AND length({column})=32 "
        f"AND length(CAST({column} AS BLOB))=32 AND {column} NOT GLOB '*[^0-9a-f]*'"
    )


_QUEUED_GUARD = "protect_queued_turn_steering_v2"


def _install_inbox(db):
    if not has_steering_inbox(db):
        db.execute("""
            CREATE TABLE coding_turn_steering (
                workspace TEXT NOT NULL, turn_id TEXT NOT NULL, command_id TEXT NOT NULL,
                position INTEGER NOT NULL, at INTEGER NOT NULL, text TEXT NOT NULL,
                step INTEGER, attempt_seq INTEGER,
                PRIMARY KEY (workspace,turn_id,command_id),
                UNIQUE (workspace,turn_id,position)
            ) WITHOUT ROWID
        """)
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND name=?", (_QUEUED_GUARD,)).fetchone():
        return
    # An earlier writer cannot dispatch for this profile or close with input queued.
    # The migrated guard ignores malformed legacy rows that can never be admitted.
    db.execute("DROP TRIGGER IF EXISTS protect_queued_turn_steering")
    db.execute(f"""
        CREATE TRIGGER {_QUEUED_GUARD} BEFORE INSERT ON events
        WHEN (NEW.kind='attempt.started' AND json_type(NEW.body,'$.steering') IS NULL AND EXISTS (
             SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
             AND json_type(e.body,'$.attached_steering')='true'
         )) OR (NEW.kind='turn.closed' AND EXISTS (
             SELECT 1 FROM coding_turn_steering m JOIN streams s ON s.id=NEW.stream
             WHERE s.workspace=m.workspace AND m.turn_id=NEW.stream AND m.attempt_seq IS NULL
               AND {_eligible_command_id('m.command_id')}
         ))
        BEGIN SELECT RAISE(ABORT,'Recorded turn steering requires a compatible owner'); END
    """)
    # An older writer cannot queue a command ID the reducer would reject.
    db.execute(f"""
        CREATE TRIGGER IF NOT EXISTS reject_invalid_turn_steering_command BEFORE INSERT ON coding_turn_steering
        WHEN NOT ({_eligible_command_id('NEW.command_id')})
        BEGIN SELECT RAISE(ABORT,'Recorded steering requires a 32 character lowercase hex command ID'); END
    """)


def install_steering_inbox(db, *, owner=False, headless=False):
    _install_inbox(db)
    if owner:
        # Existing journals can already have the companion guard installed.
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS protect_owner_turn_steering BEFORE INSERT ON events
            WHEN NEW.kind='attempt.started' AND json_type(NEW.body,'$.steering') IS NULL AND EXISTS (
                SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                AND json_type(e.body,'$.owner_steering')='true'
            )
            BEGIN SELECT RAISE(ABORT,'Recorded turn steering requires a compatible owner'); END
        """)
    if headless:
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS protect_headless_turn_steering BEFORE INSERT ON events
            WHEN NEW.kind='attempt.started' AND json_type(NEW.body,'$.steering') IS NULL AND EXISTS (
                SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                AND json_type(e.body,'$.headless_steering')='true'
            )
            BEGIN SELECT RAISE(ABORT,'Recorded turn steering requires a compatible owner'); END
        """)


def validate_steer_text(text):
    if not isinstance(text, str) or not text.strip() or "\x00" in text or len(text.encode()) > MAX_STEER_BYTES:
        raise ValueError("Steering must contain between 1 and 4096 UTF-8 bytes of text")


def _row(db, workspace, turn, command):
    if has_steering_inbox(db):
        return db.execute(
            "SELECT * FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND command_id=?",
            (workspace, turn, command),
        ).fetchone()
    return None


def _receipt(db, row):
    step, attempt = row["step"], row["attempt_seq"]
    if attempt is None and not valid_steering_command_id(row["command_id"]):
        # A malformed legacy row is kept private and can never be admitted.
        return {field: row[field] for field in ("turn_id", "at", "position", "step", "attempt_seq")} | {
            "command_id": None, "state": "rejected", "reason": "invalid_command_id",
        }
    if db.execute("SELECT 1 FROM streams WHERE id=? AND category='darwin-interactive'", (row["turn_id"],)).fetchone():
        from wairu.sessions.darwin_steering import review_darwin_steering

        return review_darwin_steering(db, row)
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


def _target(db, workspace, turn):
    return db.execute(
        """SELECT s.tail,s.category,s.parent,json_type(e.body,'$.attached_steering')='true' AS attached,
                  json_type(e.body,'$.owner_steering')='true' AS owner,
                  json_type(e.body,'$.headless_steering')='true' AS headless,
                  json_type(e.body,'$.darwin_steering')='integer' AND json_extract(e.body,'$.darwin_steering')=1 AS darwin,
                  json_type(e.body,'$.editor_buffer_guard')='true' AS darwin_editor,
                  json_type(e.body,'$.darwin_owner_steering')='true' AS darwin_owner,
                  json_type(e.body,'$.darwin_attached_steering')='true' AS darwin_attached
           FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
           WHERE s.workspace=? AND s.id=? AND ((s.category='coding' AND e.kind='turn.opened')
               OR (s.category='darwin-interactive' AND e.kind='darwin.opened'))""",
        (workspace, turn),
    ).fetchone()


def attached_steering_at(db, workspace, turn):
    """Read the current cursor only when the native turn granted companion steering."""
    target = _target(db, workspace, turn)
    if target is None:
        return None
    if target["category"] == "darwin-interactive":
        from wairu.sessions.darwin_steering import DARWIN_TERMINAL

        granted = target["darwin"] and (target["darwin_editor"] or target["darwin_attached"])
        terminal = DARWIN_TERMINAL
    else:
        granted = target["attached"] if target["parent"] else target["headless"]
        terminal = _TERMINAL
        if granted and cancellation_requested_in(db, workspace, turn):
            return None
    return target["tail"] if granted and not db.execute(terminal, (turn,)).fetchone() else None


def queue_steering(journal, workspace, turn, command, at, text, *, headless=False, editor_parent=None):
    validate_steer_text(text)
    if not valid_steering_command_id(command):
        raise ValueError("Invalid steering command ID. Expected 32 lowercase hexadecimal characters.")
    owner = at is None
    with journal.transaction(write=True) as db:
        install_steering_inbox(db)
        target = _target(db, workspace, turn)
        darwin = target is not None and target["category"] == "darwin-interactive"
        if editor_parent is not None and (not darwin or not target["darwin_editor"] or target["parent"] != editor_parent):
            raise JournalConflict("The recorded turn belongs to another editor session")
        if darwin:
            from wairu.sessions.darwin_steering import DARWIN_TERMINAL, install_darwin_steering_guard

            granted = target["darwin_owner"] if owner else target["darwin_editor"] or target["darwin_attached"]
            if not target["darwin"] or not granted:
                raise JournalConflict("This Darwin turn does not accept steering at that address")
            install_darwin_steering_guard(db)
        elif headless and (target is None or owner or not target["headless"]):
            raise JournalConflict("Start this recorded headless turn with --allow-steering to accept corrections")
        elif not headless and (target is None or not (target["attached"] or (owner and target["owner"]))):
            raise JournalConflict("This recorded turn cannot accept owner steering" if owner else
                                  "The recorded owner has not enabled attached steering")
        if prior := _row(db, workspace, turn, command):
            if prior["text"] != text or (not owner and prior["at"] != at):
                raise JournalConflict("The steering command ID already names different input")
            return _receipt(db, prior)
        # The owning terminal supplies the exact turn from its running task.
        # Only companions need to supply a previously observed journal cursor.
        if owner:
            at = target["tail"]
        if target["tail"] != at or db.execute(DARWIN_TERMINAL if darwin else _TERMINAL, (turn,)).fetchone():
            raise JournalConflict("The selected turn ended before steering was queued" if owner else
                                  "Turn changed. Refresh before steering")
        if not darwin:
            require_no_cancel(db, workspace, turn, "attempt.started")
        position = db.execute(
            "SELECT coalesce(max(position),0)+1 FROM coding_turn_steering WHERE workspace=? AND turn_id=?",
            (workspace, turn),
        ).fetchone()[0]
        admitted = db.execute(
            f"SELECT count(*) FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND {_eligible_command_id()}",
            (workspace, turn),
        ).fetchone()[0]
        if admitted >= MAX_STEERS_PER_TURN:
            raise CoordinatorBusy("The turn reached its steering limit")
        db.execute("INSERT INTO coding_turn_steering VALUES (?,?,?,?,?,?,NULL,NULL)",
                   (workspace, turn, command, position, at, text))
        return _receipt(db, _row(db, workspace, turn, command))


def steering_status(db, workspace, turn, command, *, at=None, text_sha256=None):
    if row := _row(db, workspace, turn, command):
        if at is not None and (row["at"] != at or sha256(row["text"].encode()).hexdigest() != text_sha256):
            raise JournalConflict("The steering command ID already names different input")
        return _receipt(db, row)
    return None


def steering_receipts(journal, workspace, turn, *, through=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        if through is not None:
            row = db.execute("SELECT tail FROM streams WHERE workspace=? AND id=? AND category='coding'",
                             (workspace, turn)).fetchone()
            if row is None or row["tail"] != through:
                return None
        if not has_steering_inbox(db):
            return []
        return [_receipt(db, row) for row in db.execute(
            "SELECT * FROM coding_turn_steering WHERE workspace=? AND turn_id=? ORDER BY position",
            (workspace, turn),
        )]


def describe_steering(receipt):
    return {
        "queued": "Steering queued for the next model step",
        "admitted": "Steering included in the admitted request",
        "delivered": "Steering delivered",
        "unconfirmed": "Steering delivery unconfirmed",
        "undelivered": "Turn ended before steering was delivered",
        "rejected": "Rejected steering carries an invalid command ID",
    }[receipt["state"]]


def delivered_steering(db, workspace, turns, *, before_seq=None):
    """Return verified operator text before the selected terminal event, defaulting to turn closure."""
    if not turns or not has_steering_inbox(db):
        return {}
    joins, boundary, bindings = DELIVERED_STEERING_JOINS, "", (workspace, json.dumps(turns))
    if before_seq is not None:
        joins, boundary, bindings = _STEERING_SETTLEMENT_JOINS, "AND settled.seq<?", (*bindings, before_seq)
    rows = db.execute(f"""
        SELECT m.turn_id,m.command_id,m.text,settled.at AS timestamp
        FROM coding_turn_steering m {joins}
        WHERE m.workspace=? AND m.turn_id IN (SELECT value FROM json_each(?)) {boundary}
        ORDER BY m.turn_id,m.position
    """, bindings)
    delivered = {}
    for row in rows:
        entry = dict(row)
        delivered.setdefault(entry.pop("turn_id"), []).append(entry)
    return delivered


def _queued(db, workspace, turn):
    if has_steering_inbox(db):
        return [dict(row) for row in db.execute(
            f"SELECT command_id,text FROM coding_turn_steering "
            f"WHERE workspace=? AND turn_id=? AND attempt_seq IS NULL AND {_eligible_command_id()} ORDER BY position",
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
            f"SELECT 1 FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND attempt_seq IS NULL "
            f"AND {_eligible_command_id()} LIMIT 1",
            (receipts.workspace, receipts.id),
        ).fetchone() is not None


def bind_steering(db, receipts, step, selected):
    install_steering_inbox(db)
    if selected != _queued(db, receipts.workspace, receipts.id):
        raise SteeringAdvanced("Operator steering advanced before dispatch")
    if selected:
        db.executemany(
            "UPDATE coding_turn_steering SET step=?,attempt_seq=? "
            "WHERE workspace=? AND turn_id=? AND command_id=? AND attempt_seq IS NULL",
            [(step, receipts.tail + 1, receipts.workspace, receipts.id, row["command_id"]) for row in selected],
        )


def require_steering_drained(db, receipts):
    install_steering_inbox(db)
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
