"""Owner-selected persona deliveries at recorded assistant request boundaries."""

import json

from wairu.sessions.journal import JournalConflict
from wairu.sessions.participant_guidance import render_participant_guidance, validate_reply_inputs
from wairu.sessions.turn_cancellation import require_no_cancel


class ParticipantInputAdvanced(JournalConflict):
    """The conversation inbox changed before the request was committed."""


def install_participant_inbox(db):
    db.execute("""CREATE TABLE IF NOT EXISTS coding_participant_inbox (
                  turn TEXT NOT NULL, reply TEXT NOT NULL, position INTEGER NOT NULL,
                  body TEXT NOT NULL, attempt INTEGER,
                  PRIMARY KEY (turn,reply), UNIQUE (turn,position)
                  ) WITHOUT ROWID""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS protect_coding_participant_inbox BEFORE INSERT ON events
                  WHEN (NEW.kind='attempt.started' AND json_type(NEW.body,'$.participant_input') IS NULL AND EXISTS (
                      SELECT 1 FROM events WHERE stream=NEW.stream AND seq=1
                      AND json_type(body,'$.participant_guidance.live')='object'
                  )) OR (NEW.kind='turn.closed' AND EXISTS (
                      SELECT 1 FROM coding_participant_inbox WHERE turn=NEW.stream AND attempt IS NULL
                  )) BEGIN SELECT RAISE(ABORT,'Live participant input requires a compatible turn owner'); END""")


def require_live_target(db, workspace, conversation, turn):
    if not turn:
        raise ValueError("Use /participants use --live QUESTION to start a live advice turn.")
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='coding'
                        AND json_type(e.body,'$.participant_guidance.live')='object'
                        AND NOT EXISTS (SELECT 1 FROM events WHERE stream=s.id AND
                        kind IN ('turn.closed','turn.cancelled','archive.requested','turn.archived'))""",
                     (turn, workspace, conversation)).fetchone()
    if row is None:
        raise ValueError("The selected live advice turn is unavailable in this conversation.")
    require_no_cancel(db, workspace, turn, "attempt.started")
    return json.loads(row["body"])["participant_guidance"]["live"]


def live_target(journal, workspace, conversation):
    from wairu.sessions.coding_receipts import pending_interactive_in

    with journal.transaction() as db:
        db.execute("BEGIN")
        turn = pending_interactive_in(db, workspace, conversation)
        require_live_target(db, workspace, conversation, turn)
        return turn


def enqueue_participant_input(db, workspace, conversation, turn, replies):
    limits = require_live_target(db, workspace, conversation, turn)
    validate_reply_inputs(replies)
    existing = _inbox(db, turn)
    previous = {row["request_id"]: row for row in existing}
    fresh = []
    for reply in replies:
        if reply["request_id"] not in previous:
            fresh.append(reply)
        elif previous[reply["request_id"]] != reply:
            raise ValueError("A queued participant reply has different recorded content.")
    combined = [*existing, *fresh]
    if (len(combined) > limits["max_replies"] or
            len(render_participant_guidance({"replies": combined}).encode()) > limits["max_bytes"]):
        raise ValueError("The live turn reached its participant reply allowance.")
    db.executemany("INSERT INTO coding_participant_inbox VALUES (?,?,?,?,NULL)", [
        (turn, row["request_id"], number, json.dumps(row, ensure_ascii=False))
        for number, row in enumerate(fresh, len(existing) + 1)
    ])
    return len(fresh)


def _inbox(db, turn, *, pending=False):
    predicate = "AND attempt IS NULL" if pending else ""
    return [json.loads(row["body"]) for row in db.execute(
        f"SELECT body FROM coding_participant_inbox WHERE turn=? {predicate} ORDER BY position", (turn,),
    )]


def queued_participant_input(receipts):
    with receipts.journal.transaction() as db:
        return _inbox(db, receipts.id, pending=True)


def bind_participant_input(db, receipts, selected):
    if selected != _inbox(db, receipts.id, pending=True):
        raise ParticipantInputAdvanced("Participant advice arrived before dispatch")
    db.executemany("UPDATE coding_participant_inbox SET attempt=? WHERE turn=? AND reply=? AND attempt IS NULL",
                   [(receipts.tail + 1, receipts.id, row["request_id"]) for row in selected])


def require_participant_input_drained(db, receipts):
    if _inbox(db, receipts.id, pending=True):
        raise ParticipantInputAdvanced("Participant advice arrived before turn closure")
