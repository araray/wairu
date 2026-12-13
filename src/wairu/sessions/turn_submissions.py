"""Durable local prompt inbox for a recorded interactive conversation."""

import json
from dataclasses import dataclass, field
from uuid import uuid4

from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    conversation_parent,
    conversation_tail,
    conversation_turn,
    pending_interactive_darwin_in,
)
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    UninitializedJournal,
    contract_bytes,
    contract_digest,
)

MAX_PROMPT_BYTES = 32 * 1024


@dataclass(frozen=True)
class TurnSubmission:
    command_id: str
    at: int
    turn_id: str
    text: str
    response_schema: dict | None = field(default=None, repr=False)
    include_darwin: bool = False


def _schema_exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_turn_submissions'",
    ).fetchone() is not None


def _install(db):
    if _schema_exists(db):
        return
    db.execute("""
        CREATE TABLE coding_turn_submissions (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, command_id TEXT NOT NULL,
            at INTEGER NOT NULL, turn_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
            text TEXT, state TEXT NOT NULL CHECK (state IN ('queued','admitted','superseded')),
            PRIMARY KEY (workspace,parent,command_id)
        ) WITHOUT ROWID
    """)
    db.execute("""
        CREATE UNIQUE INDEX coding_turn_submission_pending ON coding_turn_submissions(workspace,parent)
        WHERE state='queued'
    """)


def _find(db, workspace, parent, command_id):
    return db.execute(
        "SELECT * FROM coding_turn_submissions WHERE workspace=? AND parent=? AND command_id=?",
        (workspace, parent, command_id),
    ).fetchone()


def _mixed(db, turn_id):
    if not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_turn_submission_mixed'",
    ).fetchone():
        return False
    return db.execute("SELECT 1 FROM coding_turn_submission_mixed WHERE turn_id=?", (turn_id,)).fetchone() is not None


def _tail(db, workspace, parent, *, include_darwin):
    if not include_darwin and db.execute(
        "SELECT 1 FROM streams WHERE workspace=? AND parent=? AND category=? LIMIT 1",
        (workspace, parent, INTERACTIVE_DARWIN_RECORDING),
    ).fetchone():
        return None
    return conversation_tail(db, workspace, parent, include_darwin=include_darwin)


def _install_schemas(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS coding_turn_submission_schemas (
            turn_id TEXT PRIMARY KEY REFERENCES coding_turn_submissions(turn_id),
            sha256 TEXT NOT NULL, record TEXT
        ) WITHOUT ROWID
    """)
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS clear_admitted_submission_schema
        AFTER UPDATE OF state ON coding_turn_submissions WHEN NEW.state<>'queued'
        BEGIN UPDATE coding_turn_submission_schemas SET record=NULL WHERE turn_id=NEW.turn_id; END
    """)


def _saved_schema(db, turn_id):
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='coding_turn_submission_schemas' AND type='table'").fetchone():
        return db.execute("SELECT sha256,record FROM coding_turn_submission_schemas WHERE turn_id=?", (turn_id,)).fetchone()
    return None


def submission_digest(at, text, schema_sha256=None, *, include_darwin=False):
    return contract_digest({
        "at": at, "text": text,
        **({"response_schema_sha256": schema_sha256} if schema_sha256 else {}),
        **({"include_darwin": True} if include_darwin else {}),
    })


def _schema_record(schema):
    if schema is None:
        return None
    record = json.loads(schema["record"]) if schema["record"] is not None else None
    if not isinstance(record, dict) or record.get("sha256") != schema["sha256"]:
        raise JournalConflict("The queued response schema could not be verified")
    return record


def _receipt(db, workspace, parent, row):
    state = row["state"]
    mixed = _mixed(db, row["turn_id"])
    if state == "queued" and row["at"] != _tail(db, workspace, parent, include_darwin=mixed):
        state = "superseded"
    schema = _saved_schema(db, row["turn_id"])
    return {
        "command_id": row["command_id"], "at": row["at"],
        "turn_id": row["turn_id"], "state": state,
        **({"include_darwin": True} if mixed else {}),
        **({"response_schema_sha256": schema["sha256"]} if schema is not None else {}),
    }


def validate_prompt(text):
    if (
        not isinstance(text, str) or not text.strip()
        or "\x00" in text or len(text.encode("utf-8")) > MAX_PROMPT_BYTES
    ):
        raise ValueError("Prompt must contain between 1 and 32768 UTF-8 bytes of text")


def _pending_turn(db, workspace, parent):
    from wairu.sessions.coding_receipts import pending_interactive_in

    return pending_interactive_in(db, workspace, parent) or pending_interactive_darwin_in(db, workspace, parent)


def submission_target(journal, workspace, anchor):
    """Read the native mixed inbox and most recently admitted turn at one cursor."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        parent = conversation_parent(db, workspace, anchor, include_darwin=True)
        if parent is None:
            return None
        latest = conversation_turn(db, workspace, parent, include_darwin=True)["id"]
        at = conversation_tail(db, workspace, parent, include_darwin=True)
        seq = db.execute("SELECT max(seq) FROM events WHERE stream=?", (latest,)).fetchone()[0]
        if _pending_turn(db, workspace, parent):
            state = "busy"
        elif queued_submission_in(db, workspace, parent):
            state = "queued"
        else:
            state = "ready"
        return {"anchor_turn_id": anchor, "turn_id": latest, "at": at, "seq": seq, "state": state}


def queue_submission(journal, workspace, parent, command_id, at, text, *, response_schema=None, include_darwin=False):
    # A retry can return the original receipt even after the conversation has
    # advanced, and the prompt can be erased once it has been admitted.
    validate_prompt(text)
    digest = submission_digest(at, text, response_schema.digest if response_schema else None, include_darwin=include_darwin)
    with journal.transaction(write=True) as db:
        _install(db)
        if existing := _find(db, workspace, parent, command_id):
            if existing["digest"] != digest:
                raise JournalConflict("Command ID already used for different prompt, position or response schema")
            return _receipt(db, workspace, parent, existing)
        tail = _tail(db, workspace, parent, include_darwin=include_darwin)
        if tail is None:
            raise JournalConflict("Attach with mixed history before submitting to this conversation")
        if tail != at:
            raise JournalConflict("Conversation advanced. Refresh before submitting")
        if _pending_turn(db, workspace, parent):
            raise CoordinatorBusy("Wait for the recorded turn to settle")
        if row := _queued_row(db, workspace, parent):
            if _receipt(db, workspace, parent, row)["state"] == "queued":
                raise CoordinatorBusy("A prompt is already queued for this conversation")
            _supersede(db, workspace, parent)
        turn_id = uuid4().hex
        db.execute(
            "INSERT INTO coding_turn_submissions VALUES (?,?,?,?,?,?,?,'queued')",
            (workspace, parent, command_id, at, turn_id, digest, text),
        )
        if include_darwin:
            db.execute("""CREATE TABLE IF NOT EXISTS coding_turn_submission_mixed (
                turn_id TEXT PRIMARY KEY REFERENCES coding_turn_submissions(turn_id)
            ) WITHOUT ROWID""")
            db.execute("INSERT INTO coding_turn_submission_mixed VALUES (?)", (turn_id,))
        if response_schema is not None:
            _install_schemas(db)
            db.execute("INSERT INTO coding_turn_submission_schemas VALUES (?,?,?)",
                       (turn_id, response_schema.digest, contract_bytes(response_schema.record).decode()))
        return _receipt(db, workspace, parent, _find(db, workspace, parent, command_id))


def submission_status(journal, workspace, parent, command_id, *, include_darwin=False, digest=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        if _schema_exists(db) and (row := _find(db, workspace, parent, command_id)):
            if _mixed(db, row["turn_id"]) != include_darwin:
                return None
            if digest is not None and row["digest"] != digest:
                raise JournalConflict("The recorded submission does not match the original draft")
            return _receipt(db, workspace, parent, row)
        return None


def _queued_row(db, workspace, parent):
    return db.execute(
        "SELECT * FROM coding_turn_submissions WHERE workspace=? AND parent=? AND state='queued'",
        (workspace, parent),
    ).fetchone()


def _supersede(db, workspace, parent):
    db.execute(
        "UPDATE coding_turn_submissions SET state='superseded',text=NULL WHERE workspace=? AND parent=? AND state='queued'",
        (workspace, parent),
    )


def queued_submission_in(db, workspace, parent):
    if _schema_exists(db) and (row := _queued_row(db, workspace, parent)):
        mixed = _mixed(db, row["turn_id"])
        if row["at"] == _tail(db, workspace, parent, include_darwin=mixed):
            return row
    return None


def next_submission(journal, workspace, parent, *, engine="lite"):
    """Read the one ready prompt. Native admission performs the claim."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if row := queued_submission_in(db, workspace, parent):
                mixed = _mixed(db, row["turn_id"])
                if engine == "darwin" and not mixed:
                    return None
                schema = _saved_schema(db, row["turn_id"])
                return TurnSubmission(
                    row["command_id"], row["at"], row["turn_id"], row["text"], _schema_record(schema), include_darwin=mixed,
                )
    except (FileNotFoundError, UninitializedJournal):
        pass
    return None


def bind_submission(db, workspace, parent, turn_id, display_prompt, submission, *, response_schema=None):
    """Run inside turn.opened admission so either both receipts commit or neither does."""
    if submission is None:
        if _schema_exists(db):
            _supersede(db, workspace, parent)
        return
    row = _find(db, workspace, parent, submission.command_id) if _schema_exists(db) else None
    schema = _saved_schema(db, turn_id) if row is not None else None
    mixed = _mixed(db, turn_id)
    if (
        row is None or row["state"] != "queued" or row["turn_id"] != turn_id
        or row["at"] != submission.at or row["text"] != display_prompt or row["text"] != submission.text
        or mixed != submission.include_darwin or row["at"] != _tail(db, workspace, parent, include_darwin=mixed)
        or row["digest"] != submission_digest(submission.at, submission.text, schema["sha256"] if schema else None,
                                               include_darwin=mixed)
    ):
        raise JournalConflict("The queued prompt changed or was superseded")
    if schema is not None and _schema_record(schema) != response_schema:
        raise JournalConflict("The queued response schema differs from the admitted turn")
    db.execute(
        "UPDATE coding_turn_submissions SET state='admitted',text=NULL "
        "WHERE workspace=? AND parent=? AND command_id=?",
        (workspace, parent, submission.command_id),
    )


def verify_darwin_submission(db, workspace, parent, turn, command, prompt, *, response_schema=None):
    row = _find(db, workspace, parent, command) if _schema_exists(db) else None
    schema = _saved_schema(db, turn)
    if (row is None or row["state"] != "admitted" or row["turn_id"] != turn or not _mixed(db, turn)
            or (schema is not None and (response_schema or {}).get("sha256") != schema["sha256"])
            or row["digest"] != submission_digest(row["at"], prompt, schema["sha256"] if schema else None,
                                                  include_darwin=True)):
        raise ValueError("The recorded Darwin prompt differs from its companion submission.")
