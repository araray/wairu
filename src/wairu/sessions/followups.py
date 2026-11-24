"""Private FIFO of explicitly submitted next-turn prompts."""

import json
from dataclasses import dataclass
from uuid import UUID

from wairu.sessions.handoff_images import validate_draft_images
from wairu.sessions.journal import (
    JournalConflict,
    UninitializedJournal,
    contract_bytes,
    contract_digest,
)
from wairu.sessions.turn_submissions import validate_prompt

MAX_FOLLOWUPS = 16


@dataclass(frozen=True)
class Followup:
    turn_id: str
    text: str
    state: str = "queued"
    image_count: int = 0


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_followups'",
    ).fetchone() is not None


def _entries(db, workspace, parent):
    count, join = ("COALESCE(i.count, 0)", "LEFT JOIN coding_followup_images i ON i.turn_id=f.turn_id") if (
        _has_images(db)
    ) else ("0", "")
    return [Followup(**dict(row)) for row in db.execute(
        f"SELECT f.turn_id,f.text,f.state,{count} AS image_count FROM coding_followups f {join} "
        "WHERE f.workspace=? AND f.parent=? AND f.state IN ('queued','paused') ORDER BY f.position",
        (workspace, parent),
    )]


def _has_images(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_followup_images'",
    ).fetchone() is not None


def _drop_images(db, turn_id):
    if _has_images(db):
        db.execute("DELETE FROM coding_followup_images WHERE turn_id=?", (turn_id,))


def _submission(text, images):
    # Preserve the receipt of a text-only entry across journal versions.
    return {"text": text, **({"images": list(images)} if images else {})}


def _install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS coding_followups (
        position INTEGER PRIMARY KEY, workspace TEXT NOT NULL, parent TEXT NOT NULL,
        turn_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL, text TEXT,
        state TEXT NOT NULL CHECK (state IN ('queued','paused','admitted','removed'))
    )""")
    db.execute("""CREATE INDEX IF NOT EXISTS coding_followups_pending
        ON coding_followups(workspace,parent,position) WHERE state IN ('queued','paused')""")


def pause_followups(db, workspace, parent):
    if _exists(db):
        db.execute(
            "UPDATE coding_followups SET state='paused' WHERE workspace=? AND parent=? AND state='queued'",
            (workspace, parent),
        )


def select_followup(entries, identifier):
    matches = [entry for entry in entries if identifier and entry.turn_id.startswith(identifier.lower())]
    if len(matches) != 1:
        raise ValueError("Choose an unambiguous queued turn ID from /queue")
    return matches[0]


def parse_queue_command(arguments):
    parts = arguments.lower().split()
    if not parts:
        return "list", ""
    if parts in (["list"], ["pause"], ["resume"]):
        return parts[0], ""
    if len(parts) == 2 and parts[0] == "remove":
        return "remove", parts[1]
    raise ValueError("Use /queue [list|pause|resume|remove ID]")


def format_followups(entries):
    if not entries:
        return "No follow-ups waiting."
    state = "paused" if entries[0].state == "paused" else "waiting"
    lines = [f"Follow-ups · {state}"]
    for entry in entries:
        preview = " ".join(entry.text.split())
        preview = "".join(char for char in preview if char.isprintable())
        image_count = (
            f" · {entry.image_count} {'image' if entry.image_count == 1 else 'images'}" if entry.image_count else ""
        )
        lines.append(f"{entry.turn_id[:8]}  {preview[:120]}" + ("…" if len(preview) > 120 else "") + image_count)
    return "\n".join(lines)


class ConversationFollowups:
    def __init__(self, journal, workspace, parent):
        self.journal, self.scope = journal, (workspace, parent)

    def entries(self):
        try:
            with self.journal.transaction() as db:
                return _entries(db, *self.scope) if _exists(db) else []
        except (FileNotFoundError, UninitializedJournal):
            return []

    def add(self, turn_id, text, images=()):
        turn_id = UUID(turn_id).hex
        validate_prompt(text)
        validate_draft_images(images)
        digest = contract_digest(_submission(text, images))
        with self.journal.transaction(write=True) as db:
            _install(db)
            prior = db.execute(
                "SELECT workspace,parent,digest FROM coding_followups WHERE turn_id=?", (turn_id,),
            ).fetchone()
            if prior is not None:
                if (*self.scope, digest) != tuple(prior):
                    raise JournalConflict("Follow-up ID is already bound to a different submission")
            else:
                entries = _entries(db, *self.scope)
                if len(entries) >= MAX_FOLLOWUPS:
                    raise ValueError(f"The queue holds at most {MAX_FOLLOWUPS} follow-ups")
                state = entries[0].state if entries else "queued"
                db.execute(
                    "INSERT INTO coding_followups(workspace,parent,turn_id,digest,text,state) VALUES (?,?,?,?,?,?)",
                    (*self.scope, turn_id, digest, text, state),
                )
                if images:
                    db.execute("""CREATE TABLE IF NOT EXISTS coding_followup_images (
                        turn_id TEXT PRIMARY KEY REFERENCES coding_followups(turn_id),
                        count INTEGER NOT NULL, body BLOB NOT NULL
                    ) WITHOUT ROWID""")
                    db.execute("INSERT INTO coding_followup_images VALUES (?,?,?)",
                               (turn_id, len(images), contract_bytes({"images": list(images)})))
            return _entries(db, *self.scope)

    def images_for(self, selected):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            pending = _entries(db, *self.scope) if _exists(db) else []
            if not pending or pending[0] != selected or selected.state != "queued":
                raise JournalConflict("The follow-up is no longer ready")
            payload = db.execute("SELECT body FROM coding_followup_images WHERE turn_id=?", (selected.turn_id,)).fetchone() if (
                selected.image_count
            ) else None
            images = json.loads(payload["body"])["images"] if payload else []
            _verify_submission(db, selected, selected.text, images)
        return images

    def update(self, action, identifier=""):
        if action == "list":
            return self.entries()
        with self.journal.transaction(write=True) as db:
            entries = _entries(db, *self.scope) if _exists(db) else []
            if action == "remove":
                selected = select_followup(entries, identifier)
                db.execute("UPDATE coding_followups SET state='removed',text=NULL WHERE turn_id=?", (selected.turn_id,))
                _drop_images(db, selected.turn_id)
            elif action == "pause":
                pause_followups(db, *self.scope)
            elif entries and action == "resume":
                db.execute(
                    "UPDATE coding_followups SET state='queued' WHERE workspace=? AND parent=? AND state='paused'",
                    self.scope,
                )
            return _entries(db, *self.scope) if entries else []


def _verify_submission(db, selected, text, images):
    row = db.execute("SELECT digest FROM coding_followups WHERE turn_id=?", (selected.turn_id,)).fetchone()
    if selected.image_count != len(images) or row["digest"] != contract_digest(_submission(text, images)):
        raise JournalConflict("The follow-up does not match its archived submission")


def bind_followup(db, workspace, parent, turn_id, display_prompt, selected, images=()):
    """Claim the reviewed FIFO head in the transaction that opens its native turn."""
    pending = _entries(db, workspace, parent) if _exists(db) else []
    if (
        not pending or pending[0] != selected or selected.state != "queued"
        or selected.turn_id != turn_id or selected.text != display_prompt
    ):
        raise JournalConflict("The follow-up changed, was paused, or is no longer first in the queue")
    _verify_submission(db, selected, display_prompt, images)
    db.execute("UPDATE coding_followups SET state='admitted',text=NULL WHERE turn_id=?", (turn_id,))
    _drop_images(db, turn_id)
