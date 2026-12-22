"""Private queue of explicitly submitted next-turn prompts."""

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


@dataclass(frozen=True)
class FollowupSnapshot:
    entries: tuple[Followup, ...] = ()
    held: bool = False

    @property
    def paused(self):
        return self.held or bool(self.entries and self.entries[0].state == "paused")

    def require(self, expected):
        if self != expected:
            raise JournalConflict("The follow-up queue changed. Review the current list and try again.")


class StaleFollowup(JournalConflict):
    """The selected entry can no longer start as reviewed."""


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_followups'",
    ).fetchone() is not None


def _entries(db, workspace, parent):
    count, join = ("COALESCE(i.count, 0)", "LEFT JOIN coding_followup_images i ON i.turn_id=f.turn_id") if (
        _has_images(db)
    ) else ("0", "")
    state = """CASE WHEN EXISTS (SELECT 1 FROM coding_followup_holds h WHERE h.workspace=f.workspace AND h.parent=f.parent)
               THEN 'paused' ELSE f.state END""" if _has_holds(db) else "f.state"
    return [Followup(**dict(row)) for row in db.execute(
        f"SELECT f.turn_id,f.text,{state} AS state,{count} AS image_count FROM coding_followups f {join} "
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


def _prepare_submission(turn_id, text, images):
    turn_id = UUID(turn_id).hex
    validate_followup_prompt(text)
    validate_draft_images(images)
    return turn_id, text, images, contract_digest(_submission(text, images))


def _install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS coding_followups (
        position INTEGER PRIMARY KEY, workspace TEXT NOT NULL, parent TEXT NOT NULL,
        turn_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL, text TEXT,
        state TEXT NOT NULL CHECK (state IN ('queued','paused','admitted','removed'))
    )""")
    db.execute("""CREATE INDEX IF NOT EXISTS coding_followups_pending
        ON coding_followups(workspace,parent,position) WHERE state IN ('queued','paused')""")


def _has_holds(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_followup_holds'").fetchone() is not None


def _held(db, workspace, parent):
    return _has_holds(db) and db.execute(
        "SELECT 1 FROM coding_followup_holds WHERE workspace=? AND parent=?", (workspace, parent),
    ).fetchone() is not None


def pause_followups(db, workspace, parent, *, hold=False):
    if hold:
        db.execute("""CREATE TABLE IF NOT EXISTS coding_followup_holds (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, PRIMARY KEY(workspace,parent)
        ) WITHOUT ROWID""")
        db.execute("INSERT OR IGNORE INTO coding_followup_holds VALUES (?,?)", (workspace, parent))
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
    head = arguments.split(maxsplit=1)
    if not head:
        return "list", "", None
    action = head[0].casefold()
    if action == "add":
        if len(head) == 1:
            raise ValueError("Use /queue add TEXT to add a follow-up.")
        return "add", "", head[1]
    parts = arguments.split(maxsplit=2)
    if len(parts) == 1 and action in {"list", "manage", "pause", "resume"}:
        return action, "", None
    if len(parts) == 2 and action == "remove":
        return action, parts[1], None
    if action == "edit" and len(parts) >= 2:
        return action, parts[1], parts[2] if len(parts) == 3 else None
    if action == "move" and len(parts) == 3:
        position = parts[2].strip()
        if not (position.isascii() and position.isdecimal() and len(position) <= 2
                and 1 <= int(position) <= MAX_FOLLOWUPS):
            raise ValueError(f"Use a queue position from 1 to {MAX_FOLLOWUPS}.")
        return action, parts[1], int(position)
    raise ValueError("Use /queue [list|manage|add TEXT|pause|resume|remove ID|move ID POSITION|edit ID [TEXT]]")


def validate_followup_prompt(text):
    validate_prompt(text)
    if text.lstrip().startswith("/"):
        raise ValueError("Enter a chat prompt for the follow-up.")


def edited_followup(entries, selected, text):
    validate_followup_prompt(text)
    entry = select_followup(entries, selected.turn_id if isinstance(selected, Followup) else selected)
    if isinstance(selected, Followup) and selected != entry:
        raise JournalConflict("The queued prompt changed. Open it again to edit.")
    return entry


def move_followup(entries, identifier, position):
    entry = select_followup(entries, identifier)
    if type(position) is not int or not 1 <= position <= len(entries):
        raise ValueError(f"Use a queue position from 1 to {len(entries)}.")
    ordered = [item for item in entries if item != entry]
    ordered.insert(position - 1, entry)
    return ordered


def format_followups(entries, *, held=False):
    if not entries:
        return "Follow-ups paused · queue is empty." if held else "No follow-ups waiting."
    state = "paused" if entries[0].state == "paused" else "waiting"
    lines = [f"Follow-ups · {state}"]
    for number, entry in enumerate(entries, 1):
        preview = " ".join(entry.text.split())
        preview = "".join(char for char in preview if char.isprintable())
        image_count = (
            f" · {entry.image_count} {'image' if entry.image_count == 1 else 'images'}" if entry.image_count else ""
        )
        lines.append(f"{number}. {entry.turn_id[:8]}  {preview[:120]}" + ("…" if len(preview) > 120 else "") + image_count)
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

    def held(self):
        try:
            with self.journal.transaction() as db:
                return _held(db, *self.scope)
        except (FileNotFoundError, UninitializedJournal):
            return False

    def snapshot(self):
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                entries = tuple(_entries(db, *self.scope)) if _exists(db) else ()
                return FollowupSnapshot(entries, _held(db, *self.scope))
        except (FileNotFoundError, UninitializedJournal):
            return FollowupSnapshot()

    def add(self, turn_id, text, images=()):
        prepared = _prepare_submission(turn_id, text, images)
        with self.journal.transaction(write=True) as db:
            _install(db)
            self._add(db, *prepared)
            return _entries(db, *self.scope)

    def adopt_live(self, snapshot, images):
        """Save an already submitted live FIFO before changing its owner."""
        prepared = []
        for entry in snapshot.entries:
            selection = images.get(entry.turn_id, ())
            if len(selection) != entry.image_count:
                raise JournalConflict("The live follow-up is missing its staged images")
            prepared.append(_prepare_submission(entry.turn_id, entry.text, selection))
        with self.journal.transaction(write=True) as db:
            _install(db)
            for submission in prepared:
                self._add(db, *submission)
            if snapshot.paused:
                pause_followups(db, *self.scope, hold=snapshot.held)
            return _entries(db, *self.scope)

    def _add(self, db, turn_id, text, images, digest):
        prior = db.execute(
            "SELECT workspace,parent,digest FROM coding_followups WHERE turn_id=?", (turn_id,),
        ).fetchone()
        if prior is not None:
            if (*self.scope, digest) != tuple(prior):
                raise JournalConflict("Follow-up ID is already bound to a different submission")
            return
        entries = _entries(db, *self.scope)
        if len(entries) >= MAX_FOLLOWUPS:
            raise ValueError(f"The queue holds at most {MAX_FOLLOWUPS} follow-ups")
        state = entries[0].state if entries else ("paused" if _held(db, *self.scope) else "queued")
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

    def images_for(self, selected):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            pending = _entries(db, *self.scope) if _exists(db) else []
            if not pending or pending[0] != selected or selected.state != "queued":
                raise StaleFollowup("The follow-up is no longer ready")
            images = _saved_images(db, selected)
            _verify_submission(db, selected, selected.text, images)
        return images

    def edit(self, selected, text):
        return list(self.edit_snapshot(selected, text).entries)

    def edit_snapshot(self, selected, text):
        with self.journal.transaction(write=True) as db:
            entries = _entries(db, *self.scope) if _exists(db) else []
            entry = edited_followup(entries, selected, text)
            images = _saved_images(db, entry)
            _verify_submission(db, entry, entry.text, images)
            digest = contract_digest(_submission(text, images))
            db.execute("UPDATE coding_followups SET text=?,digest=? WHERE turn_id=?", (text, digest, entry.turn_id))
            return FollowupSnapshot(tuple(_entries(db, *self.scope)), _held(db, *self.scope))

    def update(self, action, identifier="", value=None, *, hold=True, expected=None):
        if action == "list":
            return self.entries()
        if action == "edit":
            return self.edit(identifier, value)
        with self.journal.transaction(write=True) as db:
            entries = _entries(db, *self.scope) if _exists(db) else []
            if expected is not None:
                FollowupSnapshot(tuple(entries), _held(db, *self.scope)).require(expected)
            if action == "remove":
                selected = select_followup(entries, identifier)
                db.execute("UPDATE coding_followups SET state='removed',text=NULL WHERE turn_id=?", (selected.turn_id,))
                _drop_images(db, selected.turn_id)
            elif action == "move":
                ordered = move_followup(entries, identifier, value)
                if ordered != entries:
                    positions = [row[0] for row in db.execute(
                        "SELECT position FROM coding_followups WHERE workspace=? AND parent=? "
                        "AND state IN ('queued','paused') ORDER BY position", self.scope,
                    )]
                    # Vacate the positive positions before reusing them. Image rows keep their turn IDs.
                    db.executemany("UPDATE coding_followups SET position=-position WHERE turn_id=?",
                                   ((entry.turn_id,) for entry in entries))
                    db.executemany("UPDATE coding_followups SET position=? WHERE turn_id=?",
                                   ((slot, entry.turn_id) for slot, entry in zip(positions, ordered, strict=True)))
            elif action == "pause":
                pause_followups(db, *self.scope, hold=hold)
            elif action == "resume":
                if _has_holds(db):
                    db.execute("DELETE FROM coding_followup_holds WHERE workspace=? AND parent=?", self.scope)
                if entries:
                    db.execute(
                        "UPDATE coding_followups SET state='queued' WHERE workspace=? AND parent=? AND state='paused'",
                        self.scope,
                    )
            return _entries(db, *self.scope) if entries else []


def _saved_images(db, entry):
    if not entry.image_count:
        return []
    payload = db.execute("SELECT body FROM coding_followup_images WHERE turn_id=?", (entry.turn_id,)).fetchone()
    return json.loads(payload["body"])["images"] if payload else []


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
        raise StaleFollowup("The follow-up changed, was paused, or is no longer first in the queue")
    _verify_submission(db, selected, display_prompt, images)
    db.execute("UPDATE coding_followups SET state='admitted',text=NULL WHERE turn_id=?", (turn_id,))
    _drop_images(db, turn_id)
