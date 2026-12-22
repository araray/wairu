"""Private, unsent prompt snapshots for a single conversation."""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

from wairu.sessions.handoff_images import validate_draft_images
from wairu.sessions.journal import UninitializedJournal, contract_bytes
from wairu.sessions.turn_submissions import validate_prompt

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_MAX_PAYLOAD_BYTES = 96 << 20
_MAX_COLLECTION_BYTES = 512 << 20
_USAGE = "Use /draft [list [QUERY]|save NAME TEXT|restore NAME|drop NAME]. Use - to generate a name."


def parse_saved_draft_command(arguments):
    header, newline, body = arguments.lstrip(" \t").partition("\n")
    fields = header.split()
    if newline and len(fields) == 2 and fields[0].casefold() == "save":
        return "save", fields[1].lower(), body
    parts = arguments.split(maxsplit=2)
    if not parts or (parts[0].casefold() == "list" and len(parts) <= 2):
        return "list", parts[1].lower() if len(parts) == 2 else "", ""
    action = parts[0].casefold()
    if action == "save" and len(parts) == 3:
        return action, parts[1].lower(), parts[2]
    if len(parts) == 2 and action in {"restore", "drop"}:
        return action, parts[1].lower(), ""
    raise ValueError(_USAGE)


def _name(value):
    if not _NAME.fullmatch(value):
        raise ValueError("Use a name with 1 to 40 letters, digits, hyphens or underscores. Start with a letter or digit")
    return value


def _exists(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='saved_prompt_drafts'").fetchone() is not None


def _install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS saved_prompt_drafts (
        workspace TEXT NOT NULL, parent TEXT NOT NULL, name TEXT NOT NULL,
        saved_at TEXT NOT NULL, payload BLOB NOT NULL, digest TEXT NOT NULL, image_count INTEGER NOT NULL,
        PRIMARY KEY (workspace, parent, name)
    ) WITHOUT ROWID""")


def _setting(config, key, default, maximum):
    value = config.get(key, default)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"wairu.drafts.{key} must be an integer between 1 and {maximum}")
    return value


@dataclass(frozen=True)
class SavedDraft:
    name: str
    text: str
    images: tuple[dict, ...] = ()


def _validate_content(text, images):
    validate_prompt(text)
    if text.lstrip().startswith(("/", "!")) or any(
        (ord(char) < 32 and char not in "\t\n") or 127 <= ord(char) <= 159 for char in text
    ):
        raise ValueError("Park a chat prompt with displayable text")
    if any(not isinstance(image, dict) or set(image) != {"data", "media_type"} for image in images):
        raise ValueError("A saved draft needs a local copy of each image")
    validate_draft_images(images)


class ConversationDrafts:
    def __init__(self, journal, workspace, parent, config):
        self.journal, self.scope, self.config = journal, (workspace, parent), config

    def list(self, query):
        if query:
            _name(query)
        try:
            with self.journal.transaction() as db:
                if _exists(db):
                    return db.execute(
                        "SELECT name,image_count FROM saved_prompt_drafts WHERE workspace=? AND parent=? "
                        "AND instr(name,?)>0 ORDER BY saved_at DESC,name LIMIT 128", (*self.scope, query),
                    ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            pass
        return []

    def save(self, name, text, images):
        name = uuid4().hex[:12] if name == "-" else _name(name)
        _validate_content(text, images)
        payload = contract_bytes({"text": text, "images": list(images)})
        digest = sha256(payload).hexdigest()
        limit = _setting(self.config, "max_entries", 16, 128)
        quota = _setting(self.config, "max_saved_bytes", _MAX_PAYLOAD_BYTES, _MAX_COLLECTION_BYTES)
        with self.journal.transaction(write=True) as db:
            _install(db)
            old = db.execute("SELECT digest FROM saved_prompt_drafts WHERE workspace=? AND parent=? AND name=?",
                             (*self.scope, name)).fetchone()
            if old is not None:
                if old["digest"] == digest:
                    return name
                raise ValueError("That draft name is already in use. Choose another name or drop the saved copy first")
            count, used = db.execute(
                "SELECT count(*),COALESCE(sum(length(payload)),0) FROM saved_prompt_drafts WHERE workspace=? AND parent=?",
                self.scope,
            ).fetchone()
            if count >= limit or used + len(payload) > quota or len(payload) > _MAX_PAYLOAD_BYTES:
                raise ValueError("The conversation's saved drafts are full. Use /draft list and drop a saved copy or adjust the draft limits")
            db.execute("INSERT INTO saved_prompt_drafts VALUES (?,?,?,?,?,?,?)",
                       (*self.scope, name, datetime.now(timezone.utc).isoformat(), payload, digest, len(images)))
        return name

    def restore(self, name):
        name = _name(name)
        row = None
        try:
            with self.journal.transaction() as db:
                if _exists(db):
                    row = db.execute(
                        "SELECT payload,digest,image_count FROM saved_prompt_drafts WHERE workspace=? AND parent=? "
                        "AND name=? AND length(payload)<=?", (*self.scope, name, _MAX_PAYLOAD_BYTES),
                    ).fetchone()
        except (FileNotFoundError, UninitializedJournal):
            pass
        if row is None:
            raise ValueError("That saved draft is unavailable in this conversation. Use /draft list")
        try:
            payload = row["payload"]
            if not isinstance(payload, bytes) or sha256(payload).hexdigest() != row["digest"]:
                raise ValueError
            content = json.loads(payload)
            text, images = content["text"], tuple(content["images"])
            _validate_content(text, images)
            if len(images) != row["image_count"]:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ValueError("The saved draft failed its integrity check. The current draft was kept") from None
        return SavedDraft(name, text, images)

    def drop(self, name):
        name = _name(name)
        if self.journal.path.is_file():
            with self.journal.transaction(write=True) as db:
                if _exists(db) and db.execute(
                    "DELETE FROM saved_prompt_drafts WHERE workspace=? AND parent=? AND name=?", (*self.scope, name),
                ).rowcount:
                    return f"Dropped draft {name}"
        raise ValueError("That saved draft is unavailable in this conversation. Use /draft list")
