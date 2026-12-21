"""Persist the staged identity of a recorded single-file write."""

import json
import sqlite3
from pathlib import Path

from wairu.plugins.patch_files import inspect_single_publication
from wairu.sessions.journal import contract_digest

UNCONFIRMED_PUBLICATION = "publication_unconfirmed"
UNCONFIRMED_PUBLICATION_MESSAGE = (
    "The target matches the proposed bytes, but Wairu could not confirm that its staged file was installed. "
    "Re-read the target before making another edit."
)
PRE_IMAGE_OBSERVED = "pre_image_observed"
PUBLICATION_FAILURES = {
    UNCONFIRMED_PUBLICATION: UNCONFIRMED_PUBLICATION_MESSAGE,
    PRE_IMAGE_OBSERVED: (
        "The target still matches the approved original revision. Publication remains unconfirmed. "
        "Re-read the target before proposing a fresh edit."
    ),
}
PUBLICATION_OUTCOMES = {"unconfirmed": UNCONFIRMED_PUBLICATION, "before": PRE_IMAGE_OBSERVED}
PUBLICATION_LABELS = {UNCONFIRMED_PUBLICATION: "publication unconfirmed", PRE_IMAGE_OBSERVED: "pre-image observed"}


class FilePublication:
    def __init__(self, journal, workspace, turn, token, proof):
        self.journal = journal
        self.workspace = str(workspace)
        self.turn = turn
        self.token = token
        self.path = Path(self.workspace, proof["path"])
        self.before = proof["before"]
        self.after = proof["after"]
        self.after_bytes = proof.get("size")
        self.binding = contract_digest({"path": str(self.path), "before": self.before, "after": self.after})

    def record(self, path, before, after, identity, *, before_bytes, after_bytes):
        if ((path, before, after) != (self.path, self.before, self.after)
                or self.after_bytes not in (None, after_bytes)):
            raise ValueError("The staged single-file image differs from its recorded approval")
        try:
            with self.journal.transaction(write=True) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS single_file_publications (
                    token TEXT PRIMARY KEY, workspace TEXT NOT NULL,
                    turn TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE,
                    binding TEXT NOT NULL, identity TEXT NOT NULL
                )""")
                db.execute("INSERT INTO single_file_publications VALUES (?, ?, ?, ?, ?)",
                           (self.token, self.workspace, self.turn, self.binding, json.dumps(identity)))
                db.execute("""CREATE TABLE IF NOT EXISTS single_file_publication_sizes (
                    token TEXT PRIMARY KEY REFERENCES single_file_publications(token) ON DELETE CASCADE,
                    before_bytes INTEGER, after_bytes INTEGER NOT NULL
                )""")
                db.execute("INSERT INTO single_file_publication_sizes VALUES (?, ?, ?)",
                           (self.token, before_bytes, after_bytes))
        except sqlite3.Error as exc:
            raise ValueError("Could not save the single-file publication evidence") from exc

    @staticmethod
    def _row(db, workspace, token):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='single_file_publications'").fetchone():
            return None
        return db.execute("""SELECT turn, binding, identity FROM single_file_publications
            WHERE workspace=? AND token=?""", (workspace, token)).fetchone()

    @classmethod
    def owner(cls, db, workspace, token):
        row = cls._row(db, workspace, token)
        return row["turn"] if row is not None else None

    def inspect(self, *, cleanup_stages: bool = True):
        with self.journal.transaction() as db:
            row = self._row(db, self.workspace, self.token)
            sizes = None
            if row is not None and db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='single_file_publication_sizes'"
            ).fetchone():
                sizes = db.execute("SELECT before_bytes, after_bytes FROM single_file_publication_sizes WHERE token=?",
                                   (self.token,)).fetchone()
        identity = None
        before = None if cleanup_stages else self.before
        before_bytes = None
        after_bytes = self.after_bytes
        if sizes is not None:
            before_bytes, after_bytes = sizes
            if (not self._valid_size(after_bytes) or self.after_bytes not in (None, after_bytes)
                    or (before_bytes is not None if self.before == "absent" else not self._valid_size(before_bytes))):
                raise ValueError("Invalid recorded single-file image sizes")
            before = self.before
        if row is not None:
            value = json.loads(row["identity"])
            if (row["turn"] != self.turn or row["binding"] != self.binding
                    or (value is not None and (
                        not isinstance(value, list) or len(value) != 4 or any(type(part) is not int for part in value)
                        or value[1] <= 0 or not 0 <= value[3] <= 0o7777
                    ))):
                raise ValueError("The saved single-file publication differs from the dispatch")
            if value is not None:
                identity = tuple(value)
        return inspect_single_publication(self.path, self.after, self.token, identity,
                                          before=before, before_bytes=before_bytes, after_bytes=after_bytes,
                                          cleanup_stages=cleanup_stages)

    @staticmethod
    def _valid_size(value):
        return type(value) is int and value >= 0
