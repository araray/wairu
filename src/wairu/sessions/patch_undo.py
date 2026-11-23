"""Private undo images for approved multi-file patches."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from threading import Event
from uuid import UUID, uuid5

from wairu.plugins.patch_files import PreparedFile, apply_prepared_files, inspect_patch_files
from wairu.sessions.journal import JournalWriter, SessionJournal, UninitializedJournal, contract_digest

PATCH_HISTORY_LIMIT = 20


class PatchUndo:
    def __init__(self, journal: SessionJournal, workspace: Path):
        self.journal = journal
        self.workspace = str(workspace)

    def claim(self):
        # Coordinate across terminals and headless writers in this workspace.
        lease_id = contract_digest({"patch_undo": self.workspace})[:32]
        return JournalWriter(self.journal, self.workspace, "", "patch_undo", lease_id).claim()

    def record(self, token: str, plan: tuple[PreparedFile, ...]) -> None:
        try:
            with self.journal.transaction(write=True) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_groups (
                    token TEXT PRIMARY KEY, workspace TEXT NOT NULL, recorded_ns INTEGER NOT NULL
                )""")
                db.execute("""CREATE INDEX IF NOT EXISTS patch_undo_recent
                    ON patch_undo_groups(workspace, recorded_ns DESC)""")
                db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_files (
                    token TEXT REFERENCES patch_undo_groups(token) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL, path TEXT NOT NULL,
                    pre_image BLOB, post_image BLOB NOT NULL, post_mode INTEGER NOT NULL,
                    PRIMARY KEY(token, ordinal)
                )""")
                db.execute("INSERT INTO patch_undo_groups VALUES (?, ?, ?)", (token, self.workspace, time.time_ns()))
                db.executemany(
                    "INSERT INTO patch_undo_files VALUES (?, ?, ?, ?, ?, ?)",
                    ((token, seq, str(edit.path), edit.before, edit.after, edit.post_mode) for seq, edit in enumerate(plan)),
                )
                db.execute("""DELETE FROM patch_undo_groups WHERE token IN (
                    SELECT token FROM patch_undo_groups WHERE workspace=?
                    ORDER BY recorded_ns DESC, rowid DESC LIMIT -1 OFFSET ?
                )""", (self.workspace, PATCH_HISTORY_LIMIT))
        except sqlite3.Error as exc:
            raise ValueError(f"Could not store undo images for the patch: {exc}") from exc

    def latest(self) -> tuple[str, int] | None:
        try:
            with self.journal.transaction() as db:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='patch_undo_groups'").fetchone():
                    return None
                row = db.execute("""SELECT token, recorded_ns FROM patch_undo_groups WHERE workspace=?
                    ORDER BY recorded_ns DESC, rowid DESC LIMIT 1""", (self.workspace,)).fetchone()
                return (row["token"], row["recorded_ns"]) if row else None
        except (FileNotFoundError, UninitializedJournal):
            return None

    def reverse(self, token: str, resolve) -> tuple[tuple[PreparedFile, ...], dict]:
        with self.journal.transaction() as db:
            rows = db.execute("""SELECT path, pre_image, post_image, post_mode
                FROM patch_undo_files JOIN patch_undo_groups USING(token)
                WHERE workspace=? AND token=? ORDER BY ordinal""", (self.workspace, token)).fetchall()
        if not rows:
            raise ValueError("The patch undo entry is no longer available")
        plan = tuple(PreparedFile(Path(row["path"]), row["post_image"], row["pre_image"], row["post_mode"]) for row in rows)
        for edit in plan:
            if resolve(str(edit.path), write=True) != edit.path:
                raise ValueError(f"The patch target path changed: {edit.path}")

        # The stable reverse name lets a retry discard matching staged copies
        # from a stopped undo while leaving forward staging in its own namespace.
        reverse_token = uuid5(UUID(hex=token), "undo").hex
        payload = apply_prepared_files(plan, reverse_token, resolve, Event(), resume=True)
        if payload["status"] == "applied":
            self.discard(token)
        return plan, payload

    def discard(self, token: str) -> None:
        with self.journal.transaction(write=True) as db:
            db.execute("DELETE FROM patch_undo_groups WHERE token=? AND workspace=?", (token, self.workspace))

    def apply(self, plan: tuple[PreparedFile, ...], token: str, resolve, stop: Event) -> dict:
        with self.claim():
            recorded = False

            def record(staged):
                nonlocal recorded
                self.record(token, staged)
                recorded = True

            payload = apply_prepared_files(plan, token, resolve, stop, on_staged=record)
            if recorded and payload["status"] == "stopped" and all(row["state"] == "before" for row in payload["files"]):
                self.discard(token)
            return payload

    def observe(self, proof: dict, resolve) -> list[dict]:
        with self.claim():
            return inspect_patch_files(proof["files"], proof["token"], resolve)
