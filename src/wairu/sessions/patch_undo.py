"""Private undo images for approved multi-file patches."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from threading import Event
from uuid import UUID, uuid5

from wairu.plugins.patch_files import PreparedFile, apply_prepared_files, inspect_patch_files
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import (
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
)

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
                db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_images (
                    token TEXT REFERENCES patch_undo_groups(token) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL, path TEXT NOT NULL,
                    pre_image BLOB, post_image BLOB, pre_mode INTEGER, post_mode INTEGER, move_to TEXT,
                    PRIMARY KEY(token, ordinal)
                )""")
                db.execute("INSERT INTO patch_undo_groups VALUES (?, ?, ?)", (token, self.workspace, time.time_ns()))
                db.executemany(
                    "INSERT INTO patch_undo_images VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ((token, seq, str(edit.path), edit.before, edit.after, edit.mode,
                      edit.post_mode if edit.after is not None else None,
                      str(edit.move_to) if edit.move_to is not None else None) for seq, edit in enumerate(plan)),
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

    def inverse_plan(self, token: str, resolve, *, approved=None) -> tuple[PreparedFile, ...]:
        with self.journal.transaction() as db:
            tables = {row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            rows = []
            if "patch_undo_images" in tables:
                rows = db.execute("""SELECT path, pre_image, post_image, pre_mode, post_mode, move_to
                    FROM patch_undo_images JOIN patch_undo_groups USING(token)
                    WHERE workspace=? AND token=? ORDER BY ordinal""", (self.workspace, token)).fetchall()
            if not rows and "patch_undo_files" in tables:
                rows = db.execute("""SELECT path, pre_image, post_image, post_mode,
                    CASE WHEN pre_image IS NOT NULL THEN post_mode END AS pre_mode, NULL AS move_to
                    FROM patch_undo_files JOIN patch_undo_groups USING(token)
                    WHERE workspace=? AND token=? ORDER BY ordinal""", (self.workspace, token)).fetchall()
        if not rows:
            raise ValueError("The patch undo entry is no longer available")
        if approved is not None:
            self._check_images(rows, approved)
        move_sources = {row["move_to"]: Path(row["path"]) for row in rows if row["move_to"] is not None}
        inverse = [PreparedFile(Path(row["path"]), row["post_image"], row["pre_image"], row["post_mode"],
                                installed_mode=row["pre_mode"] if row["post_image"] is None else None,
                                move_to=move_sources.get(row["path"])) for row in rows]
        plan = tuple(sorted(inverse, key=lambda edit: edit.move_to is not None))
        for edit in plan:
            if resolve(str(edit.path), write=True) != edit.path:
                raise ValueError(f"The patch target path changed: {edit.path}")
        return plan

    @staticmethod
    def _check_images(rows, approved):
        if len(rows) != len(approved):
            raise ValueError("Saved undo targets differ from the approved patch")
        for row, original in zip(rows, approved, strict=True):
            pre, post = row["pre_image"], row["post_image"]
            before = "absent" if pre is None else byte_revision(pre)
            after = "absent" if post is None else byte_revision(post)
            if (row["path"], before, after, row["pre_mode"], row["move_to"]) != (
                original["path"], original["before"], original["after"], original["mode"], original.get("move_to"),
            ):
                raise ValueError("Saved undo images differ from the approved patch")
            mode = row["post_mode"]
            expected = original.get("post_mode", original["mode"])
            if ((post is None and mode is not None)
                    or (post is not None and (type(mode) is not int or not 0 <= mode <= 0o7777
                                              or (expected is not None and mode != expected)))):
                raise ValueError("Saved undo permissions differ from the approved patch")

    def reverse(self, token: str, resolve, *, plan=None) -> tuple[tuple[PreparedFile, ...], dict]:
        if plan is None:
            plan = self.inverse_plan(token, resolve)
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

    def apply(self, plan: tuple[PreparedFile, ...], token: str, resolve, stop: Event, *, before_install=None) -> dict:
        with self.claim():
            recorded = False

            def record(staged):
                nonlocal recorded
                self.record(token, staged)
                recorded = True

            payload = apply_prepared_files(plan, token, resolve, stop, on_staged=record, before_install=before_install)
            if recorded and payload["status"] == "stopped" and all(row["state"] == "before" for row in payload["files"]):
                self.discard(token)
            return payload

    def observe(self, proof: dict, resolve) -> list[dict]:
        with self.claim():
            return inspect_patch_files(proof["files"], proof["token"], resolve)
