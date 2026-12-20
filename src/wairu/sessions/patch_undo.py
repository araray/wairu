"""Private undo images for approved multi-file patches."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from uuid import UUID, uuid5

from wairu.plugins.patch_files import (
    MAX_BYTES,
    PreparedFile,
    apply_prepared_files,
    inspect_patch_files,
)
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import (
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
)

PATCH_HISTORY_LIMIT = 20
logger = logging.getLogger(__name__)


def single_edit_undo_token(turn: str, step: int, call_id: str) -> str:
    return contract_digest({"single_file_undo": turn, "step": step, "call": call_id})[:32]


def reviewed_file_undo_bytes(config: dict, *, default: int = MAX_BYTES) -> int:
    limit = config.get("reviewed_file_undo_bytes", default)
    if type(limit) is not int or not 0 <= limit <= MAX_BYTES:
        raise ValueError(f"reviewed_file_undo_bytes must be an integer from 0 to {MAX_BYTES}.")
    return limit


def record_single_edit(journal, workspace, tool, proof, image, *, darwin_turn=None):
    recorded = image.receipt()
    if any(recorded[key] != proof[key] for key in ("path", "before", "after")):
        return
    try:
        PatchUndo(journal, workspace).record(proof["undo_token"], (image,), tool=tool, darwin_turn=darwin_turn)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not retain the native edit's undo images (%s)", type(exc).__name__)


class PatchUndo:
    def __init__(self, journal: SessionJournal, workspace: Path):
        self.journal = journal
        self.workspace = str(workspace)

    def claim(self):
        # Coordinate across terminals and headless writers in this workspace.
        lease_id = contract_digest({"patch_undo": self.workspace})[:32]
        return JournalWriter(self.journal, self.workspace, "", "patch_undo", lease_id).claim()

    def record(self, token: str, plan: tuple[PreparedFile, ...], *, tool=None, darwin_turn=None, coding_turn=None,
               manifest=None) -> None:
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
                if tool is not None:
                    db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_writers (
                        token TEXT PRIMARY KEY REFERENCES patch_undo_groups(token) ON DELETE CASCADE, tool TEXT NOT NULL
                    )""")
                    db.execute("INSERT INTO patch_undo_writers VALUES (?, ?)", (token, tool))
                if darwin_turn is not None:
                    db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_darwin (
                        token TEXT PRIMARY KEY REFERENCES patch_undo_groups(token) ON DELETE CASCADE,
                        turn TEXT NOT NULL
                    )""")
                    db.execute("INSERT INTO patch_undo_darwin VALUES (?, ?)", (token, darwin_turn))
                db.executemany(
                    "INSERT INTO patch_undo_images VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ((token, seq, str(edit.path), edit.before, edit.after, edit.mode,
                      edit.post_mode if edit.after is not None else None,
                      str(edit.move_to) if edit.move_to is not None else None) for seq, edit in enumerate(plan)),
                )
                if manifest is not None:
                    db.execute("""CREATE TABLE IF NOT EXISTS patch_undo_publications (
                        token TEXT PRIMARY KEY REFERENCES patch_undo_groups(token) ON DELETE CASCADE,
                        manifest TEXT NOT NULL, files TEXT NOT NULL, coding_turn TEXT
                    )""")
                    db.execute("INSERT INTO patch_undo_publications VALUES (?, ?, ?, ?)",
                               (token, contract_digest(manifest), json.dumps([edit.staged_identity for edit in plan]),
                                coding_turn))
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

    def writer_tool(self, token: str) -> str | None:
        with self.journal.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='patch_undo_writers'").fetchone():
                return None
            row = db.execute("""SELECT tool FROM patch_undo_writers JOIN patch_undo_groups USING(token)
                WHERE token=? AND workspace=?""", (token, self.workspace)).fetchone()
            return row["tool"] if row is not None else None

    def contains(self, token: str) -> bool:
        with self.journal.transaction() as db:
            return (db.execute("SELECT 1 FROM sqlite_master WHERE name='patch_undo_groups'").fetchone() is not None
                    and db.execute("SELECT 1 FROM patch_undo_groups WHERE token=? AND workspace=?",
                                   (token, self.workspace)).fetchone() is not None)

    @staticmethod
    def darwin_sources(db, workspace: str) -> dict[str, str]:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='patch_undo_darwin'").fetchone():
            return {}
        return dict(db.execute("""SELECT token, turn FROM patch_undo_darwin JOIN patch_undo_groups USING(token)
            WHERE workspace=?""", (workspace,)))

    @staticmethod
    def coding_source(db, workspace, token):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='patch_undo_publications'").fetchone():
            return None
        row = db.execute("""SELECT coding_turn FROM patch_undo_publications JOIN patch_undo_groups USING(token)
            WHERE workspace=? AND token=?""", (workspace, token)).fetchone()
        return row["coding_turn"] if row is not None else None

    def inverse_plan(self, token: str, resolve, *, approved=None, applied_paths=None) -> tuple[PreparedFile, ...]:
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
                                installed_mode=row["pre_mode"] if row["pre_mode"] != row["post_mode"] else None,
                                move_to=move_sources.get(row["path"])) for row in rows]
        if applied_paths is not None:
            selected = {Path(path) for path in applied_paths}
            if not selected or not selected <= {edit.path for edit in inverse}:
                raise ValueError("The confirmed undo paths differ from the recorded patch")
            # A partially applied move retains its counterpart as a precondition.
            # An unchanged guard checks the original image without rewriting it.
            guarded = {edit.move_to for edit in inverse if edit.path in selected and edit.move_to is not None}
            inverse = [edit if edit.path in selected else
                       PreparedFile(edit.path, edit.after, edit.after, edit.post_mode)
                       for edit in inverse if edit.path in selected or edit.path in guarded]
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
            pre_mode = row["pre_mode"]
            if (row["path"], before, after, row["move_to"]) != (
                original["path"], original["before"], original["after"], original.get("move_to"),
            ):
                raise ValueError("Saved undo images differ from the approved patch")
            if ((pre is None and pre_mode is not None)
                    or (pre is not None and (type(pre_mode) is not int or not 0 <= pre_mode <= 0o7777))
                    or ("mode" in original and pre_mode != original["mode"])):
                raise ValueError("Saved original permissions differ from the approved patch")
            mode = row["post_mode"]
            expected = original.get("post_mode", pre_mode)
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

    def apply(self, plan: tuple[PreparedFile, ...], token: str, resolve, stop: Event, *, before_install=None,
              darwin_turn=None, coding_turn=None, resume=False) -> dict:
        with self.claim():
            recorded = False
            manifest = [edit.receipt() for edit in plan]
            if resume and self.contains(token):
                self.inverse_plan(token, resolve, approved=manifest)
                return apply_prepared_files(plan, token, resolve, stop, resume=True)

            def record(staged):
                nonlocal recorded
                self.record(token, staged, darwin_turn=darwin_turn, coding_turn=coding_turn, manifest=manifest)
                recorded = True

            def record_removal(index):
                try:
                    with self.journal.transaction(write=True) as db:
                        updated = db.execute("""UPDATE patch_undo_publications SET files=json_set(files, ?, json('true'))
                            WHERE token=?""", (f"$[{index}]", token))
                        if updated.rowcount != 1:
                            raise ValueError("The patch's publication receipt is missing")
                except sqlite3.Error as exc:
                    raise ValueError("The patch's removal receipt could not be saved") from exc

            payload = apply_prepared_files(
                plan, token, resolve, stop, on_staged=record, before_install=before_install, record_removal=record_removal,
            )
            if recorded and payload["status"] == "stopped" and all(row["state"] == "before" for row in payload["files"]):
                self.discard(token)
            return payload

    def observe(self, proof: dict, resolve, *, cleanup_stages: bool = True) -> list[dict]:
        # A read-only recheck uses the saved publication and target directory leases.
        with self.claim() if cleanup_stages else nullcontext():
            token = proof["token"] if cleanup_stages else None
            return inspect_patch_files(proof["files"], token, resolve, publications=self._publications(proof))

    def _publications(self, proof):
        with self.journal.transaction() as db:
            stored = None
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='patch_undo_publications'").fetchone():
                stored = db.execute("""SELECT manifest, files FROM patch_undo_publications
                    JOIN patch_undo_groups USING(token) WHERE workspace=? AND token=?""",
                    (self.workspace, proof["token"])).fetchone()
        if stored is None:
            return {} if proof.get("publication") else None
        manifest = proof["files"]
        values = json.loads(stored["files"])
        if stored["manifest"] != contract_digest(manifest) or not isinstance(values, list) or len(values) != len(manifest):
            raise ValueError("The saved patch publication evidence differs from the dispatch")
        publications = {}
        for index, (value, image) in enumerate(zip(values, manifest, strict=True)):
            if value is None:
                continue
            if image["after"] == "absent" and value is True:
                publications[index] = True
            elif (image["after"] != "absent" and isinstance(value, list) and len(value) == 4
                  and all(type(part) is int for part in value) and value[1] > 0 and 0 <= value[3] <= 0o7777):
                publications[index] = tuple(value)
            else:
                raise ValueError("Invalid recorded patch publication evidence")
        return publications
