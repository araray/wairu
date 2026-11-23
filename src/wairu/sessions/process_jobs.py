"""Owner-scoped local jobs and retained byte cursors, shared across processes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Thread
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal

START_JOB = "start_job"
STREAMS = {"stdout": 1, "stderr": 2}
RETAIN_BYTES = 512 * 1024
PAGE_BYTES = 32 * 1024
START_GRACE = 10
MAX_ACTIVE = 4
_ID = re.compile(r"[a-f0-9]{32}")
_ACTIVE = frozenset(("queued", "running"))


class JobError(ValueError):
    pass


def recorded_job_id(turn: str, step: int, call_id: str) -> str:
    return uuid5(NAMESPACE_URL, json.dumps(["wairu/local-process", turn, step, call_id])).hex


class ProcessJobs:
    """Store job facts next to the session journal in a separate SQLite database."""

    def __init__(self, journal: SessionJournal, workspace: Path | str, owner: str | None = None):
        self.journal = SessionJournal(journal.path.parent / "process-jobs")
        self.workspace = str(Path(workspace).resolve())
        self.owner = owner

    @classmethod
    def for_worker(cls, journal_dir: Path):
        jobs = cls.__new__(cls)
        jobs.journal = SessionJournal(journal_dir)
        jobs.workspace = jobs.owner = None
        return jobs

    @contextmanager
    def _db(self, *, write=False):
        with self.journal.transaction(write=write) as db:
            if write:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS local_jobs (
                        id TEXT PRIMARY KEY, workspace TEXT NOT NULL, owner TEXT NOT NULL,
                        argv TEXT NOT NULL, cwd TEXT NOT NULL, label TEXT NOT NULL, seconds INTEGER NOT NULL,
                        state TEXT NOT NULL, created REAL NOT NULL, started REAL, finished REAL,
                        cancel_requested INTEGER NOT NULL DEFAULT 0, returncode INTEGER, detail TEXT,
                        stdout_bytes INTEGER NOT NULL DEFAULT 0, stderr_bytes INTEGER NOT NULL DEFAULT 0
                    ) WITHOUT ROWID
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS local_jobs_scope ON local_jobs(workspace, owner, created DESC, id)
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS local_jobs_capacity ON local_jobs(workspace, state, finished DESC)
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS local_job_bytes (
                        job TEXT NOT NULL REFERENCES local_jobs(id), fd INTEGER NOT NULL,
                        offset INTEGER NOT NULL, data BLOB NOT NULL,
                        PRIMARY KEY(job, fd, offset)
                    ) WITHOUT ROWID
                """)
            elif not db.execute("SELECT 1 FROM sqlite_schema WHERE name='local_jobs'").fetchone():
                raise FileNotFoundError("No local jobs database")
            yield db

    @contextmanager
    def worker_lease(self, job_id):
        if not isinstance(job_id, str) or not _ID.fullmatch(job_id):
            raise JobError("Unknown local job")
        with JournalWriter(self.journal, "", "", "process_job", job_id).claim():
            yield

    def _alive(self, job_id):
        if not (self.journal.path.parent / f"{job_id}.lease").exists():
            return False
        try:
            with self.worker_lease(job_id):
                return False
        except CoordinatorBusy:
            return True

    def _view(self, row, *, refresh=True):
        data = {key: row[key] for key in (
            "id", "owner", "label", "state", "created", "started", "finished", "returncode",
            "detail", "stdout_bytes", "stderr_bytes",
        )}
        state = row["state"]
        if state in _ACTIVE:
            if (state == "running" or time.time() - row["created"] >= START_GRACE) and not self._alive(row["id"]):
                if refresh:
                    with self._db() as latest_db:
                        latest = latest_db.execute("SELECT * FROM local_jobs WHERE id=?", (row["id"],)).fetchone()
                    if latest["state"] != state:
                        return self._view(latest, refresh=False)
                data.update(state="unknown", detail="The supervising process is unavailable. The command outcome is unknown.")
            elif row["cancel_requested"]:
                data["state"] = "stopping"
        return data

    def _row(self, db, job_id):
        row = db.execute("SELECT * FROM local_jobs WHERE id=?", (job_id,)).fetchone()
        if (row is None or (self.workspace is not None and row["workspace"] != self.workspace)
                or (self.owner is not None and row["owner"] != self.owner)):
            raise JobError("Unknown local job in this scope")
        return row

    def _checked_cwd(self, cwd):
        if not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd:
            raise JobError("Supply a working directory in this workspace")
        try:
            path = (Path(self.workspace) / cwd).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise JobError("The working directory is unavailable") from exc
        if not path.is_relative_to(self.workspace) or not path.is_dir():
            raise JobError("Choose a working directory inside this workspace")
        return str(path)

    def start(self, argv, *, cwd=".", label="", timeout_seconds=1800, blocked=(), job_id=None):
        if os.name != "posix":
            raise JobError("Persistent local jobs require POSIX process groups")
        if not self.owner:
            raise JobError("A job must belong to a session")
        if (not isinstance(argv, list) or not 1 <= len(argv) <= 128
                or any(not isinstance(part, str) or "\0" in part for part in argv) or not argv[0]):
            raise JobError("Supply a nonempty executable and argument array")
        command = shlex.join(argv)
        if len(command.encode()) > 16 * 1024:
            raise JobError("Job arguments exceed 16 KiB")
        if any(rule in command for rule in blocked):
            raise JobError("Command matches a blocked shell pattern")
        if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 86400:
            raise JobError("Job timeout must be between 1 and 86400 seconds")
        if not isinstance(label, str) or (label and (not label.isprintable() or len(label.encode()) > 200)):
            raise JobError("Use a one-line job label up to 200 UTF-8 bytes")
        label = label or "".join(char for char in Path(argv[0]).name[:48] if char.isprintable()) or "Command"
        requested = self._checked_cwd(cwd)
        job_id = job_id or uuid4().hex
        if not _ID.fullmatch(job_id):
            raise JobError("Invalid local job identity")
        args = json.dumps(argv, ensure_ascii=False)
        with self._db(write=True) as db:
            previous = db.execute("SELECT 1 FROM local_jobs WHERE id=?", (job_id,)).fetchone()
            if previous:
                row = self._row(db, job_id)
                if (row["argv"], row["cwd"], row["label"], row["seconds"]) != (args, requested, label, timeout_seconds):
                    raise JobError("The job ID already refers to different arguments")
                return self._admission(row)
            rows = db.execute("SELECT * FROM local_jobs WHERE workspace=? AND state IN ('queued','running')",
                              (self.workspace,)).fetchall()
            active = 0
            for row in rows:
                view = self._view(row, refresh=False)
                if view["state"] == "unknown":
                    db.execute("UPDATE local_jobs SET state='unknown', detail=? WHERE id=?", (view["detail"], row["id"]))
                else:
                    active += 1
            if active >= MAX_ACTIVE:
                raise JobError(f"This workspace already has {MAX_ACTIVE} active local jobs")
            db.execute("""INSERT INTO local_jobs (id,workspace,owner,argv,cwd,label,seconds,state,created)
                          VALUES (?,?,?,?,?,?,?,'queued',?)""",
                       (job_id, self.workspace, self.owner, args, requested, label, timeout_seconds, time.time()))
        try:
            proc = subprocess.Popen(
                [sys.executable, "-P", "-m", "wairu.sessions.job_worker", str(self.journal.path.parent), job_id],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            self._settle(job_id, "queued", "failed", detail="Could not launch the local job supervisor.")
        else:
            Thread(target=proc.wait, daemon=True).start()
        return {"job_id": job_id, "owner": self.owner, "label": label}

    @staticmethod
    def _admission(row):
        return {"job_id": row["id"], "owner": row["owner"], "label": row["label"]}

    def admission(self, job_id):
        try:
            with self._db() as db:
                return self._admission(self._row(db, job_id))
        except FileNotFoundError as exc:
            raise JobError("Unknown local job in this scope") from exc

    def list(self):
        try:
            with self._db() as db:
                rows = db.execute("""SELECT * FROM local_jobs WHERE workspace=? AND (? IS NULL OR owner=?)
                                     ORDER BY created DESC, id LIMIT 50""", (self.workspace, self.owner, self.owner))
                return [self._view(row) for row in rows]
        except FileNotFoundError:
            return []

    def inspect(self, job_id):
        try:
            with self._db() as db:
                return self._view(self._row(db, job_id))
        except FileNotFoundError as exc:
            raise JobError("Unknown local job in this scope") from exc

    def read(self, job_id, stream, offset, limit):
        if not isinstance(stream, str) or stream not in STREAMS:
            raise JobError("Choose stdout or stderr")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= PAGE_BYTES:
            raise JobError(f"Use a nonnegative byte cursor and a page up to {PAGE_BYTES} bytes")
        while True:
            row, page, data = self._read_page(job_id, stream, offset, limit)
            view = self._view(row)
            if view[f"{stream}_bytes"] == page["total_bytes"]:
                return {"job": view, **page}, data

    def _read_page(self, job_id, stream, offset, limit):
        fd = STREAMS[stream]
        try:
            with self._db() as db:
                db.execute("BEGIN")
                row = self._row(db, job_id)
                total = row[f"{stream}_bytes"]
                if offset > total:
                    raise JobError("The byte cursor is beyond the observed stream")
                first = db.execute("SELECT min(offset) FROM local_job_bytes WHERE job=? AND fd=?", (job_id, fd)).fetchone()[0]
                start = max(offset, first if first is not None else total)
                end = min(total, start + limit)
                chunks = db.execute("""
                    SELECT offset,data FROM local_job_bytes WHERE job=? AND fd=? AND offset<?
                      AND offset+length(data)>? ORDER BY offset
                """, (job_id, fd, end, start))
                data = b"".join(data[max(0, start - at):end - at] for at, data in chunks)
                return row, {"stream": stream, "offset": start, "next_offset": end, "total_bytes": total,
                             "gap": [offset, start] if start != offset else None}, data
        except FileNotFoundError as exc:
            raise JobError("Unknown local job in this scope") from exc

    def stop(self, job_id):
        self.admission(job_id)
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            state = self._view(row, refresh=False)["state"]
            if state == "queued":
                db.execute("""UPDATE local_jobs SET state='cancelled', cancel_requested=1, finished=?,
                              detail='Stopped before launch.' WHERE id=?""", (time.time(), job_id))
            elif state == "running":
                db.execute("UPDATE local_jobs SET cancel_requested=1 WHERE id=?", (job_id,))
            return self._view(self._row(db, job_id), refresh=False)

    def begin(self, job_id):
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if row["state"] != "queued":
                return None
            now = time.time()
            if now - row["created"] >= START_GRACE:
                db.execute("UPDATE local_jobs SET state='failed', finished=?, detail=? WHERE id=?",
                           (now, "The local job supervisor started too late.", job_id))
                return None
            db.execute("UPDATE local_jobs SET state='running', started=? WHERE id=?", (now, job_id))
            return dict(row)

    def cancelled(self, job_id):
        with self._db() as db:
            return bool(self._row(db, job_id)["cancel_requested"])

    @contextmanager
    def output_connection(self):
        """Keep the WAL open across flushes while committing each retained page."""
        uri = self.journal.path.absolute().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            yield db

    def output(self, db, job_id, buffers):
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, job_id)
            for stream, fd in STREAMS.items():
                data = buffers[fd]
                if not data:
                    continue
                offset = row[f"{stream}_bytes"]
                total = offset + len(data)
                first = max(0, total - RETAIN_BYTES)
                db.execute("DELETE FROM local_job_bytes WHERE job=? AND fd=? AND offset+length(data)<=?",
                           (job_id, fd, first))
                db.execute("""UPDATE local_job_bytes SET offset=?, data=substr(data,? - offset + 1)
                              WHERE job=? AND fd=? AND offset<?""", (first, first, job_id, fd, first))
                db.execute("INSERT INTO local_job_bytes VALUES (?,?,?,?)",
                           (job_id, fd, max(first, offset), data[max(0, first - offset):]))
                db.execute(f"UPDATE local_jobs SET {stream}_bytes=? WHERE id=?", (total, job_id))

    def _settle(self, job_id, expected, state, *, returncode=None, detail=None):
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if row["state"] != expected:
                return
            db.execute("""UPDATE local_jobs SET state=?, finished=?, returncode=?, detail=? WHERE id=?""",
                       (state, time.time(), returncode, detail, job_id))
            db.execute("""DELETE FROM local_job_bytes WHERE job IN (
                            SELECT id FROM local_jobs WHERE workspace=? AND state NOT IN ('queued','running')
                            ORDER BY coalesce(finished,started,created) DESC, id LIMIT -1 OFFSET 20
                          )""", (row["workspace"],))

    def finish(self, job_id, state, *, returncode=None, detail=None):
        self._settle(job_id, "running", state, returncode=returncode, detail=detail)


async def wait_for_job_output(jobs, job_id, stream, offset, limit, wait_seconds):
    if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 10:
        raise JobError("Wait must be between 0 and 10 seconds")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    while True:
        page, data = await asyncio.to_thread(jobs.read, job_id, stream, offset, limit)
        if data or page["gap"] or page["job"]["state"] not in ("queued", "running", "stopping"):
            return page, data
        if (remaining := deadline - loop.time()) <= 0:
            return page, data
        await asyncio.sleep(min(0.1, remaining))
