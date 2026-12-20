"""Local SQLite event streams with ordered, idempotent command receipts."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import math
import os
import sqlite3
import random
import stat
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, closing, contextmanager, nullcontext
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary, WeakValueDictionary

from wairu.config import get_user_data_dir
from wairu.sessions.conversation_index import install_conversation_index

_VERSION = 1
_BUSY_CODES = {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
_DEFAULT_WRITE_TIMEOUT = 5.0
_DEFAULT_MAX_WRITE_WAIT = 60.0
_MAX_WRITE_WAIT_ENV = "WAIRU_JOURNAL_MAX_WRITE_WAIT_SECONDS"
_writer_locks = WeakValueDictionary()
_writer_locks_guard = threading.Lock()
_async_writer_locks = WeakKeyDictionary()
_append_batch: ContextVar[_AppendBatch | None] = ContextVar("journal_append_batch", default=None)
_retained_wals: ContextVar[dict[Path, _RetainedWal] | None] = ContextVar("journal_retained_wals", default=None)
_measured_append: ContextVar[tuple[SessionJournal, dict[str, int]] | None] = ContextVar(
    "journal_measured_append", default=None,
)


def _local_writer_lock(path: Path):
    """Keep in-process writers from competing for SQLite's single writer slot."""
    key = path.parent.resolve() / path.name
    with _writer_locks_guard:
        lock = _writer_locks.get(key)
        if lock is None:
            lock = _writer_locks[key] = threading.RLock()
        return lock


def _async_writer_lock(path: Path):
    """Queue same-loop writers before they occupy executor threads."""
    loop = asyncio.get_running_loop()
    key = path.absolute()
    with _writer_locks_guard:
        locks = _async_writer_locks.get(loop)
        if locks is None:
            locks = _async_writer_locks[loop] = WeakValueDictionary()
        lock = locks.get(key)
        if lock is None:
            lock = locks[key] = asyncio.Lock()
        return lock


async def drain_write(operation):
    """Return the write result and any cancellation deferred during the write."""
    task = asyncio.ensure_future(operation)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    return task.result(), cancelled


def _is_contention(exc: BaseException) -> bool:
    """Recognize transient write-lock contention, including extended codes.

    Errors that carry no SQLite code are unrelated to contention and are
    never mistaken for it; the original exception is preserved either way.
    """
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    try:
        code = exc.sqlite_errorcode
    except AttributeError:
        return False
    if not code:
        return False
    return code in _BUSY_CODES or (code & 0xFF) in _BUSY_CODES


def _create_private_database(path: Path) -> os.stat_result:
    """Ensure the private file exists and return its metadata without disturbing its locks."""
    # Closing any raw descriptor on an open inode drops that process's POSIX locks.
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except FileExistsError:
        existing = path.lstat()
        if not stat.S_ISREG(existing.st_mode):
            raise OSError(errno.EINVAL, "Journal path must be a regular file", path) from None
        return existing
    else:
        try:
            return os.fstat(fd)
        finally:
            os.close(fd)


def _max_write_wait() -> float:
    try:
        seconds = float(os.environ.get(_MAX_WRITE_WAIT_ENV, _DEFAULT_MAX_WRITE_WAIT))
    except ValueError:
        pass
    else:
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    raise ValueError(f"{_MAX_WRITE_WAIT_ENV} must be a finite nonnegative number of seconds")


def _begin_write_with_progress(db: sqlite3.Connection, quiet_window: float, deadline: float, limit: float) -> float:
    """Wait for the SQLite writer lock while other connections commit."""
    prior_version = None
    cold_queue = False
    wait = 0.0
    while True:
        before = time.monotonic()
        db.execute(f"PRAGMA busy_timeout={int(max(0.0, min(wait, deadline - before)) * 1000)}")
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            now = time.monotonic()
            if not _is_contention(exc) or db.in_transaction or now >= deadline:
                raise
        else:
            db.execute(f"PRAGMA busy_timeout={int(max(deadline - time.monotonic(), 0.0) * 1000)}")
            return deadline

        # Version numbers are meaningful only across samples of this same
        # connection. A busy observation is no evidence of a commit.
        db.execute("PRAGMA busy_timeout=0")
        try:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            if prior_version is None:
                cold_queue = db.execute("PRAGMA user_version").fetchone()[0] == 0
        except sqlite3.OperationalError as exc:
            if not _is_contention(exc):
                raise
        else:
            if cold_queue:
                # This writer joined during bootstrap. Let that startup
                # queue drain within its original acquisition cap.
                deadline = limit
            elif prior_version is not None and version != prior_version:
                deadline = min(limit, time.monotonic() + quiet_window)
            prior_version = version
        if wait:
            # SQLite can return immediately when waiting would deadlock.
            delay = min(before + 0.05, deadline) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        wait = 0.25 * (0.5 + random.random())


def contract_bytes(contract: dict[str, Any]) -> bytes:
    return json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str).encode()


def contract_digest(contract: dict[str, Any]) -> str:
    return hashlib.sha256(contract_bytes(contract)).hexdigest()


def journal_elapsed_us(start: str | None, end: str | None) -> int | None:
    """Measure the wall-clock interval between two recorded UTC observations."""
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        before, after = datetime.fromisoformat(start), datetime.fromisoformat(end)
    except ValueError:
        return None
    if before.tzinfo is None or after.tzinfo is None or after < before:
        return None
    delta = after - before
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def format_elapsed_us(elapsed: int) -> str:
    return f"{elapsed / 1_000:.1f} ms" if elapsed < 1_000_000 else f"{elapsed / 1_000_000:.2f} s"


def summarize_intervals(intervals) -> dict:
    """Keep boundary coverage alongside the sum and longest observed interval."""
    observations = list(intervals)
    measured = [elapsed for elapsed in observations if elapsed is not None]
    return {"boundaries": len(observations), "measured": len(measured),
            "sum_us": sum(measured) if measured else None, "longest_us": max(measured, default=None)}


class JournalConflict(ValueError):
    """The command ID has a different meaning or the stream changed."""


class CoordinatorBusy(ValueError):
    """Another live process or task holds the stream's coordinator lease."""


class UninitializedJournal(ValueError):
    """A creator opened the database file but has yet to publish the schema."""


class UnknownJournalStream(ValueError):
    """No stream exists at this address in the requested scope."""


def keep_coding_journal_open_from_config(section: Any) -> bool:
    value = section.get("keep_journal_open", True) if isinstance(section, dict) else True
    if type(value) is not bool:
        raise ValueError("Set wairu.protocol.keep_journal_open to true or false")
    return value


class _RetainedWal:
    """Own idle WAL connections for a single producer scope."""

    def __init__(self, connect: Callable[[], sqlite3.Connection | None]) -> None:
        self._connect = connect
        self._db = None
        self._writer: tuple[tuple[int, int], sqlite3.Connection] | None = None
        self._closed = False
        self._lock = threading.Lock()

    def ensure_open(self) -> None:
        if self._db is not None:
            return
        with self._lock:
            if not self._closed and self._db is None:
                self._db = self._connect()

    @property
    def active(self) -> bool:
        return not self._closed

    def take_writer(self, identity: tuple[int, int]) -> sqlite3.Connection | None:
        with self._lock:
            saved, self._writer = self._writer, None
        if saved is not None:
            recorded, db = saved
            if recorded == identity:
                return db
            db.close()
        return None

    def keep_writer(self, identity: tuple[int, int], db: sqlite3.Connection) -> bool:
        with self._lock:
            if self._closed or self._writer is not None:
                return False
            self._writer = identity, db
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            writer, self._writer = self._writer, None
            idle, self._db = self._db, None
        # The last SQLite close can checkpoint. Writers that outlive the scope
        # can leave their connection uncached while the retired handles close.
        try:
            if writer is not None:
                writer[1].close()
        finally:
            if idle is not None:
                idle.close()


class SessionJournal:
    """Private local journal. Opening a reader never creates a database."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / "sessions.sqlite3"

    async def run_write(self, operation, *args, **kwargs):
        """Queue async writes without occupying executor threads until they can run."""
        async with _async_writer_lock(self.path):
            result, cancelled = await drain_write(asyncio.to_thread(operation, *args, **kwargs))
            if cancelled:
                raise cancelled
            return result

    @contextmanager
    def batch_appends(self, limit: int):
        """Coalesce event appends and enrolled receipt writes in one producer scope."""
        token = _append_batch.set(_AppendBatch(self, limit) if limit > 1 else None)
        try:
            yield
        finally:
            _append_batch.reset(token)

    @contextmanager
    def measure_append(self) -> Iterator[dict[str, int]]:
        """Sample one unbatched append on the caller's monotonic clock."""
        marks: dict[str, int] = {}
        token = _measured_append.set((self, marks))
        try:
            yield marks
        finally:
            _measured_append.reset(token)

    def _append_marks(self) -> dict[str, int] | None:
        measurement = _measured_append.get()
        return measurement[1] if measurement is not None and measurement[0] is self else None

    async def append_event(self, **event) -> int:
        batch = _append_batch.get()
        if batch is not None and batch.journal is self and batch.loop is asyncio.get_running_loop():
            return await batch.submit(partial(self.append_in_transaction, **event))
        if (marks := self._append_marks()) is not None:
            marks["queued"] = time.monotonic_ns()
        return await self.run_write(self.append, **event)

    async def commit_receipt(self, write: Callable[[sqlite3.Connection], Any]):
        """Acknowledge an internal receipt only after its transaction commits."""
        batch = _append_batch.get()
        if batch is not None and batch.journal is self and batch.loop is asyncio.get_running_loop():
            return await batch.submit(write)

        def commit():
            with self.write_receipts() as db:
                return write(db)

        return await self.run_write(commit)

    def receipt_batch_writer(self, limit: int, *, timeout: float | None = None):
        """Give a receipt producer a shared queue and an optional fixed acquisition deadline."""
        return _AppendBatch(self, limit, timeout=timeout).submit

    def _idle_wal_connection(self):
        """Attach to an initialized WAL without holding a reader snapshot."""
        db = None
        try:
            uri = self.path.absolute().as_uri() + "?mode=rw"
            db = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0, check_same_thread=False)
            db.execute("PRAGMA query_only=ON")
            if (db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
                    and db.execute("PRAGMA user_version").fetchone()[0] == _VERSION):
                return db
        except (OSError, sqlite3.Error):
            # An optional idle connection must not become an admission gate.
            pass
        except BaseException:
            if db is not None:
                db.close()
            raise
        if db is not None:
            db.close()
        return None

    @contextmanager
    def _wal_scope(self, enabled: bool) -> Iterator[_RetainedWal | None]:
        scopes = _retained_wals.get() or {}
        path = self.path.absolute()
        current = scopes.get(path)
        if current is not None and not enabled:
            isolated = scopes.copy()
            del isolated[path]
            token = _retained_wals.set(isolated)
            try:
                yield None
            finally:
                _retained_wals.reset(token)
            return
        if not enabled or (current is not None and current.active):
            yield None
            return
        retention = _RetainedWal(self._idle_wal_connection)
        token = _retained_wals.set({**scopes, path: retention})
        try:
            yield retention
        finally:
            _retained_wals.reset(token)

    @contextmanager
    def retain_wal_sync(self, *, enabled: bool = True) -> Iterator[None]:
        """Keep one idle WAL connection across synchronous and async phases."""
        with self._wal_scope(enabled) as retention:
            try:
                if retention is not None:
                    retention.ensure_open()
                yield
            finally:
                if retention is not None:
                    retention.close()

    @asynccontextmanager
    async def retain_wal(self, *, enabled: bool = True) -> AsyncIterator[None]:
        """Keep the WAL available while individual operations own their transactions."""
        with self._wal_scope(enabled) as retention:
            try:
                if retention is not None:
                    _, cancelled = await drain_write(asyncio.to_thread(retention.ensure_open))
                    if cancelled:
                        raise cancelled
                yield
            finally:
                if retention is not None:
                    _, cancelled = await drain_write(asyncio.to_thread(retention.close))
                    if cancelled:
                        raise cancelled

    def write_receipts(
        self, *, timeout: float | None = None, reuse_with_timeout: bool = False,
    ) -> AbstractContextManager[sqlite3.Connection]:
        """Commit internal receipts, with opt-in writer reuse for fixed acquisition waits."""
        scopes = _retained_wals.get()
        reuse = (timeout is None or reuse_with_timeout) and scopes is not None and self.path.absolute() in scopes
        return self.transaction(write=True, timeout=timeout, _reuse_writer=reuse)

    @contextmanager
    def transaction(
        self, *, write: bool = False, timeout: float | None = None, _reuse_writer: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        default_caller = timeout is None
        if default_caller:
            timeout = _DEFAULT_WRITE_TIMEOUT
        if write:
            max_wait = _max_write_wait() if default_caller else 0.0
            # Start the SQLite contention deadline at the head of the local
            # queue. Explicit timeouts still attempt SQLite within their own
            # fixed acquisition window, including nonblocking observers.
            with _local_writer_lock(self.path) if default_caller else nullcontext():
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                metadata = _create_private_database(self.path)
                initially_empty = metadata.st_size == 0
                scopes = _retained_wals.get()
                retention = scopes.get(self.path.absolute()) if scopes is not None else None
                writer_scope = retention if _reuse_writer else None
                identity = (metadata.st_dev, metadata.st_ino)
                db = self._acquire_write_transaction(
                    timeout, default_caller=default_caller, max_wait=max_wait, initially_empty=initially_empty,
                    connection=writer_scope.take_writer(identity) if writer_scope is not None else None,
                    reusable=writer_scope is not None,
                )
                kept = False
                marks = self._append_marks()
                if marks is not None and "worker_started" in marks:
                    marks["acquired"] = time.monotonic_ns()
                else:
                    marks = None
                try:
                    yield db
                    if marks is not None:
                        marks["commit_started"] = time.monotonic_ns()
                    db.commit()
                    if marks is not None:
                        marks["committed"] = time.monotonic_ns()
                    # A fresh journal has no idle connection until the schema commits.
                    # Attach before closing the writer so SQLite can defer the checkpoint.
                    if retention is not None:
                        retention.ensure_open()
                    if writer_scope is not None:
                        kept = writer_scope.keep_writer(identity, db)
                finally:
                    if not kept:
                        db.close()
            return
        if not self.path.is_file():
            raise FileNotFoundError("No local session journal")
        # Read setup and schema validation finish inside the guarded
        # pre-yield attempt; nothing after the yield is retried or re-run.
        db = self._acquire_read_transaction(timeout, default_caller=default_caller)
        try:
            yield db
        finally:
            db.close()

    def _acquire_read_transaction(
        self, timeout: float, *, default_caller: bool = False
    ) -> sqlite3.Connection:
        """Open a read-only connection with bounded contention recovery.

        A transient busy or locked error while acquiring the read snapshot
        is retried only here, before the caller sees the connection; the
        yielded context and any replay are never re-run.

        One monotonic deadline covers the whole acquisition budget: default
        callers get the same 7.5-second scope as the writer, while an
        explicit timeout is exactly that much total time. Zero makes a
        single nonblocking attempt. On failure the original SQLite error is
        raised unchanged; unrelated exceptions are never retried or masked.

        Read setup and the schema version are finished and validated here,
        inside the guarded attempt, with the remaining budget applied to
        SQLite before the user_version read.
        """
        uri = self.path.absolute().as_uri() + "?mode=ro"
        deadline = time.monotonic() + (timeout * 1.5 if default_caller else timeout)
        delay = 0.05
        last_contention: sqlite3.OperationalError | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and last_contention is not None:
                raise last_contention
            db = None
            try:
                # Reconnecting each attempt lets a competing exclusive
                # writer release its lock.
                db = sqlite3.connect(
                    uri, uri=True, isolation_level=None,
                    timeout=max(0.0, min(timeout, remaining)),
                )
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                # Give the schema read the remaining acquisition budget.
                db.execute(f"PRAGMA busy_timeout={int(max(deadline - time.monotonic(), 0.0) * 1000)}")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, _VERSION):
                    raise ValueError("Unsupported Wairu journal version")
                if version == 0:
                    raise UninitializedJournal("Uninitialized Wairu journal")
            except sqlite3.OperationalError as exc:
                if db is not None:
                    db.close()
                if not _is_contention(exc):
                    raise
                last_contention = exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.25) * (0.5 + random.random())
            except BaseException:
                if db is not None:
                    db.close()
                raise
            else:
                return db

    def _acquire_write_transaction(
        self, timeout: float, *, default_caller: bool, max_wait: float, initially_empty: bool,
        connection: sqlite3.Connection | None = None, reusable: bool = False,
    ) -> sqlite3.Connection:
        """Open a write connection and BEGIN IMMEDIATE with bounded contention recovery.

        A busy error from private file creation, connection, the WAL
        transition or taking the write lock is retried only here, before
        the caller sees the connection; the callback, the yielded context
        and the commit are never replayed.

        The total acquisition limit includes opening the database and
        negotiating WAL mode. Once WAL is ready, ordinary lock waits use
        a bounded quiet window that observed commits can renew. Explicit
        timeouts retain their fixed deadline across every retry and reopen.

        The schema version is read and validated while holding the write
        lock, so a competing process that commits a new schema version
        during the wait is rejected instead of yielding a connection.
        """
        uri = self.path.absolute().as_uri() + "?mode=rw"
        quiet_window = timeout * 1.5 if default_caller else timeout
        started = time.monotonic()
        limit = started + (max_wait or quiet_window)
        deadline = limit
        wal_ready = False
        delay = 0.05
        last_contention: sqlite3.OperationalError | None = None
        db = connection
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and last_contention is not None:
                # Contention exhausted the budget: surface the real SQLite error.
                raise last_contention
            try:
                if db is None:
                    db = sqlite3.connect(
                        uri, uri=True, isolation_level=None, check_same_thread=not reusable,
                        timeout=max(0.0, min(timeout, remaining)),
                    )
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                # Give each independently blocking step the remaining budget.
                db.execute(f"PRAGMA busy_timeout={int(max(deadline - time.monotonic(), 0.0) * 1000)}")
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=FULL")
                if not wal_ready:
                    if not initially_empty:
                        deadline = min(limit, time.monotonic() + quiet_window)
                    wal_ready = True
                if limit > deadline:
                    deadline = _begin_write_with_progress(db, quiet_window, deadline, limit)
                else:
                    db.execute(f"PRAGMA busy_timeout={int(max(deadline - time.monotonic(), 0.0) * 1000)}")
                    db.execute("BEGIN IMMEDIATE")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, _VERSION):
                    raise ValueError("Unsupported Wairu journal version")
                if version == 0:
                    db.execute("""CREATE TABLE IF NOT EXISTS streams (
                        id TEXT PRIMARY KEY, workspace TEXT NOT NULL, parent TEXT NOT NULL,
                        category TEXT NOT NULL, created TEXT NOT NULL, tail INTEGER NOT NULL
                    )""")
                    db.execute("""CREATE INDEX IF NOT EXISTS streams_by_workspace
                        ON streams(workspace, category, created DESC, id)""")
                    db.execute("""CREATE TABLE IF NOT EXISTS events (
                        stream TEXT NOT NULL REFERENCES streams(id), seq INTEGER NOT NULL,
                        command TEXT NOT NULL, digest TEXT NOT NULL, kind TEXT NOT NULL,
                        at TEXT NOT NULL, body TEXT NOT NULL,
                        PRIMARY KEY(stream, seq), UNIQUE(stream, command)
                    )""")
                    db.execute(f"PRAGMA user_version={_VERSION}")
                install_conversation_index(db)
            except sqlite3.OperationalError as exc:
                if db is not None:
                    db.close()
                    db = None
                remaining = deadline - time.monotonic()
                if not _is_contention(exc):
                    raise
                last_contention = exc
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.25) * (0.5 + random.random())
            except BaseException:
                if db is not None:
                    db.close()
                raise
            else:
                return db

    def append(
        self,
        *,
        stream: str,
        workspace: str,
        parent: str,
        category: str,
        expected_tail: int,
        command: str,
        kind: str,
        body: dict[str, Any],
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
    ) -> int:
        """Atomically admit, fence and persist a command or return its original sequence."""
        marks = self._append_marks()
        if marks is not None and "queued" in marks:
            marks["worker_started"] = time.monotonic_ns()
        with self.write_receipts() as db:
            return self.append_in_transaction(
                db, stream=stream, workspace=workspace, parent=parent, category=category,
                expected_tail=expected_tail, command=command, kind=kind, body=body, before_insert=before_insert,
            )

    def append_in_transaction(
        self,
        db: sqlite3.Connection,
        *,
        stream: str,
        workspace: str,
        parent: str,
        category: str,
        expected_tail: int,
        command: str,
        kind: str,
        body: dict[str, Any],
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
    ) -> int:
        """Append an event as part of an existing journal write transaction."""
        if not db.in_transaction:
            raise ValueError("Appending requires an active journal transaction")
        payload = json.dumps(
            body, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256((kind + "\0" + payload).encode()).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        row = db.execute("SELECT * FROM streams WHERE id=?", (stream,)).fetchone()
        if row is None:
            if expected_tail != 0:
                raise JournalConflict("Unknown stream at the expected revision")
            db.execute(
                "INSERT INTO streams VALUES (?, ?, ?, ?, ?, 0)",
                (stream, workspace, parent, category, now),
            )
            tail = 0
        else:
            if (row["workspace"], row["parent"], row["category"]) != (
                workspace,
                parent,
                category,
            ):
                raise JournalConflict("Stream outside the requested scope")
            tail = row["tail"]
            receipt = db.execute(
                "SELECT seq, digest FROM events WHERE stream=? AND command=?", (stream, command)
            ).fetchone()
            if receipt:
                if receipt["digest"] != digest:
                    raise JournalConflict("Command ID already used for a different event")
                return receipt["seq"]
        if tail != expected_tail:
            raise JournalConflict("Stale journal revision")
        if before_insert is not None:
            before_insert(db)
        seq = tail + 1
        db.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (stream, seq, command, digest, kind, now, payload),
        )
        db.execute("UPDATE streams SET tail=? WHERE id=?", (seq, stream))
        return seq

    def streams(self, workspace: str, category: str, *, limit: int = 50) -> list[dict[str, Any]]:
        if not 1 <= limit <= 500:
            raise ValueError("Limit must be between 1 and 500")
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id, parent, created, tail FROM streams WHERE workspace=? AND category=? "
                    "ORDER BY created DESC, id LIMIT ?",
                    (workspace, category, limit),
                )
            ]

    def events(
        self, workspace: str, category: str, stream: str, *, after: int = 0, limit: int = 500
    ) -> list[dict[str, Any]]:
        if after < 0 or not 1 <= limit <= 500:
            raise ValueError("Invalid journal cursor or page size")
        with self.transaction() as db:
            return self.events_in(db, workspace, category, stream, after=after, limit=limit)

    def events_in(
        self, db: sqlite3.Connection, workspace: str, category: str, stream: str, *,
        after: int = 0, limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Read a scoped event page using the caller's journal transaction."""
        if after < 0 or not 1 <= limit <= 500:
            raise ValueError("Invalid journal cursor or page size")
        if not db.execute(
            "SELECT 1 FROM streams WHERE workspace=? AND category=? AND id=?",
            (workspace, category, stream),
        ).fetchone():
            raise ValueError("Unknown stream in this workspace")
        return [
            {
                "seq": row["seq"],
                "at": row["at"],
                "kind": row["kind"],
                "body": json.loads(row["body"]),
            }
            for row in db.execute(
                "SELECT seq, at, kind, body FROM events WHERE stream=? AND seq>? "
                "ORDER BY seq LIMIT ?",
                (stream, after, limit),
            )
        ]

    def replay(self, workspace: str, category: str, stream: str) -> Iterator[dict[str, Any]]:
        """Read one ordered SQLite snapshot, also when the stream spans multiple pages."""
        with self.transaction() as db:
            db.execute("BEGIN")
            yield from self.replay_in(db, workspace, category, stream)

    def replay_in(self, db, workspace: str, category: str, stream: str, *,
                  after: int = 0, through: int | None = None) -> Iterator[dict[str, Any]]:
        """Read scoped receipts after a cursor in the caller's journal transaction."""
        if not db.execute(
            "SELECT 1 FROM streams WHERE workspace=? AND category=? AND id=?",
            (workspace, category, stream),
        ).fetchone():
            raise UnknownJournalStream("Unknown stream in this workspace")
        query = "SELECT seq, at, kind, body FROM events WHERE stream=? AND seq>?"
        if through is not None:
            rows = db.execute(query + " AND seq<=? ORDER BY seq", (stream, after, through))
        else:
            rows = db.execute(query + " ORDER BY seq", (stream, after))
        for row in rows:
            yield {"seq": row["seq"], "at": row["at"], "kind": row["kind"], "body": json.loads(row["body"])}


def default_journal() -> SessionJournal:
    return SessionJournal(get_user_data_dir() / "journal")


@dataclass(frozen=True)
class _PendingJournalWrite:
    write: Callable[[sqlite3.Connection], Any]
    context: Context
    ready: asyncio.Future[Any]


class _AppendBatch:
    def __init__(self, journal: SessionJournal, limit: int, *, timeout: float | None = None) -> None:
        self.journal = journal
        self.limit = limit
        self.timeout = timeout
        self.loop = asyncio.get_running_loop()
        self.pending: list[_PendingJournalWrite] = []
        self.lock = threading.Lock()
        self.writer: asyncio.Task[None] | None = None

    async def submit(self, write: Callable[[sqlite3.Connection], Any]):
        ready = self.loop.create_future()
        with self.lock:
            self.pending.append(_PendingJournalWrite(write, copy_context(), ready))
        if self.writer is None:
            self.writer = asyncio.create_task(self._flush())
        result, cancelled = await drain_write(ready)
        if cancelled:
            raise cancelled
        return result

    async def _flush(self) -> None:
        selected: list[_PendingJournalWrite] = []

        def write_group():
            self._fill_group(selected)
            return self._commit(selected)

        try:
            while self.pending:
                selected = []
                try:
                    outcomes = await self.journal.run_write(write_group)
                except Exception as exc:
                    if not selected:
                        with self.lock:
                            selected, self.pending = self.pending, []
                    outcomes = [exc] * len(selected)
                for request, outcome in zip(selected, outcomes, strict=True):
                    if isinstance(outcome, Exception):
                        request.ready.set_exception(outcome)
                    else:
                        request.ready.set_result(outcome)
        finally:
            with self.lock:
                for request in (*selected, *self.pending):
                    request.ready.cancel()
                self.pending.clear()
            self.writer = None

    def _fill_group(self, selected: list[_PendingJournalWrite]) -> None:
        remaining = self.limit - len(selected)
        if remaining:
            with self.lock:
                selected.extend(self.pending[:remaining])
                del self.pending[:remaining]

    def _commit(self, selected: list[_PendingJournalWrite]) -> list[Any]:
        results = []
        with self.journal.write_receipts(timeout=self.timeout, reuse_with_timeout=self.timeout is not None) as db:
            # Include ready writes that arrived while acquiring the write lock.
            self._fill_group(selected)
            for request in selected:
                db.execute("SAVEPOINT journal_write")
                try:
                    result = request.context.run(request.write, db)
                except sqlite3.Error:
                    raise
                except Exception as exc:
                    db.execute("ROLLBACK TO journal_write")
                    result = exc
                db.execute("RELEASE journal_write")
                results.append(result)
        return results


class JournalWriter:
    """A per-stream async producer. Preserve the durable tail on cancellation."""

    def __init__(
        self,
        journal: SessionJournal,
        workspace: str,
        parent: str,
        category: str,
        stream: str | None = None,
    ) -> None:
        self.journal = journal
        self.workspace = workspace
        self.parent = parent
        self.category = category
        self.id = uuid.uuid4().hex if stream is None else uuid.UUID(stream).hex
        self.tail = 0
        self._lock = asyncio.Lock()

    def claimed(self) -> bool:
        """Observe an exclusive coordinator lease without creating or claiming it."""
        path = self.journal.path.parent / f"{self.id}.lease"
        if not path.is_file():
            return False
        uri = path.absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0, isolation_level=None)) as lock:
            try:
                lock.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchone()
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    return True
                raise
        return False

    @contextmanager
    def claim(self, *, wait_seconds: float = 0, shared: bool = False) -> Iterator[None]:
        """Hold a cross-process lease until close or process death."""
        directory = self.journal.path.parent
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / f"{self.id}.lease"
        _create_private_database(path)
        with closing(sqlite3.connect(path, timeout=wait_seconds, isolation_level=None)) as lock:
            try:
                if shared:
                    lock.execute("BEGIN")
                    lock.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchone()
                else:
                    lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    raise CoordinatorBusy("Another coordinator owns this stream") from exc
                raise
            yield

    async def record(
        self, command: str, kind: str, body: dict[str, Any], *,
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
    ) -> int:
        """Append an event and return its own sequence, including on replay."""
        async with self._lock:
            sequence, cancelled = await drain_write(
                self.journal.append_event(
                    stream=self.id,
                    workspace=self.workspace,
                    parent=self.parent,
                    category=self.category,
                    expected_tail=self.tail,
                    command=command,
                    kind=kind,
                    body=body,
                    **({"before_insert": before_insert} if before_insert else {}),
                )
            )
            self.tail = max(self.tail, sequence)
            if cancelled:
                raise cancelled
            return sequence

    async def record_group(
        self, events: list[tuple[str, str, dict[str, Any]]], *,
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
    ) -> list[int]:
        """Publish ready events in order under one stream cursor and commit."""
        async with self._lock:
            def append(db):
                if before_insert is not None:
                    before_insert(db)
                sequences = []
                tail = self.tail
                for command, kind, body in events:
                    sequence = self.journal.append_in_transaction(
                        db, stream=self.id, workspace=self.workspace, parent=self.parent,
                        category=self.category, expected_tail=tail, command=command, kind=kind, body=body,
                    )
                    sequences.append(sequence)
                    tail = max(tail, sequence)
                return sequences, tail

            (sequences, self.tail), cancelled = await drain_write(self.journal.commit_receipt(append))
            if cancelled:
                raise cancelled
            return sequences
