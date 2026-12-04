"""Remove expired bytes independently of the workspace that produced them."""

import os
import re
import sqlite3
import time
from contextlib import ExitStack
from pathlib import Path

from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
)
from wairu.sessions.tool_artifacts import (
    _OUTPUT_CATEGORY_PARAMETERS,
    _TURN_DIRECTORY,
    OUTPUT_CATEGORIES,
    WorkspaceOutputQuota,
    output_expiry,
)
from wairu.sessions.trace_bodies import _ACTIVE_RETRY, _check_private_file, _open_capture_directory

_OUTPUT_FILE = re.compile(r"(?:[0-9a-f]{32}\.bin|tmp[a-z0-9_]{8}\.part)")


def _expires(directory_fd):
    with os.scandir(directory_fd) as files:
        entries = {}
        for entry in files:
            if not _OUTPUT_FILE.fullmatch(entry.name):
                raise ValueError("Unexpected retained output file name")
            info = entry.stat(follow_symlinks=False)
            _check_private_file(info)
            entries[entry.name] = output_expiry(entry.name, info)
        return entries


def _inspect(journal, store_fd):
    candidates = []
    with journal.transaction() as db:
        allocations = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tool_output_allocations'"
        ).fetchone()
        for stream in os.listdir(store_fd):
            if not _TURN_DIRECTORY.fullmatch(stream):
                continue
            scope = db.execute(
                f"SELECT workspace, category FROM streams WHERE id=? AND category IN ({_OUTPUT_CATEGORY_PARAMETERS})",
                (stream, *OUTPUT_CATEGORIES),
            ).fetchone()
            if scope is None:
                continue
            reserved = allocations and db.execute(
                "SELECT 1 FROM tool_output_allocations WHERE turn=?", (stream,)
            ).fetchone()
            candidates.append((stream, scope["workspace"], scope["category"], bool(reserved)))
    return candidates


def _reclaim(journal, store_fd, stream, workspace, category):
    lease = JournalWriter(journal, workspace, "", category, stream)
    # Wait for the journal writer before taking the shared turn lease.
    # Keep the lease until the transaction commits.
    with ExitStack() as guards, journal.transaction(write=True) as db:
        guards.enter_context(lease.claim(shared=True))
        now = time.time()
        with _open_capture_directory(stream, directory_fd=store_fd) as fd:
            entries = _expires(fd)
            remaining = []
            removed = False
            for file, expiry in entries.items():
                if expiry <= now:
                    os.unlink(file, dir_fd=fd)
                    removed = True
                else:
                    remaining.append(expiry)
            if removed:
                os.fsync(fd)
            if not remaining and os.path.samestat(os.fstat(fd), os.stat(stream, dir_fd=store_fd, follow_symlinks=False)):
                os.rmdir(stream, dir_fd=store_fd)
                os.fsync(store_fd)
        WorkspaceOutputQuota._prepare(db)
        db.execute("DELETE FROM tool_output_allocations WHERE turn=?", (stream,))
    return min(remaining, default=None)


def next_output_check(root: Path, store_fd: int) -> float | None:
    if not os.path.samestat(os.fstat(store_fd), root.lstat()):
        return None
    journal = SessionJournal(root.parent)
    try:
        candidates = _inspect(journal, store_fd)
    except (FileNotFoundError, UninitializedJournal):
        return None
    except sqlite3.OperationalError:
        return time.time() + _ACTIVE_RETRY
    now = time.time()
    deadline = None
    for stream, workspace, category, reserved in candidates:
        try:
            with _open_capture_directory(stream, directory_fd=store_fd) as fd:
                earliest = min(_expires(fd).values(), default=0)
            if reserved or earliest <= now:
                earliest = _reclaim(journal, store_fd, stream, workspace, category)
        except (CoordinatorBusy, FileNotFoundError, sqlite3.OperationalError):
            earliest = now + _ACTIVE_RETRY
        except (OSError, ValueError):
            continue
        if earliest is not None:
            deadline = earliest if deadline is None else min(deadline, earliest)
    return deadline
