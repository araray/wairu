"""Expire private HTTP bodies after the capture host exits."""

from __future__ import annotations

import os
import re
import selectors
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from wairu.sessions.trace_bodies import (
    _ACTIVE_RETRY,
    _inventory,
    _lease,
    _open_capture_directory,
    _private_file,
)

_WORKSPACE = re.compile(r"[0-9a-f]{64}")
_MAX_SLEEP = 15
_LAUNCHER = """
import sys
sys.path.insert(0, sys.argv[1])
from wairu.sessions.trace_body_reaper import _run
_run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
"""


def ensure_reaper(root: Path) -> None:
    """Hand the singleton lease to a process that can outlive this host."""
    with (
        _open_capture_directory(root) as store_fd,
        _lease("reaper.start", directory_fd=store_fd, wait=True),
        ExitStack() as inherited,
    ):
        try:
            descriptor = inherited.enter_context(_lease("reaper.lease", directory_fd=store_fd))
        except BlockingIOError:
            return  # Another process already owns the reaper lease.
        process = _start_reaper(store_fd, descriptor)
    threading.Thread(target=process.wait, name="wairu-trace-reaper-wait", daemon=True).start()


def _start_reaper(store_fd: int, descriptor: int) -> subprocess.Popen:
    ready, ready_signal = os.pipe()
    try:
        try:
            # Load the exact package the host loaded. The checkout and inherited
            # PYTHONPATH cannot replace the code used to remove private files.
            package_root = Path(__file__).resolve().parents[2]
            process = subprocess.Popen(
                [sys.executable, "-I", "-c", _LAUNCHER, str(package_root), str(store_fd),
                 str(descriptor), str(ready_signal)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, pass_fds=(store_fd, descriptor, ready_signal),
            )
        finally:
            os.close(ready_signal)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(ready, selectors.EVENT_READ)
                if selector.select(timeout=5) and os.read(ready, 1) == b"1":
                    return process
            raise OSError("HTTP body reaper did not initialize")
        except BaseException:
            process.kill()
            process.wait()
            raise
    finally:
        os.close(ready)


def _next_check(store_fd):
    next_check = None
    for workspace in os.listdir(store_fd):
        if not _WORKSPACE.fullmatch(workspace):
            continue
        try:
            with _open_capture_directory(workspace, directory_fd=store_fd) as fd, _lease("inventory.lock", directory_fd=fd):
                check = _inventory(fd, measure=False).next_check
        except BlockingIOError:
            check = time.time() + _ACTIVE_RETRY
        except (OSError, ValueError):
            continue
        if check is not None:
            next_check = check if next_check is None else min(next_check, check)
    return next_check


def _run(store_fd: int, descriptor: int, ready: int) -> None:
    import fcntl

    try:
        lease = _private_file(descriptor)
        current = os.stat("reaper.lease", dir_fd=store_fd, follow_symlinks=False)
        if (lease.st_dev, lease.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("HTTP body reaper lease differs from the private store")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            os.write(ready, b"1")
        except BrokenPipeError:
            pass  # The capture host disappeared while the reaper started.
        finally:
            os.close(ready)
        while True:
            deadline = _next_check(store_fd)
            if deadline is None:
                # A capture starting while we go idle either appears in this
                # rescan or takes the lease after we close it under the gate.
                with _lease("reaper.start", directory_fd=store_fd, wait=True):
                    deadline = _next_check(store_fd)
                    if deadline is None:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                        return
            time.sleep(max(0, min(_MAX_SLEEP, deadline - time.time())))
    except FileNotFoundError:
        return  # The owner removed the private store.
    finally:
        os.close(descriptor)
        os.close(store_fd)
