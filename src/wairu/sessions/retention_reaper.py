"""Shared process and lease handling for private retained byte stores."""

from __future__ import annotations

import os
import selectors
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from wairu.sessions.trace_bodies import _lease, _open_capture_directory, _private_file

_MAX_SLEEP = 15
_LAUNCHER = """
import sys
sys.path.insert(0, sys.argv[1])
from wairu.sessions.retention_reaper import _run
_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
"""


def ensure_reaper(root: Path, kind: str) -> None:
    """Hand the private store's singleton lease to a detached process."""
    root = root.absolute()
    with (
        _open_capture_directory(root) as store_fd,
        _lease("reaper.start", directory_fd=store_fd, wait=True),
        ExitStack() as inherited,
    ):
        try:
            descriptor = inherited.enter_context(_lease("reaper.lease", directory_fd=store_fd))
        except BlockingIOError:
            return
        process = _start_reaper(kind, root, store_fd, descriptor)
    threading.Thread(target=process.wait, name="wairu-retention-reaper-wait", daemon=True).start()


def _start_reaper(kind: str, root: Path, store_fd: int, descriptor: int) -> subprocess.Popen:
    ready, ready_signal = os.pipe()
    try:
        try:
            # Load the same package as the publisher, independent of cwd and PYTHONPATH.
            package_root = Path(__file__).resolve().parents[2]
            process = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", _LAUNCHER, str(package_root), kind, str(root), str(store_fd),
                 str(descriptor), str(ready_signal)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                cwd=root, start_new_session=True, pass_fds=(store_fd, descriptor, ready_signal),
            )
        finally:
            os.close(ready_signal)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(ready, selectors.EVENT_READ)
                if selector.select(timeout=5) and os.read(ready, 1) == b"1":
                    return process
            raise OSError("Retention reaper did not initialize")
        except BaseException:
            process.kill()
            process.wait()
            raise
    finally:
        os.close(ready)


def _run(kind: str, root: str, store_fd: int, descriptor: int, ready: int) -> None:
    import fcntl

    if kind == "trace":
        from wairu.sessions.trace_body_reaper import next_trace_body_check

        def check():
            return next_trace_body_check(store_fd)
    elif kind == "output":
        from wairu.sessions.artifact_reaper import next_output_check

        def check():
            return next_output_check(Path(root), store_fd)
    else:
        raise ValueError("Unknown retention store")

    try:
        lease = _private_file(descriptor)
        current = os.stat("reaper.lease", dir_fd=store_fd, follow_symlinks=False)
        if not os.path.samestat(lease, current):
            raise ValueError("Retention lease differs from the private store")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            os.write(ready, b"1")
        except BrokenPipeError:
            pass
        finally:
            os.close(ready)
        while True:
            deadline = check()
            if deadline is None:
                # A publisher racing this exit is seen here or takes the lease after us.
                with _lease("reaper.start", directory_fd=store_fd, wait=True):
                    deadline = check()
                    if deadline is None:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                        return
            time.sleep(max(0, min(_MAX_SLEEP, deadline - time.time())))
    except FileNotFoundError:
        return
    finally:
        os.close(descriptor)
        os.close(store_fd)
