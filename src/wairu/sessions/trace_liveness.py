"""Advisory lifetime evidence for a local native trace writer."""

from __future__ import annotations

import errno

try:
    import fcntl
except ImportError:
    fcntl = None

WRITER_LOCK = "flock-v1"


def hold_writer_lock(stream) -> bool:
    if fcntl is None:
        return False
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def writer_lock_held(stream) -> bool | None:
    if fcntl is None:
        return None
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        return True if exc.errno in (errno.EACCES, errno.EAGAIN) else None
    return False
