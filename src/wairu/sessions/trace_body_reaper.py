"""Expire private HTTP bodies after the capture host exits."""

import os
import re
import time
from pathlib import Path

from wairu.sessions.retention_reaper import ensure_reaper as ensure_retention_reaper
from wairu.sessions.trace_bodies import _ACTIVE_RETRY, _inventory, _lease, _open_capture_directory

_WORKSPACE = re.compile(r"[0-9a-f]{64}")


def ensure_reaper(root: Path) -> None:
    ensure_retention_reaper(root, "trace")


def next_trace_body_check(store_fd):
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
