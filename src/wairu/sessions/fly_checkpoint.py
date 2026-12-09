"""Select and read a Fly checkpoint before initializing a runtime."""

import errno
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path

from wairu.sessions.darwin_attempts import FLY_ATTEMPTS
from wairu.sessions.darwin_effects import fly_checkpoint_lease

MAX_FLY_CHECKPOINT_BYTES = 16 * 1024 * 1024


class FlyCheckpointTooLarge(ValueError):
    """A checkpoint exceeded the local reader's size limit."""


def _open_nonblocking(path, flags):
    return os.open(path, flags | os.O_NONBLOCK)


def read_fly_checkpoint(path: Path) -> dict:
    with open(path, "rb", opener=_open_nonblocking) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(errno.EINVAL, "Fly checkpoint must be a regular file", path)
        content = stream.read(MAX_FLY_CHECKPOINT_BYTES + 1)
    if len(content) > MAX_FLY_CHECKPOINT_BYTES:
        raise FlyCheckpointTooLarge("Fly checkpoint exceeds the reader's size limit.")
    checkpoint = json.loads(content)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("extra", {}), dict):
        raise ValueError("Invalid Fly checkpoint.")
    session_id = checkpoint.get("session_id", "")
    iteration = checkpoint.get("iteration", 0)
    if not isinstance(session_id, str) or "/" in session_id or "\\" in session_id:
        raise ValueError("Invalid Fly checkpoint session.")
    if type(iteration) is not int or not 0 <= iteration < 2**63:
        raise ValueError("Invalid Fly checkpoint iteration.")
    return checkpoint


def fly_checkpoint_workspace(extra: dict) -> str | None:
    if "checkpoint_workspace" in extra:
        scope = extra["checkpoint_workspace"]
        if not isinstance(scope, str) or not Path(scope).is_absolute():
            raise ValueError("Invalid Fly workspace binding.")
        return scope
    # Older Darwin checkpoints bind individual receipts to the workspace.
    for key in (FLY_ATTEMPTS, "darwin_effect"):
        if isinstance(record := extra.get(key), dict) and isinstance(scope := record.get("workspace"), str):
            return scope
    for key in ("darwin_effect_history", "darwin_recovered_effects"):
        if isinstance(records := extra.get(key), list) and records:
            first = records[0]
            if isinstance(first, dict) and isinstance(scope := first.get("workspace"), str):
                return scope
    return None


def _legacy_workspace(path: Path) -> str | None:
    try:
        return fly_checkpoint_workspace(read_fly_checkpoint(path).get("extra", {}))
    except (OSError, ValueError, RecursionError):
        return None


def select_fly_checkpoint(
    primary: Path, legacy: Path | None, workspace: str, *, leases: ExitStack | None = None,
) -> Path:
    """Use the former default only when it still belongs to this workspace."""
    if leases is not None:
        leases.enter_context(fly_checkpoint_lease(primary).claim())
    if legacy is None or primary.exists() or _legacy_workspace(legacy) != workspace:
        return primary
    if leases is None:
        return legacy

    # The workspace lease covers both paths. An older executable may also
    # hold the legacy file's lease, so recheck its binding after claiming it.
    with ExitStack() as old_lease:
        old_lease.enter_context(fly_checkpoint_lease(legacy).claim())
        if _legacy_workspace(legacy) == workspace:
            leases.enter_context(old_lease.pop_all())
            return legacy
    return primary
