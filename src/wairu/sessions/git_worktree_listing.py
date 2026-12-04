"""List registered Git worktrees from Git's own administrative data.

Git before 2.36 rejects `worktree list --porcelain -z` (exit 129), and the
line-delimited porcelain output prints registered paths verbatim. A checkout
whose name contains a real newline can therefore mimic another field or row
even with `core.quotePath=true`, so that output must not be trusted for the
fallback. Instead, this module reconstructs the same records from the
administrative files Git itself maintains under `<common-dir>/worktrees`,
where paths are stored raw in the per-worktree `gitdir` pointer and are
never quoted or escaped.
"""

from __future__ import annotations

import os
from pathlib import Path


def _trimmed(path: Path) -> bytes | None:
    try:
        return path.read_bytes().removesuffix(b"\n")
    except OSError:
        return None


def _head_fields(git, origin: Path, head_file: Path) -> dict[str, bytes]:
    fields: dict[str, bytes] = {}
    content = _trimmed(head_file)
    if content is None:
        return fields
    if content.startswith(b"ref: "):
        ref = content[len(b"ref: "):]
        oid = _resolve(git, origin, ref)
        if oid is None:
            return fields
        fields["branch"] = ref
        fields["HEAD"] = oid
        return fields
    fields["detached"] = b""
    fields["HEAD"] = content
    return fields


def _resolve(git, origin: Path, ref: bytes) -> bytes | None:
    result = git(origin, "rev-parse", "--verify", "--quiet", os.fsdecode(ref) + "^{commit}",
                 allowed=(0, 1))
    if result.returncode:
        return None
    return result.stdout.removesuffix(b"\n")


def _row(git, origin: Path, worktree: bytes, admin: Path | None, *, main: bool) -> dict[str, bytes]:
    row = {"worktree": worktree}
    head_file = admin / "HEAD" if admin is not None else None
    if head_file is not None:
        row.update(_head_fields(git, origin, head_file))
    if not main:
        locked = _trimmed(admin / "locked") if admin is not None else None
        if (admin / "locked").is_file():
            row["locked"] = locked if locked else b""
        pointer = Path(os.fsdecode(worktree)) / ".git"
        if not (Path(os.fsdecode(worktree)).is_dir() and pointer.exists()):
            row["prunable"] = b"worktree directory or Git pointer is missing"
    return row


def registered_worktrees(git, origin: Path, common: Path) -> list[dict[str, bytes]]:
    """Return one record per registered worktree, mirroring porcelain fields."""
    rows = []
    main: bytes | None = None
    if common.name == ".git":
        main = os.fsencode(common.parent)
    else:
        # A custom GIT_DIR (`--separate-git-dir`, including a directory name
        # with a real newline): mirror `get_main_worktree`, which resolves the
        # common Git directory and strips a trailing `/.git` if present. The
        # caller already supplies that resolved common directory, so it is the
        # authoritative primary registration; no pointer or porcelain output
        # is consulted (both would truncate at the newline).
        resolved = os.fsencode(common)
        main = resolved[:-len(b"/.git")] if resolved.endswith(b"/.git") else resolved
    if not main:
        raise ValueError("Git worktree administrative data is unavailable")
    rows.append(_row(git, origin, main, None, main=True))
    admin_root = common / "worktrees"
    if admin_root.is_dir():
        for entry in sorted(admin_root.iterdir()):
            pointer = entry / "gitdir"
            if not pointer.is_file():
                continue
            stored = _trimmed(pointer)
            if not stored or not stored.endswith(b"/.git"):
                raise ValueError("Git worktree administrative data is inconsistent")
            worktree = stored[:-len(b"/.git")]
            rows.append(_row(git, origin, worktree, entry, main=False))
    return rows
