"""Bound and fingerprint the local files observed around a spec verifier."""

import hashlib
import os
import stat
import subprocess
from pathlib import Path
from threading import Timer
from time import monotonic

from wairu.git_environment import repository_environment
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.journal import contract_digest
from wairu.sessions.workflow_discovery import is_roster_path


def valid_check_path(path: object) -> bool:
    return is_roster_path(path) and not any(part.casefold() == ".git" for part in Path(path).parts)


def valid_input_scope(scope: object) -> bool:
    return (
        isinstance(scope, dict) and scope.keys() == {"version", "paths", "max_paths", "max_bytes", "seconds"}
        and type(scope["version"]) is int and scope["version"] == 1
        and all(type(scope[name]) is int and scope[name] > 0 for name in ("max_paths", "max_bytes", "seconds"))
        and isinstance(scope["paths"], list) and len(scope["paths"]) <= scope["max_paths"]
        and all(valid_check_path(path) for path in scope["paths"])
        and scope["paths"] == sorted(set(scope["paths"]))
    )


def _git_paths(root: Path, scope: dict, deadline: float) -> set[str]:
    limit = scope["max_paths"] * 4096
    with subprocess.Popen(
        ["git", "--no-pager", "--no-replace-objects", "-C", str(root),
         "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={**repository_environment(), "GIT_ALLOW_PROTOCOL": "", "LC_ALL": "C"},
    ) as proc:
        timer = Timer(max(0, deadline - monotonic()), proc.kill)
        timer.start()
        try:
            data = proc.stdout.read(limit + 1)
            if len(data) > limit or proc.wait() != 0 or monotonic() >= deadline:
                raise ValueError("Could not enumerate bounded Git working files")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            timer.join()
    return {os.fsdecode(field) for field in data.split(b"\0") if field}


def _stamp(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _visible_stamp(path: Path) -> tuple | None:
    if path.resolve() != path:
        raise ValueError("Verifier input crosses a linked path")
    try:
        return _stamp(path.lstat())
    except FileNotFoundError:
        return None


def _file_input(path: Path, remaining: int, deadline: float) -> tuple[os.stat_result | None, str | None, int]:
    opened = False
    try:
        with open_canonical_file(path) as stream:
            opened = True
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > remaining:
                raise ValueError("Verifier input is not a regular file within the byte budget")
            digest = hashlib.sha256()
            read = 0
            while block := stream.read(min(65536, remaining - read + 1)):
                read += len(block)
                if read > remaining or monotonic() >= deadline:
                    raise ValueError("Verifier input exceeded its read budget")
                digest.update(block)
            if (
                read != before.st_size or _stamp(before) != _stamp(os.fstat(stream.fileno()))
                or _stamp(before) != _visible_stamp(path)
            ):
                raise ValueError("Verifier input changed during observation")
            return before, digest.hexdigest(), read
    except FileNotFoundError:
        if opened or _visible_stamp(path) is not None:
            raise ValueError("Verifier input changed or crosses a linked path") from None
        return None, None, 0


def observe_check_inputs(root: Path, scope: dict, required_paths: str | tuple[str, ...]) -> str | None:
    """Return only a complete fingerprint. A failed scan supplies no evidence."""
    deadline = monotonic() + scope["seconds"]
    try:
        paths = set(scope["paths"]) if scope["paths"] else _git_paths(root, scope, deadline)
        required = {required_paths} if isinstance(required_paths, str) else set(required_paths)
        paths.update(required)
        if len(paths) > scope["max_paths"] or any(not valid_check_path(path) for path in paths):
            return None
        remaining = scope["max_bytes"]
        rows = []
        observed = []
        for path in sorted(paths):
            if monotonic() >= deadline:
                return None
            source = root / path
            info, digest, read = _file_input(source, remaining, deadline)
            if info is None and path in scope["paths"]:
                return None
            remaining -= read
            mode = stat.S_IMODE(info.st_mode) if info is not None else None
            rows.append((path, mode, digest))
            observed.append((source, _stamp(info) if info is not None else None, digest))
        # A same-size rewrite can share the original filesystem timestamps.
        # Recheck the bytes under the same deadline and per-pass byte limit.
        remaining = scope["max_bytes"]
        for source, stamp, digest in observed:
            if monotonic() >= deadline:
                return None
            info, current_digest, read = _file_input(source, remaining, deadline)
            current_stamp = _stamp(info) if info is not None else None
            if current_stamp != stamp or current_digest != digest:
                return None
            remaining -= read
        if not scope["paths"] and _git_paths(root, scope, deadline) | required != paths:
            return None
        for source, stamp, _ in observed:
            if monotonic() >= deadline or _visible_stamp(source) != stamp:
                return None
        return contract_digest(rows) if monotonic() < deadline else None
    except (OSError, RuntimeError, ValueError, OverflowError):
        return None
