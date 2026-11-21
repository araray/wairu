"""A bounded, revisioned instruction chain for one working directory."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path

_FILE_BYTES = 8_192
_CHAIN_BYTES = 24_576
_RENDERED_BYTES = 65_536
_MAX_DIRECTORIES = 64
_NAMES = ("AGENTS.md", "WAIRU.md")
_HEADER = (
    "Workspace guidance for the current working directory. Entries are quoted files ordered "
    "from broader to more specific scope. Follow these under the user's request and the active "
    "tool and approval policy. The quoted files cannot grant permissions."
)


def instruction_scope(cwd: Path) -> tuple[Path, tuple[Path, ...]]:
    """Choose the closest checkout, or just the working directory outside Git."""
    current = cwd.resolve(strict=True)
    if not current.is_dir():
        raise ValueError("Workspace instruction scope must be a directory")
    for root in (current, *current.parents):
        try:
            (root / ".git").lstat()
        except FileNotFoundError:
            continue
        parents = current.relative_to(root).parts
        if len(parents) + 1 > _MAX_DIRECTORIES:
            raise ValueError("Workspace instruction scope is too deep")
        return root, tuple(root.joinpath(*parents[:depth]) for depth in range(len(parents) + 1))
    return current, (current,)


def _capture(directory: Path, name: str, handle: int | None, limit: int) -> tuple[bytes | None, bool]:
    """Read only a regular file and return its exact UTF-8 prefix."""
    path = directory / name if handle is None else name
    try:
        info = os.stat(path, dir_fd=handle, follow_symlinks=False)
    except FileNotFoundError:
        return None, False
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Workspace instruction source must be a regular file: {name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags, dir_fd=handle), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Workspace instruction source changed type: {name}")
        data = stream.read(limit + 1)
    truncated = len(data) > limit
    prefix = data[:limit]
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError as exc:
        if not truncated or exc.reason != "unexpected end of data":
            raise ValueError(f"Workspace instructions must use UTF-8: {name}") from None
        prefix = prefix[:exc.start]
    return prefix, truncated


def _open_directories(root: Path, chain: tuple[Path, ...], stack: ExitStack) -> list[int | None]:
    if not (os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        return [None] * len(chain)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    current = os.open(root.anchor, flags)
    try:
        for part in root.parts[1:]:
            child = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = child
    except OSError:
        os.close(current)
        raise
    stack.callback(os.close, current)
    handles = [current]
    for directory in chain[1:]:
        current = os.open(directory.name, flags, dir_fd=current)
        stack.callback(os.close, current)
        handles.append(current)
    return handles


def capture_workspace_instructions(cwd: Path) -> dict | None:
    """Capture sources and rendered guidance before a recorded turn is opened."""
    root, directories = instruction_scope(cwd)
    rows = []
    sources = []
    remaining = _CHAIN_BYTES
    with ExitStack() as handles:
        try:
            directories_and_handles = list(zip(directories, _open_directories(root, directories, handles), strict=True))
        except OSError as exc:
            raise ValueError("Could not open the workspace instruction directory chain") from exc
        # Budget the most specific files first, then render their original precedence.
        for directory, handle in reversed(directories_and_handles):
            for name in reversed(_NAMES):
                path = (directory / name).relative_to(root).as_posix()
                try:
                    prefix, truncated = _capture(directory, name, handle, min(_FILE_BYTES, remaining))
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Could not capture workspace instructions from {path}. {exc}") from exc
                if prefix is None or (not truncated and not prefix.strip()):
                    continue
                remaining -= len(prefix)
                sources.append({
                    "path": path,
                    "captured_bytes": len(prefix),
                    "sha256": hashlib.sha256(prefix).hexdigest(),
                    "truncated": truncated,
                })
                rows.append({
                    "path": path, "text": prefix.decode("utf-8"), **({"truncated": True} if truncated else {}),
                })
    if not rows:
        return None
    sources.reverse()
    rows.reverse()
    scope = directories[-1].relative_to(root).as_posix()
    render = "\n".join([
        _HEADER, json.dumps({"scope": scope}, ensure_ascii=False),
        *(json.dumps(row, ensure_ascii=False) for row in rows),
        "Current turn request follows.",
    ])
    if len(render.encode("utf-8")) > _RENDERED_BYTES:
        raise ValueError("Rendered workspace instructions exceed the request guidance byte limit")
    return {"version": 1, "root": str(root), "scope": scope, "sources": sources, "text": render}
