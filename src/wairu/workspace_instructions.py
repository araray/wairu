"""A bounded, revisioned instruction chain for one working directory."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Collection, Sequence
from contextlib import ExitStack
from pathlib import Path

from wairu.plugins.workspace import resolve_workspace_path

_FILE_BYTES = 8_192
_CHAIN_BYTES = 24_576
_RENDERED_BYTES = 65_536
_MAX_DIRECTORIES = 64
_NAMES = ("AGENTS.md", "WAIRU.md")
_HEADER = (
    "Workspace guidance from the current checkout. Each quoted file applies to its own "
    "directory and descendants. More specific guidance refines broader guidance. Follow "
    "these under the user's request and the active tool and approval policy."
)
_REQUEST = "Current turn request follows."


def scoped_instructions_enabled(project, *, default: bool = False) -> bool:
    from wairu.project_context import DEFAULT_CONTEXT_FILE

    if not isinstance(project, dict) or not project.get("enabled", True):
        return False
    if "scoped_instructions" in project:
        return project["scoped_instructions"] is True
    if not default or project.get("context_file", DEFAULT_CONTEXT_FILE) != DEFAULT_CONTEXT_FILE:
        return False
    try:
        from llmcore.api import LLMCore

        from wairu.sessions.tool_dispatch import supports_request_guidance
    except ImportError:
        return False
    return supports_request_guidance(LLMCore)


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
        return root, _directory_chain(root, current)
    return current, (current,)


def _directory_chain(root: Path, directory: Path) -> tuple[Path, ...]:
    relative = directory.relative_to(root).parts
    if len(relative) + 1 > _MAX_DIRECTORIES:
        raise ValueError("Workspace instruction scope is too deep")
    return tuple(root.joinpath(*relative[:depth]) for depth in range(len(relative) + 1))


def read_regular_prefix(directory: Path, name: str, handle: int | None, limit: int) -> tuple[bytes | None, bool]:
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


def open_directory_chain(root: Path, chain: tuple[Path, ...], stack: ExitStack) -> list[int | None]:
    """Keep the directory chain open without following symlinks where supported."""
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


def _snapshot(root: Path, directories: tuple[Path, ...], selected: Collection[Path], remaining: int) -> dict:
    rows = []
    sources = []
    scanned = []
    with ExitStack() as handles:
        try:
            directories_and_handles = list(zip(directories, open_directory_chain(root, directories, handles), strict=True))
        except OSError as exc:
            raise ValueError("Could not open the workspace instruction directory chain") from exc
        # Budget the most specific files first, then render their original precedence.
        for directory, handle in reversed(directories_and_handles):
            if directory not in selected:
                continue
            scanned.append(directory.relative_to(root).as_posix())
            for name in reversed(_NAMES):
                path = (directory / name).relative_to(root).as_posix()
                try:
                    prefix, truncated = read_regular_prefix(directory, name, handle, min(_FILE_BYTES, remaining))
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
    sources.reverse()
    rows.reverse()
    scope = directories[-1].relative_to(root).as_posix()
    render = "\n".join([
        _HEADER, json.dumps({"scope": scope}, ensure_ascii=False),
        *(json.dumps(row, ensure_ascii=False) for row in rows),
        _REQUEST,
    ]) if rows else ""
    if len(render.encode("utf-8")) > _RENDERED_BYTES:
        raise ValueError("Rendered workspace instructions exceed the request guidance byte limit")
    return {
        "version": 1, "root": str(root), "scope": scope, "sources": sources, "text": render,
        "scanned": list(reversed(scanned)),
    }


def capture_workspace_instructions(cwd: Path) -> dict:
    """Capture the launch scope, including directories without guidance files."""
    root, directories = instruction_scope(cwd)
    return _snapshot(root, directories, directories, _CHAIN_BYTES)


def workspace_guidance_as_context(guidance: str) -> str:
    """Use the captured chain in a context field separate from the request."""
    return guidance.removesuffix(f"\n{_REQUEST}")


def capture_file_instructions(target: str, allowed_dirs: list[str], snapshots: Sequence[dict]) -> dict | None:
    """Discover new directories for a verified built-in file result."""
    root = Path(snapshots[0]["root"])
    try:
        file = resolve_workspace_path(target, allowed_dirs)
    except PermissionError:
        return None
    if file != Path(target) or not file.is_relative_to(root) or file == root:
        return None
    roots = (Path(value).expanduser().resolve() for value in allowed_dirs)
    permitted = (path for path in roots if file.is_relative_to(path))
    boundary = min(permitted, key=lambda path: len(path.parts), default=root)
    if not boundary.is_relative_to(root):
        boundary = root
    directories = _directory_chain(root, file.parent)
    for directory in directories[1:]:
        try:
            (directory / ".git").lstat()
        except FileNotFoundError:
            continue
        return None
    seen = {name for snapshot in snapshots for name in snapshot["scanned"]}
    selected = {
        directory for directory in directories
        if directory.is_relative_to(boundary) and directory.relative_to(root).as_posix() not in seen
    }
    if not selected:
        return None
    used = sum(source["captured_bytes"] for snapshot in snapshots for source in snapshot["sources"])
    return _snapshot(root, directories, selected, max(0, _CHAIN_BYTES - used))


def assemble_workspace_guidance(snapshots: Sequence[dict]) -> str | None:
    """Render the admitted scope blocks in order while sharing one prompt budget."""
    blocks = [snapshot["text"] for snapshot in snapshots if snapshot["text"]]
    if not blocks:
        return None
    if len(blocks) == 1:
        return blocks[0]
    body = [text.removeprefix(_HEADER + "\n").removesuffix("\n" + _REQUEST) for text in blocks]
    text = "\n".join([_HEADER, *body, _REQUEST])
    if len(text.encode("utf-8")) > _RENDERED_BYTES:
        raise ValueError("Combined workspace guidance exceeds the request guidance byte limit")
    return text
