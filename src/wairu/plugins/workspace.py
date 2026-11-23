"""Filesystem policy shared by the built-in workspace tools."""

import os
from contextlib import contextmanager
from pathlib import Path


def resolve_workspace_path(path: str, allowed_dirs: list[str]) -> Path:
    """Return a canonical path inside a configured root, or raise PermissionError."""
    candidate = Path(path).expanduser().resolve()
    if allowed_dirs and not any(
        candidate.is_relative_to(Path(root).expanduser().resolve()) for root in allowed_dirs
    ):
        raise PermissionError(f"Path {path} is outside allowed directories")
    return candidate


@contextmanager
def open_canonical_directory(path: Path):
    """Open a resolved directory without following new links in its ancestry."""
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        if path.resolve(strict=True) != path:
            raise OSError("Directory path changed since resolution")
        yield None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    handle = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=handle)
            os.close(handle)
            handle = child
        yield handle
    finally:
        os.close(handle)


@contextmanager
def open_canonical_file(path: Path):
    """Open the lexical target after containment has already been checked."""
    with open_canonical_directory(path.parent) as parent:
        if parent is None:
            if path.resolve(strict=True) != path:
                raise OSError("File path changed since resolution")
            with path.open("rb") as stream:
                if path.resolve(strict=True) != path or not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                    raise OSError("File path changed during open")
                yield stream
        else:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                yield stream
