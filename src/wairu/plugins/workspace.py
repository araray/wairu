"""Filesystem policy shared by the built-in workspace tools."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

file_reference_dirs: ContextVar[tuple[str, ...]] = ContextVar("file_reference_dirs", default=())
WORKSPACE_PATH_PREFIX = "workspace_path_prefix"
read_path_hints: ContextVar[bool] = ContextVar("read_path_hints", default=False)


@contextmanager
def read_path_hint_scope(enabled: bool):
    token = read_path_hints.set(enabled)
    try:
        yield
    finally:
        read_path_hints.reset(token)


def resolve_workspace_path(path: str, allowed_dirs: list[str], *, reference_dirs: tuple[str, ...] = ()) -> Path:
    """Return a canonical path inside a configured root, or raise PermissionError."""
    candidate = Path(path).expanduser().resolve()
    if (allowed_dirs and not any(candidate.is_relative_to(Path(root).expanduser().resolve()) for root in allowed_dirs)
            and not any(candidate.is_relative_to(root) for root in reference_dirs)):
        raise PermissionError(f"Path {path} is outside allowed directories")
    return candidate


@contextmanager
def open_canonical_directory(path: Path, *, create: bool = False):
    """Open a resolved directory without following new links in its ancestry."""
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        if create and path.resolve() == path:
            path.mkdir(parents=True, exist_ok=True)
        if path.resolve(strict=True) != path:
            raise OSError("Directory path changed since resolution")
        yield None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    handle = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=handle)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, dir_fd=handle)
                except FileExistsError:
                    pass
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


@contextmanager
def stage_new_private_file(path: Path):
    """Publish an owner-only file when its writer returns successfully."""
    path = path.expanduser()
    directory = path.parent.resolve(strict=True)
    name = f".wairu-{uuid4().hex}"
    with open_canonical_directory(directory) as parent:
        temporary = directory / name if parent is None else name
        destination = directory / path.name if parent is None else path.name
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, destination, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(temporary, dir_fd=parent)


def write_new_private_file(path: Path, data: bytes) -> None:
    """Publish a complete owner-only file without replacing a destination."""
    with stage_new_private_file(path) as stream:
        if stream.write(data) != len(data):
            raise OSError("Short write to portable file")
