"""Filesystem policy shared by the built-in workspace tools."""

import os
import stat
from collections.abc import Callable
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


def repeated_workspace_path(path: str, resolve: Callable[[str], Path], *, kind: str | None = None) -> str | None:
    """Suggest a relative name for a missing, mistakenly prefixed local path."""
    requested = Path(path)
    if requested.anchor or not requested.parts or ".." in requested.parts:
        return None
    try:
        root = resolve(".")
        if requested.parts[0] != root.name:
            return None
        original = resolve(path)
        if original != root / requested or original.exists():
            return None
        relative = Path(*requested.parts[1:])
        candidate = resolve(str(relative))
        if candidate != root / relative:
            return None
        if candidate == root:
            with open_canonical_directory(root):
                mode = stat.S_IFDIR
        else:
            with open_canonical_directory(candidate.parent) as parent:
                target = candidate if parent is None else candidate.name
                mode = os.stat(target, dir_fd=parent, follow_symlinks=False).st_mode
    except (OSError, RuntimeError, ValueError):
        return None
    directory_candidate = kind != "file" and stat.S_ISDIR(mode)
    file_candidate = kind != "dir" and stat.S_ISREG(mode)
    return str(relative) if directory_candidate or file_candidate else None


def missing_workspace_read_path(
    path: str, resolve: Callable[[str], Path] | None, *, label: str, kind: str | None = None,
) -> dict[str, str]:
    error = f"{label} not found: {path}"
    if resolve is not None and read_path_hints.get():
        if (relative := repeated_workspace_path(path, resolve, kind=kind)) is not None:
            return {
                "error": error + ". The path repeats the workspace folder name. Retry with suggested_path as path.",
                "error_code": WORKSPACE_PATH_PREFIX,
                "suggested_path": relative,
            }
    return {"error": error}


def _supports_directory_descriptors() -> bool:
    return os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")


def supports_nofollow_reads() -> bool:
    """Whether the canonical file reader can reject links throughout the path."""
    return os.name == "nt" or _supports_directory_descriptors()


@contextmanager
def open_canonical_directory(path: Path, *, create: bool = False):
    """Open a resolved directory and flush any new entries on the way to it."""
    if not _supports_directory_descriptors():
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
                os.fsync(handle)
                child = os.open(component, flags, dir_fd=handle)
            os.close(handle)
            handle = child
        yield handle
    finally:
        os.close(handle)


@contextmanager
def open_canonical_file(path: Path):
    """Open the lexical target after containment has already been checked."""
    if os.name == "nt":
        from wairu.plugins.windows_paths import open_canonical_windows_file

        with open_canonical_windows_file(path) as stream:
            yield stream
        return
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
