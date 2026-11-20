"""Filesystem policy shared by the built-in workspace tools."""

from pathlib import Path


def resolve_workspace_path(path: str, allowed_dirs: list[str]) -> Path:
    """Return a canonical path inside a configured root, or raise PermissionError."""
    candidate = Path(path).expanduser().resolve()
    if allowed_dirs and not any(
        candidate.is_relative_to(Path(root).expanduser().resolve()) for root in allowed_dirs
    ):
        raise PermissionError(f"Path {path} is outside allowed directories")
    return candidate
