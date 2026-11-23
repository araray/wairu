"""Read and project the checkout's optional low-trust preferences."""

from __future__ import annotations

import tomllib
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wairu.workspace_instructions import (
    instruction_scope,
    open_directory_chain,
    read_regular_prefix,
)

_MAX_BYTES = 16_384


def _boolean(value: Any) -> bool:
    return type(value) is bool


def _positive_integer(ceiling: int):
    return lambda value: type(value) is int and 0 < value <= ceiling


_ALLOWED = {
    ("wairu", "interactive", "tui"): (_boolean, "expected a boolean"),
    ("wairu", "interactive", "tui_backend"): (
        lambda value: value in ("avui", "textual"), "expected avui or textual",
    ),
    ("wairu", "project", "git"): (_boolean, "expected a boolean"),
    ("wairu", "project", "max_chars"): (_positive_integer(8000), "expected an integer from 1 to 8000"),
    ("wairu", "context", "max_context_tokens"): (_positive_integer(32000), "expected an integer from 1 to 32000"),
    ("wairu", "context", "max_history_turns"): (_positive_integer(40), "expected an integer from 1 to 40"),
    ("wairu", "context", "max_history_tokens"): (_positive_integer(24000), "expected an integer from 1 to 24000"),
}
_TABLES = {key[:length] for key in _ALLOWED for length in (1, 2)}


@dataclass(frozen=True)
class RejectedPreference:
    keys: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class WorkspacePreferences:
    path: Path
    state: str
    values: dict[str, Any] = field(default_factory=dict, repr=False)
    rejected: tuple[RejectedPreference, ...] = ()


def _project(data: dict[str, Any], prefix: tuple[str, ...], rejected: list[RejectedPreference]) -> dict[str, Any]:
    result = {}
    for key, value in data.items():
        keys = (*prefix, key)
        if keys in _ALLOWED:
            accept, reason = _ALLOWED[keys]
            if accept(value):
                result[key] = value
            else:
                rejected.append(RejectedPreference(keys, reason))
        elif keys in _TABLES and isinstance(value, dict):
            children = _project(value, keys, rejected)
            if children:
                result[key] = children
        else:
            reason = "expected a table" if keys in _TABLES else "requires a trusted configuration file"
            rejected.append(RejectedPreference(keys, reason))
    return result


def read_workspace_preferences(cwd: Path) -> WorkspacePreferences:
    path = cwd / ".wairu" / "config.toml"
    try:
        root, _ = instruction_scope(cwd)
        folder = root / ".wairu"
        path = folder / "config.toml"
        with ExitStack() as stack:
            handle = open_directory_chain(root, (root, folder), stack)[-1]
            if handle is None and folder.resolve(strict=True) != folder:
                raise ValueError("Workspace settings directory is redirected")
            data, truncated = read_regular_prefix(folder, path.name, handle, _MAX_BYTES)
        if data is None:
            return WorkspacePreferences(path, "missing")
        if truncated:
            return WorkspacePreferences(path, "too large")
        incoming = tomllib.loads(data.decode("utf-8"))
    except FileNotFoundError:
        return WorkspacePreferences(path, "missing")
    except (ValueError, OSError, RuntimeError):
        return WorkspacePreferences(path, "unreadable")
    rejected: list[RejectedPreference] = []
    values = _project(incoming, (), rejected)
    return WorkspacePreferences(path, "loaded", values, tuple(rejected))
