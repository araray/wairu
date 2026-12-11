"""Receipt-bound compiler error locations from a failed native shell build.

The recorded Lite shell only shows the model a preview of stdout/stderr.  When
that preview is clipped the early GCC/Clang ``error:`` headers disappear even
though the command failed.  This module parses the *first* useful compiler
error header lines out of the streams that were seen (including a small,
verified retained prefix) and reports them as structured, workspace-relative
locations the model can open with a numbered file read.

Structured rows never contain the error message, quoted source text, terminal
escapes or a host path — only ``{"path", "line", "column"}`` where ``path`` is
a canonical workspace-relative POSIX path.  Locations are only produced for a
positive, local, failed exit without a timeout, and a file must actually
resolve to a regular file inside the admitted workspace and shell grants.
Diagnostics alone never imply compiler success.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.source_read_advice import _literal_tokens

__all__ = [
    "CompilerDiagnosticPrefix",
    "DEFAULT_COMPILER_PREFIX_BYTES",
    "MAX_COMPILER_LOCATIONS",
    "MAX_COMPILER_PREFIX_BYTES",
    "compiler_error_locations",
    "compiler_location_lines",
    "valid_compiler_locations",
]

MAX_COMPILER_LOCATIONS = 4
DEFAULT_COMPILER_PREFIX_BYTES = 16 * 1024
MAX_COMPILER_PREFIX_BYTES = 128 * 1024
_SOURCE_SCAN_CHARS = 131072
_MAX_BOUND = 99999999
_SOURCE_EXTENSIONS = frozenset({
    "c", "cc", "cpp", "cxx", "c++", "h", "hh", "hpp", "hxx", "h++",
})

#: Exact GCC/Clang C/C++ error (or fatal error) header line.  Warnings and
#: notes are deliberately not matched, and the numeric bounds are capped.
_HEADER = re.compile(
    r"^(?P<path>[^:\n]{1,256}?):(?P<line>[1-9][0-9]{0,7})(?::(?P<column>[1-9][0-9]{0,7}))?:\s+"
    r"(?:(?:fatal\s+)?error):\s"
)
_PATH_TEXT = re.compile(r"[A-Za-z0-9_./ +,@-]{1,256}\Z")
_SOURCE_ECHO = re.compile(r"^\s*(?P<line>[1-9][0-9]{0,7})\s*\|\s*(?P<text>\S.*)")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_COMPILER_NAMES = frozenset({"gcc", "g++", "cc", "c++", "clang", "clang++"})


class CompilerDiagnosticPrefix:
    """Bounded shell sink used only for extracting diagnostic coordinates."""

    def __init__(self, limit: int):
        if type(limit) is not int or not 0 <= limit <= MAX_COMPILER_PREFIX_BYTES:
            raise ValueError("Invalid compiler diagnostic prefix limit.")
        self.limit = limit
        self._buffers = {1: bytearray(), 2: bytearray()}

    def append(self, descriptor: int, data: bytes) -> None:
        buffer = self._buffers[descriptor]
        if remaining := self.limit - len(buffer):
            buffer.extend(data[:remaining])

    def publish(self, truncated: tuple[bool, bool]) -> dict:
        # The preview and artifacts returned by the shell never expose this sink.
        return {}

    def take(self) -> dict[str, str]:
        prefixes = {}
        for descriptor, name in ((1, "stdout"), (2, "stderr")):
            buffer = self._buffers[descriptor]
            if buffer:
                prefixes[name] = buffer.decode("utf-8", errors="replace")
                buffer.clear()
        return prefixes


def _direct_compiler(command: Any) -> bool:
    """True when the command is one direct compiler invocation.

    Compound statements, redirects, ``cd`` and shell expansion all disqualify
    trusting relative diagnostic paths: the compiler may not have run from the
    workspace, or the path may not mean what the preview shows.
    """
    tokens = _literal_tokens(command)
    if not tokens:
        return False
    if any(re.fullmatch(r"[();<>|&]+", token) for token in tokens):
        return False
    return Path(tokens[0]).name in _COMPILER_NAMES


def _canonical_relative(raw: str) -> bool:
    """True for a canonical, relative POSIX source or header path."""
    path = PurePosixPath(raw)
    return (not path.is_absolute() and path.as_posix() == raw and ".." not in path.parts
            and path.suffix.lower().lstrip(".") in _SOURCE_EXTENSIONS)


def _syntactic_path(raw: str) -> bool:
    return bool(_PATH_TEXT.fullmatch(raw)) and not _CONTROL.search(raw)


def _decode(prefix: Any) -> str | None:
    if isinstance(prefix, str):
        return prefix
    if isinstance(prefix, (bytes, bytearray)):
        return bytes(prefix).decode("utf-8", errors="replace")
    return None


def _bounded_sources(payload: dict, retained_prefixes: Any) -> list[str]:
    """Retained-prefix lines (stderr then stdout) first, preview lines after."""
    sources: list[str] = []
    prefixes = retained_prefixes if isinstance(retained_prefixes, dict) else {}
    for stream in ("stderr", "stdout"):
        text = _decode(prefixes.get(stream))
        if not text:
            continue
        text = text[-_SOURCE_SCAN_CHARS:]
        # A retained prefix ends mid-stream; its final line may be clipped by
        # the retention boundary, so it cannot be trusted as a full header.
        if not text.endswith("\n"):
            text = text[:text.rfind("\n") + 1] if "\n" in text else ""
        if text:
            sources.append(text)
    for stream in ("stderr", "stdout"):
        text = payload.get(stream)
        if isinstance(text, str) and text:
            sources.append(text[-_SOURCE_SCAN_CHARS:])
    return sources


def _resolve_location(raw: str, root: Path, allowed_dirs: list[str], trust_relative: bool, resolve=None):
    if not _syntactic_path(raw):
        return None
    if not trust_relative and not raw.startswith("/"):
        return None
    candidate = Path(raw)
    target = candidate if candidate.is_absolute() else root / candidate
    try:
        resolved = resolve_workspace_path(str(target), allowed_dirs)
        if resolve is not None and resolve(str(target)) != resolved:
            return None
        if not resolved.is_relative_to(root) or not resolved.is_file():
            return None
        relative = resolved.relative_to(root).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None
    if not _syntactic_path(relative) or not _canonical_relative(relative):
        return None
    return relative


def compiler_error_locations(
    command: Any,
    payload: dict,
    workspace: str | Path,
    allowed_dirs: list[str],
    *,
    retained_prefixes: Any = None,
    relative_with_source_echo: bool = False,
    resolve=None,
) -> list[dict]:
    """Return the first useful compiler error locations from failed shell output.

    Args:
        command: The recorded shell command string.
        payload: The settled shell result (``returncode``, ``stdout``,
            ``stderr``, ``timed_out``).
        workspace: Admitted workspace root (host path).
        allowed_dirs: Shell grant directories.
        retained_prefixes: Optional ``{stream_name: bytes}`` verified prefixes
            of the retained output artifacts.

        relative_with_source_echo: Admit a relative wrapper location as a
            read suggestion when the diagnostic echoes that numbered source line.
        resolve: Optional resolver for the consumer's admitted file read.

    Returns:
        At most :data:`MAX_COMPILER_LOCATIONS` distinct
        ``{"path", "line", "column"}`` rows with workspace-relative paths.
    """
    if not isinstance(payload, dict):
        return []
    if type(payload.get("returncode")) is not int or payload["returncode"] <= 0 or payload.get("timed_out"):
        return []
    trust_relative = _direct_compiler(command)
    try:
        root = Path(workspace).resolve()
    except (OSError, RuntimeError, ValueError):
        return []
    locations: dict[tuple[str, int, int | None], dict] = {}
    for source in _bounded_sources(payload, retained_prefixes):
        lines = source.splitlines()
        for index, line in enumerate(lines):
            if _CONTROL.search(line.replace("\t", "")):
                continue
            match = _HEADER.match(line)
            if not match:
                continue
            has_echo = False
            if relative_with_source_echo and not trust_relative and index + 1 < len(lines):
                echo = _SOURCE_ECHO.match(lines[index + 1])
                has_echo = (echo is not None and echo["line"] == match["line"]
                            and not _CONTROL.search(echo["text"].replace("\t", "")))
            relative = _resolve_location(match["path"], root, allowed_dirs, trust_relative or has_echo, resolve)
            if relative is None:
                continue
            entry = {
                "path": relative,
                "line": int(match["line"]),
                "column": int(match["column"]) if match["column"] else None,
            }
            locations.setdefault((entry["path"], entry["line"], entry["column"]), entry)
            if len(locations) == MAX_COMPILER_LOCATIONS:
                return list(locations.values())
    return list(locations.values())


def valid_compiler_locations(rows: Any) -> bool:
    """Check bounded, exact compiler location rows (replay validation)."""
    if type(rows) is not list or not rows or len(rows) > MAX_COMPILER_LOCATIONS:
        return False
    seen = set()
    for row in rows:
        if type(row) is not dict or set(row) != {"path", "line", "column"}:
            return False
        path, line, column = row["path"], row["line"], row["column"]
        if (
            type(path) is not str or not path or path.startswith("/")
            or not _canonical_relative(path) or not _syntactic_path(path)
            or type(line) is not int or not 1 <= line <= _MAX_BOUND
            or column is not None and (type(column) is not int or not 1 <= column <= _MAX_BOUND)
        ):
            return False
        key = (path, line, column)
        if key in seen:
            return False
        seen.add(key)
    return True


def compiler_location_lines(rows: list[dict]) -> list[str]:
    """Short model-facing lines telling the model which reads to make."""
    lines = ["Compiler error locations for read_file_lines"]
    for row in rows:
        suffix = f":{row['column']}" if row.get("column") is not None else ""
        lines.append(f"{row['path']}:{row['line']}{suffix}")
    return lines
