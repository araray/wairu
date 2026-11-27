"""Resolve scoped draft files and render their numbered text."""

import json
import os
import re
from threading import Event

from wairu.plugins.lexical_search import SearchSkip, snapshot_text
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import resolve_workspace_path

MAX_QUOTE_BYTES = 12 * 1024
MAX_QUOTE_LINES = 200
_SOURCE_BYTES = 2 * 1024 * 1024
_VCS_NAMES = frozenset({".git", ".hg", ".svn"})


def resolve_draft_path(workspace, directory, allowed_dirs, path):
    try:
        resolved = resolve_workspace_path(str(directory / path.expanduser()), allowed_dirs)
    except RuntimeError as exc:
        raise ValueError("Could not resolve the requested file path") from exc
    if not resolved.is_relative_to(workspace):
        raise ValueError("Choose a file inside the current workspace")
    relative = resolved.relative_to(workspace)
    if any(part.casefold() in _VCS_NAMES for part in relative.parts) or not relative.as_posix().isprintable():
        raise ValueError("Choose a workspace file with a displayable path")
    return resolved, os.path.relpath(resolved, directory)


def numbered_excerpt(path, label, first, last):
    try:
        data = snapshot_text(path, _SOURCE_BYTES, Event())
        lines = data.decode("utf-8").splitlines()
    except SearchSkip as exc:
        raise ValueError("Choose a regular UTF-8 file up to 2 MiB that is stable while being read") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("Quotes require UTF-8 text") from exc
    if first is None:
        first, last = 1, len(lines)
        if last > MAX_QUOTE_LINES:
            raise ValueError(f"Choose a range of up to {MAX_QUOTE_LINES} lines with PATH#L1-L{MAX_QUOTE_LINES}")
    if not 0 < first <= last or last > len(lines):
        raise ValueError(f"Choose a range inside the file (line count {len(lines)})")
    excerpt = "\n".join(f"{row}|{lines[row - 1]}" for row in range(first, last + 1))
    return f"Quoted {json.dumps(label, ensure_ascii=False)} lines {first}-{last} ({byte_revision(data)})", excerpt


def render_quote(label, excerpt):
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", excerpt)), default=0))
    quote = f"{label}\n{fence}\n{excerpt}\n{fence}\n"
    if len(quote.encode("utf-8")) > MAX_QUOTE_BYTES:
        raise ValueError("The quote exceeds 12 KiB. Choose a shorter range")
    return quote
