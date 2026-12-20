"""Revision-checked current source at saved compiler locations."""

import json
from pathlib import Path

from wairu.plugins.lexical_search import SearchBudget, SearchPageError, SearchSkip
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.repair_callers import read_repair_source
from wairu.sessions.required_edits import valid_edit_paths

COMPILER_REPAIR_READERS = frozenset({"read_file_lines"})
MAX_COMPILER_SOURCE_BYTES = 16_384


def compiler_repair_settings(protocol, *, byte_override=None):
    policy = protocol or {}
    byte_limit = policy.get("repair_compiler_source_bytes", 0) if byte_override is None else byte_override
    radius = policy.get("repair_compiler_source_radius", 2)
    if type(byte_limit) is not int or not 0 <= byte_limit <= MAX_COMPILER_SOURCE_BYTES:
        raise ValueError(f"[wairu.protocol].repair_compiler_source_bytes must be an integer from 0 to {MAX_COMPILER_SOURCE_BYTES}.")
    if type(radius) is not int or not 0 <= radius <= 12:
        raise ValueError("[wairu.protocol].repair_compiler_source_radius must be an integer from 0 to 12.")
    return byte_limit, radius


def compiler_repair_context(workspace, locations, allowed_dirs, byte_limit, radius, *, clean):
    """Carry bounded, unmodified numbered text from the current workspace."""
    if not byte_limit:
        return []
    root = Path(workspace)
    budget = SearchBudget(1.5)
    snapshots = {}
    evidence = []
    for location in locations:
        path, line = location["path"], location["line"]
        if not valid_edit_paths([path]) or clean(path) != path:
            continue
        try:
            if path not in snapshots:
                data = read_repair_source(root, path, allowed_dirs, budget)
                text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
                snapshots[path] = byte_revision(data), text.removesuffix("\n").split("\n")
            revision, lines = snapshots[path]
        except SearchPageError:
            break
        except (OSError, RuntimeError, UnicodeError, SearchSkip):
            continue
        if line > len(lines):
            continue
        first, last = max(1, line - radius), min(len(lines), line + radius)
        excerpt = lines[first - 1:last]
        if any(clean(text) != text for text in excerpt):
            continue
        row = {
            **location, "first_line": first, "lines": excerpt, "revision": revision,
            "next_read": {"path": path, "offset": first, "limit": last - first + 1, "expected_revision": revision},
        }
        if len(json.dumps([*evidence, row], ensure_ascii=False).encode()) <= byte_limit:
            evidence.append(row)
    return evidence
