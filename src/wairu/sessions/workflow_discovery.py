"""Bounded workspace file discovery for a typed workflow roster."""

from __future__ import annotations

import os
from fnmatch import fnmatchcase
from pathlib import Path

MAX_SCAN_ENTRIES = 8192
MAX_ROSTER_BYTES = 8192


def roster_revisions(record):
    if collection := record.get("collection"):
        return {item["path"]: item["revision"] for item in collection["items"]}
    return None


def roster_provenance(record):
    collection = record.get("collection")
    if not collection:
        return {}
    if "search_id" in collection:
        return {"index": {key: collection[key] for key in ("search_id", "ranking_sha256", "sha256")}}
    return {"git": {key: collection[key] for key in ("base", "head", "sha256")}}


def is_roster_path(item):
    if not isinstance(item, str) or "\x00" in item:
        return False
    path = Path(item)
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts and path.as_posix() == item


def pattern_parts(pattern: str) -> tuple[str, ...]:
    parts = tuple(pattern.split("/"))
    if (
        len(pattern.encode()) > 512
        or len(parts) > 32
        or "\x00" in pattern
        or "\\" in pattern
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise ValueError("Use a relative workflow glob with up to 32 segments and 512 bytes")
    return parts


def _close(parts: tuple[str, ...], positions: set[int]) -> set[int]:
    for pos in sorted(positions):
        while pos < len(parts) and parts[pos] == "**":
            pos += 1
            positions.add(pos)
    return positions


def discover_files(host, *, path: str, pattern: str) -> dict:
    """Return a complete ordered set or fail before exposing a partial roster."""
    parts = pattern_parts(pattern)
    pending = [(Path(path), _close(parts, {0}))]
    matches = []
    scanned = size = 0
    while pending:
        directory, positions = pending.pop()
        if host.target(str(directory)) != str(directory):
            raise ValueError("A workflow discovery directory changed during the scan")
        with os.scandir(directory) as entries:
            for entry in entries:
                scanned += 1
                if scanned > MAX_SCAN_ENTRIES:
                    raise ValueError(f"Workflow discovery exceeded {MAX_SCAN_ENTRIES} entries")
                if entry.name.startswith("."):
                    continue
                matching = {
                    pos
                    for pos in positions
                    if pos < len(parts)
                    and (parts[pos] == "**" or fnmatchcase(entry.name, parts[pos]))
                }
                if not matching:
                    continue
                candidate = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    advanced = _close(
                        parts, {pos if parts[pos] == "**" else pos + 1 for pos in matching}
                    )
                    if any(pos < len(parts) for pos in advanced):
                        pending.append((candidate, advanced))
                elif len(parts) - 1 in matching and entry.is_file(follow_symlinks=False):
                    if host.target(str(candidate)) != str(candidate):
                        raise ValueError("A discovered file path changed during the scan")
                    item = candidate.relative_to(host.root).as_posix()
                    size += len(item.encode())
                    matches.append(item)
                    if len(matches) > host.discovery_limit or size > MAX_ROSTER_BYTES:
                        raise ValueError("Workflow discovery exceeded its roster limit")
    return {"files": sorted(matches), "count": len(matches)}
