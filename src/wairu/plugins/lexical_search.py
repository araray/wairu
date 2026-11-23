"""Bounded local file discovery and snapshots for the native search tools."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import os
import re
import stat
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from threading import Event

from wairu.plugins.workspace import open_canonical_directory, open_canonical_file

_VCS = frozenset({".git", ".hg", ".svn"})
_LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")
_PAGE_CURSOR = re.compile(r"v1\.([1-9][0-9]{0,15})\.([a-f0-9]{64})\.([a-f0-9]{64})")


class SearchPageError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class SearchPage:
    """Bound one live search page and verify any previously returned prefix."""

    def __init__(self, tool: str, query: dict, cursor: str, *, count_limit: int, byte_limit: int):
        selected = json.dumps([tool, query], sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        self._selection = hashlib.sha256(selected.encode()).hexdigest()
        self._query = query
        self._offset = 0
        self._prefix = ""
        if cursor:
            match = _PAGE_CURSOR.fullmatch(cursor)
            if match is None or match[2] != self._selection:
                raise SearchPageError("invalid_search_cursor", "Use the original search arguments with this cursor.")
            self._offset, self._prefix = int(match[1]), match[3]
        self._seen = 0
        self._digest = hashlib.sha256()
        self._count_limit = count_limit
        self._remaining = byte_limit
        self.matches: list = []
        self.truncated = False

    def add(self, item) -> bool:
        """Return false after seeing the first match outside this page."""
        data = json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode()
        if self._seen >= self._offset:
            if len(self.matches) == self._count_limit or len(data) + 1 > self._remaining:
                if not self.matches:
                    raise SearchPageError("search_item_too_large", "One match exceeds the search response budget.")
                self.truncated = True
                return False
            self.matches.append(item)
            self._remaining -= len(data) + 1
        self._digest.update(data)
        self._digest.update(b"\n")
        self._seen += 1
        if self._seen == self._offset and self._digest.hexdigest() != self._prefix:
            self._stale()
        return True

    def fields(self, max_results: int, *, sort_paths: bool = False) -> dict:
        if self._seen < self._offset:
            self._stale()
        fields = {
            "count": len(self.matches),
            "matches": sorted(self.matches) if sort_paths else self.matches,
            "truncated": self.truncated,
        }
        if self.truncated:
            fields["next_search"] = {
                **self._query, "max_results": max_results,
                "cursor": f"v1.{self._seen}.{self._selection}.{self._digest.hexdigest()}",
            }
        return fields

    @staticmethod
    def _stale():
        raise SearchPageError("search_changed", "Earlier matches changed. Run the search again without a cursor.")


def _after_recursive_parts(parts: tuple[re.Pattern[str] | None, ...], states: set[int]) -> set[int]:
    """A recursive component can also consume zero directories."""
    expanded = set(states)
    for position in states:
        while position < len(parts) and parts[position] is None:
            position += 1
            expanded.add(position)
    return expanded


def discover_files(root: Path, pattern: Path, *, recursive: bool, stop: Event, skipped: Counter[str]) -> Iterator[Path]:
    """Yield matched regular files in lexical order, pruning nonmatching branches."""
    segments = (("**",) if recursive else ()) + pattern.parts
    parts = tuple(None if part == "**" else re.compile(fnmatch.translate(os.path.normcase(part))) for part in segments)
    last = len(parts)
    if any(part.lower() in _VCS for part in root.parts):
        return
    pending = [(root, _after_recursive_parts(parts, {0}), True)]
    while pending:
        if stop.is_set():
            raise asyncio.CancelledError
        path, positions, directory = pending.pop()
        if not directory:
            yield path
            continue
        try:
            with open_canonical_directory(path) as handle:
                source = handle if handle is not None and os.scandir in os.supports_fd else path
                with os.scandir(source) as entries:
                    children = []
                    for entry in entries:
                        if stop.is_set():
                            raise asyncio.CancelledError
                        if entry.name.lower() in _VCS or entry.is_symlink():
                            continue
                        name = os.path.normcase(entry.name)
                        targets = {
                            index if parts[index] is None else index + 1 for index in positions
                            if index < last and (parts[index] is None or parts[index].fullmatch(name))
                        }
                        if not targets:
                            continue
                        states = _after_recursive_parts(parts, targets)
                        if any(index < last for index in states) and entry.is_dir(follow_symlinks=False):
                            children.append((path / entry.name, states, True))
                        elif last in states and entry.is_file(follow_symlinks=False):
                            children.append((path / entry.name, states, False))
        except (OSError, RuntimeError):
            skipped["unavailable_directory"] += 1
            continue
        pending.extend(sorted(children, key=lambda child: child[0].name, reverse=True))


class SearchSkip(ValueError):
    """A file could not safely supply text matches."""


def snapshot_text(path: Path, limit: int, stop: Event) -> bytes:
    with open_canonical_file(path) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise SearchSkip("not_regular")
        if before.st_size > limit:
            raise SearchSkip("too_large")
        payload = stream.read(limit + 1)
        if stop.is_set():
            raise asyncio.CancelledError
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns,
        ) or after.st_size != len(payload):
            raise SearchSkip("changed_during_search")
        if len(payload) > limit:
            raise SearchSkip("too_large")
    if b"\0" in payload:
        raise SearchSkip("binary")
    return payload


def display_lines(payload: bytes) -> Iterator[str]:
    """Match numbered reads without allocating a list of every line."""
    text = payload.decode("utf-8", errors="replace")
    start = 0
    for ending in _LINE_BREAK.finditer(text):
        yield text[start:ending.start()]
        start = ending.end()
    if start < len(text):
        yield text[start:]
