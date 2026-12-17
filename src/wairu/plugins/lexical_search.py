"""Bounded local file discovery and snapshots for the native search tools."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import os
import re
import stat
from collections import Counter, deque
from collections.abc import Callable, Iterator
from itertools import chain, groupby, islice
from pathlib import Path
from threading import Event
from time import monotonic

from pathspec import GitIgnoreSpec
from regex import Pattern as SearchPattern

from wairu.plugins.workspace import open_canonical_directory, open_canonical_file

_VCS = frozenset({".git", ".hg", ".svn"})
_LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")
_PAGE_CURSOR = re.compile(r"v1\.([1-9][0-9]{0,15})\.([a-f0-9]{64})\.([a-f0-9]{64})")
_IGNORE_FILES = (".gitignore", ".ignore", ".rgignore")
_IGNORE_BYTES = 256 * 1024
_MATCH_SECONDS = 0.5
_SEARCH_EXPIRED = "The search ran out of time. Narrow the path or pattern and retry."
_MATCH_READ_DEFAULTS = {"limit": 1, "max_chars": 1024}
GREP_CONTEXT_LIMIT = 24
_CONTEXT_LINE_CHARS = 200


class SearchPageError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class SearchBudget:
    """A cancellation flag and a wall deadline shared by discovery and matching."""

    def __init__(self, seconds: float):
        self.stop = Event()
        self.deadline = monotonic() + seconds

    def check(self) -> float:
        if self.stop.is_set():
            raise asyncio.CancelledError
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise SearchPageError("search_timeout", _SEARCH_EXPIRED)
        return remaining

    def match(self, pattern: SearchPattern, line: str):
        try:
            match = pattern.search(line, concurrent=True, timeout=min(self.check(), _MATCH_SECONDS))
        except TimeoutError as exc:
            self.check()
            raise SearchPageError("search_timeout", "One regex match took too long. Simplify the pattern and retry.") from exc
        self.check()
        return match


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


class IgnoreRules:
    """Project-local Git-style scopes, grouped in increasing file-kind precedence."""

    def __init__(self, groups=tuple(() for _ in _IGNORE_FILES)):
        self.groups = groups

    def extend(self, directory: Path, budget: SearchBudget):
        groups = list(self.groups)
        for index, name in enumerate(_IGNORE_FILES):
            budget.check()
            source = directory / name
            try:
                if stat.S_ISLNK(source.lstat().st_mode):
                    continue
                data = snapshot_text(source, _IGNORE_BYTES, budget.stop)
                spec = GitIgnoreSpec.from_lines(data.decode("utf-8-sig").splitlines())
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as exc:
                raise SearchPageError("ignore_rules_unavailable", f"Could not load {name} in {directory}.") from exc
            if spec:
                groups[index] = (*groups[index], (directory, spec))
        return IgnoreRules(tuple(groups))

    def excludes(self, path: Path, *, directory: bool) -> bool:
        for group in reversed(self.groups):
            for root, spec in reversed(group):
                relative = path.relative_to(root).as_posix()
                decision = spec.check_file(relative + ("/" if directory else "")).include
                if decision is not None:
                    return decision
        return False


def inherited_ignore_rules(scope: Path, target: Path, *, directory: bool, budget: SearchBudget) -> IgnoreRules | None:
    """Read ancestors up to the selected path, or stop at an excluded component."""
    current = scope
    rules = IgnoreRules()
    parts = target.relative_to(scope).parts
    for index, part in enumerate(parts):
        rules = rules.extend(current, budget)
        current /= part
        if rules.excludes(current, directory=directory or index + 1 < len(parts)):
            return None
    return rules


def discover_files(root: Path, pattern: Path, *, recursive: bool, budget: SearchBudget,
                   skipped: Counter[str], rules: IgnoreRules | None = None,
                   excluded_directories: frozenset[str] = frozenset(), kind: str = "file") -> Iterator[Path]:
    """Yield matched paths in lexical order, pruning nonmatching branches."""
    segments = (("**",) if recursive else ()) + pattern.parts
    parts = tuple(None if part == "**" else re.compile(fnmatch.translate(os.path.normcase(part))) for part in segments)
    last = len(parts)
    if any(part.lower() in _VCS for part in root.parts):
        return
    pending = [(root, _after_recursive_parts(parts, {0}), True, rules)]
    while pending:
        budget.check()
        path, positions, directory, inherited = pending.pop()
        if not directory:
            yield path
            continue
        if kind != "file" and path != root and last in positions:
            yield path
        if not any(index < last for index in positions):
            continue
        scoped = inherited.extend(path, budget) if inherited is not None else None
        try:
            with open_canonical_directory(path) as handle:
                source = handle if handle is not None and os.scandir in os.supports_fd else path
                with os.scandir(source) as entries:
                    children = []
                    for entry in entries:
                        budget.check()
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
                        child = path / entry.name
                        directory = entry.is_dir(follow_symlinks=False)
                        if directory and name in excluded_directories:
                            continue
                        if directory:
                            eligible = any(index < last for index in states) or (kind != "file" and last in states)
                        else:
                            eligible = (kind != "directory" and last in states and entry.is_file(follow_symlinks=False))
                        if eligible and (scoped is None or not scoped.excludes(child, directory=directory)):
                            children.append((child, states, directory, scoped))
        except (OSError, RuntimeError):
            skipped["unavailable_directory"] += 1
            continue
        pending.extend(sorted(children, key=lambda child: child[0].name, reverse=True))


class SearchSkip(ValueError):
    """A file could not safely supply text matches."""


def snapshot_text(path: Path, limit: int, stop: Event, *, reserve: Callable[[int], None] | None = None) -> bytes:
    with open_canonical_file(path) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise SearchSkip("not_regular")
        if before.st_size > limit:
            raise SearchSkip("too_large")
        if reserve is not None:
            # Reserve the extra byte used to detect a file growing during this read.
            reserve(before.st_size + 1)
        payload = stream.read(before.st_size + 1)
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


def grep_line_matches(payload, pattern, budget, before, after):
    """Find matches and nearby lines in one scan of the same decoded snapshot."""
    lines = enumerate(display_lines(payload), 1)
    if not before and not after:
        for number, line in lines:
            if (match := budget.match(pattern, line)) is not None:
                yield number, line, match, []
        return

    previous = deque(maxlen=before)
    upcoming = deque(islice(lines, after + 1))
    while upcoming:
        number, line = upcoming.popleft()
        if (match := budget.match(pattern, line)) is not None:
            context = [
                {"line": nearby, "content": text[:_CONTEXT_LINE_CHARS],
                 **({"truncated": True} if len(text) > _CONTEXT_LINE_CHARS else {})}
                for nearby, text in chain(previous, upcoming)
            ]
            yield number, line, match, context
        previous.append((number, line))
        if (following := next(lines, None)) is not None:
            upcoming.append(following)


def indexed_lines(data: bytes) -> list[str]:
    """The code index's inclusive UTF-8 line coordinate system."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return text.removesuffix("\n").split("\n")


def indexed_read_coordinates(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """Convert inclusive index lines to a numbered-read offset and limit."""
    # CR and LF already separate index lines. Numbered reads also split the
    # Unicode and control separators that can still occur inside those lines.
    before = sum(1 for line in lines[:start - 1] for _ in _LINE_BREAK.finditer(line))
    inside = sum(1 for line in lines[start - 1:end] for _ in _LINE_BREAK.finditer(line))
    return start + before, end - start + 1 + inside


def line_match(path: Path, line: int, text: str, revision: str, column: int, end_column: int) -> dict:
    """Make the same bounded, revision-pinned line preview for each live search route."""
    width = 500
    offset = max(0, min(column - 100, len(text) - width))
    return {
        "file": str(path),
        "line": line,
        "content": text[offset:offset + width],
        "revision": revision,
        "column": column,
        "end_column": end_column,
        "content_offset": offset,
        "next_read": {
            "path": str(path), "offset": line, "limit": _MATCH_READ_DEFAULTS["limit"],
            "column_offset": offset, "expected_revision": revision, "max_chars": _MATCH_READ_DEFAULTS["max_chars"],
        },
    }


def grouped_grep_page(page: dict) -> dict:
    """Share file and read coordinates without dropping or reordering matches."""
    result = {key: value for key, value in page.items() if key != "matches"}
    files = []
    for (path, revision), matches in groupby(page["matches"], key=lambda row: (row["file"], row["revision"])):
        rows = list(matches)
        group = {
            "file": path,
            "revision": revision,
            "matches": [
                {key: row[key] for key in ("line", "column", "end_column", "content_offset", "content")}
                for row in rows
            ],
        }
        if context := {nearby["line"]: nearby for row in rows for nearby in row.get("context", ())}:
            matched = {row["line"] for row in rows}
            group["context"] = [context[number] for number in sorted(context.keys() - matched)]
        files.append(group)
    result["files"] = files
    result["read_defaults"] = dict(_MATCH_READ_DEFAULTS)
    if "next_search" in result:
        result["next_search"] = {**result["next_search"], "view": "grouped"}
    return result
