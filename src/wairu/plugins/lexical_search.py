"""Bounded local file discovery and snapshots for the native search tools."""

from __future__ import annotations

import asyncio
import fnmatch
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
