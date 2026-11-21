"""Bounded display windows over a single pass through the raw file bytes."""

from __future__ import annotations

import asyncio
import codecs
import hashlib
from os import fstat
from pathlib import Path
from threading import Event

_BLOCK_BYTES = 64 * 1024
_LINE_ENDS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_CHANGED = "File changed during read. Start a new read to inspect the current file."
_COLUMN_ERROR = "Column offset is outside the starting line."
COMPACT_LINE_PAGE_CHARS = 512


class _Page:
    def __init__(self, offset: int, limit: int, column: int, budget: int):
        self.first = max(1, offset)
        self.last = self.first + max(1, limit) - 1
        self.column = column
        self.remaining = budget
        self.lines: list[str] = []
        self.continuation: tuple[int, int] | None = None
        self.error = _COLUMN_ERROR if column < 0 else None
        self._row_length = 0
        self._pieces: list[str] = []

    def add(self, number: int, piece: str, *, complete: bool) -> None:
        """Retain only the part of this row that could still fit on the page."""
        prefix = f"{number}|"
        start = self.column if number == self.first else 0
        room = self.remaining - len(prefix)
        left = max(0, start - self._row_length)
        right = start + room - self._row_length
        if left < right and left < len(piece):
            self._pieces.append(piece[left:right])
        self._row_length += len(piece)
        fits = self._row_length - start <= room
        if not complete and (self._row_length < start or fits):
            return

        if self._row_length < start:
            self.error = _COLUMN_ERROR
        elif fits:
            line = prefix + "".join(self._pieces)
            self.lines.append(line)
            self.remaining -= len(line)
        elif self.lines:
            # A later row that will not fit starts the next page in full.
            self.continuation = (number, start)
        elif room > 0:
            self.lines.append(prefix + "".join(self._pieces))
            self.continuation = (number, start + room)
        else:
            self.error = "Read budget cannot fit the line number and a character."
        self._pieces.clear()
        self._row_length = 0

    def result(self, path: Path, revision: str, total: int, limit: int) -> dict:
        if self.error or (self.column and self.first > total):
            return {"error": self.error or _COLUMN_ERROR}
        next_read = None
        if self.continuation:
            number, column = self.continuation
            next_read = {
                "path": str(path),
                "offset": number,
                "limit": min(total, self.last) - number + 1,
                "column_offset": column,
                "expected_revision": revision,
            }
        return {
            "path": str(path),
            "revision": revision,
            "offset": self.first,
            "limit": limit,
            "total_lines": total,
            "lines": self.lines,
            "truncated": next_read is not None,
            **({"column_offset": self.column} if self.column else {}),
            **({"next_read": next_read} if next_read else {}),
        }


def read_line_page(
    path: Path, offset: int, limit: int, column: int, expected: str, budget: int, stop: Event
) -> dict:
    """Read one display page and fingerprint its entire input on the same descriptor."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    page = _Page(offset, limit, column, budget)
    finished_rows = 0
    open_row = previous_cr = False
    with path.open("rb") as stream:
        initial = fstat(stream.fileno())
        scanned = 0
        while True:
            if stop.is_set():
                raise asyncio.CancelledError
            raw = stream.read(_BLOCK_BYTES)
            scanned += len(raw)
            # A growing log may never reach EOF. Some virtual files legitimately
            # report zero size, so require an observed size change before refusing.
            if scanned > initial.st_size and fstat(stream.fileno()).st_size != initial.st_size:
                return {"error": _CHANGED}
            digest.update(raw)
            block = decoder.decode(raw, final=not raw)
            if block:
                if previous_cr and block.startswith("\n"):
                    block = block[1:]
                previous_cr = block.endswith("\r")
            if block:
                first = finished_rows + 1
                open_row = block[-1] not in _LINE_ENDS
                # Count skipped rows without allocating their text. CRLF is one separator.
                finished_rows += sum(block.count(end) for end in _LINE_ENDS if end in block)
                if "\r" in block:
                    finished_rows -= block.count("\r\n")
                start = max(first, page.first)
                last = min(finished_rows + int(open_row), page.last)
                if start <= last and not page.error and page.continuation is None:
                    parts = block.splitlines()
                    for number in range(start, last + 1):
                        page.add(number, parts[number - first], complete=number <= finished_rows)
                        if page.error or page.continuation:
                            break
            if not raw:
                break
        final = fstat(stream.fileno())
        if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
            final.st_size,
            final.st_mtime_ns,
            final.st_ctime_ns,
        ):
            return {"error": _CHANGED}
    revision = "sha256:" + digest.hexdigest()
    if expected and revision != expected:
        return {"error": "File revision changed. Start a new read to inspect the current file."}
    total = finished_rows + int(open_row)
    if open_row and page.first <= total <= page.last and not page.error and not page.continuation:
        page.add(total, "", complete=True)
    return page.result(path, revision, total, limit)


def compact_line_page(page: dict) -> dict | None:
    """Project a settled page and point to the first omitted display character."""
    remaining = COMPACT_LINE_PAGE_CHARS
    lines = []
    for line in page["lines"]:
        if len(line) <= remaining:
            lines.append(line)
            remaining -= len(line)
            continue
        number, _, text = line.partition("|")
        row = int(number)
        keep = max(0, remaining - len(number) - 1)
        if keep:
            lines.append(f"{number}|{text[:keep]}")
        column = page.get("column_offset", 0) if row == page["offset"] else 0
        last = min(page["total_lines"], page["offset"] + max(1, page["limit"]) - 1)
        next_read = {
            "path": page["path"], "expected_revision": page["revision"],
            "offset": row, "column_offset": column + keep, "limit": last - row + 1,
        }
        break
    else:
        next_read = page.get("next_read")
        if next_read is None:
            return None
    prior_cap = page.get("next_read", {}).get("max_chars", COMPACT_LINE_PAGE_CHARS)
    return {
        **page, "lines": lines, "truncated": True, "compacted": True,
        "next_read": {**next_read, "max_chars": min(prior_cap, COMPACT_LINE_PAGE_CHARS)},
    }
