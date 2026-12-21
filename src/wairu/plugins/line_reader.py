"""Bounded numbered pages for raw files and captured document snapshots."""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass
from io import BytesIO
from os import fstat
from pathlib import Path
from threading import Event

_BLOCK_BYTES = 64 * 1024
_LINE_ENDS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
LINE_BREAK_RE = re.compile(r"\r\n|[" + re.escape(_LINE_ENDS) + "]")
_CHANGED = "File changed during read. Start a new read to inspect the current file."
WORKFLOW_REVIEW_REVISION_CHANGED = "workflow_review_revision_changed"
WORKFLOW_REVIEW_REVISION_NOTICE = "The approved source changed. Open a new workflow and approve the updated source."
_COLUMN_ERROR = "Column offset is outside the starting line."
COMPACT_LINE_PAGE_CHARS = 512
MAX_TAIL_LINES = 10_000
READ_FILE_RANGES_LIMIT = 4


def reader_lines_for_ast_span(source: str, start_line: int, end_line: int) -> tuple[int, int]:
    """Map a Python physical line span onto the numbered-reader rows."""
    physical = reader_row = 1
    start = 1 if start_line == 1 else None
    end = 1
    for ending in LINE_BREAK_RE.finditer(source):
        if physical == end_line:
            end = reader_row
        if ending.group()[0] in "\r\n":
            physical += 1
            reader_row += 1
            if physical == start_line:
                start = reader_row
        else:
            reader_row += 1
    if start is None:
        raise ValueError("line beyond end of source")
    if physical <= end_line:
        end = reader_row
    return start, end


def compact_numbered_feedback_from_config(section: object) -> bool:
    value = section.get("compact_numbered_feedback", True) if isinstance(section, dict) else True
    if type(value) is not bool:
        raise ValueError("wairu.protocol.compact_numbered_feedback must be a boolean")
    return value


@dataclass(frozen=True)
class LinePageRequest:
    offset: int
    limit: int
    column: int
    expected: str
    budget: int
    tail_lines: int = 0
    approved_revision: bool = False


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


class _TailPage:
    """Keep the newest consecutive whole rows within both page ceilings."""

    def __init__(self, count: int, budget: int):
        self.count = count
        self.budget = budget
        self.lines: deque[str] = deque()
        self._size = 0
        self._number = 0
        self._remaining = 0
        self._pieces: list[str] = []

    def add(self, number: int, piece: str, *, complete: bool) -> None:
        if number != self._number:
            self._number = number
            prefix = f"{number}|"
            self._remaining = self.budget - len(prefix)
            self._pieces = [prefix]
        self._remaining -= len(piece)
        if self._remaining >= 0:
            self._pieces.append(piece)
        else:
            self._pieces.clear()
        if not complete:
            return
        if self._remaining < 0:
            # An oversized row separates any older rows from the newest suffix.
            self.lines.clear()
            self._size = 0
            return
        line = "".join(self._pieces)
        self._pieces.clear()
        self.lines.append(line)
        self._size += len(line)
        while len(self.lines) > self.count or self._size > self.budget:
            self._size -= len(self.lines.popleft())


def _tail_result(path: str, revision: str, total: int, count: int, lines: list[str]) -> dict:
    first_requested = max(1, total - count + 1)
    first_rendered = total - len(lines) + 1
    omitted = first_rendered - first_requested
    return {
        "path": path,
        "revision": revision,
        "offset": first_rendered if lines else first_requested,
        "limit": count,
        "total_lines": total,
        "tail_lines": count,
        "lines": lines,
        "truncated": omitted > 0,
        **({"next_read": {
            "path": path, "offset": first_requested, "limit": omitted,
            "column_offset": 0, "expected_revision": revision,
        }} if omitted else {}),
    }


def read_line_page(
    path: Path, offset: int, limit: int, column: int, expected: str, budget: int, stop: Event, *, tail_lines: int = 0,
    approved_revision: bool = False, content: bytes | None = None,
) -> dict:
    """Read one display page and fingerprint its entire input on the same descriptor."""
    request = LinePageRequest(offset, limit, column, expected, budget, tail_lines, approved_revision)
    [page] = read_line_pages(path, [request], stop, content=content)
    return page


def read_line_pages(path: Path, requests: list[LinePageRequest], stop: Event, *, content: bytes | None = None) -> list[dict]:
    """Read independent bounded pages from a single verified traversal of one file."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pages = [
        _TailPage(request.tail_lines, request.budget) if request.tail_lines
        else _Page(request.offset, request.limit, request.column, request.budget)
        for request in requests
    ]
    finished_rows = 0
    open_row = previous_cr = False
    with (path.open("rb") if content is None else BytesIO(content)) as stream:
        initial = fstat(stream.fileno()) if content is None else None
        scanned = 0
        while True:
            if stop.is_set():
                raise asyncio.CancelledError
            raw = stream.read(_BLOCK_BYTES)
            scanned += len(raw)
            # A growing log may never reach EOF. Some virtual files legitimately
            # report zero size, so require an observed size change before refusing.
            if initial is not None and scanned > initial.st_size and fstat(stream.fileno()).st_size != initial.st_size:
                return [_revision_error(request, _CHANGED) for request in requests]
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
                _add_block_to_pages(pages, block, first, finished_rows, int(open_row))
            if not raw:
                break
        if initial is not None:
            final = fstat(stream.fileno())
            if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
                final.st_size, final.st_mtime_ns, final.st_ctime_ns,
            ):
                return [_revision_error(request, _CHANGED) for request in requests]
    revision = "sha256:" + digest.hexdigest()
    total = finished_rows + int(open_row)
    return [_render_page(path, request, page, revision, total, open_row) for request, page in zip(requests, pages, strict=True)]


def _add_block_to_pages(pages, block, first, finished_rows, open_row):
    last = finished_rows + open_row
    parts = None
    for page in pages:
        tail = isinstance(page, _TailPage)
        if tail:
            start, end = max(first, finished_rows - page.count + 1), last
        elif page.error or page.continuation is not None:
            continue
        else:
            start, end = max(first, page.first), min(last, page.last)
        if start > end:
            continue
        if parts is None:
            parts = block.splitlines()
        for number in range(start, end + 1):
            page.add(number, parts[number - first], complete=number <= finished_rows)
            if not tail and (page.error or page.continuation):
                break


def _revision_error(request: LinePageRequest, message: str) -> dict:
    if request.approved_revision:
        return {"error": WORKFLOW_REVIEW_REVISION_NOTICE, "error_code": WORKFLOW_REVIEW_REVISION_CHANGED}
    return {"error": message}


def _render_page(path, request, page, revision, total, open_row):
    if request.expected and request.expected != revision:
        return _revision_error(request, "File revision changed. Start a new read to inspect the current file.")
    if isinstance(page, _TailPage):
        if open_row:
            page.add(total, "", complete=True)
        return _tail_result(str(path), revision, total, page.count, list(page.lines))
    if open_row and page.first <= total <= page.last and not page.error and not page.continuation:
        page.add(total, "", complete=True)
    return page.result(path, revision, total, request.limit)


def snapshot_line_page(path: Path, lines: list[str], revision: str, offset: int, limit: int, column: int, budget: int) -> dict:
    """Page complete lines from an already verified document snapshot."""
    page = _Page(offset, limit, column, budget)
    for number in range(page.first, min(page.last, len(lines)) + 1):
        page.add(number, lines[number - 1], complete=True)
        if page.error or page.continuation:
            break
    return page.result(path, revision, len(lines), limit)


def compact_line_page(page: dict) -> dict | None:
    """Project a settled page and point to the first omitted display character."""
    if count := page.get("tail_lines"):
        remaining = COMPACT_LINE_PAGE_CHARS
        retained = 0
        for line in reversed(page["lines"]):
            remaining -= len(line)
            if remaining < 0:
                break
            retained += 1
        if retained == len(page["lines"]):
            return None
        lines = page["lines"][len(page["lines"]) - retained:]
        smaller = _tail_result(page["path"], page["revision"], page["total_lines"], count, lines)
        prior_cap = page.get("next_read", {}).get("max_chars", COMPACT_LINE_PAGE_CHARS)
        smaller["next_read"]["max_chars"] = min(prior_cap, COMPACT_LINE_PAGE_CHARS)
        if "workflow_git" in page:
            smaller["workflow_git"] = page["workflow_git"]
        return {**smaller, "compacted": True}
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


def compact_line_feedback(page: dict) -> str | None:
    projected = compact_line_page(page)
    return json.dumps(projected, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if projected else None


def line_page_handoff(content: str) -> dict | None:
    """Keep bounded excerpts and runnable coordinates from a saved numbered page."""
    try:
        page = json.loads(content)
    except ValueError:
        return None
    return numbered_page_handoff(page)


def numbered_page_handoff(page: object) -> dict | None:
    """Validate a decoded single or batched numbered-file observation."""
    if not isinstance(page, dict) or "error" in page:
        return None
    path, revision, rows = (page.get(key) for key in ("path", "revision", "lines"))
    first, column, total = page.get("offset"), page.get("column_offset", 0), page.get("total_lines")
    if (
        not isinstance(path, str) or not (path.startswith("/") or Path(path).is_absolute())
        or not isinstance(revision, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision)
        or not isinstance(rows, list) or not rows
        or not all(type(value) is int and 0 <= value < 2**53 for value in (first, column, total))
        or not 1 <= first <= total - len(rows) + 1
        or any(not isinstance(row, str) or not row.startswith(f"{number}|")
               for number, row in enumerate(rows, start=first))
        or type(page.get("truncated")) is not bool or page["truncated"] != ("next_read" in page)
    ):
        return None
    result = {
        "read_again": {"path": path, "offset": first, "limit": len(rows), "column_offset": column,
                       "expected_revision": revision, "max_chars": sum(map(len, rows))},
        "row_head": rows[0][:72],
    }
    if len(rows) > 1 or len(rows[0]) > 72:
        result["row_tail"] = rows[-1][-72:]
    if page["truncated"]:
        cursor = page["next_read"]
        if (
            not isinstance(cursor, dict)
            or cursor.keys() - {"path", "expected_revision", "offset", "limit", "column_offset", "max_chars"}
            or cursor.get("path") != path or cursor.get("expected_revision") != revision
            or not all(type(cursor.get(key)) is int and low <= cursor[key] < 2**53
                       for key, low in (("offset", 1), ("limit", 1), ("column_offset", 0)))
            or ("max_chars" in cursor and (type(cursor["max_chars"]) is not int
                                          or not 0 < cursor["max_chars"] < 2**53))
        ):
            return None
        result["next_read"] = cursor
    try:
        path.encode()
        result["row_head"].encode()
        result.get("row_tail", "").encode()
    except UnicodeError:
        return None
    return result


def _numbered_page_end(page, checked):
    """Return the last displayed line and its continuation column, or reject the cursor."""
    read = checked["read_again"]
    first, count = read["offset"], len(page["lines"])
    last = first + count - 1
    if cursor := checked.get("next_read"):
        position = cursor["offset"], cursor["column_offset"]
        tail = page.get("tail_lines")
        tail_prefix = (
            type(tail) is int and tail > count and last == page["total_lines"]
            and cursor["offset"] == max(1, last - tail + 1)
            and cursor["offset"] + cursor["limit"] == first and cursor["column_offset"] == 0
        )
        if position[0] == last and position[1] > 0:
            return last, position[1]
        if position != (last + 1, 0) and not tail_prefix:
            return None
    return last, 0


def complete_numbered_rows(page):
    """Return the first line and complete rows from a validated numbered page."""
    if (checked := numbered_page_handoff(page)) is None or (end := _numbered_page_end(page, checked)) is None:
        return None
    read = checked["read_again"]
    first = read["offset"]
    rows = page["lines"][:-1] if end[1] else page["lines"]
    if read["column_offset"]:
        first += 1
        rows = rows[1:]
    return (first, rows) if rows else None


def numbered_row_fragments(page):
    """Yield display coordinates and exact line fragments from one validated native page."""
    if (checked := numbered_page_handoff(page)) is None or (end := _numbered_page_end(page, checked)) is None:
        return
    read = checked["read_again"]
    first, column = read["offset"], read["column_offset"]
    last, continuation = end
    if continuation:
        tail = page["lines"][-1].partition("|")[2]
        if continuation != (column if first == last else 0) + len(tail):
            return
    for line, row in enumerate(page["lines"], first):
        yield line, column if line == first else 0, row.partition("|")[2], not (line == last and continuation)
