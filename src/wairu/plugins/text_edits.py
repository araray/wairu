"""Literal text edits shared by the approval preview and the workspace writer."""

import hashlib
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wairu.plugins.line_reader import LINE_BREAK_RE
from wairu.plugins.workspace import open_canonical_file

_NEWLINE = re.compile(r"\r\n|\r|\n")
_SHA256_HEX = re.compile(r"[a-fA-F0-9]{64}")
_EDIT_HINT_ANCHORS = 2
_EDIT_HINT_MATCHES = 3


@dataclass(frozen=True, slots=True)
class EditReadLocation:
    edit: int
    line: int
    column: int
    basis: str


REVISIONED_TEXT_FEEDBACK = "revisioned_text_v1"


class StaleProposalRevision(ValueError):
    """An edit proposal failed a revision check before any approval or write."""

    def __init__(self, message: str, read_path: str | None = None):
        super().__init__(message)
        self.read_path = read_path


def byte_revision(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def canonical_file_revision(revision: str) -> str:
    """Normalize a complete SHA-256 digest supplied as a file revision."""
    digest = revision.removeprefix("sha256:")
    if _SHA256_HEX.fullmatch(digest):
        return "sha256:" + digest.lower()
    return revision


def file_revision(path: Path) -> str:
    """Identify full file bytes, including line endings. Absence is a separate state."""
    try:
        with path.open("rb") as source:
            return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()
    except FileNotFoundError:
        return "absent"


def decode_editable(data: bytes) -> str:
    """Decode without replacing corrupt bytes or translating line endings."""
    if b"\0" in data:
        raise ValueError("Cannot edit binary content with a text tool")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Cannot make a lossless UTF-8 text edit") from exc


def read_editable(path: Path, expected: str = "") -> tuple[str, str]:
    """Return lossless text and its revision from the same file read."""
    with open_canonical_file(path) as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError(f"Expected a regular edit target: {path}")
        data = source.read()
    revision = byte_revision(data)
    if expected and revision != canonical_file_revision(expected):
        raise ValueError("Stale file revision: re-read the file before editing")
    return decode_editable(data), revision


def _multiline_literal(old: str) -> re.Pattern[str]:
    return re.compile(r"(?:\r\n|\r(?!\n)|(?<!\r)\n)".join(map(re.escape, _NEWLINE.split(old))))


def replace_unique_text(text: str, old: str, new: str) -> tuple[str, int]:
    """Match editor-style newlines and change only the matched byte interval."""
    if "\r" not in text and "\r" not in old:
        count = text.count(old)
        return (text.replace(old, new, 1) if count == 1 else text), count

    # Each line break in the requested text matches exactly one on disk.
    matches = _multiline_literal(old).finditer(text)
    first = next(matches, None)
    if first is None:
        return text, 0
    others = sum(1 for _ in matches)
    if others:
        return text, others + 1

    # For additions choose the convention in or just after the replaced span,
    # falling back to the preceding line when editing an unterminated final line.
    local = _NEWLINE.search(text, first.start())
    if local:
        ending = local.group()
    else:
        pos = max(text.rfind("\r", 0, first.start()), text.rfind("\n", 0, first.start()))
        ending = (
            "\r\n" if pos > 0 and text[pos - 1 : pos + 1] == "\r\n" else text[pos : pos + 1] or "\n"
        )
    replacement = re.sub(r"(?<!\r)\n", lambda _: ending, new)
    return text[: first.start()] + replacement + text[first.end() :], 1


def ambiguous_replacement_error(edit: Any, index: int) -> str | None:
    # A historical old-only entry means deletion. Extra fields can instead
    # carry replacement text that the caller put under the wrong key.
    if isinstance(edit, dict) and "old" in edit and "new" not in edit and len(edit) > 1:
        return f"edit {index}: supply the replacement as 'new'. Use 'new': \"\" to delete text."
    return None


def apply_text_edits(
    content: str, edits: list[Any], *, rejected_anchors: list[tuple[int, str]] | None = None,
) -> tuple[str, int, list[str]]:
    """Apply unique replacements in order and report every skipped edit."""
    applied = 0
    errors: list[str] = []
    for i, edit in enumerate(edits):
        if not isinstance(edit, dict):
            errors.append(f"edit {i}: not an object")
            continue
        old = edit.get("old")
        if not isinstance(old, str) or not old:
            errors.append(
                f"edit {i}: 'old' requires nonempty text already in the file. "
                "To insert beside existing text, put that unique text in 'old' and repeat it in 'new' "
                "with the insertion before or after it"
            )
            continue
        if error := ambiguous_replacement_error(edit, i):
            errors.append(error)
            continue
        new = edit.get("new", "")
        if not isinstance(new, str):
            errors.append(f"edit {i}: replacement must be text")
            continue
        updated, occurrences = replace_unique_text(content, old, new)
        if occurrences != 1:
            reason = "old text not found" if occurrences == 0 else f"old text appears {occurrences} times (not unique)"
            errors.append(f"edit {i}: {reason}")
            if rejected_anchors is not None and len(rejected_anchors) < _EDIT_HINT_ANCHORS:
                rejected_anchors.append((i, old))
            continue
        content = updated
        applied += 1
    return content, applied, errors


def valid_line_replacement(rows: Any) -> bool:
    return isinstance(rows, list) and all(
        isinstance(line, str) and "\0" not in line and not LINE_BREAK_RE.search(line) for line in rows
    )


def apply_line_edits(content: str, edits: list[Any]) -> str:
    """Apply nonoverlapping ranges numbered against one original file revision."""
    rows = content.splitlines(keepends=True)
    bom = "\ufeff" if content.startswith("\ufeff") else ""
    if bom:
        rows[0] = rows[0].removeprefix(bom)
    ranges = []
    for index, edit in enumerate(edits):
        if not isinstance(edit, dict) or edit.keys() != {"start_line", "end_line", "lines"}:
            raise ValueError(f"line edit {index}: supply start_line, end_line and lines")
        first, last, replacement = edit["start_line"], edit["end_line"], edit["lines"]
        if type(first) is not int or type(last) is not int or not 1 <= first <= last <= len(rows):
            raise ValueError(f"line edit {index}: use an inclusive range within the file's {len(rows)} numbered lines")
        if not valid_line_replacement(replacement):
            raise ValueError(f"line edit {index}: each replacement line must be text without a line separator or NUL")
        ranges.append((first - 1, last, replacement))

    result = [bom]
    cursor = 0
    for start, stop, replacement in sorted(ranges, key=lambda item: item[0]):
        if start < cursor:
            raise ValueError("Line edit ranges overlap on the requested file revision")
        result.extend(rows[cursor:start])
        if replacement:
            endings = [match.group() if (match := LINE_BREAK_RE.search(row)) else "" for row in rows[start:stop]]
            boundary = endings[-1]
            if not (local := endings[0]) and start and (previous := LINE_BREAK_RE.search(rows[start - 1])):
                local = previous.group()
            for index, line in enumerate(replacement):
                if index == len(replacement) - 1:
                    ending = boundary
                else:
                    ending = (endings[index] if index < len(endings) else "") or local or "\n"
                result.extend((line, ending))
        cursor = stop
    result.extend(rows[cursor:])
    return "".join(result)


def rejected_edit_batch(errors: list[str], *, anchor_mismatch: bool) -> str:
    """Explain why a batch was rejected without copying file content."""
    details = ". ".join(errors[:4])
    if len(errors) > 4:
        details += f". {len(errors) - 4} more replacements failed"
    guidance = " Re-read the file and select an exact match that occurs once." if anchor_mismatch else ""
    return f"No edits were applied. {details}.{guidance}"


def _anchor_starts(content: str, anchor: str) -> Iterator[int]:
    if _NEWLINE.search(anchor) and ("\r" in content or "\r" in anchor):
        yield from (match.start() for match in _multiline_literal(anchor).finditer(content))
        return
    position = content.find(anchor)
    while position >= 0:
        yield position
        position = content.find(anchor, position + len(anchor))


def _sampled_anchor_positions(positions: Iterator[int]) -> list[int]:
    """Keep the first two and the last match without buffering them all."""
    sampled: list[int] = []
    for position in positions:
        if len(sampled) < _EDIT_HINT_MATCHES:
            sampled.append(position)
        else:
            sampled[-1] = position
    return sampled


def _rejected_anchor_positions(content: str, anchor: str) -> tuple[str, list[int]]:
    positions = _sampled_anchor_positions(_anchor_starts(content, anchor))
    if positions or not LINE_BREAK_RE.search(anchor):
        return "exact_anchor", positions
    lines = dict.fromkeys(line.strip() for line in LINE_BREAK_RE.split(anchor) if len(line.strip()) >= 8)
    for line in sorted(lines, key=len, reverse=True)[:_EDIT_HINT_MATCHES]:
        positions = _sampled_anchor_positions(_anchor_starts(content, line))
        if positions:
            return "surviving_anchor_line", positions
    return "exact_anchor", []


def rejected_edit_locations(content: str, anchors: list[tuple[int, str]]) -> tuple[EditReadLocation, ...]:
    """Locate rejected anchors in the original file, before any replacements."""
    candidates = []
    for edit, anchor in anchors:
        basis, positions = _rejected_anchor_positions(content, anchor)
        candidates.extend((position, edit, basis) for position in positions)
    if not candidates:
        return ()
    boundaries = LINE_BREAK_RE.finditer(content)
    boundary = next(boundaries, None)
    line, start = 1, 0
    locations = []
    for position, edit, basis in sorted(candidates):
        while boundary is not None and boundary.end() <= position:
            line, start = line + 1, boundary.end()
            boundary = next(boundaries, None)
        locations.append(EditReadLocation(edit, line, position - start, basis))
    return tuple(sorted(locations, key=lambda location: location.edit))
