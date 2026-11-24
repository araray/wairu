"""Literal text edits shared by the approval preview and the workspace writer."""

import hashlib
import re
from pathlib import Path
from typing import Any

from wairu.plugins.workspace import open_canonical_file

_NEWLINE = re.compile(r"\r\n|\r|\n")


def byte_revision(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_revision(path: Path) -> str:
    """Identify full file bytes, including line endings. Absence is a separate state."""
    try:
        with path.open("rb") as source:
            return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()
    except FileNotFoundError:
        return "absent"


def write_revision(path: Path, data: bytes, expected: str) -> str:
    """Compare at the local write boundary and return the revision of submitted bytes."""
    if expected == "absent":
        try:
            with path.open("xb") as target:
                target.write(data)
        except FileExistsError as exc:
            raise ValueError("Stale file revision: the target now exists") from exc
    else:
        if expected and file_revision(path) != expected:
            raise ValueError("Stale file revision: re-read the file before editing")
        path.write_bytes(data)
    return byte_revision(data)


def decode_editable(data: bytes) -> str:
    """Decode without replacing corrupt bytes or translating line endings."""
    if b"\0" in data:
        raise ValueError("Cannot edit binary content with a text tool")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Cannot make a lossless UTF-8 text edit") from exc


def read_editable(path: Path, expected: str = "") -> str:
    """Compute an edit only from the bytes that match its pinned revision."""
    if not expected:
        return decode_editable(path.read_bytes())
    with open_canonical_file(path) as source:
        data = source.read()
    if byte_revision(data) != expected:
        raise ValueError("Stale file revision: re-read the file before editing")
    return decode_editable(data)


def replace_unique_text(text: str, old: str, new: str) -> tuple[str, int]:
    """Match editor-style newlines and change only the matched byte interval."""
    if "\r" not in text and "\r" not in old:
        count = text.count(old)
        return (text.replace(old, new, 1) if count == 1 else text), count

    # Each line break in the requested text matches exactly one on disk.
    pattern = re.compile(r"(?:\r\n|\r(?!\n)|(?<!\r)\n)".join(map(re.escape, _NEWLINE.split(old))))
    matches = pattern.finditer(text)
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


def apply_text_edits(content: str, edits: list[Any]) -> tuple[str, int, list[str]]:
    """Apply unique replacements in order and report every skipped edit."""
    applied = 0
    errors: list[str] = []
    for i, edit in enumerate(edits):
        if not isinstance(edit, dict):
            errors.append(f"edit {i}: not an object")
            continue
        old = edit.get("old")
        new = edit.get("new", "")
        if not isinstance(old, str) or not old:
            errors.append(f"edit {i}: missing or empty 'old'")
            continue
        if not isinstance(new, str):
            errors.append(f"edit {i}: replacement must be text")
            continue
        updated, occurrences = replace_unique_text(content, old, new)
        if occurrences == 0:
            errors.append(f"edit {i}: old text not found")
            continue
        if occurrences > 1:
            errors.append(f"edit {i}: old text appears {occurrences} times (not unique)")
            continue
        content = updated
        applied += 1
    return content, applied, errors
