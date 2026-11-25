"""Shared line and revision semantics for editor text and navigation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wairu.plugins.text_edits import byte_revision, decode_editable

MAX_DOCUMENT_BYTES = 1024 * 1024
DOCUMENT_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_NEWLINE = re.compile(r"\r\n|\r|\n")


class DocumentSnapshotError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DocumentSnapshot:
    text: str
    lines: list[str]
    revision: str
    source: str


def document_snapshot(data, source):
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentSnapshotError("too_large", "Document reads accept up to 1 MiB")
    try:
        text = decode_editable(data)
    except ValueError as exc:
        raise DocumentSnapshotError("invalid_document", "Document reads require UTF-8 text") from exc
    return DocumentSnapshot(text, _NEWLINE.split(text), byte_revision(data), source)


async def read_editor_snapshot(path, read_buffer):
    try:
        text = await read_buffer(path)
        if not isinstance(text, str):
            raise ValueError("No editor text")
    except (OSError, ValueError) as exc:
        raise DocumentSnapshotError("buffer_unavailable", "The editor could not supply its current document") from exc
    if len(text) > MAX_DOCUMENT_BYTES:
        raise DocumentSnapshotError("too_large", "Document reads accept up to 1 MiB")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DocumentSnapshotError("invalid_document", "Document reads require UTF-8 text") from exc
    return document_snapshot(data, "editor")
