"""A numbered read of the ACP editor's current workspace snapshot."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from wairu.plugins.base import tool
from wairu.plugins.line_reader import snapshot_line_page
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.document_snapshot import (
    DOCUMENT_REVISION,
    DocumentSnapshotError,
    read_editor_snapshot,
)

READ_EDITOR_TOOL = "read_editor_lines"
EDITOR_READER_VERSION = 1
_PAGE_CHARS = 8_192


class EditorLineReader:
    def __init__(self, files, workspace, read_buffer):
        self.files, self.workspace, self.read_buffer = files, Path(workspace), read_buffer

    def definition(self):
        return replace(self.read_editor_lines._tool_definition, handler=self.read_editor_lines)

    def _resolve(self, path):
        resolved = resolve_workspace_path(str(self.workspace / path), [self.workspace])
        if (resolved == self.workspace or ".git" in resolved.relative_to(self.workspace).parts
                or self.files._resolve(str(resolved)) != resolved):
            raise PermissionError("Supply an authorized workspace document")
        return resolved

    @tool(
        description="Read numbered lines from the current ACP editor buffer. Use next_read from an editor-backed "
        "lsp location or from this tool to reopen the exact buffer revision. Offsets are one-based lines and "
        "column_offset counts Unicode code points from zero.",
        idempotent=True,
        permissions=["read_fs"],
        execution_target="local",
    )
    async def read_editor_lines(
        self, path: str, offset: int = 1, limit: int = 100, column_offset: int = 0,
        expected_revision: str = "", max_chars: int = 0,
    ) -> dict:
        if not isinstance(path, str) or not path.strip() or "\0" in path:
            return {"error": "Supply a workspace document", "code": "invalid_path"}
        if (type(offset) is not int or offset < 1 or type(limit) is not int or not 1 <= limit <= 10_000
                or type(column_offset) is not int or column_offset < 0 or type(max_chars) is not int or max_chars < 0):
            return {"error": "Use a positive line offset, a limit of 1 to 10000, and nonnegative column_offset and max_chars",
                    "code": "invalid_range"}
        if not isinstance(expected_revision, str) or (expected_revision and not DOCUMENT_REVISION.fullmatch(expected_revision)):
            return {"error": "Use a sha256 revision from a previous editor read", "code": "invalid_revision"}
        try:
            target = await asyncio.to_thread(self._resolve, path)
        except (OSError, ValueError, RuntimeError):
            return {"error": "The editor document is outside the authorized workspace", "code": "outside_workspace"}
        if expected_revision and self.workspace / path != target:
            return {"error": "The pinned editor path changed. Read the current document and retry.", "code": "stale_document"}
        try:
            async with asyncio.timeout(10):
                document = await read_editor_snapshot(target, self.read_buffer)
        except DocumentSnapshotError as exc:
            return {"error": str(exc), "code": exc.code}
        except TimeoutError:
            return {"error": "The editor document read timed out", "code": "buffer_unavailable"}
        try:
            current = await asyncio.to_thread(self._resolve, path) == target
        except (OSError, ValueError, RuntimeError):
            current = False
        if not current or (expected_revision and expected_revision != document.revision):
            return {"error": "The editor document changed. Read the current revision and retry.", "code": "stale_document"}
        budget = min(max_chars or _PAGE_CHARS, _PAGE_CHARS, self.files.max_read_size)
        page = await asyncio.to_thread(
            snapshot_line_page, target, document.lines, document.revision, offset, limit, column_offset, budget,
        )
        if "error" in page:
            return {**page, "code": "invalid_range"}
        if max_chars and "next_read" in page:
            page["next_read"]["max_chars"] = max_chars
        return {**page, "source": "editor"}


def is_editor_line_reader(definition):
    handler = getattr(definition, "handler", None)
    return (
        type(getattr(handler, "__self__", None)) is EditorLineReader
        and getattr(handler, "__func__", None) is EditorLineReader.read_editor_lines
    )
