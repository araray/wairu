"""Select the saved numbered pages a worktree writer can still use for a patch."""

from __future__ import annotations

import json
from pathlib import Path

from wairu.plugins.line_reader import line_page_handoff
from wairu.plugins.patch_files import PATCH_FILES

COALESCED_WORKTREE_HISTORY = 2


def _native_results(messages):
    from llmcore.context.tool_feedback import response_tool_calls

    calls = {}
    for message in messages:
        if message.role == "assistant":
            native = message.tool_calls or message.metadata.get("tool_calls") or []
            normalized = response_tool_calls({"message": {"tool_calls": native}}) or ()
            calls = {call["id"]: call["function"]["name"] for call in normalized}
        elif message.role == "tool":
            call_id = message.tool_call_id or message.metadata.get("tool_call_id")
            if (name := calls.pop(call_id, None)) is not None:
                yield message, name
        else:
            calls = {}


def _object(content):
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def active_worktree_read_pages(checkout, messages, covered_ids):
    """Return full pages in the proposed cut that cover the latest known file revisions."""
    from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

    by_path = {}
    for message, tool in _native_results(messages):
        if tool == "read_file_lines":
            summary = line_page_handoff(message.content)
            if not summary:
                continue
            coordinates = summary["read_again"]
            path = Path(coordinates["path"])
            if not checkout.owns(path):
                continue
            revision = coordinates["expected_revision"]
            if path not in by_path or by_path[path][0] != revision:
                by_path[path] = (revision, {})
            window = tuple(coordinates[key] for key in ("offset", "limit", "column_offset", "max_chars"))
            by_path[path][1][window] = message
        elif tool in WORKTREE_EDITS:
            result = _object(message.content)
            if isinstance(raw_path := result.get("path"), str) and (revision := result.get("revision")):
                path = Path(raw_path)
                if path in by_path and by_path[path][0] != revision:
                    del by_path[path]
        elif tool == PATCH_FILES:
            result = _object(message.content)
            if not isinstance(files := result.get("files"), list):
                continue
            for file in files:
                if (isinstance(file, dict) and file.get("state") == "after"
                        and isinstance(raw_path := file.get("path"), str)):
                    by_path.pop(checkout.root / raw_path, None)
    return {message.id: _object(message.content) for _, windows in by_path.values()
            for message in windows.values() if message.id in covered_ids}


def coalesce_worktree_read_pages(pages):
    """Reference one full page when it contains the exact rows of another."""
    complete = sorted(
        ((source, page) for source, page in pages.items() if not page["truncated"] and not page.get("column_offset")),
        key=lambda item: (item[1]["path"], item[1]["revision"], item[1]["offset"], -len(item[1]["lines"])),
    )
    wider_pages = {}
    covered_by = {}
    for source, page in complete:
        group = (page["path"], page["revision"])
        offset, rows = page["offset"], page["lines"]
        end = offset + len(rows)
        wider = wider_pages.get(group)
        if wider is None or end > wider[1]["offset"] + len(wider[1]["lines"]):
            wider_pages[group] = (source, page)
            continue
        broader_source, broader_page = wider
        relative = offset - broader_page["offset"]
        if broader_page["lines"][relative:relative + len(rows)] == rows:
            covered_by[source] = broader_source
    return {source: page for source, page in pages.items() if source not in covered_by}, covered_by
