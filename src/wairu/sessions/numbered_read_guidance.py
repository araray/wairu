"""Offer native continuation arguments for an observed clipped source line."""

from collections import defaultdict
from pathlib import Path

from wairu.plugins.line_reader import numbered_row_fragments
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES
from wairu.sessions.worktree_read_context import exact_native_numbered_feedback

NUMBERED_READ_GUIDANCE_VERSION = 1


def numbered_read_guidance_options(protocol):
    enabled = protocol.get("numbered_read_guidance", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol].numbered_read_guidance must be a boolean.")
    return {"numbered_read_guidance": NUMBERED_READ_GUIDANCE_VERSION} if enabled else {}


def _visible_pages(receipts, step, options):
    required = set(options.get("required_tool_result_ids") or ())
    for key in ("required_staged_tool_result_projections", "tool_result_projections"):
        required.difference_update(item.message_id for item in options.get(key) or ())
    for message in options.get("extra_messages") or ():
        if message.role != "tool" or message.id not in required or not message.tool_call_id:
            continue
        key = receipts.call_key(step - 1, message.tool_call_id)
        if result := receipts.results.get(key):
            for _, page in exact_native_numbered_feedback(result, message.content, step_scoped=receipts.step_scoped):
                yield page


def _pending_cursor(pages, workspace, ranges):
    """Choose an uncovered cursor from the current native feedback group."""
    fragments = defaultdict(list)
    pending = []
    for page in pages:
        rows = list(numbered_row_fragments(page))
        if not rows:
            continue
        path = Path(page["path"])
        if not path.is_relative_to(workspace):
            continue
        relative = path.relative_to(workspace)
        if not relative.parts or any(part.lower() in {".git", ".."} for part in relative.parts):
            continue
        source = relative.as_posix(), page["revision"]
        for line, column, text, final in rows:
            fragments[source, line].append((column, column + len(text), final))
        cursor = page.get("next_read")
        _, _, _, complete = rows[-1]
        if cursor and not complete:
            pending.append((source, {**cursor, "path": source[0]}))

    def covers_target(source, line):
        path, revision = source
        return any(scope["path"] == path and scope["revision"] == revision
                   and scope["start"] <= line <= scope["end"] for scope in ranges)

    pending.sort(key=lambda item: (not covers_target(item[0], item[1]["offset"]), item[0],
                                   item[1]["offset"], item[1]["column_offset"]))
    for source, cursor in pending:
        column = cursor["column_offset"]
        if not any(first <= column < last or (final and first <= column == last)
                   for first, last, final in fragments[source, cursor["offset"]]):
            return cursor
    return None


def guide_numbered_read_request(receipts, step, options):
    """Keep the cue request-local and preserve the native tool result bytes."""
    readers = {tool.name: tool.parameters.get("properties", {}) for tool in options.get("tools") or ()
               if tool.name in {"read_file_lines", "read_file_ranges"}}
    if not readers:
        return options
    ranges = receipts.opened.get("required_findings", {}).get("ranges", ())
    cursor = _pending_cursor(_visible_pages(receipts, step, options), Path(receipts.workspace), ranges)
    if cursor is None:
        return options
    if cursor.keys() <= readers.get("read_file_lines", {}).keys():
        tool, arguments = "read_file_lines", cursor
    elif "ranges" in readers.get("read_file_ranges", {}):
        tool, arguments = "read_file_ranges", {"ranges": [cursor]}
    else:
        return options
    command = json_line(arguments, sort_keys=True)
    cue = (
        "The numbered source page stopped mid-line. If you need the rest of that line, "
        f"call {tool} with these continuation arguments: {command}\n"
        "Repeating the original arguments returns the same prefix."
    )
    prior = options.get("request_guidance")
    guidance = f"{prior}\n\n{cue}" if prior else cue
    if len(guidance.encode()) > MAX_GUIDANCE_BYTES:
        return options
    return {**options, "request_guidance": guidance}
