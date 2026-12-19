"""Offer native continuation arguments for clipped numbered source feedback."""

from collections import defaultdict
from itertools import islice
from pathlib import Path

from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT, numbered_row_fragments
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES
from wairu.sessions.worktree_read_context import visible_native_numbered_pages

CLIPPED_LINE_GUIDANCE = 1
NUMBERED_READ_GUIDANCE_VERSION = 2
NUMBERED_READ_GUIDANCE_VERSIONS = (CLIPPED_LINE_GUIDANCE, NUMBERED_READ_GUIDANCE_VERSION)


def numbered_read_guidance_options(protocol):
    enabled = protocol.get("numbered_read_guidance", True)
    pages = protocol.get("numbered_page_guidance", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol].numbered_read_guidance must be a boolean.")
    if type(pages) is not bool:
        raise ValueError("[wairu.protocol].numbered_page_guidance must be a boolean.")
    version = NUMBERED_READ_GUIDANCE_VERSION if pages else CLIPPED_LINE_GUIDANCE
    return {"numbered_read_guidance": version} if enabled else {}


def _pending_cursors(pages, workspace, ranges, *, whole_pages):
    """Yield missing revision-bound continuations from the current native feedback."""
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
        last, _, _, complete = rows[-1]
        if cursor and (not complete or (whole_pages and cursor["offset"] == last + 1)):
            pending.append((source, {**cursor, "path": source[0]}))

    def covers_target(source, line):
        path, revision = source
        return any(scope["path"] == path and scope["revision"] == revision
                   and scope["start"] <= line <= scope["end"] for scope in ranges)

    pending.sort(key=lambda item: (not covers_target(item[0], item[1]["offset"]), item[0],
                                   item[1]["offset"], item[1]["column_offset"]))
    seen = set()
    for source, cursor in pending:
        line, column = cursor["offset"], cursor["column_offset"]
        position = source, line, column
        if position in seen or any(first <= column < last or (final and first <= column == last)
                                   for first, last, final in fragments[source, line]):
            continue
        seen.add(position)
        yield cursor


def _cue(cursors, readers):
    single = readers.get("read_file_lines", {})
    if "ranges" in readers.get("read_file_ranges", {}) and (len(cursors) > 1 or not cursors[0].keys() <= single.keys()):
        tool, arguments = "read_file_ranges", {"ranges": cursors}
    else:
        cursor = next((row for row in cursors if row.keys() <= single.keys()), None)
        if cursor is None:
            return ""
        tool, arguments = "read_file_lines", cursor
        cursors = [cursor]
    command = f"call {tool} with these continuation arguments: {json_line(arguments, sort_keys=True)}"
    if len(cursors) == 1 and cursors[0]["column_offset"]:
        return (
            "The numbered source page stopped mid-line. If you need the rest of that line, "
            f"{command}\nRepeating the original arguments returns the same prefix."
        )
    return (
        "If you need the remaining source, continue at the returned line and column. "
        "Using the original offsets with a higher limit can return the same clipped prefixes.\n"
        f"To continue, {command}"
    )


def guide_numbered_read_request(receipts, step, options):
    """Keep the cue request-local and preserve the native tool result bytes."""
    readers = {tool.name: tool.parameters.get("properties", {}) for tool in options.get("tools") or ()
               if tool.name in {"read_file_lines", "read_file_ranges"}}
    if not readers:
        return options
    ranges = receipts.opened.get("required_findings", {}).get("ranges", ())
    pages = (page for _, page in visible_native_numbered_pages(receipts, step, options))
    whole_pages = receipts.opened.get("numbered_read_guidance") == NUMBERED_READ_GUIDANCE_VERSION
    maximum = READ_FILE_RANGES_LIMIT if whole_pages else 1
    cursors = list(islice(_pending_cursors(pages, Path(receipts.workspace), ranges, whole_pages=whole_pages), maximum))
    prior = options.get("request_guidance")
    for count in range(len(cursors), 0, -1):
        if cue := _cue(cursors[:count], readers):
            guidance = f"{prior}\n\n{cue}" if prior else cue
            if len(guidance.encode()) <= MAX_GUIDANCE_BYTES:
                return {**options, "request_guidance": guidance}
    return options
