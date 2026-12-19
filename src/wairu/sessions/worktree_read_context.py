"""Select the saved numbered pages a worktree writer can still use for a patch."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath

from wairu.plugins.line_reader import complete_numbered_rows, numbered_page_handoff
from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_bytes
from wairu.sessions.worktree_verifiers import failed_diagnostic_locations

COALESCED_WORKTREE_HISTORY = 2
BATCHED_WORKTREE_HISTORY = 3
SHARED_BATCH_CURSOR_HISTORY = 4


def native_numbered_pages(execution):
    result = execution.get("result")
    if not isinstance(result, dict) or execution.get("executed") is not True or result.get("success") is not True:
        return ()
    payload = result.get("result")
    if not isinstance(payload, dict):
        return ()
    if result.get("tool_name") == "read_file_lines" and result.get("file_page") is True:
        return ((None, payload),)
    if result.get("tool_name") == "read_file_ranges" and result.get("classify_source_ranges") is True:
        from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

        pages = payload.get("results")
        if isinstance(pages, list) and 1 <= len(pages) <= READ_FILE_RANGES_LIMIT:
            return tuple(enumerate(pages, 1))
    return ()


def exact_native_numbered_feedback(execution, content, *, step_scoped):
    pages = native_numbered_pages(execution)
    if not pages:
        return ()
    from wairu.sessions.tool_dispatch import format_tool_result_content

    result = execution["result"]
    if step_scoped:
        # Native feedback renders the same key order before and after journal replay.
        result = json.loads(contract_bytes(result))
    return pages if content == format_tool_result_content(result) else ()


def pinned_native_tool_feedback(options):
    """Return the required native results that have no replacement projection."""
    required = set(options.get("required_tool_result_ids") or ())
    for key in ("required_staged_tool_result_projections", "tool_result_projections"):
        required.difference_update(item.message_id for item in options.get(key) or ())
    for message in options.get("extra_messages") or ():
        if message.role == "tool" and message.id in required and message.tool_call_id:
            yield message


def visible_native_numbered_pages(receipts, step, options):
    """Select exact native tool pages pinned in this prepared request."""
    for message in pinned_native_tool_feedback(options):
        key = receipts.call_key(step - 1, message.tool_call_id)
        if result := receipts.results.get(key):
            for _, page in exact_native_numbered_feedback(result, message.content, step_scoped=receipts.step_scoped):
                yield key, page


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
    return {source: page for (source, _), page in _active_pages(checkout, messages, covered_ids).items()}


def quoted_worktree_reads(text):
    """Return source occurrences advertised as exact editable evidence."""
    sources = set()
    for line in text.split("\n"):
        if line.startswith("{"):
            quote = _object(line)
            if ("numbered_read" in quote or "numbered_read_from" in quote) and isinstance(source := quote.get("source"), str):
                sources.add(source)
    return sources


def _batch_observations(payload):
    from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

    pages = payload.get("results")
    if isinstance(pages, list) and 1 <= len(pages) <= READ_FILE_RANGES_LIMIT and "error" not in payload:
        for index, page in enumerate(pages, 1):
            if summary := numbered_page_handoff(page):
                yield index, page, summary


def batch_read_cursors(content, retained):
    """Quote original read and continuation coordinates for unquoted batch results."""
    selected = {item["range"] for item in retained}
    return [
        {"range": index, **{key: summary[key] for key in ("read_again", "next_read") if key in summary}}
        for index, _, summary in _batch_observations(_object(content)) if index not in selected
    ]


def coalesce_batch_read_cursors(source, cursors, earlier):
    """Reference identical emitted coordinates without equating the source observations."""
    projected, new = [], {}
    for cursor in cursors:
        index = cursor["range"]
        coordinates = {key: value for key, value in cursor.items() if key != "range"}
        key = json.dumps(coordinates, sort_keys=True)
        reference = earlier.get(key)
        if reference is not None:
            alias = {"range": index, "same_cursor_as": reference}
            if len(json_line(alias).encode()) < len(json_line(cursor).encode()):
                projected.append(alias)
                continue
        new.setdefault(key, {"source": source, "range": index})
        projected.append(cursor)
    return projected, new


def _active_pages(checkout, messages, covered_ids, *, batches=False):
    from wairu.plugins.builtin.files import READ_FILE_RANGES
    from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

    by_path = {}
    reads = {"read_file_lines", READ_FILE_RANGES} if batches else {"read_file_lines"}
    relevant = reads | WORKTREE_EDITS | {PATCH_FILES}
    for message, tool in _native_results(messages):
        if tool not in relevant:
            continue
        result = _object(message.content)
        if tool == "read_file_lines":
            summary = numbered_page_handoff(result)
            observations = [(None, result, summary)] if summary else ()
        elif tool == READ_FILE_RANGES:
            observations = _batch_observations(result)
        else:
            observations = ()
        for index, page, summary in observations:
            coordinates = summary["read_again"]
            path = Path(coordinates["path"])
            if not checkout.owns(path):
                continue
            revision = coordinates["expected_revision"]
            if path not in by_path or by_path[path][0] != revision:
                by_path[path] = (revision, {})
            window = tuple(coordinates[key] for key in ("offset", "limit", "column_offset", "max_chars"))
            by_path[path][1][window] = ((message.id, index), page)
        if tool in WORKTREE_EDITS:
            if isinstance(raw_path := result.get("path"), str) and (revision := result.get("revision")):
                path = Path(raw_path)
                if path in by_path and by_path[path][0] != revision:
                    del by_path[path]
        elif tool == PATCH_FILES:
            if not isinstance(files := result.get("files"), list):
                continue
            for file in files:
                if (isinstance(file, dict) and file.get("state") == "after"
                        and isinstance(raw_path := file.get("path"), str)):
                    by_path.pop(checkout.root / raw_path, None)
    return {ref: page for _, windows in by_path.values()
            for ref, page in windows.values() if ref[0] in covered_ids}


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


def _diagnostic_locations(prompt, *, all_locations):
    # The original verifier can run in a disposable checkout. Its path can
    # prioritize already saved rows, but never grants a file read.
    marker, _, footer = prompt.rpartition("\n")
    committed_check = marker.endswith("Use these observations to diagnose the failed check.")
    if not committed_check and not marker.endswith("Wairu reruns the selected check after edits."):
        return []
    evidence = _object(footer)
    diagnostics = evidence.get("diagnostics", evidence)
    locations = failed_diagnostic_locations(diagnostics, include_timeout=committed_check or all_locations)
    if all_locations and isinstance(diagnostics, dict):
        checks, additional = diagnostics.get("checks"), diagnostics.get("additional_diagnostics")
        if isinstance(checks, list) and isinstance(additional, list):
            states = {check["name"]: check["state"] for check in checks if isinstance(check, dict)
                      and isinstance(check.get("name"), str) and isinstance(check.get("state"), str)}
            for stage in additional:
                if isinstance(stage, dict) and isinstance(stage.get("name"), str):
                    locations.extend(failed_diagnostic_locations(
                        {**stage, "state": states.get(stage["name"])}, include_timeout=True,
                    ))
    return locations


def _focus_lines(checkout, page, diagnostics, *, all_locations):
    if not diagnostics:
        return ()
    relative = Path(page["path"]).relative_to(checkout.root)
    if all_locations:
        if (complete := complete_numbered_rows(page)) is None:
            return ()
        first, rows = complete
    else:
        first, rows = page["offset"], page["lines"]
    matches = (line for path, line in diagnostics if first <= line < first + len(rows)
               and _matches_diagnostic_path(path, relative))
    if all_locations:
        return tuple(dict.fromkeys(matches))
    focus = next(matches, None)
    return (focus,) if focus is not None else ()


def _matches_diagnostic_path(path, relative):
    local = relative.as_posix()
    if path == local or path.endswith("/" + local):
        return True
    windows = PureWindowsPath(path)
    if windows.drive or "\\" in path or isinstance(relative, PureWindowsPath):
        parts = PureWindowsPath(local).parts
        return PureWindowsPath(*windows.parts[-len(parts):]) == PureWindowsPath(local)
    return False


def _quote_bytes(fields, index):
    quote = fields if index is None else {"numbered_ranges": [{"range": index, **fields}]}
    return len(json_line(quote).encode())


def _focused_excerpt(page, focus, limit, index):
    summary = numbered_page_handoff(page)
    rows = page["lines"]
    center = focus - page["offset"]
    retained = None
    low, high = 1, len(rows)
    while low <= high:
        size = (low + high) // 2
        first = min(max(0, center - (size - 1) // 2), len(rows) - size)
        excerpt = {
            "path": page["path"], "revision": page["revision"], "offset": page["offset"] + first,
            "column_offset": page.get("column_offset", 0) if first == 0 else 0,
            "lines": rows[first:first + size], "read_again": summary["read_again"],
        }
        if index is not None and "next_read" in summary:
            excerpt["next_read"] = summary["next_read"]
        if _quote_bytes({"numbered_excerpt": excerpt}, index) <= limit:
            retained = excerpt
            low = size + 1
        else:
            high = size - 1
    return retained


def _focused_ranges(page, focuses, limit, index):
    complete = complete_numbered_rows(page)
    if complete is None:
        return None
    first, rows = complete
    cursors = numbered_page_handoff(page)
    ranges = []
    quote = {key: cursors[key] for key in ("read_again", "next_read") if key in cursors}
    quote["retained_numbered_ranges"] = ranges
    used = _quote_bytes(quote, index)
    for line in focuses:
        position = line - first
        if not 0 <= position < len(rows):
            continue
        window = {"offset": line, "lines": [rows[position]]}
        cost = len(json_line(window).encode()) + bool(ranges)
        if used + cost <= limit:
            ranges.append(window)
            used += cost
    if ranges:
        ranges.sort(key=lambda window: window["offset"])
        return quote
    return None


def numbered_excerpt_fields(excerpt):
    if "retained_numbered_ranges" in excerpt:
        return excerpt
    return {"numbered_excerpt": excerpt}


def bounded_worktree_read_pages(checkout, pages, prompt, limit, *, all_locations=False):
    """Fit complete reads and diagnostic-centered slices under one UTF-8 allowance."""
    diagnostics = _diagnostic_locations(prompt, all_locations=all_locations)
    ranked = []
    seen_focus = set()
    for source, page in reversed(tuple(pages.items())):
        focuses = _focus_lines(checkout, page, diagnostics, all_locations=all_locations)
        if focuses:
            source_revision = (page["path"], page["revision"])
            focuses = tuple(line for line in focuses if (*source_revision, line) not in seen_focus)
            if not focuses:
                continue
            seen_focus.update((*source_revision, line) for line in focuses)
        ranked.append((source, page, focuses))
    ranked.sort(key=lambda item: not item[2])
    full, excerpts = {}, {}
    remaining = limit
    focus_count = sum(bool(focuses) for _, _, focuses in ranked)
    for source, page, focuses in ranked:
        allowance = remaining // focus_count if focuses else remaining
        if focuses:
            focus_count -= 1
        index = source[1] if isinstance(source, tuple) else None
        size = _quote_bytes({"numbered_read": page}, index)
        if size <= allowance:
            full[source] = page
            remaining -= size
        elif focuses:
            excerpt = _focused_ranges(page, focuses, allowance, index) if len(focuses) > 1 else None
            if excerpt is None:
                excerpt = _focused_excerpt(page, focuses[0], allowance, index)
            if excerpt:
                excerpts[source] = excerpt
                remaining -= _quote_bytes(numbered_excerpt_fields(excerpt), index)
    return full, excerpts, limit - remaining


def opening_worktree_read_evidence(checkout, messages, covered, prompt, limit, *, batches=False, all_locations=False):
    order = {message.id: index for index, message in enumerate(covered)}
    pages = _active_pages(checkout, messages, order, batches=batches)
    ordered = dict(sorted(pages.items(), key=lambda item: (order[item[0][0]], item[0][1] or 0)))
    full, excerpts, _ = bounded_worktree_read_pages(checkout, ordered, prompt, limit, all_locations=all_locations)
    ranges = defaultdict(list)
    singles = {}
    for field, selected in (("numbered_read", full), ("numbered_excerpt", excerpts)):
        singles[field] = {source: page for (source, index), page in selected.items() if index is None}
        for (source, index), page in selected.items():
            if index is not None:
                quote = numbered_excerpt_fields(page) if field == "numbered_excerpt" else {field: page}
                ranges[source].append({"range": index, **quote})
    return singles["numbered_read"], singles["numbered_excerpt"], {
        source: sorted(items, key=lambda item: item["range"]) for source, items in ranges.items()
    }


def numbered_evidence_metrics(rows):
    """Count only numbered page fields, including selected ranges within each batch."""
    fields = ("numbered_read", "numbered_excerpt")
    counts = {
        field: sum(field in row for row in rows)
        + sum(field in item for row in rows for item in row.get("numbered_ranges", ()))
        for field in fields
    }
    retained = sum(len(row.get("retained_numbered_ranges", ()))
                   + sum(len(item.get("retained_numbered_ranges", ())) for item in row.get("numbered_ranges", ()))
                   for row in rows)
    size = sum(
        len(json_line({field: row[field]}).encode()) for row in rows
        for field in (*fields, "numbered_ranges") if field in row
    )
    size += sum(len(json_line({field: row[field] for field in ("read_again", "next_read", "retained_numbered_ranges")
                               if field in row}).encode()) for row in rows if "retained_numbered_ranges" in row)
    return counts["numbered_read"], counts["numbered_excerpt"] + retained, size
