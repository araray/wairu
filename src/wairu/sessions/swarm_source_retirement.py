"""Keep superseded native file evidence out of a recorded model request."""

import json
import re
from dataclasses import replace
from inspect import signature
from pathlib import Path

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.required_edits import approved_native_images, native_edit_images
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest

_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_SOURCE_FIELDS = {"numbered_read", "numbered_excerpt", "numbered_read_from", "retained_numbered_ranges",
                  "read_again", "next_read", "row_head", "row_tail", "text"}
_ARCHIVE_SOURCE_FIELDS = _SOURCE_FIELDS | {"read_current", "source_state", "source_revision_superseded", "path"}


def latest_native_revisions(images):
    return {Path(image["path"]): (image["after"], sequence) for image, sequence, _ in images
            if image["before"] != image["after"]}


def coding_source_revisions(turn, step):
    return latest_native_revisions(native_edit_images(turn, through_step=step - 1))


def retire_recorded_handoff_sources(handoff, turn, step, *, current=None, whole_files=None, searches=None):
    if current is None:
        current = coding_source_revisions(turn, step)
    return retire_handoff_sources(handoff, current, live_cursor=turn.category == "coding",
                                  whole_files=whole_files, searches=searches)


def recent_source_retirement_enabled(settings, client=None):
    value = (settings or {}).get("retire_recent_sources", True)
    if type(value) is not bool:
        raise ValueError("wairu.compaction.retire_recent_sources must be a boolean")
    if client is None:
        from llmcore.api import LLMCore

        client = LLMCore
    try:
        return value and "tool_result_projections" in signature(client.chat).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def source_history_options(settings, recent, rolling, client=None):
    live_grep = (settings or {}).get("recent_live_grep", True)
    if type(live_grep) is not bool:
        raise ValueError("wairu.compaction.recent_live_grep must be a boolean")
    enabled = recent or (rolling or {}).get("retire_stale_sources") is True
    options = {}
    for setting, field in (("retire_whole_file_sources", "whole_file_source_history"),
                           ("retire_search_sources", "search_source_history")):
        value = (settings or {}).get(setting, True)
        if type(value) is not bool:
            raise ValueError(f"wairu.compaction.{setting} must be a boolean")
        if enabled and value:
            options[field] = True
    if recent or options.get("search_source_history"):
        if client is None:
            from llmcore.api import LLMCore

            client = LLMCore
        try:
            supported = "required_staged_tool_result_projections" in signature(client.chat).parameters
        except (AttributeError, TypeError, ValueError):
            supported = False
        if supported and options.get("search_source_history"):
            options["staged_search_source_history"] = True
        if supported and recent:
            from wairu.sessions.summary_live_sources import live_limits

            if limits := live_limits(settings, scope="recent"):
                options["recent_live_source_limits"] = limits
                if live_grep:
                    options["live_grep_source_history"] = True
                if options.get("staged_search_source_history") is True:
                    options["live_search_source_history"] = True
                if (rolling or {}).get("retire_stale_sources") is True:
                    options["live_rolling_source_history"] = True
    return options


def whole_file_retirements(turn, messages, current, *, positions=None):
    """Bind superseded plain text to its canonical native read and later edit."""
    root, retired = Path(turn.workspace), {}
    for message, source, read_at in native_whole_file_feedback(turn, messages):
        if positions is not None and (read_at := positions.get(read_at)) is None:
            continue
        if replacement := retire_whole_file_source(root / source["path"], source["revision"], read_at, current):
            marker, edit_at = replacement
            retired[message.id] = (marker, read_at, edit_at)
    return retired


def native_whole_file_feedback(turn, messages):
    from wairu.sessions.saved_text_reads import covered_tool_results, matches_saved_file_feedback

    for message, _, step, call in covered_tool_results(turn, messages, "read_file"):
        key = turn.call_key(step, call["id"])
        execution = turn.results.get(key, {}).get("result", {})
        if execution.get("local_text_read") is not True or not (source := execution.get("local_text_observation")):
            continue
        if matches_saved_file_feedback(turn, step, call["id"], execution, message.content):
            yield message, source, turn.result_sequences[key]


def retire_whole_file_source(path, revision, read_at, current):
    edit = current.get(path)
    if edit and edit[1] > read_at and edit[0] != revision:
        return _retired_page({"path": str(path)}, current, True), edit[1]
    return None


def recent_source_projections(turn, messages, options, current, *, whole_files=None, searches=None):
    """Replace only native reads matched to an executed result from this turn."""
    from llmcore.context import ToolResultProjection, history_handoff_digest

    excluded = {message.id for message in options.get("extra_messages") or ()}
    for key in ("history_handoff", "active_history_handoff"):
        if handoff := options.get(key):
            excluded.update(handoff.source_message_ids)
    excluded.update(options.get("required_tool_result_ids") or ())
    projections, reads, edits = [], set(), set()
    pages = 0
    for message, tool, read_at in native_numbered_feedback(turn, messages):
        if message.id in excluded:
            continue
        later_edits = {path: edit for path, edit in current.items() if edit[1] > read_at}
        payload, retired = retire_native_read_payload(tool, _object(message.content), later_edits, live_cursor=True)
        if retired:
            projections.append(ToolResultProjection(
                message.id, history_handoff_digest((message,)), json_line(payload),
            ))
            reads.add(read_at)
            edits.update(retired)
            pages += len(retired)
    if whole_files:
        for message in messages:
            if message.id in excluded or not (plain := whole_files.get(message.id)):
                continue
            payload, read_at, edit_at = plain
            projections.append(ToolResultProjection(
                message.id, history_handoff_digest((message,)), json_line(payload),
            ))
            reads.add(read_at)
            edits.add(edit_at)
            pages += 1
    if searches:
        for message in messages:
            if message.id in excluded or not (search := searches.get(message.id)):
                continue
            _, payload, read_at, superseded = search
            projections.append(ToolResultProjection(message.id, history_handoff_digest((message,)), json_line(payload)))
            reads.add(read_at)
            edits.update(superseded)
            pages += len(superseded)
    proof = {"read_results": sorted(reads), "edit_results": sorted(edits), "pages": pages} if projections else None
    return tuple(projections), proof


def native_numbered_feedback(turn, messages):
    from wairu.sessions.saved_text_reads import _matches_compacted_page, _saved_feedback, covered_tool_results

    for message, _, step, call in covered_tool_results(turn, messages, "read_file_lines", "read_file_ranges"):
        key = turn.call_key(step, call["id"])
        saved = turn.results.get(key, {})
        execution = saved.get("result", {})
        tool = call["name"]
        marker = "file_page" if tool == "read_file_lines" else "compact_range_feedback"
        if (saved.get("executed") is True and execution.get("success") is True
                and execution.get("tool_name") == tool and execution.get(marker) is True
                and (message.content == _saved_feedback(execution) or _matches_compacted_page(
                    turn, step + 1, call["id"], execution, message.content,
                ))):
            yield message, tool, turn.result_sequences[key]


def _object(text):
    try:
        value = json.loads(text)
    except (RecursionError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _source_coordinate(page, *, refresh_cursors=False):
    if not isinstance(page, dict):
        return None, None
    if refresh_cursors and isinstance(cursor := page.get("read_current"), dict):
        page = cursor
    path, revision = page.get("path"), page.get("revision", page.get("expected_revision"))
    if isinstance(path, str):
        if isinstance(revision, str) and _REVISION.fullmatch(revision):
            return path, revision
        if refresh_cursors and page.get("source_state") in ("missing", "unavailable"):
            return path, page["source_state"]
    return None, None


def _superseding_result(page, current, *, refresh_cursors=False):
    path, revision = _source_coordinate(page, refresh_cursors=refresh_cursors)
    if path is not None and (latest := current.get(Path(path))) and latest[0] != revision:
        return latest[1]
    return None


def _retired_page(page, current, live_cursor, *, refresh_cursors=False):
    marker = {"source_revision_superseded": True}
    if live_cursor:
        path = _source_coordinate(page, refresh_cursors=True)[0] if refresh_cursors else page["path"]
        revision, _ = current[Path(path)]
        if isinstance(revision, str) and _REVISION.fullmatch(revision):
            marker["read_current"] = {"path": path, "expected_revision": revision}
        elif revision == "missing":
            marker.update(path=path, source_state="missing")
        elif revision == "unavailable":
            return {"path": path, "source_state": "unavailable"}
    return marker


def _numbered_quote_pages(quote, raw):
    return (quote.get("numbered_read"), quote.get("numbered_excerpt"), quote.get("read_again"), raw, quote)


def _retire_quote(quote, current, raw=None, *, live_cursor=False, refresh_cursors=False):
    pages = _numbered_quote_pages(quote, raw)
    for page in pages if refresh_cursors else pages[:-1]:
        if sequence := _superseding_result(page, current, refresh_cursors=refresh_cursors):
            break
    else:
        return quote, None
    fields = _ARCHIVE_SOURCE_FIELDS if refresh_cursors else _SOURCE_FIELDS
    retained = {key: value for key, value in quote.items() if key not in fields}
    return retained | _retired_page(page, current, live_cursor, refresh_cursors=refresh_cursors), sequence


def _retire_batch(quote, current, *, live_cursor=False, refresh_cursors=False):
    fields = ("numbered_ranges", "read_ranges_again") if refresh_cursors else ("numbered_ranges",)
    projected, retired = {}, []
    for field in fields:
        if isinstance(ranges := quote.get(field), list):
            replaced = [_retire_quote(item, current, live_cursor=live_cursor, refresh_cursors=refresh_cursors)
                        if isinstance(item, dict) else (item, None) for item in ranges]
            projected[field] = [item for item, _ in replaced]
            retired.extend(seq for _, seq in replaced if seq)
    if projected:
        return {**quote, **projected}, retired
    raw = _object(quote.get("text"))
    payload, retired = retire_native_read_payload("read_file_ranges", raw, current, live_cursor=live_cursor,
                                                  refresh_cursors=refresh_cursors)
    return ({**quote, "text": json_line(payload)}, retired) if retired else (quote, [])


def retire_native_read_payload(tool, payload, current, *, live_cursor=False, refresh_cursors=False):
    if tool == "read_file_lines" and (sequence := _superseding_result(payload, current, refresh_cursors=refresh_cursors)):
        return _retired_page(payload, current, live_cursor, refresh_cursors=refresh_cursors), [sequence]
    if tool == "read_file_ranges" and isinstance(pages := payload.get("results"), list):
        results = [_superseding_result(page, current, refresh_cursors=refresh_cursors) for page in pages]
        if any(results):
            pages = [_retired_page(page, current, live_cursor, refresh_cursors=refresh_cursors) if sequence else page
                     for page, sequence in zip(pages, results, strict=True)]
            return {**payload, "results": pages}, [seq for seq in results if seq]
    return payload, []


def _archive_tool_quotes(lines, sources):
    calls = {}
    for position, line in enumerate(lines):
        if not line.startswith("{"):
            continue
        quote = _object(line)
        if not isinstance(source := quote.get("source"), str) or (sources is not None and source not in sources):
            continue
        if quote.get("role") == "assistant":
            proposals = quote.get("calls")
            calls = {call["id"]: call.get("name") for call in proposals if isinstance(call, dict)
                     and isinstance(call.get("id"), str)} if isinstance(proposals, list) else {}
            continue
        if quote.get("role", "tool") != "tool":
            calls = {}
            continue
        result_for = quote.get("result_for")
        name = calls.pop(result_for, None) if isinstance(result_for, str) else None
        if name is not None:
            yield position, name, source, quote


def archived_numbered_source_paths(text):
    """Locate path observations in numbered output paired to a native archive call."""
    for _, tool, _, quote in _archive_tool_quotes(text.split("\n"), None):
        raw = _object(quote.get("text"))
        if tool == "read_file_lines":
            pages = _numbered_quote_pages(quote, raw)
        elif tool == "read_file_ranges":
            pages = [page for name in ("numbered_ranges", "read_ranges_again") if isinstance(items := quote.get(name), list)
                     for item in items if isinstance(item, dict) for page in _numbered_quote_pages(item, None)]
            if isinstance(items := raw.get("results"), list):
                pages.extend(items)
        else:
            continue
        for page in pages:
            path, _ = _source_coordinate(page, refresh_cursors=True)
            if path is not None:
                yield tool, Path(path)


def _retire_source_text(text, current, sources=None, *, live_cursor=False, whole_files=None, searches=None,
                        refresh_cursors=False):
    lines = text.split("\n")
    edits, pages = set(), 0
    for position, name, source, quote in _archive_tool_quotes(lines, sources):
        if name == "read_file_lines":
            edited, sequence = _retire_quote(quote, current, _object(quote.get("text")), live_cursor=live_cursor,
                                             refresh_cursors=refresh_cursors)
            retired = [sequence] if sequence else []
        elif name == "read_file_ranges":
            edited, retired = _retire_batch(quote, current, live_cursor=live_cursor, refresh_cursors=refresh_cursors)
        elif name == "read_file" and whole_files and (plain := whole_files.get(source)):
            replacement, _, edit_at = plain
            content_fields = {"text", "head", "tail", "omitted_chars", "same_text_as"}
            edited = {key: value for key, value in quote.items() if key not in content_fields} | replacement
            retired = [edit_at]
        elif name == "search_code" and searches and (search := searches.get(source)):
            original, payload, _, retired = search
            content_fields = {"text", "head", "tail", "omitted_chars", "same_text_as", "saved_text"}
            envelope = {key: value for key, value in quote.items() if key not in content_fields}
            edited = {**envelope, "search_evidence_superseded": True, "repeat_search": True}
            if quote.get("text") == original:
                full = {**envelope, "text": json_line(payload)}
                if len(json_line(full).encode()) <= len(lines[position].encode()):
                    edited = full
        else:
            continue
        if retired:
            lines[position] = json_line(edited)
            edits.update(retired)
            pages += len(retired)
    return ("\n".join(lines) if edits else text), edits, pages


def retire_archived_source_text(text, current, *, refresh_cursors=False):
    """Refresh a host-built literal archive whose tool occurrences are already bound."""
    return _retire_source_text(text, current, live_cursor=refresh_cursors, refresh_cursors=refresh_cursors)[0] if current else text


def retire_handoff_sources(handoff, current, *, live_cursor=False, whole_files=None, searches=None):
    """Replace stale per-file quotes while preserving the original occurrence and call IDs."""
    if handoff is None or not current:
        return handoff, None
    text, edits, pages = _retire_source_text(
        handoff.text, current, set(handoff.source_message_ids), live_cursor=live_cursor, whole_files=whole_files,
        searches=searches,
    )
    if not edits:
        return handoff, None
    return replace(handoff, text=text), {
        "base_sha256": handoff_projection_digest(handoff, handoff.text),
        "projection_sha256": handoff_projection_digest(handoff, text),
        "edit_results": sorted(edits), "pages": pages,
    }


def valid_source_retirement(record, results):
    return (
        isinstance(record, dict) and record.keys() == {"base_sha256", "projection_sha256", "edit_results", "pages"}
        and all(isinstance(record[key], str) and _DIGEST.fullmatch(record[key]) for key in ("base_sha256", "projection_sha256"))
        and record["base_sha256"] != record["projection_sha256"]
        and type(record["pages"]) is int and 0 < record["pages"] <= 65_536
        and isinstance(edits := record["edit_results"], list) and 0 < len(edits) <= record["pages"]
        and all(type(sequence) is int and sequence in results for sequence in edits)
        and edits == sorted(set(edits))
    )


def valid_recent_source_retirement(record, reads, edits):
    return (
        isinstance(record, dict) and record.keys() == {"read_results", "edit_results", "pages"}
        and type(record["pages"]) is int and record["pages"] > 0
        and all(isinstance(items := record[key], list) and 0 < len(items) <= record["pages"]
                and all(type(sequence) is int and sequence in allowed for sequence in items)
                and items == sorted(set(items))
                for key, allowed in (("read_results", reads), ("edit_results", edits)))
    )


def recorded_source_revisions(db, turn_id, step):
    """Recover approved edit images for an observed request's original step."""
    rows = db.execute(
        """SELECT r.seq, r.body AS result, a.body AS approval, f.body AS effect
        FROM events r JOIN events a ON a.stream=r.stream
          AND a.command='approval.decided' || substr(r.command, length('tool.result')+1)
        JOIN events f ON f.stream=r.stream
          AND f.command='effect.started' || substr(r.command, length('tool.result')+1)
        WHERE r.stream=? AND r.kind='tool.result' AND a.kind='approval.decided' AND f.kind='effect.started'
          AND a.seq<f.seq AND f.seq<r.seq AND json_extract(r.body,'$.step')<? ORDER BY r.seq""",
        (turn_id, step),
    )
    return latest_native_revisions(
        (image, row["seq"], size)
        for row in rows
        for image, size in approved_native_images(*(_object(row[key]) for key in ("result", "approval", "effect")))
    )
