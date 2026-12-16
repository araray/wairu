"""Keep superseded native file evidence out of a recorded worker's request."""

import json
import re
from dataclasses import replace
from pathlib import Path

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.required_edits import approved_native_images, native_edit_images
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest

_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_SOURCE_FIELDS = {"numbered_read", "numbered_excerpt", "numbered_read_from", "retained_numbered_ranges",
                  "read_again", "next_read", "row_head", "row_tail", "text"}


def latest_native_revisions(images):
    return {Path(image["path"]): (image["after"], sequence) for image, sequence, _ in images
            if image["before"] != image["after"]}


def worker_source_revisions(turn, step):
    return latest_native_revisions(native_edit_images(turn, through_step=step - 1))


def retire_worker_handoff_sources(handoff, turn, step):
    return retire_handoff_sources(handoff, worker_source_revisions(turn, step))


def _object(text):
    try:
        value = json.loads(text)
    except (RecursionError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _superseding_result(page, current):
    if not isinstance(page, dict):
        return None
    path, revision = page.get("path"), page.get("revision", page.get("expected_revision"))
    if isinstance(path, str) and isinstance(revision, str) and _REVISION.fullmatch(revision):
        if (latest := current.get(Path(path))) and latest[0] != revision:
            return latest[1]
    return None


def _retire_quote(quote, current, raw=None):
    for field in ("numbered_read", "numbered_excerpt", "read_again"):
        if sequence := _superseding_result(quote.get(field), current):
            break
    else:
        sequence = _superseding_result(raw, current)
    if sequence is None:
        return quote, None
    return {key: value for key, value in quote.items() if key not in _SOURCE_FIELDS} | {
        "source_revision_superseded": True,
    }, sequence


def _retire_batch(quote, current):
    if isinstance(ranges := quote.get("numbered_ranges"), list):
        replaced = [_retire_quote(item, current) if isinstance(item, dict) else (item, None) for item in ranges]
        return {**quote, "numbered_ranges": [item for item, _ in replaced]}, [seq for _, seq in replaced if seq]
    raw = _object(quote.get("text"))
    payload, retired = retire_native_read_payload("read_file_ranges", raw, current)
    return ({**quote, "text": json_line(payload)}, retired) if retired else (quote, [])


def retire_native_read_payload(tool, payload, current):
    if tool == "read_file_lines" and (sequence := _superseding_result(payload, current)):
        return {"source_revision_superseded": True}, [sequence]
    if tool == "read_file_ranges" and isinstance(pages := payload.get("results"), list):
        results = [_superseding_result(page, current) for page in pages]
        if any(results):
            pages = [{"source_revision_superseded": True} if sequence else page
                     for page, sequence in zip(pages, results, strict=True)]
            return {**payload, "results": pages}, [seq for seq in results if seq]
    return payload, []


def _retire_source_text(text, current, sources=None):
    lines = text.split("\n")
    calls, edits, pages = {}, set(), 0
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
        if name == "read_file_lines":
            edited, sequence = _retire_quote(quote, current, _object(quote.get("text")))
            retired = [sequence] if sequence else []
        elif name == "read_file_ranges":
            edited, retired = _retire_batch(quote, current)
        else:
            continue
        if retired:
            lines[position] = json_line(edited)
            edits.update(retired)
            pages += len(retired)
    return ("\n".join(lines) if edits else text), edits, pages


def retire_archived_source_text(text, current):
    """Refresh a host-built literal archive whose tool occurrences are already bound."""
    return _retire_source_text(text, current)[0] if current else text


def retire_handoff_sources(handoff, current):
    """Replace stale per-file quotes while preserving the original occurrence and call IDs."""
    if handoff is None or not current:
        return handoff, None
    text, edits, pages = _retire_source_text(handoff.text, current, set(handoff.source_message_ids))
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
