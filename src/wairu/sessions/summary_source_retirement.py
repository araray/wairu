"""Refresh cited evidence in a reviewed model handoff without rewriting it."""

import json
from collections import Counter
from dataclasses import replace

from wairu.sessions.conversation_index import conversation_positions
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.required_edits import approved_native_images
from wairu.sessions.search_source_retirement import native_workspace_search, search_retirements
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest
from wairu.sessions.swarm_source_retirement import (
    latest_native_revisions,
    native_numbered_feedback,
    retire_native_read_payload,
    valid_source_retirement,
    whole_file_retirements,
)


def _history(db, turn):
    positions, scope = conversation_positions(db, turn.workspace, turn.parent)
    return f"""
        WITH conversation AS ({positions}), history AS (
            SELECT p.position, p.stream, p.seq, e.kind, e.command, e.body
            FROM conversation p JOIN events e ON e.stream=p.stream AND e.seq=p.seq
            JOIN events opening ON opening.stream=p.stream AND opening.seq=1
            WHERE p.position <= (SELECT position FROM conversation WHERE stream=? AND seq=?)
              AND json_extract(opening.body,'$.llmcore_session_id')=?
        )
    """, (*scope, turn.id, turn.tail, turn.opened["llmcore_session_id"])


_EDIT_ROWS = """
    SELECT r.position, r.body, a.body AS approval, f.body AS effect
    FROM history r JOIN events a ON a.stream=r.stream AND a.kind='approval.decided'
      AND a.command='approval.decided' || substr(r.command, length('tool.result')+1)
    JOIN events f ON f.stream=r.stream AND f.kind='effect.started'
      AND f.command='effect.started' || substr(r.command, length('tool.result')+1)
    WHERE r.kind='tool.result' AND a.seq<f.seq AND f.seq<r.seq
"""


def _edit_images(rows):
    return ((image, row["position"], size) for row in rows for image, size in approved_native_images(
        *(json.loads(row[key]) for key in ("body", "approval", "effect")),
    ))


def _summary_sources(db, turn, covered, cited, history, scope):
    from llmcore.context.messages import tool_exchange_spans

    from wairu.sessions.coding_receipts import CodingReceipts

    exchanges = {}
    for start, end in tool_exchange_spans(covered):
        request, *replies = covered[start:end]
        if sources := [item for item in replies if item.id in cited and item.role == "tool"]:
            exchanges[request.id] = [request, *sources]
    if not exchanges:
        return
    producers = db.execute(history + """
        SELECT stream, json_extract(body,'$.request_id') AS request_id FROM history
        WHERE kind='attempt.settled' AND request_id IN (SELECT value FROM json_each(?))
    """, (*scope, json_line(list(exchanges)))).fetchall()
    counts = Counter(row["request_id"] for row in producers)
    grouped = {}
    for row in producers:
        if counts[row["request_id"]] == 1:
            grouped.setdefault(row["stream"], []).extend(exchanges[row["request_id"]])
    positions_by_turn = {}
    for row in db.execute(history + """
        SELECT stream,seq,position FROM history WHERE kind='tool.result'
          AND stream IN (SELECT value FROM json_each(?))
    """, (*scope, json_line(list(grouped)))):
        positions_by_turn.setdefault(row["stream"], {})[row["seq"]] = row["position"]
    for stream, messages in grouped.items():
        if positions := positions_by_turn.get(stream):
            origin = CodingReceipts(turn.journal, turn.workspace, stream, parent=turn.parent)
            origin.load_in(db, through=max(positions))
            yield origin, messages, positions


def _retired_observations(db, turn, covered, cited):
    history, scope = _history(db, turn)
    current = latest_native_revisions(_edit_images(db.execute(history + _EDIT_ROWS + " ORDER BY r.position", scope)))
    retired = {}
    if not current:
        return retired
    for origin, messages, positions in _summary_sources(db, turn, covered, cited, history, scope):
        if turn.opened.get("whole_file_source_history") is True:
            for source, (marker, observed, edit) in whole_file_retirements(origin, messages, current, positions=positions).items():
                retired[source] = (observed, [edit], marker.get("read_current"))
        if turn.opened.get("search_source_history") is True:
            for source, (_, payload, observed, edits) in search_retirements(origin, messages, current, positions=positions).items():
                cursor = next((row["read_current"] for row in payload["results"]
                               if isinstance(row, dict) and "read_current" in row), None)
                retired[source] = (observed, edits, cursor)
        for message, tool, sequence in native_numbered_feedback(origin, messages):
            if (observed := positions.get(sequence)) is None:
                continue
            later = {path: edit for path, edit in current.items() if edit[1] > observed}
            payload, edits = retire_native_read_payload(tool, json.loads(message.content), later, live_cursor=True)
            if edits:
                pages = payload["results"] if tool == "read_file_ranges" else [payload]
                cursor = next((page["read_current"] for page in pages if isinstance(page, dict) and "read_current" in page), None)
                retired[message.id] = (observed, edits, cursor)
    return retired


def project_advisory_entries(handoff, entries, covered, retired):
    """Replace the entire advisory claim when one of its cited occurrences changed."""
    if not retired:
        return handoff, None
    sources = {message.id: message.content for message in covered if message.id in retired}
    rendered = [json_line(entry, sort_keys=True) for entry in entries]
    lines = handoff.text.split("\n")
    start = next((i for i in range(len(lines) - len(rendered) + 1) if lines[i:i + len(rendered)] == rendered), None)
    if start is None:
        raise ValueError("The admitted model handoff does not contain its published entries")
    reads, edits, count = set(), set(), 0
    for index, entry in enumerate(entries, start):
        affected = [retired[citation["source"]] for citation in entry["citations"]
                    if citation["source"] in sources and citation["quote"] in sources[citation["source"]]]
        if not affected:
            continue
        marker = {"kind": entry["kind"], "superseded_source": True}
        if cursor := next((cursor for _, _, cursor in affected if cursor), None):
            hinted = {**marker, "read_current": cursor}
            if len(json_line(hinted).encode()) <= len(lines[index].encode()):
                marker = hinted
        lines[index] = json_line(marker)
        reads.update(observed for observed, _, _ in affected)
        edits.update(edit for _, superseded, _ in affected for edit in superseded)
        count += 1
    if not count:
        return handoff, None
    text = "\n".join(lines)
    return replace(handoff, text=text), {
        "base_sha256": handoff_projection_digest(handoff, handoff.text),
        "projection_sha256": handoff_projection_digest(handoff, text),
        "read_positions": sorted(reads), "edit_positions": sorted(edits), "entries": count,
    }


def refresh_attached_summary(turn, session, handoff):
    from llmcore.context.history_handoff import resolve_history_handoff

    from wairu.sessions.coding_handoff import _handoff, admitted_handoff_body

    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        published = admitted_handoff_body(db, turn, session.id)
        summary = published.get("summary", {})
        if summary.get("projection") != "model" or _handoff(published) != handoff:
            return handoff, None
        interval = resolve_history_handoff(session, handoff)
        covered = session.messages[interval.start:interval.end]
        entries = summary["entries"]
        cited = {citation["source"] for entry in entries for citation in entry["citations"]}
        retired = _retired_observations(db, turn, covered, cited)
    return project_advisory_entries(handoff, entries, covered, retired)


def valid_summary_retirement(proof):
    if not isinstance(proof, dict) or proof.keys() != {
        "base_sha256", "projection_sha256", "read_positions", "edit_positions", "entries",
    }:
        return False
    reads, edits = proof["read_positions"], proof["edit_positions"]
    return (
        isinstance(reads, list) and 0 < len(reads) <= 72
        and all(type(position) is int and position > 0 for position in reads) and reads == sorted(set(reads))
        and type(proof["entries"]) is int and 0 < proof["entries"] <= 24
        and isinstance(edits, list) and all(type(position) is int and position > 0 for position in edits)
        and valid_source_retirement({"base_sha256": proof["base_sha256"], "projection_sha256": proof["projection_sha256"],
                                     "edit_results": edits, "pages": 65_536}, set(edits))
        and max(reads) < max(edits)
    )


def verify_summary_receipts(db, turn, proof):
    """Reject evidence outside the admitted conversation or from a future receipt."""
    from wairu.sessions.coding_handoff import _handoff, admitted_handoff_body

    if not valid_summary_retirement(proof):
        raise ValueError("Invalid summary source retirement receipt")
    body = admitted_handoff_body(db, turn, turn.opened["llmcore_session_id"])
    summary = body.get("summary", {})
    if (summary.get("projection") != "model" or proof["entries"] > len(summary["entries"])
            or proof["base_sha256"] != handoff_projection_digest(_handoff(body), body["text"])):
        raise ValueError("Summary source retirement refers to another handoff")
    history, scope = _history(db, turn)
    selected = db.execute(history + """
        SELECT position, body FROM history WHERE kind='tool.result'
          AND position IN (SELECT value FROM json_each(?))
    """, (*scope, json_line(proof["read_positions"])))
    reads = set()
    for row in selected:
        saved = json.loads(row["body"])
        result = saved["result"]
        if (saved.get("executed") is True and result.get("success") is True and (
            native_workspace_search(saved) or result.get("local_text_read") is True
            or result.get("file_page") is True or result.get("compact_range_feedback") is True
        )):
            reads.add(row["position"])
    edits = db.execute(history + _EDIT_ROWS + " AND r.position IN (SELECT value FROM json_each(?))",
                       (*scope, json_line(proof["edit_positions"])))
    if reads != set(proof["read_positions"]) or {position for _, position, _ in _edit_images(edits)} != set(proof["edit_positions"]):
        raise ValueError("Summary source retirement is missing its conversation receipts")
