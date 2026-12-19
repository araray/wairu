"""Source ranges in the exact handoff retained at a worker's adapter entry."""

from __future__ import annotations

import json
import re

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.sessions.coding_handoff import _event, _handoff
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_text_reads import SAVED_TEXT_READ_TOOL, _saved_feedback
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest, project_feedback_pages, valid_feedback_reuse
from wairu.sessions.swarm_source_retirement import recorded_source_revisions, retire_handoff_sources, valid_source_retirement
from wairu.sessions.trace_ancestry import projection_digest
from wairu.sessions.trace_worker_inputs import MAX_HISTORY, numbered_source_span, source_span
from wairu.sessions.worktree_read_context import native_numbered_pages

_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_READS = {"read_file_lines", "read_file_ranges", "read_review_file"}


def _object(text):
    try:
        value = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _numbered_rows(rows, first):
    return (
        type(first) is int and first > 0 and isinstance(rows, list) and bool(rows)
        and all(isinstance(row, str) and row.startswith(f"{n}|") for n, row in enumerate(rows, first))
    )


def _excerpt_span(excerpt, root, *, required=False):
    if not isinstance(excerpt, dict):
        return None
    path, revision, rows = (excerpt.get(field) for field in ("path", "revision", "lines"))
    if not isinstance(path, str) or not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        return None
    if required:
        start, end = excerpt.get("start"), excerpt.get("end")
        if any(not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int or value < 0 for value in pair)
               for pair in (start, end)):
            return None
        first, column = start
        path = root / path
        cursor = {"offset": end[0], "column_offset": end[1]}
    else:
        first, column = excerpt.get("offset"), excerpt.get("column_offset")
        if type(column) is not int or column < 0:
            return None
        cursor = excerpt.get("next_read")
    if not _numbered_rows(rows, first):
        return None
    last = first + len(rows) - 1
    if not required:
        read = excerpt.get("read_again")
        if (
            not isinstance(read, dict) or read.get("path") != path or read.get("expected_revision") != revision
            or type(start := read.get("offset")) is not int or type(count := read.get("limit")) is not int
            or not 1 <= start <= first <= last < start + count
        ):
            return None
        if cursor is None and count == 1:
            # Legacy excerpts can omit a cursor for a clipped first row.
            return None
    if cursor is not None:
        if not isinstance(cursor, dict):
            return None
        positions = (cursor.get("offset"), cursor.get("column_offset"))
        if any(type(value) is not int for value in positions):
            return None
        if positions[0] == last and positions[1] > 0:
            last -= 1
        elif required and positions != (last + 1, 0):
            return None
    return source_span(path, root, revision, first + bool(column), last)


def _retained_spans(quote, root):
    ranges, read = quote.get("retained_numbered_ranges"), quote.get("read_again")
    if not isinstance(ranges, list) or not isinstance(read, dict):
        return []
    path, revision = read.get("path"), read.get("expected_revision")
    offset, limit = read.get("offset"), read.get("limit")
    if (
        not isinstance(path, str) or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
        or type(offset) is not int or type(limit) is not int or not 0 < offset < 2**53 or not 0 < limit < 2**53
    ):
        return []
    spans, next_line = [], offset
    for selected in ranges:
        if not isinstance(selected, dict):
            return []
        first, rows = selected.get("offset"), selected.get("lines")
        if not _numbered_rows(rows, first) or first < next_line or first + len(rows) > offset + limit:
            return []
        next_line = first + len(rows)
        if span := source_span(path, root, revision, first, next_line - 1):
            spans.append(span)
    return spans


def _read_ranges(quote, tool, root):
    full = quote.get("numbered_read")
    if full is not None:
        yield numbered_source_span(full, root)
    if "numbered_excerpt" in quote:
        yield _excerpt_span(quote["numbered_excerpt"], root)
    yield from _retained_spans(quote, root)
    for item in quote.get("required_read_excerpts", ()):
        yield _excerpt_span(item, root, required=True)
    for item in quote.get("numbered_ranges", ()):
        if "numbered_read" in item:
            yield numbered_source_span(item["numbered_read"], root)
        if "numbered_excerpt" in item:
            yield _excerpt_span(item["numbered_excerpt"], root)
        yield from _retained_spans(item, root)
    if tool == "read_file_lines" and isinstance(quote.get("text"), str):
        yield numbered_source_span(_object(quote["text"]), root)
    if tool == "read_file_ranges" and isinstance(quote.get("text"), str):
        for item in _object(quote["text"]).get("results", ()):
            yield numbered_source_span(item, root)


def saved_numbered_quote_sources(turn, root):
    """Index replay-verified numbered pages by their native assistant and call IDs."""
    if not turn.saved_text_pages:
        return {}
    results = {sequence: turn.results[key] for key, sequence in turn.result_sequences.items()}
    sources = {}
    for key, page in turn.saved_text_pages.items():
        if "first_line" not in page:
            continue
        batch_index = page.get("batch_index")
        original = results.get(page["source_result_sequence"], {})
        native = dict(native_numbered_pages(original)).get(batch_index)
        if native is None or (complete := complete_numbered_rows(native)) is None:
            continue
        first, rows = complete
        span = source_span(native["path"], root, native["revision"], max(first, page["first_line"]),
                           min(first + len(rows) - 1, page["last_line"]))
        if span is None:
            continue
        result = turn.results[key]
        execution = result["result"]
        call_id = execution["call_id"]
        proposal = turn.steps[result["step"]]
        [call] = [call for call in proposal["calls"] if call["id"] == call_id]
        locator = next((field for field in ("line", "match") if call["arguments"].get(field) is not None), "batch_start")
        span["saved_text"] = {"receipt": page["result_sequence"], "source_receipt": page["source_result_sequence"],
                              "locator": locator, **({"batch_index": batch_index} if batch_index is not None else {})}
        sources[proposal["request_id"], call_id] = (execution, span)
    return sources


def handoff_source_ranges(body, root, *, saved_quotes=None):
    """Read source rows from literal tool occurrences, omitting cursors and aliases."""
    admitted = set(body["source_ids"])
    assistant, calls, spans = None, {}, []
    for line in body["text"].split("\n"):
        if not line.startswith("{"):
            continue
        quote = _object(line)
        if quote.get("source") not in admitted:
            continue
        if quote.get("role") == "assistant":
            assistant = quote["source"]
            calls = {call["id"]: call["name"] for call in quote.get("calls", ())}
        elif quote.get("role", "tool") == "tool" and (call_id := quote.get("result_for")) in calls:
            tool = calls.pop(call_id)
            if tool in _READS:
                spans.extend(span for span in _read_ranges(quote, tool, root) if span)
            elif tool == SAVED_TEXT_READ_TOOL and saved_quotes and (saved := saved_quotes.get((assistant, call_id))):
                execution, span = saved
                if quote.get("text") == _saved_feedback(execution):
                    spans.append(span)
        else:
            calls.clear()
    return spans


def _saved_projection(db, worker, cut, receipts):
    if cut["scope"] == "handoff":
        _, body = _event(db, worker.workspace, worker.parent, worker.session, sequence=cut["sequence"])
        return body if body and body["source_turn"] == cut["source_turn"] else None
    kind, body = receipts.get(cut["sequence"], (None, {}))
    if kind == WORKER_COMPACTION_EVENT and cut["scope"] == "local":
        return body
    if kind == "context.retry.prepared":
        return body.get("handoff")
    return None


def _request_projection(db, turn_id, body, start, ancestry):
    reuse = start.get("handoff_feedback_reuse")
    retired = start.get("handoff_source_retirement")
    prepared_digest = ancestry.get("request_projection_sha256")
    if reuse is None and retired is None and prepared_digest is None:
        return body
    handoff = _handoff(body)
    if retired is not None:
        current = recorded_source_revisions(db, turn_id, start["step"])
        if not valid_source_retirement(retired, {sequence for _, sequence in current.values()}):
            return None
        handoff, check = retire_handoff_sources(handoff, current)
        if check != retired:
            return None
    if reuse is not None:
        if not isinstance(reuse, dict) or not valid_feedback_reuse(reuse, reuse.get("feedback") or ()):
            return None
        rows = db.execute(
            """SELECT e.seq,e.body FROM events e JOIN json_each(?) j ON e.seq=j.value
               WHERE e.stream=? AND e.kind='tool.result' ORDER BY j.key""",
            (json.dumps(reuse["feedback"]), turn_id),
        ).fetchall()
        results = [(row["seq"], json.loads(row["body"])) for row in rows]
        if len(results) != len(reuse["feedback"]) or any(result["step"] != start["step"] - 1 for _, result in results):
            return None
        handoff, check = project_feedback_pages(handoff, results, version=reuse["version"])
        if check != reuse:
            return None
    return {**body, "text": handoff.text} if handoff_projection_digest(handoff, handoff.text) == prepared_digest else None


def prepared_handoff_sources(db, worker, root, receipts, ancestry, provider, cache, *, turn_id=None, start=None,
                             saved_quotes=None):
    """Join the private projection identity and the matching saved cut."""
    if not ancestry or not (cuts := ancestry["cuts"]):
        return None
    cut = cuts[0]
    cursor = {"scope": cut["scope"], "sequence": cut["sequence"]}
    if provider is None:
        return {"status": "adapter_evidence_unavailable", **cursor}
    if provider["identity"] != ancestry["identity"] or provider["end"] - provider["start"] != cut["covered_messages"]:
        return {"status": "projection_mismatch", **cursor}
    observed = {**cursor, "position": provider["position"]}
    if cut["projection"] != "literal" or not (digest := ancestry.get("projection_sha256")):
        return {"status": "source_evidence_unavailable", **observed}
    start = start or {}
    reuse = start.get("handoff_feedback_reuse")
    retired = start.get("handoff_source_retirement")
    key = (cut["scope"], cut["sequence"], digest, ancestry.get("request_projection_sha256"),
           contract_digest({"reuse": reuse, "retired": retired}) if reuse is not None or retired is not None else None,
           start.get("step") if reuse or retired else None)
    if key not in cache:
        try:
            body = _saved_projection(db, worker, cut, receipts)
            if body and projection_digest(body) == digest and len(body["source_ids"]) == cut["covered_messages"]:
                body = _request_projection(db, turn_id, body, start, ancestry)
            else:
                body = None
            quotes = None
            if saved_quotes and cut["scope"] in ("local", "turn") and cut.get("source_turn", turn_id) == turn_id:
                quotes = {key: row for key, row in saved_quotes.items() if row[1]["saved_text"]["receipt"] < cut["sequence"]}
            cache[key] = handoff_source_ranges(body, root, saved_quotes=quotes) if body is not None else None
        except (KeyError, TypeError, ValueError):
            cache[key] = None
    spans = cache[key]
    if spans is None:
        return {"status": "receipt_unavailable", **observed}
    return {"status": "verified", **observed, "source_ranges": spans[:MAX_HISTORY],
            "omitted_ranges": max(0, len(spans) - MAX_HISTORY)}
