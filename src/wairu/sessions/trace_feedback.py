"""Bind prepared native feedback to the receipts of a foreground coding turn."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from wairu.sessions.saved_search_reads import projected_search_refs
from wairu.sessions.saved_text_reads import exact_saved_numbered_feedback, format_saved_text_range
from wairu.sessions.tool_outcomes import compact_search_feedback, feedback_offload_metadata
from wairu.sessions.trace_worker_inputs import MAX_FEEDBACK, _match, _number, format_prepared_source_range, numbered_source_span
from wairu.sessions.worktree_read_context import exact_native_numbered_feedback, native_numbered_pages

_PROJECTIONS = {"feedback.offloaded", "feedback.compacted", "context.retry.prepared"}


@dataclass(frozen=True)
class FeedbackProbe:
    basis: dict
    feedback: tuple = field(repr=False)


def prepared_feedback_probes(feedback, key):
    from llmcore.routing.context_manifest import PreparedFeedbackProbe, prepared_text_identity

    return tuple(PreparedFeedbackProbe(message, request, call, prepared_text_identity(key, content))
                 for message, request, call, content in feedback)


def matched_numbered_feedback(manifest, count, probe):
    selected = probe.basis["selection"]
    try:
        matches = adapter_feedback_matches(manifest, count, len(selected))
    except (AttributeError, TypeError, ValueError):
        return []
    if matches is None:
        return []
    return sorted(row["result_sequence"] for row, match in zip(selected, matches, strict=True)
                  if match["status"] == "matched" and (row.get("exact_native_lines") or row.get("exact_saved_lines")))


def foreground_feedback_probe(receipts, step, options):
    messages = options.get("extra_messages") or ()
    if step < 1 or len(messages) < 2 or messages[0].role != "assistant":
        return None
    # llmcore removes the echo when it already has the original native call.
    parent = receipts.steps.get(step - 1, {}).get("request_id") or messages[0].id
    retry = receipts.context_retry or {}
    offload = receipts.offloaded_feedback.get(step, {})
    projections = (
        (retry.get("sequence"), retry.get("feedback") or {}) if retry.get("step") == step else (None, {}),
        (receipts.compact_sequences.get(step), receipts.compact_feedback.get(step, {})),
        (offload.get("sequence"), offload.get("feedback", {})),
    )
    selected, probes, ids, sequences = [], [], set(), set()
    for message in messages[1:MAX_FEEDBACK + 1]:
        call = message.tool_call_id
        if message.role != "tool" or any(not isinstance(value, str) or not 0 < len(value) <= 256
                                         for value in (parent, call, message.id)):
            continue
        key = receipts.call_key(step - 1, call)
        sequence = receipts.result_sequences.get(key)
        if sequence is None or sequence in sequences or message.id in ids:
            continue
        sequences.add(sequence)
        ids.add(message.id)
        projection, projected_content = next(
            ((cursor, feedback[call]) for cursor, feedback in projections if cursor is not None and call in feedback),
            (None, None),
        )
        saved = receipts.results[key]["result"]
        verified_search = False
        if saved.get("workspace_search") is True:
            if projection is not None:
                verified_search = message.content == projected_content
            else:
                try:
                    verified_search = json.loads(message.content) == saved.get("result")
                except (TypeError, ValueError, RecursionError):
                    pass
        selected.append({"result_sequence": sequence,
                         "projection_sequence": projection if projected_content == message.content else None,
                         "verified_search": verified_search,
                         **({"exact_native_lines": True} if exact_native_numbered_feedback(
                             receipts.results[key], message.content, step_scoped=receipts.step_scoped,
                         ) else {}),
                         **({"exact_saved_lines": True} if exact_saved_numbered_feedback(receipts, key, message.content) else {})})
        probes.append((message.id, parent, call, message.content))
    return FeedbackProbe({"count": len(messages) - 1, "selection": selected}, tuple(probes))


def validate_feedback_basis(basis, request_sequence):
    if (not isinstance(basis, dict) or basis.keys() != {"count", "selection"} or not _number(basis["count"])
            or not isinstance(basis["selection"], list) or len(basis["selection"]) > min(MAX_FEEDBACK, basis["count"])):
        raise ValueError("Invalid prepared feedback basis")
    seen = set()
    for row in basis["selection"]:
        if (not isinstance(row, dict)
                or row.keys() - {"exact_saved_lines", "exact_native_lines"} != {
                    "result_sequence", "projection_sequence", "verified_search",
                }
                or any(row.get(flag, True) is not True for flag in ("exact_saved_lines", "exact_native_lines"))):
            raise ValueError("Invalid prepared feedback selection")
        result, projection = row["result_sequence"], row["projection_sequence"]
        if (not _number(result) or not result < request_sequence or result in seen
                or (projection is not None and (not _number(projection) or not result < projection < request_sequence))
                or type(row["verified_search"]) is not bool):
            raise ValueError("Invalid prepared feedback receipt coordinates")
        seen.add(result)
    return basis


def validate_feedback_matches(matches, count):
    if not _number(count, 0) or not isinstance(matches, list) or len(matches) > MAX_FEEDBACK:
        raise ValueError("Invalid prepared feedback evidence")
    positions = [_match(row, count, feedback=True) for row in matches]
    known = [position for position in positions if position is not None]
    if len(set(known)) != len(known):
        raise ValueError("Duplicate prepared feedback result position")
    return matches


def adapter_feedback_matches(manifest, count, selected):
    rows = getattr(manifest, "prepared_feedback", ())
    if len(rows) != selected:
        return None
    return validate_feedback_matches([
        {"status": row.status, "position": row.position, "request_position": row.request_position} for row in rows
    ], count)


def _search_basis(saved, projection, verified):
    if saved.get("workspace_search") is not True or saved.get("tool_name") != "search_code" or saved.get("success") is not True:
        return None
    report = saved.get("result")
    if not isinstance(report, dict) or report.get("status") != "success" or not isinstance(report.get("results"), list):
        return None
    rows = [row for row in report["results"] if isinstance(row, dict)]
    excerpts = sum(_has_excerpt(row) for row in rows)
    result = {"recorded_hits": len(rows), "recorded_excerpts": excerpts}
    submitted = None
    archived = projected_search_refs(projection) if verified else {}
    if verified and projection is None:
        submitted = rows
        result["submitted_excerpts"] = excerpts
    elif verified and projection == (compact := compact_search_feedback(saved, archived_refs=archived)) and compact is not None:
        packet = json.loads(compact)
        submitted = [row for row in packet["results"] if isinstance(row, dict)]
        deferred = packet["omitted_excerpts"]
        result.update(submitted_excerpts=excerpts - deferred, revision_pinned_references=deferred)
        if archived:
            result["archived_excerpts"] = len(archived)
    hits = []
    for index, row in enumerate(rows[:MAX_FEEDBACK]):
        hit = {"ordinal": index + 1}
        if _number(start := row.get("start_line")) and _number(end := row.get("end_line"), start):
            hit["lines"] = [start, end]
        if submitted is not None:
            hit["submitted"] = ("excerpt" if _has_excerpt(submitted[index]) else
                                "revision_reference" if _has_excerpt(row) else "metadata")
        hits.append(hit)
    result.update(hits=hits, omitted_hits=len(rows) - len(hits))
    return result


def _has_excerpt(row):
    return isinstance(row.get("content"), str) and bool(row["content"])


def verify_feedback_basis(basis, entry, entries, receipts, *, source_root=None):
    step, before = entry["step"], entry["sequence"]
    if step < 1:
        raise ValueError("Opening model requests have no preceding tool feedback")
    verified = []
    for row in basis["selection"]:
        sequence = row["result_sequence"]
        kind, body = receipts.get(sequence, (None, {}))
        result = entries.get(sequence, {})
        saved = body.get("result")
        if (kind != "tool.result" or sequence >= before or result.get("step") != step - 1
                or "invocation" not in result or not isinstance(saved, dict)):
            raise ValueError("Prepared feedback lacks its preceding tool receipt")
        projection = None
        selected = {"result_sequence": sequence, "tool": result["tool"]}
        if source_root is not None and row.get("exact_native_lines"):
            spans = [span for _, page in native_numbered_pages(body) if (span := numbered_source_span(page, source_root))]
            if spans:
                selected["submitted_source_ranges"] = spans
        if cursor := row["projection_sequence"]:
            kind, body = receipts.get(cursor, (None, {}))
            mapping = body.get("feedback")
            if (kind not in _PROJECTIONS or not sequence < cursor < before or body.get("step") != step
                    or (kind == "context.retry.prepared" and receipts[before][1].get("context_retry_sequence") != cursor)
                    or not isinstance(mapping, dict) or not isinstance(projection := mapping.get(saved.get("call_id")), str)):
                raise ValueError("Prepared feedback lacks the selected projection receipt")
            selected["projection_sequence"] = cursor
            if kind == "feedback.offloaded" and feedback_offload_metadata(body):
                file_result = saved["call_id"] in body.get("saved_text_calls", ())
                if file_result and saved.get("tool_name") == "read_file" and saved.get("local_text_read") is True:
                    selected["projection_kind"] = "file_offload"
                elif not file_result and saved.get("tool_name") == "run_command":
                    selected["projection_kind"] = "shell_offload"
                if "projection_kind" in selected:
                    selected["projection_bytes"] = len(projection.encode())
        if page := result.get("saved_text_page"):
            selected["saved_text_page"] = page
            if row.get("exact_saved_lines") and "first_line" in page:
                selected["exact_saved_lines"] = True
        if search := _search_basis(saved, projection, row["verified_search"]):
            selected["search"] = search
        verified.append(selected)
    return {"status": "verified", "count": basis["count"], "selection": verified}


def feedback_route(attempt, basis, *, saved_sources=None):
    matches = attempt.get("feedback_matches")
    if matches is None or len(matches) != len(basis["selection"]):
        status = ("refused_before_adapter" if "required_input_tokens" in attempt
                  else "producer_evidence_unavailable" if "adapter_entered" in attempt["phases"]
                  else "adapter_entry_unobserved")
        return {"status": status}
    selection = []
    for row, match in zip(basis["selection"], matches, strict=True):
        detail = {**row, **match}
        submitted = detail.pop("submitted_source_ranges", ())
        if match["status"] == "matched" and submitted:
            detail["source_ranges"] = submitted
        if (match["status"] == "matched" and row.get("exact_saved_lines")
                and saved_sources and (source := saved_sources.get(row["result_sequence"]))):
            detail["source_ranges"] = [source]
        if search := detail.get("search"):
            if match["status"] == "matched" and "submitted_excerpts" in search:
                detail["search"] = {**search, "prepared_excerpts": search["submitted_excerpts"],
                                    "hits": [{**hit, "prepared": hit["submitted"]} for hit in search["hits"]]}
        selection.append(detail)
    return {"status": "observed", "selection": selection}


def format_feedback_route(feedback):
    if feedback["status"] != "observed":
        return [f"      Prepared feedback · {feedback['status'].replace('_', ' ')}"]
    lines = []
    for row in feedback["selection"]:
        line = f"      {row['tool']} result #{row['result_sequence']} · {row['status']}"
        if row.get("position") is not None:
            line += f" · input {row['position']} after call {row['request_position']}"
        if cursor := row.get("projection_sequence"):
            label = {"file_offload": "file offload", "shell_offload": "shell offload"}.get(row.get("projection_kind"), "projection")
            line += f" · {label} #{cursor}"
            if "projection_bytes" in row:
                line += f" · {row['projection_bytes']:,} projected bytes"
        if "prepared_excerpts" in (search := row.get("search", {})):
            line += f" · {search['prepared_excerpts']} of {search['recorded_excerpts']} search excerpts"
            if references := search.get("revision_pinned_references"):
                line += f" · {references} revision-pinned references"
        lines.append(line)
        if row["status"] == "matched" and (page := row.get("saved_text_page")):
            lines.append(f"        {format_saved_text_range(page)}")
        for span in row.get("source_ranges", ()):
            lines.extend(format_prepared_source_range(span))
        if "prepared_excerpts" in search:
            for hit in search["hits"]:
                span = f" · lines {hit['lines'][0]}–{hit['lines'][1]}" if "lines" in hit else ""
                lines.append(f"        Hit {hit['ordinal']}{span} · {hit['prepared'].replace('_', ' ')}")
            if search["omitted_hits"]:
                lines.append(f"        Additional search hits · {search['omitted_hits']}")
    return lines
