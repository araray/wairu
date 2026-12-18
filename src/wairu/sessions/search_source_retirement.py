"""Project superseded workspace search evidence without rewriting the saved result."""

import json
import re
from pathlib import Path

from wairu.plugins.cpp_compile_database import parse_compilation_reference
from wairu.plugins.cpp_includes import recorded_include_candidates
from wairu.plugins.ecmascript_imports import recorded_relative_candidates
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.saved_search_reads import settled_search_projection, verified_search_excerpts
from wairu.sessions.saved_text_reads import (
    _saved_feedback,
    covered_tool_results,
    saved_text_root,
    valid_saved_text_source,
)

_REVISION = re.compile(r"sha256:[0-9a-f]{64}")


def native_workspace_search(saved):
    result = saved.get("result", {})
    report = result.get("result")
    return (saved.get("executed") is True and result.get("success") is True
            and result.get("tool_name") == "search_code" and result.get("workspace_search") is True
            and isinstance(report, dict) and report.get("status") == "success")


def recorded_edge_candidates(edge, importer, imported):
    resolve = {"includes": recorded_include_candidates, "imports": recorded_relative_candidates}.get(edge.get("kind"))
    return resolve(importer, imported, edge["resolution"]) if resolve else ()


def _edge_edit(edge, importer, root, edits):
    if not isinstance(edge, dict) or edge.get("importer") != importer:
        return None
    imported, revision = edge.get("imported"), edge.get("imported_revision")
    if (not valid_saved_text_source(imported) or "\\" in imported or ":" in imported
            or not isinstance(revision, str) or not _REVISION.fullmatch(revision)):
        return None
    target = Path(imported)
    if (edit := edits.get(root / target)) and edit[0] != revision:
        return edit[1]
    if "resolution" not in edge:
        return None
    if edge.get("kind") == "includes" and isinstance(edge["resolution"], dict):
        if parsed := parse_compilation_reference(edge["resolution"].get("compilation")):
            database, revision, _ = parsed
            if (edit := edits.get(root / database)) and edit[0] != revision:
                return edit[1]
    candidates = recorded_edge_candidates(edge, Path(importer), target)
    changed = [edit[1] for candidate in candidates if candidate != target and not candidate.is_absolute()
               and ".." not in candidate.parts and (edit := edits.get(root / candidate)) and _REVISION.fullmatch(edit[0])]
    return max(changed, default=None)


def _retire_hit(hit, released, root, edits):
    path = root / hit["file_path"]
    if (edit := edits.get(path)) and edit[0] != hit["file_revision"]:
        marker = {"file_path": hit["file_path"], "status": "superseded", "source_revision_superseded": True}
        if _REVISION.fullmatch(edit[0]):
            marker["read_current"] = {"path": str(path), "expected_revision": edit[0]}
        if hit.get("relationships"):
            marker["repeat_search"] = True
        return marker, [edit[1]]
    if not isinstance(edges := released.get("relationships"), list):
        return released, []
    remaining, superseded = [], []
    for edge in edges:
        if sequence := _edge_edit(edge, hit["file_path"], root, edits):
            superseded.append(sequence)
        else:
            remaining.append(edge)
    if not superseded:
        return released, []
    return {**released, "relationships": remaining, "dependency_evidence_superseded": True,
            "repeat_search": True}, superseded


def search_retirements(turn, messages, current, *, positions=None):
    """Bind released rows to verified native excerpts and later approved edits."""
    root, retired = Path(saved_text_root(turn)), {}
    for message, report, released, read_at in native_search_feedback(turn, messages):
        if positions is not None and (read_at := positions.get(read_at)) is None:
            continue
        later = {path: edit for path, edit in current.items() if edit[1] > read_at}
        if not later:
            continue
        rows, superseded = list(released["results"]), []
        for rank, hit in verified_search_excerpts(report, root):
            rows[rank - 1], changed = _retire_hit(hit, rows[rank - 1], root, later)
            superseded.extend(changed)
        if superseded:
            retired[message.id] = (message.content, {**released, "results": rows, "repeat_search": True}, read_at, superseded)
    return retired


def native_search_feedback(turn, messages, *, staged_at=None):
    for message, _, step, call in covered_tool_results(turn, messages, "search_code"):
        key = turn.call_key(step, call["id"])
        saved = turn.results.get(key, {})
        if not native_workspace_search(saved) or not isinstance(message.content, str):
            continue
        execution = saved["result"]
        projection, _ = settled_search_projection(turn, step + 1, call["id"])
        pending = ()
        if step + 1 == staged_at:
            retry = turn.context_retry or {}
            pending = (turn.compact_feedback.get(staged_at, {}).get(call["id"]),
                       retry.get("feedback", {}).get(call["id"]) if retry.get("step") == staged_at else None)
        if message.content not in (projection, _saved_feedback(execution), *pending):
            continue
        report = execution["result"]
        original_rows = report.get("results")
        released = json.loads(message.content)
        rows = released.get("results") if isinstance(released, dict) else None
        if isinstance(original_rows, list) and isinstance(rows, list) and len(rows) == len(original_rows):
            yield message, report, released, turn.result_sequences[key]


def staged_search_projections(turn, step, options, current, session_id):
    """Use the recorded proposal identity to bind the staged echo's native results."""
    from llmcore.context import ToolResultProjection, history_handoff_digest

    messages = options.get("extra_messages") or ()
    required = set(options.get("required_tool_result_ids") or ())
    request_id = turn.steps.get(step - 1, {}).get("request_id")
    if not messages or not required or not request_id or not current:
        return (), None
    request, *results = messages
    retired = search_retirements(turn, [request.model_copy(update={"id": request_id}), *results], current)
    projections, reads, edits = [], set(), set()
    pages = 0
    for message in results:
        if message.id not in required or not (search := retired.get(message.id)):
            continue
        _, payload, read_at, superseded = search
        original = message.model_copy(update={"session_id": session_id})
        projections.append(ToolResultProjection(message.id, history_handoff_digest((original,)), json_line(payload)))
        reads.add(read_at)
        edits.update(superseded)
        pages += len(superseded)
    proof = {"read_results": sorted(reads), "edit_results": sorted(edits), "pages": pages} if projections else None
    return tuple(projections), proof
