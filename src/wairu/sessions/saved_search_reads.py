"""Reopen workspace search evidence from a delivered projection or settled history."""

import json
import re
from hashlib import sha256
from pathlib import PurePath

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.code_search_receipt import MAX_SEARCH_RECEIPT_HITS
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_text_reads import (
    saved_text_page,
    saved_text_root,
    valid_saved_text_source,
    worker_saved_text_enabled,
)
from wairu.sessions.swarm_index import INDEX_READER, MOUNTED_SEARCH_PROOF
from wairu.sessions.tool_outcomes import compact_search_feedback, search_excerpt_is_deferable

_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
SEARCH_INDEX = "search_index"
ARCHIVED_SEARCH_TOOLS = ("search_code", INDEX_READER)


def _mounted_search_matches(turn, step, call_id, key, report):
    worktree = turn.opened.get("worker", {}).get("worktree")
    assignment = worktree.get("assignment") if isinstance(worktree, dict) else None
    if (not worker_saved_text_enabled(turn) or not isinstance(assignment, str) or not assignment
            or report.get("worktree") != assignment
            or turn.effects.get(key, {}).get("proof") != {MOUNTED_SEARCH_PROOF: True}):
        return False
    return any(
        call["id"] == call_id and call["name"] == INDEX_READER and call["arguments"].get("query") == report.get("query")
        for call in turn.steps.get(step, {}).get("calls", ())
    )


def _search_hits(turn, step, call_id):
    key = turn.call_key(step, call_id)
    saved = turn.results.get(key, {})
    execution = saved.get("result", {})
    report = execution.get("result")
    name = execution.get("tool_name")
    if (saved.get("executed") is not True or execution.get("success") is not True
            or name not in ARCHIVED_SEARCH_TOOLS
            or not isinstance(report, dict) or report.get("status") != "success"
            or (receipt := turn.result_sequences.get(key)) is None):
        return
    if name == INDEX_READER:
        if not _mounted_search_matches(turn, step, call_id, key, report):
            return
    elif execution.get("workspace_search") is not True or worker_saved_text_enabled(turn):
        return
    for rank, row in verified_search_excerpts(report, saved_text_root(turn)):
        selector = contract_digest({"turn": turn.id, "receipt": receipt, "rank": rank, "kind": "saved_search"})[:32]
        yield rank, selector, receipt, row


def verified_search_excerpts(report, source_root):
    """Keep original ranks while checking exact excerpt and file revision pointers."""
    rows = report.get("results")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SEARCH_RECEIPT_HITS:
        return
    root = PurePath(source_root)
    for rank, row in enumerate(rows, 1):
        if not search_excerpt_is_deferable(row):
            continue
        path, revision, excerpt = row.get("file_path"), row["file_revision"], row["content"]
        first, last = row.get("start_line"), row.get("end_line")
        if (not valid_saved_text_source(path) or "\\" in path or ":" in path
                or not _REVISION.fullmatch(revision) or type(first) is not int or type(last) is not int
                or not 1 <= first <= last or byte_revision(excerpt.encode()) != row.get("excerpt_revision")):
            continue
        if row["next_read"].get("path") != str(root / path):
            continue
        yield rank, row


def search_archive_refs(turn, step, call_id, allowed):
    """Advertise only excerpts the current workspace reader can disclose."""
    return {rank: ref for rank, ref, _, hit in _search_hits(turn, step, call_id)
            if allowed("search_code", hit["file_path"])}


def projected_search_refs(content):
    if not isinstance(content, str) or '"saved_text"' not in content:
        return {}
    try:
        report = json.loads(content)
    except (TypeError, ValueError, RecursionError):
        return {}
    if (not isinstance(report, dict) or not isinstance(rows := report.get("results"), list)
            or len(rows) > MAX_SEARCH_RECEIPT_HITS):
        return {}
    return {rank: row["saved_text"] for rank, row in enumerate(rows, 1)
            if isinstance(row, dict) and isinstance(row.get("saved_text"), str)}


def valid_search_projection(turn, step, call_id, execution, content):
    refs = projected_search_refs(content)
    if not refs or content != compact_search_feedback(execution, archived_refs=refs):
        return False
    issued = {rank: ref for rank, ref, _, _ in _search_hits(turn, step, call_id)}
    return all(issued.get(rank) == ref for rank, ref in refs.items())


def settled_search_projection(turn, step, call_id):
    """Return the recorded projection delivered with the search continuation."""
    if step not in turn.steps:
        return None, {}
    retry = turn.settled_retry_feedback.get(step, {})
    if call_id in retry.get("feedback", {}):
        return retry["feedback"][call_id], {"context_retry_sequence": retry["sequence"]}
    compact = turn.compact_feedback.get(step, {})
    if call_id in compact:
        return compact[call_id], {"feedback_compacted_sequence": turn.compact_sequences[step]}
    return None, {}


def saved_search_index(turn, step, call_id):
    """Build a bounded index into native excerpts from one search receipt."""
    lines, spans = [], []
    start = 0
    for rank, selector, _, row in _search_hits(turn, step, call_id):
        line = json_line({"rank": rank, "path": row["file_path"], "start_line": row["start_line"],
                          "end_line": row["end_line"], "saved_text": selector}) + "\n"
        end = start + len(line.encode())
        lines.append(line)
        spans.append((rank, row["file_path"], start, end))
        start = end
    if not lines:
        return None
    name = turn.results[turn.call_key(step, call_id)]["result"]["tool_name"]
    return {"tool_name": name, "search_index": "".join(lines), "search_index_spans": tuple(spans),
            "local_search_sources": tuple(dict.fromkeys(path for _, path, _, _ in spans)), "hits": len(lines)}


def redact_search_index_page(payload, page, spans, withheld_ranks):
    """Drop any withheld row bytes while preserving the original continuation offset."""
    if not withheld_ranks:
        return page
    start, end = page["start"], page["end"]
    visible, omitted = [], []
    for rank, _, first, last in spans:
        left, right = max(start, first), min(end, last)
        if left >= right:
            continue
        if rank in withheld_ranks:
            omitted.append(rank)
        else:
            visible.append(payload[left:right])
    if not omitted:
        return page
    data = b"".join(visible)
    disclosed = saved_text_page(data, 0, max(1, len(data)))
    return {**page, "data": disclosed["data"], "encoding": disclosed["encoding"],
            "disclosed_bytes": len(data), "withheld_ranks": omitted}


def search_index_digest(index):
    return sha256(index["search_index"].encode()).hexdigest()


def _open_search_hit(turn, step, call_id, ref, origin):
    for rank, selector, receipt, hit in _search_hits(turn, step, call_id):
        if selector == ref:
            name = turn.results[turn.call_key(step, call_id)]["result"]["tool_name"]
            return (
                {"ref": ref, "receipt": receipt, "sha256": hit["excerpt_revision"][7:]},
                {"tool_name": name, "local_text_source": hit["file_path"], "search_excerpt": hit["content"],
                 "search_coordinates": {"rank": rank, "path": hit["file_path"], "revision": hit["file_revision"],
                                        "start_line": hit["start_line"], "end_line": hit["end_line"],
                                        "excerpt_revision": hit["excerpt_revision"]}},
                origin,
            )
    return None


def saved_search_source(turn, ref, cut, cut_origin):
    """Resolve selectors bound to an active history index or a settled projection."""
    if not isinstance(ref, str) or len(ref) != 32:
        return None
    for entry in cut.get("saved_text_reads", ()):
        if entry.get("kind") == SEARCH_INDEX and (opened := _open_search_hit(
            turn, entry["step"], entry["call_id"], ref, {cut_origin: cut["sequence"]},
        )):
            return opened
    through = (turn.provider_attempt or {}).get("step", -1)
    for step in reversed(turn.steps):
        if not 1 <= step <= through:
            continue
        projection = turn.compact_feedback.get(step, {})
        retry = turn.settled_retry_feedback.get(step, {}).get("feedback", {})
        for call_id in projection.keys() | retry.keys():
            content, origin = settled_search_projection(turn, step, call_id)
            if ref in content and ref in projected_search_refs(content).values():
                return _open_search_hit(turn, step - 1, call_id, ref, origin)
    return None
