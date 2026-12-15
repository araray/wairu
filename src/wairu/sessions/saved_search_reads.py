"""Reopen an exact workspace search excerpt from delivered native feedback."""

import json
import re
from pathlib import PurePath

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.code_search_receipt import MAX_SEARCH_RECEIPT_HITS
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.tool_outcomes import compact_search_feedback, search_excerpt_is_deferable

_REVISION = re.compile(r"sha256:[a-f0-9]{64}")


def _search_hits(turn, step, call_id):
    key = turn.call_key(step, call_id)
    saved = turn.results.get(key, {})
    execution = saved.get("result", {})
    report = execution.get("result")
    if (saved.get("executed") is not True or execution.get("success") is not True
            or execution.get("workspace_search") is not True or execution.get("tool_name") != "search_code"
            or not isinstance(report, dict) or report.get("status") != "success"
            or not isinstance(rows := report.get("results"), list) or not 1 <= len(rows) <= MAX_SEARCH_RECEIPT_HITS
            or (receipt := turn.result_sequences.get(key)) is None):
        return
    root = PurePath(turn.workspace)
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
        selector = contract_digest({"turn": turn.id, "receipt": receipt, "rank": rank, "kind": "saved_search"})[:32]
        yield rank, selector, receipt, row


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


def saved_search_source(turn, ref):
    """Resolve only selectors present in a settled model step's projection."""
    if not isinstance(ref, str) or len(ref) != 32:
        return None
    through = (turn.provider_attempt or {}).get("step", -1)
    for step in reversed(turn.steps):
        if not 1 <= step <= through:
            continue
        projection = turn.compact_feedback.get(step, {})
        retry = turn.settled_retry_feedback.get(step, {})
        for call_id, content in {**projection, **retry.get("feedback", {})}.items():
            if ref not in content or ref not in projected_search_refs(content).values():
                continue
            for rank, selector, receipt, hit in _search_hits(turn, step - 1, call_id):
                if selector != ref:
                    continue
                if call_id in retry.get("feedback", {}):
                    origin = {"context_retry_sequence": retry["sequence"]}
                else:
                    origin = {"feedback_compacted_sequence": turn.compact_sequences[step]}
                return (
                    {"ref": ref, "receipt": receipt, "sha256": hit["excerpt_revision"][7:]},
                    {"tool_name": "search_code", "local_text_source": hit["file_path"], "search_excerpt": hit["content"],
                     "search_coordinates": {"rank": rank, "path": hit["file_path"], "revision": hit["file_revision"],
                                            "start_line": hit["start_line"], "end_line": hit["end_line"],
                                            "excerpt_revision": hit["excerpt_revision"]}},
                    origin,
                )
    return None
