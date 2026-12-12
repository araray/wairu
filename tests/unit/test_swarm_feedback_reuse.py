"""Qualification for reusing a required read without changing a saved handoff."""

import json
from types import SimpleNamespace

from llmcore.context import HistoryHandoff

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.swarm_compaction import validate_worker_compaction_policy, worker_compaction_policy
from wairu.sessions.swarm_feedback_reuse import (
    COMPLETE_PAGE_REUSE, PARTIAL_PAGE_REUSE, feedback_reuse_version, project_feedback_pages,
    required_file_results, valid_feedback_reuse,
)
from wairu.sessions.trace_worker_handoff import handoff_source_ranges


def test_only_intact_required_feedback_can_replace_a_saved_page(tmp_path):
    path = str(tmp_path / "sample.py")
    revision = "sha256:" + "a" * 64
    rows = [f"{line}|{'example = 0  # detail ' * 12}" for line in range(1, 5)]
    page = {"path": path, "revision": revision, "total_lines": 4, "offset": 1, "limit": 4,
            "lines": rows, "truncated": False}
    quote = {"source": "saved", "role": "tool", "result_for": "old", "numbered_read": page}
    proposal = {"source": "request", "role": "assistant", "calls": [{"id": "old", "name": "read_file_lines"}]}
    text = "\n".join(map(json_line, (proposal, quote)))
    handoff = HistoryHandoff(("request", "saved"), "sha256:" + "b" * 64, text)
    ranges = [{**page, "limit": 2, "lines": rows[:2]}, {**page, "offset": 3, "limit": 2, "lines": rows[2:]}]
    result = {"executed": True, "result": {
        "success": True, "tool_name": "read_file_ranges", "classify_source_ranges": True, "call_id": "fresh",
        "result": {"results": ranges},
    }}
    message = SimpleNamespace(role="tool", id="current", tool_call_id="fresh",
                              content=json.dumps(result["result"]["result"], indent=2))
    receipts = SimpleNamespace(call_key=lambda step, call: (step, call), step_scoped=False,
                               results={(0, "fresh"): result}, result_sequences={(0, "fresh"): 10})
    options = {"extra_messages": [message], "required_tool_result_ids": ("current",)}
    required = required_file_results(receipts, 1, options)
    assert required == [(10, result)]
    projected, receipt = project_feedback_pages(handoff, required)
    replacement = json.loads(projected.text.splitlines()[-1])
    assert replacement["covered_by_required_feedback"] == [{"call": "fresh", "range": 1}, {"call": "fresh", "range": 2}]
    assert replacement["read_again"]["expected_revision"] == revision
    assert handoff.text == text and projected.source_message_ids == handoff.source_message_ids
    assert valid_feedback_reuse(receipt, {10})
    assert receipt["lines"] == 4 and receipt["saved_bytes"] == len(text.encode()) - len(projected.text.encode())

    assert required_file_results(receipts, 1, {**options, "required_tool_result_ids": ()}) == []
    message.content = '{"read_again": {}}'
    assert required_file_results(receipts, 1, options) == []
    ranges[1]["lines"] = [rows[2], "4|a changed line"]
    assert project_feedback_pages(handoff, required) == (handoff, None)
    ranges[1]["lines"] = rows[2:]
    ranges[1]["revision"] = "sha256:" + "c" * 64
    assert project_feedback_pages(handoff, required) == (handoff, None)


def test_reuse_defaults_on_for_new_literal_admissions_and_leaves_old_pins_intact():
    current = worker_compaction_policy({"auto": "literal"})
    assert validate_worker_compaction_policy(current)["reuse_required_source_feedback"] is True
    assert feedback_reuse_version(current) == PARTIAL_PAGE_REUSE
    legacy = {key: value for key, value in current.items() if key != "source_feedback_reuse_version"}
    assert validate_worker_compaction_policy(legacy) == legacy
    assert feedback_reuse_version(legacy) == COMPLETE_PAGE_REUSE
    disabled = worker_compaction_policy({"auto": "literal", "reuse_required_source_feedback": False})
    assert feedback_reuse_version(validate_worker_compaction_policy(disabled)) == 0


def test_partial_reuse_preserves_disjoint_missing_ranges_and_reconstructs_typed_cursors(tmp_path):
    path = str(tmp_path / "sample.py")
    revision = "sha256:" + "a" * 64
    rows = [f"{line}|{'sample row ' * 29}" for line in range(1, 9)]
    page = {"path": path, "revision": revision, "total_lines": 8, "offset": 1, "limit": 8,
            "lines": rows, "truncated": False}
    proposal = {"source": "request", "role": "assistant", "calls": [{"id": "old", "name": "read_file_ranges"}]}
    original = {"source": "saved", "role": "tool", "result_for": "old",
                "numbered_ranges": [{"range": 1, "numbered_read": page}]}
    text = "\n".join(map(json_line, (proposal, original)))
    handoff = HistoryHandoff(("request", "saved"), "sha256:" + "b" * 64, text)
    result = {"executed": True, "result": {
        "success": True, "tool_name": "read_file_ranges", "classify_source_ranges": True, "call_id": "fresh",
        "result": {"results": [
            {**page, "offset": 2, "limit": 2, "lines": rows[1:3]},
            {**page, "offset": 5, "limit": 2, "lines": rows[4:6]},
        ]},
    }}
    assert project_feedback_pages(handoff, [(10, result)], version=COMPLETE_PAGE_REUSE) == (handoff, None)
    projected, receipt = project_feedback_pages(handoff, [(10, result)], version=PARTIAL_PAGE_REUSE)
    assert valid_feedback_reuse(receipt, {10}, expected_version=PARTIAL_PAGE_REUSE)
    assert not valid_feedback_reuse(receipt, {10}, expected_version=COMPLETE_PAGE_REUSE)
    assert receipt["lines"] == 4 and receipt["saved_bytes"] > 0 and handoff.text == text
    [part] = json.loads(projected.text.splitlines()[-1])["numbered_ranges"]
    assert part["covered_by_required_feedback"] == [
        {"call": "fresh", "range": 1, "lines": [2, 3]}, {"call": "fresh", "range": 2, "lines": [5, 6]},
    ]
    assert part["retained_numbered_ranges"] == [
        {"offset": 1, "lines": rows[:1]}, {"offset": 4, "lines": rows[3:4]}, {"offset": 7, "lines": rows[6:]},
    ]
    assert handoff_source_ranges({"source_ids": list(projected.source_message_ids), "text": projected.text}, tmp_path) == [
        {"path": "sample.py", "revision": revision, "lines": [1, 1]},
        {"path": "sample.py", "revision": revision, "lines": [4, 4]},
        {"path": "sample.py", "revision": revision, "lines": [7, 8]},
    ]
