"""Qualification for reusing a required read without changing a saved handoff."""

import json
from types import SimpleNamespace

from llmcore.context import HistoryHandoff

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.swarm_compaction import validate_worker_compaction_policy, worker_compaction_policy
from wairu.sessions.swarm_feedback_reuse import project_feedback_pages, required_file_results, valid_feedback_reuse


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
    legacy = {key: value for key, value in current.items() if key != "reuse_required_source_feedback"}
    assert validate_worker_compaction_policy(legacy) == legacy
    disabled = worker_compaction_policy({"auto": "literal", "reuse_required_source_feedback": False})
    assert disabled == legacy
