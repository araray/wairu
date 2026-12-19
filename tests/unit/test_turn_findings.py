import json
from types import SimpleNamespace

import pytest

from wairu.sessions.swarm_findings import check_findings_from_rows, findings_pass
from wairu.sessions.turn_findings import _available_rows, _observed_ranges, finding_contract


def test_foreground_findings_use_complete_rows_from_returned_requests(tmp_path):
    revision = "sha256:" + "b" * 64
    scope = {"path": "source.py", "revision": revision, "start": 6, "end": 8}
    check = {"id": "definition", "question": "What is the definition?", "ranges": [1], "literal": "def solve():"}
    manifest = {"ranges": [scope], "checks": [check]}
    policy, ranges = finding_contract(manifest)
    path = str(tmp_path / scope["path"])
    original = {"path": path, "revision": revision, "lines": ["6|tail", "7|def solve():", "8|unfinished"],
                "offset": 6, "column_offset": 3, "total_lines": 11, "truncated": True,
                "next_read": {"path": path, "expected_revision": revision, "offset": 8, "column_offset": 10, "limit": 3}}
    native = {"executed": True, "result": {"tool_name": "read_file_lines", "file_page": True, "success": True,
                                           "result": original}}
    archive = {"executed": True, "result": {"tool_name": "read_saved_text", "success": True,
                                            "result": {**original, "first_line": 6, "last_line": 8}}}
    turn = SimpleNamespace(workspace=str(tmp_path), results={"first": native, "again": archive},
                           result_sequences={"first": 3, "again": 9})

    def feedback(receipt, state="matched", *, observed_revision=revision, **extra):
        return {"result_sequence": receipt, "status": state, "source_ranges": [
            {"path": "source.py", "revision": observed_revision, "lines": [7, 7], **extra},
        ]}

    def event(outcome, *feedback_rows):
        return {"kind": "attempt.started", "observed_in": [{"routes": [{
            "outcome": outcome, "prepared_feedback": {"selection": feedback_rows},
        }]}]}

    timeline = {"events": [
        event("failed", feedback(3)),
        event("returned", feedback(3, "changed"), feedback(3, observed_revision="sha256:" + "c" * 64)),
        event("returned", feedback(9, saved_text={"receipt": 9, "source_receipt": 3, "locator": "line"})),
        {"kind": "turn.closed"},
        event("returned", feedback(3)),
    ]}
    available = _available_rows(turn, _observed_ranges(timeline), ranges)
    assert available == {(1, 7): ([9], "def solve():")}
    response = json.dumps({"findings": [{"id": "definition", "claim": "Definition", "value": "def solve():",
                                        "citation": {"range": 1, "line": 7, "quote": "def solve():"}}]})
    assert findings_pass(check_findings_from_rows(policy, ranges, available, response, completion_required=False))
    short = response.replace('"quote": "def solve():"', '"quote": "solve()"')
    assert not findings_pass(check_findings_from_rows(policy, ranges, available, short, completion_required=False))
    expanded, _ = finding_contract({**manifest, "expand_literal_citations": True})
    assert findings_pass(check_findings_from_rows(expanded, ranges, available, short, completion_required=False))
    with pytest.raises(ValueError):
        finding_contract({**manifest, "expand_literal_citations": 1})
    bad = response.replace('"line": 7', '"line": 6')
    [finding] = check_findings_from_rows(policy, ranges, available, bad, completion_required=False)["findings"]
    assert finding["issue"] == "source_unavailable"
    timeline["events"].insert(1, event("returned", feedback(3)))
    assert _available_rows(turn, _observed_ranges(timeline), ranges) == {(1, 7): ([3, 9], "def solve():")}
