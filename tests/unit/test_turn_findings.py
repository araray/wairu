import json
from types import SimpleNamespace

import pytest

from wairu.plugins.line_reader import numbered_row_fragments, snapshot_line_page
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


def test_join_only_consistent_observed_pages_with_complete_line_coverage(tmp_path):
    path = tmp_path / "source.py"
    revision = "sha256:" + "b" * 64
    text = "é prefix enable()"
    prefix = snapshot_line_page(path, [text], revision, 1, 1, 0, 14)
    column = prefix["next_read"]["column_offset"]
    suffix = snapshot_line_page(path, [text], revision, 1, 1, column, 14)
    span = {"path": path.name, "revision": revision, "lines": [1, 1]}
    ranges = [{"path": path.name, "revision": revision, "start": 1, "end": 1}]

    def execution(page):
        return {"executed": True, "result": {"tool_name": "read_file_lines", "file_page": True,
                                             "success": True, "result": page}}

    turn = SimpleNamespace(workspace=str(tmp_path), results={"start": execution(prefix), "end": execution(suffix)},
                           result_sequences={"start": 2, "end": 6})
    observed = {2: [span], 6: [span]}
    assert not _available_rows(turn, observed, ranges)
    assert not _available_rows(turn, {6: [span]}, ranges, join_fragments=True)
    assert _available_rows(turn, observed, ranges, join_fragments=True) == {(1, 1): ([2, 6], text)}
    batch = {"executed": True, "result": {"tool_name": "read_file_ranges", "classify_source_ranges": True,
                                          "success": True, "result": {"results": [prefix, suffix]}}}
    turn.results["batch"], turn.result_sequences["batch"] = batch, 7
    assert _available_rows(turn, {7: [span]}, ranges, join_fragments=True) == {(1, 1): ([7], text)}
    bad_cursor = {**prefix, "next_read": {**prefix["next_read"], "column_offset": column + 1}}
    assert not list(numbered_row_fragments(bad_cursor))
    gap = snapshot_line_page(path, [text], revision, 1, 1, column + 1, 14)
    turn.results["end"] = execution(gap)
    assert not _available_rows(turn, observed, ranges, join_fragments=True)
    turn.results["end"] = execution({**suffix, "revision": "sha256:" + "c" * 64})
    assert not _available_rows(turn, observed, ranges, join_fragments=True)
    turn.results["end"] = execution(suffix)
    turn.results["conflict"] = execution(snapshot_line_page(path, [text[:-1] + "!"], revision, 1, 1, column, 14))
    turn.result_sequences["conflict"] = 8
    assert not _available_rows(turn, {**observed, 8: [span]}, ranges, join_fragments=True)
