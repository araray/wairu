"""Scope checks for the private worker preparation evidence."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wairu.sessions.trace_ancestry import projection_digest
from wairu.sessions.saved_text_reads import _saved_feedback
from wairu.sessions.trace_worker_handoff import prepared_handoff_sources, saved_numbered_quote_sources
from wairu.sessions.trace_worker_inputs import (
    format_worker_route_inputs,
    validate_worker_input_basis,
    validate_worker_input_matches,
    verify_worker_input_basis,
    worker_input_probe,
    worker_route_inputs,
    worker_source_ranges,
)


def test_query_probe_includes_guidance_without_persisting_its_text():
    receipts = SimpleNamespace(steps={}, compact_sequences={})
    probe = worker_input_probe(receipts, 0, "private system", "private query", {
        "request_guidance": "private steering",
    })

    assert probe.query == "private steering\n\nprivate query"
    assert probe.basis["query"] is True
    assert "private" not in repr(probe)


@pytest.mark.parametrize("count,delivered,expected", [
    (1, True, "confirmed"), (1, False, "unconfirmed"), (0, False, "no_lessons_selected"),
])
def test_trained_worker_proof_requires_the_selected_guidance(count, delivered, expected):
    receipts = SimpleNamespace(steps={}, compact_sequences={})
    lesson = "owner-only lesson text"
    guidance = f"earlier guidance\n\n{lesson}\n\nassignment" if delivered else "assignment"
    probe = worker_input_probe(
        receipts, 0, "system", "query", {"request_guidance": guidance},
        private_memory_count=count, private_guidance=lesson if count else "",
    )
    assert probe.query == (f"{guidance}\n\nquery" if delivered or not count else None)
    assert lesson not in repr(probe)
    entry = {"step": 0, "sequence": 2}
    origin = {"private_memory_count": count}
    basis = verify_worker_input_basis(validate_worker_input_basis(probe.basis), entry, {}, {}, origin, 0)
    route = {"phases": ["resolved", "adapter_entered"]}
    if probe.query is not None:
        route["worker_input_matches"] = {
            "system": {"status": "matched", "position": 1}, "query": {"status": "matched", "position": 2},
            "feedback": [],
        }
    assert worker_route_inputs(route, basis)["private_memory"] == {"selected_count": count, "at_adapter": expected}
    with pytest.raises(ValueError, match="recorded worker selection"):
        verify_worker_input_basis(probe.basis, entry, {}, {}, {"private_memory_count": count + 1}, 0)


def test_feedback_receipts_follow_the_previous_proposal_order_after_compaction():
    entries = {
        3: {"kind": "tool.result", "step": 0, "proposal_sequence": 2, "invocation": 1},
        5: {"kind": "attempt.settled", "step": 1, "proposed_tools": 2},
        7: {"kind": "tool.result", "step": 1, "proposal_sequence": 5, "invocation": 2},
        8: {"kind": "tool.result", "step": 1, "proposal_sequence": 5, "invocation": 1},
        10: {"kind": "feedback.compacted", "step": 2},
        11: {"kind": "attempt.started", "step": 2, "sequence": 11},
    }
    origin = {"system_source": "archived_grimoire_role", "prefix": {"source": "parent_fork", "messages": 4}}
    basis = {"query": True, "feedback_count": 2, "feedback_sequences": [8, 7], "projection_sequence": 10}
    start = {"guarded_input": {"sequence": 21, "digest": "private"}}
    verified = verify_worker_input_basis(validate_worker_input_basis(basis), entries[11], entries, start, origin, 0)
    assert verified["status"] == "verified"
    assert verified["prefix"]["messages"] == 4 and verified["inbox_sequences"] == [21]
    assert verified["projection_sequence"] == 10
    assert "private" not in repr(verified)
    for stale in ([3, 7], [7, 8]):
        with pytest.raises(ValueError, match="receipt order"):
            verify_worker_input_basis({**basis, "feedback_sequences": stale}, entries[11], entries, start, origin, 0)
    for unrelated in ({"invocation": 1}, {"proposal_sequence": 2}):
        mismatched = {**entries, 7: {**entries[7], **unrelated}}
        with pytest.raises(ValueError, match="receipt order"):
            verify_worker_input_basis(basis, entries[11], mismatched, start, origin, 0)
    with pytest.raises(ValueError, match="another projection"):
        verify_worker_input_basis({**basis, "projection_sequence": 11}, entries[11], entries, start, origin, 0)


def test_feedback_projection_distinguishes_missing_producer_evidence():
    route = {"phases": ["resolved", "adapter_entered"]}
    basis = {"feedback_sequences": [7]}
    assert worker_route_inputs(route, basis) == {"status": "producer_evidence_unavailable"}
    captured = {"system": {"status": "matched", "position": 1}, "query": {"status": "matched", "position": 5},
                "feedback": [{"status": "matched", "position": 4, "request_position": 3}]}
    assert validate_worker_input_matches(captured, 5) == captured
    route["worker_input_matches"] = captured
    assert worker_route_inputs(route, basis)["feedback"] == [{"result_sequence": 7, **captured["feedback"][0]}]
    with pytest.raises(ValueError, match="request position"):
        validate_worker_input_matches({**captured, "feedback": [
            {"status": "matched", "position": 4, "request_position": 4},
        ]}, 5)


def test_source_ranges_require_exact_prepared_feedback_and_skip_partial_lines():
    revision = "sha256:" + "a" * 64
    path = "/work/test.py"
    page = {
        "path": path, "revision": revision, "offset": 3, "column_offset": 2, "total_lines": 10,
        "lines": ["3|private remainder", "4|private complete", "5|private start"], "truncated": True,
        "next_read": {"path": path, "expected_revision": revision, "offset": 5, "limit": 3, "column_offset": 13},
    }
    execution = {"executed": True, "result": {
        "tool_name": "read_file_lines", "success": True, "file_page": True, "result": page,
    }}
    receipts = SimpleNamespace(
        steps={0: {"request_id": "assistant"}}, compact_sequences={}, call_key=lambda step, call: (step, call),
        result_sequences={(0, "read"): 5}, results={(0, "read"): execution}, step_scoped=True,
    )
    result_message = SimpleNamespace(role="tool", tool_call_id="read", id="feedback",
                                     content=json.dumps(page, indent=2, sort_keys=True))
    options = {"extra_messages": [SimpleNamespace(role="assistant"), result_message]}
    basis = validate_worker_input_basis(worker_input_probe(receipts, 1, "", "", options).basis)
    assert basis["source_read_sequences"] == [5]
    assert "private" not in repr(basis)
    with pytest.raises(ValueError, match="prepared source read selection"):
        validate_worker_input_basis({**basis, "source_read_sequences": [6]})

    saved = {5: ("tool.result", execution)}
    expected = [{"path": "test.py", "revision": revision, "lines": [4, 4]}]
    assert worker_source_ranges(basis, saved, Path("/outside")) == {}
    ranges = worker_source_ranges(basis, saved, Path("/work"))
    assert ranges == {5: expected}
    matched = {"status": "matched", "position": 4, "request_position": 3}
    route = {"worker_input_matches": {
        "system": {"status": "matched", "position": 1}, "query": {"status": "matched", "position": 5},
        "feedback": [matched],
    }}
    assert worker_route_inputs(route, basis, source_ranges=ranges)["feedback"] == [
        {"result_sequence": 5, **matched, "source_ranges": expected},
    ]
    route["worker_input_matches"]["feedback"] = [{**matched, "status": "changed"}]
    assert "source_ranges" not in worker_route_inputs(route, basis, source_ranges=ranges)["feedback"][0]

    result_message.content = '{"projection": "partial page"}'
    projected = worker_input_probe(receipts, 1, "", "", options).basis
    assert projected["feedback_sequences"] == [5] and "source_read_sequences" not in projected
    assert worker_source_ranges({key: value for key, value in basis.items() if key != "source_read_sequences"},
                                saved, Path("/work")) == {}


def test_source_ranges_keep_complete_tail_and_individual_batched_pages(tmp_path):
    revision = "sha256:" + "b" * 64
    path = str(tmp_path / "tail.txt")
    tail = {
        "path": path, "offset": 6, "limit": 5, "total_lines": 7, "tail_lines": 5,
        "revision": revision, "lines": ["6|six", "7|seven"], "truncated": True,
        "next_read": {"path": path, "offset": 3, "limit": 3, "column_offset": 0, "expected_revision": revision},
    }
    body = {"executed": True, "result": {
        "tool_name": "read_file_ranges", "classify_source_ranges": True, "success": True,
        "result": {"results": [tail, {"error": "stale revision"}]},
    }}
    assert worker_source_ranges({"source_read_sequences": [5]}, {5: ("tool.result", body)}, tmp_path) == {
        5: [{"path": "tail.txt", "revision": revision, "lines": [6, 7]}],
    }


def test_handoff_source_ranges_require_the_observed_projection_and_original_receipt(tmp_path):
    path = str(tmp_path / "test.py")
    revision = "sha256:" + "b" * 64
    body = {"source_ids": ["request", "tool", "alias", "user"], "source_digest": "sha256:" + "c" * 64}
    excerpt = {
        "path": path, "revision": revision, "offset": 4, "column_offset": 0, "lines": ["4|private source"],
        "read_again": {"path": path, "expected_revision": revision, "offset": 3, "limit": 3},
    }
    rows = [
        {"source": "request", "role": "assistant", "calls": [
            {"id": "read", "name": "read_file_lines"}, {"id": "alias", "name": "read_file_lines"},
        ]},
        {"source": "tool", "result_for": "read", "numbered_excerpt": excerpt},
        {"source": "alias", "result_for": "alias", "numbered_read_from": "tool"},
        {"source": "user", "role": "user", "numbered_excerpt": excerpt},
    ]
    body["text"] = "\n".join(json.dumps(row) for row in rows)
    ancestry = {"identity": "a" * 32, "projection_sha256": projection_digest(body), "cuts": [
        {"sequence": 6, "scope": "local", "covered_messages": 4, "projection": "literal"},
    ]}
    provider = {"identity": ancestry["identity"], "start": 2, "end": 6, "position": 3}

    def inspect(projection, producer=provider, host=ancestry):
        return prepared_handoff_sources(
            None, None, tmp_path, {6: ("context.worker_compacted", projection)}, host, producer, {},
        )

    assert inspect(body) == {
        "scope": "local", "sequence": 6, "status": "verified", "position": 3, "omitted_ranges": 0,
        "source_ranges": [{"path": "test.py", "revision": revision, "lines": [4, 4]}],
    }
    assert inspect({**body, "text": body["text"] + "\nchanged"})["status"] == "receipt_unavailable"
    assert inspect(body, {**provider, "end": 7})["status"] == "projection_mismatch"
    assert inspect(body, None)["status"] == "adapter_evidence_unavailable"
    assert inspect(body, host={"identity": ancestry["identity"], "cuts": ancestry["cuts"]})["status"] == (
        "source_evidence_unavailable"
    )


def test_prepared_archive_quote_uses_the_exact_reopen_and_complete_original_rows(tmp_path):
    revision = "sha256:" + "b" * 64
    path = str(tmp_path / "source.py")
    rows = ["3|private first fragment", "4|private complete", "5|private last fragment"]
    native = {"path": path, "revision": revision, "offset": 3, "column_offset": 2, "total_lines": 10, "lines": rows,
              "truncated": True, "next_read": {"path": path, "expected_revision": revision, "offset": 5,
                                               "limit": 3, "column_offset": 14}}
    execution = {"tool_name": "read_saved_text", "call_id": "reused-id", "success": True,
                 "result": {"scope": "historical numbered lines", "path": path, "revision": revision,
                            "first_line": 3, "last_line": 5, "batch_index": 2, "lines": rows}}
    turn = SimpleNamespace(
        results={
            "read": {"executed": True, "result": {"tool_name": "read_file_ranges", "success": True,
                                                "classify_source_ranges": True,
                                                "result": {"results": [{"error": "not available"}, native]}}},
            "reopen": {"step": 1, "result": execution},
        },
        result_sequences={"read": 5, "reopen": 9},
        saved_text_pages={"reopen": {"first_line": 3, "last_line": 5, "batch_index": 2,
                                     "source_result_sequence": 5, "result_sequence": 9}},
        steps={1: {"request_id": "reopen-request",
                   "calls": [{"id": "reused-id", "arguments": {"match": "private literal", "batch_index": 2}}]}},
    )
    feedback = _saved_feedback(execution)
    quotes = saved_numbered_quote_sources(turn, tmp_path)
    assert saved_numbered_quote_sources(turn, tmp_path / "other") == {}

    def inspect(*, assistant="reopen-request", text=feedback, provider_seen=True, sequence=10):
        cut = {"source_ids": [assistant, "feedback"], "source_digest": "sha256:" + "c" * 64, "text": "\n".join((
            json.dumps({"role": "assistant", "source": assistant,
                        "calls": [{"id": "reused-id", "name": "read_saved_text"}]}),
            json.dumps({"source": "feedback", "result_for": "reused-id", "text": text}),
        ))}
        ancestry = {"identity": "a" * 32, "projection_sha256": projection_digest(cut), "cuts": [
            {"sequence": sequence, "scope": "local", "covered_messages": 2, "projection": "literal"},
        ]}
        provider = {"identity": ancestry["identity"], "start": 2, "end": 4, "position": 3} if provider_seen else None
        return prepared_handoff_sources(None, None, tmp_path, {sequence: ("context.worker_compacted", cut)}, ancestry,
                                        provider, {}, saved_quotes=quotes)

    observed = inspect()
    assert observed["source_ranges"] == [{
        "path": "source.py", "revision": revision, "lines": [4, 4],
        "saved_text": {"receipt": 9, "source_receipt": 5, "locator": "match", "batch_index": 2},
    }]
    assert "private" not in repr(observed)
    assert inspect(assistant="another-request")["source_ranges"] == []
    assert inspect(text=feedback[:-10])["source_ranges"] == []
    assert inspect(sequence=8)["source_ranges"] == []
    assert inspect(provider_seen=False)["status"] == "adapter_evidence_unavailable"

    turn.call_key = lambda step, wire: "reopen"
    turn.compact_sequences = {}
    turn.step_scoped = True
    feedback_message = SimpleNamespace(role="tool", tool_call_id="reused-id", id="native-feedback", content=feedback)
    options = {"extra_messages": [SimpleNamespace(role="assistant"), feedback_message]}
    basis = validate_worker_input_basis(worker_input_probe(turn, 2, "", "", options).basis)
    assert basis["source_read_sequences"] == [9]
    sources = {9: observed["source_ranges"][0]}
    result_receipts = {9: ("tool.result", turn.results["reopen"])}
    assert worker_source_ranges(basis, result_receipts, tmp_path) == {}
    ranges = worker_source_ranges(basis, result_receipts, tmp_path, saved_sources=sources)
    assert ranges == {9: observed["source_ranges"]}
    match = {"status": "matched", "position": 4, "request_position": 3}
    route = {"worker_input_matches": {
        "system": {"status": "matched", "position": 1}, "query": {"status": "matched", "position": 5},
        "feedback": [match],
    }}
    native_input = worker_route_inputs(route, basis, source_ranges=ranges)
    assert native_input["feedback"] == [{"result_sequence": 9, **match, "source_ranges": observed["source_ranges"]}]
    assert "Archive receipt #9 · match · original read #5 · range 2" in "\n".join(format_worker_route_inputs(native_input))
    route["worker_input_matches"]["feedback"] = [{**match, "status": "changed"}]
    assert "source_ranges" not in worker_route_inputs(route, basis, source_ranges=ranges)["feedback"][0]
    feedback_message.content = feedback[:-10]
    clipped = worker_input_probe(turn, 2, "", "", options).basis
    assert clipped["feedback_sequences"] == [9] and "source_read_sequences" not in clipped
    assert worker_source_ranges(clipped, result_receipts, tmp_path, saved_sources=sources) == {}


def test_prefix_selection_is_bound_to_admission_and_replacement_to_the_observed_handoff():
    entry = {"kind": "attempt.started", "step": 0, "sequence": 2}
    shape = {"query": True, "feedback_count": 0, "feedback_sequences": [], "projection_sequence": None}
    positions = [*range(1, 17), *range(25, 41)]
    origin = {"system_source": "recorded_worker_turn", "prefix": {"source": "continued_worker", "messages": 40}}
    basis = validate_worker_input_basis({**shape, "history_positions": positions})
    bound = verify_worker_input_basis(basis, entry, {2: entry}, {}, origin, 1)
    assert bound["history_positions"] == positions
    with pytest.raises(ValueError, match="admitted prefix"):
        verify_worker_input_basis(basis, entry, {2: entry}, {}, {}, 1)
    replacement = {"status": "replaced", "position": 2, "request_position": None}
    absent = {"status": "absent", "position": None, "request_position": None}
    captured = {"system": {"status": "matched", "position": 1}, "query": {"status": "matched", "position": 3},
                "feedback": [], "history": [replacement, replacement, *([absent] * 30)]}
    with pytest.raises(ValueError, match="observed handoff"):
        validate_worker_input_matches(captured, 3)
    route = {"worker_input_matches": validate_worker_input_matches(captured, 3, handoff_position=2)}
    rows = worker_route_inputs(route, bound)["history"]
    assert [row["prefix_position"] for row in rows] == positions
    assert rows[1] == {"prefix_position": 2, **replacement}
