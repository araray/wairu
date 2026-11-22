"""Scope checks for the private worker preparation evidence."""

from types import SimpleNamespace

import pytest

from wairu.sessions.trace_worker_inputs import (
    validate_worker_input_basis,
    validate_worker_input_matches,
    verify_worker_input_basis,
    worker_input_probe,
    worker_route_inputs,
)


def test_query_probe_includes_guidance_without_persisting_its_text():
    receipts = SimpleNamespace(steps={}, compact_sequences={})
    probe = worker_input_probe(receipts, 0, "private system", "private query", {
        "request_guidance": "private steering",
    })

    assert probe.query == "private steering\n\nprivate query"
    assert probe.basis["query"] is True
    assert "private" not in repr(probe)


def test_feedback_receipts_keep_the_previous_step_order_after_compaction():
    entries = {
        3: {"kind": "tool.result", "step": 0},  # The same wire ID appeared in an earlier round.
        7: {"kind": "tool.result", "step": 1},
        8: {"kind": "tool.result", "step": 1},
        10: {"kind": "feedback.compacted", "step": 2},
        11: {"kind": "attempt.started", "step": 2, "sequence": 11},
    }
    origin = {"system_source": "archived_grimoire_role", "prefix": {"source": "parent_fork", "messages": 4}}
    basis = {"query": True, "feedback_count": 2, "feedback_sequences": [7, 8], "projection_sequence": 10}
    start = {"guarded_input": {"sequence": 21, "digest": "private"}}
    verified = verify_worker_input_basis(validate_worker_input_basis(basis), entries[11], entries, start, origin, 0)
    assert verified["status"] == "verified"
    assert verified["prefix"]["messages"] == 4 and verified["inbox_sequences"] == [21]
    assert verified["projection_sequence"] == 10
    assert "private" not in repr(verified)
    for stale in ([3, 8], [8, 7]):
        with pytest.raises(ValueError, match="receipt order"):
            verify_worker_input_basis({**basis, "feedback_sequences": stale}, entries[11], entries, start, origin, 0)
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
