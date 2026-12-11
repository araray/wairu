"""Compare private manifest evidence without mistaking omitted blocks for edits."""

import json
import shlex

import pytest
from typer.testing import CliRunner

from wairu.sessions import trace
from wairu.sessions.trace import inspect_trace, inspect_trace_command
from wairu.sessions.trace_ancestry import inspect_ancestry
from wairu.sessions.trace_context import (
    compare_contexts, context_packing_rows, context_pressure_fields, context_progression, format_context_diff,
    validate_manifest,
)
from wairu.sessions.trace_timeline import format_timeline_entry


def manifest(messages, tools, *, total=None, omitted=None, budget=None, truncated=None):
    return validate_manifest({
        "version": 1,
        "messages": {
            "total": len(messages) if total is None else total,
            "blocks": messages,
            "omitted": omitted or [],
        },
        "tools": {"total": len(tools), "blocks": tools, "omitted": []},
        "estimated_budget": budget or {},
        "truncation_observed": truncated,
    })


def report(before, after):
    return {
        "context_comparison": True,
        "provider_attempts": [
            {"provider_attempt": identifier * 32, "configured_instance": "review",
             "model": "inference", "context_manifest": evidence}
            for identifier, evidence in zip("ab", (before, after), strict=True)
        ],
    }


def test_history_handoff_metrics_report_exact_bytes_without_quote_text():
    pressure = context_pressure_fields({"outcome": "compacted", "text": "café", "source_ids": ["first", "second"]})
    assert pressure == {"outcome": "compacted", "handoff_bytes": 5, "handoff_source_messages": 2}
    entry = {"kind": "context.pressure", "sequence": 2, **pressure}
    assert "History handoff · 5 B · 2 saved messages" in format_timeline_entry(entry)


@pytest.mark.parametrize("active", [False, True], ids=["conversation", "active-turn"])
def test_ancestry_requires_same_capture_identity_and_exact_covered_count(active):
    identity = "a" * 32
    position = {"start": 2, "end": 6, "position": 1, "identity": identity}
    prior_position = {"start": 0, "end": 1, "position": 1, "identity": "c" * 32}
    if active:
        position["position"] = 2
        prepared = manifest([[1, "assistant", "c" * 32, None, None], [2, "assistant", identity, None, None]], [])
        prepared["history_handoff"] = prior_position
    else:
        prepared = manifest([[1, "assistant", identity, None, None]], [])
    source = "active_history_handoff" if active else "history_handoff"
    malformed = {**prepared, source: {**position, "identity": "b" * 32}}
    with pytest.raises(ValueError, match="differs from its prepared message"):
        validate_manifest(malformed)
    observed = validate_manifest({**prepared, source: position})
    binding = {"identity": "b" * 32, "coverage": "complete", "cuts": [{"covered_messages": 4}]}
    capture = {
        "provider_attempts": [{"attempt": 1, "route_ordinal": 2, "context_manifest": observed}],
        ("active_history_bindings" if active else "history_bindings"): [{"attempt": 1, "ancestry": binding}],
    }
    if active:
        capture["history_bindings"] = [{"attempt": 1, "ancestry": {
            "identity": prior_position["identity"], "coverage": "complete", "cuts": [{"covered_messages": 1}],
        }}]

    def selected():
        report = inspect_ancestry(capture, "1")
        if active:
            assert report["state"] == "matched_at_adapter_input"
            return report["active_history"]
        return report

    assert selected()["state"] == "evidence_mismatch"
    binding["identity"] = identity
    assert selected()["state"] == "matched_at_adapter_input"
    binding["cuts"][0]["covered_messages"] = 3
    assert selected()["state"] == "evidence_mismatch"


def test_comparison_matches_occurrences_and_separates_relative_order_from_shift():
    first = manifest(
        [[1, "system", "1" * 32, "a" * 32, None],
         [2, "user", "2" * 32, "b" * 32, None],
         [3, "assistant", "3" * 32, "c" * 32, None],
         [4, "tool", "4" * 32, "d" * 32, 3],
         [5, "user", "5" * 32, "e" * 32, None]],
        [[1, "read_file", "6" * 32, "0" * 32], [2, None, "7" * 32, "d" * 32]],
        budget={"max_tokens_for_model": 8192, "safety_margin_tokens": 120},
    )
    second = manifest(
        [[1, "user", "2" * 32, "4" * 32, None],
         [2, "system", "1" * 32, "a" * 32, None],
         [3, "user", "0" * 32, "e" * 32, None]],
        [[1, "read_file", "6" * 32, "9" * 32]],
        budget={"max_tokens_for_model": 4096},
    )
    diff = compare_contexts(report(first, second), "1", "b" * 32)
    assert diff["boundary"] == "normalized_adapter_input"
    move, edited, gone, feedback = diff["messages"]["changes"]
    assert move["before"] == 1 and move["after"] == 2 and move["changes"] == ["reordered"]
    assert edited["before"] == 2 and edited["changes"] == ["content_changed", "reordered"]
    assert gone["label"] == "assistant" and gone["changes"] == ["removed"]
    assert feedback["label"] == "tool" and feedback["paired_before"] == gone["before"]
    assert diff["messages"]["unchanged_matches"] == 1  # Retained content with a regenerated ID.
    schema, private_tool = diff["tools"]["changes"]
    assert schema["label"] == "read_file" and schema["changes"] == ["schema_changed"]
    assert private_tool["label"] is None and private_tool["changes"] == ["removed"]
    assert diff["estimated_budget_changes"]["max_tokens_for_model"]["delta"] == -4096
    assert diff["estimated_budget_changes"]["safety_margin_tokens"]["delta"] is None
    assert "9" * 32 not in json.dumps(diff)


def test_incomplete_capture_limits_comparison_claims():
    before = manifest(
        [[i, "user", f"{i:032x}", f"{i + 100:032x}" if i != 1 else None, None]
         for i in range(1, 34) if i != 17],
        [], total=33, omitted=[17, 17],
    )
    after = manifest(
        [[1, "user", f"{1:032x}", f"{101:032x}", None],
         [2, "user", f"{36:032x}", f"{136:032x}", None]],
        [],
    )
    diff = compare_contexts(report(before, after), "1", "2")
    assert diff["messages"]["before"]["omitted"] == [17, 17]
    assert diff["messages"]["changes"][0]["changes"] == ["equality_unavailable"]
    assert diff["messages"]["changes"][-1]["changes"] == ["only_observed_after"]
    with pytest.raises(ValueError, match="attempt number or ID"):
        compare_contexts(report(before, after), "3", "2")
    original = report(before, after)
    original["provider_attempts"][1].pop("context_manifest")
    with pytest.raises(ValueError, match="Both attempts need"):
        compare_contexts(original, "1", "2")


def test_compare_equal_messages_with_different_assembly_sources():
    rows = [[1, "user", "2" * 32, "b" * 32, None]]
    before = manifest(rows, [])
    after = manifest(rows, [])
    before["preparation"] = {"source_counts": {"staged": 1}, "positions": ["staged"], "changes": []}
    after["preparation"] = {
        "source_counts": {"retrieval": 1}, "positions": ["retrieval"],
        "changes": [["item_clipped", "retrieval", 1]],
    }
    diff = compare_contexts(report(validate_manifest(before), validate_manifest(after)), "1", "2")
    [row] = diff["messages"]["changes"]
    assert row["changes"] == ["source_changed"]
    assert (row["source_before"], row["source_after"]) == ("staged", "retrieval")
    assert "Clipped at item size limit" in format_context_diff(diff)
    older = manifest(rows, [])
    assert "Before · source evidence unavailable" in format_context_diff(
        compare_contexts(report(older, validate_manifest(after)), "1", "2")
    )
    after["preparation"]["positions"] = ["private-path"]
    with pytest.raises(ValueError, match="Invalid context preparation coverage"):
        validate_manifest(after)


def test_packing_distinguishes_legacy_handoff_flags_from_actual_truncation():
    packing = {"truncation_observed": True,
               "preparation": {"source_counts": {"compacted_history": 1, "compacted_active_history": 1},
                               "changes": [["history_handoff", "history", 7],
                                           ["active_history_handoff", "tool_exchange", 2]]}}
    rows = context_packing_rows(packing)
    assert ("Preparation truncated input", "No") in rows
    assert ("Context packing", "Replaced by active-turn handoff · 2 messages · native tool exchange") in rows
    assert packing["truncation_observed"] is True

    packing["preparation"]["changes"].append(["late_budget", "retrieval", 1])
    assert ("Preparation truncated input", "Yes") in context_packing_rows(packing)
    assert context_packing_rows({"truncation_observed": True}) == [("Preparation truncated input", "Yes")]
    assert ("Preparation truncated input", "Yes") in context_packing_rows({
        "truncation_observed": True, "preparation": {"source_counts": {"history": 1}, "changes": []},
    })


def write_context_trace(path, *, preparation=False, run="f" * 32):
    """Emit a minimal two-attempt file for reader and terminal tests."""
    first = manifest(
        [[1, "assistant", "1" * 32, "a" * 32, None],
         [2, "tool", "2" * 32, "b" * 32, 1]],
        [[1, "read_file", "3" * 32, "c" * 32]],
        budget={"max_tokens_for_model": 8192},
    )
    second = manifest(
        [], [[1, "read_file", "3" * 32, "d" * 32]],
        budget={"max_tokens_for_model": 4096},
    )
    if preparation:
        first["preparation"] = {
            "source_counts": {"tool_exchange": 2}, "positions": ["tool_exchange", "tool_exchange"], "changes": [],
        }
        second["preparation"] = {
            "source_counts": {}, "positions": [], "changes": [["history_budget", "tool_exchange", 2]],
        }
    records = [{"kind": "run.started", "context_comparison": True}]
    for number, evidence in enumerate((first, second), 1):
        records.append({
            "kind": "provider.observation", "attempt": 1, "phase": "adapter_entered",
            "streaming": False, "provider_request": "a" * 32, "provider_attempt": f"{number:032x}",
            "route_ordinal": number, "observation_sequence": number, "observed_ns": number,
            "dropped_before": 0, "context_manifest": evidence,
        })
    records.append({"kind": "run.closed", "dropped": 0})
    path.write_text("".join(
        json.dumps({"schema": "wairu.trace.v3", "run": run, "seq": n, **row}) + "\n"
        for n, row in enumerate(records, 1)
    ))


def test_default_inspection_omits_fingerprints_and_rejects_unrequested_capture(tmp_path):
    path = tmp_path / "trace.jsonl"
    write_context_trace(path)
    summary = inspect_trace(path)
    assert summary["provider_attempts"][0]["context"]["messages"]["fingerprinted"] == 2
    assert "context_manifest" not in summary["provider_attempts"][0]
    assert "a" * 32 not in json.dumps(summary["provider_attempts"][0]["context"])
    full = inspect_trace(path, include_context=True)
    assert compare_contexts(full, "1", "2")["tools"]["changes"][0]["changes"] == ["schema_changed"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("context_comparison")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="opted-in provider trace"):
        inspect_trace(path)


def test_context_progression_preserves_missing_and_refused_inputs(tmp_path):
    from wairu.cli.main import app

    path = tmp_path / "progression.jsonl"
    write_context_trace(path, preparation=True)
    runner = CliRunner()
    tree = runner.invoke(app, ["trace", "context", str(path), "--tree"])
    assert tree.exit_code == 0, tree.output
    assert "native tool exchange 2" in tree.stdout
    assert "Omitted by history budget" in tree.stdout
    assert tree.stdout.strip() == inspect_trace_command(shlex.join(["context", str(path)]))

    capture = inspect_trace(path, include_context=True)
    first, last = capture["provider_attempts"]
    preflight = {"phases": ["resolved", "finished"], "outcome": "failed", "required_input_tokens": 44,
                 "available_input_tokens": 32}
    unknown = {"phases": ["resolved"], "outcome": "unconfirmed"}
    capture["provider_attempts"] = [first, preflight, last, unknown, first]
    result = context_progression(capture)
    _, refusal, compared, unavailable, new_baseline = result["attempts"]
    assert not refusal["adapter_entry_observed"] and refusal["available_input_tokens"] == 32 and "input" not in refusal
    assert compared["transition"] == {
        "from_attempt": 1, "estimate_delta": {"max_tokens_for_model": -4096},
        "block_changes": {"messages": {"removed": 2}, "tools": {"schema_changed": 1}},
        "source_count_delta": {"tool_exchange": -2},
    }
    assert "input" not in unavailable and "transition" not in new_baseline
    bounded = context_progression(capture, last=3)
    assert bounded["omitted_prefix"] == 2 and bounded["attempts"] == result["attempts"][2:]
    serialized = json.dumps(result)
    assert all(key not in serialized for key in ("context_manifest", "fingerprint\"", "c" * 32, "d" * 32))


def test_cross_capture_diff_reports_observations_without_claiming_equality(tmp_path):
    from wairu.cli.main import app

    first, second = tmp_path / "before run.jsonl", tmp_path / "after run.jsonl"
    write_context_trace(first, preparation=True)
    write_context_trace(second, preparation=True, run="e" * 32)
    runner = CliRunner()
    command = ["diff", str(first), "1", "2", "--against", str(second)]
    result = runner.invoke(app, ["trace", *command])
    assert result.exit_code == 0, result.output
    comparison = json.loads(result.stdout)
    assert comparison["comparison"] == "cross_capture_structure"
    assert (comparison["before"]["capture_run"], comparison["after"]["capture_run"]) == ("f" * 32, "e" * 32)
    assert comparison["messages"]["before"]["labels"] == {"assistant": 1, "tool": 1}
    assert comparison["messages"]["before"]["native_pairs_observed"] == 1
    assert comparison["messages"]["after"]["labels"] == {}
    assert comparison["tools"]["before"]["labels"] == comparison["tools"]["after"]["labels"] == {"read_file": 1}
    assert "changes" not in comparison["tools"] and "unchanged_matches" not in comparison["messages"]
    assert comparison["estimated_budget_changes"]["max_tokens_for_model"]["delta"] == -4096
    assert "c" * 32 not in result.stdout and "d" * 32 not in result.stdout

    tree = runner.invoke(app, ["trace", *command, "--tree"])
    assert tree.exit_code == 0, tree.output
    assert tree.stdout.strip() == inspect_trace_command(shlex.join(command))
    assert "content and schema equality unavailable" in tree.stdout
    assert "Omitted by history budget" in tree.stdout


def test_bounded_writer_keeps_base_evidence_when_handoff_preparation_is_too_large(tmp_path, monkeypatch):
    path = tmp_path / "handoff.jsonl"
    base = manifest(
        [[position, "assistant", f"{position:032x}", None, None] for position in range(1, 33)],
        [],
        budget={"max_tokens_for_model": 4096},
    )
    extension = {
        "source_counts": {"compacted_history": 1, "history": 31},
        "positions": ["compacted_history", *("history" for _ in range(31))],
        "changes": [["history_handoff", "history", 50]],
    }
    evidence = {**base, "preparation_v2": extension}
    validate_manifest(evidence)
    fields = {
        "attempt": 1, "phase": "adapter_entered", "streaming": False, "provider_request": "a" * 32,
        "provider_attempt": "b" * 32, "route_ordinal": 1, "observation_sequence": 1, "observed_ns": 1,
        "dropped_before": 0,
    }
    base_bytes = len(json.dumps({**fields, "context_manifest": base}, separators=(",", ":")))
    monkeypatch.setattr(trace, "_RECORD_LIMIT", base_bytes + 225)
    writer = trace.TraceRecorder(path, provider_attempts=True, trace_context=True)
    try:
        assert writer._event("provider.observation", **fields, context_manifest=evidence)
    finally:
        writer.close(0)
    _, observation, _ = [json.loads(line) for line in path.read_text().splitlines()]
    assert observation["context_manifest"] == base
    result = inspect_trace(path, include_context=True)
    assert result["provider_attempts"][0]["context_manifest"] == base
