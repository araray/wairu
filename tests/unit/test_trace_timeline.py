"""Scope and evidence rules for the multi-capture journal timeline."""

import json
from types import SimpleNamespace

import pytest

from wairu.sessions.batch_patch import PATCH_OBSERVED
from wairu.sessions.journal import SessionJournal
from wairu.sessions.recorded_provider import _record
from wairu.sessions.trace import TraceRecorder, inspect_trace_command
from wairu.sessions.trace_catalog import remember_capture
from wairu.sessions.trace_export import export_shareable_trace, read_trace_report
from wairu.sessions.trace_links import _check_proposal, inspect_effect_link, select_effect_link
from wairu.sessions.trace_timeline import (
    focus_coding_timeline,
    format_timeline,
    format_timeline_entry,
    inspect_conversation_timeline,
    inspect_timeline,
    project_coding_timeline,
)


def _capture(path, turn, cursor=None, *, receipts=None):
    recorder = TraceRecorder(path, turn_id=turn, provider_attempts=True)
    try:
        if receipts is not None:
            remember_capture(receipts, path, recorder)
        recorder._event("attempt.started", attempt=1, **({"step": 0, "journal_seq": cursor} if cursor else {}))
        recorder._event(
            "provider.observation", attempt=1, phase="resolved", provider="fixture",
            provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
            route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
        )
        return recorder.capture_identity()[0]
    finally:
        recorder.close(0)


@pytest.fixture
def scoped_turn(tmp_path):
    turn = "a" * 32
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    common = {"stream": turn, "workspace": workspace, "parent": "private-parent", "category": "coding"}
    journal.append(**common, expected_tail=0, command="admit", kind="turn.opened",
                   body={"prompt": "private input", "parent_session": common["parent"]})
    journal.append(**common, expected_tail=1, command="request", kind="attempt.started", body={"step": 0})
    return turn, journal, workspace


def test_timeline_by_turn_discovers_bound_captures_and_keeps_the_journal(tmp_path, monkeypatch, scoped_turn):
    from typer.testing import CliRunner

    from wairu.cli.main import app

    turn, journal, workspace = scoped_turn
    owner = "private-parent"
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.sessions.trace_timeline.default_journal", lambda: journal)
    runner = CliRunner()
    command = ["trace", "timeline", "--turn", turn]
    bare = runner.invoke(app, command)
    assert bare.exit_code == 0, bare.output
    assert json.loads(bare.output)["captures"] == []
    assert len(json.loads(bare.output)["events"]) == 2

    receipts = SimpleNamespace(journal=journal, workspace=workspace, parent=owner, id=turn)
    first, replaced, missing = (tmp_path / name for name in ("still private.jsonl", "replaced.jsonl", "missing.jsonl"))
    _capture(first, turn, 2, receipts=receipts)
    replaced_id = _capture(replaced, turn, 2, receipts=receipts)
    missing_id = _capture(missing, turn, 2, receipts=receipts)
    replaced.rename(tmp_path / "original.jsonl")
    _capture(replaced, turn, 2)
    missing.unlink()

    result = runner.invoke(app, [*command, "--capture", str(first)])
    assert result.exit_code == 0, result.output
    timeline = json.loads(result.output)
    assert timeline["turn_id"] == turn
    assert len(timeline["captures"]) == 1
    assert timeline["events"][1]["observed_in"][0]["capture"] == 1
    assert timeline["catalog"] == {"truncated": False, "unavailable": [
        {"run": replaced_id, "state": "unavailable"}, {"run": missing_id, "state": "missing"},
    ]}
    assert str(tmp_path) not in result.output

    assert "registered captures unavailable" in inspect_trace_command(f"timeline --turn {turn}", conversation=owner)
    with pytest.raises(ValueError, match="Unknown recorded coding turn in this conversation"):
        inspect_trace_command(f"timeline --turn {turn}", conversation="other")
    with pytest.raises(ValueError, match="No open Wairu conversation"):
        inspect_trace_command(f"timeline --turn {turn}")
    foreign = tmp_path / "foreign.jsonl"
    _capture(foreign, "b" * 32, 2)
    result = runner.invoke(app, [*command, "--capture", str(foreign)])
    assert result.exit_code == 2 and "same recorded coding turn" in result.output


def test_darwin_timeline_uses_original_exit_checkpoint_and_safe_location_rows(tmp_path):
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.trace_darwin_turn import inspect_darwin_turn_timeline

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    turn = "b" * 32
    common = {"stream": turn, "workspace": workspace, "parent": "owner", "category": INTERACTIVE_DARWIN_RECORDING}
    route = FlyDarwinRoute("fixture", "model", "f" * 64)
    journal.append(**common, expected_tail=0, command="open", kind="darwin.opened",
                   body={"version": 1, "darwin_route": route.to_dict()})
    effect = {"id": "e" * 32, "tool": "run_command", "state": "failed", "reviewed_shell": True,
              "evidence": {"exit_code": 1, "timed_out": False},
              "compiler_locations": [{"path": "engine.cpp", "line": 7, "column": None}],
              "shell_feedback": {"stderr": "PRIVATE BUILD OUTPUT"}}
    journal.append(**common, expected_tail=1, command="exit", kind="darwin.checkpoint", body={"darwin_effect": effect})
    journal.append(**common, expected_tail=2, command="resume", kind="darwin.checkpoint",
                   body={"darwin_recovered_effects": [effect]})
    later = {**effect, "id": "f" * 32, "compiler_locations": [{"path": "/private.cpp", "line": 4, "column": 1}]}
    journal.append(**common, expected_tail=3, command="invalid-location", kind="darwin.checkpoint",
                   body={"darwin_effect": later})
    unknown = {**effect, "id": "a" * 32, "state": "unknown"}
    journal.append(**common, expected_tail=4, command="unknown", kind="darwin.checkpoint", body={"darwin_effect": unknown})
    report = inspect_darwin_turn_timeline(journal, workspace, turn, [], describe_http=None)
    opened, original, later = report["events"]
    assert opened["kind"] == "turn.opened"
    assert original["kind"] == "darwin.shell_exit" and original["recovered"]
    assert original["sequence"] == 2 and later["sequence"] == 4
    assert original["shell_exit"]["compiler_locations"] == effect["compiler_locations"]
    assert "compiler_locations" not in later["shell_exit"]
    assert "engine.cpp:7" in format_timeline(report)
    assert "PRIVATE BUILD OUTPUT" not in json.dumps(report) and "/private.cpp" not in json.dumps(report)


@pytest.mark.parametrize("same_iteration", [True, False])
def test_darwin_review_links_exact_decision_and_separates_capture_dispatch(same_iteration):
    from wairu.sessions.darwin_tool_lineage import DarwinToolLineage
    from wairu.sessions.journal import contract_digest

    original, resumed = "a" * 32, "b" * 32
    action = {"id": "tool-wire-id", "name": "patch_file", "arguments": {"path": "private source.py"}}
    proposal = {"action": action, "iteration": 8, "session_id": "session"}
    review = {"act": {**proposal, "iteration": 8 if same_iteration else 9}, "decision": "waiting"}
    recording = SimpleNamespace(extra={"pending_native_decision": {"proposal": proposal, "attempt": 3}},
                                attempts={3: {"phase": "think", "outcome": "completed"}}, attempt_sequences={3: 6})
    lineage = DarwinToolLineage()
    lineage.observe(7, {"pending_approval": review, "darwin_review_trace": {"run": original, "call": 1}}, recording)
    recording.extra = {"pending_approval": review}
    lineage.observe(10, {"darwin_review_trace": {"run": resumed, "call": 1}}, recording)
    signature = contract_digest({"tool": action["name"], "arguments": action["arguments"]})
    lineage.observe(11, {"pending_approval": None, "darwin_effect": {
        "id": "effect", "tool": action["name"], "state": "started", "signature": signature,
        "trace_call": {"run": resumed, "call": 1},
    }}, recording)
    origin = {"review_at": 7, **({"model_call": 3, "attempt_at": 6} if same_iteration else {})}
    assert lineage.trace_link(original, 1, "patch_file") == origin
    assert lineage.trace_link(original, 1, "patch_file", effect=True) == {}
    assert lineage.trace_link(resumed, 1, "patch_file", effect=True) == {**origin, "effect_at": 11, "effect": "effect"}
    assert lineage.trace_link(resumed, 1, "edit_file", effect=True) == {}


def test_timeline_requires_one_turn_and_canonical_workspace(tmp_path, scoped_turn):
    turn, journal, workspace = scoped_turn
    first, foreign = tmp_path / "first.jsonl", tmp_path / "foreign.jsonl"
    _capture(first, turn, 2)
    _capture(foreign, "b" * 32, 2)
    with pytest.raises(ValueError, match="same recorded coding turn"):
        inspect_timeline([first, foreign], journal=journal, workspace=workspace)
    with pytest.raises(ValueError, match="Unknown stream in this workspace"):
        inspect_timeline([first], journal=journal, workspace=str(tmp_path / "sibling"))
    with pytest.raises(ValueError, match="each trace capture once"):
        inspect_timeline([first, first], journal=journal, workspace=workspace)
    shareable = tmp_path / "shareable.jsonl"
    export_shareable_trace(first, shareable)
    with pytest.raises(ValueError, match="private traces"):
        inspect_timeline([shareable], journal=journal, workspace=workspace)
    assert "journal_seq" not in shareable.read_text()


def test_native_conversation_timeline_selects_pending_turn_and_projects_saved_provider_failure(
    tmp_path, monkeypatch, scoped_turn,
):
    turn, journal, workspace = scoped_turn
    owner = "private-parent"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.trace_timeline.default_journal", lambda: journal)
    _record(journal, workspace, turn, 2, {
        "step": 0, "attempt_sequence": 2, "observed_routes": 1,
        "routes": [{"instance": "fixture", "model": "team/chat", "outcome": "failed", "status_code": 401}],
    })
    common = {"workspace": workspace, "category": "coding", "parent": owner}
    journal.append(**common, stream=turn, expected_tail=2, command="blocked", kind="recovery.blocked",
                   body={"state": "provider_key_rejected", "detail": "private recovery details"})
    later = "b" * 32
    journal.append(**common, stream=later, expected_tail=0, command="admit", kind="turn.opened",
                   body={"parent_session": owner, "prompt": "private input"})
    journal.append(**common, stream=later, expected_tail=1, command="close", kind="turn.closed", body={})

    report = inspect_conversation_timeline(owner)
    assert report["turn_id"] == turn and report["captures"] == []
    assert report["events"][focus_coding_timeline(report)]["sequence"] == 2
    text = inspect_trace_command("", conversation=owner)
    assert "fixture:team/chat · failed · HTTP 401" in text
    assert "Recovery · provider key rejected" in text
    assert all(private not in text for private in ("private recovery", "private input", owner))
    with pytest.raises(ValueError, match="No recorded coding turns in this conversation"):
        inspect_conversation_timeline("other")

    journal.append(**common, stream=turn, expected_tail=3, command="close", kind="turn.closed", body={})
    assert inspect_conversation_timeline(owner)["turn_id"] == later


async def test_native_timeline_refresh_keeps_request_selected_after_new_capture(tmp_path, monkeypatch, scoped_turn):
    pytest.importorskip("avui")
    from wairu.tui.trace_timeline_view import TraceTimelineView

    turn, journal, workspace = scoped_turn
    owner = "private-parent"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.trace_timeline.default_journal", lambda: journal)
    before = inspect_conversation_timeline(owner)

    async def refresh():
        return inspect_conversation_timeline(owner)

    view = TraceTimelineView(before, lambda: None, selected=1, refresh=refresh)
    receipts = SimpleNamespace(journal=journal, workspace=workspace, parent=owner, id=turn)
    _capture(tmp_path / "new.jsonl", turn, 2, receipts=receipts)
    journal.append(stream=turn, workspace=workspace, parent=owner, category="coding", expected_tail=2,
                   command="blocked", kind="recovery.blocked", body={"state": "provider_key_rejected"})
    await view._refresh()
    assert view.count == 4 and view.report["journal_tail"] == 3
    assert view.selection.cursor_key == 2
    assert view.report["events"][view.selection.cursor_key - len(view.report["captures"])]["sequence"] == 2


def test_timeline_labels_mixed_feedback_and_keeps_result_content_private():
    feedback = {"private-file-call": "private excerpt", "private-shell-call": "private log"}
    projected = sum(len(content) for content in feedback.values())
    body = {"step": 1, "original_bytes": 12000, "projected_bytes": projected, "feedback": feedback,
            "saved_text_calls": ["private-file-call"]}
    entries, _, _ = project_coding_timeline([
        {"seq": 5, "kind": "feedback.offloaded", "body": body},
        {"seq": 6, "kind": "feedback.offloaded", "body": {**body, "original_bytes": True}},
    ])
    expected = {"original_bytes": 12000, "projected_bytes": projected, "projected_results": 2,
                "file_results": 1, "shell_results": 1}
    assert entries[5]["feedback_offload"] == expected
    assert "feedback_offload" not in entries[6]
    rendered = format_timeline_entry(entries[5])
    assert "File and shell feedback offloaded" in rendered
    assert f"12,000 → {projected:,} bytes · 1 file result · 1 shell result" in rendered
    assert "private" not in json.dumps(entries) + rendered


@pytest.mark.parametrize("field", ["handoff", "active_handoff"])
def test_timeline_combined_retry_reports_both_projections_without_content(field):
    entries, _, _ = project_coding_timeline([
        {"seq": 4, "kind": "attempt.context_rejected", "body": {"step": 2, "request_not_sent": True}},
        {"seq": 5, "kind": "context.retry.prepared", "body": {
            "step": 2, "rejection_sequence": 4, field: {"source_ids": ["one", "two"], "text": "private history"},
            "feedback": {"call": "private tool feedback"},
        }},
    ])
    projection = "active_history" if field == "active_handoff" else "history"
    assert entries[5]["rejection_sequence"] == 4
    assert entries[5]["context_retry"] == {"projection": projection, "source_messages": 2, "tool_results": 1}
    assert "private" not in json.dumps(entries) + format_timeline_entry(entries[5])


def test_timeline_distinguishes_counted_input_from_the_local_estimate():
    from wairu.sessions.context_retry_evidence import measured_native_context_excess

    proof = {"api": "responses", "provider": "openai", "input_tokens": 80, "input_limit": 100,
             "input_bytes": 200, "counted_input_tokens": 140, "context_window": 200, "reserved_tokens": 100}
    body = {"step": 2, "request_not_sent": True, "rejection": proof}
    entries, _, _ = project_coding_timeline([
        {"seq": 4, "kind": "attempt.context_rejected", "body": body},
        {"seq": 5, "kind": "attempt.context_rejected", "body": {**body, "request_not_sent": False}},
    ])
    assert measured_native_context_excess(body) == 40
    assert entries[4]["context_rejection"]["counted_input_tokens"] == 140
    assert "counted_input_tokens" not in entries[5]["context_rejection"]
    rendered = format_timeline_entry(entries[4])
    assert "80 estimated input tokens" in rendered and "140 provider-counted input tokens" in rendered


def test_native_timeline_measures_linked_approval_and_invocation_boundaries():
    tool = {"id": "wire", "name": "run_command"}
    call = {"step": 0, "call_id": "wire"}
    rows = [
        ("attempt.settled", "00", {"step": 0, "calls": [tool]}),
        ("approval.requested", "01", call),
        ("approval.decided", "04", {**call, "approved": True}),
        ("effect.started", "05", call),
        ("tool.result", "07", {**call, "executed": True, "result": {
            "call_id": "wire", "tool_name": "run_command", "success": True,
            "result": {"returncode": 7, "timed_out": False},
        }}),
    ]
    events, _, _ = project_coding_timeline(
        {"seq": seq, "kind": kind, "at": f"2026-11-26T12:00:{second}+00:00", "body": body}
        for seq, (kind, second, body) in enumerate(rows, 1)
    )
    assert events[3]["approval_request_sequence"] == 2 and events[3]["receipt_elapsed_us"] == 3_000_000
    assert events[5]["effect_start_sequence"] == 4 and events[5]["receipt_elapsed_us"] == 2_000_000


def test_timeline_hook_links_stay_with_the_same_proposal_and_phase():
    tool = {"id": "private-wire", "name": "run_command"}
    first = {"step": 0, "call_id": tool["id"]}
    second = {**first, "step": 1}
    outcome = {"allowed": False, "state": "nonzero", "elapsed_ns": 2_500_000, "exit_code": 7}
    rows = [
        ("attempt.settled", {"step": 0, "calls": [tool]}),
        ("effect.started", first),
        ("tool_hook.started", {**first, "phase": "pre_tool", "source_sequence": 2}),
        ("attempt.settled", {"step": 1, "calls": [tool]}),
        ("effect.started", second),
        ("tool_hook.started", {**second, "phase": "pre_tool", "source_sequence": 2}),
        ("tool_hook.settled", {**second, "phase": "pre_tool", "started_sequence": 3, "outcome": outcome}),
        ("tool_hook.started", {**second, "phase": "pre_tool", "source_sequence": 5}),
        ("tool_hook.settled", {**second, "phase": "post_tool", "started_sequence": 8, "outcome": outcome}),
        ("tool_hook.settled", {**second, "phase": "pre_tool", "started_sequence": 8,
                              "outcome": {**outcome, "stdout": "private-hook-output"}}),
        ("tool_hook.settled", {**second, "phase": "pre_tool", "started_sequence": 8, "outcome": outcome}),
    ]
    entries, related, tail = project_coding_timeline(
        ({"seq": seq, "kind": kind, "body": body} for seq, (kind, body) in enumerate(rows, 1)),
        needed={6, 7, 9, 10},
    )
    assert tail == 11 and not related
    assert list(entries) == [1, 2, 3, 4, 5, 8, 11]
    assert entries[3]["hook"]["state"] == "unconfirmed"
    assert entries[8]["hook"]["settled_sequence"] == 11
    assert entries[11]["hook"]["source_sequence"] == 5
    assert entries[11]["hook"]["started_sequence"] == 8
    rendered = json.dumps(entries)
    assert "private-wire" not in rendered and "private-hook-output" not in rendered


def test_timeline_preserves_routes_with_missing_or_mismatched_links(tmp_path, scoped_turn):
    turn, journal, workspace = scoped_turn
    valid, wrong, old = (tmp_path / name for name in ("valid.jsonl", "wrong.jsonl", "old.jsonl"))
    _capture(wrong, turn, 1)
    _capture(valid, turn, 2)
    _capture(old, turn)
    report = inspect_timeline([wrong, valid, old], journal=journal, workspace=workspace)
    [unbound_route] = report["captures"][0]["unlinked_routes"]
    assert report["captures"][2]["unlinked_routes"] == [unbound_route]
    assert report["captures"][0]["unavailable_links"][0]["journal_sequence"] == 1
    assert not report["captures"][2]["unavailable_links"]
    admitted, model = report["events"]
    assert "observed_in" not in admitted
    [observation] = model["observed_in"]
    assert observation["capture"] == 2 and observation["routes"] == [unbound_route]
    assert "private input" not in json.dumps(report) and "private-parent" not in json.dumps(report)
    assert "unavailable journal links" in format_timeline(report)


@pytest.mark.parametrize("case", ["single", "partial_batch", "wrong_tool"])
def test_old_paired_recovery_links_are_verified_once(tmp_path, scoped_turn, case):
    turn, journal, workspace = scoped_turn
    scope = {"stream": turn, "workspace": workspace, "parent": "private-parent", "category": "coding"}
    wire = "private-wire-id"
    if case == "partial_batch":
        name, completion, recovery = "patch_files", "effect.failed", PATCH_OBSERVED
        payload = {"status": "stopped", "files": [], "error": "The patch did not reach every post-image"}
        disposition = "Patch file states observed"
    else:
        name, completion, recovery = "patch_file", "effect.succeeded", "post_image_observed"
        payload = {"replaced": 1}
        disposition = "Approved post-image observed"
    proposal = journal.append(
        **scope, expected_tail=2, command="proposal", kind="attempt.settled",
        body={"step": 0, "calls": [{"id": wire, "name": name, "arguments": {"path": "private-file"}}]},
    )
    approval = journal.append(
        **scope, expected_tail=proposal, command="allow", kind="approval.decided",
        body={"step": 0, "call_id": wire, "approved": True},
    )
    started = journal.append(
        **scope, expected_tail=approval, command="effect", kind="effect.started",
        body={"step": 0, "call_id": wire},
    )
    settled = journal.append(
        **scope, expected_tail=started, command="result", kind="tool.result",
        body={"step": 0, "executed": True, "pending": None, "result": {
            "call_id": wire, "tool_name": name, "success": True, "result": payload, "recovery": recovery,
        }},
    )
    path = tmp_path / "old.jsonl"
    recorder = TraceRecorder(path, turn_id=turn, provider_attempts=True)
    try:
        call = recorder.propose(name)
        recorder.tool_event(completion, call, journal_seq=settled, step=0, tool="write_file" if case == "wrong_tool" else name,
                            proposal_sequence=proposal, approval_sequence=approval, effect_sequence=started)
        recorder.receipt("effect.reconciled", settled)
    finally:
        recorder.close(0)

    original = path.read_bytes()
    report = read_trace_report(path)
    link, = report["effect_links"]
    assert link == select_effect_link(report, str(settled))
    assert link["kind"] == "effect.reconciled" and link["legacy_completion_kind"] == completion
    timeline = inspect_timeline([path], journal=journal, workspace=workspace)
    row = next(item for item in timeline["events"] if item["sequence"] == settled)
    capture, = timeline["captures"]
    if case == "wrong_tool":
        assert "observed_in" not in row
        assert capture["unavailable_links"][0]["journal_sequence"] == settled
        with pytest.raises(ValueError, match="label differs"):
            inspect_effect_link(journal, workspace, turn, link)
    else:
        assert not capture["unavailable_links"]
        observation, = row["observed_in"]
        assert observation["kind"] == "effect.reconciled" and observation["disposition"] == disposition
        assert inspect_effect_link(journal, workspace, turn, link)["disposition"] == disposition
    assert wire not in json.dumps(timeline) and "private-file" not in json.dumps(timeline)
    assert path.read_bytes() == original


def test_capture_snapshot_preserves_the_complete_opened_prefix(tmp_path, scoped_turn):
    path = tmp_path / "growing.jsonl"
    _capture(path, scoped_turn[0], 2)
    tail = path.read_bytes().splitlines(keepends=True)[-1]
    extent = path.stat().st_size - len(tail) + 1
    with path.open("rb") as stream:
        snapshot = read_trace_report(stream, extent=extent)
        assert not stream.closed
    assert not snapshot["closed"]
    assert snapshot["counts"]["provider.observation"] == 1
    assert read_trace_report(path)["closed"]


@pytest.mark.parametrize("wrong", ["ordinal", "brief_revision", "attempt"])
def test_council_timeline_does_not_bind_a_route_to_a_mismatched_slot(tmp_path, wrong):
    journal = SessionJournal(tmp_path / "journal")
    workspace, council = str(tmp_path.resolve()), "a" * 32
    scope = {"stream": council, "workspace": workspace, "parent": "parent", "category": "council"}
    journal.append(**scope, expected_tail=0, command="open", kind="council.opened", body={
        "roster": [{"seat": "private lead"}, {"seat": "private other"}],
    })
    start = journal.append(**scope, expected_tail=1, command="start", kind="seat.started", body={
        "round": 1, "brief_revision": 1, "attempt": 1, "seat": "private lead",
    })
    trace = tmp_path / "council.jsonl"
    recorder = TraceRecorder(trace, council_id=council, provider_attempts=True)
    try:
        coords = {"round": 1, "brief_revision": 1, "ordinal": 1, "attempt": 1, wrong: 2}
        recorder._event("seat.started", **coords, journal_seq=start)
        recorder._event("provider.observation", participant="seat", round=1, brief_revision=1, seat=1, attempt=1,
                        phase="resolved", provider="fixture", provider_request="1" * 32, provider_attempt="2" * 32,
                        observation_sequence=1, route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False)
    finally:
        recorder.close(0)
    report = inspect_timeline([trace], journal=journal, workspace=workspace)
    [source] = report["captures"]
    assert source["unavailable_links"][0]["journal_sequence"] == start
    assert source["unlinked_routes"][0]["seat"] == 1
    assert "observed_in" not in report["events"][-1]
    assert "private lead" not in json.dumps(report)
    with pytest.raises(ValueError, match="Unknown stream in this workspace"):
        inspect_timeline([trace], journal=journal, workspace=str(tmp_path / "other-workspace"))
    another = tmp_path / "coding.jsonl"
    _capture(another, council, 2)
    with pytest.raises(ValueError, match="same recorded council"):
        inspect_timeline([trace, another], journal=journal, workspace=workspace)


def test_research_tool_link_preserves_legacy_masked_captures():
    calls = [{"id": "wire", "name": "research_collect"}]
    assert _check_proposal(calls, "wire", "research_collect") == "research_collect"
    assert _check_proposal(calls, "wire", "other") == "research_collect"
    with pytest.raises(ValueError, match="label differs"):
        _check_proposal(calls, "wire", "research_quote")
