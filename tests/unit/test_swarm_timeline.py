"""Scope and disclosure regressions for the swarm receipt timeline."""

import asyncio
import json

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_streams import RecordedWorker
from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_swarm_timeline, timeline_inbox_address
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_timeline import inspect_timeline


def test_worker_receipts_require_workspace_parent_and_deterministic_identity(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    batch = "b" * 32
    scope = {"workspace": "/local", "parent": "private-session"}
    worker = RecordedWorker(journal, scope["workspace"], scope["parent"], batch, 1, 1, 1, None, None)
    journal.append(**scope, stream=batch, category="swarm", expected_tail=0, command="open", kind="batch.opened",
                   body={"version": 1, "items": ["private assignment"]})
    journal.append(**scope, stream=batch, category="swarm", expected_tail=1, command="start", kind="member.started",
                   body={"ordinal": 1, "stream_origin": 1})
    opening = {
        "worker": {"batch": batch, "member": 1, "origin": 1, "iteration": 0, "route": None},
        "llmcore_session_id": worker.session,
        "prompt": "private worker input",
    }
    journal.append(workspace="/foreign", parent=scope["parent"], stream=worker.turn(0).id, category="swarm-turn",
                   expected_tail=0, command="open", kind="turn.opened", body=opening)
    journal.append(workspace=scope["workspace"], parent="other-parent", stream="o" * 32, category="swarm-turn",
                   expected_tail=0, command="open", kind="turn.opened", body=opening)

    with pytest.raises(ValueError, match="Unknown swarm in this workspace"):
        inspect_swarm_timeline(journal, "/foreign", batch)
    with pytest.raises(ValueError, match="Unknown member"):
        inspect_swarm_timeline(journal, "/local", batch, 2)
    report = inspect_swarm_timeline(journal, "/local", batch, 1)
    assert report["worker_events"] == []
    assert "No recorded worker turn receipts" in format_swarm_timeline(report)
    assert "private" not in json.dumps(report)

    journal.append(**scope, stream="f" * 32, category="swarm-turn", expected_tail=0,
                   command="open", kind="turn.opened", body=opening)
    with pytest.raises(ValueError, match="differs from its recorded identity"):
        inspect_swarm_timeline(journal, "/local", batch, 1)


def test_swarm_usage_lists_assignments_without_model_receipts_across_recovery(tmp_path):
    from wairu.sessions.swarm_usage import format_swarm_usage, read_swarm_usage

    journal = SessionJournal(tmp_path / "journal")
    batch = "b" * 32
    scope = {"workspace": str(tmp_path), "parent": "owner", "category": "swarm", "stream": batch}
    events = [
        ("batch.opened", {"version": 1, "items": ["review", "peer", "queued"]}),
        ("member.started", {"ordinal": 1}),
        ("member.result", {"ordinal": 2, "result": {"ok": True}}),
        ("batch.resumed", {"generation": 2, "ordinals": [1], "retry_unknown": True}),
        ("member.started", {"generation": 2, "ordinal": 1}),
        ("batch.closed", {"generation": 2, "state": "partial"}),
    ]
    for seq, (kind, body) in enumerate(events):
        journal.append(**scope, expected_tail=seq, command=str(seq), kind=kind, body=body)
        if kind == "member.started" and seq == 1:
            active = read_swarm_usage(journal, scope["workspace"], batch)
            assert active["usage_entries"] == 0
            assert active["assignments"] == {"started": 1, "queued": 2}

    final = read_swarm_usage(journal, scope["workspace"], batch)
    assert final["assignments"] == {"completed": 1, "superseded": 1, "unresolved": 2}
    selected = read_swarm_usage(journal, scope["workspace"], batch, member=1, generation=2, details=True)
    assert selected["assignments"] == {"unresolved": 1} and selected["attempts"] == []
    assert "Assignments · 1 closed without result" in format_swarm_usage(selected)
    assert "Worker tool results unavailable" in format_swarm_usage(selected)


def test_swarm_tool_results_follow_receipt_generations_and_report_partial_coverage(tmp_path):
    from wairu.sessions.file_publication import UNCONFIRMED_PUBLICATION
    from wairu.sessions.swarm_tool_activity import (
        valid_swarm_proposal_rejections,
        valid_swarm_tool_results,
    )
    from wairu.sessions.swarm_usage import format_swarm_usage, read_swarm_usage

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent, batch = str(tmp_path), "owner", "b" * 32
    worker = RecordedWorker(journal, workspace, parent, batch, 1, 1, 1, None, None)
    stream = worker.turn_id(0)
    sizes = {batch: 0, stream: 0}

    def append(target, kind, body):
        tail = sizes[target]
        journal.append(
            workspace=workspace, parent=parent, stream=target, category="swarm" if target == batch else "swarm-turn",
            expected_tail=tail, command=str(tail + 1), kind=kind, body=body,
        )
        sizes[target] += 1

    def result(step, call, name, payload, *, executed=True, pending=None, error=None):
        append(stream, "tool.result", {
            "step": step, "executed": executed, "pending": pending, "result": {
                "call_id": call, "tool_name": name, "success": executed and not error, "result": payload,
                **({"error_code": error} if error else {}),
            },
        })

    append(batch, "batch.opened", {"version": 1, "items": ["review", "legacy"]})
    append(batch, "member.started", {"ordinal": 1, "stream_origin": 1})
    append(batch, "member.started", {"ordinal": 2})
    append(stream, "turn.opened", {"worker": worker.turn_identity(0, None), "llmcore_session_id": worker.session})
    result(0, "reused-wire-id", "read_file_lines", {"lines": ["1| PRIVATE_SOURCE_TEXT"]})
    result(1, "reused-wire-id", "read_file_lines", {"error": "PRIVATE_READ_ERROR"})
    append(stream, "attempt.started", {"step": 2, "worker_generation": 1})
    append(stream, "attempt.settled", {
        "step": 2, "calls": [], "worker_usage": {"prompt_tokens": 18, "completion_tokens": 2},
        "tool_round_rejected": True, "tool_rejection": {
            "reason": "host_validation", "repair": True, "issue": {
                "code": "argument_schema", "call": 1, "tool": "read_file_ranges",
                "violations": [{"path": ["ranges", 0, "path"], "rule": "required"}],
            },
        },
    })
    before = read_swarm_usage(journal, workspace, batch, member=1, generation=1)
    assert before["tool_proposal_rejections"]["inline_repair_admissions"] == 0
    append(stream, "approval.decided", {"step": 4, "call_id": "held", "approved": False})
    append(batch, "batch.resumed", {"generation": 2, "ordinals": [1], "retry_unknown": True})
    append(batch, "member.started", {"generation": 2, "ordinal": 1, "stream_origin": 1})
    append(stream, "attempt.started", {"step": 3, "worker_generation": 2})
    append(stream, "attempt.reconciled", {
        "step": 3, "calls": [], "worker_usage": {"prompt_tokens": 18, "completion_tokens": 2},
        "tool_round_rejected": True, "tool_rejection": {"reason": "malformed", "repair": False},
    })
    result(4, "held", "run_command", None, executed=False)
    result(5, "awaiting", "read_file_lines", None, pending=True)
    result(5, "new-read", "read_file_lines", {"lines": ["1| another page"]})
    result(6, "edit", "patch_file", {"error": "PRIVATE_WRITE_STATE"}, error=UNCONFIRMED_PUBLICATION)

    report = read_swarm_usage(journal, workspace, batch)
    tools = report["tool_results"]
    assert valid_swarm_tool_results(tools)
    assert tools["coverage"] == {"started_assignments": 3, "assignments_with_journals": 2}
    assert tools["outcomes"] == {"succeeded": 2, "failed": 1, "denied": 1, "publication unconfirmed": 1}
    assert tools["by_tool"] == [
        {"tool": "patch_file", "outcomes": {"publication unconfirmed": 1}},
        {"tool": "read_file_lines", "outcomes": {"succeeded": 2, "failed": 1}},
        {"tool": "run_command", "outcomes": {"denied": 1}},
    ]
    assert "PRIVATE_" not in json.dumps(tools)
    assert "Worker journals · 2/3 started assignments" in format_swarm_usage(report)
    assert "read_file_lines · 2 succeeded · 1 failed" in format_swarm_usage(report)
    rejected = report["tool_proposal_rejections"]
    assert valid_swarm_proposal_rejections(rejected)
    assert rejected == {
        "count": 2, "inline_repair_admissions": 1, "by_reason": {"argument_schema": 1, "malformed": 1},
        "by_tool": [
            {"tool": "read_file_ranges", "reasons": {"argument_schema": 1}},
            {"tool": "unspecified", "reasons": {"malformed": 1}},
        ],
    }
    assert "Worker tool proposals rejected · 2 · inline repair admissions 1" in format_swarm_usage(report)
    for generation, outcomes in [(1, {"succeeded": 1, "failed": 1}),
                                 (2, {"denied": 1, "succeeded": 1, "publication unconfirmed": 1})]:
        selected = read_swarm_usage(journal, workspace, batch, member=1, generation=generation)["tool_results"]
        assert selected["coverage"] == {"started_assignments": 1, "assignments_with_journals": 1}
        assert selected["outcomes"] == outcomes
    legacy = read_swarm_usage(journal, workspace, batch, member=2)["tool_results"]
    assert legacy["coverage"] == {"started_assignments": 1, "assignments_with_journals": 0}
    assert legacy["outcomes"] == {}
    assert not valid_swarm_tool_results({**tools, "outcomes": {"succeeded": 1}})
    first = read_swarm_usage(journal, workspace, batch, member=1, generation=1)["tool_proposal_rejections"]
    second = read_swarm_usage(journal, workspace, batch, member=1, generation=2)["tool_proposal_rejections"]
    assert (first["count"], first["inline_repair_admissions"]) == (1, 1)
    assert (second["count"], second["inline_repair_admissions"]) == (1, 0)
    assert "tool_proposal_rejections" not in read_swarm_usage(journal, workspace, batch, member=2)
    assert not valid_swarm_proposal_rejections({**rejected, "inline_repair_admissions": 3})


def test_mixed_swarm_route_totals_keep_ledger_and_token_coverage_separate():
    from wairu.sessions.swarm_usage import summarize_swarm_attempts
    from wairu.sessions.usage import UsageRoute

    route = {"provider": "openrouter", "model": "team/model", "configured_instance": "gateway"}
    ledger = dict(route, source="ledger", state="unknown", usage=None, settled=None, held=40, unconfirmed_hold=40)
    buffered = dict(route, source="buffered_step", state="observed", usage={"input_tokens": 11, "output_tokens": 3})
    report = summarize_swarm_attempts([ledger, buffered, {"source": "buffered_step", "state": "unconfirmed", "usage": None}])
    totals = report["routes"][UsageRoute("openrouter", "team/model", "gateway")]
    assert (totals["usage_entries"], totals["usage_samples"], totals["ledger_entries"]) == (2, 1, 1)
    assert (totals["input_tokens"], totals["output_tokens"]) == (11, 3)
    assert totals["settled"] == 0 and totals["held"] == totals["unconfirmed_hold"] == 40
    assert report["routes"][None]["held"] is None


async def test_capture_routes_stay_with_the_generation_and_cursor_that_admitted_them(tmp_path, monkeypatch):
    from wairu.sessions.recorded_provider import _record
    from wairu.sessions.swarm_trace_watch import SwarmTraceWatch
    from wairu.sessions.trace_catalog import index_worker_capture

    journal = SessionJournal(tmp_path / "journal")
    batch = "b" * 32
    workspace = str(tmp_path)
    scope = {"workspace": workspace, "parent": "private-parent"}
    worker = RecordedWorker(journal, workspace, scope["parent"], batch, 1, 2, 1, None, None)
    stream = worker.turn_id(0)
    worker_scope = {"batch": batch, "member": 1, "origin": 1, "iteration": 0, "generation": 2, "after": 2}
    kept_body = tmp_path / "retained-body.jsonl"
    with pytest.raises(ValueError, match="provider tracing"):
        TraceRecorder(kept_body, turn_id=stream, worker=worker_scope, trace_http_bodies=1)
    assert not kept_body.exists()
    for sequence, (kind, body) in enumerate([
        ("batch.opened", {"version": 1, "items": ["private task"]}),
        ("member.started", {"ordinal": 1, "stream_origin": 1}),
        ("batch.resumed", {"generation": 2, "ordinals": [1], "retry_unknown": True}),
        ("member.started", {"generation": 2, "ordinal": 1, "stream_origin": 1}),
    ]):
        command = f"{body.get('generation', 1)}:start-1" if kind == "member.started" else str(sequence)
        journal.append(**scope, stream=batch, category="swarm", expected_tail=sequence, command=command,
                       kind=kind, body=body)
    journal.append(**scope, stream=stream, category="swarm-turn", expected_tail=0, command="open", kind="turn.opened",
                   body={"llmcore_session_id": worker.session, "worker": worker.turn_identity(0, None)})
    for generation in (1, 2):
        journal.append(**scope, stream=stream, category="swarm-turn", expected_tail=generation,
                       command=f"attempt-{generation}", kind="attempt.started",
                       body={"step": 0, "worker_generation": generation})
        number = generation + 1
        code = 429 if generation == 1 else 200
        _record(journal, workspace, stream, number, {
            "step": 0, "attempt_sequence": number, "observed_routes": 1,
            "routes": [{
                "instance": "fixture", "model": "model", "outcome": "failed" if code == 429 else "returned",
                "http": {"state": "observed", "missing": 0, "limited": False,
                         "exchanges": [{"exchange": 1, "status_code": code, "outcome": "eof"}]},
            }],
        }, category="swarm-turn")

    watched = []
    watch = SwarmTraceWatch(journal, workspace, batch, [1], watched.append)
    assert not watch.poll() and not watched

    async def capture(name, *, after, cursor, ordinal=1):
        path = tmp_path / name
        header = {**worker_scope, "member": ordinal, "after": after}
        recorder = TraceRecorder(path, turn_id=stream, worker=header, provider_attempts=True)
        try:
            await index_worker_capture(worker.turn(0), path, recorder, header)
            with recorder.bind_context_sequences(None, None, model_start=(0, cursor)), recorder.attempt(0, 0, 0):
                recorder._event(
                    "provider.observation", attempt=1, phase="resolved", provider="fixture",
                    provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
                    route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
                )
        finally:
            recorder.close(0)
        return path

    writes = []
    write_receipts = journal.write_receipts

    def measure_write(**options):
        writes.append(options)
        return write_receipts(**options)

    monkeypatch.setattr(journal, "write_receipts", measure_write)
    with journal.batch_appends(8):
        wrong_generation, wrong_member, predates_capture, valid = await asyncio.gather(
            capture("old-start.jsonl", after=1, cursor=2),
            capture("wrong-member.jsonl", after=2, cursor=3, ordinal=2),
            capture("old-cursor.jsonl", after=3, cursor=3),
            capture("fresh.jsonl", after=2, cursor=3),
        )
    assert len(writes) == 1
    assert not watch.poll(drain=True)
    sources = [row for row in watched if row["type"] == "watch.trace_state"]
    assert [row["path"] for row in sources] == [str(path) for path in (wrong_generation, predates_capture, valid)]
    observations = [row for row in watched if row.get("trace", {}).get("type") == "provider.observation"]
    assert [row["link"] for row in observations] == ["unavailable", "unavailable", "verified"]
    assert observations[-1]["attempt_at"] == 3 and observations[-1]["generation"] == 2
    count = len(watched)
    assert not watch.poll() and len(watched) == count
    report = inspect_swarm_timeline(journal, workspace, batch, captures=[wrong_generation, valid, predates_capture])
    assert [source["number"] for source in report["captures"]] == [1, 2, 3]
    assert [len(source["unlinked_routes"]) for source in report["captures"]] == [1, 0, 1]
    assert "observed_in" not in report["worker_events"][1]
    [observation] = report["worker_events"][2]["observed_in"]
    assert observation["capture"] == 2 and observation["routes"][0]["instance"] == "fixture"
    assert report["captures"][1]["batch_start_sequence"] == 4
    assert [entry["provider_diagnostics"]["routes"][0]["http"]["exchanges"][0]["status_code"]
            for entry in report["worker_events"][1:]] == [429, 200]
    assert "private" not in json.dumps(report)
    with pytest.raises(ValueError, match="differs from the admitted turn"):
        inspect_swarm_timeline(journal, workspace, batch, captures=[wrong_member])
    with pytest.raises(ValueError, match="each worker capture once"):
        inspect_swarm_timeline(journal, workspace, batch, captures=[valid, valid])
    with pytest.raises(ValueError, match="Use swarm timeline"):
        inspect_timeline([valid], journal=journal, workspace=workspace)
    portable = tmp_path / "portable.jsonl"
    export_shareable_trace(valid, portable)
    assert batch not in portable.read_text() and stream not in portable.read_text()
    with pytest.raises(ValueError, match="private traces"):
        inspect_swarm_timeline(journal, workspace, batch, captures=[portable])
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(valid.read_bytes())
    replacement.chmod(0o600)
    replacement.replace(valid)
    watched.clear()
    assert not SwarmTraceWatch(journal, workspace, batch, [1], watched.append).poll(drain=True)
    assert [row["state"] for row in watched if row.get("path") == str(valid)] == ["unavailable"]
    automatic = inspect_swarm_timeline(journal, workspace, batch, 1, recorded_captures=True)
    assert [(row["number"], row["path"]) for row in automatic["captures"]] == list(enumerate(
        map(str, [wrong_generation, predates_capture, valid]), 1,
    ))
    assert automatic["captures"][2]["source_state"] == "changed"
    assert [row["kind"] for row in automatic["worker_events"]] == [row["kind"] for row in report["worker_events"]]
    assert "observed_in" not in automatic["worker_events"][-1]
    assert not inspect_swarm_timeline(journal, workspace, batch, 1)["captures"]


@pytest.mark.parametrize("copied", [False, True], ids=["archived", "archived-and-copied"])
async def test_inbox_choice_returns_to_the_selected_lineage_event(monkeypatch, copied):
    pytest.importorskip("avui")
    from wairu.tui import trace_timeline_view

    monkeypatch.setattr(trace_timeline_view, "_PAGE_SIZE", 2)
    batch = "a" * 32
    receipts = [{"sequence": n, "batch_id": batch, "member": 1, "turn_id": "turn",
                 "attempt_sequence": n, "attempt_generation": 1} for n in (5, 7)]
    opening = {"sequence": 1, "kind": "turn.opened", "member": 1, "origin": 1, "iteration": 0}
    event = {**opening, "sequence": 2, "kind": "context.pressure", "archived_inputs": {
        "entries": receipts, "unavailable": False, "handoff_sequence": 4,
    }}
    if copied:
        receipts[1]["prefix_position"] = 3
        event.update(turn_id="turn", kind="turn.opened", copied_inputs={"entries": receipts[1:], "unavailable": False})
        event["archived_inputs"]["entries"] = receipts[:1]
        assert timeline_inbox_address(event, receipts[0])["handoff"] == 4
        address = timeline_inbox_address(event, receipts[1])
        assert address["prefix_position"] == 3 and "handoff" not in address
    report = {"schema": "wairu.swarm.lineage.v1", "captures": [], "positions": [{
        "batch_id": batch, "batch_events": [], "worker_events": [opening, event],
        "number": 1, "member": 1, "continued_from": None, "journal_tail": 1,
    }]}
    calls = []

    async def read(source_batch, selected, receipt):
        calls.append((source_batch, selected, receipt))
        return "Saved evidence\x1b[31m"

    view = trace_timeline_view.TraceTimelineView(report, lambda: None, selected=2, inbox_reader=read)
    assert view.selection.cursor_key == 2 and view.start == 2
    view._open_inbox()
    assert not calls and view.selection.cursor_key == 0
    view.selection.move_cursor(1)
    view.selection.activate_cursor()
    await view.inbox_load
    assert calls == [(batch, event, receipts[1])]
    assert "Saved evidence\\x1b[31m" in view.details.buffer.text
    if copied:
        assert "Copied inbox receipt" in view.details.buffer.text
    view._close_inbox()
    assert view.selection.cursor_key == 2 and view.start == 2
    assert ("Turn admitted" if copied else "History compaction decision") in view.details.buffer.text
    assert "Saved evidence" not in view.details.buffer.text
