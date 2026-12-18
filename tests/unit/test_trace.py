"""Failure and privacy boundaries of the local metadata recorder."""

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from wairu.sessions.trace import TraceRecorder, inspect_trace
from wairu.sessions.trace_http import http_fields, validate_http_fields
from wairu.sessions.trace_provider import ProviderProjection


@pytest.mark.skipif(os.name != "posix", reason="directory modes require POSIX")
def test_worker_capture_explains_an_inadmissible_trace_directory(tmp_path):
    from wairu.sessions.trace_capture import operator_worker_capture

    existing = tmp_path / "existing traces"
    existing.mkdir()
    existing.chmod(0o755)
    with pytest.raises(ValueError, match="--trace-dir.*mode 0700") as error:
        operator_worker_capture(existing)
    assert str(existing) in str(error.value)
    assert existing.stat().st_mode & 0o777 == 0o755

    created = tmp_path / "new traces"
    capture = operator_worker_capture(created)
    assert capture.directory == created
    assert created.stat().st_mode & 0o777 == 0o700


def test_darwin_iteration_correlates_only_activity_in_its_observed_span(tmp_path):
    from wairu.sessions.trace_export import export_shareable_trace, read_trace_report

    path = tmp_path / "darwin.jsonl"
    capture = TraceRecorder(path, agent_turn=True, provider_attempts=True, darwin_timeline=True)
    mark = capture.mark_darwin_iteration()
    with capture.attempt(1, 0, 0, darwin_phase="think"):
        pass
    call = capture.propose("private-tool-name")
    capture.tool_event("call.blocked", call)
    capture.darwin_update(mark, {"darwin_iteration": 1, "max_iterations": 4, "progress": 0.33,
                                 "status": "in_progress", "phase": "reflect", "is_final": False,
                                 "message": "private prompt summary"})
    with capture.attempt(2, 1, 0, darwin_phase="reflect"):
        pass
    capture.close(130)

    report = inspect_trace(path)
    timeline = report["darwin_timeline"]
    [row] = timeline["updates"]
    assert row["after_sequence"] == 1 and row["sequence"] == 6
    assert row["attempts"] == [1] and row["calls"] == [call]
    assert row["progress_percent"] == 33 and timeline["unassigned_activity"] == 1
    assert "private" not in path.read_text()
    shareable = tmp_path / "shareable.jsonl"
    export_shareable_trace(path, shareable)
    portable = read_trace_report(shareable)
    assert portable["kind"] == "darwin" and portable["darwin_timeline"] == timeline

    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[5]["phase"] = "leaked action text"
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Invalid Darwin iteration observation"):
        inspect_trace(invalid)


def test_darwin_host_stop_survives_trace_backpressure_and_round_trip(tmp_path, monkeypatch):
    from wairu.sessions.trace_export import export_shareable_trace, read_trace_report

    gate = threading.Event()
    write = TraceRecorder._write

    def delayed(recorder):
        gate.wait(3)
        write(recorder)

    monkeypatch.setattr(TraceRecorder, "_write", delayed)
    source = tmp_path / "stopped.jsonl"
    capture = TraceRecorder(source, capacity=2, agent_turn=True, provider_attempts=True, darwin_timeline=True)
    try:
        with capture.attempt(1, 0, 0, darwin_phase="think"):
            capture.propose("private-tool")
        capture.darwin_stop("deadline")
        capture.darwin_stop("model_attempt_limit")
    finally:
        gate.set()
        capture.close(1)

    native = inspect_trace(source)
    timeline = native["darwin_timeline"]
    stop = timeline["host_stop"]
    assert stop["after_sequence"] == 1 and stop["reason"] == "deadline"
    assert not timeline["updates"] and stop["attempts"] == [1]
    assert native["missing_events"] > 0 and native["counts"]["darwin.stopped"] == 1
    exported = tmp_path / "stopped-shareable.jsonl"
    export_shareable_trace(source, exported)
    assert read_trace_report(exported)["darwin_timeline"] == timeline

    records = [json.loads(line) for line in source.read_text().splitlines()]
    records[-2]["reason"] = ["private error from the provider"]
    invalid = tmp_path / "invalid-stop.jsonl"
    invalid.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Invalid Darwin host stop observation"):
        inspect_trace(invalid)


def test_darwin_circuit_breaker_cause_survives_shareable_trace(tmp_path):
    from wairu.sessions.trace_darwin import format_darwin_timeline
    from wairu.sessions.trace_export import export_shareable_trace, read_trace_report

    source = tmp_path / "breaker.jsonl"
    capture = TraceRecorder(source, agent_turn=True, provider_attempts=True, darwin_timeline=True)
    capture.darwin_update(capture.mark_darwin_iteration(), {
        "darwin_iteration": 3, "max_iterations": 8, "progress": 0.0, "status": "stopped",
        "phase": "update", "is_final": True, "termination_reason": "circuit_breaker",
        "stop_reason": "progress_stall", "message": "private details",
    })
    capture.close(1)
    timeline = inspect_trace(source)["darwin_timeline"]
    [terminal] = timeline["updates"]
    assert terminal["reason"] == "circuit_breaker" and terminal["breaker_reason"] == "progress_stall"
    assert "progress stalled" in format_darwin_timeline(timeline)
    assert "private details" not in source.read_text()
    shareable = tmp_path / "shared.jsonl"
    export_shareable_trace(source, shareable)
    assert read_trace_report(shareable)["darwin_timeline"] == timeline

    records = [json.loads(line) for line in source.read_text().splitlines()]
    records[-2]["breaker_reason"] = "private details"
    source.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Invalid Darwin circuit breaker observation"):
        inspect_trace(source)


def test_live_and_saved_http_observations_enforce_the_same_field_allowlist():
    observation = {
        "request_id": "a" * 32, "attempt_id": "b" * 32, "sequence": 1, "dropped_before": 0,
        "elapsed_ns": 10, "exchange": 1, "phase": "request", "endpoint": "chat_completions",
    }
    fields = http_fields(SimpleNamespace(**observation, private_headers={"Authorization": "fixture"}))
    assert "private_headers" not in fields
    assert validate_http_fields({**fields, "kind": "provider.transport", "attempt": 1}) == fields
    with pytest.raises(ValueError, match="observation boundary"):
        http_fields(SimpleNamespace(**observation, status_code=200))
    with pytest.raises(ValueError, match="observation boundary"):
        validate_http_fields({**fields, "status_code": 200})


def test_lagging_writer_accounts_for_each_dropped_event(tmp_path, monkeypatch):
    gate = threading.Event()
    write = TraceRecorder._write

    def delayed(recorder):
        gate.wait(3)
        write(recorder)

    monkeypatch.setattr(TraceRecorder, "_write", delayed)
    path = tmp_path / "trace"
    sink = TraceRecorder(path, capacity=1)
    try:
        head = inspect_trace(path)
        assert head["counts"] == {"run.started": 1} and not head["closed"]
        for _ in range(10):
            sink.propose("private-tool-name")
    finally:
        gate.set()
        sink.close(0)
    info = inspect_trace(path)
    assert info["missing_events"] == 9 and info["closed"]
    assert info["counts"]["call.proposed"] == 1
    assert "private-tool-name" not in path.read_text()
    with pytest.raises(FileExistsError):
        TraceRecorder(path)


async def test_cancelling_async_trace_close_keeps_the_original_footer(tmp_path, monkeypatch):
    gate = threading.Event()
    original = TraceRecorder._write

    def delayed(recorder):
        gate.wait(5)
        original(recorder)

    monkeypatch.setattr(TraceRecorder, "_write", delayed)
    path = tmp_path / "trace"
    sink = TraceRecorder(path)
    sink.propose("read_file")
    close = asyncio.create_task(sink.aclose(130))
    try:
        await asyncio.sleep(0)
        assert not close.done()
        assert not inspect_trace(path)["closed"]
        close.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close
    finally:
        gate.set()
        await asyncio.wait_for(sink.aclose(0), timeout=3)

    report = inspect_trace(path)
    assert report["closed"] and report["exit_code"] == 130
    assert report["counts"]["run.closed"] == 1
    assert report["counts"]["call.proposed"] == 1


async def test_async_metadata_close_finishes_with_a_busy_default_executor(tmp_path):
    loop = asyncio.get_running_loop()
    release = threading.Event()
    path = tmp_path / "trace"
    with ThreadPoolExecutor(max_workers=1) as executor:
        loop.set_default_executor(executor)
        busy = loop.run_in_executor(None, release.wait, 5)
        try:
            sink = TraceRecorder(path)
            await asyncio.wait_for(sink.aclose(0), timeout=2)
            assert not busy.done()
        finally:
            release.set()
            await busy
    assert inspect_trace(path)["closed"]


def test_interrupted_trace_exposes_incomplete_capture(tmp_path):
    path = tmp_path / "trace"
    sink = TraceRecorder(path)
    sink.close(0)
    rows = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(rows[0] + rows[1][:8])
    info = inspect_trace(path)
    assert info["closed"] is False and info["counts"] == {"run.started": 1}
    end = json.loads(rows[1])
    end["seq"] += 1
    path.write_bytes(rows[0] + json.dumps(end).encode() + b"\n")
    with pytest.raises(ValueError, match="drop count"):
        inspect_trace(path)


@pytest.mark.parametrize("surplus", [{"proposal_sequence": 11}, {"tool": "private-tool"}, {"effect_sequence": 4}])
def test_tool_links_require_safe_labels_and_ordered_journal_cursors(tmp_path, surplus):
    path = tmp_path / "trace"
    recorder = TraceRecorder(path, turn_id="a" * 32, provider_attempts=True)
    try:
        call = recorder.propose("private-tool")
        recorder.tool_event("effect.failed", call, journal_seq=11, step=0, tool="private-tool",
                            proposal_sequence=4, approval_sequence=6, effect_sequence=7)
    finally:
        recorder.close(0)
    [link] = inspect_trace(path)["effect_links"]
    assert link["tool"] == "other"
    assert "private-tool" not in path.read_text()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in rows if row["kind"] == "effect.failed").update(surplus)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="cursor for a tool link|tool link label"):
        inspect_trace(path)


def test_conflicting_completion_links_still_rejected(tmp_path):
    path = tmp_path / "trace"
    recorder = TraceRecorder(path, turn_id="a" * 32, provider_attempts=True)
    try:
        call = recorder.propose("patch_file")
        scope = {"journal_seq": 10, "step": 0, "tool": "patch_file", "proposal_sequence": 4, "effect_sequence": 7}
        recorder.tool_event("effect.succeeded", call, **scope)
        recorder.tool_event("effect.failed", call, **scope)
        recorder.receipt("effect.reconciled", 10)
    finally:
        recorder.close(0)
    with pytest.raises(ValueError, match="Conflicting tool links"):
        inspect_trace(path)


def write_provider_trace(path, *, turn_id=None, model="review", model_start=None):
    recorder = TraceRecorder(path, provider_attempts=True, turn_id=turn_id)

    def backend(*, attempt_observer=None):
        pass

    def event(**changes):
        return SimpleNamespace(
            **{
                "request_id": "a" * 32, "attempt_id": "b" * 32, "ordinal": 1, "sequence": 1,
                "elapsed_ns": 0, "phase": "resolved", "streaming": False,
                "dropped_before": 0, "provider": "deepseek", "model": model,
                "configured_instance": "review-seat", "requested_pool": "daily",
                "payload": "private and unrecognized", **changes,
            }
        )

    try:
        with recorder.bind_context_sequences(None, None, model_start=model_start), recorder.attempt(0, 0, 0):
            observe = recorder.provider_options(backend)["attempt_observer"]
            assert observe(event())
            assert observe(event(sequence=3, phase="finished", outcome="failed", elapsed_ns=1000,
                                 dropped_before=1, status_code=429, destination_revision="e" * 64))
            assert observe(event(attempt_id="c" * 32, ordinal=2, sequence=4, elapsed_ns=2000, dropped_before=1,
                                 configured_instance="fallback-seat", provider="kimi"))
    finally:
        recorder.close(0)


def test_provider_projection_preserves_gaps_and_incomplete_attempts(tmp_path):
    path = tmp_path / "provider.jsonl"
    write_provider_trace(path)
    assert "private and unrecognized" not in path.read_text()
    captured = inspect_trace(path)
    failed, unconfirmed = captured["provider_attempts"]
    assert captured["provider_capture"] == {"missing_observations": 1, "unavailable_calls": []}
    assert failed["outcome"] == "failed" and failed["status_code"] == 429
    assert failed["destination_revision"] == "e" * 64
    assert failed["duration_ns"] == 1000 and failed["finished"]
    assert unconfirmed["outcome"] == "unconfirmed" and not unconfirmed["finished"]
    assert unconfirmed["duration_ns"] is None

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in rows if row["kind"] == "provider.observation")["model"] = "https://invalid/credential"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid provider route label"):
        inspect_trace(path)


def test_trace_timing_counts_overlapping_windows_and_explicit_gaps(tmp_path):
    import shlex

    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace_command
    from wairu.sessions.trace_export import export_shareable_trace
    from wairu.sessions.trace_timing import inspect_trace_timing

    ms = 1_000_000
    base = {"schema": "wairu.trace.v3", "run": "a" * 32}
    provider = {
        "provider_request": "b" * 32, "provider_attempt": "c" * 32, "route_ordinal": 1,
        "dropped_before": 0, "streaming": False, "attempt": 1,
    }
    rows = [
        (1, 0, "run.started", {}),
        (2, 10, "attempt.started", {"attempt": 1}),
        (3, 20, "provider.observation", {**provider, "observation_sequence": 1, "observed_ns": 0,
                                        "phase": "adapter_entered"}),
        (4, 60, "provider.observation", {**provider, "observation_sequence": 2, "observed_ns": 40 * ms,
                                        "phase": "finished", "outcome": "returned"}),
        (5, 70, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": 50 * ms}),
        (6, 80, "effect.started", {"call": 1, "tool": "read_file_lines"}),
        (7, 90, "effect.started", {"call": 2, "tool": "read_file_lines"}),
        (8, 120, "effect.succeeded", {"call": 1}),
        (9, 130, "effect.succeeded", {"call": 2}),
        (10, 140, "approval.requested", {"call": 3, "tool": "patch_file"}),
        (11, 170, "approval.denied", {"call": 3}),
        (12, 180, "effect.started", {"call": 4}),
        (14, 200, "effect.failed", {"call": 4}),
        (15, 210, "attempt.started", {"attempt": 2}),
        (16, 250, "run.closed", {"dropped": 1}),
    ]
    lines = [json.dumps({**base, "seq": seq, "elapsed_ns": elapsed * ms, "kind": kind, **fields}) + "\n"
             for seq, elapsed, kind, fields in rows]
    path = tmp_path / "measured run.jsonl"
    path.write_text("".join(lines))
    cli = CliRunner().invoke(app, ["trace", "timing", str(path)])
    assert cli.exit_code == 0, (cli.output, cli.exception)
    report = json.loads(cli.stdout)
    assert report["capture_span_ns"] == 250 * ms and report["missing_events"] == 1
    assert report["observed_wall_ns"] == 140 * ms and report["outside_measured_windows_ns"] == 110 * ms
    categories = report["categories"]
    tools = categories["tool_invocation"]
    assert (tools["wall_ns"], tools["sum_ns"], tools["measured"], tools["unmeasured"]) == (50 * ms, 80 * ms, 2, 1)
    assert categories["model_request"]["wall_ns"] == 60 * ms and categories["model_request"]["unmeasured"] == 1
    assert categories["first_stream_text"]["wall_ns"] == 40 * ms
    assert categories["first_stream_text"]["longest"][0]["end_ns"] == 50 * ms
    assert categories["provider_adapter"]["wall_ns"] == 40 * ms and categories["approval_wait"]["wall_ns"] == 30 * ms
    assert tools["longest"][0]["reference"] == "Tool call 1 · read_file_lines"
    text = inspect_trace_command(f"timing {shlex.quote(str(path))}")
    assert "Tool invocations · 50.0 ms wall · 80.0 ms combined" in text

    shareable = tmp_path / "summary.jsonl"
    export_shareable_trace(path, shareable)
    assert "first_stream_text_at_ns" not in shareable.read_text()
    with pytest.raises(ValueError, match="original private capture"):
        inspect_trace_timing(shareable)
    path.write_text("".join(lines[:-1]))
    interrupted = inspect_trace_timing(path)
    assert not interrupted["capture_closed"] and interrupted["capture_span_ns"] is None
    assert interrupted["outside_measured_windows_ns"] is None and interrupted["observed_wall_ns"] == 140 * ms
    invalid = {**json.loads(lines[4]), "first_stream_text_at_ns": 8 * ms}
    path.write_text("".join([*lines[:4], json.dumps(invalid) + "\n", *lines[5:]]))
    assert inspect_trace_timing(path)["categories"]["first_stream_text"]["unmeasured"] == 1
    backwards = {**json.loads(lines[-1]), "elapsed_ns": 100 * ms}
    path.write_text("".join(lines[:-1]) + json.dumps(backwards) + "\n")
    with pytest.raises(ValueError, match="elapsed clock moved backwards"):
        inspect_trace_timing(path)


def test_trace_timing_pairs_model_return_with_the_first_observed_tool_proposal(tmp_path):
    from wairu.sessions.trace_timing import format_trace_timing, inspect_trace_timing

    base = {"schema": "wairu.trace.v3", "run": "a" * 32}
    rows = [
        (1, 0, "run.started", {}),
        (2, 10, "attempt.started", {"attempt": 1}),
        (3, 20, "attempt.returned", {"attempt": 1}),
        (4, 50, "call.proposed", {"attempt": 1, "call": 1, "tool": "read_file_lines"}),
        (5, 60, "call.proposed", {"attempt": 1, "call": 2, "tool": "read_file_lines"}),
        (6, 70, "attempt.started", {"attempt": 2}),
        (7, 80, "attempt.returned", {"attempt": 2}),
        (9, 100, "call.proposed", {"attempt": 2, "call": 3, "tool": "read_file_lines"}),
        (10, 110, "run.closed", {"dropped": 1}),
    ]
    path = tmp_path / "proposal.jsonl"
    path.write_text("".join(
        json.dumps({**base, "seq": seq, "elapsed_ns": ms * 1_000_000, "kind": kind, **fields}) + "\n"
        for seq, ms, kind, fields in rows
    ))

    report = inspect_trace_timing(path)
    phase = report["categories"]["reply_to_tool_proposal"]
    assert phase["measured"] == phase["unmeasured"] == 1
    assert phase["wall_ns"] == phase["sum_ns"] == 30_000_000
    [first] = phase["longest"]
    assert first["reference"] == "Host attempt 1" and first["end_ns"] == 50_000_000
    assert "Model return to first tool proposal · 30.0 ms wall" in format_trace_timing(report)


@pytest.mark.asyncio
async def test_recorded_model_receipt_timing_measures_sql_and_omits_grouped_commit_details(tmp_path):
    import time

    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.trace_export import export_shareable_trace
    from wairu.sessions.trace_timing import inspect_trace_timing

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "", "coding")
    path = tmp_path / "private.jsonl"
    capture = TraceRecorder(path, turn_id=writer.id)

    with capture.attempt(0, 0, 0):
        pass
    with journal.measure_append() as marks:
        start = time.monotonic_ns()
        sequence = await writer.record(
            "first", "attempt.settled", {"text": "private reply"},
            before_insert=lambda _db: time.sleep(0.02),
        )
    capture.model_settlement(0, sequence, recovered=False, confirmation=None,
                             receipt=(start, time.monotonic_ns()), marks=marks)
    with journal.batch_appends(2), journal.measure_append() as marks:
        start = time.monotonic_ns()
        sequence = await writer.record("second", "attempt.reconciled", {})
    capture.model_settlement(1, sequence, recovered=True, confirmation=None,
                             receipt=(start, time.monotonic_ns()), marks=marks)
    capture.close(0)

    timing = inspect_trace_timing(path)["categories"]
    assert timing["model_receipt"]["measured"] == 2
    assert timing["reply_before_receipt"]["measured"] == 1
    assert timing["journal_insert"]["measured"] == 1
    assert timing["journal_insert"]["sum_ns"] >= 20_000_000
    assert timing["journal_commit"]["measured"] == timing["journal_queue"]["measured"] == 1
    assert any("recovered" in row["reference"] for row in timing["model_receipt"]["longest"])
    assert "private reply" not in path.read_text()
    export = tmp_path / "shareable.jsonl"
    export_shareable_trace(path, export)
    assert all(word not in export.read_text() for word in ('"windows"', '"journal_seq"', '"journal_commit"'))

    capture_rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = next(row for row in capture_rows if row["kind"] == "model.settlement")
    first["windows"]["journal_commit"][1] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in capture_rows))
    with pytest.raises(ValueError, match="model settlement timing order"):
        inspect_trace_timing(path)


@pytest.mark.parametrize(("scope", "basis", "error"), [
    ({"participant": "seat", "seat": 1}, {}, "admission boundary"),
    ({"round": 3}, {}, "different source round"),
    ({}, {"source_seal_sequence": 6}, "input coverage"),
    ({}, {"ballots": [{"seat": 2, "state": "included"}, {"seat": 1, "state": "withheld"}]}, "ballot state"),
    ({}, {"ballots": [{"seat": 1, "state": "no_ballot"}, {"seat": 2, "state": "withheld"}]}, "no admitted ballot"),
    ({}, {"passages": [{"origin": "git", "start": 3, "end": 2}]}, "common passage"),
])
def test_invalid_facilitator_input_basis_is_rejected(tmp_path, scope, basis, error):
    path = tmp_path / "provider.jsonl"
    write_provider_trace(path)
    row = next(row for line in path.read_text().splitlines()
               if (row := json.loads(line))["kind"] == "provider.observation")
    row.update({"participant": "facilitator", "round": 2, "brief_revision": 1, **scope})
    row["facilitator_input_basis"] = {
        "facilitator_started_sequence": 6, "source_round": 1, "source_seal_sequence": 5,
        "system_origin": "facilitator_role", "ballot_count": 2,
        "ballots": [{"seat": 1, "state": "included"}, {"seat": 2, "state": "withheld"}],
        "passage_count": 1, "passages": [{"origin": "git", "start": 0, "end": 2}],
        **basis,
    }
    with pytest.raises(ValueError, match=error):
        ProviderProjection().accept(row)
