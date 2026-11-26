"""Failure and privacy boundaries of the local metadata recorder."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from wairu.sessions.trace import TraceRecorder, inspect_trace
from wairu.sessions.trace_http import http_fields, validate_http_fields
from wairu.sessions.trace_provider import ProviderProjection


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


def write_provider_trace(path, *, turn_id=None, model="review"):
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
        with recorder.attempt(0, 0, 0):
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
