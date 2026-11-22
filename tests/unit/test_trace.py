"""Failure and privacy boundaries of the local metadata recorder."""

import json
import threading
from types import SimpleNamespace

import pytest

from wairu.sessions.trace import TraceRecorder, inspect_trace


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


def write_provider_trace(path):
    recorder = TraceRecorder(path, provider_attempts=True)

    def backend(*, attempt_observer=None):
        pass

    def event(**changes):
        return SimpleNamespace(
            **{
                "request_id": "a" * 32, "attempt_id": "b" * 32, "ordinal": 1, "sequence": 1,
                "elapsed_ns": 0, "phase": "resolved", "streaming": False,
                "dropped_before": 0, "provider": "deepseek", "model": "review",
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
