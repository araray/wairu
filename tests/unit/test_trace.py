"""Failure and privacy boundaries of the local metadata recorder."""

import json
import threading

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
        for _ in range(10):
            sink.propose("private-tool-name")
    finally:
        gate.set()
        sink.close(0)
    info = inspect_trace(path)
    assert info["missing_events"] == 10 and info["closed"]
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
