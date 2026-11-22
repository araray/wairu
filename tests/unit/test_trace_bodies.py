"""Verify independent body retention reservations and byte-prefix integrity."""

import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.sessions import trace_bodies as bodies


def _wait_for(path):
    deadline = time.monotonic() + 3
    while not path.exists():
        assert time.monotonic() < deadline, path
        time.sleep(0.01)


def _send(writer, attempt, offset, data, outcome=None):
    writer.submit(SimpleNamespace(attempt_id=attempt, exchange=1, direction="response",
                                 offset=offset, data=data, outcome=outcome))


def test_two_live_writers_and_consecutive_prefix_on_queue_byte_pressure(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bodies, "_QUEUE_BYTES", 4)
    workspace = bodies._workspace_root(create=True)
    expiry = int(time.time()) + 60
    first = bodies.HttpBodyWriter(uuid4().hex, 1, 1, expiry)
    second = bodies.HttpBodyWriter(uuid4().hex, 1, 2, expiry)
    source = uuid4().hex
    try:
        for writer in (first, second):
            _wait_for(workspace / writer.run / "run.json")
            assert writer._thread.is_alive()
        assert bodies.prune_http_bodies() == {"remaining_runs": 2, "removed_runs": 0}
        _send(first, source, 0, b"AB")
        _send(first, source, 2, b"dropped")  # Always too large for the byte queue.
        _send(first, source, 9, b"CD")
        _send(first, source, 11, None, "eof")
        _send(second, source, 0, b"EF")
        _send(second, source, 2, None, "closed")
        name = bodies._body_name(source, 1, "response")
        _wait_for(workspace / first.run / name)
        _wait_for(workspace / second.run / name)
    finally:
        first.close()
        second.close()

    assert bodies._read_body(workspace / first.run / name, "response") == (
        {"retained": 2, "observed": 11, "outcome": "eof", "gap": "capture_gap"}, b"AB",
    )
    path = workspace / second.run / name
    assert bodies._read_body(path, "response") == (
        {"retained": 2, "observed": 2, "outcome": "closed", "gap": None}, b"EF",
    )
    with path.open("ab") as stream:
        stream.write(b"corrupt tail")
    with pytest.raises(ValueError, match="differ from their receipt"):
        bodies._read_body(path, "response")


def test_workspace_reservation_gives_back_unused_bytes_when_a_writer_closes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    allowance = bodies.RUN_LIMIT + bodies._MAX_BODIES * bodies._ROW_LIMIT
    monkeypatch.setattr(bodies, "WORKSPACE_LIMIT", allowance)
    workspace = bodies._workspace_root(create=True)
    expiry = int(time.time()) + 60
    active = bodies.HttpBodyWriter(uuid4().hex, 1, 1, expiry)
    try:
        _wait_for(workspace / active.run / "run.json")
        other = bodies.HttpBodyWriter(uuid4().hex, 1, 2, expiry)
        other.close()
        assert not other._thread.is_alive() and not (workspace / other.run).exists()
    finally:
        active.close()
    successor = bodies.HttpBodyWriter(uuid4().hex, 1, 3, expiry)
    try:
        _wait_for(workspace / successor.run / "run.json")
    finally:
        successor.close()
