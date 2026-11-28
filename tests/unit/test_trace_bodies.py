"""Verify independent body retention reservations and byte-prefix integrity."""

import json
import time
from threading import Event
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


def test_two_live_writers_and_consecutive_prefix_after_a_gap(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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


def test_stalled_disk_writer_keeps_concurrent_fragment_seals_within_the_run_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    publish = bodies._publish
    writing, release = Event(), Event()

    def stalled(path, receipt, data=b""):
        if path.suffix == ".body" and not writing.is_set():
            writing.set()
            assert release.wait(3)
        publish(path, receipt, data)

    monkeypatch.setattr(bodies, "_publish", stalled)
    initial = uuid4().hex
    attempts = [uuid4().hex for _ in range(12)]
    limit = 12 * 160 + 1
    monkeypatch.setattr(bodies, "RUN_LIMIT", limit)
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, int(time.time()) + 60)
    try:
        _send(writer, initial, 0, b"a")
        _send(writer, initial, 1, None, "eof")
        assert writing.wait(3)
        for offset in range(160):
            for attempt in attempts:
                _send(writer, attempt, offset, b"B")
        for attempt in attempts:
            _send(writer, attempt, 160, b"X")  # The shared byte reservation is fully used.
            _send(writer, attempt, 161, None, "eof")
    finally:
        release.set()
        writer.close()

    directory = bodies._workspace_root() / writer.run
    assert len(list(directory.glob("*.body"))) == 13
    for attempt in attempts:
        receipt, data = bodies._read_body(directory / bodies._body_name(attempt, 1, "response"), "response")
        assert receipt == {"retained": 160, "observed": 161, "outcome": "eof", "gap": "run_limit"}
        assert data == b"B" * 160


def test_binding_publication_releases_the_workspace_lock_with_its_quota_reserved(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    allowance = bodies.RUN_LIMIT + bodies._MAX_BODIES * bodies._ROW_LIMIT
    monkeypatch.setattr(bodies, "WORKSPACE_LIMIT", 2 * allowance)
    workspace = bodies._workspace_root(create=True)
    expiry = int(time.time()) + 60
    first_run = uuid4().hex
    publish = bodies._publish
    writing, release = Event(), Event()

    def stalled(path, receipt, data=b""):
        if path == workspace / first_run / "run.json":
            writing.set()
            assert release.wait(6)
        publish(path, receipt, data)

    monkeypatch.setattr(bodies, "_publish", stalled)
    first = bodies.HttpBodyWriter(first_run, 1, 1, expiry)
    second = None
    try:
        assert writing.wait(3)
        second = bodies.HttpBodyWriter(uuid4().hex, 1, 2, expiry)
        _wait_for(workspace / second.run / "run.json")
        assert not (workspace / first.run / "run.json").exists()
        third = bodies.HttpBodyWriter(uuid4().hex, 1, 3, expiry)
        third.close()
        assert not third._thread.is_alive() and not (workspace / third.run).exists()
        assert bodies.prune_http_bodies() == {"remaining_runs": 2, "removed_runs": 0}
    finally:
        release.set()
        first.close()
        if second is not None:
            second.close()
    assert (workspace / first.run / "run.json").is_file()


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


def test_writer_uses_the_recorded_workspace_and_its_expiry(tmp_path, monkeypatch):
    recorded = tmp_path / "owner"
    recorded.mkdir()
    monkeypatch.setattr(bodies, "default_journal", lambda: SimpleNamespace(path=tmp_path / "journal" / "sessions.sqlite3"))
    monkeypatch.chdir(tmp_path)
    expiry = int(time.time()) + 60
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, expiry, workspace=recorded)
    source = uuid4().hex
    try:
        _send(writer, source, 0, b"fixture")
        _send(writer, source, 7, None, "eof")
    finally:
        writer.close()

    assert bodies.prune_http_bodies() == {"remaining_runs": 0, "removed_runs": 0}
    monkeypatch.chdir(recorded)
    path = bodies._workspace_root() / writer.run / bodies._body_name(source, 1, "response")
    assert bodies._read_body(path, "response")[1] == b"fixture"
    assert bodies.prune_http_bodies() == {"remaining_runs": 1, "removed_runs": 0}
    monkeypatch.setattr(bodies, "time", SimpleNamespace(time=lambda: expiry + 1))
    assert bodies.prune_http_bodies() == {"remaining_runs": 0, "removed_runs": 1}


def test_retention_declines_body_storage_when_the_reaper_cannot_start(tmp_path, monkeypatch):
    from wairu.sessions import retention_reaper

    state = tmp_path / "state"
    monkeypatch.setattr(bodies, "default_journal", lambda: SimpleNamespace(path=state / "sessions.sqlite3"))

    def blocked(*args, **kwargs):
        raise BlockingIOError("fixture process limit")

    monkeypatch.setattr(retention_reaper, "_start_reaper", blocked)
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, int(time.time()) + 60, reclaim_expired=True)
    try:
        attempt = uuid4().hex
        _send(writer, attempt, 0, b"fixture")
        _send(writer, attempt, 7, None, "eof")
    finally:
        writer.close()

    assert not writer._thread.is_alive()
    assert not (bodies._workspace_root(state=state) / writer.run).exists()


def test_prompt_excerpts_only_show_bounded_text_from_complete_requests(monkeypatch):
    from wairu.sessions import trace_prompts

    receipt = {"state": "complete", "attempt": 2, "exchange": 1, "expires_at": int(time.time()) + 60}
    body = {"instructions": "Retained developer rule", "input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "private image payload"},
                                    {"type": "input_text", "text": "Visible\x1b[31m\u202e"}]},
        *({"role": "assistant", "content": "middle message"} for _ in range(24)),
        {"role": "tool", "content": "BEGIN" + "x" * 999 + "END", "arguments": "hidden arguments"},
    ], "tools": [{"name": "private schema"}]}
    monkeypatch.setattr(trace_prompts, "_load_http_body", lambda *_args, **_kwargs: (receipt, json.dumps(body).encode()))
    result = trace_prompts.inspect_retained_prompt("fixture", "2", 1, expected_run="capture")
    text = trace_prompts.format_retained_prompt(result)
    assert result["state"] == "readable" and result["omitted_messages"] == 3
    assert result["messages"][0]["role"] == "developer" and result["messages"][-1]["role"] == "tool"
    assert "Visible\\u001b[31m\\u202e" in text and "BEGIN" in text and "END" in text and "… text excerpt …" in text
    assert all(secret not in text for secret in ("private image payload", "hidden arguments", "private schema", "\x1b"))
    receipt["state"] = "prefix"
    assert trace_prompts.inspect_retained_prompt("fixture", "2", 1, expected_run="capture")["state"] == "prefix"


def test_trace_prompt_cli_reads_only_the_selected_request(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions import trace_prompts

    path = tmp_path / "trace.jsonl"
    path.touch()
    receipt = {"state": "complete", "attempt": 2, "exchange": 1, "expires_at": int(time.time()) + 60}

    def load(file, selector, exchange, direction, **_options):
        assert (file, selector, exchange, direction) == (path, "2", 1, "request")
        return receipt, b'{"messages":[{"role":"system","content":"first rule"},{"role":"user","content":"question"}]}'

    monkeypatch.setattr(trace_prompts, "_load_http_body", load)
    response = CliRunner().invoke(app, ["trace", "prompt", str(path), "2", "1", "--tree"])
    assert response.exit_code == 0, response.output
    assert "Private request text" in response.stdout and "first rule" in response.stdout and "question" in response.stdout
