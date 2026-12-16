"""Verify independent body retention reservations and byte-prefix integrity."""

import json
import random
import time
import zlib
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


def _send(writer, attempt, offset, data, outcome=None, *, direction="response"):
    writer.submit(SimpleNamespace(attempt_id=attempt, exchange=1, direction=direction,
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
    sync_directory = bodies._sync_directory
    writing, release, flushed = Event(), Event(), Event()
    syncs = []

    def stalled(path, receipt, data=b"", **options):
        if path.suffix == ".body" and not writing.is_set():
            writing.set()
            assert release.wait(15)
        publish(path, receipt, data, **options)

    def observe_sync(path):
        sync_directory(path)
        syncs.append(len(list(path.glob("*.body"))))
        if syncs[-1] == 13:
            flushed.set()

    monkeypatch.setattr(bodies, "_publish", stalled)
    monkeypatch.setattr(bodies, "_sync_directory", observe_sync)
    initial = uuid4().hex
    attempts = [uuid4().hex for _ in range(12)]
    limit = 12 * 160 + 1
    monkeypatch.setattr(bodies, "RUN_LIMIT", limit)
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, int(time.time()) + 60)
    try:
        _send(writer, initial, 0, b"a")
        _send(writer, initial, 1, None, "eof")
        assert writing.wait(15)
        for offset in range(160):
            for attempt in attempts:
                _send(writer, attempt, offset, b"B")
        for attempt in attempts:
            _send(writer, attempt, 160, b"X")  # The shared byte reservation is fully used.
            _send(writer, attempt, 161, None, "eof")
        release.set()
        assert flushed.wait(30)
        assert writer._thread.is_alive()
    finally:
        release.set()
        writer.close()

    writer._thread.join(timeout=10)
    assert not writer._thread.is_alive()
    assert syncs == [0, 13]
    directory = bodies._workspace_root() / writer.run
    assert len(list(directory.glob("*.body"))) == 13
    for attempt in attempts:
        receipt, data = bodies._read_body(directory / bodies._body_name(attempt, 1, "response"), "response")
        assert receipt == {"retained": 160, "observed": 161, "outcome": "eof", "gap": "pending_limit"}
        assert data == b"B" * 160


def test_sustained_capture_can_read_exact_late_requests_after_the_raw_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, int(time.time()) + 60)
    directory = bodies._workspace_root(create=True) / writer.run
    bodies_sent = {}
    try:
        for number in range(52):
            attempt = uuid4().hex
            messages = [{"role": "user", "content": "Chess " * 400} for _ in range(50 + number)]
            data = json.dumps({"messages": messages, "request": number}).encode()
            path = directory / bodies._body_name(attempt, 1, "request")
            _send(writer, attempt, 0, data, direction="request")
            _send(writer, attempt, len(data), None, "buffered", direction="request")
            _wait_for(path)
            bodies_sent[path] = data
    finally:
        writer.close()

    assert sum(map(len, bodies_sent.values())) > bodies.RUN_LIMIT
    assert sum(path.stat().st_size for path in bodies_sent) < bodies.RUN_LIMIT // 10
    for path, data in bodies_sent.items():
        assert bodies._read_body(path, "request") == (
            {"retained": len(data), "observed": len(data), "outcome": "buffered", "gap": None}, data,
        )

    # Encoded suffixes, mismatched sizes, and decompression beyond the receipt
    # are all invalid even before a reader can return any original bytes.
    header, encoded = path.read_bytes().split(b"\n", 1)
    receipt = json.loads(header)
    assert receipt["encoding"] == "zlib" and receipt["stored"] == len(encoded)
    for invalid in (encoded + b"tail", encoded[:-1], zlib.compress(data + b"too long")):
        path.write_bytes(json.dumps({**receipt, "stored": len(invalid)}).encode() + b"\n" + invalid)
        with pytest.raises(ValueError, match="Invalid compressed HTTP body"):
            bodies._read_body(path, "request")
    wrong_content = zlib.compress(b"Z" * len(data))
    path.write_bytes(json.dumps({**receipt, "stored": len(wrong_content)}).encode() + b"\n" + wrong_content)
    with pytest.raises(ValueError, match="HTTP body bytes differ"):
        bodies._read_body(path, "request")


def test_full_chess_turn_retains_late_verification_within_the_direction_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    capture = tmp_path / "trace.jsonl"
    capture.touch(mode=0o600)
    info = capture.stat()
    expiry = int(time.time()) + 60
    writer = bodies.HttpBodyWriter(uuid4().hex, info.st_dev, info.st_ino, expiry)
    attempts = []
    try:
        for number in range(129):
            attempt = uuid4().hex
            request = json.dumps({"messages": [{"role": "user", "content": f"Check {number}"}]}).encode()
            response = b'{"status":"observed"}'
            for direction, data, outcome in (("request", request, "buffered"), ("response", response, "eof")):
                _send(writer, attempt, 0, data, direction=direction)
                _send(writer, attempt, len(data), None, outcome, direction=direction)
            attempts.append({"provider_attempt": attempt, "http": {"status": "observed", "exchanges": [{
                "exchange": 1,
                "request": {"state": "buffered", "byte_count": len(request)},
                "response": {"state": "eof", "byte_count": len(response)},
            }]}})
    finally:
        writer.close()
    # The two-second production shutdown bound is independent of storage capacity.
    writer._thread.join(timeout=45)
    assert not writer._thread.is_alive()
    trace = {"run": writer.run, "closed": True, "http_bodies": {"expires_at": expiry},
             "provider_attempts": attempts}
    audit = bodies.summarize_http_retention(trace, info, summarize_requests=True)
    assert audit["counts"] == {"complete": 256}
    assert audit["omitted_directions"] == 2 and audit["mismatched_transport_directions"] == 0
    verification = [row for row in audit["directions"] if row["attempt"] == 92 and row["direction"] == "request"]
    [late] = verification
    assert late["wire_summary"]["message_count"] == 1 and late["transport_matches"]
    beyond = bodies.summarize_http_retention(trace, info, selector="129")
    assert beyond["counts"] == {"not_retained": 2}


def test_incompressible_bytes_respect_the_disk_budget_after_pending_memory_is_released(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bodies, "RUN_LIMIT", 6000)
    writer = bodies.HttpBodyWriter(uuid4().hex, 1, 1, int(time.time()) + 60)
    directory = bodies._workspace_root(create=True) / writer.run
    random_bytes = random.Random(160)
    first, second = uuid4().hex, uuid4().hex
    paths = [directory / bodies._body_name(attempt, 1, "response") for attempt in (first, second)]
    one, two = random_bytes.randbytes(4000), random_bytes.randbytes(3000)
    try:
        _send(writer, first, 0, one)
        _send(writer, first, len(one), None, "eof")
        _wait_for(paths[0])
        deadline = time.monotonic() + 3
        while writer._pending_bytes:
            assert time.monotonic() < deadline
            time.sleep(.01)
        _send(writer, second, 0, two)
        _send(writer, second, len(two), None, "eof")
    finally:
        writer.close()

    assert bodies._read_body(paths[0], "response") == (
        {"retained": 4000, "observed": 4000, "outcome": "eof", "gap": None}, one,
    )
    assert bodies._read_body(paths[1], "response") == (
        {"retained": 2000, "observed": 3000, "outcome": "eof", "gap": "run_limit"}, two[:2000],
    )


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

    def stalled(path, receipt, data=b"", **options):
        if path == workspace / first_run / "run.json":
            writing.set()
            assert release.wait(6)
        publish(path, receipt, data, **options)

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


def test_retention_snapshot_distinguishes_live_unsealed_prefix_and_corrupt_bodies(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "trace.jsonl"
    path.touch(mode=0o600)
    info = path.stat()
    run, attempt = uuid4().hex, uuid4().hex
    expiry = int(time.time()) + 60
    exchange = {"exchange": 1, "request": {"state": "buffered", "byte_count": 10},
                "response": {"state": "unconfirmed", "byte_count": 3}}
    trace = {"run": run, "closed": False, "http_bodies": {"version": 1, "expires_at": expiry},
             "provider_attempts": [{"provider_attempt": attempt, "http": {
                 "status": "observed", "exchanges": [exchange], "missing_observations": 0,
             }}]}
    directory = bodies._workspace_root(create=True) / run
    writer = bodies.HttpBodyWriter(run, info.st_dev, info.st_ino, expiry)
    retained = directory / bodies._body_name(attempt, 1, "response")
    try:
        _wait_for(directory / "run.json")
        _send(writer, attempt, 0, b"private payload")
        current = bodies.summarize_http_retention(trace, info)
        assert current["writer_active"] is True
        assert current["counts"] == {"not_retained": 1, "unsealed": 1}
        _send(writer, attempt, 15, None, "closed")
        _wait_for(retained)
        exchange["response"] = {"state": "closed", "byte_count": 16}
        audit = bodies.summarize_http_retention(trace, info)
        assert audit["counts"] == {"not_retained": 1, "prefix": 1}
        response = audit["directions"][1]
        assert response["transport_bytes"] == 16 and response["retained"] == response["observed"] == 15
        assert audit["mismatched_transport_directions"] == 1
        assert "private payload" not in json.dumps(audit)
    finally:
        writer.close()

    with retained.open("ab") as body:
        body.write(b"damage")
    final = bodies.summarize_http_retention(trace, info, selector=attempt)
    assert final["writer_active"] is False and final["counts"] == {"not_retained": 1, "corrupt": 1}
    monkeypatch.setattr(bodies, "time", SimpleNamespace(time=lambda: expiry))
    expired = bodies.summarize_http_retention(trace, info)
    assert expired["state"] == "expired" and "directions" not in expired


def test_retention_snapshot_caps_directions_and_reports_omissions(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "trace.jsonl"
    path.touch(mode=0o600)
    info = path.stat()
    expiry = int(time.time()) + 60
    run = uuid4().hex
    writer = bodies.HttpBodyWriter(run, info.st_dev, info.st_ino, expiry)
    writer.close()
    attempts = [{
        "provider_attempt": uuid4().hex,
        "http": {"status": "observed", "exchanges": [
            {"exchange": number, "request": {"state": "buffered"}, "response": {"state": "closed"}}
            for number in range(1, bodies.MAX_EXCHANGES + 1)
        ]},
    } for _ in range(18)]
    trace = {"run": run, "closed": True, "http_bodies": {"version": 1, "expires_at": expiry},
             "provider_attempts": [*attempts, {"http": {"status": "unsupported"}}],
             "unlinked_http_attempts": [{"exchanges": [{}]}]}
    audit = bodies.summarize_http_retention(trace, info)
    assert audit["observed_directions"] == 288 and audit["omitted_directions"] == 32
    assert len(audit["directions"]) == 256 and audit["unlinked_exchanges"] == 1
    assert audit["attempt_http_states"] == {"observed": 18, "unsupported": 1}
    selected = bodies.summarize_http_retention(trace, info, selector="18")
    assert len(selected["directions"]) == 16 and all(row["attempt"] == 18 for row in selected["directions"])
    assert selected["omitted_directions"] == 0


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


def test_retention_measures_only_complete_wire_requests(monkeypatch):
    request = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "caf\u00e9"},
                                    {"type": "image_url", "image_url": "private image"}]},
        {"role": "assistant", "tool_calls": [{"id": "private wire id"}]},
        {"role": "tool", "tool_call_id": "private wire id", "content": "private result"},
    ], "tools": [{"name": "private schema"}]}
    data = json.dumps(request).encode()
    receipt = {"state": "complete", "outcome": "buffered", "observed": len(data)}
    monkeypatch.setattr(bodies, "_read_direction", lambda *args: (receipt.copy(), data))
    exchange = {"exchange": 1, "request": {"state": "buffered", "byte_count": len(data)}}

    def audit():
        return bodies._audit_direction(None, 1, "1" * 32, exchange, "request", summarize_requests=True)

    summary = audit()["wire_summary"]
    assert summary["message_count"] == 3 and summary["advertised_tools"] == 1
    assert summary["text_by_role"]["user"] == {"text_messages": 1, "text_utf8_bytes": 5}
    assert summary["tool_history"]["counts"] == {"paired": 1}
    sizes = summary["wire_size"]
    assert sizes["total_bytes"] == sum(sizes["value_bytes"].values()) + sizes["json_framing_bytes"] == len(data)
    assert sizes["value_bytes"]["messages"] == (
        sum(row["bytes"] for row in sizes["input_item_bytes"].values()) + sizes["input_framing_bytes"]
    )
    assert "private" not in json.dumps(summary)
    exchange["request"]["byte_count"] += 1
    assert "wire_summary" not in audit()
    exchange["request"]["byte_count"] = len(data)
    receipt["state"] = "prefix"
    assert "wire_summary" not in audit()


def test_wire_size_cli_checks_transport_and_accounts_for_original_bytes(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace_command

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "trace.jsonl"
    path.touch(mode=0o600)
    info = path.stat()
    expiry = int(time.time()) + 60
    run, attempt = uuid4().hex, uuid4().hex
    text = '{ "role": "user", "content" : "caf\u00e9 \\u0061" }'.encode()
    calls = b'[ { "id" : "private call", "arguments" : "private source" } ]'
    reasoning = b'"private reasoning"'
    assistant = b'{"role":"assistant","tool_calls":' + calls + b',"reasoning_content":' + reasoning + b'}'
    result = b'{"role":"tool","content":"private result"}'
    messages = b'[\n  ' + b' ,\n  '.join((text, assistant, result)) + b'\n]'
    tools = b'[{ "name": "private schema" }]'
    data = b' \n{ "messages" : ' + messages + b', "tools": ' + tools + b', "private_option": 1.00 } \t\n'
    observed = {"state": "buffered", "byte_count": len(data)}
    trace = {"run": run, "closed": True, "http_bodies": {"version": 1, "expires_at": expiry},
             "provider_attempts": [{"provider_attempt": attempt, "http": {"status": "observed", "exchanges": [
                 {"exchange": 1, "request": observed, "response": {"state": "closed"}},
             ]}}]}
    monkeypatch.setattr(bodies, "_read_body_trace", lambda file: (trace, info))
    publish = bodies._publish
    writing, release, published = Event(), Event(), Event()

    def held_publication(target, receipt, payload=b"", **options):
        if target.suffix == ".body":
            writing.set()
            assert release.wait(30)
            publish(target, receipt, payload, **options)
            published.set()
        else:
            publish(target, receipt, payload, **options)

    monkeypatch.setattr(bodies, "_publish", held_publication)
    writer = bodies.HttpBodyWriter(run, info.st_dev, info.st_ino, expiry)
    try:
        _send(writer, attempt, 0, data, direction="request")
        _send(writer, attempt, len(data), None, "buffered", direction="request")
        assert writing.wait(15)
        pending = CliRunner().invoke(app, ["trace", "wire-size", str(path), "1.1"])
        assert pending.exit_code == 0, pending.output
        status = json.loads(pending.stdout)
        assert status["state"] == "not_retained" and status["writer_active"] is True
        assert "total_bytes" not in status and "private" not in pending.stdout
        terminal = inspect_trace_command(f'wire-size "{path}" 1.1')
        assert "Body writer active" in terminal and "private source" not in terminal
        prompt = CliRunner().invoke(app, ["trace", "prompt", str(path), "1", "1", "--tree"])
        assert prompt.exit_code == 0 and "Body writer active" in prompt.stdout
        assert "body writer active" in inspect_trace_command(f'body "{path}" 1 1 request')
    finally:
        release.set()
        writer.close()
    assert published.wait(15)
    result_json = CliRunner().invoke(app, ["trace", "wire-size", str(path), "1.1"])
    assert result_json.exit_code == 0, result_json.output
    report = json.loads(result_json.stdout)
    assert report["state"] == "measured" and report["total_bytes"] == len(data)
    assert "writer_active" not in report
    assert report["value_bytes"] == {"messages": len(messages), "tools": len(tools), "options": 4}
    assert report["json_framing_bytes"] == len(data) - len(messages) - len(tools) - 4
    assert report["input_item_bytes"] == {role: {"count": 1, "bytes": len(raw)}
                                          for role, raw in (("user", text), ("assistant", assistant), ("tool", result))}
    assert report["input_framing_bytes"] == len(messages) - len(text) - len(assistant) - len(result)
    assert report["history_bytes"] == {"tool_calls": len(calls), "tool_results": len(result), "reasoning": len(reasoning)}
    terminal = inspect_trace_command(f'wire-size "{path}" 1.1')
    assert f"Total · {len(data):,} bytes" in terminal
    assert "private" not in result_json.stdout and "private" not in terminal
    observed["byte_count"] += 1
    mismatch = CliRunner().invoke(app, ["trace", "wire-size", str(path), "1.1"])
    assert mismatch.exit_code == 0, mismatch.output
    assert json.loads(mismatch.stdout)["state"] == "transport_mismatch" and "value_bytes" not in mismatch.stdout
    trace["provider_attempts"][0]["http"]["exchanges"].clear()
    unobserved = CliRunner().invoke(app, ["trace", "wire-size", str(path), "1.1"])
    assert unobserved.exit_code == 0 and json.loads(unobserved.stdout)["state"] == "transport_unobserved"


def test_wire_size_counts_responses_items_and_anthropic_content_blocks():
    from wairu.sessions.trace_prompts import summarize_retained_request

    call = b'{"type":"function_call","name":"x","arguments":"{}"}'
    output = b'{"type":"function_call_output","output":"ok"}'
    thinking = b'{"type":"thinking","thinking":"draft"}'
    tool_use = b'{"type":"tool_use","id":"u","input":{}}'
    tool_result = b'{"type":"tool_result","tool_use_id":"u","content":"ok"}'
    responses = b'{"instructions":"rule","input":[' + call + b',' + output + b']}'
    anthropic = (b'{"system":[{"type":"text","text":"rule"}],"messages":['
                 b'{"role":"assistant","content":[' + thinking + b',' + tool_use + b']},'
                 b'{"role":"user","content":[' + tool_result + b']}]}')
    measured = summarize_retained_request(responses)["wire_size"]
    assert measured["value_bytes"]["instructions"] == len(b'"rule"')
    assert measured["history_bytes"] == {"tool_calls": len(call), "tool_results": len(output)}
    measured = summarize_retained_request(anthropic)["wire_size"]
    assert measured["history_bytes"] == {
        "reasoning": len(thinking), "tool_calls": len(tool_use), "tool_results": len(tool_result),
    }
