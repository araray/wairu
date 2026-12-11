"""Incremental validation and capture identity across trace updates."""

import errno
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.test_trace import write_provider_trace
from wairu.sessions.trace import TraceProjection, TraceRecorder, inspect_trace
from wairu.sessions.trace_follow import (
    TraceBinding,
    TraceFollower,
    TraceMetadataFollower,
    TraceSourceChanged,
)
from wairu.sessions.trace_http import HTTP_KIND
from wairu.sessions.trace_liveness import WRITER_LOCK, hold_writer_lock
from wairu.sessions.trace_timing import inspect_trace_timing


@pytest.mark.parametrize("name,visible", [("private-tool", "other"), ("agent_council", "agent_council")])
def test_metadata_follow_projects_catalog_decision_hook_and_invocation_time(tmp_path, name, visible):
    path = tmp_path / "capture.jsonl"
    recorder = TraceRecorder(path)
    with recorder.attempt(schemas=3, feedback=1, staged=2):
        call = recorder.propose(name, catalog="resolved")
        recorder.tool_event("effect.started", call, hook={
            "phase": "pre_tool", "state": "passed", "allowed": True, "elapsed_ns": 200, "exit_code": 0,
        })
        recorder.tool_event("effect.succeeded", call)
    recorder.close(0)
    frames = []
    assert TraceMetadataFollower(path, frames.append).poll_metadata().terminal
    proposal, start, result = [frame for frame in frames if frame.get("call") == call]
    assert proposal["catalog"] == "resolved"
    assert all(frame["tool"] == visible for frame in (proposal, start, result))
    assert start["hook"]["elapsed_ns"] == 200
    assert "invocation_ns" not in start and result["invocation_ns"] >= 0
    assert "private-tool" not in json.dumps(frames)


def test_follow_merges_complete_records_once_and_keeps_previous_snapshots(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    path = tmp_path / "live.jsonl"
    seed = tmp_path / "seed.jsonl"
    write_provider_trace(seed)
    rows = seed.read_bytes().splitlines(keepends=True)
    assert json.loads(rows[0])["writer_liveness"] == WRITER_LOCK
    resolved = next(index for index, line in enumerate(rows) if b'"phase":"resolved"' in line)
    follower = TraceFollower(path)
    accepted = []
    accept = follower.projection.accept

    def count(row):
        accepted.append(row["seq"])
        accept(row)

    monkeypatch.setattr(follower.projection, "accept", count)
    with path.open("wb", buffering=0) as producer:
        assert hold_writer_lock(producer)
        producer.write(b"".join(rows[:resolved + 1]))
        first = follower.poll()
        assert first.state == "following"
        assert first.report["provider_attempts"][0]["outcome"] == "unconfirmed"
        assert "timing" not in first.report
        timed = follower.poll(include_timing=True)
        assert timed.report["timing"]["categories"]["provider_adapter"]["unmeasured"] == 1
        assert follower.poll(include_timing=True).report is None
        partial = rows[resolved + 1]
        producer.write(partial[:-3])
        assert follower.poll().report is None
        assert follower.poll().report is None
        producer.write(partial[-3:] + b"".join(rows[resolved + 2:]))
        final = follower.poll()
        assert final.terminal and final.state == "closed"
        assert final.report == {**inspect_trace(path, include_context=True), "timing": inspect_trace_timing(path)}
    assert accepted == list(range(1, len(rows) + 1))
    assert first.report["provider_attempts"][0]["phases"] == ["resolved"]
    assert final.report["provider_attempts"][0]["outcome"] == "failed"


@pytest.mark.parametrize("change", ["replace", "truncate", "rewrite"])
def test_follow_rejects_changed_source(tmp_path, change):
    path = tmp_path / "capture.jsonl"
    seed = tmp_path / "seed.jsonl"
    write_provider_trace(seed)
    contents = b"".join(seed.read_bytes().splitlines(keepends=True)[:-1])
    path.write_bytes(contents)
    follower = TraceFollower(path)
    before = follower.poll().report
    if change == "replace":
        other = tmp_path / "replacement.jsonl"
        other.write_bytes(contents)
        other.replace(path)
    elif change == "truncate":
        path.write_bytes(contents[:-1])
    else:
        path.write_bytes(contents[:-2] + b"]\n")
    with pytest.raises(TraceSourceChanged):
        follower.poll()
    assert before["provider_attempts"][-1]["configured_instance"] == "fallback-seat"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="requires no-follow opens")
def test_follow_can_require_a_direct_capture_file(tmp_path):
    original = tmp_path / "source.jsonl"
    write_provider_trace(original)
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(original)
    assert TraceFollower(alias).poll().terminal
    with pytest.raises(OSError) as rejected:
        TraceFollower(alias, nofollow=True).poll()
    assert rejected.value.errno == errno.ELOOP
    assert TraceFollower(original, nofollow=True).poll().terminal


def test_follow_legacy_open_header_and_bounded_backlog(tmp_path, monkeypatch):
    path = tmp_path / "legacy.jsonl"
    base = {"schema": "wairu.trace.v1", "run": "a" * 32}
    path.write_text("".join(json.dumps({**base, "seq": pos, "kind": kind}) + "\n" for pos, kind in (
        (1, "run.started"), (2, "attempt.started"), (3, "attempt.returned"),
    )))
    monkeypatch.setattr("wairu.sessions.trace_follow._RECORDS_PER_POLL", 2)
    follower = TraceFollower(path)
    assert follower.poll().state == "catching up"
    assert follower.poll().state == "writer status unknown"
    assert follower.poll().report is None


def test_projection_joins_late_http_and_keeps_earlier_transport_evidence():
    projection = TraceProjection()
    base = {"schema": "wairu.trace.v4", "run": "c" * 32}
    scope = {"attempt": 1, "provider_request": "a" * 32, "provider_attempt": "b" * 32}
    http = {**scope, "kind": HTTP_KIND, "http_dropped_before": 0, "exchange": 1,
            "http_phase": "progress", "byte_count": 10, "fragments": 1}
    for seq, row in enumerate((
        {"kind": "run.started"},
        {**http, "http_sequence": 1, "http_elapsed_ns": 10},
    ), 1):
        projection.accept({**base, "seq": seq, **row})
    orphan = projection.snapshot()
    assert len(orphan["unlinked_http_attempts"]) == 1
    projection.accept({**base, **scope, "seq": 3, "kind": "provider.observation", "route_ordinal": 1,
                       "observation_sequence": 1, "observed_ns": 1, "dropped_before": 0,
                       "phase": "adapter_entered", "streaming": True})
    linked = projection.snapshot()
    assert "unlinked_http_attempts" not in linked
    projection.accept({**base, **http, "seq": 4, "http_sequence": 2, "http_elapsed_ns": 20,
                       "byte_count": 20, "fragments": 2})
    later = projection.snapshot()
    first_exchange = linked["provider_attempts"][0]["http"]["exchanges"][0]
    latest_exchange = later["provider_attempts"][0]["http"]["exchanges"][0]
    assert [sample["byte_count"] for sample in first_exchange["samples"]] == [10]
    assert [sample["byte_count"] for sample in latest_exchange["samples"]] == [10, 20]


def test_council_trace_reopens_the_last_supported_round(tmp_path):
    from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS

    path = tmp_path / "council.jsonl"
    capture = TraceRecorder(path, council_id="b" * 32)
    capture.council_event("seat.started", number=MAX_COUNCIL_ROUNDS, ordinal=1)
    capture.council_event("seat.returned", number=MAX_COUNCIL_ROUNDS, ordinal=1, status="voted")
    capture.close(0)
    [participant] = inspect_trace(path)["participants"]
    assert participant["round"] == MAX_COUNCIL_ROUNDS and participant["outcome"] == "voted"


async def test_council_watch_drains_one_extent_and_rejects_a_wrong_receipt_and_replaced_capture(tmp_path, monkeypatch):
    from wairu.sessions.council_watch import watch_council
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.trace_catalog import index_council_capture

    path = tmp_path / "council.jsonl"
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, workspace, "operator", "council")
    await writer.record("open", "council.opened", {"roster": [{"seat": "private-seat"}, {"seat": "second-seat"}]})
    start = await writer.record("start", "seat.started", {"round": 1, "seat": "private-seat"})
    trace = TraceRecorder(path, council_id=writer.id, provider_attempts=True)
    index_council_capture(writer, trace)
    trace.council_event("seat.started", number=1, ordinal=2, journal_seq=start)
    trace.provider_options(lambda: None, participant="seat", round=1, brief_revision=1, seat=1, attempt=1)
    trace.close(0)

    monkeypatch.setattr("wairu.sessions.trace_follow._RECORDS_PER_POLL", 2)
    frames = []
    watch_council(journal, workspace, writer.id, frames.append, once=True, recorded_captures=True)
    [snapshot] = [row for row in frames if "type" not in row]
    assert snapshot["seats"][0]["start_sequence"] == start
    [observation] = [row for row in frames if row.get("type") == "watch.trace"]
    assert observation["trace"]["type"] == "provider.unavailable"
    assert observation["link"] == "unavailable" and "attempt_at" not in observation
    assert [row["state"] for row in frames if row.get("type") == "watch.trace_state"] == ["catching up", "closed"]
    assert "private-seat" not in json.dumps(frames)

    moved = path.rename(tmp_path / "moved.jsonl")
    path.write_bytes(moved.read_bytes())
    path.chmod(0o600)
    frames.clear()
    watch_council(journal, workspace, writer.id, frames.append, once=True, recorded_captures=True)
    [snapshot, replaced] = frames
    assert replaced["type"] == "watch.trace_state" and replaced["state"] == "unavailable"


def test_council_watch_reads_only_new_receipts_and_tracks_changes_between_writes(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from wairu.sessions import council_watch
    from wairu.sessions.journal import JournalWriter, SessionJournal

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, workspace, "operator", "council")
    scope = dict(stream=writer.id, workspace=workspace, parent=writer.parent, category="council")
    journal.append(**scope, expected_tail=0, command="open", kind="council.opened",
                   body={"roster": [{"seat": "lead"}], "round_limit": 3})
    tail = 1
    for number in (1, 2, 3):
        tail = journal.append(**scope, expected_tail=tail, command=f"start-{number}", kind="seat.started",
                              body={"seat": "lead", "round": number})
        if number < 3:
            tail = journal.append(**scope, expected_tail=tail, command=f"return-{number}", kind="seat.returned",
                                  body={"round": number, "record": {"seat": "lead", "status": "voted"}})
            tail = journal.append(**scope, expected_tail=tail, command=f"seal-{number}", kind="round.sealed",
                                  body={"round": number})

    reads = []
    provider_cursors = []
    replay = journal.replay_in
    provider_outcomes = council_watch.provider_outcomes_for_turn_in

    def record_reads(*args, **kwargs):
        rows = list(replay(*args, **kwargs))
        reads.append([row["seq"] for row in rows])
        return iter(rows)

    monkeypatch.setattr(journal, "replay_in", record_reads)

    def record_provider_reads(*args, **kwargs):
        provider_cursors.append(kwargs.get("after_attempt", 0))
        return provider_outcomes(*args, **kwargs)

    monkeypatch.setattr(council_watch, "provider_outcomes_for_turn_in", record_provider_reads)
    slots = {1: {"state": "queued"}}
    monkeypatch.setattr(council_watch, "live_route_slots_in", lambda *_: slots)
    frames = []
    polls = 0

    with ExitStack() as lease:
        lease.enter_context(writer.claim())

        def advance(_):
            nonlocal polls
            polls += 1
            if polls == 1:
                slots[1] = {"state": "active"}
            elif polls == 2:
                lease.close()
            elif polls == 3:
                journal.append(**scope, expected_tail=tail, command="return-3", kind="seat.returned",
                               body={"round": 3, "record": {"seat": "lead", "status": "voted"}})
                journal.append(**scope, expected_tail=tail + 1, command="seal-3", kind="round.sealed",
                               body={"round": 3})
                journal.append(**scope, expected_tail=tail + 2, command="close", kind="council.closed",
                               body={"status": "advisory", "recommendation": "A"})
            else:
                pytest.fail("The watcher hid a state change")

        monkeypatch.setattr(council_watch, "sleep", advance)
        council_watch.watch_council(journal, workspace, writer.id, frames.append)

    assert reads == [list(range(1, 9)), [9, 10, 11]]
    assert provider_cursors == [4, 4, 4, 7]
    assert [(row["through_seq"], row["state"]) for row in frames] == [
        (8, "running"), (8, "running"), (8, "idle"), (11, "closed"),
    ]
    assert [row["seats"][0]["route_slot"]["state"] for row in frames[:2]] == ["queued", "active"]
    assert frames[2]["seats"][0]["state"] == "unconfirmed"
    assert frames[3]["seats"][0]["start_sequence"] == 8
    assert frames[3] == council_watch.council_watch_snapshot(journal, workspace, writer.id)


@pytest.mark.parametrize("terminal_timeout", [None, "read", "seat"], ids=["route-only", "both-match", "different-scopes"])
def test_council_watch_reports_transport_failure_from_saved_route(tmp_path, terminal_timeout):
    from wairu.sessions.council_watch import council_watch_snapshot, format_council_watch
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.recorded_provider import _record

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, workspace, "operator", "council")
    scope = dict(stream=writer.id, workspace=workspace, parent=writer.parent, category="council")
    tail = journal.append(**scope, expected_tail=0, command="open", kind="council.opened",
                          body={"roster": [{"seat": "lead"}], "round_limit": 1})
    start = journal.append(**scope, expected_tail=tail, command="start", kind="seat.started",
                           body={"seat": "lead", "round": 1})
    route_failure = {"kind": "timeout", "timeout_scope": "read"}
    observed = {"step": 0, "attempt_sequence": start, "observed_routes": 1, "routes": [
        {"instance": "fixture", "model": "reader", "outcome": "unconfirmed", "transport_failure": route_failure},
    ]}
    record = {"seat": "lead", "status": "budget_unconfirmed", "provider_diagnostics": {
        "observed_routes": 1, "routes": observed["routes"],
    }}
    if terminal_timeout:
        request_failure = {"kind": "transport_timeout", "timeout_scope": terminal_timeout}
        observed["failure"] = request_failure
        record["provider_diagnostics"]["failure"] = request_failure
    _record(journal, workspace, writer.id, start, observed, category="council", start_kind="seat.started")
    if terminal_timeout:
        journal.append(**scope, expected_tail=start, command="return", kind="seat.returned",
                       body={"round": 1, "record": record})

    snapshot = council_watch_snapshot(journal, workspace, writer.id)
    seat, = snapshot["seats"]
    assert seat["route_failure"] == {"kind": "transport_timeout", "timeout_scope": "read"}
    assert seat.get("provider_failure", {}).get("timeout_scope") == terminal_timeout
    rendered = format_council_watch(snapshot)
    assert rendered.count("Provider read timed out") == 1
    assert ("Council seat deadline elapsed" in rendered) is (terminal_timeout == "seat")


def test_model_trace_binding_refuses_changed_step_on_the_same_file(tmp_path):
    path = tmp_path / "model.jsonl"
    scope = {"workflow": "f" * 32, "call_id": "c" * 32, "step": "evaluate:1",
             "approval_sequence": 8, "start_sequence": 11}
    recorder = TraceRecorder(path, provider_attempts=True, workflow_model=scope)
    run, device, inode = recorder.capture_identity()
    with recorder.attempt(schemas=0, feedback=0, staged=0):
        recorder.provider_options(lambda: None, attempt=1)
    recorder.close(0)
    binding = TraceBinding(run, None, device, inode, workflow_model=scope)
    frames = []
    assert TraceMetadataFollower(path, frames.append, binding=binding).poll_metadata().terminal
    assert frames[0]["workflow_model"] == scope
    # Keep the file identity and change only its claimed workflow step.
    path.write_bytes(path.read_bytes().replace(b'"evaluate:1"', b'"evaluate:2"'))
    with pytest.raises(TraceSourceChanged, match="header"):
        TraceMetadataFollower(path, pytest.fail, binding=binding).poll_metadata()
def test_real_avui_opens_an_accounting_only_recovery_capture(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    path = tmp_path / "recovery.jsonl"
    recorder = TraceRecorder(path, turn_id="a" * 32, provider_attempts=True)
    for outcome, status_code in (("refused", 404), ("received", 200)):
        recorder.accounting_lookup(SimpleNamespace(outcome=outcome, status_code=status_code, elapsed_ns=1_000_000),
                                   source="recovery", step=0, journal_seq=3)
    recorder.close(0)
    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
           "XDG_DATA_HOME": str(tmp_path / "data"), "XDG_CONFIG_HOME": str(tmp_path / "config"),
           "TERM": "xterm-256color"}
    run_terminal_case([sys.executable, "-B", "-c", script], env, [
        (b"Enter sends", b"/trace browse recovery.jsonl\r"),
        ((b"OpenRouter accounting", b"original journal request #3", b"HTTP 404", b"HTTP 200"), b"\x1b"),
        (b"Enter sends", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(28, 112), line_input=False)
