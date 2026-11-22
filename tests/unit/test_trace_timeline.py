"""Scope and evidence rules for the multi-capture journal timeline."""

import json

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.trace_export import export_shareable_trace, read_trace_report
from wairu.sessions.trace_timeline import format_timeline, inspect_timeline


def _capture(path, turn, cursor=None):
    recorder = TraceRecorder(path, turn_id=turn, provider_attempts=True)
    try:
        recorder._event("attempt.started", attempt=1, **({"step": 0, "journal_seq": cursor} if cursor else {}))
        recorder._event(
            "provider.observation", attempt=1, phase="resolved", provider="fixture",
            provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
            route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
        )
    finally:
        recorder.close(0)


@pytest.fixture
def scoped_turn(tmp_path):
    turn = "a" * 32
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    common = {"stream": turn, "workspace": workspace, "parent": "private-parent", "category": "coding"}
    journal.append(**common, expected_tail=0, command="admit", kind="turn.opened", body={"prompt": "private input"})
    journal.append(**common, expected_tail=1, command="request", kind="attempt.started", body={"step": 0})
    return turn, journal, workspace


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
