"""Scope and evidence rules for the multi-capture journal timeline."""

import json
from types import SimpleNamespace

import pytest

from wairu.sessions.batch_patch import PATCH_OBSERVED
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TraceRecorder, inspect_trace_command
from wairu.sessions.trace_catalog import remember_capture
from wairu.sessions.trace_export import export_shareable_trace, read_trace_report
from wairu.sessions.trace_links import inspect_effect_link, select_effect_link
from wairu.sessions.trace_timeline import format_timeline, inspect_timeline


def _capture(path, turn, cursor=None, *, receipts=None):
    recorder = TraceRecorder(path, turn_id=turn, provider_attempts=True)
    try:
        if receipts is not None:
            remember_capture(receipts, path, recorder)
        recorder._event("attempt.started", attempt=1, **({"step": 0, "journal_seq": cursor} if cursor else {}))
        recorder._event(
            "provider.observation", attempt=1, phase="resolved", provider="fixture",
            provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
            route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
        )
        return recorder.capture_identity()[0]
    finally:
        recorder.close(0)


@pytest.fixture
def scoped_turn(tmp_path):
    turn = "a" * 32
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    common = {"stream": turn, "workspace": workspace, "parent": "private-parent", "category": "coding"}
    journal.append(**common, expected_tail=0, command="admit", kind="turn.opened",
                   body={"prompt": "private input", "parent_session": common["parent"]})
    journal.append(**common, expected_tail=1, command="request", kind="attempt.started", body={"step": 0})
    return turn, journal, workspace


def test_timeline_by_turn_discovers_bound_captures_and_keeps_the_journal(tmp_path, monkeypatch, scoped_turn):
    from typer.testing import CliRunner

    from wairu.cli.main import app

    turn, journal, workspace = scoped_turn
    owner = "private-parent"
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.sessions.trace_timeline.default_journal", lambda: journal)
    runner = CliRunner()
    command = ["trace", "timeline", "--turn", turn]
    bare = runner.invoke(app, command)
    assert bare.exit_code == 0, bare.output
    assert json.loads(bare.output)["captures"] == []
    assert len(json.loads(bare.output)["events"]) == 2

    receipts = SimpleNamespace(journal=journal, workspace=workspace, parent=owner, id=turn)
    first, replaced, missing = (tmp_path / name for name in ("still private.jsonl", "replaced.jsonl", "missing.jsonl"))
    _capture(first, turn, 2, receipts=receipts)
    replaced_id = _capture(replaced, turn, 2, receipts=receipts)
    missing_id = _capture(missing, turn, 2, receipts=receipts)
    replaced.rename(tmp_path / "original.jsonl")
    _capture(replaced, turn, 2)
    missing.unlink()

    result = runner.invoke(app, [*command, "--capture", str(first)])
    assert result.exit_code == 0, result.output
    timeline = json.loads(result.output)
    assert timeline["turn_id"] == turn
    assert len(timeline["captures"]) == 1
    assert timeline["events"][1]["observed_in"][0]["capture"] == 1
    assert timeline["catalog"] == {"truncated": False, "unavailable": [
        {"run": replaced_id, "state": "unavailable"}, {"run": missing_id, "state": "missing"},
    ]}
    assert str(tmp_path) not in result.output

    assert "registered captures unavailable" in inspect_trace_command(f"timeline --turn {turn}", conversation=owner)
    with pytest.raises(ValueError, match="Unknown recorded coding turn in this conversation"):
        inspect_trace_command(f"timeline --turn {turn}", conversation="other")
    with pytest.raises(ValueError, match="No open Wairu conversation"):
        inspect_trace_command(f"timeline --turn {turn}")
    foreign = tmp_path / "foreign.jsonl"
    _capture(foreign, "b" * 32, 2)
    result = runner.invoke(app, [*command, "--capture", str(foreign)])
    assert result.exit_code == 2 and "same recorded coding turn" in result.output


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


@pytest.mark.parametrize("case", ["single", "partial_batch", "wrong_tool"])
def test_old_paired_recovery_links_are_verified_once(tmp_path, scoped_turn, case):
    turn, journal, workspace = scoped_turn
    scope = {"stream": turn, "workspace": workspace, "parent": "private-parent", "category": "coding"}
    wire = "private-wire-id"
    if case == "partial_batch":
        name, completion, recovery = "patch_files", "effect.failed", PATCH_OBSERVED
        payload = {"status": "stopped", "files": [], "error": "The patch did not reach every post-image"}
        disposition = "Patch file states observed"
    else:
        name, completion, recovery = "patch_file", "effect.succeeded", "post_image_observed"
        payload = {"replaced": 1}
        disposition = "Approved post-image observed"
    proposal = journal.append(
        **scope, expected_tail=2, command="proposal", kind="attempt.settled",
        body={"step": 0, "calls": [{"id": wire, "name": name, "arguments": {"path": "private-file"}}]},
    )
    approval = journal.append(
        **scope, expected_tail=proposal, command="allow", kind="approval.decided",
        body={"step": 0, "call_id": wire, "approved": True},
    )
    started = journal.append(
        **scope, expected_tail=approval, command="effect", kind="effect.started",
        body={"step": 0, "call_id": wire},
    )
    settled = journal.append(
        **scope, expected_tail=started, command="result", kind="tool.result",
        body={"step": 0, "executed": True, "pending": None, "result": {
            "call_id": wire, "tool_name": name, "success": True, "result": payload, "recovery": recovery,
        }},
    )
    path = tmp_path / "old.jsonl"
    recorder = TraceRecorder(path, turn_id=turn, provider_attempts=True)
    try:
        call = recorder.propose(name)
        recorder.tool_event(completion, call, journal_seq=settled, step=0, tool="write_file" if case == "wrong_tool" else name,
                            proposal_sequence=proposal, approval_sequence=approval, effect_sequence=started)
        recorder.receipt("effect.reconciled", settled)
    finally:
        recorder.close(0)

    original = path.read_bytes()
    report = read_trace_report(path)
    link, = report["effect_links"]
    assert link == select_effect_link(report, str(settled))
    assert link["kind"] == "effect.reconciled" and link["legacy_completion_kind"] == completion
    timeline = inspect_timeline([path], journal=journal, workspace=workspace)
    row = next(item for item in timeline["events"] if item["sequence"] == settled)
    capture, = timeline["captures"]
    if case == "wrong_tool":
        assert "observed_in" not in row
        assert capture["unavailable_links"][0]["journal_sequence"] == settled
        with pytest.raises(ValueError, match="label differs"):
            inspect_effect_link(journal, workspace, turn, link)
    else:
        assert not capture["unavailable_links"]
        observation, = row["observed_in"]
        assert observation["kind"] == "effect.reconciled" and observation["disposition"] == disposition
        assert inspect_effect_link(journal, workspace, turn, link)["disposition"] == disposition
    assert wire not in json.dumps(timeline) and "private-file" not in json.dumps(timeline)
    assert path.read_bytes() == original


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
