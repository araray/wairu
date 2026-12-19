"""Historical continuation pins and capture isolation for a stable worker."""

import asyncio
import json
from pathlib import Path

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_lineage import format_swarm_lineage, inspect_swarm_lineage
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_routes import MemberRoute
from wairu.sessions.swarm_streams import RecordedWorker
from wairu.sessions.swarm_view import WorkerResultRef, read_worker_comparison
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.trace_catalog import index_worker_capture
from wairu.subagents import SubagentResult


@pytest.fixture
async def lineage(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "private-parent"
    origin, destination = [SwarmReceipts(journal, workspace, parent) for _ in range(2)]
    route = MemberRoute("fixture/model", "fixture", instance="fixture")
    source = RecordedWorker(journal, workspace, parent, origin.id, 2, 1, 1, None, None)
    successor = RecordedWorker(journal, workspace, parent, destination.id, 1, 1, 1, None, route, forked=True)
    stable = f"{origin.id}/2"
    history = {"session_id": source.session, "messages": 2, "digest": "0" * 64}
    await origin.record("open", "batch.opened", {
        "version": 1, "session_id": parent, "description": "Original review", "items": ["other", "private original"],
    })
    await origin.member_event(2, None, stream_origin=1)
    await origin.member_event(2, SubagentResult(
        ok=True, session_id=source.session, transcript=history, summary="private result",
        last_service={"provider": "fixture", "model": "model", "configured_instance": "fixture"},
    ))
    await origin.record("close", "batch.closed", {"state": "partial"})
    await destination.record("open", "batch.opened", {
        "version": 3, "session_id": parent, "description": "Follow-up review",
        "items": ["private original"], "member_prompts": ["private followup"],
        "member_routes": [route.record()],
        "continuations": [{
            "agent_id": stable, "source_id": stable, "generation": 1, "through_seq": 4,
            "authority": "session", "history": history,
        }],
    })
    await destination.member_event(1, None, stream_origin=1)
    # The batch tail moves after admission because a different member is retried.
    origin.generation = 2
    await origin.record("resume", "batch.resumed", {"ordinals": [1]})
    await origin.member_event(1, SubagentResult(ok=True, summary="other result"))
    return journal, workspace, stable, source, successor


async def _capture(journal, worker, path):
    stream = worker.turn_id(0)
    scope = {"stream": stream, "workspace": worker.workspace, "parent": worker.parent, "category": "swarm-turn"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened",
                   body={"llmcore_session_id": worker.session, "worker": worker.turn_identity(0, None)})
    journal.append(**scope, expected_tail=1, command="start", kind="attempt.started",
                   body={"step": 0, "worker_generation": 1})
    worker_scope = {
        "batch": worker.batch, "member": worker.member, "generation": 1, "origin": 1, "iteration": 0, "after": 1,
    }
    recorder = TraceRecorder(path, turn_id=stream, provider_attempts=True, worker=worker_scope)
    try:
        await index_worker_capture(worker.turn(0), path, recorder, worker_scope)
        with recorder.bind_context_sequences(None, None, model_start=(0, 2)), recorder.attempt(0, 0, 0):
            recorder._event(
                "provider.observation", attempt=1, phase="resolved", provider="fixture",
                provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
                route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
            )
    finally:
        recorder.close(0)


async def test_chain_keeps_reviewed_cursor_and_resolves_captures_per_batch(tmp_path, lineage):
    journal, workspace, stable, source, successor = lineage
    old, new = tmp_path / "old capture.jsonl", tmp_path / "new capture.jsonl"
    await _capture(journal, source, old)
    await _capture(journal, successor, new)
    report = inspect_swarm_lineage(journal, workspace, stable, captures=[new, old])
    original, followed = report["positions"]
    assert report["head"] == f"{successor.batch}/1"
    assert original["journal_tail"] == 6
    assert all(event.get("member", 2) == 2 and "selected_members" not in event for event in original["batch_events"])
    assert followed["continued_from"] == {
        "batch_id": source.batch, "member": 2, "generation": 1, "through_seq": 4,
        "result_sequence": 3, "admission_sequence": 1,
    }
    assert [entry["batch_number"] for entry in report["captures"]] == [2, 1]
    old_request, new_request = [entry["worker_events"][-1] for entry in (original, followed)]
    assert old_request["sequence"] == new_request["sequence"] == 2
    assert old_request["observed_in"][0]["capture"] == 2 and new_request["observed_in"][0]["capture"] == 1
    assert "private" not in json.dumps(report)
    assert "Source result #3 · reviewed through #4" in format_swarm_lineage(report)
    assert "Batch 1 · Capture 2" in format_swarm_lineage(report)
    with pytest.raises(ValueError, match="Unknown swarm in this workspace"):
        inspect_swarm_lineage(journal, workspace + "-foreign", stable)
    with pytest.raises(ValueError, match="original stable worker ID"):
        inspect_swarm_lineage(journal, workspace, f"{successor.batch}/1")
    with pytest.raises(ValueError, match="positions on this worker lineage"):
        inspect_swarm_lineage(journal, workspace, f"{source.batch}/1", captures=[new])
    discovered = inspect_swarm_lineage(journal, workspace, stable, recorded_captures=True)
    assert [(row["batch_number"], row["path"]) for row in discovered["captures"]] == [(1, str(old)), (2, str(new))]
    old_request, new_request = [entry["worker_events"][-1] for entry in discovered["positions"]]
    assert old_request["observed_in"][0]["capture"] == 1 and new_request["observed_in"][0]["capture"] == 2
    new.unlink()
    incomplete = inspect_swarm_lineage(journal, workspace, stable, recorded_captures=True)
    assert incomplete["captures"][1]["source_state"] == "missing"
    assert "observed_in" not in incomplete["positions"][1]["worker_events"][-1]
    assert incomplete["positions"][1]["continued_from"] == followed["continued_from"]


async def test_avui_opens_the_selected_worker_request_and_restores_the_timeline(tmp_path, lineage, monkeypatch):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import Event

    from tests.unit.test_avui_app import ReviewSession, wait_for
    from wairu.sessions.swarm_timeline import swarm_event_count
    from wairu.tui.avui_app import WairuAvui

    journal, workspace, stable, source, successor = lineage
    first, next_path = tmp_path / "first.jsonl", tmp_path / "next.jsonl"
    await _capture(journal, source, first)
    await _capture(journal, successor, next_path)
    report = inspect_swarm_lineage(journal, workspace, stable, recorded_captures=True)
    selected = len(report["captures"]) + sum(swarm_event_count(position) + 1 for position in report["positions"]) - 1
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.sessions.swarm_lineage.default_journal", lambda: journal)
    backend = HeadlessBackend(HeadlessConfig(Size(116, 26)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    def press(key):
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": key}))

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f"/swarm lineage {stable}")
        assert host.composer.submit()
        await wait_for(lambda: "Swarm worker lineage" in backend.plain_text() and host.trace_browser is not None)
        view = host.trace_browser
        view.selection.move_cursor(selected)
        view.selection.activate_cursor()
        assert view.selection.cursor_key == selected and "F4 Trace" in view.instructions.text
        await wait_for(lambda: view.tree.focused_widget is view.selection)
        press("F4")
        await wait_for(lambda: view.capture_browser is not None or "unavailable" in view.instructions.text)
        assert view.capture_browser is not None, view.instructions.text
        assert view.capture_browser.path == next_path
        assert view.capture_browser.report["worker"]["batch"] == successor.batch
        assert view.capture_browser.report["turn_id"] == successor.turn_id(0)
        assert view.capture_browser.detail_attempt == ("attempt:" + "2" * 32, None)
        press("Esc")
        await wait_for(lambda: view.capture_browser is None)
        assert host.trace_browser is view and view.selection.cursor_key == selected
        assert view.tree.focused_widget is view.selection
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_bytes(next_path.read_bytes())
        replacement.chmod(0o600)
        replacement.replace(next_path)
        press("F4")
        await wait_for(lambda: "Registered worker capture unavailable" in view.instructions.text)
        assert view.capture_browser is None and view.selection.cursor_key == selected
        press("Esc")
        await wait_for(lambda: host.trace_browser is None)
    finally:
        host.app.stop(reason="timeline verified")
        await asyncio.wait_for(run, timeout=5)


@pytest.mark.parametrize(("field", "value", "diagnostic"), [
    ("generation", 2, "settled source result"),
    ("through_seq", 2, "settled source result"),
    ("through_seq", 30, "reviewed batch cursor is unavailable"),
    ("history.digest", "a" * 64, "saved conversation receipt"),
])
def test_chain_rejects_mismatched_historical_source(lineage, field, value, diagnostic):
    journal, workspace, stable, _, successor = lineage
    with journal.transaction(write=True) as db:
        db.execute("UPDATE events SET body=json_set(body, ?, ?) WHERE stream=? AND seq=1",
                   (f"$.continuations[0].{field}", value, successor.batch))
    with pytest.raises(ValueError, match=diagnostic):
        inspect_swarm_lineage(journal, workspace, stable)


def test_chain_rejects_substituted_parent(lineage):
    journal, workspace, stable, _, successor = lineage
    with journal.transaction(write=True) as db:
        db.execute("UPDATE streams SET parent=? WHERE id=?", ("foreign-parent", successor.batch))
    with pytest.raises(ValueError, match="Invalid worker continuation chain"):
        inspect_swarm_lineage(journal, workspace, stable)


async def test_compare_continued_worker_reopens_the_admitted_result_and_can_draft_both(lineage, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.commands.swarm import app as swarm_cli

    journal, workspace, _, source, successor = lineage
    destination = SwarmReceipts(journal, workspace, successor.parent, successor.batch)
    destination.tail = 2
    await destination.member_event(1, SubagentResult(ok=True, summary="follow-up result"))
    await destination.record("close", "batch.closed", {"state": "completed"})
    current = WorkerResultRef(successor.batch, 1, 1, 3)
    previous = WorkerResultRef(source.batch, 2, 1, 3)

    def compare(right):
        return read_worker_comparison(journal, workspace, successor.batch, "1@1", right)

    left, right = compare("previous")
    assert (left.page.ref, right.page.ref) == (current, previous)
    assert compare(f"{source.batch}:2@1") == (left, right)
    assert left.page.text == "follow-up result" and right.page.text == "private result"

    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.cli.commands.swarm.default_journal", lambda: journal)
    result = CliRunner().invoke(swarm_cli, ["compare", successor.batch, "1@1", "previous"])
    assert result.exit_code == 0, result.output
    assert source.batch in result.output and successor.batch in result.output
    measured = CliRunner().invoke(swarm_cli, ["compare", successor.batch, "1@1", "previous", "--metrics", "--json"])
    assert measured.exit_code == 0, measured.output
    metrics = json.loads(measured.output)
    assert metrics["right"]["worker"]["receipt"] == previous.receipt
    assert metrics["left"]["host_requests"] is None and not metrics["left"]["requests"]
    assert metrics["right"]["measurements"]["provider_input_tokens"]["value"] is None
    assert "provider_input_tokens" not in metrics["deltas"] and "private result" not in measured.output

    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock

    from tests.cli.test_council import Provider
    from tests.unit.test_avui_app import ReviewSession, wait_for
    from wairu.sessions.council import Seat
    from wairu.tui.avui_app import WairuAvui

    monkeypatch.setattr("wairu.tui.avui_app.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.council.default_journal", lambda: journal)
    backend = HeadlessBackend(HeadlessConfig(Size(116, 26)))
    session = ReviewSession()
    session.config_path = Path(workspace) / "wairu.toml"
    session.config_path.write_text("[wairu.council]\n")
    session._llmcore = Provider({})
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "swarm-comparison")

    def press(key):
        if len(key) == 1:
            backend.push_event(emitter.emit("input.text", {"text": key}))
        else:
            backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text(f"/swarm watch {successor.batch}")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_roster is not None and "o Result" in backend.plain_text())
        roster = host.swarm_roster
        tree_view = roster.graph.tree_view
        tree_view.expand(roster.batch)
        tree_view.move_cursor_edge(True)
        roster.surface.tree.focus_manager.request_focus(tree_view, "select-continued-worker")
        assert roster.graph.selected_node.task_id == f"{successor.batch}/1", backend.plain_text()
        press("o")
        await wait_for(lambda: roster.result_view is not None and "b Compare predecessor" in backend.plain_text())
        press("b")
        await wait_for(lambda: "follow-up result" in backend.plain_text() and "private result" in backend.plain_text())
        press("Esc")
        await wait_for(lambda: roster.comparison_view is None and "b Compare predecessor" in backend.plain_text())
        press("b")
        await wait_for(lambda: roster.comparison_view is not None and "v council" in backend.plain_text())
        press("v")
        await wait_for(lambda: host.picker is not None and host.swarm_roster is None)
        picker = host.picker
        expected = {f"{successor.batch}:1@1": current, f"{source.batch}:2@1": previous}
        assert set(picker.findings) == expected.keys()
        for key, ref in expected.items():
            assert picker.finding_rows[key]["result_sequence"] == ref.receipt
            assert picker._finding_read_scope(key) == (ref.batch, ref.ordinal, ref.generation)
        picker.question = "Should we accept the follow-up?"
        picker.options = ["accept", "review again"]
        picker.seats = [Seat.from_spec("reader=p/a"), Seat.from_spec("critic=q/b")]
        picker.start_preview()
        await wait_for(lambda: "Review council" in backend.plain_text())
        edit_command = next(action for index, action in enumerate(picker.list.actions)
                            if picker.list.model.at(index)["label"] == "Edit run command in chat")
        edit_command()
        await wait_for(lambda: host.picker is None and "--expect-evidence" in host.composer.value)
        assert all(f"--finding {key}" in host.composer.value for key in expected)
        assert not session._llmcore.calls

        host.composer.set_text(f"/swarm compare {successor.batch} 1@1 previous")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_comparison is not None and "a draft both" in backend.plain_text())
        assert host.swarm_comparison.review is not None
        press("a")
        await wait_for(lambda: host.swarm_comparison is None)
        draft = host.composer.value
        assert left.page.quote() in draft and right.page.quote() in draft
    finally:
        host.app.stop(reason="comparison verified")
        await run
