"""Historical continuation pins and capture isolation for a stable worker."""

import json

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_lineage import format_swarm_lineage, inspect_swarm_lineage
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_routes import MemberRoute
from wairu.sessions.swarm_streams import RecordedWorker
from wairu.sessions.trace import TraceRecorder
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
    await origin.record("open", "batch.opened", {"version": 1, "items": ["other", "private original"]})
    await origin.member_event(2, None, stream_origin=1)
    await origin.member_event(2, SubagentResult(
        ok=True, session_id=source.session, transcript=history, summary="private result",
        last_service={"provider": "fixture", "model": "model", "configured_instance": "fixture"},
    ))
    await origin.record("close", "batch.closed", {"state": "partial"})
    await destination.record("open", "batch.opened", {
        "version": 3, "items": ["private original"], "member_prompts": ["private followup"],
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


def _capture(journal, worker, path):
    stream = worker.turn_id(0)
    scope = {"stream": stream, "workspace": worker.workspace, "parent": worker.parent, "category": "swarm-turn"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened",
                   body={"llmcore_session_id": worker.session, "worker": worker.turn_identity(0, None)})
    journal.append(**scope, expected_tail=1, command="start", kind="attempt.started",
                   body={"step": 0, "worker_generation": 1})
    recorder = TraceRecorder(path, turn_id=stream, provider_attempts=True, worker={
        "batch": worker.batch, "member": worker.member, "generation": 1, "origin": 1, "iteration": 0, "after": 1,
    })
    try:
        with recorder.bind_context_sequences(None, None, model_start=(0, 2)), recorder.attempt(0, 0, 0):
            recorder._event(
                "provider.observation", attempt=1, phase="resolved", provider="fixture",
                provider_request="1" * 32, provider_attempt="2" * 32, observation_sequence=1,
                route_ordinal=1, observed_ns=1, dropped_before=0, streaming=False,
            )
    finally:
        recorder.close(0)


def test_chain_keeps_reviewed_cursor_and_resolves_captures_per_batch(tmp_path, lineage):
    journal, workspace, stable, source, successor = lineage
    old, new = tmp_path / "old capture.jsonl", tmp_path / "new capture.jsonl"
    _capture(journal, source, old)
    _capture(journal, successor, new)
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
