"""Boundary validation for private source-read recovery and context."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llmcore.agents.cognitive.models import ActResumeCheckpoint
from llmcore.models import ToolCall, ToolResult

from wairu.sessions.darwin_read_observation import READ_OBSERVATION, DarwinReadObservation
from wairu.sessions.darwin_source_history import (
    UNVERIFIED_HISTORY_POLICY,
    _bounded_grep_coordinates,
    grep_source_history_enabled,
    plain_source_history_enabled,
    source_history_enabled,
    withhold_unverified_history,
)
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.process_jobs import READ_SWARM_RESULT
from wairu.sessions.saved_commands import approval_evidence_allowed


def test_explicit_foreground_source_retirement_requires_projection_and_edit_observation():
    config = {"retire_stale_tool_sources": True}
    legacy = SimpleNamespace()
    modern = SimpleNamespace(with_history_summary_projection=lambda project: project)

    assert not source_history_enabled({}, legacy, observe_edits=True)
    with pytest.raises(ValueError, match="requires llmcore with Darwin history projection"):
        source_history_enabled(config, legacy, observe_edits=True)
    with pytest.raises(ValueError, match="requires Darwin file edit observation"):
        source_history_enabled(config, modern, observe_edits=False)
    assert source_history_enabled(config, modern, observe_edits=True)
    assert not source_history_enabled({"retire_stale_tool_sources": False}, modern, observe_edits=True)
    assert not plain_source_history_enabled({}, False)
    with pytest.raises(ValueError, match="requires retire_stale_tool_sources"):
        plain_source_history_enabled({"retire_whole_file_sources": True}, False)
    assert grep_source_history_enabled({}, True)
    assert not grep_source_history_enabled({"retire_grep_sources": False}, True)
    with pytest.raises(ValueError, match="requires retire_stale_tool_sources"):
        grep_source_history_enabled({"retire_grep_sources": True}, False)


def test_unverified_restored_source_policy_requires_live_checks():
    assert not withhold_unverified_history({}, live_checks=True)
    assert withhold_unverified_history({UNVERIFIED_HISTORY_POLICY: True}, live_checks=True)
    with pytest.raises(ValueError, match=UNVERIFIED_HISTORY_POLICY):
        withhold_unverified_history({UNVERIFIED_HISTORY_POLICY: True}, live_checks=False)
    with pytest.raises(ValueError, match=UNVERIFIED_HISTORY_POLICY):
        withhold_unverified_history({UNVERIFIED_HISTORY_POLICY: "true"}, live_checks=True)


def test_clipped_grep_projection_retains_whole_coordinates_within_budget(tmp_path):
    affected = {"source_revision_superseded": True, "read_current": {
        "path": str(tmp_path / "a.py"), "expected_revision": "sha256:" + "a" * 64,
    }}
    retained = [{"path": str(tmp_path / f"unchanged_{i}.py"), "expected_revision": "sha256:" + "b" * 64}
                for i in range(100)]
    bound = len(json_line({
        "source_revision_superseded": True, "rerun_search": True, "superseded_files": [affected],
        "read_again": retained[:1], "omitted_file_coordinates": True,
    }))
    projected = _bounded_grep_coordinates([affected], retained, bound)

    assert len(json_line(projected)) <= bound
    assert projected["omitted_file_coordinates"] and projected["rerun_search"]
    assert projected["superseded_files"] == [affected]
    assert projected["read_again"] == retained[:1]


@pytest.fixture
def observation(monkeypatch):
    call = ToolCall(id="native-read", name="read_file_lines", arguments={"path": "source.txt"})
    act = ActResumeCheckpoint(session_id="origin", iteration=1, action=call)
    monkeypatch.setattr(ActResumeCheckpoint, "capture", lambda state: act)
    recording = SimpleNamespace(session_id="origin", extra={}, checkpoint=AsyncMock())
    writer = DarwinReadObservation(recording, 64, {}, lambda row: approval_evidence_allowed(None, row))
    state = SimpleNamespace(to_resume_snapshot=lambda **_: {"metrics": {"total_tool_calls": 3}})
    return writer, recording, state, call


@pytest.mark.asyncio
async def test_saved_read_validates_identity_digest_and_reader_scope(observation):
    writer, recording, state, call = observation
    result = ToolResult(tool_call_id=call.id, content="Original bytes — source page")
    await writer.save(state, call, result)
    args = recording.checkpoint.await_args.kwargs
    assert args["session_id"] == "origin"
    assert args["extra"]["state"]["metrics"]["total_tool_calls"] == 4
    saved = args["extra"][READ_OBSERVATION]
    assert saved["bytes"] == len(result.content.encode("utf-8"))
    restored = writer.load(saved, {call.name})
    assert restored.action == call and restored.result == result
    with pytest.raises(ValueError, match="admitted reader"):
        writer.load(saved, {"read_file_ranges"})
    with pytest.raises(ValueError, match="integrity"):
        writer.load({**saved, "result": {**saved["result"], "content": "Other page"}}, {call.name})


@pytest.mark.asyncio
async def test_saved_search_requires_the_admitted_search_policy(observation, monkeypatch):
    writer, recording, state, _ = observation
    call = ToolCall(id="native-search", name="grep", arguments={"pattern": "page"})
    act = ActResumeCheckpoint(session_id="origin", iteration=1, action=call)
    monkeypatch.setattr(ActResumeCheckpoint, "capture", lambda state: act)
    result = ToolResult(tool_call_id=call.id, content="Original match")
    enabled = DarwinReadObservation(recording, 64, {}, lambda _: True, workspace_searches=True)

    assert await enabled.save(state, call, result)
    saved = recording.checkpoint.await_args.kwargs["extra"][READ_OBSERVATION]
    assert enabled.load(saved, {"grep"}).result == result
    with pytest.raises(ValueError, match="admitted reader"):
        writer.load(saved, {"grep"})


@pytest.mark.asyncio
async def test_swarm_result_has_an_independent_recovery_allowance(observation, monkeypatch):
    file_reader, recording, state, file_call = observation
    swarm_reader = DarwinReadObservation(recording, 0, {}, lambda _: True, swarm_result_bytes=12)
    result = ToolResult(tool_call_id=file_call.id, content="Archived λ")
    assert not await swarm_reader.save(state, file_call, result)
    call = ToolCall(id="swarm-result", name=READ_SWARM_RESULT, arguments={"member": 1, "generation": 1})
    act = ActResumeCheckpoint(session_id="origin", iteration=1, action=call)
    monkeypatch.setattr(ActResumeCheckpoint, "capture", lambda _: act)
    result = result.model_copy(update={"tool_call_id": call.id})
    assert not await file_reader.save(state, call, result)
    assert await swarm_reader.save(state, call, result)
    saved = recording.checkpoint.await_args.kwargs["extra"][READ_OBSERVATION]
    assert swarm_reader.load(saved, {call.name}).result == result
    with pytest.raises(ValueError, match="byte limit"):
        file_reader.load(saved, {call.name})
    assert not await swarm_reader.save(state, call, result.model_copy(update={"content": "λ" * 7}))


@pytest.mark.asyncio
@pytest.mark.parametrize("content,is_error", [
    ("λ" * 33, False),
    ("api_key=fixture-sensitive-value", False),
    ("Reader returned an error", True),
])
async def test_read_observation_skips_oversized_sensitive_or_failed_results(observation, content, is_error):
    writer, recording, state, call = observation
    await writer.save(state, call, ToolResult(tool_call_id=call.id, content=content, is_error=is_error))
    recording.checkpoint.assert_not_awaited()
