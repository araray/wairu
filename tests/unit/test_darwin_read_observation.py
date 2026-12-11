"""Boundary validation for private source-read recovery."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llmcore.agents.cognitive.models import ActResumeCheckpoint
from llmcore.models import ToolCall, ToolResult

from wairu.sessions.darwin_read_observation import READ_OBSERVATION, DarwinReadObservation
from wairu.sessions.saved_commands import approval_evidence_allowed


@pytest.fixture
def observation(monkeypatch):
    call = ToolCall(id="native-read", name="read_file_lines", arguments={"path": "source.txt"})
    act = ActResumeCheckpoint(session_id="origin", iteration=1, action=call)
    monkeypatch.setattr(ActResumeCheckpoint, "capture", lambda state: act)
    recording = SimpleNamespace(session_id="origin", checkpoint=AsyncMock())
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
@pytest.mark.parametrize("content,is_error", [
    ("λ" * 33, False),
    ("api_key=fixture-sensitive-value", False),
    ("Reader returned an error", True),
])
async def test_read_observation_skips_oversized_sensitive_or_failed_results(observation, content, is_error):
    writer, recording, state, call = observation
    await writer.save(state, call, ToolResult(tool_call_id=call.id, content=content, is_error=is_error))
    recording.checkpoint.assert_not_awaited()
