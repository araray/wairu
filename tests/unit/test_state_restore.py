"""Tests for session checkpoint restoration helpers."""

from __future__ import annotations

from types import SimpleNamespace


def test_restore_session_from_state_preserves_darwin_history_and_counter() -> None:
    """Wairu resumes llmcore's logical iteration count and prompt history."""
    from llmcore.agents.cognitive import EnhancedAgentState
    from llmcore.agents.cognitive.models import (
        ActOutput,
        CycleIteration,
        ObserveOutput,
        ThinkOutput,
    )
    from llmcore.models import ToolCall, ToolResult

    from wairu.sessions.state_restore import restore_session_from_state

    tool_call = ToolCall(id="call-1", name="inspect_file", arguments={"path": "src/app.py"})
    original_state = EnhancedAgentState(
        goal="Continue implementation",
        session_id="darwin-session-history",
    )
    iteration = CycleIteration(iteration_number=1)
    iteration.think_output = ThinkOutput(
        thought="Inspect the file first",
        proposed_action=tool_call,
    )
    iteration.act_output = ActOutput(
        tool_result=ToolResult(tool_call_id="call-1", content="file contents"),
        success=True,
        execution_time_ms=3.5,
    )
    iteration.observe_output = ObserveOutput(observation="found the state restore hook")
    iteration.mark_completed(success=True)
    original_state.add_iteration(iteration)
    original_state.mark_context_compressed(
        reason="history_budget",
        tokens_before=2000,
        tokens_after=800,
    )

    checkpoint = SimpleNamespace(
        session_id="wairu-session-history",
        iteration=1,
        total_cost_usd=0.10,
        extra={"darwin_state": {"resume_snapshot": original_state.to_resume_snapshot()}},
    )
    session = SimpleNamespace(
        session_id="old-session",
        _iteration=0,
        _total_cost=0.0,
        _agent_state=None,
    )

    restored = restore_session_from_state(session, checkpoint)

    assert restored is True
    assert session._agent_state.iteration_count == 1
    assert session._agent_state.should_compress_context(min_iterations_between=2) is False
    summaries = session._agent_state.recent_history_summaries()
    assert summaries[0]["action"]["name"] == "inspect_file"
    assert summaries[0]["observation"]["content"] == "found the state restore hook"
    assert session._darwin_resume_snapshot["metrics"]["iteration_count"] == 1


def test_restore_session_from_state_rehydrates_pending_darwin_action() -> None:
    """Wairu preserves llmcore's pending action state across checkpoints."""
    from llmcore.agents.cognitive import EnhancedAgentState
    from llmcore.agents.cognitive.models import ValidateInput
    from llmcore.models import ToolCall

    from wairu.sessions.state_restore import restore_session_from_state

    pending_call = ToolCall(
        id="call-approve",
        name="delete_file",
        arguments={"path": "/tmp/wairu-needs-approval"},
    )
    original_state = EnhancedAgentState(
        goal="Review a pending dangerous action",
        session_id="darwin-session-001",
        pending_tool_call=pending_call,
        pending_validation=ValidateInput(
            goal="Review a pending dangerous action",
            proposed_action=pending_call,
            reasoning="The action deletes a file and needs operator approval.",
            risk_tolerance="low",
        ),
        awaiting_human_approval=True,
        pending_approval_prompt="Approve deleting /tmp/wairu-needs-approval?",
    )

    checkpoint = SimpleNamespace(
        session_id="wairu-session-001",
        iteration=4,
        total_cost_usd=0.42,
        extra={"darwin_state": {"resume_snapshot": original_state.to_resume_snapshot()}},
    )
    session = SimpleNamespace(
        session_id="old-session",
        _iteration=0,
        _total_cost=0.0,
        _agent_state=None,
    )

    restored = restore_session_from_state(session, checkpoint)

    assert restored is True
    assert session.session_id == "wairu-session-001"
    assert session._iteration == 4
    assert session._total_cost == 0.42
    assert session._agent_state.session_id == "darwin-session-001"
    assert session._agent_state.awaiting_human_approval is True
    assert session._agent_state.pending_approval_prompt == (
        "Approve deleting /tmp/wairu-needs-approval?"
    )
    assert session._agent_state.pending_tool_call.id == "call-approve"
    assert session._agent_state.pending_tool_call.name == "delete_file"
    assert session._agent_state.pending_tool_call.arguments == {
        "path": "/tmp/wairu-needs-approval"
    }
    assert session._agent_state.pending_validation is not None
    assert session._agent_state.pending_validation.proposed_action.id == "call-approve"
    assert session._darwin_resume_snapshot["pending_tool_call"]["name"] == "delete_file"


def test_restore_session_from_recovery_checkpoint_uses_total_cost() -> None:
    """RecoveryManager checkpoints store cost as total_cost, not total_cost_usd."""
    from wairu.sessions.state_restore import restore_session_from_state

    checkpoint = SimpleNamespace(
        session_id="recovery-session",
        iteration=3,
        total_cost=0.55,
        extra={},
    )
    session = SimpleNamespace(
        session_id="old-session",
        _iteration=0,
        _total_cost=0.0,
    )

    restored = restore_session_from_state(session, checkpoint)

    assert restored is False
    assert session.session_id == "recovery-session"
    assert session._iteration == 3
    assert session._total_cost == 0.55
