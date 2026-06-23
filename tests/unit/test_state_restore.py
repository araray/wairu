"""Tests for session checkpoint restoration helpers."""

from __future__ import annotations

from types import SimpleNamespace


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
