"""Utilities for restoring autonomous session runtime state."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def restore_session_from_state(session: Any, state: Any) -> bool:
    """Restore Wairu counters and Darwin agent state from a checkpoint.

    Returns:
        True when a Darwin resume snapshot was restored, otherwise False. Basic
        Wairu session id/counter fields are restored whenever present.
    """
    session_id = getattr(state, "session_id", None)
    if session_id:
        session.session_id = session_id

    if hasattr(session, "_iteration"):
        session._iteration = int(getattr(state, "iteration", 0) or 0)
    if hasattr(session, "_total_cost"):
        session._total_cost = state_total_cost(state)

    extra = getattr(state, "extra", None)
    if not isinstance(extra, dict):
        return False

    approved_tools = extra.get("approved_tools")
    # Older checkpoints conflated interactive confirmations with name grants.
    if (extra.get("approved_tools_explicit") is True
            and isinstance(approved_tools, list) and hasattr(session, "_approved_tools")):
        session._approved_tools = {str(tool) for tool in approved_tools if str(tool)}

    pending_tool_approval = extra.get("pending_tool_approval")
    if isinstance(pending_tool_approval, list) and hasattr(
        session,
        "_darwin_pending_tool_approval",
    ):
        session._darwin_pending_tool_approval = [
            {key: value for key, value in item.items() if key != "request_id"}
            for item in pending_tool_approval if isinstance(item, dict)
        ]

    darwin_state = extra.get("darwin_state")
    if not isinstance(darwin_state, dict):
        return False

    resume_snapshot = darwin_state.get("resume_snapshot")
    if not isinstance(resume_snapshot, dict) and darwin_state.get("schema_version"):
        resume_snapshot = darwin_state
    if not isinstance(resume_snapshot, dict):
        return False

    try:
        from llmcore.agents.cognitive import EnhancedAgentState

        restored_state = EnhancedAgentState.from_resume_snapshot(resume_snapshot)
    except Exception as exc:
        logger.debug("Darwin agent state restore skipped: %s", exc)
        return False

    if hasattr(session, "_agent_state"):
        session._agent_state = restored_state
    session._darwin_resume_snapshot = resume_snapshot
    return True


def state_total_cost(state: Any) -> float:
    """Return accumulated cost from StateManager or RecoveryManager state."""
    value = getattr(state, "total_cost_usd", None)
    if value is None:
        value = getattr(state, "total_cost", 0.0)
    return float(value or 0.0)
