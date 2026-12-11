"""Helpers for bounded autonomous checkpoint metadata."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def build_checkpoint_extra(result: dict[str, Any], session: Any) -> dict[str, Any]:
    """Build JSON-safe extra checkpoint metadata for autonomous state."""
    execution_engine = result.get("engine") or getattr(session, "execution_engine", "lite")
    if _is_unittest_mock(execution_engine):
        execution_engine = "lite"

    extra: dict[str, Any] = {
        "execution_engine": str(execution_engine or "lite"),
    }
    if "darwin_iterations" in result:
        extra["darwin_iterations"] = result.get("darwin_iterations", 0)
    if "darwin_state" in result:
        extra["darwin_state"] = result.get("darwin_state") or {}
    elif (darwin_state := session_darwin_state(session)) is not None:
        extra["darwin_state"] = darwin_state
    if "darwin_iteration_summaries" in result:
        extra["darwin_iteration_summaries"] = result.get("darwin_iteration_summaries") or []
    if "pending_tool_approval" in result:
        extra["pending_tool_approval"] = result.get("pending_tool_approval") or []
    elif hasattr(session, "_darwin_pending_tool_approval"):
        pending = getattr(session, "_darwin_pending_tool_approval", None)
        if isinstance(pending, list) and pending:
            extra["pending_tool_approval"] = json_safe_checkpoint_value(pending)
    approved_tools = getattr(session, "_approved_tools", None)
    if isinstance(approved_tools, (set, list, tuple)) and approved_tools:
        extra["approved_tools"] = sorted(str(tool) for tool in approved_tools)
        extra["approved_tools_explicit"] = True
    if "darwin_observability_events" in result:
        extra["darwin_observability_events"] = (
            result.get("darwin_observability_events") or []
        )
    return extra


def session_darwin_state(session: Any) -> dict[str, Any] | None:
    """Return the latest Darwin state snapshot directly from the session."""
    getter = getattr(session, "get_darwin_state_snapshot", None)
    if callable(getter) and not _is_unittest_mock(getter):
        try:
            snapshot = getter()
        except Exception as exc:
            logger.debug("Session Darwin snapshot failed: %s", exc)
        else:
            if isinstance(snapshot, dict):
                return snapshot

    session_vars = getattr(session, "__dict__", {})
    agent_state = session_vars.get("_agent_state") if isinstance(session_vars, dict) else None
    if agent_state is None:
        return None

    snapshot: dict[str, Any] = {
        "session_id": str(getattr(agent_state, "session_id", "") or ""),
    }
    for source_name, target_name in (
        ("iteration_count", "iteration_count"),
        ("progress_estimate", "progress_estimate"),
        ("current_plan_step_index", "current_plan_step_index"),
        ("total_tokens_used", "total_tokens_used"),
        ("total_tool_calls", "total_tool_calls"),
    ):
        value = getattr(agent_state, source_name, None)
        if value is not None:
            snapshot[target_name] = json_safe_checkpoint_value(value)

    plan = getattr(agent_state, "plan", None)
    if plan:
        snapshot["plan"] = [str(item)[:500] for item in list(plan)[:20]]
    statuses = getattr(agent_state, "plan_steps_status", None)
    if statuses:
        snapshot["plan_steps_status"] = [str(item)[:80] for item in list(statuses)[:20]]

    to_resume_snapshot = getattr(agent_state, "to_resume_snapshot", None)
    if callable(to_resume_snapshot):
        try:
            snapshot["resume_snapshot"] = to_resume_snapshot(
                max_iterations=5,
                max_string_chars=4000,
                max_observation_chars=2000,
            )
        except Exception as exc:
            logger.debug("Agent resume snapshot failed: %s", exc)

    return snapshot if len(snapshot) > 1 else None


def json_safe_checkpoint_value(value: Any) -> Any:
    """Return a bounded JSON-safe value for checkpoint metadata."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {
            str(key)[:120]: json_safe_checkpoint_value(item)
            for key, item in list(value.items())[:50]
        }
    if isinstance(value, (list, tuple, set)):
        return [json_safe_checkpoint_value(item) for item in list(value)[:50]]
    if hasattr(value, "model_dump"):
        try:
            return json_safe_checkpoint_value(value.model_dump(mode="json"))
        except Exception:
            pass
    return str(value)[:1000]


def _is_unittest_mock(value: Any) -> bool:
    """Return True for unittest.mock objects without importing test helpers."""
    return value.__class__.__module__.startswith("unittest.mock")


__all__ = [
    "build_checkpoint_extra",
    "json_safe_checkpoint_value",
    "session_darwin_state",
]
