"""Federated event helpers for Wairu.

This module adapts Wairu-local runtime shapes to the shared LLMCore ecosystem
event envelope. It is opt-in and does not replace daemon IPC, solver state, or
session checkpoint formats.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from typing import Any

from llmcore.observability.federation import (
    EcosystemEvent,
    SourceSystem,
    federate_wairu_ipc_message,
    trace_ids_from_context,
)
from llmcore.tokens import count_tokens


def federate_ipc_message(
    message: Any,
    *,
    correlation_id: str | None = None,
    source_component: str = "daemon.ipc",
) -> EcosystemEvent:
    """Normalize a Wairu daemon IPC message."""

    return federate_wairu_ipc_message(
        message,
        correlation_id=correlation_id,
        source_component=source_component,
    )


def federate_ipc_messages(
    messages: Iterable[Any],
    *,
    correlation_id: str | None = None,
    source_component: str = "daemon.ipc",
) -> list[EcosystemEvent]:
    """Normalize a collection of Wairu daemon IPC messages."""

    return [
        federate_ipc_message(
            message,
            correlation_id=correlation_id,
            source_component=source_component,
        )
        for message in messages
    ]


def federate_daemon_status(
    status: Any,
    *,
    correlation_id: str | None = None,
    trace_context: dict[str, str] | None = None,
    source_component: str = "daemon.server",
) -> EcosystemEvent:
    """Normalize a Wairu daemon status snapshot."""

    data = _mapping(status)
    running = bool(data.get("running"))
    paused = bool(data.get("paused"))
    state = "paused" if paused else "running" if running else "stopped"
    trace_ids = trace_ids_from_context(trace_context)

    return EcosystemEvent(
        event_id=_stable_event_id(
            "wairu-daemon-status",
            data.get("pid"),
            data.get("iteration"),
            state,
        ),
        timestamp=datetime.now(UTC),
        source_system=SourceSystem.WAIRU,
        source_component=source_component,
        category="daemon",
        event_type=f"daemon.status.{state}",
        severity="warning" if paused else "info",
        session_id=_string_value(data.get("session_id")),
        correlation_id=correlation_id,
        trace_id=trace_ids.get("trace_id"),
        span_id=trace_ids.get("span_id"),
        iteration=_coerce_int(data.get("iteration")),
        tags=["daemon", "status", state],
        payload={
            "running": running,
            "paused": paused,
            "pid": _coerce_int(data.get("pid")),
            "socket": _string_value(data.get("socket")),
            "goal": _string_value(data.get("goal")) or "",
            "total_cost": _coerce_float(data.get("total_cost")),
            "uptime_seconds": _coerce_float(data.get("uptime_seconds")),
            "heartbeat_running": bool(data.get("heartbeat_running")),
            "heartbeat_tasks": _coerce_int(data.get("heartbeat_tasks")),
            "state_tracking": bool(data.get("state_tracking")),
            "last_response_preview": _string_value(data.get("last_response_preview")) or "",
        },
    )


def federate_plan_step(
    step: Any,
    *,
    session_id: str | None = None,
    execution_id: str | None = None,
    correlation_id: str | None = None,
    source_component: str = "solvers.plan",
) -> EcosystemEvent:
    """Normalize a Wairu solver plan step, including its trace triple."""

    data = _mapping(step)
    index = _coerce_int(data.get("index"))
    status = _string_value(data.get("status")) or "unknown"
    kind = _string_value(data.get("kind")) or "generic"
    started_at = _coerce_datetime(data.get("started_at"))
    completed_at = _coerce_datetime(data.get("completed_at"))

    return EcosystemEvent(
        event_id=_stable_event_id("wairu-plan-step", execution_id or session_id, index),
        timestamp=completed_at or started_at or datetime.now(UTC),
        source_system=SourceSystem.WAIRU,
        source_component=source_component,
        category="solver",
        event_type=f"plan_step.{status}",
        severity="error" if status == "failed" else "info",
        session_id=session_id,
        execution_id=execution_id,
        correlation_id=correlation_id,
        iteration=index,
        phase="plan",
        duration_ms=_duration_ms(started_at, completed_at),
        tags=["plan_step", kind, status],
        payload={
            "index": index,
            "description": _string_value(data.get("description")) or "",
            "status": status,
            "kind": kind,
            "result_summary": _string_value(data.get("result_summary")) or "",
            "planned_input": _json_safe(data.get("planned_input")),
            "resolved_context": _json_safe(data.get("resolved_context")),
            "output": _json_safe(data.get("output")),
            "started_at": _isoformat(started_at),
            "completed_at": _isoformat(completed_at),
        },
    )


def federate_solver_state(
    state: Any,
    *,
    session_id: str | None = None,
    execution_id: str | None = None,
    correlation_id: str | None = None,
    source_component: str = "solvers.plan",
) -> list[EcosystemEvent]:
    """Normalize all plan steps in a Wairu solver state."""

    plan = getattr(state, "plan", None)
    if plan is None and isinstance(state, dict):
        plan = state.get("plan")
    if not isinstance(plan, list):
        return []

    return [
        federate_plan_step(
            step,
            session_id=session_id,
            execution_id=execution_id,
            correlation_id=correlation_id,
            source_component=source_component,
        )
        for step in plan
    ]


def federate_darwin_observability_event(
    event: Any,
    *,
    session_id: str | None = None,
    correlation_id: str | None = None,
    source_component: str = "darwin.observability",
) -> EcosystemEvent:
    """Normalize a bounded Darwin observability summary from Wairu."""

    data = _mapping(event)
    payload = _payload_from(data)
    event_id = _string_value(_first_present(data, "event_id", "id")) or _stable_event_id(
        "wairu-darwin",
        _first_present(data, "execution_id", "session_id") or session_id,
        _first_present(data, "timestamp"),
    )

    return EcosystemEvent(
        event_id=event_id,
        timestamp=_coerce_datetime(_first_present(data, "timestamp")) or datetime.now(UTC),
        source_system=SourceSystem.WAIRU,
        source_component=source_component,
        category=_string_value(_first_present(data, "category")) or "darwin",
        event_type=_string_value(_first_present(data, "event_type")) or "darwin_event",
        severity=_string_value(_first_present(data, "severity")) or "info",
        session_id=session_id or _string_value(_first_present(data, "session_id")),
        execution_id=_string_value(_first_present(data, "execution_id")),
        correlation_id=correlation_id or _string_value(_first_present(data, "correlation_id")),
        iteration=_coerce_int(_first_present(data, "iteration")),
        phase=_string_value(_first_present(data, "phase")),
        tags=_string_list(_first_present(data, "tags")),
        payload=payload,
    )


def federate_iteration_result(
    result: dict[str, Any],
    *,
    session_id: str | None = None,
    execution_id: str | None = None,
    correlation_id: str | None = None,
    source_component: str = "sessions.autonomous",
) -> EcosystemEvent:
    """Normalize a Wairu autonomous iteration result."""

    iteration = _coerce_int(result.get("iteration"))
    has_error = bool(result.get("error"))
    needs_escalation = bool(result.get("needs_escalation"))
    event_type = "session.iteration_failed" if has_error else "session.iteration_completed"

    return EcosystemEvent(
        event_id=_stable_event_id("wairu-iteration", execution_id or session_id, iteration),
        timestamp=datetime.now(UTC),
        source_system=SourceSystem.WAIRU,
        source_component=source_component,
        category="session",
        event_type=event_type,
        severity="error" if has_error else "warning" if needs_escalation else "info",
        session_id=session_id,
        execution_id=execution_id,
        correlation_id=correlation_id,
        iteration=iteration,
        phase=_string_value(result.get("phase")),
        duration_ms=_coerce_float(result.get("duration_ms")),
        payload=_iteration_payload(result),
    )


def federate_session_result(
    result: dict[str, Any],
    *,
    session_id: str | None = None,
    execution_id: str | None = None,
    correlation_id: str | None = None,
) -> list[EcosystemEvent]:
    """Normalize a Wairu iteration result plus nested Darwin summaries."""

    events = [
        federate_iteration_result(
            result,
            session_id=session_id,
            execution_id=execution_id,
            correlation_id=correlation_id,
        )
    ]
    for event in result.get("darwin_observability_events") or []:
        events.append(
            federate_darwin_observability_event(
                event,
                session_id=session_id,
                correlation_id=correlation_id,
            )
        )
    return events


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        if isinstance(mapped, dict):
            return dict(mapped)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        mapped = model_dump(mode="json")
        if isinstance(mapped, dict):
            return dict(mapped)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _first_present(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _payload_from(data: dict[str, Any]) -> dict[str, Any]:
    payload = data.get("data")
    normalized = dict(payload) if isinstance(payload, dict) else {}
    for key, value in data.items():
        if key in _ENVELOPE_KEYS or value is None:
            continue
        normalized.setdefault(key, _json_safe(value))
    return normalized


def _iteration_payload(result: dict[str, Any]) -> dict[str, Any]:
    tokens, token_source = _iteration_token_metadata(result)
    payload: dict[str, Any] = {
        "cost": _coerce_float(result.get("cost")),
        "tokens": tokens,
        "token_count_source": token_source,
        "goal_complete": bool(result.get("goal_complete")),
        "needs_escalation": bool(result.get("needs_escalation")),
        "escalation_message": _string_value(result.get("escalation_message")) or "",
        "solver": _json_safe(result.get("solver")),
        "tools_executed": _json_safe(result.get("tools_executed") or []),
    }
    if token_source == "llmcore.count_tokens.response":
        payload["response_tokens_estimate"] = tokens
    response = result.get("response")
    if response:
        payload["response_preview"] = str(response)[:1000]
    return payload


def _iteration_token_metadata(result: dict[str, Any]) -> tuple[int | None, str]:
    usage_tokens = _coerce_int(_first_present(result, "tokens_used", "tokens"))
    if usage_tokens and usage_tokens > 0:
        return usage_tokens, "usage"

    response = result.get("response")
    if response:
        return (
            count_tokens(str(response), model=_string_value(result.get("model"))),
            "llmcore.count_tokens.response",
        )

    return usage_tokens, "missing"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    return str(value)


def _string_value(value: Any) -> str | None:
    if value is None:
        return None
    enum_value = getattr(value, "value", None)
    if enum_value is not None:
        return str(enum_value)
    return str(value)


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def _duration_ms(started_at: datetime | None, completed_at: datetime | None) -> float | None:
    if started_at is None or completed_at is None:
        return None
    return max((completed_at - started_at).total_seconds() * 1000, 0.0)


def _isoformat(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _stable_event_id(prefix: str, *parts: Any) -> str:
    normalized = [str(part) for part in parts if part is not None and str(part) != ""]
    return "-".join([prefix, *normalized]) if normalized else prefix


_ENVELOPE_KEYS = {
    "category",
    "correlation_id",
    "data",
    "duration_ms",
    "event_id",
    "event_type",
    "execution_id",
    "id",
    "iteration",
    "phase",
    "session_id",
    "severity",
    "source",
    "source_component",
    "tags",
    "timestamp",
}


__all__ = [
    "EcosystemEvent",
    "SourceSystem",
    "federate_daemon_status",
    "federate_darwin_observability_event",
    "federate_ipc_message",
    "federate_ipc_messages",
    "federate_iteration_result",
    "federate_plan_step",
    "federate_session_result",
    "federate_solver_state",
]
