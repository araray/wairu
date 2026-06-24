from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from wairu.daemon.ipc import IPCRequest
from wairu.federation import (
    federate_daemon_status,
    federate_darwin_observability_event,
    federate_ipc_message,
    federate_plan_step,
    federate_session_result,
    federate_solver_state,
)
from wairu.solvers.base import PlanStep, SolverState

TRACE_CONTEXT = {
    "traceparent": "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01",
}


def test_federate_daemon_status_includes_trace_and_status_payload() -> None:
    status = {
        "running": True,
        "paused": False,
        "pid": 1234,
        "socket": "/tmp/wairu.sock",
        "goal": "Fix tests",
        "iteration": 7,
        "total_cost": 0.25,
        "uptime_seconds": 15.5,
        "heartbeat_running": True,
        "heartbeat_tasks": 2,
        "state_tracking": True,
        "last_response_preview": "All checks passed",
    }

    federated = federate_daemon_status(
        status,
        correlation_id="diag-1",
        trace_context=TRACE_CONTEXT,
    )

    assert federated.event_id == "wairu-daemon-status-1234-7-running"
    assert federated.source_system == "wairu"
    assert federated.source_component == "daemon.server"
    assert federated.category == "daemon"
    assert federated.event_type == "daemon.status.running"
    assert federated.correlation_id == "diag-1"
    assert federated.trace_id == "0123456789abcdef0123456789abcdef"
    assert federated.span_id == "fedcba9876543210"
    assert federated.iteration == 7
    assert federated.payload["goal"] == "Fix tests"
    assert federated.payload["heartbeat_tasks"] == 2


def test_federate_ipc_message_preserves_command_and_trace_context() -> None:
    message = IPCRequest(
        id="ipc-1",
        command="status",
        params={"verbose": True},
        trace_context=TRACE_CONTEXT,
    )

    federated = federate_ipc_message(message, correlation_id="corr-ipc")

    assert federated.source_system == "wairu"
    assert federated.source_component == "daemon.ipc"
    assert federated.category == "ipc"
    assert federated.event_type == "ipc.request.status"
    assert federated.correlation_id == "corr-ipc"
    assert federated.trace_id == "0123456789abcdef0123456789abcdef"
    assert federated.span_id == "fedcba9876543210"
    assert federated.payload == {
        "command": "status",
        "params": {"verbose": True},
    }


def test_federate_plan_step_preserves_trace_triple() -> None:
    started_at = datetime(2026, 6, 23, 12, 0, tzinfo=UTC)
    completed_at = started_at + timedelta(milliseconds=250)
    step = PlanStep(
        index=2,
        description="Read config",
        status="done",
        result_summary="Read config successfully",
        started_at=started_at,
        completed_at=completed_at,
        planned_input={"tool_name": "read_file", "path": "~/.wairu/config.toml"},
        resolved_context={"path": "/home/user/.wairu/config.toml"},
        output={"status": "ok", "bytes_read": 1523},
        kind="generic",
    )

    federated = federate_plan_step(
        step,
        session_id="sess-1",
        execution_id="exec-1",
        correlation_id="corr-plan",
    )

    assert federated.event_id == "wairu-plan-step-exec-1-2"
    assert federated.source_system == "wairu"
    assert federated.category == "solver"
    assert federated.event_type == "plan_step.done"
    assert federated.session_id == "sess-1"
    assert federated.execution_id == "exec-1"
    assert federated.iteration == 2
    assert federated.phase == "plan"
    assert federated.duration_ms == 250
    assert federated.payload["planned_input"] == {
        "tool_name": "read_file",
        "path": "~/.wairu/config.toml",
    }
    assert federated.payload["resolved_context"] == {
        "path": "/home/user/.wairu/config.toml",
    }
    assert federated.payload["output"] == {"status": "ok", "bytes_read": 1523}


def test_federate_solver_state_maps_plan_steps() -> None:
    state = SolverState(goal="test")
    state.set_plan_typed(
        [
            {
                "description": "Inspect",
                "planned_input": {"target": "repo"},
            },
            {"description": "Patch"},
        ]
    )
    state.record_step_execution(
        resolved_context={"target": "/repo"},
        output={"status": "ok"},
    )

    events = federate_solver_state(state, session_id="sess-state")

    assert [event.event_type for event in events] == [
        "plan_step.active",
        "plan_step.pending",
    ]
    assert events[0].payload["planned_input"] == {"target": "repo"}
    assert events[0].payload["resolved_context"] == {"target": "/repo"}
    assert events[0].payload["output"] == {"status": "ok"}
    assert all(event.session_id == "sess-state" for event in events)


def test_federate_darwin_observability_event_uses_wairu_source() -> None:
    summary = {
        "event_id": "evt-darwin-1",
        "timestamp": "2026-06-23T12:01:00+00:00",
        "session_id": "fly-sess-1",
        "execution_id": "exec-darwin",
        "category": "rag",
        "event_type": "context_failure",
        "severity": "warning",
        "iteration": 3,
        "phase": "perceive",
        "error_type": "retrieval_empty",
        "recoverable": True,
        "data": {"query": "auth flow"},
    }

    federated = federate_darwin_observability_event(summary, session_id="sess-1")

    assert federated.event_id == "evt-darwin-1"
    assert federated.source_system == "wairu"
    assert federated.source_component == "darwin.observability"
    assert federated.category == "rag"
    assert federated.event_type == "context_failure"
    assert federated.session_id == "sess-1"
    assert federated.execution_id == "exec-darwin"
    assert federated.iteration == 3
    assert federated.phase == "perceive"
    assert federated.payload["query"] == "auth flow"
    assert federated.payload["error_type"] == "retrieval_empty"
    assert federated.payload["recoverable"] is True


def test_federate_session_result_includes_iteration_and_darwin_events() -> None:
    result = {
        "iteration": 4,
        "phase": "think",
        "response": "Finished a useful step",
        "cost": 0.01,
        "tokens": 123,
        "goal_complete": False,
        "needs_escalation": True,
        "escalation_message": "Need approval",
        "tools_executed": [{"tool_name": "write_file", "success": True}],
        "darwin_observability_events": [
            {
                "event_id": "evt-rag-1",
                "category": "rag",
                "event_type": "documents_retrieved",
                "num_results": 2,
            }
        ],
    }

    events = federate_session_result(
        result,
        session_id="sess-result",
        execution_id="exec-result",
        correlation_id="corr-result",
    )

    assert len(events) == 2
    assert events[0].event_id == "wairu-iteration-exec-result-4"
    assert events[0].category == "session"
    assert events[0].event_type == "session.iteration_completed"
    assert events[0].severity == "warning"
    assert events[0].payload["tokens"] == 123
    assert events[0].payload["token_count_source"] == "usage"
    assert events[0].payload["response_preview"] == "Finished a useful step"
    assert events[1].event_id == "evt-rag-1"
    assert events[1].source_component == "darwin.observability"
    assert events[1].correlation_id == "corr-result"


def test_federate_session_result_estimates_response_tokens_when_usage_missing() -> None:
    result = {
        "iteration": 4,
        "phase": "think",
        "response": "Finished a useful step",
        "model": "gpt-4o",
    }

    with patch("wairu.federation.count_tokens", return_value=5) as mock_count:
        events = federate_session_result(result, session_id="sess-result")

    assert events[0].payload["tokens"] == 5
    assert events[0].payload["response_tokens_estimate"] == 5
    assert events[0].payload["token_count_source"] == "llmcore.count_tokens.response"
    mock_count.assert_called_once_with("Finished a useful step", model="gpt-4o")
