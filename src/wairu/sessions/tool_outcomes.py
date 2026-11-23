"""Shared interpretation of Wairu's tool results."""

from typing import Any


def shell_detached(tool_name: str, execution: dict) -> bool:
    payload = execution.get("result")
    return (
        tool_name == "run_command" and execution.get("success") is True and isinstance(payload, dict)
        and payload.get("status") == "detached" and "returncode" in payload and payload["returncode"] is None
        and isinstance(payload.get("job_id"), str)
    )


def detached_shell_summary(tool_name: str, execution: dict) -> dict:
    if not shell_detached(tool_name, execution):
        return {}
    payload = execution["result"]
    summary = {"state": "detached", "job_id": payload["job_id"]}
    if reason := payload.get("detach_reason"):
        summary["detach_reason"] = reason
    return summary


def tool_outcome_ok(tool_name: str, execution: dict[str, Any]) -> bool:
    """Interpret a completed invocation using Wairu's built-in tool result contracts."""
    if not execution.get("success"):
        return False
    payload = execution.get("result")
    if not isinstance(payload, dict):
        return True
    if payload.get("error") or payload.get("status") == "error":
        return False
    if tool_name in {"task", "agent_swarm"} and "ok" in payload:
        return payload["ok"] is True
    if tool_name == "batch_task" and isinstance(payload.get("results"), list):
        return all(isinstance(member, dict) and member.get("ok") is True for member in payload["results"])
    if tool_name == "run_command":
        return payload.get("returncode", 0) == 0 and not payload.get("timed_out", False)
    if tool_name == "edit_file":
        return payload.get("failed", 0) == 0
    return True


def tool_effect_ok(tool_name: str, execution: dict) -> bool:
    """A completed detach confirms the handoff, while the command's exit remains pending."""
    return shell_detached(tool_name, execution) or tool_outcome_ok(tool_name, execution)
