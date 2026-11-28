"""Read and record metadata for the original approved model.ask invocation."""

import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager

from wairu.sessions.recorded_provider import (
    provider_activity_fields,
    provider_outcomes_in,
    provider_summary,
    record_provider_outcomes,
    valid_provider_summary,
)
from wairu.sessions.workflow_maps import workflow_call_id
from wairu.sessions.workflow_parent import workflow_effect, workflow_start_receipts
from wairu.sessions.workflow_plan import ASK

logger = logging.getLogger(__name__)
_REQUEST_POSITION = 0  # Each model.ask invocation has one pinned logical request.


def _receipts(db, workspace, run, step, record, *, live=False):
    call_id, request = record["call_id"], record["request"]
    if call_id != workflow_call_id(run, step) or call_id != request["completion_key"]:
        raise ValueError("Model observation differs from the workflow call")
    _, start, approval = workflow_start_receipts(
        db, workspace, workflow_effect(run, step, call_id, request), tool=ASK, live=live,
    )
    return start, approval


async def _workflow_start(writer, step, record):
    def read():
        with writer.journal.transaction(timeout=0.25) as db:
            db.execute("BEGIN")
            return _receipts(db, writer.workspace, writer.id, step, record, live=True)

    return await asyncio.to_thread(read)


@asynccontextmanager
async def record_workflow_model(writer, step, record):
    """Observe a new dispatch. Local adoption never creates another observation."""
    try:
        start, _ = await _workflow_start(writer, step, record)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.debug("Workflow model observation unavailable (%s)", type(exc).__name__)
        yield None
        return
    async with record_provider_outcomes(
        writer, _REQUEST_POSITION, start, start_kind="step.started", prepared_counts=True,
    ) as observer:
        yield observer


def workflow_model_activity_in(db, workspace, run, step, record, through):
    if record["state"] in {"pending", "awaiting_approval", "approved", "denied", "skipped"} or "call_id" not in record:
        return None
    try:
        start, approval = _receipts(db, workspace, run, step, record)
    except (KeyError, TypeError, ValueError):
        return None
    if start > through:
        return None
    observed = provider_outcomes_in(db, run, attempt_sequence=start, step=_REQUEST_POSITION)
    service = record.get("service", {})
    usage = {}
    if isinstance(service, dict) and service.get("attempt") == record["call_id"]:
        usage = {key: value for key in ("prompt_tokens", "completion_tokens")
                 if type(value := service.get(key)) is int and 0 <= value < 2**63}
    if observed is None and not usage:
        return None
    return {"call_id": record["call_id"], "approval_sequence": approval, "start_sequence": start,
            **({"provider": provider_summary(observed)} if observed is not None else {}),
            **({"settled_usage": usage} if usage else {})}


def format_workflow_model_activity(activity):
    if not isinstance(activity, dict) or type(activity.get("start_sequence")) is not int:
        return []
    lines = []
    if valid_provider_summary(summary := activity.get("provider")):
        latest = provider_activity_fields(summary)
        if latest:
            lines.append(f"Model request #{activity['start_sequence']} · {latest['instance']}:{latest['model']}")
            parts = []
            if phase := latest.get("provider_phase"):
                parts.append(phase.replace("_", " "))
            parts.append(latest["provider_outcome"].replace("_", " "))
            lines.append(" · ".join(parts))
            transport = []
            if "exchange" in latest:
                transport.append(f"Exchange {latest['exchange']}")
            if "status_code" in latest:
                transport.append(f"HTTP {latest['status_code']}")
            if transport:
                lines.append(" · ".join(transport))
            if context := summary["routes"][-1].get("prepared_context"):
                prepared = [f"{context[key]:,} {label}" for key, label in (
                    ("messages", "messages"), ("tools", "tool declarations"),
                    ("estimated_input_tokens", "estimated input tokens"), ("context_capacity_tokens", "available input tokens"),
                ) if key in context]
                lines.append(" · ".join(["Prepared input", *prepared]))
        if failure := summary.get("failure"):
            from wairu.sessions.provider_failure import format_provider_failure

            lines.append(format_provider_failure(failure))
    usage = activity.get("settled_usage")
    if not isinstance(usage, dict):
        return lines
    if counts := [f"{value:,} {label}" for key, label in (
        ("prompt_tokens", "input tokens"), ("completion_tokens", "output tokens"),
    ) if type(value := usage.get(key)) is int and value >= 0]:
        lines.append(" · ".join(["Settled usage", *counts]))
    return lines
