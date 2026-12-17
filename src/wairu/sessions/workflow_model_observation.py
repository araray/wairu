"""Read and record metadata for the original approved model.ask invocation."""

import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager, nullcontext

from wairu.sessions.recorded_http import format_wire_transfer
from wairu.sessions.recorded_provider import (
    format_client_timing,
    format_dispatch_timing,
    format_prepared_context,
    format_provider_phase,
    format_stream_activity,
    provider_activity_fields,
    provider_outcomes_in,
    provider_summary,
    record_provider_outcomes,
    valid_provider_summary,
)
from wairu.sessions.trace_catalog import workflow_model_captures_in
from wairu.sessions.trace_context import context_packing_rows
from wairu.sessions.workflow_maps import workflow_call_id
from wairu.sessions.workflow_model_recovery import MODEL_RETRY, model_start_receipts
from wairu.sessions.workflow_parent import workflow_effect

logger = logging.getLogger(__name__)
_REQUEST_POSITION = 0  # Each model.ask invocation has one pinned logical request.


def _receipts(db, workspace, run, step, record, sequence=None, *, live=False):
    call_id, request = record["call_id"], record["request"]
    if call_id != workflow_call_id(run, step) or call_id != request["completion_key"]:
        raise ValueError("Model observation differs from the workflow call")
    return model_start_receipts(
        db, workspace, workflow_effect(run, step, call_id, request), sequence, live=live,
    )


async def _workflow_start(writer, step, record, sequence):
    def read():
        with writer.journal.transaction(timeout=0.25) as db:
            db.execute("BEGIN")
            return _receipts(db, writer.workspace, writer.id, step, record, sequence, live=True)

    return await asyncio.to_thread(read)


@asynccontextmanager
async def record_workflow_model(writer, step, record, *, capture=None, sequence=None):
    """Observe a new dispatch. Local adoption never creates another observation."""
    try:
        start, approval = await _workflow_start(writer, step, record, sequence)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.debug("Workflow model observation unavailable (%s)", type(exc).__name__)
        yield None, None
        return
    scope = _scope(writer.id, step, record, start, approval)
    target = capture(writer, scope, workflow_effect(writer.id, step, record["call_id"], record["request"])) if capture else nullcontext()
    kind = MODEL_RETRY if sequence is not None else "step.started"
    async with (
        record_provider_outcomes(writer, _REQUEST_POSITION, start, start_kind=kind, prepared_counts=True) as observer,
        target as trace,
    ):
        yield observer, trace


def _scope(run, step, record, start, approval):
    return {"workflow": run, "step": step, "call_id": record["call_id"],
            "approval_sequence": approval, "start_sequence": start}


def workflow_model_scope_in(db, workspace, run, step, record, through):
    if record["state"] in {"pending", "awaiting_approval", "approved", "denied", "skipped"} or "call_id" not in record:
        return None
    try:
        start, approval = _receipts(db, workspace, run, step, record, record.get("model_attempt", {}).get("sequence"))
    except (KeyError, TypeError, ValueError):
        return None
    return _scope(run, step, record, start, approval) if start <= through else None


def workflow_model_activity_in(db, scope, record):
    observed = provider_outcomes_in(
        db, scope["workflow"], attempt_sequence=scope["start_sequence"], step=_REQUEST_POSITION,
    )
    service = record.get("service", {})
    usage = {}
    attempt = record.get("model_attempt", {}).get("attempt", record["call_id"])
    if isinstance(service, dict) and service.get("attempt") == attempt:
        usage = {key: value for key in ("prompt_tokens", "completion_tokens")
                 if type(value := service.get(key)) is int and 0 <= value < 2**63}
    if observed is None and not usage:
        return None
    return {**{key: scope[key] for key in ("call_id", "approval_sequence", "start_sequence")},
            **({"provider": provider_summary(observed)} if observed is not None else {}),
            **({"settled_usage": usage} if usage else {})}


def workflow_model_traces(store, run, step):
    report = store.show(run)
    record = report["steps"].get(step)
    if record is None:
        raise ValueError("Choose a recorded workflow model step")
    with store.journal.transaction() as db:
        db.execute("BEGIN")
        scope = workflow_model_scope_in(db, store.workspace, run, step, record, report["through_seq"])
        if scope is None:
            raise ValueError("The selected workflow model call has no verified start")
        return scope, workflow_model_captures_in(db, store.workspace, scope)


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
                parts.append(format_provider_phase(phase))
            parts.append(latest["provider_outcome"].replace("_", " "))
            lines.append(" · ".join(parts))
            if timing := format_dispatch_timing(latest.get("dispatch_timing")):
                lines.append(" · ".join(timing))
            if timing := format_client_timing(latest):
                lines.append(" · ".join(timing))
            if stream := format_stream_activity(latest.get("stream_activity")):
                lines.append(" · ".join(["Stream activity", *stream]))
            transport = []
            if "exchange" in latest:
                transport.append(f"Exchange {latest['exchange']}")
            if "status_code" in latest:
                transport.append(f"HTTP {latest['status_code']}")
            if transport:
                lines.append(" · ".join(transport))
            if transfer := format_wire_transfer(latest.get("http_transfer"), outcome=latest.get("http_outcome")):
                lines.append(" · ".join(transfer))
            if prepared := format_prepared_context(latest.get("prepared_context", {})):
                lines.append(" · ".join(["Prepared input", *prepared]))
            if packing := latest.get("context_packing"):
                lines.extend(f"{name} · {value}" for name, value in context_packing_rows(packing))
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
