"""Follow workflow steps and the native traces of their verified child calls."""

import json
from datetime import datetime, timedelta
from time import sleep

from wairu.host.job_access import plain_output
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED, RANKED_SEARCH_REVOKED_NOTICE
from wairu.sessions.council_trace_watch import CouncilTraceWatch
from wairu.sessions.council_watch import format_council_watch, read_council_watch
from wairu.sessions.journal import JournalWriter
from wairu.sessions.spending import format_budget_denial
from wairu.sessions.swarm_parent import workflow_parent_start
from wairu.sessions.swarm_routes import SWARM_DESTINATION_CHANGED
from wairu.sessions.swarm_trace_watch import SwarmTraceWatch
from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot
from wairu.sessions.trace_catalog import workflow_model_captures_in
from wairu.sessions.workflow_council_binding import council_workflow_receipts
from wairu.sessions.workflow_councils import COUNCIL_BUDGET_WAIT, COUNCIL_CLIENT_UNAVAILABLE, COUNCIL_UNCONFIRMED
from wairu.sessions.workflow_model_recovery import MODEL_BUDGET_WAIT, MODEL_RUNTIME_BLOCKS
from wairu.sessions.workflow_model_observation import (
    format_workflow_model_activity,
    workflow_model_activity_in,
    workflow_model_scope_in,
)
from wairu.sessions.workflow_model_trace_watch import WorkflowModelTraceWatch
from wairu.sessions.workflow_plan import ASK, COUNCIL, REVIEW
from wairu.sessions.workflow_swarms import (
    REVIEW_BUDGET_WAIT,
    REVIEW_CLIENT_UNAVAILABLE,
    REVIEW_DISPATCH_PAUSED,
    REVIEW_UNCONFIRMED,
)
from wairu.sessions.workflow_views import observed_workflow
from wairu.sessions.workflows import ACTIVE_STATES

_SCHEMA = "wairu.workflow.watch.v1"
_CHILD_OPENINGS = {COUNCIL: ("council", "council.opened"), REVIEW: ("swarm", "batch.opened")}
_TIME_MARKS = {
    "step.approval_requested": "approval_requested_at",
    "step.decided": "approval_decided_at",
    "step.started": "started_at",
    "step.finished": "finished_at",
}


def _step_times(db, run, through):
    times = {}
    for row in db.execute("""
        SELECT kind, at, json_extract(body,'$.step') AS step FROM events
        WHERE stream=? AND seq<=? AND kind IN ('step.approval_requested','step.decided','step.started','step.finished')
        ORDER BY seq
    """, (run, through)):
        times.setdefault(row["step"], {})[_TIME_MARKS[row["kind"]]] = row["at"]
    for marks in times.values():
        for start, end, label in (
            ("approval_requested_at", "approval_decided_at", "approval_wait_ms"),
            ("started_at", "finished_at", "step_wall_ms"),
        ):
            if start in marks and end in marks:
                duration = datetime.fromisoformat(marks[end]) - datetime.fromisoformat(marks[start])
                if duration >= timedelta(0):
                    marks[label] = duration // timedelta(milliseconds=1)
    return times


def _child_binding(db, store, run, step, tool, child):
    category, kind = _CHILD_OPENINGS[tool]
    parent = f"workflow-{run}"
    row = db.execute("""
        SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
    """, (child, store.workspace, parent, category, kind)).fetchone()
    if row is None:
        return None
    writer = JournalWriter(store.journal, store.workspace, parent, category, child)
    opened = json.loads(row["body"])
    if category == "council":
        binding = council_workflow_receipts(db, writer, opened)
        owner, node, start = binding["run"], binding["step"], binding["started_sequence"]
    else:
        binding = workflow_parent_start(db, writer, opened["parent_effect"], opened)
        owner, node, start = binding["run_id"], binding["step"], binding["start_sequence"]
    if (owner, node) != (run, step):
        raise ValueError("Native child belongs to another workflow step")
    return {"kind": category, "id": child, "approval_sequence": binding["approval_sequence"],
            "start_sequence": start}


def _snapshot(store, run_id, step, *, recorded_captures=False):
    run = observed_workflow(store, run_id)
    records = run["steps"]
    if step is not None and step not in records:
        raise ValueError("Choose an admitted workflow step or mapped child")
    tools = {spec["id"]: spec["tool"] for spec in run["plan"]["steps"]}
    steps, model_captures = [], []
    with store.journal.transaction() as db:
        db.execute("BEGIN")
        times = _step_times(db, run_id, run["through_seq"])
        for sid, record in records.items():
            parent = record.get("map_step") or record.get("program_step")
            if step is not None and step not in (sid, parent):
                continue
            tool = record.get("program_tool") or tools[parent or sid]
            row = {"step": sid, "tool": tool, "state": record["state"], **times.get(sid, {})}
            if reason := record.get("reason"):
                row["reason"] = reason
            if denial := record.get("budget_denial") or record.get("service", {}).get("budget_denial"):
                row["budget_denial"] = denial
            if record.get("recovery_pending"):
                row["recovery_pending"] = True
            if row.get("recovery_pending") or row.get("reason") == RANKED_SEARCH_REVOKED:
                service = record.get("service", {})
                for key in (
                    "pending_reviewers", "unconfirmed", "budget_waiting", "authorized_retry", "review_resend",
                    "prior_unconfirmed",
                ):
                    if key in service:
                        row[key] = service[key]
                if "attempt_number" in service:
                    row["model_recovery"] = service
            if parent:
                row["parent_step"] = parent
            if row["state"] == "awaiting_approval":
                row.update(approval=record["approval"])
                if "approval_expires_at" in record:
                    row["approval_expires_at"] = record["approval_expires_at"]
            if tool == ASK and "started_at" in row:
                scope = workflow_model_scope_in(db, store.workspace, run_id, sid, record, run["through_seq"])
                if scope is not None:
                    if activity := workflow_model_activity_in(db, scope, record):
                        row["model_activity"] = activity
                    if recorded_captures:
                        model_captures.extend(reversed(workflow_model_captures_in(db, store.workspace, scope)))
            if tool in _CHILD_OPENINGS and (child := record.get("call_id")) is not None:
                try:
                    binding = _child_binding(db, store, run_id, sid, tool, child)
                except (KeyError, TypeError, ValueError):
                    row["child_state"] = "unavailable"
                else:
                    if binding is not None and binding["start_sequence"] <= run["through_seq"]:
                        row["child"] = binding
            steps.append(row)
    snapshot = {"schema": _SCHEMA, "type": "watch.workflow", "workflow_id": run_id,
                "state": run["state"], "through_seq": run["through_seq"],
                "coordinator_active": store._writer(run_id).claimed(), "steps": steps,
                **({"scheduled": True} if "schedule" in run else {})}
    return snapshot, model_captures


def watch_workflow(store, run_id, emit, *, step=None, once=False, recorded_captures=False):
    """Observe a run from admission to settlement without claiming its lease."""
    previous = None
    feeds = {}
    journal, workspace = store.journal, store.workspace

    def emit_model_trace(scope, record):
        emit({**record, "schema": _SCHEMA, "workflow_id": run_id, "workflow_step": scope["step"],
              "call_id": scope["call_id"], "approval_sequence": scope["approval_sequence"], "child_kind": "model"})

    models = WorkflowModelTraceWatch(emit_model_trace) if recorded_captures else None
    while True:
        snapshot, model_captures = _snapshot(store, run_id, step, recorded_captures=recorded_captures)
        sources = []
        for row in snapshot["steps"]:
            if (child := row.get("child")) is None:
                continue
            ident = child["id"]
            if child["kind"] == "council":
                if recorded_captures:
                    if ident not in feeds:
                        feeds[ident] = CouncilTraceWatch(journal, workspace, ident)
                    feeds[ident].read(fixed=once)
                child["activity"], entries = read_council_watch(journal, workspace, ident)
            else:
                child["activity"] = swarm_watch_snapshot(journal, workspace, ident)
                entries = None
            sources.append((row["step"], child, entries))
        if snapshot != previous:
            emit(snapshot)
        terminal = snapshot["state"] not in ACTIVE_STATES
        active_trace = models.poll(model_captures, drain=once or terminal) if models is not None else False
        if recorded_captures:
            for sid, child, entries in sources:
                ident = child["id"]

                def emit_trace(record, sid=sid, kind=child["kind"], ident=ident):
                    emit({**record, "schema": _SCHEMA, "workflow_id": run_id, "workflow_step": sid,
                          "child_kind": kind, "child_id": ident})

                if child["kind"] == "council":
                    feed = feeds[ident]
                    feed.publish(entries, emit_trace)
                    while (once or terminal) and feed.backlog:
                        feed.read(fixed=once)
                        _, entries = read_council_watch(journal, workspace, ident)
                        feed.publish(entries, emit_trace)
                    active_trace |= feed.active
                else:
                    if ident not in feeds:
                        feeds[ident] = SwarmTraceWatch(journal, workspace, ident, (), emit_trace)
                    active_trace |= feeds[ident].poll(drain=once or terminal)
        if once or (terminal and not active_trace):
            return
        previous = snapshot
        sleep(1)


def format_prior_unconfirmed(attempt):
    if "ordinal" in attempt:
        return f"Reviewer {attempt['ordinal']} · earlier unconfirmed request #{attempt['attempt_sequence']}"
    return f"Earlier model attempt {attempt['attempt_number']} · spend {attempt['spend_state']}"


def workflow_runtime_notice(reason):
    return {
        SWARM_DESTINATION_CHANGED: "Approved Swarm route changed. Restore it and run this workflow again.",
        "council_roster_changed": "Approved Council roster changed. Restore it and run this workflow again.",
        "council_phase_changed": "Council phase input or verified reply changed. Inspect the saved Council before retrying.",
        REVIEW_CLIENT_UNAVAILABLE: "The Swarm client is unavailable. Restore the approved provider's credentials or "
                                   "configuration, then run this workflow again.",
        COUNCIL_CLIENT_UNAVAILABLE: "The Council client is unavailable. Restore the approved provider's credentials or "
                                   "configuration, then run this workflow again.",
        "swarm_store_changed": "Approved Swarm session storage changed. Restore it and run this workflow again.",
        "swarm_policy_changed": "Approved Swarm policy changed. Restore it and run this workflow again.",
        REVIEW_DISPATCH_PAUSED: "Swarm dispatch is paused. Continue the batch before running the workflow again.",
        "swarm_recovery_blocked": "Swarm recovery is blocked. Check the batch status before running this workflow again.",
        "model_destination_changed": "Approved model destination changed. Restore it and run this workflow again.",
        "model_client_unavailable": "The model client is unavailable. Restore it and run this workflow again.",
        "model_store_changed": "Approved model session storage changed. Restore it and run this workflow again.",
        "model_policy_changed": "Approved model request policy changed. Restore it and run this workflow again.",
    }.get(reason)


def format_unconfirmed_council_request(request):
    participant = request["seat"] or "Facilitator"
    if phase := request.get("phase"):
        participant += f" · {phase['name']}"
    return f"{participant} · unconfirmed request #{request['started_seq']}"


def native_budget_wait_active(reason):
    return reason in {COUNCIL_BUDGET_WAIT, COUNCIL_UNCONFIRMED, REVIEW_BUDGET_WAIT, REVIEW_UNCONFIRMED}


def format_workflow_watch(record):
    from wairu.cli.turn_trace_watch import format_trace_watch

    if record["type"] != "watch.workflow":
        location = record["workflow_step"]
        if record["child_kind"] == "swarm":
            location += f" · Member {record['member']} · g{record['generation']}"
        elif "participant" in record:
            participant = f"Seat {record['seat']}" if record["participant"] == "seat" else "Facilitator"
            location += f" · Round {record['round']} · {participant}"
        line = f"{location} · {format_trace_watch(record)}"
        if record["type"] == "watch.trace_state" and "path" in record:
            line += f" · {record['path']}"
        return plain_output(line)
    coordinator = "coordinator active" if record["coordinator_active"] else "coordinator idle"
    lines = [f"Workflow {record['workflow_id']} · {record['state'].replace('_', ' ')} · {coordinator}"
             f" · through #{record['through_seq']}"]
    for row in record["steps"]:
        state = "recovery pending" if row.get("recovery_pending") else row["state"].replace("_", " ")
        parts = [f"  {row['step']}", row["tool"], state]
        for key, label in (("approval_wait_ms", "approval wait"), ("step_wall_ms", "step wall time")):
            if key in row:
                parts.append(f"{label} {row[key]:,} ms")
        if row.get("child_state") == "unavailable":
            parts.append("child unavailable")
        lines.append(" · ".join(parts))
        reason = row.get("reason")
        if reason == RANKED_SEARCH_REVOKED:
            lines.append(f"    {RANKED_SEARCH_REVOKED_NOTICE}")
        if notice := workflow_runtime_notice(reason):
            lines.append("    " + notice)
        for attempt in row.get("prior_unconfirmed", ()):
            lines.append("    " + format_prior_unconfirmed(attempt))
        for member in row.get("pending_reviewers", ()):
            lines.append(f"    Reviewer {member['ordinal']} · {member['state'].replace('_', ' ')}")
        for request in row.get("unconfirmed", ()):
            lines.append("    " + format_unconfirmed_council_request(request))
        if (selected := row.get("authorized_retry")) and row.get("recovery_pending"):
            lines.append(f"    Resend authorized for request #{selected['selected_seq']}")
        if resend := row.get("review_resend"):
            lines.append(f"    Resend authorized for reviewer {resend['ordinal']} · generation {resend['generation']}")
        for request in row.get("budget_waiting", ()):
            if "ordinal" in request:
                participant, sequence = f"Reviewer {request['ordinal']}", request["attempt_sequence"]
            else:
                participant, sequence = request["seat"] or "Facilitator", request["started_seq"]
            budget_state = "waiting for shared budget funds" if native_budget_wait_active(reason) else "last reservation refused"
            lines.append(f"    {participant} · request #{sequence} {budget_state}")
            lines.append("    " + format_budget_denial(request["denial"]))
        if recovery := row.get("model_recovery"):
            spending = recovery["spend_state"] or ("never admitted" if row.get("reason") == RANKED_SEARCH_REVOKED
                                                     else "awaiting admission")
            lines.append(f"    Model attempt {recovery['attempt_number']} · spend {spending}")
            if retry := recovery.get("retry_number"):
                if row.get("reason") == MODEL_BUDGET_WAIT:
                    lines.append(f"    Resend authorized for attempt {retry} · waiting for shared budget funds")
                elif reason in MODEL_RUNTIME_BLOCKS and recovery.get("budget_denial"):
                    lines.append(f"    Resend authorized for attempt {retry}")
                else:
                    lines.append(f"    Use --retry-model {row['step']}:{retry} to authorize or resume a resend.")
        if denial := row.get("budget_denial"):
            lines.append("    " + format_budget_denial(denial))
        if activity := row.get("model_activity"):
            lines.extend("    " + line for line in format_workflow_model_activity(activity))
        if child := row.get("child"):
            formatter = format_council_watch if child["kind"] == "council" else format_swarm_watch
            lines.extend("    " + line for line in formatter(child["activity"]).splitlines())
    return plain_output("\n".join(lines))
