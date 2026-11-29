"""Join a private wire capture to the model attempt in the local journal."""

import sqlite3
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.tool_inventory_receipts import (
    _event_body,
    model_tool_outcome_in,
    read_tool_inventory,
)
from wairu.sessions.tool_outcomes import format_tool_proposal_issue


def _worker_outcome(journal, workspace, start):
    from wairu.sessions.swarm_timeline import (
        _request_admission,
        resolve_worker_tool_turn_in,
    )

    scope = start["worker"]
    turn_id, sequence, step = start["turn_id"], start["sequence"], start["step"]
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn, admissions = resolve_worker_tool_turn_in(
            journal, db, workspace, scope["batch"], turn_id, member=scope["member"],
        )
        worker = turn.worker
        if (
            (worker.origin, turn.iteration) != (scope["origin"], scope["iteration"])
            or sequence <= scope["after"]
        ):
            raise ValueError("The capture does not bind this worker attempt")
        row = db.execute(
            "SELECT kind, digest, body FROM events WHERE stream=? AND seq=? AND kind='attempt.started'",
            (turn_id, sequence),
        ).fetchone()
        if row is None:
            raise ValueError("The worker attempt receipt is unavailable")
        body = _event_body(row)
        _request_admission(admissions, worker, body)
        if (body.get("step"), body.get("worker_generation")) != (step, scope["generation"]):
            raise ValueError("The worker attempt differs from the capture")
        return model_tool_outcome_in(db, turn, sequence, step, include_timing=True)


def read_wire_host(start, *, tool_names):
    if start is None:
        return {"state": "unavailable"}
    turn_id, sequence, step = start["turn_id"], start["sequence"], start["step"]
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    try:
        if start["worker"]:
            report = _worker_outcome(journal, workspace, start)
        else:
            report = read_tool_inventory(journal, workspace, turn_id, sequence)
            if report["selected_step"] != step:
                raise ValueError("The recorded model step differs from the capture")
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
        return {"state": "unavailable"}
    view = {
        "state": "linked", "scope": "model_attempt", "step": step, "start_sequence": sequence,
        "route_outcome": start["route_outcome"],
        "outcome": report["outcome"], "outcome_sequence": report["outcome_sequence"],
    }
    if execution := report.get("tool_execution"):
        view["tool_execution"] = execution
        if "calls" in execution:
            execution["calls"] = [
                {**row, "tool": row["tool"] if row["tool"] in tool_names else "custom_tool"}
                for row in execution["calls"]
            ]
    return view


def format_wire_host(host):
    if host["state"] != "linked":
        return ["Host attempt evidence unavailable"]
    lines = [
        f"Host attempt #{host['start_sequence']} · model step {host['step'] + 1} · {host['outcome']}",
        f"Selected route · {host['route_outcome']}",
    ]
    if sequence := host["outcome_sequence"]:
        lines.append(f"  Reply or outcome receipt #{sequence}")
    if execution := host.get("tool_execution"):
        if execution["state"] == "rejected":
            lines.append("  Tool group rejected before execution")
            if issue := execution.get("issue"):
                lines.append("  " + format_tool_proposal_issue(issue))
            if execution["repair"]:
                lines.append("  Repair requested")
        elif execution["state"] == "observed":
            for row in execution["calls"]:
                receipts = [f"{kind.replace('_', ' ')} #{seq}" for kind, seq in row["receipts"].items()]
                lines.append(" · ".join([f"  Call {row['ordinal']} {row['tool']}", row["state"], *receipts]))
        else:
            lines.append("  Tool lifecycle evidence unavailable")
    return lines
