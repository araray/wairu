"""Bind a native child admission to one live, approved workflow invocation."""

from __future__ import annotations

import json

from wairu.sessions.journal import contract_digest


def workflow_effect(run, step, call_id, request):
    return {
        "workflow": run,
        "step": step,
        "call_id": call_id,
        "request_sha256": contract_digest(request),
    }


def require_workflow_effect(db, child, effect, *, tool):
    request, _, _ = _workflow_effect_receipts(db, child, effect, tool=tool, live=True)
    return request


def workflow_effect_receipts(db, child, effect, *, tool):
    """Verify a historical invocation after the workflow has advanced or settled."""
    return _workflow_effect_receipts(db, child, effect, tool=tool, live=False)


def _workflow_effect_receipts(db, child, effect, *, tool, live):
    run, step, call_id = effect["workflow"], effect["step"], effect["call_id"]
    if (child.parent, child.id) != (f"workflow-{run}", call_id):
        raise ValueError("Native child differs from the workflow's recorded parent")
    row = db.execute(
        """SELECT opening.body AS opening, started.body AS started, decision.body AS decision,
                  started.seq AS started_seq, decision.seq AS decision_seq
           FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
           JOIN events started ON started.stream=s.id AND started.command=? AND started.kind='step.started'
           JOIN events decision ON decision.stream=s.id AND decision.command=? AND decision.kind='step.decided'
           WHERE s.id=? AND s.workspace=? AND s.category='workflow' AND opening.kind='workflow.opened'""",
        (f"started:{step}", f"decision:{step}", run, child.workspace),
    ).fetchone()
    if (
        row is None
        or (live and db.execute(
            "SELECT 1 FROM events WHERE stream=? AND (kind='workflow.cancelled' OR command=?)",
            (run, f"finished:{step}"),
        ).fetchone() is not None)
    ):
        raise ValueError("Native child has no live workflow approval" if live else "Native child has no recorded workflow approval")
    opening, started, decision = (
        json.loads(row[key]) for key in ("opening", "started", "decision")
    )
    request = started["request"]
    if (
        not any(node["id"] == step and node["tool"] == tool for node in opening["plan"]["steps"])
        or row["decision_seq"] >= row["started_seq"]
        or started["call_id"] != call_id or started["step"] != step or decision["step"] != step
        or decision["state"] != "approved"
        or decision["approval"]
        != contract_digest({"call_id": call_id, "tool": tool, "request": request})
        or effect["request_sha256"] != contract_digest(request)
    ):
        raise ValueError("Native child differs from the approved workflow request")
    return request, row["started_seq"], row["decision_seq"]
