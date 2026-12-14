"""Bind a native child admission to one live, approved workflow invocation."""

from __future__ import annotations

import json

from wairu.sessions.council_search import require_search_grant
from wairu.sessions.journal import contract_digest
from wairu.sessions.workflow_maps import model_item, workflow_call_id


def workflow_effect(run, step, call_id, request):
    return {
        "workflow": run,
        "step": step,
        "call_id": call_id,
        "request_sha256": contract_digest(request),
    }


def require_workflow_effect(db, child, effect, *, tool):
    _require_child(child, effect)
    request, _, _ = workflow_start_receipts(db, child.workspace, effect, tool=tool, live=True)
    return request


def workflow_effect_receipts(db, child, effect, *, tool):
    """Verify a historical invocation after the workflow has advanced or settled."""
    _require_child(child, effect)
    return workflow_start_receipts(db, child.workspace, effect, tool=tool)


def _require_child(child, effect):
    if (child.parent, child.id) != (f"workflow-{effect['workflow']}", effect["call_id"]):
        raise ValueError("Native child differs from the workflow's recorded parent")


def pending_workflow_service(db, effect):
    row = db.execute(
        """SELECT body FROM events WHERE stream=? AND kind='step.recovery_pending'
           AND json_extract(body,'$.step')=? ORDER BY seq DESC LIMIT 1""",
        (effect["workflow"], effect["step"]),
    ).fetchone()
    return json.loads(row["body"])["service"] if row is not None else {}


def require_workflow_review_retry(db, child, effect, generation, ordinals):
    """Fence an operator resend to one member of the displayed pending review."""
    _require_child(child, effect)
    service = pending_workflow_service(db, effect)
    if (len(ordinals) != 1 or service.get("batch") != child.id or service.get("generation") != generation
            or {"ordinal": ordinals[0], "state": "provider_outcome_unknown"}
            not in service.get("pending_reviewers", ())):
        raise ValueError("The selected workflow review request changed. Reopen the workflow to inspect recovery.")


def workflow_start_receipts(db, workspace, effect, *, tool, live=False, for_dispatch=False):
    """Resolve an exact scoped approval and start, with or without a child stream."""
    live = live or for_dispatch
    run, step, call_id = effect["workflow"], effect["step"], effect["call_id"]
    row = db.execute(
        """SELECT opening.body AS opening, started.body AS started, decision.body AS decision,
                  started.seq AS started_seq, decision.seq AS decision_seq
           FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
           JOIN events started ON started.stream=s.id AND started.command=? AND started.kind='step.started'
           JOIN events decision ON decision.stream=s.id AND decision.command=? AND decision.kind='step.decided'
           WHERE s.id=? AND s.workspace=? AND s.category='workflow' AND opening.kind='workflow.opened'""",
        (f"started:{step}", f"decision:{step}", run, workspace),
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
        not _matches_plan(db, opening["plan"], run, step, tool, started, row["decision_seq"])
        or row["decision_seq"] >= row["started_seq"]
        or started["call_id"] != call_id or started["step"] != step or decision["step"] != step
        or decision["state"] != "approved"
        or decision["approval"]
        != contract_digest({"call_id": call_id, "tool": tool, "request": request})
        or effect["request_sha256"] != contract_digest(request)
    ):
        raise ValueError("Native child differs from the approved workflow request")
    if for_dispatch and (grant := started.get("search_grant")):
        require_search_grant(db, workspace, grant)
    return request, row["started_seq"], row["decision_seq"]


def _matches_plan(db, plan, run, step, tool, started, approval_sequence):
    parent, separator, index = step.partition(":")
    node = next((node for node in plan["steps"] if node["id"] == parent and node["tool"] == tool), None)
    if node is None:
        return False
    if not separator:
        return "for_each" not in node
    if "item_budget_nusd" not in node or not index.isascii() or not index.isdecimal():
        return False
    expansion = db.execute(
        """SELECT body FROM events
           WHERE stream=? AND command=? AND kind='step.expanded' AND seq<?""",
        (run, f"expanded:{parent}", approval_sequence),
    ).fetchone()
    if expansion is None:
        return False
    body = json.loads(expansion["body"])
    for ordinal, entry in enumerate(body["expansion"]["items"], 1):
        if index == str(ordinal):
            return (
                body["step"] == parent and body["call_id"] == workflow_call_id(run, parent)
                and "revision" in entry and started["call_id"] == workflow_call_id(run, step)
                and started["request"].get("item")
                == model_item(entry["path"], entry["revision"], node["item_budget_nusd"])
            )
    return False
