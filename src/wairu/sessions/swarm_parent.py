"""Join a recorded coding call or workflow step to its one admitted swarm batch."""

from __future__ import annotations

import json
from uuid import uuid4

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_worktrees import ASSIGNMENT_ID


def validate_swarm_scope(scope, session):
    flags = {"allow_fork", "allow_peers", "guarded_streams"}
    grants = {"routes", "roles"}
    selectors = {"peer_group", "budget_id"}
    if not isinstance(scope, dict) or set(scope) - {"worktree_grants"} != flags | grants | selectors | {"history"}:
        raise ValueError("Invalid recorded swarm scope")
    if "worktree_grants" in scope:
        assignments = scope["worktree_grants"]
        if (
            not isinstance(assignments, list) or not assignments
            or any(not isinstance(a, str) or not ASSIGNMENT_ID.fullmatch(a) for a in assignments)
            or len(set(assignments)) != len(assignments)
        ):
            raise ValueError("Invalid recorded worktree grants")
    if any(type(scope[key]) is not bool for key in flags):
        raise ValueError("Invalid recorded swarm switches")
    if any(not isinstance(scope[key], list) or any(not isinstance(item, str) or not item for item in scope[key])
           for key in grants):
        raise ValueError("Invalid recorded swarm grants")
    if any(scope[key] is not None and (not isinstance(scope[key], str) or not scope[key]) for key in selectors):
        raise ValueError("Invalid recorded swarm group or budget")
    if (history := scope["history"]) is not None:
        if (not scope["allow_fork"] or not isinstance(history, dict)
            or set(history) != {"session", "message_ids", "digest", "provider", "model"}
            or history["session"] != session or not isinstance(history["message_ids"], list)
            or any(not isinstance(item, str) or not item for item in history["message_ids"])
            or any(not isinstance(history[key], str) or not history[key] for key in ("digest", "provider", "model"))):
            raise ValueError("Invalid recorded swarm fork prefix")


def swarm_effect(turn, step, call, batch=None):
    return {
        "batch": batch or uuid4().hex,
        "turn": turn.id,
        "step": step,
        "call_id": call["id"],
        "arguments_sha256": contract_digest(call["arguments"]),
        "scope_sha256": contract_digest(turn.opened["swarm_scope"]),
    }


def workflow_swarm_effect(run, step, call_id, request):
    return {"workflow": run, "step": step, "batch": call_id, "call_id": call_id,
            "request_sha256": contract_digest(request), "review": request["review"]}


def _require_workflow_effect(db, receipt, effect, opened):
    run, step, call_id = effect["workflow"], effect["step"], effect["call_id"]
    if receipt.parent != f"workflow-{run}" or effect["batch"] != receipt.id:
        raise ValueError("Swarm batch differs from the workflow's recorded parent")
    row = db.execute(
        """SELECT opening.body AS opening, started.body AS started, decision.body AS decision
           FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
           JOIN events started ON started.stream=s.id AND started.command=? AND started.kind='step.started'
           JOIN events decision ON decision.stream=s.id AND decision.command=? AND decision.kind='step.decided'
           WHERE s.id=? AND s.workspace=? AND s.category='workflow' AND opening.kind='workflow.opened'""",
        (f"started:{step}", f"decision:{step}", run, receipt.workspace),
    ).fetchone()
    if row is None or db.execute(
        "SELECT 1 FROM events WHERE stream=? AND (kind='workflow.cancelled' OR command=?)",
        (run, f"finished:{step}"),
    ).fetchone() is not None:
        raise ValueError("Swarm batch has no live workflow approval")
    plan, started, decision = (json.loads(row[key]) for key in ("opening", "started", "decision"))
    request = started["request"]
    if (
        plan["plan"]["version"] not in (3, 4)
        or not any(node["id"] == step and node["tool"] == "swarm.review" for node in plan["plan"]["steps"])
        or started["call_id"] != call_id
        or decision["state"] != "approved"
        or decision["approval"] != contract_digest({"call_id": call_id, "tool": "swarm.review", "request": request})
        or effect != workflow_swarm_effect(run, step, call_id, request)
    ):
        raise ValueError("Swarm batch differs from the approved workflow request")
    if opened is not None and (
        any(opened.get(key) != value for key, value in request["arguments"].items())
        or opened.get("budget_id") != request["review"]["budget"]
        or opened.get("member_routes") != [request["review"]["route"]] * len(opened["items"])
        or any(
            key in opened for key in (
                "steering", "peer_messages", "peer_group", "worktree_binding", "fork", "continuations",
            )
        )
    ):
        raise ValueError("Swarm admission differs from the approved roster or route")


def require_parent_effect(db, receipt, effect, *, opened=None):
    """Verify the live parent admission inside the batch-opening transaction."""
    if "workflow" in effect:
        _require_workflow_effect(db, receipt, effect, opened)
        return
    parent = db.execute(
        "SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='coding'",
        (effect["turn"], receipt.workspace),
    ).fetchone()
    if parent is None or effect["batch"] != receipt.id:
        raise ValueError("Swarm batch has no matching recorded parent")
    opening = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='turn.opened'", (effect["turn"],),
    ).fetchone()
    parent_scope = json.loads(opening["body"]) if opening else {}
    call_key = f"{effect['step']}/{effect['call_id']}"
    started = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='effect.started'",
        (effect["turn"], f"effect.started/{call_key}"),
    ).fetchone()
    finished = db.execute(
        "SELECT 1 FROM events WHERE stream=? AND (kind IN ('archive.requested','turn.closed') OR command=?)",
        (effect["turn"], f"tool.result/{call_key}"),
    ).fetchone()
    if (started is None or finished is not None or parent_scope.get("llmcore_session_id") != receipt.parent
        or contract_digest(parent_scope.get("swarm_scope")) != effect["scope_sha256"]
        or json.loads(started["body"]).get("proof") != {"swarm": effect}):
        raise ValueError("Swarm batch is outside the recorded parent call")


def recorded_swarm_result(journal, workspace, parent, effect):
    """Return an exact sealed result, an open batch, or an unused admission slot."""
    batch = effect["batch"]
    with journal.transaction() as db:
        stream = db.execute("SELECT workspace,parent,category FROM streams WHERE id=?", (batch,)).fetchone()
        if stream is None:
            return False, None
        if tuple(stream) != (workspace, parent, "swarm"):
            raise ValueError("Recorded swarm points outside the parent workspace or session")
        record = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (batch,)).fetchone()
        if record is None or json.loads(record["body"]).get("parent_effect") != effect:
            raise ValueError("Recorded swarm belongs to a different parent invocation")
        close = db.execute(
            """SELECT body FROM events WHERE stream=? AND kind='batch.closed'
               AND json_type(body,'$.coding_result') IS NOT NULL ORDER BY seq LIMIT 1""", (batch,),
        ).fetchone()
        if close is None:
            return True, None
        body = json.loads(close["body"])
        result = body["coding_result"]
        if (not isinstance(result, dict) or result.get("batch_id") != batch
            or result.get("generation") != body["generation"] or type(result.get("ok")) is not bool):
            raise ValueError("Invalid sealed recorded swarm result")
        return True, result
