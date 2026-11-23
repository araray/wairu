"""Draft and approve an exact addition to a shared swarm task graph."""

from __future__ import annotations

import asyncio
import json
import re
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.session_plans import accepted_criteria_in
from wairu.sessions.swarm_tasks import (
    MAX_DEPENDENCIES,
    MAX_TASKS,
    _append_task,
    _board_in,
    _project,
    _tasks_in,
    _text,
    _validate_dependencies,
    append_assignment,
    prepare_assignment,
    task_fields,
)

PROTOCOL = 3
SUPPORTED_PROTOCOLS = (1, 2, PROTOCOL)
_PROPOSAL_VERSION = 1
_CATEGORY = "swarm-task-proposals"
_ID = re.compile(r"[a-f0-9]{32}")
_FIELDS = ("board", "board_at", "tasks", "plan", "version")


async def _requires_recorded_lead(**_arguments):
    raise ValueError("These task proposal tools require the recorded coordinator turn")


LEAD_BOARD = ToolDefinition(
    "team_task_board", "Read the current shared board revision, existing task IDs and any accepted plan criteria.",
    {"type": "object", "additionalProperties": False, "properties": {}}, _requires_recorded_lead, idempotent=True,
)
_TASK_ID = {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"}
PROPOSE_TASKS = ToolDefinition(
    "team_task_propose", "Draft new shared tasks for operator review. Use expected_at from team_task_board. "
    "Dependencies may name existing work or another proposed task. For any criterion_id, include the accepted "
    "plan_at and plan_digest. The operator must accept the proposal before workers can claim it. Call alone.",
    {"type": "object", "required": ["expected_at", "tasks"], "additionalProperties": False, "properties": {
        "expected_at": {"type": "integer", "minimum": 1},
        "plan_at": {"type": "integer", "minimum": 1},
        "plan_digest": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "tasks": {"type": "array", "minItems": 1, "maxItems": MAX_TASKS, "items": {
            "type": "object", "required": ["id", "subject", "description"], "additionalProperties": False,
            "properties": {"id": _TASK_ID, "subject": {"type": "string", "maxLength": 200},
                           "description": {"type": "string", "maxLength": 4096},
                           "depends": {"type": "array", "maxItems": MAX_DEPENDENCIES, "items": _TASK_ID},
                           "criterion_id": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,39}$"}},
        }},
    }}, _requires_recorded_lead, exclusive=True,
)
CREATE_TASKS = ToolDefinition(
    "team_task_create", "Create new tasks on the shared board. Use expected_at from team_task_board. "
    "Dependencies may name existing work or another new task. For any criterion_id, include the accepted "
    "plan_at and plan_digest. Use team_task_propose if the operator requests review before publishing. Call alone.",
    PROPOSE_TASKS.parameters, _requires_recorded_lead, exclusive=True,
)
ASSIGN_TASK = ToolDefinition(
    "team_task_assign", "Offer one ready task to an enrolled stable worker, or withdraw an existing offer using "
    "worker_id=null. Use the task revision from team_task_board and the original worker ID from the swarm result. "
    "The worker must claim the task. Call alone.",
    {"type": "object", "required": ["id", "expected_revision", "worker_id"], "additionalProperties": False,
     "properties": {"id": _TASK_ID, "expected_revision": {"type": "integer", "minimum": 1},
                    "worker_id": {"anyOf": [{"type": "string", "pattern": "^[a-f0-9]{32}/[1-9][0-9]{0,2}$"},
                                            {"type": "null"}]}}},
    _requires_recorded_lead, exclusive=True,
)


def lead_tools(version):
    if version == 3:
        return (LEAD_BOARD, PROPOSE_TASKS, CREATE_TASKS, ASSIGN_TASK)
    if version == 2:
        return (LEAD_BOARD, PROPOSE_TASKS, CREATE_TASKS)
    return (LEAD_BOARD, PROPOSE_TASKS)


def _draft(arguments):
    if not isinstance(arguments, dict) or arguments.keys() - {"expected_at", "tasks", "plan_at", "plan_digest"}:
        raise ValueError("Supply the board revision and the proposed tasks")
    at, proposals = arguments.get("expected_at"), arguments.get("tasks")
    if type(at) is not int or at < 1 or not isinstance(proposals, list) or not 1 <= len(proposals) <= MAX_TASKS:
        raise ValueError(f"Supply the board revision and one to {MAX_TASKS} tasks")
    tasks = []
    for task in proposals:
        if not isinstance(task, dict) or task.keys() - {"id", "subject", "description", "depends", "criterion_id"}:
            raise ValueError("Supply each task's ID, subject, description and optional dependencies or criterion")
        fields = task_fields(task.get("id"), task.get("subject"), task.get("description"))
        depends = task.get("depends", [])
        if (not isinstance(depends, list) or len(depends) > MAX_DEPENDENCIES
            or any(not isinstance(item, str) for item in depends)):
            raise ValueError("Choose existing or proposed task IDs for prerequisites")
        tasks.append({**fields, "depends": depends,
                      **({"criterion_id": task["criterion_id"]} if "criterion_id" in task else {})})
    return at, tasks


def _graph(db, board, tasks):
    graph = _tasks_in(db, board)
    keys = {task["id"] for task in tasks}
    if len(keys) != len(tasks) or keys & graph.keys():
        raise ValueError("Every proposed task needs a distinct unused ID")
    if len(graph) + len(tasks) > MAX_TASKS:
        raise ValueError(f"The published graph would exceed the {MAX_TASKS}-task limit")
    graph.update((task["id"], {**task, "state": "pending"}) for task in tasks)
    for task in tasks:
        _validate_dependencies(graph, task["id"], task["depends"])


def _pin_plan(db, workspace, parent, arguments, tasks):
    links = [task["criterion_id"] for task in tasks if "criterion_id" in task]
    if not links:
        if "plan_at" in arguments or "plan_digest" in arguments:
            raise ValueError("Include a plan address when linking a task criterion")
        return None
    plan = accepted_criteria_in(db, workspace, parent)
    if (not plan or type(arguments.get("plan_at")) is not int or arguments["plan_at"] != plan["at"]
        or arguments.get("plan_digest") != plan["digest"]):
        raise ValueError("Read the current accepted plan address with team_task_board")
    valid = {criterion["id"] for criterion in plan["criteria"]}
    if any(not isinstance(link, str) or link not in valid for link in links):
        raise ValueError("Choose criterion IDs from the accepted plan")
    return plan


def _prepare(db, workspace, parent, board, arguments):
    head = _board_in(db, workspace, parent, board, active=True)
    at, tasks = _draft(arguments)
    if at != head["at"]:
        raise JournalConflict("The board changed. Read its current revision and draft again.")
    _graph(db, board, tasks)
    return {"board": board, "board_at": at, "tasks": tasks, "version": _PROPOSAL_VERSION,
            "plan": _pin_plan(db, workspace, parent, arguments, tasks)}


def _lead_view(db, workspace, parent, board, *, assignments):
    head = _board_in(db, workspace, parent, board)
    tasks = _tasks_in(db, board)
    fields = ("id", "subject", "depends", "state", "revision")
    if assignments:
        fields += ("offer", "ready", "blocked_by")
    rows = [{key: task[key] for key in fields if key in task}
            for task in (_project(tasks, row) for row in tasks.values())]
    return {**head, "tasks": rows, "approved_plan": accepted_criteria_in(db, workspace, parent)}


def _proposal_id(turn, step, call_id):
    return uuid5(NAMESPACE_URL, f"wairu:swarm-task-proposal:{turn}:{step}:{call_id}").hex


async def record_lead_call(receipts, step, call, definition):
    from wairu.sessions.coding_receipts import pending_interactive_in
    from wairu.sessions.turn_cancellation import require_no_cancel

    journal, workspace, parent = receipts.journal, receipts.workspace, receipts.parent
    scope = receipts.opened.get("swarm_scope", {})
    version = scope.get("task_proposals")
    if (not receipts.interactive or version not in SUPPORTED_PROTOCOLS
        or all(definition is not tool for tool in lead_tools(version)) or call["name"] != definition.name):
        raise ValueError("The recorded coordinator has no task proposal grant")
    if call not in receipts.steps[step]["calls"]:
        raise ValueError("Task proposal differs from its recorded native call")
    board, arguments = scope["task_board"]["id"], call["arguments"]
    writes = definition is not LEAD_BOARD
    origin = {"turn": receipts.id, "step": step, "call_id": call["id"]}

    def assignment(db):
        if not isinstance(arguments, dict) or arguments.keys() != {"id", "expected_revision", "worker_id"}:
            raise ValueError("Supply the task ID, expected revision and stable worker ID or null")
        return prepare_assignment(db, workspace, parent, board, arguments["id"], arguments["expected_revision"],
                                  arguments["worker_id"], source=origin)

    def read():
        with journal.transaction() as db:
            db.execute("BEGIN")
            if definition is ASSIGN_TASK:
                _, task, projected = assignment(db)
                return task, projected
            if writes:
                return _prepare(db, workspace, parent, board, arguments)
            if arguments:
                raise ValueError("team_task_board takes no arguments")
            return _lead_view(db, workspace, parent, board, assignments=version >= 3)

    captured = await asyncio.to_thread(read)
    proposal = None
    if definition is PROPOSE_TASKS:
        proposal = _proposal_id(receipts.id, step, call["id"])
        digest = contract_digest(captured)
        payload = {"id": proposal, "digest": digest, "state": "proposed", "board": board, "board_at": captured["board_at"],
                   "tasks": [task["id"] for task in captured["tasks"]]}
    elif definition is CREATE_TASKS:
        payload = {"state": "published", "board": board, "at": captured["board_at"] + len(captured["tasks"]),
                   "tasks": [task["id"] for task in captured["tasks"]]}
    elif definition is ASSIGN_TASK:
        payload = {"board": board, "task": captured[1]}
    else:
        payload = captured

    def admit(db):
        require_no_cancel(db, workspace, receipts.id, "effect.started")
        if pending_interactive_in(db, workspace, parent) != receipts.id:
            raise JournalConflict("The coordinator no longer owns this recorded conversation")
        if not writes:
            return
        if definition is ASSIGN_TASK:
            head, task, projected = assignment(db)
            if (task, projected) != captured:
                raise JournalConflict("Task assignment changed before publication")
            append_assignment(journal, db, workspace, parent, head, task)
            return
        if _prepare(db, workspace, parent, board, arguments) != captured:
            raise JournalConflict("The board or accepted plan changed before the task graph was recorded")
        if proposal:
            journal.append_in_transaction(
                db, stream=proposal, workspace=workspace, parent=parent, category=_CATEGORY,
                expected_tail=0, command="propose", kind="proposal.opened",
                body={**captured, "digest": digest, "source": origin},
            )
        else:
            _publish(journal, db, workspace, parent, captured, {"coordinator": origin},
                     f"coordinator/{receipts.id}/{step}/{call['id']}")

    result = {"tool_name": call["name"], "call_id": call["id"], "success": True, "result": payload}
    await receipts.add_call("tool.result", step, call["id"], result=result, executed=True, pending=None, before_insert=admit)
    return result


def _proposal_in(db, workspace, parent, board, proposal):
    if not isinstance(proposal, str) or not _ID.fullmatch(proposal):
        raise ValueError("Use the recorded task proposal ID")
    row = db.execute("""SELECT s.tail, e.body, last.body AS decision FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='proposal.opened'
        LEFT JOIN events last ON last.stream=s.id AND last.seq=s.tail AND s.tail>1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND json_extract(e.body,'$.board')=?""",
        (proposal, workspace, parent, _CATEGORY, board)).fetchone()
    if row is None:
        raise ValueError("Unknown proposal in this workspace, conversation and board")
    body = json.loads(row["body"])
    if body["version"] != _PROPOSAL_VERSION or body["digest"] != contract_digest({key: body[key] for key in _FIELDS}):
        raise JournalConflict("The recorded task proposal differs from its digest")
    decision = json.loads(row["decision"]) if row["decision"] else {"state": "proposed"}
    return {**body, **decision, "id": proposal, "at": row["tail"]}


def read_proposal(journal, workspace, parent, board, proposal):
    with journal.transaction() as db:
        db.execute("BEGIN")
        head = _board_in(db, workspace, parent, board)
        result = _proposal_in(db, workspace, parent, board, proposal)
        return {**result, "eligibility": _eligibility(db, workspace, parent, head, result)}


def _eligibility(db, workspace, parent, head, proposal):
    if proposal["state"] != "proposed":
        return proposal["state"]
    if head["revoked"]:
        return "revoked"
    if head["at"] != proposal["board_at"]:
        return "board_changed"
    if proposal["plan"] and accepted_criteria_in(db, workspace, parent) != proposal["plan"]:
        return "plan_changed"
    return "ready"


def list_proposals(journal, workspace, parent, board, *, limit=40):
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Choose 1 to 100 proposals")
    with journal.transaction() as db:
        db.execute("BEGIN")
        head = _board_in(db, workspace, parent, board)
        rows = db.execute("""SELECT s.id FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind='proposal.opened'
              AND json_extract(e.body,'$.board')=? ORDER BY s.created DESC,s.id DESC LIMIT ?""",
            (workspace, parent, _CATEGORY, board, limit))
        views = [_proposal_in(db, workspace, parent, board, row["id"]) for row in rows]
        return {"board": board, "board_at": head["at"], "proposals": [
            {**{key: view[key] for key in ("id", "at", "digest", "board_at", "state", "source")},
             "tasks": [task["id"] for task in view["tasks"]], "eligibility": _eligibility(db, workspace, parent, head, view)}
            for view in views
        ]}


def _publish(journal, db, workspace, parent, graph, provenance, command):
    head = {"id": graph["board"], "at": graph["board_at"]}
    plan = graph["plan"]
    criteria = {row["id"]: row for row in plan["criteria"]} if plan else {}
    written = []
    for task in graph["tasks"]:
        entry = {**task, "state": "pending", "revision": 1, "created": head["at"] + 1, **provenance}
        if "criterion_id" in entry:
            entry["criterion_plan"] = {key: plan[key] for key in ("id", "at", "revision", "digest")}
            entry["criterion"] = criteria[entry["criterion_id"]]
        head["at"] = _append_task(journal, db, workspace, parent, head, entry, f"{command}/{task['id']}")
        written.append({"id": entry["id"], "sequence": head["at"]})
    return written


def decide_proposal(journal, workspace, parent, board, proposal, digest, action, reason):
    if action not in ("accept", "reject"):
        raise ValueError("Choose accept or reject")
    reason = _text(reason, "a review reason", 1024)
    with journal.transaction(write=True) as db:
        head = _board_in(db, workspace, parent, board)
        view = _proposal_in(db, workspace, parent, board, proposal)
        if view["digest"] != digest:
            raise JournalConflict("The review does not match the recorded proposal digest")
        state = "accepted" if action == "accept" else "rejected"
        if view["state"] == state and view.get("reason") == reason:
            return view
        if view["state"] != "proposed":
            raise JournalConflict("The proposal already has a decision")
        decision = {"state": state, "reason": reason}
        if action == "accept":
            if (current := _eligibility(db, workspace, parent, head, view)) != "ready":
                raise JournalConflict(f"The proposal is {current.replace('_', ' ')}. Review a fresh draft.")
            _graph(db, board, view["tasks"])
            address = {"id": proposal, "digest": digest, "turn": view["source"]["turn"]}
            written = _publish(journal, db, workspace, parent, view, {"proposal": address}, f"proposal/{proposal}")
            decision.update(published=written, published_at=written[-1]["sequence"])
        at = journal.append_in_transaction(
            db, stream=proposal, workspace=workspace, parent=parent, category=_CATEGORY,
            expected_tail=view["at"], command="decide", kind="proposal.decided", body=decision,
        )
        return {**view, **decision, "at": at}
