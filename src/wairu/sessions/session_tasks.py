"""Revisioned task lists and read-only evidence for recorded conversations."""

import asyncio
import json
import re
from collections import Counter
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.session_plans import accepted_criteria_in

TASK_TURN_VERSION = 23
_CATEGORY = "session-tasks"
_HEADLESS_CATEGORY = "headless-turn-tasks"
_STATUSES = ("pending", "in_progress", "completed", "cancelled")
_TASK_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


async def _requires_task_turn(**_arguments):
    raise ValueError("Session tasks require their owning recorded turn")


TASK_READ = ToolDefinition(
    "todo_read", "Read the durable task list and its revision at. The approved plan lists available criterion IDs.",
    {"type": "object", "properties": {}, "additionalProperties": False}, _requires_task_turn, idempotent=True,
)
TASK_WRITE = ToolDefinition(
    "todo_write", "Replace the durable task list at expected_at from todo_read. Keep stable task IDs. "
    "For linked tasks, include criterion_id and the approved plan_at and plan_digest from todo_read. Call this tool alone.",
    {"type": "object", "required": ["expected_at", "todos"], "additionalProperties": False, "properties": {
        "expected_at": {"type": "integer", "minimum": 0},
        "plan_digest": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "plan_at": {"type": "integer", "minimum": 1},
        "todos": {"type": "array", "items": {
            "type": "object", "required": ["id", "content"], "additionalProperties": False, "properties": {
                "id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"},
                "content": {"type": "string", "maxLength": 1024},
                "status": {"type": "string", "enum": list(_STATUSES)},
                "criterion_id": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,39}$"},
            },
        }},
    }},
    _requires_task_turn, exclusive=True,
)


def task_policy(definitions):
    from wairu.plugins.builtin.todos import TodosPlugin

    definitions = tuple(definitions)
    owners = []
    for name in (TASK_READ.name, TASK_WRITE.name):
        definition = next((tool for tool in definitions if tool.name == name), None)
        if (definition is None or definition.requires_approval or definition.execution_target == "remote"
            or definition.risk_level != "low"):
            return None
        handler = definition.handler
        owner = getattr(handler, "__self__", None)
        if type(owner) is not TodosPlugin or getattr(handler, "__func__", None) is not getattr(TodosPlugin, name):
            return None
        owners.append(owner)
    if owners[0] is owners[1] and owners[0].max_items > 0:
        return {"version": 1, "max_items": owners[0].max_items}
    return None


def valid_task_policy(policy):
    return (isinstance(policy, dict) and set(policy) == {"version", "max_items"}
            and type(policy["version"]) is int and policy["version"] == 1
            and type(policy["max_items"]) is int and policy["max_items"] > 0)


def _stream(workspace, session, category):
    return uuid5(NAMESPACE_URL, f"wairu:{category}:{workspace}\0{session}").hex


def _tasks_in(db, workspace, session, category=_CATEGORY):
    row = db.execute("""SELECT events.seq, events.body FROM streams
        JOIN events ON events.stream=streams.id AND events.seq=streams.tail
        WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?""",
        (_stream(workspace, session, category), workspace, session, category)).fetchone()
    if row is None:
        return {"at": 0, "todos": []}
    body = json.loads(row["body"])
    version = body.pop("version", None)
    if type(version) is not int or version != 1:
        raise JournalConflict("Unsupported session task list contract")
    return {"at": row["seq"], **body}


def _plan_address(approved):
    return {key: approved[key] for key in ("id", "at", "revision", "digest")} if approved else None


def _project(db, workspace, session, view):
    from wairu.sessions.verified_goals import _goal_in, goal_view

    approved = accepted_criteria_in(db, workspace, session)
    address = _plan_address(approved)
    items = view["todos"]
    observed = {}
    if view.get("plan") and view["plan"] == address:
        available = {item["id"]: item for item in approved["criteria"]}
        goal = _goal_in(db, workspace, session)
        observed = goal_view(goal) if goal.get("plan") == address else {}
        criteria = {item["id"]: item for item in observed.get("criterion_status", [])}
        candidate = observed.get("candidate_criterion_status", {})
        scratch = {item["id"]: item for item in candidate.get("criteria", [])}
    else:
        available, criteria, candidate, scratch = {}, {}, {}, {}

    projected = []
    for item in items:
        link = item.get("criterion_id")
        if link in available:
            criterion = available[link]
            proof = criteria.get(link, {"id": link, "description": criterion["description"], "state": "pending",
                                        "checks": [{"name": name, "state": "pending"} for name in criterion["checks"]]})
        else:
            proof = {"id": link, "state": "stale"} if link else None
        projected.append({**item, **({"criterion": proof} if proof else {}),
                          **({"candidate": {**scratch[link], "verification": candidate["verification"],
                                           "outcome": candidate["state"]}} if link in scratch else {})})
    return {**view, "todos": projected, "count": len(projected),
            **({"approved_plan": approved} if approved else {}),
            **({"goal": {key: observed[key] for key in ("id", "at", "state")}} if observed else {})}


def read_tasks(journal, workspace, session, *, headless=False):
    category = _HEADLESS_CATEGORY if headless else _CATEGORY
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            view = _tasks_in(db, workspace, session, category)
            return {**view, "count": len(view["todos"])} if headless else _project(db, workspace, session, view)
    except (FileNotFoundError, UninitializedJournal):
        return {"at": 0, "todos": [], "count": 0}


def headless_task_summary_in(db, workspace, turn_id):
    view = _tasks_in(db, workspace, turn_id, _HEADLESS_CATEGORY)
    return {"revision": view["at"], "count": len(view["todos"]),
            "statuses": dict(Counter(item["status"] for item in view["todos"]))}


def _prepare(journal, workspace, session, category, arguments, limit):
    if not isinstance(arguments, dict) or arguments.keys() - {"expected_at", "todos", "plan_at", "plan_digest"}:
        raise ValueError("Provide the expected_at revision, todos, and the approved plan address for linked tasks")
    expected = arguments.get("expected_at")
    items = arguments.get("todos")
    if type(expected) is not int or expected < 0 or not isinstance(items, list) or len(items) > limit:
        raise ValueError(f"Read the current task revision and supply up to {limit} tasks")
    ids = set()
    active = False
    result = []
    for item in items:
        if not isinstance(item, dict) or item.keys() - {"id", "content", "status", "criterion_id"}:
            raise ValueError("Each task needs a stable id, content and an optional status or criterion_id")
        name, content, status = item.get("id"), item.get("content"), item.get("status", "pending")
        if not isinstance(name, str) or not _TASK_ID.fullmatch(name) or name in ids:
            raise ValueError("Use unique task IDs of up to 64 ASCII letters, digits, hyphens or underscores")
        if not isinstance(content, str) or not content.strip() or _CONTROL.search(content) or len(content.encode()) > 1024:
            raise ValueError("Task content must be one nonempty line of up to 1,024 bytes")
        if status not in _STATUSES or (status == "in_progress" and active):
            raise ValueError("Use a valid task status and at most one in-progress task")
        if "criterion_id" in item and (not isinstance(item["criterion_id"], str) or not item["criterion_id"]):
            raise ValueError("Choose a criterion ID from the accepted plan")
        row = {**item, "content": content.strip(), "status": status}
        result.append(row)
        ids.add(name)
        active |= status == "in_progress"
    with journal.transaction() as db:
        db.execute("BEGIN")
        if _tasks_in(db, workspace, session, category)["at"] != expected:
            raise JournalConflict("The task list changed. Read the current revision and retry.")
        linked = {item["criterion_id"] for item in result if "criterion_id" in item}
        approved = accepted_criteria_in(db, workspace, session) if linked and category == _CATEGORY else None
        if linked and (not approved or arguments.get("plan_digest") != approved["digest"]
                       or type(arguments.get("plan_at")) is not int or arguments["plan_at"] != approved["at"]
                       or linked - {item["id"] for item in approved["criteria"]}):
            raise ValueError("Read the current approved plan revision and digest and choose its criteria")
    return expected, {"todos": result, **({"plan": _plan_address(approved)} if approved else {})}


async def record_task_call(receipts, step, call, definition):
    from wairu.sessions.coding_receipts import pending_interactive_in
    from wairu.sessions.turn_cancellation import require_no_cancel
    from wairu.sessions.turn_pausing import require_no_pause

    journal, workspace = receipts.journal, receipts.workspace
    interactive = receipts.interactive
    session = receipts.parent if interactive else receipts.id
    category = _CATEGORY if interactive else _HEADLESS_CATEGORY
    policy = receipts.task_policy
    if policy is None:
        raise ValueError("This turn has no admitted native task policy")
    write = definition is TASK_WRITE
    arguments = call["arguments"]
    if write:
        expected, body = await asyncio.to_thread(_prepare, journal, workspace, session, category, arguments,
                                                 policy["max_items"])
        payload = {"at": expected + 1, "count": len(body["todos"]), **body}
    else:
        if arguments:
            raise ValueError("todo_read takes no arguments")
        payload = await asyncio.to_thread(read_tasks, journal, workspace, session, headless=not interactive)

    def admit(db):
        require_no_cancel(db, workspace, receipts.id, "effect.started")
        if receipts.opened.get("headless_pause"):
            require_no_pause(db, workspace, receipts.id)
        if interactive and pending_interactive_in(db, workspace, session) != receipts.id:
            raise JournalConflict("The recorded turn no longer owns this session")
        if not write:
            return
        if body.get("plan") and body["plan"] != _plan_address(accepted_criteria_in(db, workspace, session)):
            raise JournalConflict("The task links refer to a superseded plan")
        journal.append_in_transaction(
            db, stream=_stream(workspace, session, category), workspace=workspace, parent=session, category=category,
            expected_tail=expected, command=f"{receipts.id}/{step}/{call['id']}", kind="tasks.replaced",
            body={"version": 1, **body, "source": {"turn": receipts.id, "step": step, "call_id": call["id"]}},
        )

    result = {"tool_name": call["name"], "call_id": call["id"], "success": True, "result": payload}
    await receipts.add_call("tool.result", step, call["id"], result=result, executed=True, pending=None, before_insert=admit)
    return result


def task_evidence_label(item):
    parts = []
    if criterion := item.get("criterion"):
        parts.append(f"criterion {criterion['id']} {criterion['state']}")
    if candidate := item.get("candidate"):
        parts.append(f"candidate {candidate['state']}")
    return f" · {' · '.join(parts)}" if parts else ""


def format_tasks(view):
    heading = f"Tasks · revision {view['at']}" if "at" in view else "Tasks"
    lines = [f"{item['id']} · {item['status']} · {item['content']}{task_evidence_label(item)}" for item in view["todos"]]
    return "\n".join([heading, *lines])
