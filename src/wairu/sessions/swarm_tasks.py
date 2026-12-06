"""Revisioned task dependencies and worker claims for an enrolled local swarm."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_continuations import continuation_records, member_ref, stable_worker_head
from wairu.sessions.turn_cancellation import require_no_cancel

CATEGORY = "swarm-tasks"
PROTOCOL = 1
MAX_TASKS = 64
MAX_DEPENDENCIES = 16
MAX_SUBJECT_BYTES = 200
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
_BOARD = re.compile(r"[0-9a-f]{32}")


def validate_binding(binding):
    if (not isinstance(binding, dict) or binding.keys() != {"id", "version"}
        or type(binding["version"]) is not int or binding["version"] != PROTOCOL
        or not isinstance(binding["id"], str) or not _BOARD.fullmatch(binding["id"])):
        raise ValueError("Invalid swarm task board binding")


def _board_in(db, workspace, parent, board, *, active=False):
    if not isinstance(board, str) or not _BOARD.fullmatch(board):
        raise ValueError("Use the board ID returned by Wairu")
    row = db.execute("""SELECT s.tail, e.body FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='board.opened'
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (board, workspace, parent, CATEGORY)).fetchone()
    if row is None:
        raise ValueError("Unknown task board in this workspace and conversation")
    validate_binding(json.loads(row["body"]))
    revoked = db.execute("SELECT 1 FROM events WHERE stream=? AND kind='board.revoked'", (board,)).fetchone()
    if active and revoked:
        raise ValueError("This task board has been revoked")
    return {"id": board, "at": row["tail"], "revoked": bool(revoked), "version": PROTOCOL}


def bind_board(db, workspace, parent, binding):
    validate_binding(binding)
    return _board_in(db, workspace, parent, binding["id"], active=True)


def open_board_in(journal, db, workspace, parent, board):
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("A task board requires the owning conversation ID")
    journal.append_in_transaction(db, stream=board, workspace=workspace, parent=parent, category=CATEGORY,
                                  expected_tail=0, command="open", kind="board.opened",
                                  body={"id": board, "version": PROTOCOL})
    return {"id": board, "at": 1, "revoked": False, "version": PROTOCOL, "tasks": []}


def create_board(journal, workspace, parent):
    with journal.transaction(write=True) as db:
        return open_board_in(journal, db, workspace, parent, uuid4().hex)


def revoke_board(journal, workspace, parent, board):
    with journal.transaction(write=True) as db:
        head = _board_in(db, workspace, parent, board)
        if not head["revoked"]:
            head["at"] = journal.append_in_transaction(
                db, stream=board, workspace=workspace, parent=parent, category=CATEGORY,
                expected_tail=head["at"], command="revoke", kind="board.revoked", body={},
            )
            head["revoked"] = True
        return head


def _tasks_in(db, board):
    rows = db.execute("""SELECT body FROM events WHERE stream=? AND seq IN (
        SELECT max(seq) FROM events WHERE stream=? AND kind='task.changed'
        GROUP BY json_extract(body,'$.id')) ORDER BY json_extract(body,'$.created')""", (board, board))
    tasks = [json.loads(row["body"]) for row in rows]
    return {task["id"]: task for task in tasks}


def _blockers(tasks, task):
    return [key for key in task["depends"] if tasks[key]["state"] != "completed"]


def _project(tasks, task, worker_id=None):
    blockers = _blockers(tasks, task)
    offer = task.get("offer")
    ready = task["state"] == "pending" and not blockers and (offer is None or offer["worker_id"] == worker_id)
    return {**task, "blocked_by": blockers, "ready": ready}


def read_board(journal, workspace, parent, board, *, if_at=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        head = _board_in(db, workspace, parent, board)
        if if_at == head["at"]:
            return {**head, "unchanged": True}
        tasks = _tasks_in(db, board)
        return {**head, "tasks": [_project(tasks, task) for task in tasks.values()]}


def read_board_history(journal, workspace, parent, board, *, after=0, limit=50):
    if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("Use a nonnegative cursor and a page size of 1 to 128")
    with journal.transaction() as db:
        db.execute("BEGIN")
        head = _board_in(db, workspace, parent, board)
        if after > head["at"]:
            raise ValueError("The history cursor is beyond the recorded board")
        rows = db.execute("SELECT seq,kind,at,body FROM events WHERE stream=? AND seq>? ORDER BY seq LIMIT ?",
                          (board, after, limit))
        events = [{"sequence": row["seq"], "kind": row["kind"], "time": row["at"], **(
            {"task": json.loads(row["body"])} if row["kind"] == "task.changed" else {}
        )} for row in rows]
        return {**head, "events": events, "next_after": events[-1]["sequence"] if events else after}


def _text(value, field, limit):
    if (not isinstance(value, str) or not value.strip() or len(value.encode()) > limit
        or any((ord(char) < 32 and char not in "\n\t") or 127 <= ord(char) <= 159 for char in value)):
        raise ValueError(f"Supply {field} with up to {limit} UTF-8 bytes")
    return value.strip()


def _validate_dependencies(tasks, key, depends):
    if (not isinstance(depends, list) or len(depends) > MAX_DEPENDENCIES
        or any(not isinstance(dep, str) or dep not in tasks for dep in depends)
        or len(set(depends)) != len(depends) or any(tasks[dep]["state"] == "cancelled" for dep in depends)):
        raise ValueError("Select distinct existing, non-cancelled dependencies from this board")
    visited = set()
    pending = list(depends)
    while pending:
        dep = pending.pop()
        if dep == key:
            raise ValueError("This change would create a task dependency cycle")
        if dep not in visited:
            visited.add(dep)
            pending.extend(tasks[dep]["depends"])


def validate_task_additions(existing, tasks):
    keys = {task["id"] for task in tasks}
    if len(keys) != len(tasks) or keys & existing.keys():
        raise ValueError("Every proposed task needs a distinct unused ID")
    if len(existing) + len(tasks) > MAX_TASKS:
        raise ValueError(f"The published graph would exceed the {MAX_TASKS}-task limit")
    graph = {**existing, **{task["id"]: {**task, "state": "pending"} for task in tasks}}
    for task in tasks:
        _validate_dependencies(graph, task["id"], task["depends"])


def _append_task(journal, db, workspace, parent, head, task, command):
    return journal.append_in_transaction(
        db, stream=head["id"], workspace=workspace, parent=parent, category=CATEGORY,
        expected_tail=head["at"], command=command, kind="task.changed", body=task,
    )


def task_fields(key, subject, description):
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise ValueError("Use a task ID of up to 64 ASCII letters, digits, underscores or hyphens")
    subject = _text(subject, "a subject", MAX_SUBJECT_BYTES)
    if len(subject.splitlines()) != 1:
        raise ValueError("Use one line for the subject")
    description = _text(description, "a description", 4096)
    return {"id": key, "subject": subject, "description": description}


def add_task(journal, workspace, parent, board, key, subject, description, depends):
    fields = task_fields(key, subject, description)
    with journal.transaction(write=True) as db:
        head = _board_in(db, workspace, parent, board, active=True)
        tasks = _tasks_in(db, board)
        if key in tasks or len(tasks) >= MAX_TASKS:
            raise ValueError("Choose an unused task ID within the board's task limit")
        _validate_dependencies(tasks, key, depends)
        task = {**fields, "depends": depends,
                "state": "pending", "revision": 1, "created": head["at"] + 1}
        _append_task(journal, db, workspace, parent, head, task, f"create/{key}")
        return _project(tasks, task)


def _at_revision(tasks, key, expected):
    if not isinstance(key, str) or key not in tasks:
        raise ValueError("Unknown task in this board")
    task = tasks[key]
    if type(expected) is not int or task["revision"] != expected:
        raise JournalConflict(f"Task {key} is at revision {task['revision']}. Read it and retry.")
    return {**task, "revision": expected + 1}


def prepare_assignment(db, workspace, parent, board, key, expected, worker_id, *, source=None):
    head = _board_in(db, workspace, parent, board, active=True)
    tasks = _tasks_in(db, board)
    task = _at_revision(tasks, key, expected)
    if task["state"] != "pending":
        raise ValueError("Assignment offers apply to pending tasks")
    if worker_id is None:
        if "offer" not in task:
            raise ValueError("This task has no assignment offer")
        task.pop("offer")
    else:
        if _blockers(tasks, task):
            raise ValueError("Wait for prerequisites before offering this task")
        if task.get("offer", {}).get("worker_id") == worker_id:
            raise ValueError("This task is already offered to that worker")
        position = stable_worker_head(db, workspace, parent, worker_id)
        batch, _ = member_ref(position)
        manifest = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (batch,)).fetchone()
        if json.loads(manifest["body"]).get("task_board") != {"id": board, "version": PROTOCOL}:
            raise ValueError("The worker's current swarm has not enrolled this task board")
        task["offer"] = {"worker_id": worker_id, **({"coordinator": source} if source else {})}
    return head, task, _project(tasks, task)


def append_assignment(journal, db, workspace, parent, head, task):
    # A worker launched by an older host can see a new task revision. Fence its
    # claim at the same write boundary even if its in-memory code ignores offers.
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_task_offer BEFORE INSERT ON events
        WHEN NEW.kind='task.changed' AND EXISTS (
            SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='task.changed'
              AND json_extract(e.body,'$.id')=json_extract(NEW.body,'$.id')
              AND json_extract(e.body,'$.revision')=json_extract(NEW.body,'$.revision')-1
              AND json_type(e.body,'$.offer')='object'
              AND ((json_extract(NEW.body,'$.state')='claimed'
                    AND json_extract(e.body,'$.offer.worker_id') IS NOT json_extract(NEW.body,'$.owner.worker_id'))
                   OR (json_extract(NEW.body,'$.state')!='pending' AND json_type(NEW.body,'$.offer') IS NOT NULL)))
        BEGIN SELECT RAISE(ABORT,'Task assignment requires an offer-aware Wairu worker'); END""")
    action = "offer" if "offer" in task else "withdraw"
    return _append_task(journal, db, workspace, parent, head, task, f"assignment/{action}/{task['id']}/{task['revision']}")


def assign_task(journal, workspace, parent, board, key, expected, worker_id):
    with journal.transaction(write=True) as db:
        head, task, projection = prepare_assignment(db, workspace, parent, board, key, expected, worker_id)
        append_assignment(journal, db, workspace, parent, head, task)
        return projection


def _submitted_task(journal, workspace, parent, board, key, expected):
    with journal.transaction() as db:
        db.execute("BEGIN")
        _board_in(db, workspace, parent, board)
        task = _at_revision(_tasks_in(db, board), key, expected)
        if task["state"] != "submitted":
            raise ValueError("Choose a submitted task for review")
        return task


@contextmanager
def _submission_verification(journal, workspace, task):
    if not (worktree := task["submission"].get("worktree")):
        yield None
        return
    from wairu.sessions.worktrees import Worktrees

    with Worktrees(journal, Path(workspace)).task_verification(worktree) as verification:
        yield verification


def task_evidence(journal, workspace, parent, board, key, expected):
    task = _submitted_task(journal, workspace, parent, board, key, expected)
    with _submission_verification(journal, workspace, task) as verification:
        return {"task_id": key, "revision": expected, "verification": verification,
                "sha256": contract_digest(verification) if verification is not None else None}


def update_task(journal, workspace, parent, board, key, expected, action, *, depends=None, reason=None,
                evidence_sha256=None):
    if action not in ("dependencies", "accept", "return", "release", "cancel"):
        raise ValueError("Choose a task board action")
    if action == "accept":
        task = _submitted_task(journal, workspace, parent, board, key, expected)
        if task["submission"].get("worktree", {}).get("draft_check"):
            raise ValueError("Complete this submitted spec task using its verified landing and spec reconciliation.")
        with _submission_verification(journal, workspace, task) as verification:
            if evidence_sha256 is not None and evidence_sha256 != contract_digest(verification):
                raise JournalConflict("Worktree verification changed. Reopen the task review.")
            if verification is not None and verification["required"] and verification["state"] != "passed":
                detail = verification.get("reason") or f"Verification is {verification['state']}"
                raise ValueError(f"Task acceptance requires passing worktree verification. {detail}")
            passed = verification if verification is not None and verification["state"] == "passed" else None
            return _update_task(journal, workspace, parent, board, key, expected, action, reason=reason, verification=passed)
    if evidence_sha256 is not None:
        raise ValueError("An evidence digest applies to task acceptance")
    return _update_task(journal, workspace, parent, board, key, expected, action, depends=depends, reason=reason)


def _update_task(journal, workspace, parent, board, key, expected, action, *, depends=None, reason=None, verification=None):
    with journal.transaction(write=True) as db:
        head = _board_in(db, workspace, parent, board, active=True)
        tasks = _tasks_in(db, board)
        task = _at_revision(tasks, key, expected)
        state = task["state"]
        if action == "dependencies" and state == "pending":
            _validate_dependencies(tasks, key, depends)
            task["depends"] = depends
        elif (action, state) in {("accept", "submitted"), ("return", "submitted"), ("release", "claimed")}:
            task["decision"] = {"action": action, "reason": _text(reason, "a decision reason", 1024)}
            if verification is not None:
                task["decision"]["verification"] = verification
            task["state"] = "completed" if action == "accept" else "pending"
            if task["state"] == "pending":
                task.pop("owner")
                task.pop("submission", None)
        elif action == "cancel" and state in {"pending", "claimed", "submitted"}:
            if any(key in other["depends"] and other["state"] != "cancelled" for other in tasks.values()):
                raise ValueError("Remove active dependencies on this task before cancelling it")
            task["decision"] = {"action": action, "reason": _text(reason, "a cancellation reason", 1024)}
            task["state"] = "cancelled"
            task.pop("offer", None)
        else:
            raise ValueError(f"Action {action} is unavailable for a {state} task")
        _append_task(journal, db, workspace, parent, head, task, f"operator/{key}/{task['revision']}")
        return _project(tasks, task)


async def _needs_recorded_worker(**_arguments):
    raise ValueError("Swarm task tools require their admitted recorded worker")


_KEY_SCHEMA = {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"}
TASK_LIST = ToolDefinition(
    "team_task_list", "List tasks on this swarm's board. Pass ready=true to find unclaimed work with no blockers, "
    "or pass id to read one task in full. Use the displayed revision for updates.",
    {"type": "object", "additionalProperties": False,
     "properties": {"id": _KEY_SCHEMA, "ready": {"type": "boolean"}}},
    _needs_recorded_worker, idempotent=True,
)
TASK_UPDATE = ToolDefinition(
    "team_task_update", "Claim a ready task, adopt your own claim after recovery, release it, or submit it for "
    "operator review. Supply a report with submit. This tool does not grant file, command or model permissions.",
    {"type": "object", "additionalProperties": False, "required": ["id", "expected_revision", "action"],
     "properties": {"id": _KEY_SCHEMA, "expected_revision": {"type": "integer", "minimum": 1},
                    "action": {"type": "string", "enum": ["claim", "adopt", "release", "submit"]},
                    "report": {"type": "string", "maxLength": 4096}}},
    _needs_recorded_worker, exclusive=True,
)
BOARD_TOOLS = (TASK_LIST, TASK_UPDATE)


def _worker_in(db, worker, *, active):
    worker.require_current(db)
    manifest = json.loads(db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (worker.batch,)).fetchone()[0])
    turn = manifest["parent_effect"]["turn"]
    require_no_cancel(db, worker.workspace, turn, "effect.started")
    if db.execute("SELECT 1 FROM events WHERE stream=? AND kind IN ('archive.requested','turn.closed')", (turn,)).fetchone():
        raise JournalConflict("The swarm's recorded parent turn is closed or archived")
    continuations = continuation_records(manifest)
    position = f"{worker.batch}/{worker.member}"
    identity = continuations[worker.member - 1]["agent_id"] if worker.member <= len(continuations) else position
    if stable_worker_head(db, worker.workspace, worker.parent, identity) != position:
        raise JournalConflict("This worker position was superseded")
    binding = worker.task_board
    validate_binding(binding)
    assigned = None
    if spec_board := manifest.get("spec_board"):
        from wairu.spec_board import board_task_selection

        assigned = board_task_selection(spec_board)[worker.member - 1]["id"]
    return _board_in(db, worker.workspace, worker.parent, binding["id"], active=active), {
        "worker_id": identity, "batch": worker.batch, "member": worker.member,
        "generation": worker.generation, "origin": worker.origin,
    }, assigned


def _worker_change(tasks, arguments, position, invocation):
    if (not isinstance(arguments, dict) or arguments.keys() - {"id", "expected_revision", "action", "report"}
        or (arguments.get("action") != "submit" and "report" in arguments)):
        raise ValueError("Use the task ID, revision and action, with a report for submission")
    task = _at_revision(tasks, arguments.get("id"), arguments.get("expected_revision"))
    action = arguments.get("action")
    state = task["state"]
    owner = task.get("owner", {})
    owns_claim = state == "claimed" and all(owner.get(key) == value for key, value in position.items())
    if action == "claim" and state == "pending" and not _blockers(tasks, task):
        if "offer" in task and task["offer"]["worker_id"] != position["worker_id"]:
            raise ValueError("This task is offered to a different worker")
        task.pop("offer", None)
        task.update(state="claimed", owner={**position, **invocation})
    elif (action == "adopt" and state == "claimed" and not owns_claim
          and owner["worker_id"] == position["worker_id"]):
        task["owner"] = {**position, **invocation}
    elif action == "release" and owns_claim:
        task["state"] = "pending"
        task.pop("owner")
    elif action == "submit" and owns_claim:
        report = _text(arguments.get("report"), "a task report", 4096)
        task.update(state="submitted", submission={"report": report, **invocation})
    else:
        raise ValueError("Task is blocked, in the wrong state, or owned by a different worker position")
    task["last_worker_action"] = {"action": action, **position, **invocation}
    return task


def _worker_list(head, tasks, arguments, worker_id, *, assigned=None):
    if (not isinstance(arguments, dict) or arguments.keys() - {"id", "ready"}
        or ("ready" in arguments and type(arguments["ready"]) is not bool)
        or ("id" in arguments and "ready" in arguments)):
        raise ValueError("Use an optional task ID or readiness filter")
    head = {**head, "worker_id": worker_id}
    if "id" in arguments:
        key = arguments["id"]
        if not isinstance(key, str) or key not in tasks:
            raise ValueError("Unknown task in this board")
        return {**head, "task": _project(tasks, tasks[key], worker_id)}
    rows = []
    for task in tasks.values():
        if assigned is not None and task["id"] != assigned:
            continue
        item = _project(tasks, task, worker_id)
        if not arguments.get("ready") or item["ready"]:
            rows.append({key: value for key, value in item.items() if key in {
                "id", "subject", "revision", "state", "ready", "blocked_by", "owner", "criterion_id", "offer",
            }})
    return {**head, "tasks": rows}


async def record_board_call(turn, step, call, definition):
    worker = turn.worker
    journal = worker.journal
    write = definition is TASK_UPDATE
    arguments = call["arguments"]
    invocation = {"turn": turn.id, "step": step, "call_id": call["id"]}
    proposal = turn.steps[step]
    if not any(saved == call for saved in proposal["calls"]) or call["name"] != definition.name:
        raise ValueError("The task tool differs from its recorded native proposal")

    def scope(db):
        head, position, assigned = _worker_in(db, worker, active=write)
        if assigned is not None and isinstance(arguments, dict) and arguments.get("id", assigned) != assigned:
            raise ValueError(f"This worker's board access is limited to its offered task {assigned}.")
        return head, position, assigned

    def prepare():
        with journal.transaction() as db:
            db.execute("BEGIN")
            head, position, assigned = scope(db)
            tasks = _tasks_in(db, head["id"])
            if write:
                change = _worker_change(tasks, arguments, position, invocation)
                return {"board": head["id"], "task": _project(tasks, change)}, change
            return _worker_list(head, tasks, arguments, position["worker_id"], assigned=assigned), None

    payload, change = await asyncio.to_thread(prepare)
    worktree = None
    if write and arguments["action"] == "submit" and worker.checkout:
        worktree = await asyncio.to_thread(worker.checkout.worktrees.seal_task_submission, worker.checkout.binding)
        if worker.draft_check:
            from wairu.sessions.swarm_draft_checks import verified_checkpoint

            receipt = JournalWriter(journal, worker.workspace, worker.parent, "swarm", worker.batch)
            checkpoint, verdict = await asyncio.to_thread(
                verified_checkpoint, worker.checkout, receipt, worker.member, worker.origin, worker.draft_check,
            )
            if worktree["checkpoint"] != checkpoint:
                raise JournalConflict("The worktree changed before submitting the verified draft.")
            worktree["draft_check"] = verdict
        change["submission"]["worktree"] = worktree

    def admit(db):
        head, position, _ = scope(db)
        turn.check_spend(BudgetLedger(journal, worker.workspace), proposal["spend"], db=db)
        if write:
            tasks = _tasks_in(db, head["id"])
            current = _worker_change(tasks, arguments, position, invocation)
            if worktree:
                current["submission"]["worktree"] = worktree
                if worktree["required"] or "draft_check" in worktree:
                    _protect_worktree_approval(db)
            if change != current:
                raise JournalConflict("Task authority changed before publication")
            _append_task(journal, db, worker.workspace, worker.parent, head, change,
                         f"worker/{turn.id}/{step}/{call['id']}")

    result = {"tool_name": call["name"], "call_id": call["id"], "success": True, "result": payload}
    await turn.add_call("tool.result", step, call["id"], result=result, executed=True, pending=None, before_insert=admit)
    return result


def _protect_worktree_approval(db):
    # Existing owner processes can still review text reports, but cannot accept
    # a sealed verified submission without recording its passing evidence.
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_task_verification BEFORE INSERT ON events
        WHEN NEW.kind='task.changed' AND json_extract(NEW.body,'$.state')='completed'
          AND json_extract(NEW.body,'$.submission.worktree.required')=1
          AND json_extract(NEW.body,'$.decision.verification.state') IS NOT 'passed'
        BEGIN SELECT RAISE(ABORT,'Task acceptance requires passing worktree verification'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_spec_task_landing BEFORE INSERT ON events
        WHEN NEW.kind='task.changed' AND json_extract(NEW.body,'$.state')='completed'
          AND json_type(NEW.body,'$.submission.worktree.draft_check')='object'
          AND json_type(NEW.body,'$.decision.reconciliation') IS NOT 'object'
        BEGIN SELECT RAISE(ABORT,'A verified spec submission requires a settled landing'); END""")


def format_board(view):
    heading = f"Swarm tasks · revision {view['at']}" + (" · revoked" if view["revoked"] else "")
    lines = [heading]
    for task in view["tasks"]:
        line = f"{task['id']} · r{task['revision']} · {task['state']} · {task['subject']}"
        if task["ready"]:
            line += " · ready"
        if offer := task.get("offer"):
            line += f" · offered to {offer['worker_id']}"
        if task["blocked_by"]:
            line += f" · waits for {', '.join(task['blocked_by'])}"
        if owner := task.get("owner"):
            line += f" · {owner['worker_id']} g{owner['generation']}"
        if task.get("decision", {}).get("verification"):
            line += " · verified"
        elif task["state"] == "submitted" and task["submission"].get("worktree", {}).get("required"):
            line += " · verification required"
        lines.append(line)
    return "\n".join(lines)
