"""Publish revision-pinned stock specification tasks on a native swarm board."""

from collections import defaultdict
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import UninitializedJournal, contract_bytes, contract_digest
from wairu.sessions.swarm_task_proposals import _publish
from wairu.sessions.swarm_tasks import (
    MAX_SUBJECT_BYTES, MAX_TASKS, _board_in, _tasks_in, open_board_in, task_fields, validate_task_additions,
)
from wairu.spec_swarm import prepare_spec_tasks
from wairu.specflow import SpecError


def _board_key(task_id: str) -> str:
    return task_id.replace(".", "-")


def prepare_spec_board(cwd, settings, framework, item, parent, task_ids, *, board=None, source=(), depends=()):
    if not isinstance(parent, str) or not parent.strip():
        raise SpecError("invalid_board", "Supply the owning conversation with --parent.")
    root, packets = prepare_spec_tasks(cwd, settings, framework, item, task_ids or None, source=source, limit=MAX_TASKS)
    selected = packets[0]["item"]
    scope = {"root": str(root), "parent": parent, "framework": framework, "item": selected}
    if board is None:
        board = uuid5(NAMESPACE_URL, f"wairu:spec-task-board:{contract_digest(scope)}").hex
    ids = {packet["task"]["id"] for packet in packets}
    dependencies = defaultdict(list)
    for option in depends:
        key, _, prerequisite = option.partition("=")
        if key not in ids or not prerequisite:
            raise SpecError("invalid_dependency", "Use --depends TASK=PREREQUISITE for a selected task.")
        dependencies[key].append(_board_key(prerequisite))
    rows = []
    for packet in packets:
        row = packet["task"]
        if row["checked"]:
            raise SpecError("invalid_assignment", f"{row['id']} is already checked. Import open tasks into the board.")
        label = row["label"]
        encoded = label.encode("utf-8")
        subject = (label if len(encoded) <= MAX_SUBJECT_BYTES
                   else encoded[:MAX_SUBJECT_BYTES - 3].decode("utf-8", errors="ignore") + "...")
        fields = task_fields(_board_key(row["id"]), subject, label)
        rows.append({**fields, "depends": dependencies[row["id"]],
                     "spec_task": {**packet, "initial_depends": dependencies[row["id"]]}})
    sizes = [len(contract_bytes(row)) for row in rows]
    if max(sizes) > settings.swarm_assignment_max_bytes or sum(sizes) > settings.swarm_total_max_bytes:
        raise SpecError("assignment_limit", "Select smaller source ranges or import fewer tasks.")
    return {"schema": "wairu.spec.board/v1", **scope, "board": board, "tasks": rows}


def _board_import(plan, existing):
    pending, reused = [], []
    for task in plan["tasks"]:
        key = task["id"]
        if key not in existing:
            pending.append(task)
        elif existing[key].get("spec_task") == task["spec_task"]:
            reused.append(key)
        else:
            raise SpecError("task_conflict", f"Board task {key} already has a different assignment.")
    validate_task_additions(existing, pending)
    return pending, reused


def _existing_board(db, plan, supplied):
    board = plan["board"]
    if supplied or db.execute("SELECT 1 FROM streams WHERE id=?", (board,)).fetchone():
        return _board_in(db, plan["root"], plan["parent"], board, active=True), _tasks_in(db, board)
    return None, {}


def import_spec_board(journal, cwd, settings, framework, item, parent, task_ids, *, board=None, source=(),
                      depends=(), preview=False, expect_plan=None):
    plan = prepare_spec_board(cwd, settings, framework, item, parent, task_ids, board=board,
                              source=source, depends=depends)
    digest = contract_digest(plan)
    if expect_plan is not None and expect_plan != digest:
        raise SpecError("plan_changed", "The spec task import changed. Preview the current graph.")
    if preview:
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                head, existing = _existing_board(db, plan, board is not None)
        except (FileNotFoundError, UninitializedJournal):
            if board is not None:
                raise SpecError("invalid_board", "No task board journal exists in this workspace.") from None
            head, existing = None, {}
        pending, reused = _board_import(plan, existing)
        return {**plan, "sha256": digest, "state": "preview", "board_at": head["at"] if head else None,
                "new_tasks": [task["id"] for task in pending], "reused": reused}

    workspace = plan["root"]
    target = plan["board"]
    with journal.transaction(write=True) as db:
        head, existing = _existing_board(db, plan, board is not None)
        pending, reused = _board_import(plan, existing)
        if head is None:
            head = open_board_in(journal, db, workspace, parent, target)
        written = _publish(journal, db, workspace, parent,
                           {"board": target, "board_at": head["at"], "tasks": pending, "plan": None},
                           {}, f"spec-import/{digest}")
        at = written[-1]["sequence"] if written else head["at"]
    return {**plan, "sha256": digest, "state": "published", "board_at": at, "published": written, "reused": reused}
