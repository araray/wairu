"""Publish revision-pinned stock specification tasks on a native swarm board."""

from collections import defaultdict
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_bytes, contract_digest
from wairu.sessions.swarm_task_proposals import _publish
from wairu.sessions.swarm_tasks import (
    MAX_SUBJECT_BYTES, MAX_TASKS, _append_task, _at_revision, _blockers, _board_in, _project, _tasks_in,
    open_board_in, task_fields, validate_task_additions,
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


def _reconciled_board_entry(db, workspace, parent, board, key, expected, receipt):
    head = _board_in(db, workspace, parent, board)
    tasks = _tasks_in(db, board)
    current = tasks.get(key)
    source = receipt["source"]
    imported = current.get("spec_task") if current else None
    if not imported or any(imported[field] != source[field] for field in ("framework", "item")):
        raise SpecError("task_conflict", "This board has no matching imported specification task.")
    decision = current.get("decision", {})
    if (current["state"] == "completed" and decision.get("reconciliation", {}).get("sha256") == receipt["sha256"]
            and expected in (current["revision"] - 1, current["revision"])):
        return head, tasks, current, True
    if head["revoked"]:
        raise ValueError("This task board has been revoked")
    task = _at_revision(tasks, key, expected)
    if task["state"] != "pending" or task.get("offer") or _blockers(tasks, task):
        raise JournalConflict("Only a ready, unclaimed task without an offer can be completed from a landing.")
    return head, tasks, task, False


def _require_import_matches_delivery(imported, delivered):
    original, task = imported["task"], delivered["task"]
    if (any(original[field] != task[field] for field in ("id", "path", "label"))
            or not all(any(
                span["path"] == grant["path"] and span["sha256"] == grant["sha256"]
                and grant["first"] <= span["first"] <= span["last"] <= grant["last"]
                for grant in delivered["sources"]
            ) for span in imported["sources"])):
        raise SpecError("task_conflict", "The landed assignment does not cover the imported task and requirements.")


def complete_spec_board_task(journal, cwd, settings, board, parent, expected, digest):
    """Adopt a settled landing for one ready, revision-pinned board task."""
    from wairu.spec_reconcile import guard_reconciled_task, read_task_reconciliation

    if type(expected) is not int or expected < 1:
        raise ValueError("Use a positive task revision.")
    cwd = cwd.resolve()
    workspace = str(cwd)
    receipt = read_task_reconciliation(journal, workspace, digest)
    source = receipt["source"]
    key = _board_key(source["task_id"])

    def inspect(db):
        return _reconciled_board_entry(db, workspace, parent, board, key, expected, receipt)

    with journal.transaction() as db:
        db.execute("BEGIN")
        head, tasks, task, reused = inspect(db)
    if reused:
        return {"board": board, "board_at": head["at"], "task": _project(tasks, task), "reused": True}
    with guard_reconciled_task(journal, cwd, settings, receipt) as (delivered, target_head):
        with journal.transaction(write=True) as db:
            head, tasks, task, reused = inspect(db)
            if not reused:
                _require_import_matches_delivery(task["spec_task"], delivered)
                task.update(state="completed", decision={
                    "action": "reconcile",
                    "reason": "The verified task delivery landed and the specification checkbox was reconciled.",
                    "reconciliation": {
                        "sha256": digest,
                        **{field: source[field] for field in ("batch", "member", "generation", "receipt")},
                        "landing": receipt["landing"]["digest"], "target_head": target_head,
                    },
                })
                head["at"] = _append_task(journal, db, workspace, parent, head, task, f"spec-complete/{key}/{digest}")
            return {"board": board, "board_at": head["at"], "task": _project(tasks, task), "reused": reused}
