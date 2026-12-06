"""Bind a recorded workflow check to its task artifact and project item."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.spec_check_inputs import observe_check_inputs, valid_input_scope
from wairu.specflow import FRAMEWORKS, SpecProject, SpecSettings, task_entries

_SHA256 = re.compile(r"[0-9a-f]{64}")


def valid_verification_item(item: object) -> bool:
    if (not isinstance(item, dict)
            or item.keys() - {"inputs", "completion_freshness", "task_completion"} != {"framework", "path", "max_task_bytes"}
            or ("inputs" in item and not valid_input_scope(item["inputs"]))
            or ("completion_freshness" in item and (item["completion_freshness"] is not True or "inputs" not in item))
            or ("task_completion" in item and (item.get("completion_freshness") is not True
                 or (item["task_completion"] is not None and not valid_task_digest(item["task_completion"]))))
            or item["framework"] not in FRAMEWORKS or type(item["max_task_bytes"]) is not int
            or item["max_task_bytes"] < 1 or not isinstance(item["path"], str) or "\0" in item["path"]):
        return False
    path = Path(item["path"])
    if not path.parts or path.is_absolute() or {"..", ".git"}.intersection(path.parts) or path.as_posix() != item["path"]:
        return False
    return item["framework"] != "openspec" or (
        len(path.parts) == 3 and path.parts[:2] == ("openspec", "changes") and path.name != "archive"
    )


def valid_task_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _task_bytes(root: Path, item: dict) -> bytes | None:
    settings = SpecSettings(max_file_bytes=item["max_task_bytes"])
    project = SpecProject(item["framework"], root, settings)
    try:
        return project.read(Path(item["path"]) / "tasks.md")
    except (OSError, ValueError, OverflowError):
        return None


def observe_verified_tasks(root: Path, item: dict) -> str | None:
    """Read the exact task bytes visible at native shell completion."""
    data = _task_bytes(root, item)
    return hashlib.sha256(data).hexdigest() if data is not None else None


def observe_task_checklist(root: Path, item: dict) -> dict | None:
    """Observe membership and marks from a single bounded task file read."""
    if (data := _task_bytes(root, item)) is None:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    entries = list(task_entries(text))
    return {
        "tasks_sha256": hashlib.sha256(data).hexdigest(),
        "checklist_sha256": contract_digest({"labels": sorted(label for _, _, label in entries)}),
        "total": len(entries),
        "completed": sum(checked for _, checked, _ in entries),
    }


def _task_completion(expected: str | None, observed: dict | None) -> dict:
    status = "unavailable"
    if observed is not None:
        if expected is not None and observed["checklist_sha256"] != expected:
            status = "checklist_changed"
        elif observed["total"]:
            status = "complete" if observed["completed"] == observed["total"] else "incomplete"
    return {"required": expected is not None, "status": status, "observed": observed}


def _valid_checklist(observed) -> bool:
    return observed is None or (
        isinstance(observed, dict) and observed.keys() == {"tasks_sha256", "checklist_sha256", "total", "completed"}
        and valid_task_digest(observed["tasks_sha256"]) and valid_task_digest(observed["checklist_sha256"])
        and type(observed["total"]) is int and type(observed["completed"]) is int
        and 0 <= observed["completed"] <= observed["total"]
    )


def _revision(expected, current) -> str:
    if expected is None or current is None:
        return "unavailable"
    return "matched" if expected == current else "changed"


def _inputs_revision(observed: dict, current: str | None) -> str:
    before, after = observed.get("before"), observed.get("after")
    if before is None or after is None:
        return "unavailable"
    return "changed_during_check" if before != after else _revision(after, current)


def _check_receipt(turn, check: dict) -> dict:
    sequence = check.get("result_sequence")
    return next((turn.results[key] for key, seq in turn.result_sequences.items() if sequence == seq), {})


def _completion_fields(check: dict, receipt: dict, inputs: str | None, tasks: str | None) -> dict:
    inputs_revision = _inputs_revision(receipt.get("spec_check_inputs", {}), inputs)
    tasks_revision = _revision(receipt.get("spec_tasks_sha256"), tasks)
    verified = check["status"] == "passed" and inputs_revision == tasks_revision == "matched"
    return {
        "status": "verified" if verified else "unverified",
        "inputs_revision": inputs_revision, "tasks_revision": tasks_revision,
        "inputs_sha256": inputs, "tasks_sha256": tasks,
    }


def _completion_item(turn) -> dict | None:
    item = turn.opened.get("spec_workflow_scope", {}).get("verification_item")
    return item if item and item.get("completion_freshness") is True else None


def observe_spec_completion(turn, check: dict) -> dict | None:
    """Observe final input bytes once, before committing the reply."""
    if (item := _completion_item(turn)) is None:
        return None
    receipt = _check_receipt(turn, check)
    inputs = tasks = None
    root = Path(turn.workspace)
    progress = {}
    checklist = None
    if "task_completion" in item:
        checklist = observe_task_checklist(root, item)
        progress["task_completion"] = _task_completion(item["task_completion"], checklist)
    if check["status"] == "passed":
        tasks = (checklist and checklist["tasks_sha256"]) if progress else observe_verified_tasks(root, item)
        observed = receipt.get("spec_check_inputs", {})
        if observed.get("before") and observed.get("before") == observed.get("after"):
            inputs = observe_check_inputs(root, item["inputs"], f"{item['path']}/tasks.md")
    return {**_completion_fields(check, receipt, inputs, tasks), **progress}


def spec_completion_failed(report: dict | None) -> bool:
    if report is None:
        return False
    tasks = report.get("task_completion")
    return report["status"] != "verified" or bool(tasks and tasks["required"] and tasks["status"] != "complete")


def spec_completion_summary(report: dict | None) -> dict | None:
    """Project verdicts and counts for attached clients from a saved completion."""
    if not isinstance(report, dict):
        return None
    status = report.get("status")
    inputs, tasks = report.get("inputs_revision"), report.get("tasks_revision")
    revisions = ("matched", "changed", "unavailable")
    if (status not in ("verified", "unverified") or inputs not in (*revisions, "changed_during_check")
            or tasks not in revisions or (status == "verified" and inputs != "matched")
            or (status == "verified" and tasks != "matched")):
        return None
    summary = {"status": status, "inputs_revision": inputs, "tasks_revision": tasks}
    if (checklist := report.get("task_completion")) is not None:
        if (not isinstance(checklist, dict) or type(checklist.get("required")) is not bool
                or checklist.get("status") not in ("complete", "incomplete", "checklist_changed", "unavailable")):
            return None
        counts = checklist.get("observed")
        if counts is not None:
            if not isinstance(counts, dict):
                return None
            total, completed = counts.get("total"), counts.get("completed")
            if type(total) is not int or type(completed) is not int or not 0 <= completed <= total:
                return None
            counts = {"total": total, "completed": completed}
        summary["task_completion"] = {"status": checklist["status"], "required": checklist["required"], "observed": counts}
    return summary


def spec_completion_notices(report: dict, *, show_tasks: bool = True, show_verdict: bool = True):
    if show_verdict and report["status"] != "verified":
        inputs = report["inputs_revision"].replace("_", " ")
        tasks_revision = report["tasks_revision"].replace("_", " ")
        yield f"Spec completion unverified · inputs {inputs} · tasks.md {tasks_revision}."
    if (tasks := report.get("task_completion")) and (show_tasks or (tasks["required"] and tasks["status"] != "complete")):
        counts = tasks["observed"]
        progress = f"{counts['completed']}/{counts['total']} checked" if counts else "counts unavailable"
        yield f"Spec tasks · {progress} · {tasks['status'].replace('_', ' ')}."


def valid_spec_completion(turn, check: dict | None, saved: dict | None) -> bool:
    """Recompute the verdict from recorded evidence without reopening files."""
    if (item := _completion_item(turn)) is None:
        return saved is None
    if not isinstance(saved, dict) or check is None:
        return False
    inputs, tasks = saved.get("inputs_sha256"), saved.get("tasks_sha256")
    if check["status"] != "passed" and (inputs is not None or tasks is not None):
        return False
    expected = _completion_fields(check, _check_receipt(turn, check), inputs, tasks)
    if "task_completion" in item:
        completion = saved.get("task_completion")
        if (not isinstance(completion, dict) or type(completion.get("required")) is not bool
                or not _valid_checklist(checklist := completion.get("observed"))):
            return False
        if check["status"] == "passed" and tasks != (checklist and checklist["tasks_sha256"]):
            return False
        expected["task_completion"] = _task_completion(item["task_completion"], checklist)
    return all(digest is None or valid_task_digest(digest) for digest in (inputs, tasks)) and saved == expected


def attach_verifications(project: dict) -> None:
    """Project the last closed, recorded verifier for each exact item in the snapshot."""
    items = {row["path"]: row for row in project["items"]}
    if not items:
        return
    from wairu.sessions.coding_receipts import CodingReceipts

    journal = default_journal()
    workspace = project["root"]
    pending = []
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = db.execute("""
                WITH matching AS (
                    SELECT s.id, closing.seq, closing.rowid AS completion,
                           json_extract(opening.body,'$.spec_workflow_scope.verification_item.path') AS item
                    FROM streams s
                    JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
                    JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                    WHERE s.workspace=? AND s.category='coding' AND s.parent=''
                      AND json_extract(opening.body,'$.spec_workflow_scope.verification_item.framework')=?
                      AND json_extract(opening.body,'$.spec_workflow_scope.verification_item.path')
                          IN (SELECT value FROM json_each(?))
                )
                SELECT id, seq, item FROM (
                    SELECT *, row_number() OVER (PARTITION BY item ORDER BY completion DESC) AS rank FROM matching
                ) WHERE rank=1
            """, (workspace, project["framework"], json.dumps(list(items))))
            for row in rows:
                item = items[row["item"]]
                turn = CodingReceipts(journal, workspace, row["id"])
                try:
                    turn.load_in(db, through=row["seq"])
                    check, receipt = _verified_tasks(turn, item)
                    item["verification"] = check
                    scope = turn.opened["spec_workflow_scope"]["verification_item"].get("inputs")
                    if scope is not None:
                        pending.append((item, scope, receipt.get("spec_check_inputs", {})))
                except (ValueError, KeyError, TypeError, OSError):
                    item["verification"] = {"turn_id": turn.id, "status": "unavailable",
                                            "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))}
    except (FileNotFoundError, UninitializedJournal):
        return
    except (sqlite3.Error, OSError, ValueError):
        project.setdefault("issues", []).append({"code": "verification_unavailable",
                                                 "message": "Could not read the local verifier journal."})
    current = {}
    for item, scope, observed in pending:
        check = item["verification"]
        check["inputs_basis"] = "selected_files" if scope["paths"] else "git_working_files"
        observed_now = None
        before, after = observed.get("before"), observed.get("after")
        if before is not None and after is not None:
            if before == after:
                task_path = f"{item['path']}/tasks.md"
                cache_key = contract_digest({"scope": scope, "task_path": task_path})
                if cache_key not in current:
                    current[cache_key] = observe_check_inputs(Path(workspace), scope, task_path)
                observed_now = current[cache_key]
            check["inputs_sha256"] = after
        revision = _inputs_revision(observed, observed_now)
        check["inputs_revision"] = revision
        check["checked_tasks_unverified"] |= bool((item["tasks"] or {}).get("completed")) and revision != "matched"


def _verified_tasks(turn, item: dict) -> tuple[dict, dict]:
    check = turn.closed["required_check"]
    task_completion = (turn.closed.get("spec_verification") or {}).get("task_completion")
    observed = _check_receipt(turn, check)
    digest = observed.get("spec_tasks_sha256")
    task_path = f"{item['path']}/tasks.md"
    current = next((row["sha256"] for row in item["artifacts"] if row["path"] == task_path), None)
    revision = _revision(digest, current)
    return {
        **check, "turn_id": turn.id, "tasks_revision": revision,
        **({"tasks_sha256": digest} if digest is not None else {}),
        **({"task_completion": task_completion} if task_completion is not None else {}),
        "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))
        and (check["status"] != "passed" or revision != "matched"),
    }, observed
