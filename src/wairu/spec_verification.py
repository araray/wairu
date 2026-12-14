"""Bind a recorded workflow check to its task artifact and project item."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.spec_check_inputs import observe_check_inputs, valid_check_path, valid_input_scope
from wairu.specflow import FRAMEWORKS, SpecProject, SpecSettings, task_entries

_SHA256 = re.compile(r"[0-9a-f]{64}")


def valid_verification_item(item: object) -> bool:
    if (not isinstance(item, dict)
            or item.keys() - {"inputs", "completion_freshness", "task_completion", "tracking", "planning_paths"}
            != {"framework", "path", "max_task_bytes"}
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
    if "tracking" in item:
        from wairu.spec_openspec_schema import valid_tracking

        planning = item.get("planning_paths")
        if (item["framework"] != "openspec" or not valid_tracking(item["tracking"], item["path"])
                or not isinstance(planning, list) or not all(valid_check_path(name) for name in planning)
                or len(planning) != len(set(planning))
                or (item["tracking"]["pattern"] is None and "task_completion" in item)):
            return False
    elif "planning_paths" in item:
        return False
    return item["framework"] != "openspec" or (
        len(path.parts) == 3 and path.parts[:2] == ("openspec", "changes") and path.name != "archive"
    )


def valid_task_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def supervised_spec_item(opening: dict, call: dict) -> dict | None:
    from wairu.sessions.required_check import matches_verifier_call

    item = opening.get("spec_workflow_scope", {}).get("verification_item", {})
    if "inputs" in item and matches_verifier_call(call, opening.get("required_check"), opening=opening):
        return item
    return None


def valid_spec_input_observations(inputs: object) -> bool:
    return (
        isinstance(inputs, dict) and inputs.keys() == {"before", "after"}
        and all(value is None or valid_task_digest(value) for value in inputs.values())
    )


def valid_supervised_spec_observations(observed: object, item_sha256: str) -> bool:
    return (
        isinstance(observed, dict) and observed.keys() == {"item_sha256", "inputs", "tasks_sha256"}
        and observed["item_sha256"] == item_sha256 and valid_spec_input_observations(observed["inputs"])
        and (observed["tasks_sha256"] is None or valid_task_digest(observed["tasks_sha256"]))
    )


def task_file_paths(item: dict) -> tuple[str, ...]:
    if "tracking" in item:
        return tuple(item["tracking"]["paths"])
    return (f"{item['path']}/tasks.md",)


def verification_inputs(item: dict) -> tuple[str, ...]:
    return (*task_file_paths(item), *item.get("planning_paths", ()))


def _task_documents(root: Path, item: dict) -> dict[str, bytes] | None:
    tracking = item.get("tracking")
    settings = SpecSettings(max_file_bytes=item["max_task_bytes"],
                            max_items=tracking["entry_limit"] if tracking else SpecSettings.max_items)
    project = SpecProject(item["framework"], root, settings)
    try:
        paths = task_file_paths(item)
        if tracking and tracking["pattern"] is not None:
            from wairu.spec_openspec_schema import output_paths

            candidates = output_paths(project, Path(item["path"]), tracking["pattern"])
            if tuple(sorted(path.as_posix() for path in candidates)) != paths:
                return None
        documents = {}
        for path in paths:
            if (data := project.read(Path(path))) is None:
                return None
            documents[path] = data
        return documents
    except (OSError, ValueError, OverflowError):
        return None


def task_revision(item: dict, files: dict[str, str]) -> str | None:
    paths = task_file_paths(item)
    if not paths or any(not valid_task_digest(files.get(path)) for path in paths):
        return None
    return (contract_digest({"trackers": {path: files[path] for path in paths}}) if "tracking" in item else files[paths[0]])


def observe_verified_tasks(root: Path, item: dict) -> str | None:
    """Read the exact task bytes visible at native shell completion."""
    documents = _task_documents(root, item) or {}
    return task_revision(item, {path: hashlib.sha256(data).hexdigest() for path, data in documents.items()})


def observe_task_checklist(root: Path, item: dict) -> dict | None:
    """Observe membership and marks from a single bounded task file read."""
    if not (documents := _task_documents(root, item)):
        return None
    try:
        entries = [(path, checked, label) for path, data in documents.items()
                   for _, checked, label in task_entries(data.decode("utf-8"))]
    except UnicodeDecodeError:
        return None
    labels = (sorted((path, label) for path, _, label in entries) if "tracking" in item
              else sorted(label for _, _, label in entries))
    return {
        "tasks_sha256": task_revision(item, {path: hashlib.sha256(data).hexdigest() for path, data in documents.items()}),
        "checklist_sha256": contract_digest({"labels": labels}),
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


def _completion_fields(item: dict, check: dict, receipt: dict, inputs: str | None, tasks: str | None) -> dict:
    inputs_revision = _inputs_revision(receipt.get("spec_check_inputs", {}), inputs)
    paths = task_file_paths(item)
    tasks_revision = _revision(receipt.get("spec_tasks_sha256"), tasks) if paths else "not_tracked"
    verified = check["status"] == "passed" and inputs_revision == "matched" and tasks_revision in {"matched", "not_tracked"}
    return {
        "status": "verified" if verified else "unverified",
        "inputs_revision": inputs_revision, "tasks_revision": tasks_revision,
        "inputs_sha256": inputs, "tasks_sha256": tasks,
        **({"task_paths": list(paths)} if "tracking" in item else {}),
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
            inputs = observe_check_inputs(root, item["inputs"], verification_inputs(item))
    return {**_completion_fields(item, check, receipt, inputs, tasks), **progress}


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
    paths = report.get("task_paths")
    if ("task_paths" in report and (not isinstance(paths, list) or not all(valid_check_path(path) for path in paths)
                                    or (tasks == "not_tracked") != (not paths))):
        return None
    if (status not in ("verified", "unverified") or inputs not in (*revisions, "changed_during_check")
            or (tasks not in revisions and not (tasks == "not_tracked" and paths == []))
            or (status == "verified" and (inputs != "matched" or tasks not in {"matched", "not_tracked"}))):
        return None
    summary = {"status": status, "inputs_revision": inputs, "tasks_revision": tasks,
               **({"task_paths": paths} if paths is not None else {})}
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
        tracker = "tracking files" if "task_paths" in report or "tracking_file_count" in report else "tasks.md"
        yield f"Spec completion unverified · inputs {inputs} · {tracker} {tasks_revision}."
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
    if not task_file_paths(item) and tasks is not None:
        return False
    expected = _completion_fields(item, check, _check_receipt(turn, check), inputs, tasks)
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
                    SELECT s.id, s.parent, closing.seq, closing.rowid AS completion,
                           json_extract(opening.body,'$.spec_workflow_scope.verification_item.path') AS item
                    FROM streams s
                    JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
                    JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                    WHERE s.workspace=? AND s.category='coding'
                      AND json_extract(opening.body,'$.spec_workflow_scope.verification_item.framework')=?
                      AND json_extract(opening.body,'$.spec_workflow_scope.verification_item.path')
                          IN (SELECT value FROM json_each(?))
                )
                SELECT id, parent, seq, item FROM (
                    SELECT *, row_number() OVER (PARTITION BY item ORDER BY completion DESC) AS rank FROM matching
                ) WHERE rank=1
            """, (workspace, project["framework"], json.dumps(list(items))))
            for row in rows:
                item = items[row["item"]]
                turn = CodingReceipts(journal, workspace, row["id"], parent=row["parent"])
                try:
                    turn.load_in(db, through=row["seq"])
                    check, receipt = _verified_tasks(turn, item)
                    item["verification"] = check
                    spec = turn.opened["spec_workflow_scope"]["verification_item"]
                    if "inputs" in spec:
                        pending.append((item, spec, receipt.get("spec_check_inputs", {})))
                except (ValueError, KeyError, TypeError, OSError):
                    item["verification"] = {"turn_id": turn.id, "status": "unavailable",
                                            "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))}
    except (FileNotFoundError, UninitializedJournal):
        return
    except (sqlite3.Error, OSError, ValueError):
        project.setdefault("issues", []).append({"code": "verification_unavailable",
                                                 "message": "Could not read the local verifier journal."})
    current = {}
    for item, spec, observed in pending:
        scope = spec["inputs"]
        check = item["verification"]
        check["inputs_basis"] = "selected_files" if scope["paths"] else "git_working_files"
        observed_now = None
        before, after = observed.get("before"), observed.get("after")
        if before is not None and after is not None:
            if before == after:
                paths = verification_inputs(spec)
                cache_key = contract_digest({"scope": scope, "required_paths": paths})
                if cache_key not in current:
                    current[cache_key] = observe_check_inputs(Path(workspace), scope, paths)
                observed_now = current[cache_key]
            check["inputs_sha256"] = after
        revision = _inputs_revision(observed, observed_now)
        check["inputs_revision"] = revision
        check["checked_tasks_unverified"] |= bool((item["tasks"] or {}).get("completed")) and revision != "matched"


def _verified_tasks(turn, item: dict) -> tuple[dict, dict]:
    check = turn.closed["required_check"]
    spec = turn.opened["spec_workflow_scope"]["verification_item"]
    task_completion = (turn.closed.get("spec_verification") or {}).get("task_completion")
    observed = _check_receipt(turn, check)
    digest = observed.get("spec_tasks_sha256")
    paths = task_file_paths(spec)
    current = task_revision(spec, {row["path"]: row["sha256"] for row in item["artifacts"]})
    tracking = spec.get("tracking")
    if tracking is None:
        revision = "changed" if item.get("artifact_graph") else _revision(digest, current)
    else:
        live = (item.get("artifact_graph") or {}).get("apply", {})
        if "tracks" not in live or live["tracks"] != tracking["pattern"] or sorted(
            row["path"] for row in live["tracking_files"]
        ) != list(paths):
            revision = "changed"
        else:
            revision = _revision(digest, current) if paths else "not_tracked"
    return {
        **check, "turn_id": turn.id, "tasks_revision": revision,
        **({"task_paths": list(paths)} if tracking is not None else {}),
        **({"tasks_sha256": digest} if digest is not None else {}),
        **({"task_completion": task_completion} if task_completion is not None else {}),
        "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))
        and (check["status"] != "passed" or revision != "matched"),
    }, observed
