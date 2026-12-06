"""Bind a recorded workflow check to its task artifact and project item."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.specflow import FRAMEWORKS, SpecProject, SpecSettings

_SHA256 = re.compile(r"[0-9a-f]{64}")


def valid_verification_item(item: object) -> bool:
    if (not isinstance(item, dict) or item.keys() != {"framework", "path", "max_task_bytes"}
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


def observe_verified_tasks(root: Path, item: dict) -> str | None:
    """Read the exact task bytes visible at native shell completion."""
    settings = SpecSettings(max_file_bytes=item["max_task_bytes"])
    project = SpecProject(item["framework"], root, settings)
    try:
        data = project.read(Path(item["path"]) / "tasks.md")
    except (OSError, ValueError, OverflowError):
        return None
    return hashlib.sha256(data).hexdigest() if data is not None else None


def attach_verifications(project: dict) -> None:
    """Project the last closed, recorded verifier for each exact item in the snapshot."""
    items = {row["path"]: row for row in project["items"]}
    if not items:
        return
    from wairu.sessions.coding_receipts import CodingReceipts

    journal = default_journal()
    workspace = project["root"]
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
                    item["verification"] = _verified_tasks(turn, item)
                except (ValueError, KeyError, TypeError, OSError):
                    item["verification"] = {"turn_id": turn.id, "status": "unavailable",
                                            "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))}
    except (FileNotFoundError, UninitializedJournal):
        return
    except (sqlite3.Error, OSError, ValueError):
        project.setdefault("issues", []).append({"code": "verification_unavailable",
                                                 "message": "Could not read the local verifier journal."})


def _verified_tasks(turn, item: dict) -> dict:
    check = turn.closed["required_check"]
    receipt = check.get("result_sequence")
    digest = next((turn.results[key].get("spec_tasks_sha256")
                   for key, seq in turn.result_sequences.items() if receipt == seq), None)
    task_path = f"{item['path']}/tasks.md"
    current = next((row["sha256"] for row in item["artifacts"] if row["path"] == task_path), None)
    revision = "unavailable"
    if digest is not None and current is not None:
        revision = "matched" if digest == current else "changed"
    return {
        **check, "turn_id": turn.id, "tasks_revision": revision,
        **({"tasks_sha256": digest} if digest is not None else {}),
        "checked_tasks_unverified": bool((item["tasks"] or {}).get("completed"))
        and (check["status"] != "passed" or revision != "matched"),
    }
