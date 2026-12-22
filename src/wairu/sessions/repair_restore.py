"""Restore a repair's tracked files to the stronger exact verifier reference."""

from functools import partial
from pathlib import Path
from threading import Event
from uuid import UUID

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_repair import (
    _closed_failure,
    _same_contract,
    _task_ancestry,
    valid_repair_source,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.patch_undo import PatchUndo
from wairu.sessions.repair_progress import REPAIR_PROGRESS_VERSION
from wairu.sessions.required_edits import native_edit_images, valid_edit_paths
from wairu.sessions.restore_images import (
    compose_inverse,
    recorded_installation,
    restoration_state,
    restore_diff,
)
from wairu.sessions.turn_diff import recorded_file_edits
from wairu.sessions.turn_undo import recorded_native_patch


def _recorded_restoration(journal, workspace, turn_id):
    """Select settled edit effects after the exact earlier check, in lineage order."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn = CodingReceipts(journal, str(workspace), UUID(turn_id).hex)
        turn.load_in(db)
        source, _, envelope, _ = _closed_failure(db, turn)
        _, _, _, reference = _task_ancestry(
            db, turn.workspace, source, turn.opened, envelope, progress_version=REPAIR_PROGRESS_VERSION,
        )
        if reference is None or (reference["turn_id"], reference["result_at"]) == (
            source["turn_id"], source["check_result_at"],
        ):
            raise ValueError("The repair has no stronger recorded verifier to restore.")
        batches = []
        while True:
            floor = reference["result_at"] if turn.id == reference["turn_id"] else 0
            verified = {sequence for image, sequence, _ in native_edit_images(turn)
                        if sequence > floor and image["before"] != image["after"]}
            edits = []
            for operation, (step, call) in enumerate(recorded_file_edits(turn), 1):
                key = turn.call_key(step, call["id"])
                if turn.result_sequences.get(key) in verified:
                    edits.append(recorded_native_patch(turn, step, call, operation))
            batches.append(edits)
            if floor:
                break
            link = turn.opened.get("headless_repair_source")
            if not valid_repair_source(link):
                raise ValueError("The stronger verifier is outside the repair ancestry.")
            ancestor = CodingReceipts(journal, str(workspace), link["turn_id"])
            ancestor.load_in(db)
            source_link, _, _, authority = _closed_failure(db, ancestor)
            if source_link != link or not _same_contract(turn.opened, ancestor.opened, ancestor.closed, authority):
                raise ValueError("The verifier or route changed in the repair ancestry.")
            turn = ancestor
    return source, reference, [item for batch in reversed(batches) for item in batch]


def _workspace_target(path, *, workspace, allowed_dirs, write=False):
    target = Path(path)
    if (not target.is_relative_to(workspace)
            or not valid_edit_paths([target.relative_to(workspace).as_posix()])
            or resolve_workspace_path(path, [str(workspace)]) != target
            or resolve_workspace_path(path, allowed_dirs) != target):
        raise ValueError("A tracked restore path is outside the active workspace file scope.")
    return target


def restore_repair_files(journal, workspace, turn_id, *, allowed_dirs=(), expected=None):
    """Preview a guarded restoration or apply its exact approval digest."""
    workspace = Path(workspace).resolve()
    source, reference, edits = _recorded_restoration(journal, workspace, turn_id)
    store = PatchUndo(journal, workspace)
    resolve = partial(_workspace_target, workspace=workspace, allowed_dirs=allowed_dirs)
    binding = {"restore_repair_files": 1, "workspace": str(workspace), "source": source, "reference": reference}
    token = contract_digest(binding)[:32]
    already_started = store.contains(token)
    plan = recorded_installation(store, token, resolve) if already_started else compose_inverse(store, edits, resolve)
    if not plan:
        raise ValueError("There are no tracked file changes after the stronger verifier.")
    manifest = [edit.receipt() for edit in plan]
    digest = contract_digest({**binding, "files": manifest})
    state, observed = restoration_state(manifest, resolve, started=already_started)
    report = {
        "source": source, "reference": reference, "digest": digest, "state": state,
        "edits": [receipt for _, receipt in edits],
        "files": [{"path": str(Path(row["path"]).relative_to(workspace)), "state": row["state"]} for row in observed],
    }
    if expected is None:
        report["diff"] = restore_diff(plan, workspace)
    elif expected != digest:
        raise ValueError("The restoration approval differs from the current plan. Preview the restoration again.")
    elif state in ("ready", "resume"):
        result = store.apply(plan, token, resolve, Event(), resume=True)
        report["state"] = result["status"]
        report["files"] = [{"path": str(Path(row["path"]).relative_to(workspace)), "state": row["state"]}
                           for row in result["files"]]
        if result["status"] != "applied":
            report["error"] = "The restoration stopped during publication. Check the recorded file states."
    return report


def format_repair_restore(report):
    reference = report["reference"]
    lines = [f"Repair file restoration · {report['state']}",
             f"Reference turn {reference['turn_id']} · verifier receipt {reference['result_at']} · "
             f"{reference['passed']} passed, {reference['failed']} failed"]
    labels = {"before": "current repair image", "after": "reference image", "diverged": "changed outside the plan"}
    lines.extend(f"{file['path']} · {labels[file['state']]}" for file in report["files"])
    if diff := report.get("diff"):
        lines.extend(("", diff.rstrip()))
    if "diff" in report and report["state"] in ("ready", "resume"):
        lines.append(f"wairu turn restore-repair {report['source']['turn_id']} --apply {report['digest']}")
    return "\n".join(lines)
