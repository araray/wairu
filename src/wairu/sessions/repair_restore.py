"""Restore a repair's tracked files to the stronger exact verifier reference."""

from functools import partial
from pathlib import Path
from threading import Event
from uuid import UUID

from wairu.plugins.patch_files import MAX_BYTES, MAX_FILES, PreparedFile, inspect_patch_files
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_repair import _closed_failure, _same_contract, _task_ancestry, valid_repair_source
from wairu.sessions.journal import contract_digest
from wairu.sessions.mutation_preview import workspace_patch_diff
from wairu.sessions.patch_undo import PatchUndo
from wairu.sessions.repair_progress import REPAIR_PROGRESS_VERSION
from wairu.sessions.required_edits import native_edit_images, valid_edit_paths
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


def _compose_inverse(store, edits, resolve):
    """Join exact preimages across adjacent writes and collapse them to one inverse per path."""
    net = {}
    for proof, source in edits:
        try:
            inverse = store.inverse_plan(proof["token"], resolve, approved=proof["files"],
                                         applied_paths=proof.get("applied_paths"))
        except ValueError as exc:
            raise ValueError(f"Restore images are unavailable for turn {source['turn']} "
                             f"operation {source['operation']}. {exc}") from exc
        for edit in inverse:
            earlier = net.get(edit.path)
            restored_mode = edit.post_mode if edit.after is not None else None
            if earlier and (edit.after, restored_mode) != (earlier.before, earlier.mode):
                raise ValueError("An intervening write breaks the recorded file history. "
                                 "Inspect the affected edit receipts before restoring.")
            original, mode = (earlier.after, earlier.post_mode) if earlier else (edit.after, restored_mode)
            net[edit.path] = PreparedFile(edit.path, edit.before, original, edit.mode,
                                          installed_mode=mode if mode != edit.mode and original is not None else None)
    plan = tuple(sorted(
        (edit for edit in net.values() if (edit.before, edit.mode) != (edit.after, edit.post_mode)),
        key=lambda edit: (edit.after is None, edit.path),
    ))
    if not plan:
        raise ValueError("There are no tracked file changes after the stronger verifier.")
    if (len(plan) > MAX_FILES or any(max(len(edit.before or b""), len(edit.after or b"")) > MAX_BYTES for edit in plan)
            or sum(len(edit.before or b"") + len(edit.after or b"") for edit in plan) > MAX_BYTES):
        raise ValueError("The tracked changes exceed the local patch limits.")
    return plan


def _recorded_installation(store, token, resolve):
    # The staged restoration already saved both endpoints. Reusing it also
    # lets a restart finish after an older source snapshot was pruned.
    inverse = store.inverse_plan(token, resolve)
    return tuple(
        PreparedFile(edit.path, edit.after, edit.before, edit.post_mode if edit.after is not None else None,
                     installed_mode=edit.mode if edit.before is not None and edit.mode != edit.post_mode else None)
        for edit in inverse
    )


def _restore_diff(plan, workspace):
    from llmcore.bridge.redact import redact
    from wairu.sessions.session_redaction import redact_known_secrets

    parts = []
    for edit in plan:
        name = edit.path.relative_to(workspace).as_posix()
        if edit.before != edit.after:
            try:
                parts.append(workspace_patch_diff((edit,), workspace))
            except UnicodeDecodeError:
                parts.append(f"{name} · restore a recorded binary image")
        if edit.before is not None and edit.after is not None and edit.mode != edit.post_mode:
            parts.append(f"{name} · mode {edit.mode:04o} → {edit.post_mode:04o}")
    return redact_known_secrets(redact("\n".join(parts)))


def restore_repair_files(journal, workspace, turn_id, *, allowed_dirs=(), expected=None):
    """Preview a guarded restoration or apply its exact approval digest."""
    workspace = Path(workspace).resolve()
    source, reference, edits = _recorded_restoration(journal, workspace, turn_id)
    store = PatchUndo(journal, workspace)
    resolve = partial(_workspace_target, workspace=workspace, allowed_dirs=allowed_dirs)
    binding = {"restore_repair_files": 1, "workspace": str(workspace), "source": source, "reference": reference}
    token = contract_digest(binding)[:32]
    already_started = store.contains(token)
    plan = _recorded_installation(store, token, resolve) if already_started else _compose_inverse(store, edits, resolve)
    manifest = [edit.receipt() for edit in plan]
    digest = contract_digest({**binding, "files": manifest})
    observed = inspect_patch_files(manifest, None, resolve)
    states = {row["state"] for row in observed}
    state = ("conflict" if "diverged" in states or ("after" in states and not already_started)
             else "applied" if states == {"after"}
             else "resume" if already_started else "ready")
    report = {
        "source": source, "reference": reference, "digest": digest, "state": state,
        "edits": [receipt for _, receipt in edits],
        "files": [{"path": str(Path(row["path"]).relative_to(workspace)), "state": row["state"]} for row in observed],
    }
    if expected is None:
        report["diff"] = _restore_diff(plan, workspace)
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
