"""Undo a settled turn's confirmed file edits under one reviewed plan."""

from pathlib import Path
from threading import Event

from wairu.sessions.batch_patch import PATCH_FILES, patch_file_states
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.darwin_edit_views import load_darwin_edit_history
from wairu.sessions.journal import contract_digest
from wairu.sessions.patch_undo import PatchUndo
from wairu.sessions.restore_images import (
    compose_inverse,
    recorded_installation,
    restoration_state,
    restore_diff,
)
from wairu.sessions.turn_diff import recorded_file_edits
from wairu.sessions.turn_undo import darwin_patch_receipt, recorded_native_patch


def _settled_patches(journal, workspace, turn_id):
    with journal.transaction() as db:
        db.execute("BEGIN")
        stream = db.execute("SELECT category,parent FROM streams WHERE workspace=? AND id=?",
                            (str(workspace), turn_id)).fetchone()
        if stream is None:
            raise ValueError("No recorded turn in this workspace")
        if stream["category"] in {INTERACTIVE_DARWIN_RECORDING, "darwin-headless"}:
            recording, history = load_darwin_edit_history(
                db, journal, str(workspace), turn_id, stream, include_unretained_proofs=True,
            )
            if recording.completed is None:
                raise ValueError("Settle the original turn before reviewing its file restoration")
            edits = []
            for row, _ in history.rows:
                if row["effect_sequence"] is None:
                    continue
                if (not (proof := history.proofs.get(row["operation"]))
                        or any(file["state"] == "diverged" for file in row["files"])):
                    raise ValueError(f"Operation {row['operation']} has no confirmed local file images")
                edits.append((proof, darwin_patch_receipt(turn_id, row)))
            return edits
        turn = CodingReceipts(journal, str(workspace), turn_id)
        turn.load_in(db)
    if turn.closed is None:
        raise ValueError("Settle the original turn before reviewing its file restoration")
    edits = []
    for index, (step, call) in enumerate(recorded_file_edits(turn), 1):
        key = turn.call_key(step, call["id"])
        saved = turn.results.get(key, {})
        if key not in turn.effects and not saved.get("executed"):
            continue
        proof, receipt = recorded_native_patch(turn, step, call, index)
        if call["name"] == PATCH_FILES:
            states = patch_file_states(proof, saved["result"].get("result"))
            if not states or "diverged" in states or "after" not in states:
                raise ValueError(f"Operation {index} has no complete local file observation")
            applied = [file["path"] for file, state in zip(proof["files"], states, strict=True) if state == "after"]
            proof = {**proof, "applied_paths": applied}
        edits.append((proof, receipt))
    return edits


def _scoped_resolver(workspace, edits, resolve_tool):
    by_path, resolvers = {}, {}
    for proof, source in edits:
        tool = source["tool"]
        if tool not in resolvers:
            resolvers[tool] = resolve_tool(tool)
        for file in proof["files"]:
            by_path.setdefault(file["path"], set()).add(tool)
            if destination := file.get("move_to"):
                by_path.setdefault(destination, set()).add(tool)

    def resolve(path, *, write):
        path = Path(path)
        tools = by_path.get(str(path), ())
        if (not tools or not path.is_relative_to(workspace) or path.resolve() != path
                or any(not resolvers[tool] or resolvers[tool](str(path), write=write) != path for tool in tools)):
            raise ValueError("The current workspace grant does not allow restoring every selected path")
        return path

    return resolve


def undo_settled_turn(journal, workspace, turn_id, *, expected, resolve_tool):
    edits = sorted(_settled_patches(journal, workspace, turn_id), key=lambda pair: pair[1]["effect"])
    if not edits:
        raise ValueError("The turn has no confirmed local file edits to restore")
    resolve = _scoped_resolver(workspace, edits, resolve_tool)
    store = PatchUndo(journal, workspace)
    source = {"settled_turn_undo": 1, "turn": turn_id, "workspace": str(workspace), "edits": edits}
    token = contract_digest(source)[:32]
    started = store.contains(token)
    plan = recorded_installation(store, token, resolve) if started else compose_inverse(store, edits, resolve)
    if not plan:
        raise ValueError("The selected edits have no net file changes")
    manifest = [edit.receipt() for edit in plan]
    digest = contract_digest({**source, "files": manifest})
    state, observed = restoration_state(manifest, resolve, started=started)
    if expected is not None and expected != digest:
        raise ValueError("The restoration approval differs from the current plan. Preview the turn again.")
    if expected is not None and state in {"ready", "resume"}:
        outcome = store.apply(plan, token, resolve, Event(), resume=True)
        state, observed = outcome["status"], outcome["files"]
    return {"turn": turn_id, "state": state, "digest": digest, "operations": len(edits),
            "files": [{"path": Path(row["path"]).relative_to(workspace).as_posix(), "state": row["state"]}
                      for row in observed],
            **({"diff": restore_diff(plan, workspace)} if expected is None else {})}


def format_settled_turn_undo(report):
    messages = {
        "ready": "Review the inverse of the recorded file edits.",
        "resume": "Review the remaining paths from the interrupted restoration.",
        "conflict": "A target changed since the recorded edits. No files were changed.",
        "stopped": "Restoration stopped. Review the current file states before retrying.",
        "applied": "Restored the recorded file edits.",
    }
    labels = {"before": "recorded post-image", "after": "original image", "diverged": "changed since the edit"}
    lines = [f"Undo file edits · turn {report['turn']} · {report['operations']} operations", messages[report["state"]]]
    lines.extend(f"{row['path']} · {labels[row['state']]}" for row in report["files"])
    if diff := report.get("diff"):
        lines.extend(("", "Reverse diff", diff.rstrip()))
    if "diff" in report and report["state"] in {"ready", "resume"}:
        lines.append(f"/undo {report['turn']} --all --apply {report['digest']}")
    return "\n".join(lines)
