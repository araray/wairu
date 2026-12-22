"""Preview and reverse one exact recorded local patch."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from uuid import UUID

from wairu.plugins.patch_files import inspect_patch_files
from wairu.sessions.batch_patch import PATCH_FILES, patch_file_states
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.file_publication import FilePublication
from wairu.sessions.journal import contract_digest
from wairu.sessions.mutation_preview import workspace_patch_diff
from wairu.sessions.patch_undo import PatchUndo, single_edit_undo_token
from wairu.sessions.turn_diff import recorded_file_edits

_HASH = re.compile(r"[0-9a-f]{64}")
_PATH_STATES = {
    "before": "can restore",
    "after": "already original",
    "diverged": "changed since the patch",
}


def parse_turn_undo(args: str) -> tuple[str, dict]:
    fields = shlex.split(args)
    all_edits = fields[1:2] == ["--all"]
    values = fields[2:] if all_edits else fields[1:]
    options = dict(zip(values[::2], values[1::2], strict=False))
    allowed = {"--apply"} if all_edits else {"--operation", "--apply"}
    if not fields or len(values) != 2 * len(options) or options.keys() - allowed:
        raise ValueError("Use /undo TURN [--all | --operation N] [--apply DIGEST]")
    try:
        turn_id = UUID(fields[0]).hex
        operation = int(options["--operation"]) if "--operation" in options else None
        if operation is not None and operation < 1:
            raise ValueError
    except ValueError:
        raise ValueError("Use a full turn ID and a positive operation number") from None
    expected = options.get("--apply")
    if expected is not None and not _HASH.fullmatch(expected):
        raise ValueError("Use the digest from the undo preview")
    return turn_id, {"operation": operation, "expected": expected, **({"all_edits": True} if all_edits else {})}


def darwin_patch_receipt(turn_id, entry):
    return {"turn": turn_id, "operation": entry["operation"], "effect": entry["effect_sequence"],
            "result": entry["result_sequence"], "tool": entry["tool"]}


def _bound_patch(journal, workspace, turn_id, operation, *, token=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        stream = db.execute("SELECT category, parent FROM streams WHERE workspace=? AND id=?",
                            (str(workspace), turn_id)).fetchone()
        if stream and stream["category"] in {INTERACTIVE_DARWIN_RECORDING, "darwin-headless"}:
            from wairu.sessions.darwin_edit_views import load_darwin_edit_history

            _, history = load_darwin_edit_history(db, journal, str(workspace), turn_id, stream)
            if token is not None:
                operation = next((index for index, proof in history.proofs.items() if proof["token"] == token), None)
                if operation is None:
                    raise ValueError("Settle the recorded Darwin edit before undoing its saved images")
            selected = len(history.rows) if operation is None else operation
            if not 1 <= selected <= len(history.rows):
                raise ValueError("No edit at that operation number")
            entry, _ = history.rows[selected - 1]
            if not (proof := history.proofs.get(selected)):
                raise ValueError("Select a settled local Darwin edit with confirmed effects and saved undo images")
            return proof, darwin_patch_receipt(turn_id, entry)
        turn = CodingReceipts(journal, str(workspace), turn_id)
        turn.load_in(db)
    edits = recorded_file_edits(turn)
    if token is not None:
        for index, (step, call) in enumerate(edits, 1):
            effect = turn.effects.get(turn.call_key(step, call["id"]), {})
            source = effect.get("proof") or {}
            recorded_token = (source.get("patch_files") or {}).get("token") or source.get("undo_token")
            if (recorded_token == token
                    or (source.get("publication") and single_edit_undo_token(turn.id, step, call["id"]) == token)):
                operation = index
                break
        else:
            raise ValueError("The recorded turn has no dispatch matching the saved undo images")
    selected = len(edits) if operation is None else operation
    if not 1 <= selected <= len(edits):
        raise ValueError("No edit at that operation number")
    step, call = edits[selected - 1]
    return recorded_native_patch(turn, step, call, selected, token=token)


def recorded_native_patch(turn, step, call, operation, *, token=None):
    """Bind saved file images to one already-loaded native edit and its settled result."""
    key = turn.call_key(step, call["id"])
    original = turn.effects.get(key, {}).get("proof") or {}
    proof = original.get("patch_files")
    if proof is None and "undo_token" not in original and not (token is not None and original.get("publication")):
        raise ValueError("Select a recorded local edit with saved undo images")
    if key not in turn.results:
        raise ValueError("Settle the interrupted patch before undoing it")
    saved = turn.results[key]
    result = saved["result"]
    payload = result.get("result")
    if proof is None:
        if (not saved["executed"] or not result.get("success") or not isinstance(payload, dict)
                or payload.get("path") != original["path"] or payload.get("revision") != original["after"]):
            raise ValueError("The single-file edit does not have a confirmed post-image")
        proof = {"token": original.get("undo_token", token), "files": [
            {field: original[field] for field in ("path", "before", "after")}
        ]}
    elif proof.get("publication"):
        states = patch_file_states(proof, payload) if saved["executed"] and result.get("success") else None
        if not states or "after" not in states:
            raise ValueError("The recorded patch has no confirmed file effects")
        proof = {**proof, "applied_paths": [file["path"] for file, state in zip(proof["files"], states, strict=True)
                                           if state == "after"]}
    return proof, {"turn": turn.id, "operation": operation, "effect": turn.effect_sequences[key],
                   "result": turn.result_sequences[key], "tool": call["name"]}


def verify_snapshot_publication(journal, workspace, token, target, before, after):
    if journal is None:
        raise ValueError("The snapshot's publication evidence is unavailable")
    with journal.transaction() as db:
        turn = FilePublication.owner(db, str(workspace), token)
    if turn is None:
        raise ValueError("The saved single-file write has no publication evidence")
    proof, source = _bound_patch(journal, workspace, turn, None, token=token)
    if (source["tool"] == PATCH_FILES or len(proof["files"]) != 1
            or proof["files"][0] != {"path": str(target), "before": before, "after": after}):
        raise ValueError("The snapshot differs from the confirmed single-file write")


def recorded_patch_inverse(store, workspace, token, resolve, *, grouped=False):
    """Bind retained images to the settled native effect before undo."""
    with store.journal.transaction() as db:
        turn = store.darwin_sources(db, store.workspace).get(token)
        if turn is None and not grouped:
            turn = FilePublication.owner(db, store.workspace, token)
        if turn is None and grouped:
            turn = store.coding_source(db, store.workspace, token)
        if turn is None and grouped:
            # Older grouped snapshots kept the effect token only in the dispatch receipt.
            candidates = db.execute("""SELECT s.id FROM streams AS s JOIN events AS e ON e.stream=s.id
                WHERE s.workspace=? AND s.category IN (?, ?) AND e.kind='darwin.checkpoint'
                AND json_extract(e.body, '$.darwin_effect.state')='started'
                AND json_extract(e.body, '$.darwin_effect.patch_files.token')=? LIMIT 2""",
                (store.workspace, INTERACTIVE_DARWIN_RECORDING, "darwin-headless", token)).fetchall()
            if len(candidates) > 1:
                raise ValueError("Several recorded Darwin dispatches claim the same undo images")
            if candidates:
                turn = candidates[0]["id"]
    if turn is None:
        return None
    proof, source = _bound_patch(store.journal, workspace, turn, None, token=token)
    plan, _ = _prepare(store, proof, source, resolve)
    return plan


def _prepare(store, proof, source, resolve):
    plan = store.inverse_plan(proof["token"], resolve, approved=proof["files"], applied_paths=proof.get("applied_paths"))
    if (store.writer_tool(proof["token"]) or PATCH_FILES) != source["tool"]:
        raise ValueError("The retained undo images belong to another tool")
    observed = inspect_patch_files([edit.receipt() for edit in plan], None, resolve)
    digest = contract_digest({"source": source, "files": observed})
    return plan, {
        **source, "digest": digest,
        "state": "conflict" if any(row["state"] == "diverged" for row in observed) else "ready",
        "files": [{"path": row["path"], "state": _PATH_STATES[row["state"]]} for row in observed],
    }


def undo_recorded_patch(
    journal, workspace: Path, turn_id: str, resolve=None, *, operation=None, expected=None, resolve_tool=None,
) -> dict:
    """Observe the exact inverse, or recheck and apply it under the patch writer lease."""
    proof, source = _bound_patch(journal, workspace, UUID(turn_id).hex, operation)
    if resolve_tool is not None:
        resolve = resolve_tool(source["tool"])
    if resolve is None:
        raise ValueError("The current session does not allow restoring the selected edit")
    store = PatchUndo(journal, workspace)
    if expected is None:
        plan, report = _prepare(store, proof, source, resolve)
    else:
        with store.claim():
            plan, report = _prepare(store, proof, source, resolve)
            if report["digest"] != expected:
                report["state"] = "changed"
            elif report["state"] == "ready":
                _, result = store.reverse(proof["token"], resolve, plan=plan)
                report["state"] = "applied" if result["status"] == "applied" else "stopped"
                report["files"] = [
                    {"path": row["path"], "state": _PATH_STATES[row["state"]]} for row in result["files"]
                ]
    if report["state"] != "applied":
        report["diff"] = workspace_patch_diff(plan, workspace)
    return report


def format_turn_undo(report: dict) -> str:
    messages = {
        "ready": "Exact post-images can be restored.",
        "conflict": "A patch target changed. Review the saved inverse before merging.",
        "changed": "The file observations changed since preview. Run the preview again.",
        "stopped": "Undo stopped before all paths were restored. Preview the current file states.",
        "applied": "Restored the selected patch." if report["tool"] == PATCH_FILES else "Restored the selected edit.",
    }
    lines = [f"Undo · turn {report['turn']} · operation {report['operation']}", messages[report["state"]]]
    lines.extend(f"{row['path']} · {row['state']}" for row in report["files"])
    if diff := report.get("diff"):
        lines.extend(("", "Reverse diff", diff.rstrip("\n")))
    if report["state"] == "ready":
        lines.append(f"/undo {report['turn']} --operation {report['operation']} --apply {report['digest']}")
    return "\n".join(lines)
