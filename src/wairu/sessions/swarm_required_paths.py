"""Pin required files and compare a Swarm writer's settled native edits."""

import json
import re
from itertools import chain
from pathlib import Path

from wairu.sessions.required_edits import (
    approved_native_images,
    inspect_native_edits,
    native_edit_images,
    net_native_edits,
    valid_edit_paths,
)
from wairu.sessions.signals import WORKER_ESCALATED, worker_can_continue_after_tool_limit, worker_escalation
from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE

MISSING_REQUIRED_PATH_EDITS = "The writer did not settle every required file edit"
ESCALATION_NEEDS_NEW_TURN = "Reply to the worker's escalation in a new user turn before continuing it."
HOSTED_REQUIRED_PATH_PROGRESS = 2


def worktree_required_path_options(options):
    selections = {}
    for option in options:
        assignment, separator, path = option.partition("=")
        if not separator or not assignment:
            raise ValueError("Use --require-edit-path ASSIGNMENT=PATH with a managed worktree ID.")
        selections.setdefault(assignment, []).append(path)
    return selections


def validate_required_worktree_paths(selections, grants):
    if not isinstance(selections, dict) or not selections or any(
        assignment not in grants or not valid_edit_paths(paths) for assignment, paths in selections.items()
    ):
        raise ValueError("Required file edits need a granted worktree and distinct literal worktree-relative paths.")


def require_owned_edit_paths(binding, paths):
    if any(not any(Path(path).is_relative_to(scope) for scope in binding["owned_paths"]) for path in paths):
        raise ValueError("Required file edits must belong to the selected writer's owned paths")


def worktree_paths_by_member(assignments, selections):
    return {str(position): selections[assignment] for position, assignment in enumerate(assignments, 1)
            if assignment in selections}


def validate_required_paths(selections, count):
    if not isinstance(selections, dict) or not selections or any(
        not isinstance(position, str) or not re.fullmatch(r"[1-9][0-9]{0,2}", position)
        or int(position) > count or not valid_edit_paths(paths)
        for position, paths in selections.items()
    ):
        raise ValueError("Required file edits need distinct literal paths for existing writer positions")
    return selections


def validate_required_path_grants(selections, bindings, required):
    for position, paths in validate_required_paths(selections, len(bindings)).items():
        binding = bindings[int(position) - 1]
        if int(position) not in required or not binding:
            raise ValueError("Required file edits must belong to the selected writer's owned paths")
        require_owned_edit_paths(binding, paths)


def admitted_required_paths(opened):
    if "operator_submission" in opened:
        return opened["operator_submission"].get("member_required_edit_paths", {})
    return opened.get("foreground_required_edit_paths", {})


def assigned_required_paths(opened, ordinal):
    return admitted_required_paths(opened).get(str(ordinal), [])


def retained_path_edits(opened, ordinal):
    return admitted_retained_path_edits(opened).get(str(ordinal), ())


def admitted_retained_path_edits(opened):
    finishing = opened.get("operator_submission", {}).get("partial_draft")
    if finishing is not None:
        return {"1": finishing["edits"]}
    return opened.get("foreground_retained_path_edits", {})


def missing_partial_paths(result) -> list[str]:
    report = result.get("required_edits") or {}
    missing = report.get("missing", [])
    if result.get("error") == MISSING_REQUIRED_PATH_EDITS:
        return missing
    if not missing or not (report.get("edits") or report.get("retained")):
        return []
    if result.get("error") == OUTPUT_LIMIT_NOTICE and result.get("output_truncated") is True:
        return missing
    if (result.get("error") == WORKER_ESCALATED and (reason := worker_escalation(result.get("summary")))
            and not worker_can_continue_after_tool_limit(reason)):
        return missing
    return []


def partial_writer_waits_for_owner(result) -> bool:
    return (result.get("error") == WORKER_ESCALATED and bool(missing_partial_paths(result))
            and bool(result.get("worktree_checkpoint") or result.get("incomplete_draft")))


def settled_partial_cutoff(result) -> bool:
    return (result.get("error") == OUTPUT_LIMIT_NOTICE and result.get("output_truncated") is True
            and bool(missing_partial_paths(result))
            and bool(result.get("worktree_checkpoint") or result.get("incomplete_draft")))


def partial_writer_edits(opened, ordinal, result, required_paths):
    """Keep exact verified deliveries when continuing a saved partial assignment."""
    original = assigned_required_paths(opened, ordinal)
    if not original or not missing_partial_paths(result):
        return None
    if not set(original) <= set(required_paths):
        raise ValueError("Keep the original required file grant to finish this partial Swarm draft.")
    validate_worker_path_edits(original, result, retained_path_edits(opened, ordinal))
    report = result["required_edits"]
    by_path = {edit["path"]: edit for edit in (*report["edits"], *report.get("retained", ()))}
    return [by_path[path] for path in original if path in by_path]


def validate_required_path_progress(opened):
    if "required_edit_path_progress" not in opened:
        return
    progress = opened["required_edit_path_progress"]
    if ((progress is not True and not (type(progress) is int and progress == HOSTED_REQUIRED_PATH_PROGRESS))
            or "required_edit_retry_turns" not in opened or not admitted_required_paths(opened)):
        raise ValueError("Required-path progress needs a supported policy, named edits and an admitted writer retry")


def worker_progress_paths(worker):
    checkout = worker.checkout if worker else None
    if checkout is not None and worker.required_edit_retry_turns and (
        checkout.required_edit_path_progress == HOSTED_REQUIRED_PATH_PROGRESS
        or (checkout.required_edit_path_progress is True and worker.engine is None)
    ):
        return checkout.outstanding_edit_paths
    return ()


def worker_turn_path_images(turn, root, paths):
    """Project exact named edits from one already loaded worker turn."""
    admitted = {Path(root) / path for path in paths}
    for image, sequence, size in native_edit_images(turn):
        if Path(image["path"]) in admitted:
            yield image, (turn.id, sequence), size


def reserved_edit_paths(worker):
    binding = worker.engine or {}
    if (worker.checkout is not None and binding.get("apply_edit_tool_reserve")
            and binding.get("reserve_until_required_paths_edited")):
        return worker.checkout.outstanding_edit_paths
    return ()


def pending_reserved_edit_paths(turn, *, before=None):
    paths = reserved_edit_paths(turn.worker)
    if not paths:
        return None
    current = native_edit_images(turn, through_step=None if before is None else before - 1)
    net = net_native_edits(turn.worker.checkout.root, paths, chain(turn.prior_required_edit_images, current))
    return [path for path in paths if path not in net]


def worker_net_path_edits_in(db, worker, paths, iterations, *, latest=None):
    def images():
        for iteration in range(iterations):
            if latest is not None and iteration == latest.iteration:
                turn = latest
            else:
                turn = worker.turn(iteration)
                if not turn._exists(db):
                    break
                turn.load_in(db)
            yield from worker_turn_path_images(turn, worker.checkout.root, paths)

    return net_native_edits(worker.checkout.root, paths, images())


def worker_path_edits(worker, paths, iterations):
    """Read settled edits in the original worker stream and check their live postimages."""
    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        net = worker_net_path_edits_in(db, worker, paths, iterations)
        carried = {edit["path"]: edit for edit in worker.checkout.retained_edits}
        for path, edit in carried.items():
            image, size = _edit_image_in(db, worker.workspace, worker.parent, worker.checkout.binding, edit)
            net[path] = (image, (edit["turn_id"], edit["result_sequence"]), size)
    edits, unconfirmed = [], []
    retained = []
    for (path, (_, (turn_id, sequence), _)), observation in zip(net.items(), inspect_native_edits(net), strict=True):
        if observation["state"] == "after":
            if path in carried:
                retained.append(carried[path])
            else:
                edits.append({"path": path, "turn_id": turn_id, "result_sequence": sequence})
        else:
            unconfirmed.append(path)
    delivered = {edit["path"] for edit in (*edits, *retained)}
    missing = [path for path in paths if path not in delivered]
    return {"status": "missing" if missing else "passed", "edits": edits, "missing": missing,
            **({"retained": retained} if retained else {}),
            **({"unconfirmed": [path for path in missing if path in unconfirmed]} if unconfirmed else {})}


def checked_worker_path_edits(worker, paths, iterations):
    checkout = worker.checkout
    manager = checkout.worktrees
    with manager.coordinator.claim(wait_seconds=10):
        checkpoint = manager.worker_checkpoint(checkout.binding)
        report = worker_path_edits(worker, paths, iterations)
        if manager.worker_checkpoint(checkout.binding) != checkpoint:
            raise ValueError("The worktree changed while confirming the required file edits")
    return checkpoint, report


def valid_path_edit_receipts(edits, paths):
    return isinstance(edits, list) and all(
        isinstance(edit, dict) and edit.keys() == {"path", "turn_id", "result_sequence"}
        and edit["path"] in paths and isinstance(edit["turn_id"], str)
        and re.fullmatch(r"[0-9a-f]{32}", edit["turn_id"])
        and type(edit["result_sequence"]) is int and edit["result_sequence"] >= 1 for edit in edits
    ) and len({edit["path"] for edit in edits}) == len(edits)


def validate_worker_path_edits(paths, result, admitted_retained=()):
    report = result.get("required_edits")
    missing_error = result.get("error") == MISSING_REQUIRED_PATH_EDITS
    if report is None and not (paths and result["ok"] or missing_error):
        return
    if not paths or not isinstance(report, dict) or report.keys() - {"unconfirmed", "retained"} != {"status", "edits", "missing"}:
        raise ValueError("The worker result lacks its admitted required file edits")
    edits, missing, unconfirmed = report["edits"], report["missing"], report.get("unconfirmed", [])
    retained = report.get("retained", [])
    if not valid_path_edit_receipts(edits, paths) or not valid_path_edit_receipts(retained, paths):
        raise ValueError("Invalid native edit receipt in the required file results")
    held = {edit["path"] for edit in admitted_retained}
    delivered = {edit["path"] for edit in (*edits, *retained)}
    if (any(edit["path"] in held for edit in edits)
            or retained != [edit for edit in admitted_retained if edit["path"] in delivered]
            or missing != [path for path in paths if path not in delivered]
            or not isinstance(unconfirmed, list) or unconfirmed != [path for path in missing if path in unconfirmed]
            or report["status"] != ("missing" if missing else "passed") or (missing and result["ok"])
            or (missing_error and not missing)):
        raise ValueError("The required file edit report differs from the admitted worker result")


def verify_worker_path_receipts(db, receipt, ordinal, binding, result):
    report = result.get("required_edits", {})
    if edits := report.get("edits"):
        start = db.execute("SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
                           (receipt.id, f"{receipt.generation}:start-{ordinal}")).fetchone()
        origin = json.loads(start["body"]).get("stream_origin") if start else None
        for edit in edits:
            _edit_image_in(db, receipt.workspace, receipt.parent, binding, edit, (receipt.id, ordinal, origin))
    for edit in report.get("retained", ()):
        _edit_image_in(db, receipt.workspace, receipt.parent, binding, edit)


def _edit_image_in(db, workspace, parent, binding, edit, worker=None):
    row = db.execute("""SELECT e.body, json_extract(opening.body,'$.worker.batch') AS batch,
            json_extract(opening.body,'$.worker.member') AS member, json_extract(opening.body,'$.worker.origin') AS origin
            FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
            JOIN events e ON e.stream=s.id AND e.seq=? AND e.kind='tool.result'
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
            AND json_extract(opening.body,'$.worker.worktree.assignment')=?""",
        (edit["result_sequence"], edit["turn_id"], workspace, parent, binding["assignment"])).fetchone()
    if row is None or (worker is not None and worker != (row["batch"], row["member"], row["origin"])):
        raise ValueError("The required file edit receipt is outside the admitted worker")
    tool = json.loads(row["body"])
    key = f"{tool['step']}/{tool['result']['call_id']}"
    evidence = {saved["kind"]: json.loads(saved["body"]) for saved in db.execute(
        "SELECT kind,body FROM events WHERE stream=? AND seq<? AND command IN (?,?)",
        (edit["turn_id"], edit["result_sequence"], f"approval.decided/{key}", f"effect.started/{key}"),
    )}
    path = Path(binding["path"]) / edit["path"]
    for image, size in approved_native_images(tool, evidence.get("approval.decided"), evidence.get("effect.started")):
        if Path(image["path"]) == path and image["before"] != image["after"]:
            return image, size
    raise ValueError("The required file edit receipt does not prove the claimed write")
