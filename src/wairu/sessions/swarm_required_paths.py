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

MISSING_REQUIRED_PATH_EDITS = "The writer did not settle every required file edit"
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
        return checkout.required_edit_paths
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
        return worker.checkout.required_edit_paths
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
    edits, unconfirmed = [], []
    for (path, (_, (turn_id, sequence), _)), observation in zip(net.items(), inspect_native_edits(net), strict=True):
        if observation["state"] == "after":
            edits.append({"path": path, "turn_id": turn_id, "result_sequence": sequence})
        else:
            unconfirmed.append(path)
    delivered = {edit["path"] for edit in edits}
    missing = [path for path in paths if path not in delivered]
    return {"status": "missing" if missing else "passed", "edits": edits, "missing": missing,
            **({"unconfirmed": unconfirmed} if unconfirmed else {})}


def checked_worker_path_edits(worker, paths, iterations):
    checkout = worker.checkout
    manager = checkout.worktrees
    with manager.coordinator.claim(wait_seconds=10):
        checkpoint = manager.worker_checkpoint(checkout.binding)
        report = worker_path_edits(worker, paths, iterations)
        if manager.worker_checkpoint(checkout.binding) != checkpoint:
            raise ValueError("The worktree changed while confirming the required file edits")
    return checkpoint, report


def validate_worker_path_edits(paths, result):
    report = result.get("required_edits")
    missing_error = result.get("error") == MISSING_REQUIRED_PATH_EDITS
    if report is None and not (paths and result["ok"] or missing_error):
        return
    if not paths or not isinstance(report, dict) or report.keys() - {"unconfirmed"} != {"status", "edits", "missing"}:
        raise ValueError("The worker result lacks its admitted required file edits")
    edits, missing, unconfirmed = report["edits"], report["missing"], report.get("unconfirmed", [])
    if not isinstance(edits, list) or any(
        not isinstance(edit, dict) or edit.keys() != {"path", "turn_id", "result_sequence"}
        or edit["path"] not in paths or not isinstance(edit["turn_id"], str)
        or not re.fullmatch(r"[0-9a-f]{32}", edit["turn_id"])
        or type(edit["result_sequence"]) is not int or edit["result_sequence"] < 1 for edit in edits
    ):
        raise ValueError("Invalid native edit receipt in the required file results")
    delivered = {edit["path"] for edit in edits}
    if (len(delivered) != len(edits) or missing != [path for path in paths if path not in delivered]
            or not isinstance(unconfirmed, list) or unconfirmed != [path for path in missing if path in unconfirmed]
            or report["status"] != ("missing" if missing else "passed") or (missing and result["ok"])
            or (missing_error and not missing)):
        raise ValueError("The required file edit report differs from the admitted worker result")


def verify_worker_path_receipts(db, receipt, ordinal, binding, result):
    edits = (result.get("required_edits") or {}).get("edits", ())
    if not edits:
        return
    start = db.execute("SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
                       (receipt.id, f"{receipt.generation}:start-{ordinal}")).fetchone()
    origin = json.loads(start["body"]).get("stream_origin") if start else None
    for edit in edits:
        row = db.execute("""SELECT e.body FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
            JOIN events e ON e.stream=s.id AND e.seq=? AND e.kind='tool.result'
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
            AND json_extract(opening.body,'$.worker.batch')=? AND json_extract(opening.body,'$.worker.member')=?
            AND json_extract(opening.body,'$.worker.origin')=?
            AND json_extract(opening.body,'$.worker.worktree.assignment')=?""",
            (edit["result_sequence"], edit["turn_id"], receipt.workspace, receipt.parent, receipt.id, ordinal,
             origin, binding["assignment"])).fetchone()
        if row is None:
            raise ValueError("The required file edit receipt is outside the admitted worker")
        tool = json.loads(row["body"])
        key = f"{tool['step']}/{tool['result']['call_id']}"
        evidence = {saved["kind"]: json.loads(saved["body"]) for saved in db.execute(
            "SELECT kind,body FROM events WHERE stream=? AND seq<? AND command IN (?,?)",
            (edit["turn_id"], edit["result_sequence"], f"approval.decided/{key}", f"effect.started/{key}"),
        )}
        path = Path(binding["path"]) / edit["path"]
        if not any(Path(image["path"]) == path and image["before"] != image["after"] for image, _ in
                   approved_native_images(tool, evidence.get("approval.decided"), evidence.get("effect.started"))):
            raise ValueError("The required file edit receipt does not prove the claimed write")
