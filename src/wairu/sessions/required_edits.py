"""Require exact paths to have settled native file changes in a coding turn."""

import json
from pathlib import Path, PurePosixPath

from wairu.plugins.patch_files import MAX_FILES, PATCH_FILES, inspect_patch_files

EXIT_REQUIRED_EDIT_MISSING = 11
REQUIRED_EDIT_VERSION = 1
REQUIRED_EDIT_CHECK_INPUTS_VERSION = 2
REQUIRED_EDIT_CHECK_GUIDANCE_VERSION = 3
REQUIRED_EDIT_VERIFIER_VERSIONS = (REQUIRED_EDIT_CHECK_INPUTS_VERSION, REQUIRED_EDIT_CHECK_GUIDANCE_VERSION)
_LOCAL_FILE_TOOLS = frozenset({"patch_file", "edit_file", "write_file", PATCH_FILES})


def valid_edit_paths(paths):
    return (
        isinstance(paths, list) and 1 <= len(paths) <= MAX_FILES
        and all(isinstance(path, str) and path.isprintable() and path not in {"", "."}
                and "\\" not in path and not PurePosixPath(path).is_absolute()
                and PurePosixPath(path).as_posix() == path
                and not {".git", ".wairu", ".."} & set(PurePosixPath(path).parts) for path in paths)
        and len(set(paths)) == len(paths)
    )


def prepare_edit_paths(workspace, paths):
    root = Path(workspace).resolve()
    selected = []
    for item in paths:
        path = (root / item).resolve()
        if not path.is_relative_to(root) or path.is_dir():
            raise ValueError("--require-edit needs a file path within the current workspace")
        selected.append(path.relative_to(root).as_posix())
    if not valid_edit_paths(selected):
        raise ValueError(f"--require-edit needs 1 to {MAX_FILES} distinct workspace file paths")
    return selected


def native_edit_images(turn):
    """Yield the approved postimages covered by successful native tool receipts."""
    for key in sorted(turn.results, key=turn.result_sequences.__getitem__):
        for image, size in approved_native_images(turn.results[key], turn.approvals.get(key), turn.effects.get(key)):
            yield image, turn.result_sequences[key], size


def approved_native_images(row, approval, effect):
    result = row["result"]
    name = result.get("tool_name")
    if (row.get("executed") is not True or result.get("success") is not True or name not in _LOCAL_FILE_TOOLS
            or (approval or {}).get("approved") is not True):
        return
    proof = (effect or {}).get("proof") or {}
    payload = result.get("result")
    if not isinstance(payload, dict) or payload.get("error") or payload.get("failed"):
        return
    if name == PATCH_FILES:
        if "patch_files" in proof and payload.get("status") == "applied":
            for image in proof["patch_files"]["files"]:
                yield image, None
    elif ({"path", "before", "after"} <= proof.keys() and not proof.get("failed_edits")
          and payload.get("revision") == proof["after"]):
        yield proof, payload.get("size")


def net_native_edits(root, paths, images):
    wanted = {Path(root) / path: path for path in paths}
    initial = {}
    current = {}
    for image, receipt, size in images:
        if (path := wanted.get(Path(image["path"]))) is not None:
            before, after = image["before"], image["after"]
            if before != after:
                if after == initial.setdefault(path, before):
                    current.pop(path, None)
                else:
                    current[path] = (image, receipt, size)
    return {path: current[path] for path in paths if path in current}


def _net_edits(turn, paths):
    return net_native_edits(turn.workspace, paths, native_edit_images(turn))


def inspect_native_edits(net_edits):
    manifest = [{"mode": None, **image} for image, _, _ in net_edits.values()]
    # Single-file writes may exceed the patch batch byte limit. Their native
    # result supplies the approved postimage size for this read.
    sizes = {image["path"]: size for image, _, size in net_edits.values() if type(size) is int and size >= 0}
    return inspect_patch_files(manifest, None, lambda path, *, write: Path(path).resolve(), size_limits=sizes)


def _report(paths, net_edits, observations=()):
    unconfirmed = [row["path"] for row in observations if row["state"] != "after"]
    edits = [{"path": path, "result_sequence": seq} for path, (_, seq, _) in net_edits.items() if path not in unconfirmed]
    missing = [path for path in paths if path not in net_edits or path in unconfirmed]
    return {"status": "missing" if missing else "passed", "edits": edits, "missing": missing,
            **({"unconfirmed": unconfirmed} if unconfirmed else {})}


def required_edits_report(turn):
    if turn.closed is not None:
        return turn.closed.get("required_edits")
    if paths := turn.opened.get("required_edit_paths"):
        return _report(paths, _net_edits(turn, paths))
    return None


def required_edit_completion(turn):
    """Compare the current files to the settled edit postimages before closure."""
    if not (paths := turn.opened.get("required_edit_paths")):
        return {}
    net_edits = _net_edits(turn, paths)
    if "required_edit_version" not in turn.opened:
        return {"required_edits": _report(paths, net_edits)}
    observations = _observe_edit_images(net_edits)
    return {"required_edits": _report(paths, net_edits, observations), "required_edit_observations": observations}


def _observe_edit_images(net_edits):
    images = inspect_native_edits(net_edits)
    return [{"path": path, "result_sequence": seq, "state": image["state"]}
            for (path, (_, seq, _)), image in zip(net_edits.items(), images, strict=True)]


def _valid_edit_observations(net_edits, observations):
    if not isinstance(observations, list) or len(observations) != len(net_edits):
        return False
    for (path, (_, seq, _)), row in zip(net_edits.items(), observations, strict=True):
        if (not isinstance(row, dict) or row.keys() != {"path", "result_sequence", "state"}
                or row["path"] != path or type(row["result_sequence"]) is not int or row["result_sequence"] != seq
                or row["state"] not in ("before", "after", "diverged")):
            return False
    return True


def valid_required_edit_completion(turn, body):
    """Rebuild the completion verdict from receipts and the saved observations."""
    if "required_edit_version" not in turn.opened:
        return "required_edit_observations" not in body and body.get("required_edits") == required_edits_report(turn)
    paths = turn.opened["required_edit_paths"]
    net_edits = _net_edits(turn, paths)
    observations = body.get("required_edit_observations")
    return (_valid_edit_observations(net_edits, observations)
            and body.get("required_edits") == _report(paths, net_edits, observations))


def observes_verifier_edits(turn, kind, body):
    """Bind the required check to the approved edits it could have verified."""
    if turn.opened.get("required_edit_version") not in REQUIRED_EDIT_VERIFIER_VERSIONS:
        return False
    step = body.get("step")
    if kind == "tool.result":
        if "shell_completion" not in body:
            return False
        key = turn.call_key(step, body["result"]["call_id"])
        return "required_edit_inputs" in turn.effects.get(key, {})
    if kind != "effect.started":
        return False

    from wairu.sessions.required_check import matches_required_check_call

    wire_id = body["call_id"]
    key = turn.call_key(step, wire_id)
    return turn.approvals.get(key, {}).get("approved") is True and any(
        call["id"] == wire_id and matches_required_check_call(turn, step, call)
        for call in turn.steps.get(step, {}).get("calls", ())
    )


def observe_verifier_edits(turn):
    return _observe_edit_images(_net_edits(turn, turn.opened["required_edit_paths"]))


def validate_verifier_edit_observation(turn, kind, body):
    if observes_verifier_edits(turn, kind, body):
        if not _valid_edit_observations(_net_edits(turn, turn.opened["required_edit_paths"]),
                                        body.get("required_edit_inputs")):
            raise ValueError("Invalid required edit observations for a verifier")
    elif "required_edit_inputs" in body:
        raise ValueError("Required edit observations need an admitted verifier")


def edit_requirement(paths):
    return (
        f"This turn requires a settled native file edit on each of these workspace paths {json.dumps(paths)}. "
        "Use the native file tools and wait for the edit result. Run any required verifier after applying the edits."
    )


def edit_reminder(paths):
    return (
        f"Continue the task. The host has no settled net edit for {json.dumps(paths)}. "
        "Use the available native tools to edit the remaining files and obtain the normal approval result before answering."
    )


def edit_reminder_paths(turn, step, previous):
    if (not 1 <= step < turn.ordinary_tool_round_limit or turn.edit_reminder_step not in (None, step)
            or turn.tool_stall or previous["calls"] or previous.get("tool_round_rejected")
            or previous.get("tool_rejection")
            or (previous.get("stream_finish_reason") or previous.get("buffered_finish_reason")) not in (None, "stop")):
        return []
    report = required_edits_report(turn)
    return report["missing"] if report else []


def required_edit_notice(report):
    if report["status"] == "missing":
        if unconfirmed := report.get("unconfirmed"):
            return ("Required edit no longer confirmed · " + json.dumps(unconfirmed, ensure_ascii=True)
                    + " · All unmet paths · " + json.dumps(report["missing"], ensure_ascii=True))
        return "Required edits missing · " + json.dumps(report["missing"], ensure_ascii=True)
    return f"Required edits recorded · {len(report['edits'])}"
