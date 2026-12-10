"""Require exact paths to have settled native file changes in a coding turn."""

import json
from pathlib import Path, PurePosixPath

from wairu.plugins.patch_files import MAX_FILES, PATCH_FILES

EXIT_REQUIRED_EDIT_MISSING = 11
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


def required_edits_report(turn):
    if not (paths := turn.opened.get("required_edit_paths")):
        return None
    wanted = {Path(turn.workspace) / path: path for path in paths}
    observed = {}
    for key, row in turn.results.items():
        result = row["result"]
        name = result.get("tool_name")
        if (not row.get("executed") or result.get("success") is not True or name not in _LOCAL_FILE_TOOLS
                or turn.approvals.get(key, {}).get("approved") is not True):
            continue
        proof = turn.effects.get(key, {}).get("proof") or {}
        payload = result.get("result")
        if not isinstance(payload, dict) or payload.get("error") or payload.get("failed"):
            continue
        if name == PATCH_FILES:
            if "patch_files" not in proof or payload.get("status") != "applied":
                continue
            images = proof["patch_files"]["files"]
        else:
            if (not {"path", "before", "after"} <= proof.keys() or proof.get("failed_edits")
                    or payload.get("revision") != proof["after"]):
                continue
            images = (proof,)
        for image in images:
            if (path := wanted.get(Path(image["path"]))) is not None:
                before, after = image["before"], image["after"]
                if before != after:
                    initial = observed.get(path, (before, before, None))[0]
                    observed[path] = (initial, after, turn.result_sequences[key])
    edits = []
    missing = []
    for path in paths:
        if path in observed and (evidence := observed[path])[0] != evidence[1]:
            edits.append({"path": path, "result_sequence": evidence[2]})
        else:
            missing.append(path)
    return {"status": "missing" if missing else "passed", "edits": edits, "missing": missing}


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
        return "Required edits missing · " + json.dumps(report["missing"], ensure_ascii=True)
    return f"Required edits recorded · {len(report['edits'])}"
