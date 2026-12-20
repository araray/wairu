"""Narrow a repeated verifier failure to one previously edited workspace file."""

from dataclasses import replace
from pathlib import Path

from wairu.sessions.required_edits import native_edit_images, observe_edit_images, valid_edit_paths
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.tool_outcomes import shell_exit_details

_READ = "read_file_lines"
_CHECK = "run_command"
_EDITORS = ("patch_file", "edit_file")


def repair_focus_enabled(protocol):
    value = (protocol or {}).get("repair_focus_unchanged_failure", False)
    if type(value) is not bool:
        raise ValueError("[wairu.protocol].repair_focus_unchanged_failure must be a boolean.")
    return value


def focus_tools(focus):
    return {_READ, _CHECK, focus["editor"]}


def focused_correction_source(turn, step):
    from wairu.sessions.required_check import focused_correction_editor

    if not focused_correction_editor(turn, step):
        return None
    path = turn.opened["headless_repair_focus"]["path"]
    target = Path(turn.workspace) / path
    # The correction is only available if the early check followed this
    # edit and no later effects superseded the failed candidate.
    source = None
    for image, sequence, _ in native_edit_images(turn, through_step=step - 1):
        if Path(image["path"]) == target and image["before"] != image["after"]:
            source = {"path": path, "revision": image["after"], "edit_result_sequence": sequence}
    return source


def valid_repair_focus(focus):
    from wairu.sessions.repair_callers import valid_caller_revisions

    fields = {"path", "editor", "edit_result_at"}
    return (isinstance(focus, dict) and fields <= focus.keys() <= fields | {"read_first", "caller_revisions"}
            and ("read_first" not in focus or focus["read_first"] is True)
            and ("caller_revisions" not in focus or (focus.get("read_first") and valid_caller_revisions(focus["caller_revisions"])))
            and valid_edit_paths([focus["path"]]) and focus["editor"] in _EDITORS
            and type(focus["edit_result_at"]) is int and 0 < focus["edit_result_at"] < 2**63)


def _failed_output(envelope):
    details = shell_exit_details(_CHECK, envelope)
    payload = envelope["result"]
    streams = payload.get("stdout"), payload.get("stderr")
    if (details and not details["timed_out"] and details["exit_code"] != 0 and not payload.get("output_artifacts")
            and all(isinstance(text, str) for text in streams) and any(streams)):
        return details["exit_code"], streams
    return None


def repair_focus(turn, source, envelope, prior, scope):
    """Use equal saved diagnostics and the latest proven postimage of one file."""
    if (prior is None or not {_READ, _CHECK} <= set(scope)
            or turn.opened.get("required_check_tail_lines") is not None
            or (failure := _failed_output(envelope)) is None or failure != _failed_output(prior)):
        return None
    root = Path(turn.workspace)
    edits = {}
    for image, sequence, size in native_edit_images(turn):
        if sequence >= source["check_result_at"]:
            break
        path = Path(image["path"])
        if image["before"] == image["after"]:
            continue
        if not path.is_relative_to(root):
            return None
        edits[path.relative_to(root).as_posix()] = (image, sequence, size)
    if len(edits) != 1:
        return None
    [path] = edits
    if not valid_edit_paths([path]) or redact_known_secrets(path) != path:
        return None
    if turn.closed.get("required_edits", {}).get("missing", []) not in ([], [path]):
        return None
    allowed = turn.opened["headless_approval_policy"]["allowed_tools"]
    editor = next((name for name in _EDITORS if name in scope and name in allowed), None)
    if editor is None or observe_edit_images(edits)[0]["state"] != "after":
        return None
    return {"path": path, "editor": editor, "edit_result_at": edits[path][1], "read_first": True}


def focused_definition(tool, focus):
    if tool.name == _CHECK or (tool.name == _READ and focus.get("read_first")):
        return tool
    parameters = dict(tool.parameters)
    parameters["path"] = {**parameters["path"], "enum": [focus["path"]]}
    if tool.name == "edit_file":
        parameters["edits"] = {**parameters["edits"], "minItems": 1, "maxItems": 1}
    return replace(tool, parameters=parameters)


def matches_repair_focus(call, focus, step):
    name = call["name"]
    if focus.get("read_first") and step == 0:
        return name == _READ
    if name == _CHECK:
        return True
    if name == _READ and focus.get("read_first"):
        return True
    args = call["arguments"]
    if name not in {_READ, focus["editor"]} or args.get("path") != focus["path"]:
        return False
    if name == "edit_file":
        return isinstance(args.get("edits"), list) and len(args["edits"]) == 1
    return True
