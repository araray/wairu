"""Narrow a repeated verifier failure to one previously edited workspace file."""

from dataclasses import replace
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.plugins.text_edits import apply_text_edits, byte_revision
from wairu.sessions.required_edits import approved_native_images, native_edit_images, observe_edit_images, valid_edit_paths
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


def focused_correction_text(turn, page, source):
    """Rebuild text from a complete native read and the exact settled replacement."""
    limit = turn.opened.get("repair_correction_source_bytes", 0)
    if not limit or page.get("truncated") is not False or not (rows := complete_numbered_rows(page)):
        return None
    first, numbered = rows
    if first != 1 or len(numbered) != page["total_lines"]:
        return None
    key = next((key for key, seq in turn.result_sequences.items() if seq == source["edit_result_sequence"]), None)
    if key is None:
        return None
    row = turn.results[key]
    proof, _ = next(approved_native_images(row, turn.approvals.get(key), turn.effects.get(key)), (None, None))
    if (not proof or proof["path"] != page["path"] or proof["before"] != page["revision"]
            or proof["after"] != source["revision"]):
        return None
    call = next((call for call in turn.steps[row["step"]]["calls"] if call["id"] == row["result"]["call_id"]), None)
    if call is None or call["name"] not in _EDITORS:
        return None
    args = call["arguments"]
    edits = args["edits"] if call["name"] == "edit_file" else [{"old": args.get("old_string"), "new": args.get("new_string")}]
    lines = [line.partition("|")[2] for line in numbered]
    # Numbered pages omit line endings. A byte-for-byte revision match is
    # needed before using a reconstructed candidate as source evidence.
    candidates = (ending.join(lines) + final for ending in ("\n", "\r\n", "\r") for final in ("", ending))
    before = next((text for text in candidates if byte_revision(text.encode()) == proof["before"]), None)
    if before is None:
        return None
    after, applied, errors = apply_text_edits(before, edits)
    data = after.encode()
    if (applied and not errors and len(data) <= limit and b"\0" not in data
            and byte_revision(data) == proof["after"] and redact_known_secrets(after) == after):
        return after
    return None


def valid_repair_focus(focus):
    from wairu.sessions.repair_callers import valid_caller_revisions

    fields = {"path", "editor", "edit_result_at"}
    return (isinstance(focus, dict) and fields <= focus.keys() <= fields | {"read_first", "caller_revisions", "failure_comparison"}
            and ("read_first" not in focus or focus["read_first"] is True)
            and ("caller_revisions" not in focus or (focus.get("read_first") and valid_caller_revisions(focus["caller_revisions"])))
            and ("failure_comparison" not in focus or focus["failure_comparison"] == "pytest_elapsed_only")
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


def repeated_failure_basis(envelope, prior):
    """Compare complete native failures without treating pytest timing as behavior."""
    from wairu.sessions.pytest_output import stable_pytest_failure_output
    from wairu.sessions.repair_progress import pytest_observation

    current = _failed_output(envelope)
    previous = _failed_output(prior) if prior is not None else None
    if not current or not previous:
        return None
    if current == previous:
        return "exact"
    if current[0] != 1 or previous[0] != 1:
        return None
    observed = pytest_observation(envelope, include_cases=True)
    if not observed or not observed.get("failed_cases") or observed != pytest_observation(prior, include_cases=True):
        return None
    for new, old in zip(current[1], previous[1], strict=True):
        if new == old:
            continue
        stable = stable_pytest_failure_output(new)
        if stable is None or stable != stable_pytest_failure_output(old):
            return None
    return "pytest_elapsed_only"


def repair_focus(turn, source, envelope, prior, scope):
    """Use equal saved diagnostics and the latest proven postimage of one file."""
    if (not {_READ, _CHECK} <= set(scope)
            or turn.opened.get("required_check_tail_lines") is not None
            or not (basis := repeated_failure_basis(envelope, prior))):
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
    return {"path": path, "editor": editor, "edit_result_at": edits[path][1], "read_first": True,
            **({"failure_comparison": basis} if basis != "exact" else {})}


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
