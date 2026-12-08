"""The filesystem and tool scope recorded for a spec-driven Lite turn."""

import re
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from pathlib import Path

from wairu.sessions.required_check import (
    RESERVED_HEADLESS_CHECK_TURN_VERSION,
    RESERVED_INTERACTIVE_CHECK_TURN_VERSION,
    matches_scoped_verifier_call,
    valid_check_command,
    valid_check_timeout,
)

READ_TOOLS = frozenset({"list_dir", "glob", "grep", "read_file", "read_file_lines"})
WRITE_TOOLS = frozenset({"patch_file", "edit_file", "patch_files", "write_file"})
_SCOPE = ContextVar("wairu_spec_scope", default=None)
_REVISION = re.compile(r"sha256:[a-f0-9]{64}|absent")
REVISION_SCHEMA_SCOPE_VERSION = 2
REVISION_READ_SCOPE_VERSION = 3
OPEN_SPEC_ARTIFACT_SCOPE_VERSION = 4
_SCOPE_FIELDS = frozenset({"version", "root", "files", "directories"})
_CHECKPOINT_FIELDS = frozenset({"check_after_rounds", "check_checkpoint_command", "checkpoints"})


def scope_for_admission(admission: dict) -> dict:
    framework = admission["framework"]
    item = admission["item"]
    purpose = admission["purpose"]
    files, directories = [], []
    if custom := admission.get("custom_openspec"):
        return {
            "version": OPEN_SPEC_ARTIFACT_SCOPE_VERSION, "root": admission["root"], "files": [], "directories": [],
            "openspec_artifact": {"item": item, "output": custom["artifact"]["output"],
                                  "basis": custom["scope_basis"], "read_limit": custom["read_limit"]},
        }
    if purpose == "constitution":
        files.append(".specify/memory/constitution.md")
    elif purpose in {"create", "artifact"}:
        directories.append(item)
        if purpose == "create" and framework == "speckit":
            files.append(".specify/feature.json")
    elif purpose == "implementation":
        directories.append(".")
    return {"version": REVISION_READ_SCOPE_VERSION, "root": admission["root"],
            "files": files, "directories": directories}


def _validate_artifact_scope(scope):
    from wairu.spec_openspec_schema import relative_schema_path

    artifact = scope.get("openspec_artifact")
    if (not isinstance(artifact, dict) or artifact.keys() != {"item", "output", "basis", "read_limit"}
            or scope.keys() != _SCOPE_FIELDS | {"openspec_artifact"} or scope["files"] or scope["directories"]
            or not relative_schema_path(artifact["item"]) or len(Path(artifact["item"]).parts) != 3
            or Path(artifact["item"]).parts[:2] != ("openspec", "changes")
            or Path(artifact["item"]).name == "archive"
            or not relative_schema_path(artifact["output"], pattern=True)
            or type(artifact["read_limit"]) is not int or artifact["read_limit"] < 1
            or not isinstance(artifact["basis"], list) or len(artifact["basis"]) != 4):
        raise ValueError("Invalid recorded OpenSpec artifact scope.")
    for pin in artifact["basis"]:
        if (not isinstance(pin, dict) or pin.keys() != {"path", "sha256"} or not relative_schema_path(pin["path"])
                or (pin["sha256"] is not None and (
                    not isinstance(pin["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", pin["sha256"])
                ))):
            raise ValueError("Invalid recorded OpenSpec artifact input.")


def validate_spec_scope(scope: dict, workspace: str | Path, *, opening: dict | None = None) -> None:
    optional = {"required_check", "required_check_timeout", "verification_item", "openspec_artifact"}
    if (not isinstance(scope, dict) or scope.keys() - optional != _SCOPE_FIELDS
            or type(scope["version"]) is not int
            or scope["version"] not in (1, REVISION_SCHEMA_SCOPE_VERSION, REVISION_READ_SCOPE_VERSION, OPEN_SPEC_ARTIFACT_SCOPE_VERSION)
            or not isinstance(scope["root"], str) or not Path(scope["root"]).is_absolute()):
        raise ValueError("Invalid recorded spec workflow scope.")
    root = Path(scope["root"])
    if root.resolve() != root or not Path(workspace).resolve().is_relative_to(root):
        raise ValueError("The recorded spec workflow root has changed.")
    for kind in ("files", "directories"):
        paths = scope[kind]
        if (not isinstance(paths, list) or len(paths) > 8
                or any(not isinstance(value, str) or not value or Path(value).is_absolute()
                       or ".." in Path(value).parts for value in paths)):
            raise ValueError("Invalid recorded spec workflow paths.")
    if scope["version"] == OPEN_SPEC_ARTIFACT_SCOPE_VERSION:
        _validate_artifact_scope(scope)
    elif "openspec_artifact" in scope:
        raise ValueError("OpenSpec artifact scope requires its recorded version.")
    if "required_check" in scope:
        command = scope["required_check"]
        if (not valid_check_command(command) or root != Path(workspace).resolve()
                or scope["directories"] != ["."] or scope["files"] or opening is None
                or opening.get("required_check") != command
                or opening.get("version") not in (RESERVED_HEADLESS_CHECK_TURN_VERSION, RESERVED_INTERACTIVE_CHECK_TURN_VERSION)
                or opening.get("verifier_only_run_command") is not True
                or _CHECKPOINT_FIELDS & opening.keys()):
            raise ValueError("The recorded spec workflow verifier must match the sole reserved project check.")
    if "required_check_timeout" in scope:
        timeout = scope["required_check_timeout"]
        if ("required_check" not in scope or not valid_check_timeout(timeout)
                or opening is None or opening.get("required_check_timeout") != timeout):
            raise ValueError("The recorded spec workflow verifier timeout changed.")
    if "verification_item" in scope:
        from wairu.spec_verification import valid_verification_item

        if "required_check" not in scope or not valid_verification_item(scope["verification_item"]):
            raise ValueError("The recorded verifier needs a valid spec workflow item.")


def scoped_spec_turn(function):
    @wraps(function)
    async def run(dispatcher, *args, **kwargs):
        receipts = kwargs.get("receipts")
        scope = kwargs.get("spec_workflow_scope")
        if receipts is not None:
            saved = receipts.opened.get("spec_workflow_scope")
            if scope is not None and scope != saved:
                raise ValueError("The spec workflow scope differs from the recorded turn.")
            scope = saved
        if scope is not None:
            validate_spec_scope(scope, receipts.workspace if receipts is not None else Path.cwd(),
                                opening=receipts.opened if receipts is not None else None)
        token = _SCOPE.set(scope)
        try:
            return await function(dispatcher, *args, **kwargs)
        finally:
            _SCOPE.reset(token)

    return run


def spec_tool_allowed(name: str) -> bool:
    return scope_tool_allowed(_SCOPE.get(), name)


def spec_revisioned_reads() -> bool:
    scope = _SCOPE.get()
    return scope is not None and scope["version"] >= REVISION_READ_SCOPE_VERSION


def spec_tool_definition(tool):
    """Advertise the revision binding the spec scope already requires."""
    scope = _SCOPE.get()
    if scope is None or scope["version"] < REVISION_SCHEMA_SCOPE_VERSION:
        return tool
    if tool.name == "read_file":
        advice = (
            " A complete editable read supplies a byte revision for edits. Use read_file_lines for bounded pages."
            if spec_revisioned_reads() else " Use read_file_lines to obtain the revision for an edit."
        )
        return replace(tool, description=tool.description + advice)
    if tool.name in WRITE_TOOLS and "expected_revision" in tool.parameters:
        reader = "read_file or read_file_lines" if spec_revisioned_reads() else "read_file_lines"
        parameter = {**tool.parameters["expected_revision"], "required": True,
                     "pattern": r"^(?:sha256:[a-f0-9]{64}|absent)$",
                     "description": f'Copy the exact revision from {reader}. Use "absent" for creation.'}
        parameter.pop("default", None)
        return replace(tool, parameters={**tool.parameters, "expected_revision": parameter})
    return tool


def scope_tool_allowed(scope: dict | None, name: str) -> bool:
    return (scope is None or name in READ_TOOLS
            or (name in WRITE_TOOLS and bool(scope["files"] or scope["directories"] or scope.get("openspec_artifact")))
            or (name == "run_command" and "required_check" in scope))


def _matches_artifact(artifact, relative):
    from wairu.spec_openspec_schema import matches_output

    item = Path(artifact["item"])
    if not relative.is_relative_to(item) or relative == item:
        return False
    output = relative.relative_to(item)
    return (".git" not in output.parts
            and output.name.casefold() not in {"agents.md", "wairu.md", ".openspec.yaml"}
            and matches_output(output, artifact["output"]))


def _artifact_basis_current(root, artifact):
    from hashlib import sha256

    from wairu.specflow import SpecProject, SpecSettings

    project = SpecProject("openspec", root, SpecSettings(max_file_bytes=artifact["read_limit"]))
    try:
        for pin in artifact["basis"]:
            raw = project.read(Path(pin["path"]))
            if (sha256(raw).hexdigest() if raw is not None else None) != pin["sha256"]:
                return False
    except (OSError, ValueError):
        return False
    return True


def spec_artifact_revision_error(name):
    scope = _SCOPE.get()
    artifact = scope.get("openspec_artifact") if scope and name in WRITE_TOOLS else None
    if artifact and not _artifact_basis_current(Path(scope["root"]), artifact):
        return "The OpenSpec schema, template or selector changed or could not be verified. Start a new workflow."
    return None


def spec_call_error(name: str, arguments: dict, *, workspace: str | Path, local: bool = True,
                    opening: dict | None = None) -> str | None:
    scope = _SCOPE.get()
    if scope is None:
        return None
    if not local:
        return "Use Wairu's local tools in a spec workflow."
    if name == "run_command":
        if ("required_check" not in scope or opening is None
                or not matches_scoped_verifier_call(opening, {"name": name, "arguments": arguments})):
            return "Use the exact verifier and arguments pinned for this spec workflow."
        return None
    root = Path(scope["root"])
    write = name in WRITE_TOOLS
    artifact = scope.get("openspec_artifact") if write else None
    if name == "patch_files":
        files = arguments.get("files")
        if not isinstance(files, list) or any(
            not isinstance(file, dict) or "delete" in file or "move_to" in file for file in files
        ):
            return "Spec workflow patches support only file creation and editing."
        paths = [file.get("path") for file in files]
    else:
        paths = [arguments.get("path", ".")]
        if write and (not isinstance(arguments.get("expected_revision"), str)
                      or not _REVISION.fullmatch(arguments["expected_revision"])):
            if spec_revisioned_reads():
                return 'Copy a read_file or read_file_lines revision into expected_revision, or use "absent" for creation.'
            if scope["version"] == REVISION_SCHEMA_SCOPE_VERSION:
                return 'Copy the revision from read_file_lines into expected_revision, or use "absent" for a new file.'
            return "Read the current file revision or specify absent when creating a file."
    for raw in paths:
        if not isinstance(raw, str) or not raw:
            return "Supply a path inside the spec workflow project."
        try:
            path = (Path(workspace) / Path(raw).expanduser()).resolve()
            relative = path.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            return "The requested path is outside the spec workflow project."
        if artifact:
            if not _matches_artifact(artifact, relative):
                return "The requested edit is outside the selected OpenSpec artifact output."
        elif write and (".git" in relative.parts or relative.parts[:2] in {
            (".specify", "scripts"), (".specify", "templates"), ("openspec", "config.yaml"),
        } or (relative.as_posix() not in scope["files"] and not any(
            relative.is_relative_to(Path(directory)) for directory in scope["directories"]
        ))):
            return "The requested edit is outside the admitted spec workflow artifacts."
    if artifact and (problem := spec_artifact_revision_error(name)):
        return problem
    if name == "glob":
        pattern = arguments.get("pattern", "")
        if isinstance(pattern, str) and (Path(pattern).is_absolute() or ".." in Path(pattern).parts):
            return "Use a relative glob pattern inside the spec workflow project."
    return None
