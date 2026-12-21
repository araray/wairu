"""Bind one native patch approval to a staged set of local file images."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from threading import Event
from time import monotonic

from wairu.plugins.base import ToolDefinition
from wairu.plugins.patch_files import (
    DIRECTORY_BUSY,
    DIRECTORY_WAIT_SECONDS,
    MAX_DIFF_BYTES,
    MAX_FILES,
    PATCH_FILES,
    StalePatchTarget,
    inspect_patch_files,
    prepare_files,
    run_file_worker,
    wait_for_directory_retry,
)
from wairu.sessions.journal import CoordinatorBusy
from wairu.sessions.mutation_preview import MutationPreview, workspace_patch_diff
from wairu.sessions.patch_undo import PatchUndo

PATCH_OBSERVED = "patch_images_observed"


def revisioned_line_patches_from_config(protocol: object) -> bool:
    value = protocol.get("revisioned_line_patches", True) if isinstance(protocol, dict) else True
    if type(value) is not bool:
        raise ValueError("[wairu.protocol].revisioned_line_patches must be a boolean.")
    return value


class BatchPatch:
    def __init__(self, files, workspace: Path, *, legacy: bool = False, workspace_only: bool = False,
                 line_edits: bool = False):
        self.files = files
        self.workspace = workspace
        self.legacy = legacy
        self.workspace_only = workspace_only
        self.line_edits = line_edits and not legacy

    @property
    def worker_checkout(self):
        return getattr(self.files, "worker_checkout", None)

    def resolve(self, path: str, *, write: bool) -> Path:
        target = self.files._resolve(path, write=write)
        if (self.workspace_only or not self.files.allowed_dirs) and not target.is_relative_to(self.workspace):
            raise PermissionError(f"Patch target outside this workspace: {path}")
        return target

    def definition(self) -> ToolDefinition:
        edit = {
            "type": "object", "required": ["old", "new"], "additionalProperties": False,
            "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
        }
        file = {
            "type": "object", "required": ["path", "expected_revision"], "additionalProperties": False,
            "properties": {
                "path": {"type": "string"},
                "expected_revision": {"type": "string"},
                "content": {"type": "string"},
                "edits": {"type": "array", "minItems": 1, "maxItems": MAX_FILES, "items": edit},
            },
        }
        description = (
            "Review edits to multiple local files together. Supply each path, expected_revision and edits "
            "with unique old and new text, or absent and content to create a file."
        )
        if not self.legacy:
            file["properties"].update({
                "delete": {"type": "boolean", "description": "Use true to remove a file at its exact revision."},
                "move_to": {"type": "string", "description": "Absent destination for a move, with optional edits."},
            })
            description = (
                "Review a patch across local files. Each entry supplies path and expected_revision. "
                "Give edits with unique old and new text, absent and content to create, delete=true to remove, "
                "or move_to for an absent destination with optional edits. A move uses two of the 16 paths."
            )
        if self.line_edits:
            file["properties"]["line_edits"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_FILES,
                "description": "Use instead of edits on an existing file, with the exact revision from numbered source.",
                "items": {
                    "type": "object", "required": ["start_line", "end_line", "lines"], "additionalProperties": False,
                    "properties": {
                        "start_line": {"type": "integer", "minimum": 1, "description": "First row to replace."},
                        "end_line": {"type": "integer", "minimum": 1, "description": "Last row to replace, inclusive."},
                        "lines": {"type": "array", "items": {"type": "string"},
                                  "description": "Replacement rows without separators. An empty array deletes the range."},
                    },
                },
            }
            description += (
                " For revision-pinned ranges use line_edits with start_line, end_line and replacement lines. "
                "Use nonoverlapping original line numbers from read_file_lines or read_file_ranges."
            )
        return ToolDefinition(
            name=PATCH_FILES,
            description=description,
            parameters={"files": {
                "type": "array", "required": True, "minItems": 1, "maxItems": MAX_FILES,
                "items": file,
            }},
            handler=self.unbound, exclusive=True, requires_approval=True, risk_level="medium", execution_target="local",
        )

    async def unbound(self, files):
        raise ValueError("Patch execution requires the recorded workspace approval")

    def prepare(self, arguments, *, revision_read_limit=1):
        plan = prepare_files(arguments.get("files"), self.resolve, legacy=self.legacy, root=self.workspace,
                             revision_read_limit=revision_read_limit, line_edits=self.line_edits)
        diff = workspace_patch_diff(plan, self.workspace)
        if len(diff.encode("utf-8")) > MAX_DIFF_BYTES:
            raise ValueError("Patch preview exceeds 64 KiB. Split the edits into smaller patches.")
        return plan, MutationPreview(path=f"{len(plan)} workspace files", diff=diff,
                                     files=[edit.receipt() for edit in plan])

    async def commit(self, plan, token, journal, *, darwin_turn=None, coding_turn=None):
        stop = Event()
        deadline = None
        try:
            while True:
                result = await run_file_worker(
                    self._commit, stop, plan, token, journal, stop, darwin_turn, coding_turn,
                )
                if result.get("error_code") != DIRECTORY_BUSY:
                    return result
                if any(row["state"] != "before" for row in result["files"]):
                    changed = StalePatchTarget("Could not confirm the approved file revisions while waiting for the patch directory")
                    return {**result, **changed.tool_result()}
                if deadline is None:
                    deadline = monotonic() + DIRECTORY_WAIT_SECONDS
                if not await wait_for_directory_retry(deadline):
                    return result
        finally:
            stop.set()

    def _commit(self, plan, token, journal, stop, darwin_turn, coding_turn):
        try:
            return PatchUndo(journal, self.workspace).apply(
                plan, token, self.resolve, stop, darwin_turn=darwin_turn, coding_turn=coding_turn,
            )
        except (CoordinatorBusy, OSError, sqlite3.Error) as exc:
            files = inspect_patch_files([edit.receipt() for edit in plan], None, self.resolve, publications={})
            return {"status": "stopped", "files": files, "error": str(exc)}

    def recover(self, proof, journal):
        files = PatchUndo(journal, self.workspace).observe(proof, self._inspect_path)
        if all(row["state"] == "after" for row in files):
            return {"status": "applied", "files": files, "recovery": "observed"}
        return {"status": "stopped", "files": files, "recovery": "observed",
                "error": "The interrupted patch could not confirm publication of every approved post-image"}

    def confirm_scope(self, files: list[dict]) -> bool:
        return all(self.resolve(file["path"], write=True) == Path(file["path"]) for file in files)

    def confirm_saved(self, files: list[dict]) -> bool:
        return all(file["state"] == "after" for file in inspect_patch_files(files, None, self._inspect_path))

    def unconfirmed_preimages(self, files: list[dict]) -> tuple[str, ...]:
        paths = (Path(file["path"]) for file in inspect_patch_files(files, None, self.resolve)
                 if file["state"] != "before")
        return tuple((path.relative_to(self.workspace) if path.is_relative_to(self.workspace) else path).as_posix()
                     for path in paths)

    def _inspect_path(self, path: str, *, write: bool) -> Path:
        if checkout := self.worker_checkout:
            # A process cut directly after link() can leave its own stage attached.
            return checkout.resolve(path, self.files.allowed_dirs, write=write, inspect_entry=True)
        return self.resolve(path, write=write)


def bound_patch(definition) -> BatchPatch | None:
    owner = getattr(getattr(definition, "handler", None), "__self__", None)
    return owner if type(owner) is BatchPatch else None


def headless_patch_tool(tools, workspace: Path, policy, persona_allow) -> ToolDefinition | None:
    """Admit an exact local grouped writer through the saved headless policy."""
    from wairu.sessions.approval_policy import HeadlessApprovalPolicy
    from wairu.sessions.coding_receipts import local_edit

    if (not isinstance(policy, HeadlessApprovalPolicy) or (persona_allow is not None and PATCH_FILES not in persona_allow)
            or any(tool.name == PATCH_FILES for tool in tools)):
        return None
    editors = [tool for tool in tools if tool.name == "edit_file"]
    if len(editors) != 1 or not local_edit(editors[0]):
        return None
    files = editors[0].handler.__self__
    if getattr(files, "worker_checkout", None) is not None:
        return None
    tool = BatchPatch(files, workspace, workspace_only=True).definition()
    return tool if policy.approves(tool) else None


def _image_revision(value) -> bool:
    return isinstance(value, str) and (value == "absent" or bool(re.fullmatch(r"sha256:[a-f0-9]{64}", value)))


def _mode(value) -> bool:
    return type(value) is int and 0 <= value <= 0o7777


def patch_execution_proof(token, files) -> dict:
    return {"token": token, "files": files, "publication": 1}


def patch_file_states(proof, payload):
    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, list) or len(files) != len(proof["files"]):
        return None
    states = []
    for image, result in zip(proof["files"], files, strict=True):
        if not isinstance(result, dict) or (state := result.get("state")) not in {"before", "after", "diverged"}:
            return None
        if result != {**image, "state": state}:
            return None
        states.append(state)
    return states


def valid_patch_proof(value) -> bool:
    return (isinstance(value, dict) and {"files", "token"} <= value.keys() <= {"files", "token", "publication"}
            and ("publication" not in value or (type(value["publication"]) is int and value["publication"] == 1))
            and isinstance(value["token"], str) and bool(re.fullmatch(r"[a-f0-9]{32}", value["token"]))
            and valid_patch_manifest(value["files"]))


def valid_patch_manifest(files) -> bool:
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        return False
    paths = set()
    pending_destination = None
    required = {"path", "before", "after", "mode"}
    for row in files:
        if (not isinstance(row, dict) or not required <= set(row) <= required | {"post_mode", "move_to"}
                or not isinstance(row["path"], str) or not Path(row["path"]).is_absolute() or row["path"] in paths
                or not _image_revision(row["before"]) or not _image_revision(row["after"]) or row["before"] == row["after"]):
            return False
        if row["before"] == "absent":
            if row["mode"] is not None:
                return False
        elif not _mode(row["mode"]):
            return False
        if pending_destination is not None:
            if (row["after"] != "absent" or row.get("move_to") != pending_destination["path"]
                    or row["mode"] != pending_destination["post_mode"] or "post_mode" in row):
                return False
            pending_destination = None
        elif "move_to" in row:
            return False
        elif "post_mode" in row:
            if row["before"] != "absent" or not _mode(row["post_mode"]):
                return False
            pending_destination = row
        paths.add(row["path"])
    return pending_destination is None
