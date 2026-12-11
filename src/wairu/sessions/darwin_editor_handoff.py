"""Keep the editor-owned file operation bound to its Darwin approval."""

import asyncio
import re
from pathlib import Path

from wairu.sessions.batch_patch import PATCH_FILES, bound_patch, valid_patch_manifest
from wairu.sessions.coding_receipts import EDITOR_HANDOFF_DIFF_LIMIT, UnsettledTurn, editor_handoff_result, local_edit
from wairu.sessions.editor_edit import EDITOR_EDIT_CONFLICT, prepare_editor_apply, valid_editor_apply
from wairu.sessions.journal import contract_digest
from wairu.sessions.mutation_preview import matches_mutation_revision, mutation_target_path

HANDOFF_OUTCOMES = frozenset({"acknowledged", "declined", "conflict"})
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")


class DarwinEditorHandoff:
    def __init__(self, recording, editor, tools):
        self.turn_id = recording.writer.id
        self.workspace = Path(recording.writer.workspace)
        self.mode = recording.opening["editor_handoff"]
        self.editor = editor
        self.tools = {tool.name: tool for tool in tools}

    def prepare(self, name, arguments, preview, plan, approval):
        if (approval or {}).get("decision") != "approved":
            raise PermissionError("Editor handoff requires an exact recorded approval.")
        if len(preview.diff.encode()) > EDITOR_HANDOFF_DIFF_LIMIT:
            raise PermissionError("The reviewed diff exceeds the editor handoff limit. Propose a smaller edit.")
        offer = {"step": approval["act"]["iteration"], "arguments": arguments, "diff": preview.diff}
        if plan is not None:
            offer["files"] = preview.files
            texts = [edit.after.decode() if edit.after is not None else None for edit in plan]
        else:
            offer["file"] = {"path": preview.path, "before": preview.revision, "after": preview.proposed_revision}
            offer["failed_edits"] = preview.failed_edits or 0
            texts = [preview.proposed_text]
        if self.mode == "versioned" and (operation := prepare_editor_apply(texts)) is not None:
            offer["versioned"] = operation
        offer["request_id"] = self._request_id(name, offer)
        self.validate(name, offer)
        return offer

    def _request_id(self, name, offer):
        return contract_digest({"turn_id": self.turn_id, "tool": name, "offer": offer})

    def validate(self, name, offer):
        base = {"step", "arguments", "diff", "request_id"}
        patch = name == PATCH_FILES
        expected = base | ({"files"} if patch else {"file", "failed_edits"})
        if (not isinstance(offer, dict) or set(offer) - {"versioned"} != expected
                or type(offer["step"]) is not int or offer["step"] < 1
                or not isinstance(offer["arguments"], dict) or not isinstance(offer["diff"], str)
                or len(offer["diff"].encode()) > EDITOR_HANDOFF_DIFF_LIMIT):
            raise ValueError("Invalid recorded Darwin editor handoff.")
        definition = self.tools.get(name)
        if patch:
            files = offer["files"]
            if bound_patch(definition) is None or not valid_patch_manifest(files):
                raise ValueError("Invalid grouped editor handoff images.")
        else:
            file = offer["file"]
            if (not local_edit(definition) or not isinstance(file, dict) or set(file) != {"path", "before", "after"}
                    or not isinstance(file["path"], str)
                    or not (file["before"] == "absent" or _REVISION.fullmatch(str(file["before"])))
                    or not _REVISION.fullmatch(str(file["after"]))
                    or type(offer["failed_edits"]) is not int or offer["failed_edits"] < 0):
                raise ValueError("Invalid editor handoff file image.")
            files = [file]
        if (any(not Path(item["path"]).is_relative_to(self.workspace) or ".." in Path(item["path"]).parts for item in files)
                or ("versioned" in offer and (self.mode != "versioned" or not valid_editor_apply(offer["versioned"], files)))
                or offer["request_id"] != self._request_id(name, {k: v for k, v in offer.items() if k != "request_id"})):
            raise ValueError("The recorded Darwin editor handoff changed or left its workspace.")

    async def confirm(self, name, offer):
        from wairu.sessions.darwin_stream import DarwinStop

        definition = self.tools[name]
        patch = bound_patch(definition) if name == PATCH_FILES else None
        try:
            if patch is not None:
                scoped = await asyncio.to_thread(patch.confirm_scope, offer["files"])
            else:
                scoped = await asyncio.to_thread(
                    mutation_target_path, name, offer["arguments"], definition=definition,
                ) == offer["file"]["path"]
        except (OSError, ValueError, RuntimeError):
            scoped = False
        if not scoped:
            raise DarwinStop("approval_changed", "The approved editor handoff paths changed or left the workspace.")
        request = {**offer, "turn_id": self.turn_id, "call_id": name}
        try:
            result = await self.editor.confirm_editor_edit(request, versioned=offer.get("versioned"))
        except UnsettledTurn as exc:
            raise DarwinStop("approval_changed", str(exc)) from exc
        if result == EDITOR_EDIT_CONFLICT:
            return "conflict"
        if result is not True:
            return "declined"
        if patch is not None:
            saved = await asyncio.to_thread(patch.confirm_saved, offer["files"])
        else:
            file = offer["file"]
            saved = await asyncio.to_thread(matches_mutation_revision, Path(file["path"]), file["after"])
        if not saved:
            raise DarwinStop("approval_changed", "The editor's saved images differ from the reviewed edit.")
        return "acknowledged"

    @staticmethod
    def execution(name, offer, outcome):
        row = editor_handoff_result(name, name, offer, offer, outcome == "acknowledged", conflict=outcome == "conflict")
        return {key: value for key, value in row.items() if key not in {"call_id", "tool_name"}}
