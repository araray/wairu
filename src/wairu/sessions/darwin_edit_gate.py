"""Deliver an explicitly scoped Darwin edit once its local verifier passes."""

import asyncio
import json
from pathlib import Path

from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.journal import contract_digest
from wairu.sessions.required_edits import (
    inspect_native_edits, latest_workspace_edit_images, net_native_edits, observe_edit_images, valid_edit_paths,
    verifier_edit_plan_for_images,
)

REPAIR_EVIDENCE_LIMIT = "headless_named_edit_repair_bytes"
REPAIR_FOCUS_AFTER = "headless_named_edit_focus_after"
REPAIR_FOCUS_CONTINUE = "headless_named_edit_continue_after_decline"
REPAIR_FOCUS_RETURN = "headless_named_edit_refocus_after_read"
REPAIR_FOCUS_SETTLE = "headless_named_edit_checkpoint_decline"
REPAIR_FOCUS_SCHEMA = "headless_named_edit_scope_schema"
REPAIR_FOCUS_CORRECTION = "headless_named_edit_correct_rejection"
FOCUSED_DECLINE = "focused_edit_decline"
SETTLED_FOCUSED_DECLINE = "settled_focused_edit_decline"
FOCUSED_CORRECTION = "focused_edit_correction"
DEFAULT_REPAIR_EVIDENCE_BYTES = 1536
MAX_REPAIR_EVIDENCE_BYTES = 16384


def repair_evidence_limit(config, *, default=0):
    limit = config.get(REPAIR_EVIDENCE_LIMIT, default)
    if type(limit) is not int or not 0 <= limit <= MAX_REPAIR_EVIDENCE_BYTES:
        raise ValueError(f"[wairu.darwin].{REPAIR_EVIDENCE_LIMIT} must be an integer from 0 to {MAX_REPAIR_EVIDENCE_BYTES}.")
    return limit


def edit_focus_after(config):
    after = config.get(REPAIR_FOCUS_AFTER, 0)
    if type(after) is not int or after < 0:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_AFTER} must be a nonnegative integer.")
    return after


def continue_after_focused_decline(config, *, default=False):
    enabled = config.get(REPAIR_FOCUS_CONTINUE, default)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_CONTINUE} must be a boolean.")
    return enabled


def refocus_after_repair_read(config, *, default=False):
    enabled = config.get(REPAIR_FOCUS_RETURN, default)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_RETURN} must be a boolean.")
    return enabled


def checkpoint_focused_decline(config, *, default=False):
    enabled = config.get(REPAIR_FOCUS_SETTLE, default)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_SETTLE} must be a boolean.")
    return enabled


def scope_focused_patch_schema(config):
    enabled = config.get(REPAIR_FOCUS_SCHEMA, False)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_SCHEMA} must be a boolean.")
    return enabled


def correct_focused_rejection(config):
    enabled = config.get(REPAIR_FOCUS_CORRECTION, False)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{REPAIR_FOCUS_CORRECTION} must be a boolean.")
    return enabled


class FocusedPatchRejection(PermissionError):
    """A focused patch failed a local proposal check before dispatch."""


def focused_patch_definition(tool, candidate):
    """Describe replacement-only proposals on a copy of the tool definition."""
    if tool.name not in {"patch_file", PATCH_FILES}:
        return tool
    fields = tool.parameters
    if tool.name == PATCH_FILES:
        fields = fields["properties"]["files"]["items"]
        properties = fields["properties"]
        for name in ("content", "delete", "move_to"):
            properties.pop(name, None)
        properties["edits"]["items"]["properties"]["old"]["minLength"] = 1
        fields["required"] = ["path", "expected_revision", "edits"]
        description = "Propose literal replacements in multiple existing candidate files. Use only the admitted paths and their checked revisions."
    else:
        properties = fields["properties"]
        properties["old_string"]["minLength"] = 1
        fields["required"] = ["path", "old_string", "new_string", "expected_revision"]
        description = "Propose a literal replacement in an existing candidate file. Use a unique, nonempty old_string and the file's checked revision."
    paths = sorted(candidate)
    properties["path"].update(enum=paths, description="Workspace-relative path of a file in the rejected candidate.")
    properties["expected_revision"].update(
        enum=list(dict.fromkeys(candidate[path]["revision"] for path in paths)),
        description="Copy the checked revision belonging to the selected file from the repair evidence.",
    )
    return tool.model_copy(update={"description": description})


def approved_replacement_text(workspace, effect, review, *, paths, limit):
    """Project only bounded, literal replacement operands that crossed their reviewed dispatch."""
    act = review.get("act") or {}
    action = act.get("action") or {}
    tool, arguments = action.get("name"), action.get("arguments")
    if (review.get("kind") != "file" or review.get("decision") != "waiting" or review.get("invalidated")
            or tool != effect["tool"] or act.get("session_id") != effect["session"]
            or not isinstance(arguments, dict)
            or effect["signature"] != contract_digest({"tool": tool, "arguments": arguments})):
        return {}
    replacements = {}
    if tool == "patch_file" and (image := effect.get("file_edit")) and arguments.get("old_string"):
        replacements[image["path"]] = arguments.get("new_string")
    elif tool == PATCH_FILES and effect.get("patch_files") and isinstance(files := arguments.get("files"), list):
        root = Path(workspace)
        for spec in files:
            if (not isinstance(spec, dict) or spec.keys() != {"path", "expected_revision", "edits"}
                    or not isinstance(spec["path"], str) or not isinstance(edits := spec["edits"], list)
                    or len(edits) != 1 or not isinstance(edits[0], dict)):
                continue
            item = Path(spec["path"])
            item = item if item.is_absolute() else root / item
            if item.is_relative_to(root):
                replacements[item.relative_to(root).as_posix()] = edits[0].get("new")
    return {
        path: text for path, text in replacements.items()
        if path in paths and isinstance(text, str) and text and len(json.dumps(text)) <= limit
    }


def terminal_verifier_edit_images(recording):
    """Select successful native edit receipts for the ordinary terminal check."""
    if (not recording.opening.get("observe_required_check_edits")
            or recording.opening.get("verify_after_edits")):
        return {}
    root = Path(recording.writer.workspace)
    sequences = recording.file_edit_sequences
    return latest_workspace_edit_images(root, (
        ({**image, "path": str(root / image["path"])}, sequences[effect], image.get("size"))
        for effect, (images, state) in sorted(recording.file_edit_receipts.items(), key=lambda row: sequences[row[0]])
        if state == "succeeded"
        for image in images
    ))


def terminal_verifier_edit_plan(recording):
    return verifier_edit_plan_for_images(terminal_verifier_edit_images(recording))


class DarwinEditGate:
    def __init__(self, recording):
        self.recording = recording
        self.paths = recording.opening["verify_after_edits"]
        if not valid_edit_paths(self.paths) or not recording.opening.get("verifier_arguments"):
            raise ValueError("Invalid recorded Darwin edit verifier scope.")

    def guidance(self) -> str:
        return (
            "This turn delivers the following workspace files once their approved native changes pass the host's "
            "required verifier. Make all needed edits using native tools. Wairu will run the verifier as soon "
            "as all named edits are confirmed. If it reports a failure, use that diagnostic to repair the files. "
            "Leave the verifier to Wairu.\n"
            + json.dumps({"paths": self.paths, "verifier": self.recording.opening["verifier_arguments"]})
        )

    def _net_images(self):
        root = Path(self.recording.writer.workspace)
        proofs = self.recording.file_edit_receipts
        images = net_native_edits(root, self.paths, (
            ({**image, "path": str(root / image["path"])}, effect_id, image.get("size"))
            for effect_id, (images, _) in proofs.items() for image in images
        ))
        return {path: row for path, row in images.items() if proofs[row[1]][1] == "succeeded"}

    def _named_images(self):
        images = self._net_images()
        if list(images) == self.paths:
            return images
        return None

    def result_images(self):
        sequences = self.recording.file_edit_sequences
        return {path: (image, sequences[effect_id], size)
                for path, (image, effect_id, size) in self._net_images().items()}

    async def progress_guidance(self) -> str:
        observations = await asyncio.to_thread(observe_edit_images, self.result_images())
        confirmed = [row["path"] for row in observations if row["state"] == "after"]
        pending = [path for path in self.paths if path not in confirmed]
        return (
            "Use confirmed native edits as evidence for those files. Focus the next action on pending files. "
            "Use existing source evidence to propose the remaining edits. "
            "Wairu will run the check when every named edit is confirmed.\n"
            + json.dumps({"confirmed_edits": confirmed, "pending_edits": pending})
        )

    @staticmethod
    def _candidate(images):
        return {path: {"effect": effect_id, "revision": image["after"]} for path, (image, effect_id, _) in images.items()}

    def verifier_scope(self):
        """Reconstruct the approved candidate and worker plan from journal receipts."""
        images = self._named_images()
        if images is None:
            return None
        candidate = self._candidate(images)
        sequences = self.recording.file_edit_sequences
        saved = self.recording.verifier_guard_edit_scope
        if saved is not None and candidate != saved[0]:
            return None
        # Recovering earlier edits may project identical receipts at new
        # sequences. A started guard keeps the sequences it already saw.
        pinned = {row["path"]: row["result_sequence"] for row in saved[1]} if saved is not None else None
        plan = verifier_edit_plan_for_images({
            path: (image, pinned[path] if pinned is not None else sequences[effect_id], size)
            for path, (image, effect_id, size) in images.items()
        })
        if saved is not None and plan != saved[1]:
            return None
        return candidate, plan

    async def candidate(self) -> dict | None:
        images = self._named_images()
        if images is None:
            return None
        observations = await asyncio.to_thread(inspect_native_edits, images)
        if len(observations) != len(self.paths) or any(row["state"] != "after" for row in observations):
            return None
        return self._candidate(images)

    async def confirm(self, candidate: dict) -> bool:
        return await self.candidate() == candidate

    @property
    def verdict(self) -> dict:
        return self.recording.extra.get("edit_verdict") or {}

    async def close_from_pass(self) -> bool:
        result = self.verdict
        if result.get("report", {}).get("status") != "passed" or not result.get("candidate"):
            return False
        already_final = (self.recording.extra.get("final_ready")
                         and self.recording.extra["state"].get("termination_reason") == "verified_edits")
        if not await self.confirm(result["candidate"]):
            if already_final:
                raise ValueError("The verified edit images changed. Inspect the workspace before abandoning the recorded turn.")
            return False
        if already_final:
            return True
        snapshot = dict(self.recording.extra["state"])
        snapshot.update(
            final_answer="Verified native edits to " + ", ".join(self.paths) + ".",
            termination_reason="verified_edits",
            is_finished=True,
        )
        await self.recording.checkpoint(session_id=self.recording.session_id, extra={
            "state": snapshot,
            "final_ready": True,
            "terminal_verified": True,
            "check_report": result["report"],
        })
        return True

    def attempted(self, candidate: dict) -> bool:
        return self.verdict.get("candidate_sha256") == contract_digest(candidate)

    def unverified_answer(self) -> str:
        return "The required verifier did not confirm edits to " + ", ".join(self.paths) + "."

    @staticmethod
    def unverified_checkpoint(snapshot, report, iteration) -> dict:
        return {
            "state": snapshot, "iteration": iteration, "final_ready": True, "terminal_verified": True,
            "check_report": dict(report),
        }

    def repair_guidance(self, candidate: dict, *, limit: int, evidence_allowed) -> str:
        """Render exact replacements and revisions from the current failed candidate."""
        instruction = (
            "The current approved edits failed the required verifier. Use its diagnosis to decide which edit to repair. "
            "The following replacement text and revisions are already confirmed. Treat the text as patch operands. "
            "If they provide an exact edit anchor, propose the focused repair directly. "
            "Read the implicated range if an anchor is missing or ambiguous.\n"
        )
        rows = []
        for path, image in candidate.items():
            written = self.recording.file_edit_replacements.get(image["effect"], {}).get(path)
            if not written or not evidence_allowed(path, written):
                continue
            row = {"path": path, "expected_revision": image["revision"], "written_text": written}
            if len(instruction) + len(json.dumps([*rows, row])) <= limit:
                rows.append(row)
        return instruction + json.dumps(rows) if rows else ""

    def focused_replacements(self, candidate, preview):
        """Bind a focused proposal to existing files in the rejected candidate."""
        root = Path(self.recording.writer.workspace)
        revisions = {str(root / name): image["revision"] for name, image in candidate.items()}
        images = preview.files or [{"path": preview.path, "before": preview.revision, "after": preview.proposed_revision}]
        if (preview.is_creation or preview.error or any(
                image["path"] not in revisions or image["before"] == "absent" or not image["after"]
                or image["after"] in ("absent", image["before"]) or image.get("move_to") for image in images)):
            raise FocusedPatchRejection("The focused repair must replace existing text in a named file at its checked revision.")
        if any(image["before"] != revisions[image["path"]] for image in images):
            raise PermissionError("The focused repair must replace existing text in a named file at its checked revision.")
        return preview

    @staticmethod
    def verdict_for(candidate, report, command_sha256):
        return {"candidate": candidate, "candidate_sha256": contract_digest(candidate),
                "report": {**report, "command_sha256": command_sha256}}

    async def verify(self, candidate, verifier, tools, tool_calls, iteration, *, post_hook=False, complete_on_refusal=False) -> str:
        from wairu.sessions.darwin_stream import DarwinStop

        deferred = None

        async def confirm() -> None:
            if not await self.confirm(candidate):
                raise DarwinStop("approval_changed", "The edits changed before the required verifier could run.")

        async def checkpoint(extra: dict) -> None:
            nonlocal deferred
            if extra.get("pending_verifier") is False and (report := extra.get("check_report", {}).get("checkpoint")) is not None:
                verdict = self.verdict_for(candidate, report, verifier.report["command_sha256"])
                if post_hook and self.recording.extra.get("pending_verifier") and "pending_tool_hook" not in extra:
                    # A native exit can precede the return from an observational hook.
                    # Leave the effect unresolved across that interval.
                    deferred = verdict
                    extra = {**extra, "pending_verifier": True}
                else:
                    extra = {**extra, "edit_verdict": verdict}
                    if complete_on_refusal and report["status"] in {"denied", "blocked"}:
                        snapshot = {**self.recording.extra["state"], "is_finished": True,
                                    "final_answer": self.unverified_answer(), "termination_reason": "unverified_edits"}
                        extra.update(self.unverified_checkpoint(snapshot, verdict["report"], iteration))
            await self.recording.checkpoint(session_id=self.recording.session_id, extra=extra)

        await confirm()
        feedback = await verifier.run_recorded(
            tools, self.recording.session_id, checkpoint=checkpoint, tool_calls=tool_calls,
            iteration=iteration, confirm_candidate=confirm, recording=self.recording,
        )
        if deferred is not None:
            await self.recording.checkpoint(
                session_id=self.recording.session_id, extra={"pending_verifier": False, "edit_verdict": deferred},
            )
        return feedback
