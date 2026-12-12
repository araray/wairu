"""Deliver an explicitly scoped Darwin edit once its local verifier passes."""

import asyncio
import json
from pathlib import Path

from wairu.sessions.journal import contract_digest
from wairu.sessions.required_edits import inspect_native_edits, net_native_edits, valid_edit_paths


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

    async def candidate(self) -> dict | None:
        root = Path(self.recording.writer.workspace)
        proofs = self.recording.file_edit_receipts
        images = net_native_edits(root, self.paths, (
            ({**image, "path": str(root / image["path"])}, effect_id, image.get("size"))
            for effect_id, (images, _) in proofs.items() for image in images
        ))
        if (list(images) != self.paths or any(proofs[effect_id][1] != "succeeded"
                                               for _, effect_id, _ in images.values())):
            return None
        observations = await asyncio.to_thread(inspect_native_edits, images)
        if len(observations) != len(self.paths) or any(row["state"] != "after" for row in observations):
            return None
        return {path: {"effect": effect_id, "revision": image["after"]} for path, (image, effect_id, _) in images.items()}

    async def confirm(self, candidate: dict) -> bool:
        return await self.candidate() == candidate

    @property
    def verdict(self) -> dict:
        return self.recording.extra.get("edit_verdict") or {}

    async def close_from_pass(self) -> bool:
        result = self.verdict
        if (result.get("report", {}).get("status") != "passed" or not result.get("candidate")
                or not await self.confirm(result["candidate"])):
            return False
        if (self.recording.extra.get("final_ready")
                and self.recording.extra["state"].get("termination_reason") == "verified_edits"):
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

    async def verify(self, candidate, verifier, tools, tool_calls, iteration, *, post_hook=False) -> str:
        from wairu.sessions.darwin_stream import DarwinStop

        digest = contract_digest(candidate)
        deferred = None

        async def confirm() -> None:
            if not await self.confirm(candidate):
                raise DarwinStop("approval_changed", "The edits changed before the required verifier could run.")

        async def checkpoint(extra: dict) -> None:
            nonlocal deferred
            if (report := extra.get("check_report", {}).get("checkpoint")) is not None:
                verdict = {"candidate": candidate, "candidate_sha256": digest,
                           "report": {**report, "command_sha256": verifier.report["command_sha256"]}}
                if post_hook and self.recording.extra.get("pending_verifier"):
                    # A native exit can precede the return from an observational hook.
                    # Leave the effect unresolved across that interval.
                    deferred = verdict
                    extra = {**extra, "pending_verifier": True}
                else:
                    extra = {**extra, "edit_verdict": verdict}
            await self.recording.checkpoint(session_id=self.recording.session_id, extra=extra)

        await confirm()
        feedback = await verifier.run_recorded(
            tools, self.recording.session_id, checkpoint=checkpoint, tool_calls=tool_calls,
            iteration=iteration, confirm_candidate=confirm,
        )
        if deferred is not None:
            await self.recording.checkpoint(
                session_id=self.recording.session_id, extra={"pending_verifier": False, "edit_verdict": deferred},
            )
        return feedback
