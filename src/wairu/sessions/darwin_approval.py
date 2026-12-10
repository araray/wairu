"""Private review receipts for native file proposals waiting on operator consent."""

from wairu.sessions.journal import contract_digest


class DarwinApprovalRecorder:
    def __init__(self, recording, snapshot_limits: dict):
        self._recording = recording
        self._limits = snapshot_limits

    @property
    def pending(self) -> dict | None:
        return self._recording.extra.get("pending_approval")

    def saved_action(self):
        if pending := self.pending:
            from llmcore.agents.cognitive.models import ActResumeCheckpoint

            return ActResumeCheckpoint.model_validate(pending["act"])
        return None

    def matches(self, state, name, arguments):
        """Verify the exact native proposal before reusing its policy admission."""
        from wairu.sessions.darwin_stream import DarwinStop

        if not (saved := self.saved_action()):
            return False
        current = getattr(state, "current_iteration", None)
        proposed = getattr(getattr(current, "think_output", None), "proposed_action", None)
        if (current is None or current.iteration_number != saved.iteration or proposed != saved.action
                or (name, arguments) != (saved.action.name, saved.action.arguments)):
            raise DarwinStop("approval_changed", "The current proposal does not match the saved review.")
        return True

    async def prepare(self, state, name, arguments, preview) -> str:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        from wairu.sessions.darwin_stream import DarwinStop

        digest = contract_digest({
            "path": preview.path, "before": preview.revision, "after": preview.proposed_revision, "diff": preview.diff,
        })
        if self.matches(state, name, arguments):
            if self.pending["preview"] != digest:
                raise DarwinStop("approval_changed", "The saved patch preview is stale. Inspect the worktree before continuing.")
            return self.pending["decision"]

        action = ActResumeCheckpoint.capture(state)
        if (name, arguments) != (action.action.name, action.action.arguments):
            raise DarwinStop("approval_changed", "The native file proposal differs from the validated Darwin action.")
        await self._save({
            "state": state.to_resume_snapshot(**self._limits),
            "pending_approval": {"act": action.model_dump(mode="json"), "preview": digest, "decision": "waiting"},
        })
        return "waiting"

    async def deny(self, state, name, arguments) -> None:
        if self.matches(state, name, arguments) and self.pending["decision"] != "denied":
            await self._save({"pending_approval": {**self.pending, "decision": "denied"}})

    async def _save(self, extra: dict) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        try:
            await self._recording.checkpoint(session_id=self._recording.session_id, extra=extra)
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin approval receipt.") from exc
