"""Private decision and review receipts for native file proposals."""

from wairu.sessions.journal import contract_digest


class DarwinApprovalRecorder:
    def __init__(self, recording, snapshot_limits: dict, *, native_tools=()):
        self._recording = recording
        self._limits = snapshot_limits
        self._native_tools = frozenset(native_tools)

    @property
    def decision(self) -> dict | None:
        return self._recording.extra.get("pending_native_decision")

    def stage_response(self, state, response, attempt: int) -> dict:
        """Join the parsed decision and previous phase state to the provider receipt."""
        from llmcore.agents.cognitive.models import NativeDecisionCheckpoint

        if state is None or not self._native_tools:
            return {}
        saved = NativeDecisionCheckpoint.from_response(state, response)
        if saved is None or saved.action.name not in self._native_tools:
            return {}
        return {
            "state": state.to_resume_snapshot(**self._limits),
            "pending_native_decision": {"proposal": saved.model_dump(mode="json"), "attempt": attempt},
        }

    def saved_decision(self):
        if (decision := self.decision) is None:
            return None
        from llmcore.agents.cognitive.models import NativeDecisionCheckpoint

        attempt = self._recording.attempts.get(decision["attempt"], {})
        saved = NativeDecisionCheckpoint.model_validate(decision["proposal"])
        if (self.pending or saved.action.name not in self._native_tools
                or (attempt.get("phase"), attempt.get("outcome")) != ("think", "completed")):
            raise ValueError("The saved native decision does not match a settled Darwin attempt and active file tool.")
        return saved

    def matches_decision(self, state, name, arguments) -> bool:
        if (saved := self.saved_decision()) is None:
            return False
        self._match(state, name, arguments, saved)
        return True

    def pre_tool_fields(self, outcome) -> dict:
        return {"pending_native_decision": {**self.decision, "pre_tool": outcome.receipt_fields()}}

    def saved_pre_tool(self):
        from wairu.sessions.darwin_stream import DarwinStop
        from wairu.sessions.hooks import HookOutcome, valid_hook_outcome

        if "pre_tool" not in self.decision:
            return None
        fields = self.decision["pre_tool"]
        if not valid_hook_outcome("pre_tool", fields):
            raise DarwinStop("approval_changed", "The pre-tool guard receipt for the saved decision is invalid.")
        return HookOutcome(**fields)

    @property
    def pending(self) -> dict | None:
        return self._recording.extra.get("pending_approval")

    def saved_action(self):
        if pending := self.pending:
            from llmcore.agents.cognitive.models import ActResumeCheckpoint

            return ActResumeCheckpoint.model_validate(pending["act"])
        return None

    def matches(self, state, name, arguments):
        if not (saved := self.saved_action()):
            return False
        self._match(state, name, arguments, saved)
        return True

    @staticmethod
    def _match(state, name, arguments, saved):
        from wairu.sessions.darwin_stream import DarwinStop

        current = getattr(state, "current_iteration", None)
        proposed = getattr(getattr(current, "think_output", None), "proposed_action", None)
        if (current is None or current.iteration_number != saved.iteration or proposed != saved.action
                or (name, arguments) != (saved.action.name, saved.action.arguments)):
            raise DarwinStop("approval_changed", "The current proposal does not match the saved review.")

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
            **({"pending_native_decision": None} if self.decision else {}),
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
