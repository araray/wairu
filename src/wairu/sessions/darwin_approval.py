"""Private decision and review receipts for native file and shell proposals."""

from pathlib import Path

from wairu.sessions.journal import contract_digest


def recorded_local_shell(tool) -> bool:
    from wairu.sessions.tool_dispatch import _is_builtin_shell

    return (getattr(tool, "name", None) == "run_command" and _is_builtin_shell(tool)
            and tool.execution_target != "remote" and tool.requires_approval and not tool.idempotent)


class DarwinApprovalRecorder:
    def __init__(self, recording, snapshot_limits: dict, *, native_tools=(), shell=None, safe_shell_text=None):
        self._recording = recording
        self._limits = snapshot_limits
        self._native_tools = frozenset(native_tools)
        self._shell = shell
        self._safe_shell_text = safe_shell_text

    @property
    def decision(self) -> dict | None:
        return self._recording.extra.get("pending_native_decision")

    def stage_response(self, state, response, attempt: int) -> dict:
        """Join the parsed decision and previous phase state to the provider receipt."""
        from llmcore.agents.cognitive.models import NativeDecisionCheckpoint

        if state is None or not (self._native_tools or self._shell):
            return {}
        saved = NativeDecisionCheckpoint.from_response(state, response)
        if saved is None or not self._recoverable(saved.action):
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
        if (self.pending or not self._recoverable(saved.action)
                or (attempt.get("phase"), attempt.get("outcome")) != ("think", "completed")):
            raise ValueError("The saved native decision does not match a settled Darwin attempt and active tool policy.")
        return saved

    def _recoverable(self, action) -> bool:
        if action.name == "run_command":
            return self._shell is not None and self._shell_text_allowed(action.arguments)
        return action.name in self._native_tools

    def _shell_text_allowed(self, arguments) -> bool:
        return (arguments.keys() <= {"command", "timeout", "output_tail_lines"}
                and isinstance(command := arguments.get("command"), str) and bool(command) and "\0" not in command
                and all(type(arguments.get(key, 0)) is int for key in ("timeout", "output_tail_lines"))
                and self._safe_shell_text(command))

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

            saved = ActResumeCheckpoint.model_validate(pending["act"])
            if pending.get("kind") == "shell" and (saved.action.name != "run_command" or not self._recoverable(saved.action)):
                raise ValueError("The saved Darwin shell command cannot be reviewed under the current tool policy.")
            return saved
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
        digest = contract_digest({
            "path": preview.path, "before": preview.revision, "after": preview.proposed_revision, "diff": preview.diff,
        })
        return await self._prepare(state, name, arguments, digest, kind="file")

    def _shell_review(self, tool, arguments):
        from wairu.plugins.builtin.shell import shell_execution_cwd
        from wairu.sessions.foreground_jobs import foreground_command
        from wairu.sessions.local_process import shell_command_argv

        if tool is not self._shell or tool is None or foreground_command.get() is not None:
            return None
        if not self._shell_text_allowed(arguments):
            return None
        try:
            cwd = (shell_execution_cwd.get() or Path.cwd()).resolve(strict=True)
            if str(cwd) != self._recording.writer.workspace or not cwd.is_dir():
                return None
            identity = cwd.stat()
        except (OSError, RuntimeError):
            return None
        shell = tool.handler.__self__
        timeout = arguments.get("timeout", 0)
        review = {
            "command": arguments["command"], "working_directory": str(cwd),
            "shell": shell_command_argv(arguments["command"], pipefail=shell.pipefail)[0],
            "timeout": timeout if timeout > 0 else shell.timeout,
            "output_tail_lines": arguments.get("output_tail_lines", 0),
        }
        digest = contract_digest({
            "review": review, "directory": [identity.st_dev, identity.st_ino], "pipefail": shell.pipefail,
            "path": shell.command_environment().get("PATH"), "max_output": shell.max_output,
            "blocked_commands": shell.blocked_commands,
        })
        return review, digest, cwd

    async def prepare_shell(self, state, tool, arguments):
        if (scoped := self._shell_review(tool, arguments)) is None:
            if self.pending and self.pending.get("kind") == "shell":
                self._require_review("shell", None)
            if self.matches_decision(state, tool.name, arguments):
                from wairu.sessions.darwin_stream import DarwinStop

                raise DarwinStop("approval_changed", "Could not bind the saved shell decision to its local workspace.")
            return None, None
        review, digest, _ = scoped
        decision = await self._prepare(state, tool.name, arguments, digest, kind="shell")
        return decision, review

    def shell_dispatch_cwd(self, tool, arguments) -> Path | None:
        if self.pending and self.pending.get("kind") == "shell":
            scoped = self._shell_review(tool, arguments)
            self._require_review("shell", scoped[1] if scoped is not None else None)
            return scoped[2]
        return None

    def _require_review(self, kind, digest):
        from wairu.sessions.darwin_stream import DarwinStop

        if (self.pending.get("kind", "file"), self.pending["preview"]) != (kind, digest):
            message = ("The saved patch preview is stale. Inspect the worktree before continuing." if kind == "file"
                       else "The saved shell review is stale. Inspect the workspace and execution profile before continuing.")
            raise DarwinStop("approval_changed", message)

    async def _prepare(self, state, name, arguments, digest, *, kind) -> str:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        from wairu.sessions.darwin_stream import DarwinStop, current_darwin_tool_link

        trace_call = current_darwin_tool_link(self._recording.writer.id)
        if self.matches(state, name, arguments):
            self._require_review(kind, digest)
            if (self.pending["decision"] == "waiting" and trace_call is not None
                    and trace_call != self._recording.extra.get("darwin_review_trace")):
                await self._save({"darwin_review_trace": trace_call})
            return self.pending["decision"]

        action = ActResumeCheckpoint.capture(state)
        if (name, arguments) != (action.action.name, action.action.arguments):
            raise DarwinStop("approval_changed", "The native proposal differs from the validated Darwin action.")
        await self._save({
            "state": state.to_resume_snapshot(**self._limits),
            "pending_approval": {"act": action.model_dump(mode="json"), "preview": digest, "decision": "waiting",
                                 "kind": kind},
            **({"darwin_review_trace": trace_call} if trace_call is not None else {}),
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
