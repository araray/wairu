"""Private decision and review receipts for native Darwin proposals."""

import asyncio
from pathlib import Path

from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED, decide_shared_review, make_shared_review
from wairu.sessions.journal import JournalConflict, contract_digest

DEFAULT_EDIT_PREVIEW_BYTES = 65536


def edit_preview_bytes(config: dict, *, default: int = DEFAULT_EDIT_PREVIEW_BYTES) -> int:
    limit = config.get("reviewed_edit_preview_bytes", default)
    if type(limit) is not int or not 0 <= limit <= DEFAULT_EDIT_PREVIEW_BYTES:
        raise ValueError(f"reviewed_edit_preview_bytes must be an integer from 0 to {DEFAULT_EDIT_PREVIEW_BYTES}.")
    return limit


class StaleDarwinFileReview(PermissionError):
    """A previously reviewed file proposal can no longer dispatch."""


def stale_file_review_fields(pending: dict, sequence: int) -> dict:
    if (pending.get("kind") != "file" or pending.get("invalidated")
            or pending.get("decision") not in ("waiting", "approved", "denied")):
        raise ValueError("A stale file outcome requires its original pending review.")
    action = pending["act"]
    return {
        "pending_approval": {**pending, "decision": "denied", "invalidated": True},
        "last_stale_file_review": {
            "sequence": sequence, "tool": action["action"]["name"], "iteration": action["iteration"],
            "previous_decision": pending["decision"],
        },
    }


def reviewed_arguments(arguments: dict, receipt: dict) -> dict:
    """Derive the effective arguments while keeping the native action intact."""
    if correction := receipt.get("path_correction"):
        return {**arguments, "path": correction["path"]}
    return arguments


def _preview_digest(preview) -> str:
    if preview.files:
        return contract_digest({"files": preview.files, "diff": preview.diff})
    return contract_digest({
        "path": preview.path, "before": preview.revision, "after": preview.proposed_revision, "diff": preview.diff,
    })


def recorded_local_shell(tool) -> bool:
    from wairu.sessions.tool_dispatch import _is_builtin_shell

    return (getattr(tool, "name", None) == "run_command" and _is_builtin_shell(tool)
            and tool.execution_target != "remote" and tool.requires_approval and not tool.idempotent)


class DarwinApprovalRecorder:
    def __init__(self, recording, snapshot_limits: dict, *, native_tools=(), shell=None, safe_shell_command=None,
                 coordination_tools=(), recovered_coordination=(), safe_approval_evidence=None, shared_review_bytes=None,
                 native_tool_evidence=None, read_tools=(), question_tools=()):
        self._recording = recording
        self._limits = snapshot_limits
        self._native_tools = frozenset(native_tools)
        self._question_tools = frozenset(question_tools)
        self._read_tools = frozenset(read_tools)
        self._shell = shell
        self._safe_shell_command = safe_shell_command
        self._coordination_tools = frozenset(coordination_tools)
        self._recovered_coordination = frozenset(recovered_coordination)
        self._safe_approval_evidence = safe_approval_evidence
        self._native_tool_evidence = native_tool_evidence
        self._shared_review_bytes = shared_review_bytes

    @property
    def decision(self) -> dict | None:
        return self._recording.extra.get("pending_native_decision")

    def stage_response(self, state, response, attempt: int) -> dict:
        """Join the parsed decision and previous phase state to the provider receipt."""
        from llmcore.agents.cognitive.models import NativeDecisionCheckpoint

        if state is None or not (
            self._native_tools or self._question_tools or self._shell or self._coordination_tools or self._read_tools
        ):
            return {}
        saved = NativeDecisionCheckpoint.from_response(state, response)
        if saved is None or saved.action.name in self._recovered_coordination or not self._recoverable(saved.action):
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
        if action.name in self._coordination_tools or action.name in self._read_tools:
            return self._safe_approval_evidence(action.arguments)
        if action.name in self._question_tools:
            return True
        return action.name in self._native_tools and (
            self._native_tool_evidence is None or self._native_tool_evidence(action.arguments)
        )

    def _shell_text_allowed(self, arguments) -> bool:
        return (arguments.keys() <= {"command", "timeout", "output_tail_lines"}
                and isinstance(command := arguments.get("command"), str) and bool(command) and "\0" not in command
                and all(type(arguments.get(key, 0)) is int for key in ("timeout", "output_tail_lines"))
                and self._safe_shell_command(command))

    def matches_decision(self, state, name, arguments) -> bool:
        if (saved := self.saved_decision()) is None:
            return False
        self._match(state, name, arguments, saved)
        return True

    def retains_read(self, name: str) -> bool:
        return name in self._read_tools

    def pre_tool_fields(self, outcome) -> dict:
        return {"pending_native_decision": {**self.decision, "pre_tool": outcome.receipt_fields()}}

    @property
    def path_correction(self) -> dict | None:
        return (self.pending or self.decision or {}).get("path_correction")

    async def correct_edit_path(self, tool, arguments, suggestion) -> dict | None:
        """Pin an eligible path and diff before the effective call reaches policy."""
        from wairu.sessions.mutation_preview import bind_mutation_revision, compute_mutation_preview

        saved = self.path_correction
        if saved is not None and saved["path"] != suggestion:
            self._stale_file_review("The saved patch path correction is stale. Inspect the worktree.")
        if suggestion is None:
            return None
        effective = {**arguments, "path": suggestion}
        preview = await asyncio.to_thread(compute_mutation_preview, tool.name, effective, definition=tool)
        if (preview is None or preview.error or preview.is_creation or preview.failed_edits
                or preview.proposed_revision in (None, preview.revision)):
            if saved is not None:
                self._stale_file_review("The saved patch preview is stale. Inspect the worktree.")
            return None
        try:
            bind_mutation_revision(effective, preview)
        except ValueError:
            if saved is not None:
                self._stale_file_review("The saved patch preview is stale. Inspect the worktree.")
            return None
        correction = {"path": suggestion, "preview": _preview_digest(preview)}
        if saved is None:
            await self._save({"pending_native_decision": {**self.decision, "path_correction": correction}})
        elif saved != correction:
            self._stale_file_review("The saved patch preview is stale. Inspect the worktree.")
        return effective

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

    @property
    def recoverable_file_review(self) -> bool:
        return self._recording.can_invalidate_file_review and (self.pending or {}).get("kind") == "file"

    async def invalidate_file_review(self) -> None:
        await self._save(stale_file_review_fields(self.pending, self._recording.writer.tail + 1))

    def saved_action(self):
        if pending := self.pending:
            from llmcore.agents.cognitive.models import ActResumeCheckpoint

            saved = ActResumeCheckpoint.model_validate(pending["act"])
            if pending.get("kind") == "shell" and (saved.action.name != "run_command" or not self._recoverable(saved.action)):
                raise ValueError("The saved Darwin shell command cannot be reviewed under the current tool policy.")
            if (pending.get("kind") == "file" and self._native_tool_evidence is not None
                    and (saved.action.name not in self._native_tools or not self._recoverable(saved.action))):
                raise ValueError("The saved Darwin file edit cannot be reviewed under the current tool policy.")
            if pending.get("kind") == "coordination" and (
                saved.action.name not in self._coordination_tools or not self._recoverable(saved.action)
            ):
                raise ValueError("The saved Darwin coordination proposal cannot be reviewed under the current tool policy.")
            return saved
        return None

    def matches(self, state, name, arguments, *, effective=False):
        if not (saved := self.saved_action()):
            return False
        self._match(state, name, arguments, saved, self.pending if effective else None)
        return True

    @staticmethod
    def _match(state, name, arguments, saved, receipt=None):
        from wairu.sessions.darwin_stream import DarwinStop

        current = getattr(state, "current_iteration", None)
        proposed = getattr(getattr(current, "think_output", None), "proposed_action", None)
        expected = reviewed_arguments(saved.action.arguments, receipt) if receipt is not None else saved.action.arguments
        if (current is None or current.iteration_number != saved.iteration or proposed != saved.action
                or (name, arguments) != (saved.action.name, expected)):
            raise DarwinStop("approval_changed", "The current proposal does not match the saved review.")

    async def prepare(self, state, name, arguments, preview) -> str:
        if preview is not None and (advice := self._recording.opening.get("participant_guidance")):
            from wairu.sessions.batch_patch import PATCH_FILES
            from wairu.sessions.participant_guidance import participant_patch_manifest_allowed

            if name != PATCH_FILES or not participant_patch_manifest_allowed(getattr(preview, "files", None), advice):
                if self.recoverable_file_review and self.matches(state, name, arguments, effective=True):
                    raise StaleDarwinFileReview("The approved patch targets changed.")
                raise PermissionError("Patch targets must be explicitly selected by the owner with --edit.")
        return await self._prepare(state, name, arguments, _preview_digest(preview), kind="file", preview=preview)

    async def prepare_coordination(self, state, name, arguments, review, scope, routes) -> str:
        if name not in self._coordination_tools or not self._safe_approval_evidence(arguments, review):
            raise PermissionError("The coordination proposal cannot be saved for approval. Remove any credential values.")
        digest = contract_digest({"review": review, "scope": scope, "routes": routes})
        return await self._prepare(state, name, arguments, digest, kind="coordination", coordination_review=review)

    def capture_automatic_coordination(self, state, name, arguments):
        """Bind the action and its pre-ACT state for a live automatic grant."""
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        if not self._safe_approval_evidence(arguments):
            raise PermissionError("The automatic Council proposal contains a credential value.")
        saved = ActResumeCheckpoint.capture(state)
        self._match(state, name, arguments, saved)
        return saved, state.to_resume_snapshot(**self._limits)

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
        decision = await self._prepare(state, tool.name, arguments, digest, kind="shell", shell_review=review)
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
            message = {
                "file": "The saved patch preview is stale. Inspect the worktree before continuing.",
                "shell": "The saved shell review is stale. Inspect the workspace and execution profile before continuing.",
                "coordination": "The saved coordination review changed. Inspect its scope and routes before continuing.",
            }[kind]
            if kind == "file":
                self._stale_file_review(message)
            raise DarwinStop("approval_changed", message)

    def _stale_file_review(self, message):
        from wairu.sessions.darwin_stream import DarwinStop

        if self.recoverable_file_review:
            raise StaleDarwinFileReview(message)
        raise DarwinStop("approval_changed", message)

    async def _prepare(self, state, name, arguments, digest, *, kind, preview=None, shell_review=None,
                       coordination_review=None) -> str:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        from wairu.sessions.darwin_stream import DarwinStop, current_darwin_tool_link

        trace_call = current_darwin_tool_link(self._recording.writer.id)
        if self.matches(state, name, arguments, effective=True):
            self._require_review(kind, digest)
            shared = self.pending.get("shared_review")
            if shared:
                await self._adopt_shared_decision(shared["review_id"])
            if (self.pending["decision"] != "denied" and trace_call is not None
                    and trace_call != self._recording.extra.get("darwin_review_trace")):
                extra = {"darwin_review_trace": trace_call}
                try:
                    await self._recording.checkpoint(session_id=self._recording.session_id, extra=extra)
                except JournalConflict:
                    if not shared or not await self._adopt_shared_decision(shared["review_id"]):
                        raise DarwinStop("approval_changed", "The saved Darwin review changed during recovery.") from None
                    if self.pending["decision"] == "approved":
                        await self._save(extra)
                except Exception as exc:
                    raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin approval receipt.") from exc
            return self.pending["decision"]

        action = ActResumeCheckpoint.capture(state)
        decision = self.decision or {}
        if (name, arguments) != (action.action.name, reviewed_arguments(action.action.arguments, decision)):
            raise DarwinStop("approval_changed", "The native proposal differs from the validated Darwin action.")
        correction = decision.get("path_correction")
        if correction is not None and (kind != "file" or digest != correction["preview"]):
            raise DarwinStop("approval_changed", "The saved patch preview is stale. Inspect the worktree.")
        patch_images = preview.files if preview is not None and self._recording.workspace_grouped_patches else None
        share_allowed = (preview is None or not preview.files or (
            self._recording.repl_grouped_patches and self._safe_approval_evidence is not None
            and self._safe_approval_evidence(arguments, preview.diff)
        ))
        shared = (make_shared_review(self._recording.writer, name, arguments, digest, preview, shell_review,
                                     self._shared_review_bytes, coordination_review=coordination_review)
                  if self._shared_review_bytes is not None and share_allowed else None)
        retained = None
        limit = edit_preview_bytes(self._recording.opening.get("darwin_config", {}), default=0)
        check = self._native_tool_evidence or self._safe_approval_evidence
        if (kind == "file" and preview is not None and not preview.error and isinstance(preview.diff, str)
                and limit and len(preview.diff.encode("utf-8")) <= limit
                and check is not None and check({"arguments": arguments, "diff": preview.diff})):
            files = preview.files or [{"path": preview.path, "before": preview.revision, "after": preview.proposed_revision}]
            if all(Path(file["path"]).is_relative_to(self._recording.writer.workspace) for file in files):
                retained = {"files": files, "diff": preview.diff}
        await self._save({
            "state": state.to_resume_snapshot(**self._limits),
            "pending_approval": {"act": action.model_dump(mode="json"), "preview": digest, "decision": "waiting",
                                 "kind": kind, **({"path_correction": correction} if correction is not None else {}),
                                 **({"patch_images": patch_images} if patch_images else {}),
                                 **({"reviewed_edit": retained} if retained is not None else {}),
                                 **({"shared_review": shared} if shared is not None else {})},
            **({"darwin_review_trace": trace_call} if trace_call is not None else {}),
            **({"pending_native_decision": None} if self.decision else {}),
        })
        return "waiting"

    async def decide(self, prompt) -> bool:
        """Use one journal decision for the local prompt and companion."""
        shared = (self.pending or {}).get("shared_review")
        if shared is None:
            approved = await prompt()
            if self.pending and (self.pending.get("kind") == "coordination" or self.pending.get("patch_images")
                                 or self._recording.opening.get("editor_buffer_guard")):
                await self._save({"pending_approval": {**self.pending, "decision": "approved" if approved else "denied"}})
            return approved
        from wairu.sessions.darwin_stream import DarwinStop

        review_id = shared["review_id"]
        if await self._adopt_shared_decision(review_id):
            return self.pending["decision"] == "approved"
        writer = self._recording.writer
        task = asyncio.create_task(prompt())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.1)
                if await self._adopt_shared_decision(review_id):
                    return self.pending["decision"] == "approved"
                if done:
                    try:
                        await asyncio.to_thread(decide_shared_review, writer.journal, writer.workspace,
                                                writer.id, review_id, task.result())
                    except JournalConflict:
                        pass  # A companion may have committed while the prompt was open.
                    if await self._adopt_shared_decision(review_id):
                        return self.pending["decision"] == "approved"
                    raise DarwinStop("approval_changed", "The Darwin review no longer has a matching decision.")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _adopt_shared_decision(self, review_id) -> bool:
        if review_id in self._recording.shared_review_decisions:
            return True
        from wairu.sessions.darwin_stream import DarwinStop

        writer = self._recording.writer
        events = await asyncio.to_thread(writer.journal.events, writer.workspace, writer.category, writer.id,
                                         after=writer.tail, limit=1)
        if not events:
            return False
        event = events[0]
        if event["kind"] != DARWIN_REVIEW_DECIDED or event["body"].get("review_id") != review_id:
            raise DarwinStop("approval_changed", "The shared Darwin review boundary changed.")
        self._recording.apply_receipt(event)
        return True

    async def deny(self, state, name, arguments) -> None:
        if self.matches(state, name, arguments, effective=True) and self.pending["decision"] != "denied":
            await self._save({"pending_approval": {**self.pending, "decision": "denied"}})

    async def _save(self, extra: dict) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        try:
            await self._recording.checkpoint(session_id=self._recording.session_id, extra=extra)
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin approval receipt.") from exc
