"""Run recorded Darwin turns under ACP editor authority."""

import asyncio
import re

from acp import RequestError
from acp.schema import LoadSessionResponse, PromptResponse

from wairu.host.acp import _TURN_ID, EditorTurn, WairuAcp, _invalid, _tool_id
from wairu.host.acp_prompt import prepare_attachments, prompt_caption
from wairu.host.job_access import plain_output
from wairu.repl.command_input import is_credential_command
from wairu.repl.darwin_recovery import resume_recorded_darwin
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.darwin_approval import reviewed_arguments
from wairu.sessions.darwin_recording import latest_interactive_darwin
from wairu.sessions.darwin_stream import DarwinStop
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.response_schema import ResponseSchema, response_failure_text
from wairu.sessions.turn_submissions import validate_prompt


class DarwinEditorTurn(EditorTurn):
    requires_recorded_darwin = True

    def __init__(self, connection, session_id, workspace, read_buffer, *, edit_handoff=False, versioned_edit=False):
        super().__init__(connection, session_id, workspace, read_buffer,
                         edit_handoff=edit_handoff, versioned_edit=versioned_edit)
        self.recording = None
        self.operation = None
        self.response = None
        self.notice = None
        self.reviewed_tools = {}
        self.outcomes = []

    def darwin_turn_started(self, recording):
        self.recording = recording
        if pending := recording.extra.get("pending_approval"):
            if pending["decision"] == "approved":
                act = pending["act"]
                name = act["action"]["name"]
                self.reviewed_tools[name] = _tool_id(recording.writer.id, act["iteration"], name)

    def assistant_message(self, text):
        self.response = text

    def system(self, text):
        self.notice = plain_output(text)

    async def cancel(self):
        if not self.cancel_id:
            await super().cancel()
            if self.operation is not None:
                self.operation.cancel()

    def tool_activity(self, tool_name, arguments, status):
        if identifier := self.reviewed_tools.pop(tool_name, None):
            outcome = "completed" if arguments.get("ok") else "failed"
            self.outcomes.append((identifier, tool_name, outcome))

    async def sync_tools(self):
        outcomes, self.outcomes = self.outcomes, []
        for identifier, name, status in outcomes:
            await self._publish_tool(identifier, name, status)

    async def approve(self, definition, arguments, context=None):
        pending = (self.recording.extra.get("pending_approval") or {}) if self.recording else {}
        if pending.get("decision") != "waiting":
            raise PermissionError("The Darwin editor requires an exact recorded proposal for this approval.")
        saved = pending["act"]
        action = saved["action"]
        if action["name"] != definition.name or reviewed_arguments(action["arguments"], pending) != arguments:
            raise DarwinStop("approval_changed", "The proposal differs from the recorded editor review.")
        identifier = _tool_id(self.recording.writer.id, saved["iteration"], definition.name)
        self.reviewed_tools[definition.name] = identifier
        await self._publish_tool(identifier, definition.name, "pending")
        review = getattr(context, "review_arguments", None) or arguments
        try:
            return await self._permission(identifier, definition, review, getattr(context, "preview", None),
                                          versioned=self.recording.opening.get("editor_handoff") == "versioned")
        except UnsettledTurn as exc:
            raise DarwinStop("approval_changed", str(exc)) from exc


class DarwinAcp(WairuAcp):
    engine = "darwin"
    session_table = "acp_darwin_sessions"
    commands = {
        "recovery": "Inspect the recorded Darwin turn and any unconfirmed request",
        "resume": "Resume the recorded Darwin turn",
        "retry-provider": "Authorize one resend of a saved attempt (/retry-provider TURN_ID NUMBER)",
        "status": "Show offline provider diagnostics (/status providers [INSTANCE])",
    }

    def _require_registered(self, session_id):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            registered = db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?",
                                    (self.session_table,)).fetchone()
            if not registered or not db.execute(
                f"SELECT 1 FROM {self.session_table} WHERE workspace=? AND id=?", (self.workspace, session_id),
            ).fetchone():
                raise RequestError.resource_not_found()

    async def load_session(self, cwd, session_id, mcp_servers=None, additional_directories=None, **kwargs):
        self._check_scope(cwd, additional_directories, mcp_servers)
        if session_id in self.active or session_id in self.loading:
            raise _invalid("Load an idle Darwin editor session")
        self.sessions.discard(session_id)
        self.loading.add(session_id)
        try:
            try:
                await asyncio.to_thread(self._require_registered, session_id)
            except (FileNotFoundError, UninitializedJournal) as exc:
                raise RequestError.resource_not_found() from exc
            turn = await asyncio.to_thread(latest_interactive_darwin, session_id, prefer_pending=True)
            bridge = DarwinEditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
            if turn is not None:
                await self._replay_dialogue(bridge, turn.writer.id)
            await self._command_palette(session_id)
            self.sessions.add(session_id)
            meta = {"wairu.dev/engine": self.engine}
            if turn and turn.pending:
                meta.update(await self._show_recovery(bridge, turn))
            return LoadSessionResponse(field_meta=meta)
        finally:
            self.loading.discard(session_id)

    async def _replay_dialogue(self, bridge, anchor):
        params = {"anchor_turn_id": anchor, "include_darwin": True}
        while True:
            page = await asyncio.to_thread(self.host.call, "conversation.transcript", params)
            for row in page["records"]:
                kind = row["kind"]
                if kind not in {"turn.opened", "turn.closed"}:
                    continue
                text = row["text"]
                if len(text.encode()) != row["text_bytes"]:
                    text = await self._full_text(row["turn_id"], row["seq"])
                await bridge.send_text(text, user=kind == "turn.opened", message_id=f"{row['turn_id']}/{kind}")
            if not page["has_more"]:
                return
            params.update(after_position=page["next_after"], through_position=page["through_position"])

    async def _show_recovery(self, bridge, turn):
        status = turn.status()
        message = f"Darwin turn {turn.writer.id} · {status['state']}."
        if attempt := status["pending_provider_at"]:
            message += f" Attempt {attempt} is unconfirmed. Send `/retry-provider {turn.writer.id} {attempt}` to authorize one resend."
        elif turn.pending:
            if handoff := status.get("pending_editor_handoff"):
                message += f" The reviewed {handoff['tool']} awaits editor acknowledgment."
            elif read := status.get("pending_read_observation"):
                message += f" Saved {read['tool']} result from iteration {read['iteration']}."
            message += " Send `/resume` to continue from the recorded boundary."
        await bridge.send_text(message)
        fields = {"wairu.dev/turnId": turn.writer.id, "wairu.dev/darwinRecovery": status}
        if status.get("pending_editor_handoff"):
            fields["wairu.dev/editorHandoff"] = "editor_handoff_pending"
        return fields

    async def prompt(self, session_id, prompt, **kwargs):
        if self.closing or session_id not in self.sessions or session_id in self.active:
            raise _invalid("Load or create an idle Darwin editor session before prompting")
        try:
            text, attachments = prompt_caption(prompt)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        if is_credential_command(text):
            raise _invalid("Manage provider keys in a local Wairu terminal with /auth.")
        schema = None
        try:
            validate_prompt(text)
            if "wairu.dev/responseSchema" in kwargs:
                schema = ResponseSchema(kwargs["wairu.dev/responseSchema"])
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        fields = text.split()
        command = fields[0] if fields[0].startswith("/") else "/resume" if fields == ["resume"] else None
        if command and attachments:
            raise _invalid("Send ACP commands separately from prompts with attachments")
        if command and (command[1:] not in self.commands or schema is not None):
            raise _invalid("Choose /recovery, /resume, /retry-provider TURN_ID NUMBER or /status providers. "
                           "Schemas belong to fresh prompts.")
        attempt = None
        if command == "/retry-provider":
            if len(fields) != 3 or not _TURN_ID.fullmatch(fields[1]) or not re.fullmatch(r"[1-9][0-9]{0,17}", fields[2]):
                raise _invalid("Use /retry-provider TURN_ID NUMBER from /recovery.")
            attempt = int(fields[2])
        elif command in {"/resume", "/recovery"} and len(fields) != 1:
            raise _invalid(f"Use {command} without arguments.")

        bridge = DarwinEditorTurn(self.connection, session_id, self.workspace, self.read_buffer,
                                  edit_handoff=self.edit_handoff, versioned_edit=self.versioned_edit)
        self.active[session_id] = bridge
        meta = {"wairu.dev/engine": self.engine}
        try:
            if command == "/status":
                return await self._provider_status(bridge, " ".join(fields[1:]))
            turn = await asyncio.to_thread(latest_interactive_darwin, session_id, prefer_pending=True)
            if command and turn is None:
                raise _invalid("There is no recorded Darwin turn in this editor session")
            if attempt is not None and fields[1] != turn.writer.id:
                raise _invalid("Retry must name the recorded Darwin turn in this editor session")
            if command == "/recovery":
                meta.update(await self._show_recovery(bridge, turn))
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if not command and turn and turn.pending:
                raise _invalid("A Darwin turn is pending. Use /recovery or /resume before starting another prompt.")
            images, model_prompt = (), None
            if attachments:
                try:
                    images, model_prompt = await asyncio.to_thread(prepare_attachments, prompt, self.workspace, text)
                except ValueError as exc:
                    raise _invalid(str(exc)) from exc
            if not bridge.cancel_id:
                operation = self._execute(bridge, text, schema, turn if command else None, attempt,
                                          images=images, model_prompt=model_prompt)
                bridge.operation = asyncio.create_task(operation)
                try:
                    await bridge.operation
                except asyncio.CancelledError:
                    if not bridge.cancel_id:
                        raise
                except ValueError as exc:
                    retry = f"/retry-provider {turn.writer.id}" if turn else "/recovery"
                    raise _invalid(str(exc).replace("/resume-turn --retry-provider-at", retry)) from exc
            if bridge.recording is not None:
                meta["wairu.dev/turnId"] = bridge.recording.writer.id
            if bridge.cancel_id:
                return PromptResponse(stop_reason="cancelled", field_meta=meta)
            await bridge.sync_tools()
            return await self._finish_darwin(bridge, meta)
        finally:
            self.active.pop(session_id, None)

    async def _execute(self, bridge, text, schema, recording, attempt, *, images, model_prompt):
        if recording:
            bridge.recording = recording
            if recording.completed is not None and attempt is None:
                return
            bridge.requires_editor_edit_handoff = bool(recording.opening.get("editor_handoff"))
        route = FlyDarwinRoute.from_extra(recording.opening) if recording else None
        session = REPLSession(config_path=self.config, session_id=bridge.session_id, engine="darwin",
                              provider=route.provider if route else None, model=route.model if route else None,
                              response_schema=schema, **self.trace_options)
        try:
            await session.initialize()
            session.attach_ui(bridge)
            if recording:
                bridge.response = await resume_recorded_darwin(session, recording, retry_provider_at=attempt)
            else:
                if images:
                    session.check_draft_image_route(text)
                await session._chat(text, draft_images=images, model_prompt=model_prompt)
        finally:
            session.attach_ui(None)
            await session.cleanup()

    async def _finish_darwin(self, bridge, meta):
        turn = bridge.recording
        if turn is not None:
            # Recover may reload the exact object after acquiring the owner lock.
            await asyncio.to_thread(turn.load)
            if turn.completed is not None:
                result = turn.completed
                text = result["response"]
                if validation := result.get("response_validation"):
                    meta["wairu.dev/responseValidation"] = validation
                    if reason := validation.get("reason"):
                        text = response_failure_text(reason)
                await bridge.send_text(text, message_id=f"{turn.writer.id}/turn.closed")
                if check := result.get("required_check"):
                    meta["wairu.dev/requiredCheck"] = check
                    await bridge.send_verification(turn.writer.id, check)
                reason = "max_tokens" if result.get("output_truncated") else "end_turn"
                return PromptResponse(stop_reason=reason, field_meta=meta)
            if bridge.response or bridge.error_message:
                await bridge.send_text(bridge.response or bridge.error_message)
            meta.update(await self._show_recovery(bridge, turn))
            return PromptResponse(stop_reason="end_turn", field_meta=meta)
        if bridge.response and bridge.response.startswith("Blocked by moderation:"):
            await bridge.send_text(bridge.response)
            return PromptResponse(stop_reason="refusal", field_meta=meta)
        raise RequestError.internal_error({"message": bridge.response or bridge.error_message or bridge.notice
                                            or "No recorded Darwin turn was admitted"})
