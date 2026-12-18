"""Run recorded Darwin turns under ACP editor authority."""

import asyncio
import json
import re
from collections import Counter
from uuid import uuid4

from acp import RequestError
from acp.schema import LoadSessionResponse, PromptResponse

from wairu.host.acp import _TURN_ID, EditorTurn, WairuAcp, _invalid, _tool_id
from wairu.host.acp_darwin_activity import CAPABILITY as ACTIVITY_CAPABILITY, DarwinEditorActivity
from wairu.host.acp_prompt import prepare_attachments, prompt_caption
from wairu.host.acp_questions import BACKGROUND_ADDRESS, background_address, background_page_cursors, background_page_token
from wairu.host.job_access import plain_output
from wairu.repl.command_input import is_credential_command
from wairu.sessions.background_questions import ConversationQuestions, background_answer_text, next_background_followup
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.darwin_approval import reviewed_arguments
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.darwin_recording import find_darwin_recording, latest_interactive_darwin
from wairu.sessions.darwin_steering import DARWIN_STEER_METHOD
from wairu.sessions.darwin_stream import DarwinStop
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_digest
from wairu.sessions.response_schema import ResponseSchema, response_failure_text
from wairu.sessions.turn_steering import queue_steering, steering_receipts
from wairu.sessions.turn_submissions import validate_prompt
from wairu.sessions.user_questions import describe_question, parse_question_command, resolve_question


class DarwinEditorTurn(EditorTurn):
    requires_recorded_darwin = True

    def __init__(self, connection, session_id, workspace, read_buffer, *, edit_handoff=False, versioned_edit=False,
                 activity_notices=False, activity_position=None, elicit_form=False):
        super().__init__(connection, session_id, workspace, read_buffer,
                         edit_handoff=edit_handoff, versioned_edit=versioned_edit, elicit_form=elicit_form)
        self.recording = None
        self.operation = None
        self.response = None
        self.notice = None
        self.activity_notices = activity_notices
        self.activity_position = activity_position
        self.activity = None
        self.activity_observer = None

    def darwin_turn_started(self, recording):
        self.recording = recording
        self.activity = DarwinEditorActivity(self, recording, self.activity_position)
        self.activity_position = self.activity.position
        recording.commit_event = self.activity.changed
        self.activity.changed.set()
        self.activity_observer = asyncio.create_task(self.activity.follow())

    async def replay_activity(self, recording, *, parked):
        replay = DarwinEditorActivity(self, recording)
        await replay.sync(through=recording.writer.tail, historical=True, parked=parked)
        self.activity_position = replay.position

    async def prompt_question(self, question):
        if self.elicit_form and self.activity is not None:
            await self.activity.sync()
        return await super().prompt_question(question)

    async def finish_activity(self):
        if self.activity_observer is not None:
            self.recording.commit_event = None
            self.activity.stop()
            await self.activity_observer
            self.activity_observer = None
            await self.activity.sync(parked=True)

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
        # The REPL callback is synchronous. Editor cards use committed receipts instead.
        pass

    async def sync_tools(self):
        if self.activity is not None:
            await self.activity.sync()

    async def approve(self, definition, arguments, context=None):
        pending = (self.recording.extra.get("pending_approval") or {}) if self.recording else {}
        if pending.get("decision") != "waiting":
            raise PermissionError("The Darwin editor requires an exact recorded proposal for this approval.")
        saved = pending["act"]
        action = saved["action"]
        if action["name"] != definition.name or reviewed_arguments(action["arguments"], pending) != arguments:
            raise DarwinStop("approval_changed", "The proposal differs from the recorded editor review.")
        identifier = _tool_id(self.recording.writer.id, saved["iteration"], definition.name)
        await self.sync_tools()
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
    activity_notices = False
    commands = {
        "answer": "Answer a recorded Darwin question (/answer ID TEXT or form JSON)",
        "archive": "Close the reviewed interrupted turn (/archive TURN_ID SEQUENCE)",
        "archive-review": "Review the settled dialogue and outstanding effects before archiving",
        "choose": "Answer with a published choice (/choose ID CHOICE)",
        "question": "Inspect a background question (/question ADDRESS)",
        "questions": "List this session's background question windows",
        "recovery": "Inspect the recorded Darwin turn and any unconfirmed request",
        "resume": "Resume the recorded Darwin turn",
        "retry-provider": "Authorize one resend of a saved attempt (/retry-provider TURN_ID NUMBER)",
        "status": "Show offline provider diagnostics (/status providers [INSTANCE])",
        "withdraw": "Close an unanswered background window (/withdraw ADDRESS)",
    }

    async def initialize(self, protocol_version, client_capabilities=None, **kwargs):
        result = await super().initialize(protocol_version, client_capabilities, **kwargs)
        result.agent_capabilities.field_meta[DARWIN_STEER_METHOD] = 1
        if client_capabilities and (session := client_capabilities.session) and session.notices is not None:
            version = (client_capabilities.field_meta or {}).get(ACTIVITY_CAPABILITY)
            if type(version) is int and version == 1:
                self.activity_notices = True
                result.agent_capabilities.field_meta[ACTIVITY_CAPABILITY] = version
        return result

    async def ext_method(self, method, params):
        if method != DARWIN_STEER_METHOD:
            return await super().ext_method(method, params)
        if not isinstance(params, dict) or set(params) - {"_meta"} != {"sessionId", "turnId", "commandId", "at", "text"}:
            raise _invalid("Supply sessionId, turnId, commandId, at and text for Darwin steering.")
        session, turn, at = params["sessionId"], params["turnId"], params["at"]
        if self.closing or not isinstance(session, str) or session not in self.sessions:
            raise _invalid("Load the owning Darwin editor session before steering.")
        if not isinstance(turn, str) or not _TURN_ID.fullmatch(turn) or type(at) is not int or not 1 <= at < 2**63:
            raise _invalid("Steering requires the full turn ID and a reviewed journal sequence.")
        if (bridge := self.active.get(session)) and bridge.cancel_id:
            raise _invalid("The editor is stopping this turn. Refresh /recovery before steering.")
        try:
            return await asyncio.to_thread(queue_steering, self.journal, self.workspace, turn, params["commandId"], at,
                                           params["text"], editor_parent=session)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc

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
        self.replayed_tools.pop(session_id, None)
        self.loading.add(session_id)
        try:
            try:
                await asyncio.to_thread(self._require_registered, session_id)
            except (FileNotFoundError, UninitializedJournal) as exc:
                raise RequestError.resource_not_found() from exc
            turn = await asyncio.to_thread(latest_interactive_darwin, session_id, prefer_pending=True)
            bridge = DarwinEditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
            if turn is not None:
                await self._replay_dialogue(bridge, turn)
                if turn.pending and bridge.activity_position is not None:
                    self.replayed_tools[session_id] = bridge.activity_position
            await self._command_palette(session_id)
            self.sessions.add(session_id)
            meta = {"wairu.dev/engine": self.engine}
            if turn and turn.pending:
                meta.update(await self._show_recovery(bridge, turn))
            elif turn and (steering := await self._steering_receipts(turn)):
                meta[DARWIN_STEER_METHOD] = steering
            return LoadSessionResponse(field_meta=meta)
        finally:
            self.loading.discard(session_id)

    async def _replay_dialogue(self, bridge, turn):
        anchor = turn.writer.id
        editor = turn.opening.get("editor_buffer_guard") is True
        params = {"anchor_turn_id": anchor, "include_darwin": True}
        while True:
            page = await asyncio.to_thread(self.host.call, "conversation.transcript", params)
            for row in page["records"]:
                kind = row["kind"]
                if editor and row["turn_id"] == anchor and kind in {"turn.closed", "turn.archived"}:
                    await bridge.replay_activity(turn, parked=True)
                for entry in row.get("steering", ()):
                    await bridge.send_steering(row["turn_id"], entry["command_id"], entry["text"])
                if kind == "turn.archived" and row.get("engine") == self.engine:
                    await bridge.send_text("Darwin turn archived. Its recorded effects remain in the workspace.",
                                           message_id=f"{row['turn_id']}/{kind}")
                    continue
                if kind not in {"turn.opened", "turn.closed"}:
                    continue
                text = row["text"]
                if len(text.encode()) != row["text_bytes"]:
                    text = await self._full_text(row["turn_id"], row["seq"])
                if row.get("background_reply"):
                    text = background_answer_text(text)
                await bridge.send_text(text, user=kind == "turn.opened", message_id=f"{row['turn_id']}/{kind}")
            if not page["has_more"]:
                if editor and bridge.activity_position is None:
                    running = await asyncio.to_thread(self._darwin_coordinator(bridge.session_id).claimed)
                    await bridge.replay_activity(turn, parked=not running)
                return
            params.update(after_position=page["next_after"], through_position=page["through_position"])

    async def _show_recovery(self, bridge, turn):
        from wairu.sessions.darwin_verifier_job import pending_verifier_job_status
        from wairu.sessions.foreground_jobs import format_foreground_job

        status = turn.status()
        verifier = await asyncio.to_thread(pending_verifier_job_status, turn)
        status.update(verifier)
        message = f"Darwin turn {turn.writer.id} · {status['state']}."
        if pause := status.get("paused"):
            message += f" Paused by a companion at journal #{pause['sequence']}."
        if saved := status.get("shared_provider_retry"):
            message += f" Resend for attempt {saved['attempt']} authorized at journal #{saved['sequence']}. Send `/resume` to continue."
        elif attempt := status["pending_provider_at"]:
            message += f" Attempt {attempt} is unconfirmed. Send `/retry-provider {turn.writer.id} {attempt}` to authorize one resend."
        elif turn.pending:
            if handoff := status.get("pending_editor_handoff"):
                message += f" The reviewed {handoff['tool']} awaits editor acknowledgment."
            elif read := status.get("pending_read_observation"):
                message += f" Saved {read['tool']} result from iteration {read['iteration']}."
            message += " Send `/resume` to continue from the recorded boundary."
        if turn.pending:
            message += " Send `/archive-review` to inspect closing this turn."
        if steering := await self._steering_receipts(turn):
            amounts = Counter(item["state"] for item in steering)
            message += " Steering · " + " · ".join(f"{count} {state}" for state, count in sorted(amounts.items())) + "."
            status["steering"] = steering
        await bridge.send_text(message)
        if job := verifier.get("verifier_job_id"):
            await bridge.send_text(format_foreground_job(job, verifier.get("verifier_job_observation")))
        if question := turn.pending_question:
            if "questions" in question:
                token = question["question_id"][:12]
                lines = [f"Darwin question form {token}"]
                for item in question["questions"]:
                    choices = ", ".join(f"{option['id']} = {option['label']}" for option in item["choices"])
                    lines.append(f"{item['id']} · {item['question']}" + (f" · {choices}" if choices else ""))
                lines.append(f'Use /answer {token} {{"answers":[{{"id":"ITEM","answer":{{"choice_id":"CHOICE"}}}}]}} '
                             "with one answer per item, then /resume.")
                await bridge.send_text("\n".join(lines))
            else:
                await bridge.send_text(describe_question(question) + "\nSend /resume after answering.")
        fields = {"wairu.dev/turnId": turn.writer.id, "wairu.dev/darwinRecovery": status}
        if status.get("pending_editor_handoff"):
            fields["wairu.dev/editorHandoff"] = "editor_handoff_pending"
        return fields

    async def _answer_darwin_question(self, bridge, turn, text):
        question = turn.pending_question
        if not question or not turn.opening.get("editor_buffer_guard"):
            raise _invalid("Use /recovery to inspect a pending question in this editor session.")
        form = "questions" in question
        try:
            if form:
                command, token, payload = text.split(maxsplit=2)
                if command != "/answer" or token != question["question_id"][:12]:
                    raise ValueError("Use /answer with the form ID and its complete JSON answer list.")
                answer = json.loads(payload)
            else:
                answer = parse_question_command(question, text)
            writer = turn.writer
            receipt = await asyncio.to_thread(
                resolve_question, writer.journal, writer.workspace, writer.id, writer.parent,
                question["question_id"], question["sequence"], command_id=uuid4().hex, answer=answer, form=form,
                background="answer_window_seconds" in question, darwin=True,
            )
        except (ValueError, JournalConflict, RecursionError) as exc:
            raise _invalid(str(exc)) from exc
        await bridge.send_text(f"Answer recorded at journal #{receipt['sequence']}. Send /resume to continue.")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/question": receipt})

    async def _darwin_background_command(self, bridge, command, parts):
        store = ConversationQuestions(self.journal, self.workspace, bridge.session_id)
        if command in ("/answer", "/question"):
            response = await self._background_command(bridge, command[1:], parts, store=store)
            return response if response is not None else await self._background_acknowledgment(bridge)
        if command == "/withdraw":
            if len(parts) != 2 or not (match := BACKGROUND_ADDRESS.fullmatch(parts[1])):
                raise _invalid("Use /withdraw TURN_ID/QUESTION_ID@REVISION")
            try:
                turn, question_id, revision = match.groups()
                question = await asyncio.to_thread(store.read, turn, question_id)
                if question["at"] != int(revision):
                    raise ValueError("The question revision changed. Use /questions to inspect it.")
                command_id = contract_digest({"session": bridge.session_id, "withdraw": parts[1]})[:32]
                receipt = await asyncio.to_thread(store.withdraw, question, command_id)
            except (OSError, ValueError, JournalConflict) as exc:
                raise _invalid(str(exc)) from exc
            await bridge.send_text("Background question withdrawn.")
            return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/backgroundQuestion": receipt})

        scope = {"workspace": self.workspace, "parent": bridge.session_id}
        try:
            if len(parts) == 1:
                after, through = 0, None
            elif len(parts) == 3 and parts[1] == "page":
                after, through = background_page_cursors(scope, parts[2])
            else:
                raise ValueError("Use /questions or /questions page CURSOR")
            page = await asyncio.to_thread(store.page, after=after, through=through)
        except (OSError, ValueError, JournalConflict) as exc:
            raise _invalid(str(exc)) from exc
        entries = ([page["foreground"]] if page["foreground"] else []) + page["questions"]
        lines = [f"{row['title']} · /question {background_address(row)}" for row in entries]
        if page["next_after"] is not None:
            cursor = background_page_token(scope, page["next_after"], page["through"])
            page["next_cursor"] = cursor
            lines.append(f"/questions page {cursor}")
        await bridge.send_text("\n".join(lines) if lines else "No open background questions in this session.")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/backgroundQuestions": page})

    async def _steering_receipts(self, turn):
        if turn.opening.get("darwin_steering") != 1:
            return []
        writer = turn.writer
        return await asyncio.to_thread(steering_receipts, writer.journal, writer.workspace, writer.id)

    def _darwin_coordinator(self, session_id):
        return DarwinVerifierReceipts(session_id, journal=self.journal, workspace=self.workspace).writer

    async def _inspect_archive(self, bridge, turn):
        review = None
        if turn is not None and turn.pending and turn.opening.get("editor_buffer_guard"):
            writer = turn.writer
            source, owner = await asyncio.gather(
                asyncio.to_thread(read_dialogue, writer.journal, writer.workspace, writer.parent,
                                  limit=1, before_turn=writer.id),
                asyncio.to_thread(self._darwin_coordinator(bridge.session_id).claimed),
            )
            status = turn.status()
            checks = ("pending_provider_at", "pending_verifier", "pending_tool_hook", "pending_editor_handoff",
                      "pending_approval", "pending_file_observation", "pending_shell_observation",
                      "pending_coordination_observation")
            outstanding = {key: status[key] for key in checks if status.get(key)}
            if turn.extra.get("session_start") == "started":
                outstanding["session_start"] = "unknown"
            review = {
                "engine": self.engine, "turn_id": writer.id, "state": "open", "sequence": writer.tail,
                "owner_active": owner,
                "settled_prefix": {key: source[0][key] for key in ("turn_id", "sequence")} if source else None,
                "effect_counts": dict(Counter(effect["state"] for effect in turn.native_effects.values())),
                "outstanding": outstanding,
            }
            lines = [f"Darwin turn {writer.id} · journal #{writer.tail}."]
            if prefix := review["settled_prefix"]:
                lines.append(f"Settled dialogue through {prefix['turn_id']} #{prefix['sequence']}.")
            else:
                lines.append("No earlier settled Darwin dialogue.")
            if counts := review["effect_counts"]:
                lines.append("Recorded effects · " + " · ".join(f"{count} {state}" for state, count in sorted(counts.items())))
            if attempt := status["pending_provider_at"]:
                lines.append(f"Provider attempt {attempt} is unconfirmed.")
            if status["pending_verifier"]:
                lines.append("The required check outcome is unknown.")
            if "session_start" in outstanding:
                lines.append("The session startup hook outcome is unknown.")
            if hook := status.get("pending_tool_hook"):
                lines.append(f"The {hook['phase']} hook outcome for {hook['tool']} is unknown.")
            if handoff := status.get("pending_editor_handoff"):
                lines.append(f"The editor's {handoff['tool']} acknowledgment is pending.")
            if approval := status.get("pending_approval"):
                lines.append(f"Approval for {approval['tool']} · {approval['decision']}.")
            if status.get("pending_file_observation") or status.get("pending_shell_observation"):
                lines.append("A recorded workspace effect awaits observation.")
            if coordination := status.get("pending_coordination_observation"):
                lines.append(f"The {coordination['tool']} result awaits observation.")
            lines.append("Archiving preserves workspace effects and leaves uncertain outcomes unresolved.")
            if owner:
                lines.append("The coordinator is active. Cancel the turn or wait for it to stop, then review again.")
            else:
                lines.append(f"Send `/archive {writer.id} {writer.tail}` to close this turn.")
        elif turn is not None and turn.pending:
            lines = ["This Darwin turn was opened in the terminal. Use its /recovery command to review the archive."]
        else:
            lines = ["There is no pending Darwin turn to archive in this editor session."]
        await bridge.send_text("\n".join(lines))
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/turnArchive": review})

    async def _archive_darwin(self, bridge, turn_id, at):
        try:
            with self._darwin_coordinator(bridge.session_id).claim():
                turn = await asyncio.to_thread(find_darwin_recording, turn_id, journal=self.journal,
                                               workspace=self.workspace, include_interactive=True)
                if turn is None or turn.writer.parent != bridge.session_id:
                    raise ValueError("Choose the Darwin turn from this editor session's /archive-review.")
                await asyncio.to_thread(turn.load)
                writer = turn.writer
                if not turn.opening.get("editor_buffer_guard"):
                    raise ValueError("Choose the Darwin turn from this editor session's /archive-review.")
                replayed = turn.abandoned and writer.tail == at + 1
                if not replayed:
                    if not turn.pending or writer.tail != at:
                        raise ValueError("The reviewed Darwin journal position changed. Run /archive-review again.")
                    await turn.abandon(turn.cursor)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        review = {"engine": self.engine, "turn_id": turn_id, "state": "archived", "sequence": writer.tail}
        if replayed:
            await bridge.send_text(f"Darwin archive already recorded at journal #{writer.tail}.")
        else:
            self.replayed_tools.pop(bridge.session_id, None)
            await bridge.send_text("Darwin turn archived. Its recorded effects remain in the workspace.",
                                   message_id=f"{turn_id}/turn.archived")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/turnArchive": review})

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
        command = fields[0] if fields[0].startswith("/") else None
        if command is None:
            name = fields[0]
            if (len(fields) == 1 and name in {"archive-review", "recovery", "resume"}) or (
                len(fields) == 3 and name in {"archive", "retry-provider"} and _TURN_ID.fullmatch(fields[1])
            ) or name in {"questions", "question", "withdraw"} or (
                name == "answer" and len(fields) > 1 and BACKGROUND_ADDRESS.fullmatch(fields[1])
            ):
                command = f"/{name}"
        if command and attachments:
            raise _invalid("Send ACP commands separately from prompts with attachments")
        if command and (command[1:] not in self.commands or schema is not None):
            raise _invalid("Use a command from the Darwin editor palette. "
                           "Schemas belong to fresh prompts.")
        attempt = None
        if command == "/retry-provider":
            if len(fields) != 3 or not _TURN_ID.fullmatch(fields[1]) or not re.fullmatch(r"[1-9][0-9]{0,17}", fields[2]):
                raise _invalid("Use /retry-provider TURN_ID NUMBER from /recovery.")
            attempt = int(fields[2])
        elif command == "/archive":
            if len(fields) != 3 or not _TURN_ID.fullmatch(fields[1]) or not re.fullmatch(r"[1-9][0-9]{0,17}", fields[2]):
                raise _invalid("Use /archive TURN_ID SEQUENCE from /archive-review.")
        elif command in {"/resume", "/recovery", "/archive-review"} and len(fields) != 1:
            raise _invalid(f"Use {command} without arguments.")

        bridge = DarwinEditorTurn(self.connection, session_id, self.workspace, self.read_buffer,
                                  edit_handoff=self.edit_handoff, versioned_edit=self.versioned_edit,
                                  activity_notices=self.activity_notices, activity_position=self.replayed_tools.get(session_id),
                                  elicit_form=self.elicit_form)
        self.active[session_id] = bridge
        meta = {"wairu.dev/engine": self.engine}
        try:
            if command == "/status":
                return await self._provider_status(bridge, " ".join(fields[1:]))
            if command == "/archive":
                return await self._archive_darwin(bridge, fields[1], int(fields[2]))
            if command in ("/questions", "/question", "/withdraw") or (
                command == "/answer" and len(fields) > 1 and BACKGROUND_ADDRESS.fullmatch(fields[1])
            ):
                return await self._darwin_background_command(bridge, command, text.split(maxsplit=2))
            turn = await asyncio.to_thread(latest_interactive_darwin, session_id, prefer_pending=True)
            if command == "/archive-review":
                return await self._inspect_archive(bridge, turn)
            if command and turn is None:
                raise _invalid("There is no recorded Darwin turn in this editor session")
            if command in ("/answer", "/choose"):
                return await self._answer_darwin_question(bridge, turn, text)
            if attempt is not None and fields[1] != turn.writer.id:
                raise _invalid("Retry must name the recorded Darwin turn in this editor session")
            if command == "/recovery":
                meta.update(await self._show_recovery(bridge, turn))
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            background_reply = None
            if command == "/resume" and turn and not turn.pending:
                background_reply = await asyncio.to_thread(next_background_followup, self.journal, self.workspace,
                                                           session_id, engine="darwin")
            if command and turn.abandoned and background_reply is None:
                raise _invalid("This Darwin turn is archived. Send a fresh prompt to continue the conversation.")
            if not command and turn and turn.pending:
                raise _invalid("A Darwin turn is pending. Use /recovery, /resume or /archive-review.")
            images, model_prompt = (), None
            if attachments:
                try:
                    images, model_prompt = await asyncio.to_thread(prepare_attachments, prompt, self.workspace, text)
                except ValueError as exc:
                    raise _invalid(str(exc)) from exc
            if not bridge.cancel_id:
                operation = self._execute(bridge, text, schema, turn if command else None, attempt,
                                          images=images, model_prompt=model_prompt, background_reply=background_reply)
                bridge.operation = asyncio.create_task(operation)
                try:
                    await bridge.operation
                except asyncio.CancelledError:
                    if not bridge.cancel_id:
                        raise
                except ValueError as exc:
                    retry = f"/retry-provider {turn.writer.id}" if turn else "/recovery"
                    raise _invalid(str(exc).replace("/resume-turn --retry-provider-at", retry)) from exc
                finally:
                    await bridge.finish_activity()
                    if bridge.activity is not None:
                        if bridge.recording.pending:
                            self.replayed_tools[session_id] = bridge.activity_position
                        else:
                            self.replayed_tools.pop(session_id, None)
            if bridge.recording is not None:
                meta["wairu.dev/turnId"] = bridge.recording.writer.id
            if bridge.cancel_id:
                return PromptResponse(stop_reason="cancelled", field_meta=meta)
            return await self._finish_darwin(bridge, meta)
        finally:
            self.active.pop(session_id, None)

    async def _execute(self, bridge, text, schema, recording, attempt, *, images, model_prompt, background_reply=None):
        if background_reply is not None:
            recording = None
        if recording:
            bridge.recording = recording
            if recording.completed is not None and attempt is None:
                return
            bridge.requires_editor_edit_handoff = bool(recording.opening.get("editor_handoff"))
        from wairu.repl.session import REPLSession

        route = FlyDarwinRoute.from_extra(recording.opening) if recording else None
        session = REPLSession(config_path=self.config, session_id=bridge.session_id, engine="darwin",
                              provider=route.provider if route else None, model=route.model if route else None,
                              response_schema=schema, **self.trace_options)
        try:
            await session.initialize()
            session.attach_ui(bridge)
            if background_reply is not None:
                if not session.accepts_background_replies:
                    raise ValueError("Enable background questions in the recorded Darwin profile to resume this answer.")
                await session.accept_attached_prompt(background_reply)
                if bridge.recording is not None and bridge.recording.opening.get("background_reply"):
                    await bridge.send_text(background_answer_text(background_reply.text), user=True,
                                           message_id=f"{bridge.recording.writer.id}/turn.opened")
            elif recording:
                from wairu.repl.darwin_recovery import resume_recorded_darwin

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
                if steering := await self._steering_receipts(turn):
                    meta[DARWIN_STEER_METHOD] = steering
                    tail = turn.writer.tail
                    page = await asyncio.to_thread(self.host.call, "session.transcript", {
                        "turn_id": turn.writer.id, "after_seq": tail - 1, "through_seq": tail, "limit": 1,
                    })
                    for entry in page["records"][0].get("steering", ()):
                        await bridge.send_steering(turn.writer.id, entry["command_id"], entry["text"])
                    if missed := sum(item["state"] != "delivered" for item in steering):
                        await bridge.send_text(f"{missed} steering correction(s) did not reach a completed model request.")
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
