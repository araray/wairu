"""ACP v1 adapter for Wairu's recorded Lite sessions."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from base64 import b64decode
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from acp import RequestError, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AvailableCommand,
    AvailableCommandsUpdate,
    ContentToolCallContent,
    ElicitationFormSessionMode,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)

from wairu import __version__
from wairu.host.acp_questions import (
    elicitation_answer,
    elicitation_schema,
    question_address,
    question_notice,
)
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.plugins.text_edits import byte_revision, file_revision
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn, pending_interactive
from wairu.sessions.journal import JournalConflict, contract_digest, default_journal
from wairu.sessions.live_response import VisibleResponse
from wairu.sessions.tool_outcomes import tool_outcome_ok
from wairu.sessions.turn_cancellation import queue_cancel
from wairu.sessions.turn_submissions import validate_prompt
from wairu.sessions.user_questions import validate_answer

_SESSION_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_ACP_BUFFER = 16 * 1024 * 1024
_REVIEW_BYTES = 128 * 1024
_CHUNK_CHARS = 16 * 1024


def _invalid(message):
    return RequestError.invalid_params({"message": message})


def _tool_id(turn, step, wire_id):
    return contract_digest({"turn": turn, "step": step, "call": wire_id})


def _tool_kind(name):
    if name in ("patch_file", "edit_file", "write_file"):
        return "edit"
    if name == "run_command":
        return "execute"
    if name.startswith(("read_", "list_")):
        return "read"
    return "other"


def _text_content(text):
    return [ContentToolCallContent(content=TextContentBlock(text=text))]


class EditorTurn:
    """Project the live native receipts and return editor decisions to the owner."""

    requires_editor_buffer_check = True

    def __init__(self, connection, session_id, workspace, read_buffer, *, elicit_form=False):
        self.connection = connection
        self.session_id = session_id
        self.workspace = workspace
        self.read_buffer = read_buffer
        self.elicit_form = elicit_form
        self.receipts = None
        self.cancel_id = None
        self.tools = {}
        self.stream = []
        self.stream_id = None
        self.visible = VisibleResponse()
        self.error_message = None
        self.parked_question = None
        self.question_command = None

    async def recorded_turn_started(self, receipts):
        self.receipts = receipts
        if self.cancel_id:
            await self.cancel()

    async def cancel(self):
        if not self.cancel_id:
            self.cancel_id = uuid4().hex
        if self.receipts:
            with suppress(JournalConflict):
                await asyncio.to_thread(queue_cancel, self.receipts.journal, self.workspace,
                                        self.receipts.id, self.cancel_id, None)

    async def send_text(self, text, *, user=False, message_id=None):
        model = UserMessageChunk if user else AgentMessageChunk
        for offset in range(0, len(text), _CHUNK_CHARS):
            await self.connection.session_update(
                self.session_id, model(content=TextContentBlock(text=text[offset:offset + _CHUNK_CHARS]), message_id=message_id),
            )

    async def token(self, delta):
        await self.sync_tools()
        attempt = self.receipts.provider_attempt
        message_id = f"{self.receipts.id}/attempt/{attempt['sequence']}" if attempt else None
        if self.stream_id != message_id:
            self.stream.clear()
            self.stream_id = message_id
            self.visible = VisibleResponse()
        if visible := self.visible.feed(delta):
            self.stream.append(visible)
            await self.send_text(visible, message_id=message_id)

    async def tool_activity(self, tool_name, arguments, status):
        if status == "start":
            self.stream.clear()
        await self.sync_tools()

    async def sync_tools(self):
        receipts = self.receipts
        if not receipts:
            return
        for step, entry in receipts.steps.items():
            for call in entry["calls"]:
                name, wire = call["name"], call["id"]
                key = receipts.call_key(step, wire)
                identifier = _tool_id(receipts.id, step, wire)
                result = receipts.results.get(key)
                if result is not None:
                    status = "completed" if tool_outcome_ok(name, result["result"]) else "failed"
                elif key in receipts.effects:
                    status = "in_progress"
                else:
                    status = "pending"
                previous = self.tools.get(identifier)
                if previous == status:
                    continue
                self.tools[identifier] = status
                if previous is None:
                    update = ToolCallStart(tool_call_id=identifier, title=name, name=name, kind=_tool_kind(name), status=status)
                else:
                    update = ToolCallProgress(tool_call_id=identifier, status=status)
                if result and status == "failed":
                    detail = str(result["result"].get("error") or "Tool failed")[:4096]
                    update.content = _text_content(detail)
                await self.connection.session_update(self.session_id, update)

    async def approve(self, definition, arguments, context=None):
        receipts = self.receipts
        digest = contract_digest(arguments)
        candidate = next((request for key, request in reversed(receipts.requests.items())
                          if key not in receipts.approvals and request["tool"] == definition.name
                          and request["arguments_sha256"] == digest), None)
        if candidate is None:
            raise UnsettledTurn("approval_changed", "The editor request lacks an exact published proposal")
        identifier = _tool_id(receipts.id, candidate["step"], candidate["call_id"])
        await self.sync_tools()
        preview = getattr(context, "preview", None)
        details = json.dumps(arguments, ensure_ascii=False, indent=2)
        if preview and preview.diff:
            details += "\n" + preview.diff
        if len(details.encode()) > _REVIEW_BYTES:
            return False
        decision = await self.connection.request_permission(
            self.session_id,
            ToolCallUpdate(tool_call_id=identifier, title=definition.name, kind=_tool_kind(definition.name),
                           content=_text_content(details),
                           locations=[ToolCallLocation(path=preview.path)] if preview else None),
            [PermissionOption(option_id="allow-once", kind="allow_once", name="Allow once"),
             PermissionOption(option_id="reject-once", kind="reject_once", name="Reject once")],
        )
        if decision.outcome.outcome == "cancelled":
            await self.cancel()
            return False
        return decision.outcome.option_id == "allow-once"

    async def prompt_question(self, question):
        if "answer_window_seconds" in question:
            await self.send_text("Wairu has a background question. An attached terminal can answer it.")
            return None
        await self.sync_tools()
        if self.elicit_form:
            mode = ElicitationFormSessionMode(
                session_id=self.session_id, tool_call_id=_tool_id(
                    question["turn_id"], question["step"], question["call_id"],
                ),
                requested_schema=elicitation_schema(question),
            )
            try:
                response = await self.connection.create_elicitation(
                    question.get("question", "Answer each item in the recorded question form."),
                    mode, **{"wairu.dev/question": question_address(question)},
                )
                if response.action == "accept":
                    return elicitation_answer(question, response.content)
            except (RequestError, ValueError):
                # A client can reject the RPC or accept invalid contents. Keep the question pending.
                pass
        self.parked_question = question["question_id"]
        raise UnsettledTurn("awaiting_editor_answer", "Answer the recorded question from the editor composer")

    async def check_editor_buffer(self, preview):
        path = Path(preview.path)
        if not path.is_relative_to(self.workspace):
            return "Editor edit target is outside the ACP workspace"
        if not self.read_buffer:
            return "Editor file reads are required to compare the buffer with the approved file"
        try:
            response = await asyncio.wait_for(self.connection.read_text_file(self.session_id, preview.path), timeout=10)
        except RequestError as exc:
            if exc.code == -32002 and preview.revision == "absent" and await asyncio.to_thread(file_revision, path) == "absent":
                return None
            return "Editor could not verify the approved file revision"
        except TimeoutError:
            return "Editor buffer check timed out"
        if byte_revision(response.content.encode()) != preview.revision:
            return "Editor buffer differs from the approved file. Save or reconcile it before retrying the edit."
        if await asyncio.to_thread(file_revision, path) != preview.revision:
            return "Workspace file changed after approval"
        return None

    def error(self, text):
        self.error_message = text

    def system(self, text):
        pass

    assistant_message = usage = todos = system


class WairuAcp:
    def __init__(self, workspace, config=None):
        self.workspace = str(workspace)
        self.config = config
        self.journal = default_journal()
        self.host = HostService(self.journal, self.workspace)
        self.initialized = False
        self.read_buffer = False
        self.elicit_form = False
        self.sessions = set()
        self.loading = set()
        self.active = {}
        self.replayed_tools = {}

    def on_connect(self, connection):
        self.connection = connection

    async def initialize(self, protocol_version, client_capabilities=None, **kwargs):
        if self.initialized:
            raise _invalid("The ACP connection is already initialized")
        self.initialized = True
        fs = client_capabilities.fs if client_capabilities else None
        self.read_buffer = bool(fs and fs.read_text_file)
        elicitation = client_capabilities.elicitation if client_capabilities else None
        self.elicit_form = elicitation is not None and elicitation.form is not None
        return InitializeResponse(protocol_version=1,
                                  agent_capabilities=AgentCapabilities(load_session=True),
                                  agent_info=Implementation(name="wairu", title="Wairu", version=__version__))

    def _check_scope(self, cwd, additional_directories, mcp_servers):
        if not self.initialized:
            raise _invalid("Initialize the ACP connection first")
        if not Path(cwd).is_absolute() or str(Path(cwd).resolve()) != self.workspace:
            raise _invalid("Use the workspace selected when launching wairu acp")
        if additional_directories or mcp_servers:
            raise _invalid("Configure workspace roots and MCP servers in the Wairu profile")

    def _register(self, session_id):
        with self.journal.transaction(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS acp_sessions (workspace TEXT, id TEXT, PRIMARY KEY (workspace,id)) WITHOUT ROWID")
            db.execute("INSERT INTO acp_sessions VALUES (?,?)", (self.workspace, session_id))

    def _anchor(self, session_id):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            anchor = db.execute("""
                SELECT s.id FROM streams s JOIN events e ON s.id=e.stream AND e.seq=1
                WHERE s.workspace=? AND s.parent=? AND s.category='coding' AND e.kind='turn.opened'
                AND json_extract(e.body,'$.parent_session')=s.parent ORDER BY e.rowid DESC LIMIT 1
            """, (self.workspace, session_id)).fetchone()
            if anchor:
                return anchor["id"]
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='acp_sessions' AND type='table'").fetchone() and db.execute(
                "SELECT 1 FROM acp_sessions WHERE workspace=? AND id=?", (self.workspace, session_id),
            ).fetchone():
                return None
        raise RequestError.resource_not_found()

    async def _command_palette(self, session_id):
        await self.connection.session_update(session_id, AvailableCommandsUpdate(available_commands=[
            AvailableCommand(name="resume", description="Resume the pending recorded Wairu turn"),
            AvailableCommand(name="answer", description="Answer a recorded Wairu question"),
            AvailableCommand(name="cancel", description="Stop the recorded turn at its pending question"),
        ]))

    async def new_session(self, cwd, additional_directories=None, mcp_servers=None, **kwargs):
        self._check_scope(cwd, additional_directories, mcp_servers)
        session_id = uuid4().hex
        await asyncio.to_thread(self._register, session_id)
        self.sessions.add(session_id)
        await self._command_palette(session_id)
        return NewSessionResponse(session_id=session_id)

    async def load_session(self, cwd, session_id, mcp_servers=None, additional_directories=None, **kwargs):
        self._check_scope(cwd, additional_directories, mcp_servers)
        if not _SESSION_ID.fullmatch(session_id) or session_id in self.active or session_id in self.loading:
            raise _invalid("Use a valid idle Wairu session ID")
        self.sessions.discard(session_id)
        self.loading.add(session_id)
        try:
            try:
                anchor = await asyncio.to_thread(self._anchor, session_id)
            except (FileNotFoundError, ValueError) as exc:
                raise RequestError.resource_not_found() from exc
            self.replayed_tools.pop(session_id, None)
            if anchor:
                self.replayed_tools[session_id] = await self._replay(session_id, anchor)
                pending = await asyncio.to_thread(pending_interactive, self.journal, self.workspace, session_id)
                if pending and (question := await self._pending_question(pending)) and question["state"] == "pending":
                    bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
                    await bridge.send_text(question_notice(question, can_resume_form=self.elicit_form))
            await self._command_palette(session_id)
            self.sessions.add(session_id)
            return LoadSessionResponse()
        finally:
            self.loading.discard(session_id)

    async def _replay(self, session_id, anchor):
        bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
        args = {"anchor_turn_id": anchor, "limit": 80}
        projected, latest = set(), {}
        while True:
            page = await asyncio.to_thread(self.host.call, "conversation.transcript", args)
            for row in page["records"]:
                turn, seq, kind = row["turn_id"], row["seq"], row["kind"]
                if kind in ("turn.opened", "turn.closed"):
                    text = row["text"]
                    if len(text.encode()) < row["text_bytes"]:
                        text = await self._full_text(turn, seq)
                    await bridge.send_text(text, user=kind == "turn.opened", message_id=f"{turn}/{kind}")
                elif kind in ("approval.requested", "tool.result") and "step" in row and "call_id" in row:
                    identifier = _tool_id(turn, row["step"], row["call_id"])
                    status = ("pending" if kind == "approval.requested" else
                              "completed" if row["state"] == "succeeded" else "failed")
                    update = (ToolCallProgress(tool_call_id=identifier, status=status) if identifier in projected else
                              ToolCallStart(tool_call_id=identifier, title=row["tool"], name=row["tool"],
                                            kind=_tool_kind(row["tool"]), status=status))
                    projected.add(identifier)
                    if turn == anchor:
                        latest[identifier] = status
                    await self.connection.session_update(session_id, update)
            if not page["has_more"]:
                return latest
            args.update(after_position=page["next_after"], through_position=page["through_position"])

    async def _full_text(self, turn, seq):
        content, offset = bytearray(), 0
        while offset is not None:
            part = await asyncio.to_thread(self.host.call, "session.transcript.text",
                                           {"turn_id": turn, "seq": seq, "offset": offset})
            content.extend(b64decode(part["base64"]))
            offset = part["next_offset"]
        return content.decode()

    async def _pending_question(self, turn):
        for method in ("question.pending", "question.form.pending"):
            result = await asyncio.to_thread(self.host.call, method, {"turn_id": turn})
            if result["question"]:
                return result["question"]
        return None

    async def _question_command(self, turn, text):
        parts = text.split(maxsplit=2)
        answering = parts[0].lstrip("/") == "answer"
        if len(parts) != (3 if answering else 2):
            raise _invalid("Use answer QUESTION_ID JSON_ANSWER" if answering else "Use cancel QUESTION_ID")
        token = parts[1]
        target = None
        if not answering and turn:
            # Inspect the turn cursor before reading the question. The park
            # receipt can advance it beyond the immutable question revision.
            target = await asyncio.to_thread(self.host.call, "turn.cancel.target", {"turn_id": turn})
        question = await self._pending_question(turn) if turn else None
        if question is None or token not in {question["question_id"], question["question_id"][:12]}:
            raise _invalid("The question is no longer pending or its ID differs from the recorded question")
        params = {"turn_id": turn, "at": target["at"] if target else question["at"], "command_id": uuid4().hex}
        method = "turn.cancel"
        if answering:
            if question["state"] != "pending":
                raise _invalid("The question deadline passed. Enter resume to settle the expiry.")
            try:
                answer = json.loads(parts[2])
                validate_answer(question, answer)
            except json.JSONDecodeError as exc:
                raise _invalid("The recorded question needs a valid JSON answer") from exc
            except ValueError as exc:
                raise _invalid(str(exc)) from exc
            method = "question.form.answer" if "questions" in question else "question.answer"
            params.update(question_id=question["question_id"], answer=answer)
        try:
            return await asyncio.to_thread(self.host.call, method, params)
        except HostError as exc:
            raise _invalid(str(exc)) from exc

    async def prompt(self, session_id, prompt, **kwargs):
        if session_id not in self.sessions or session_id in self.active:
            raise _invalid("Load or create an idle Wairu session before prompting")
        if not prompt or any(item.type != "text" for item in prompt):
            raise _invalid("This ACP profile accepts text prompts")
        text = "\n".join(item.text for item in prompt)
        try:
            validate_prompt(text)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer, elicit_form=self.elicit_form)
        self.active[session_id] = bridge
        session = None
        try:
            pending = await asyncio.to_thread(pending_interactive, self.journal, self.workspace, session_id)
            command = text.split(maxsplit=1)[0]
            question_command = command in ("/answer", "/cancel") or (pending and command in ("answer", "cancel"))
            if question_command:
                bridge.question_command = await self._question_command(pending, text)
            resume = bool(question_command or text.strip() == "/resume" or (pending and text.strip() == "resume"))
            if bool(pending) != resume:
                raise _invalid("Enter resume for the pending recorded turn" if pending else "There is no pending turn to resume")
            bridge.tools = self.replayed_tools.pop(session_id, {})
            receipt = None
            if pending:
                receipt = CodingReceipts(self.journal, self.workspace, pending, parent=session_id)
                await asyncio.to_thread(receipt.load)
                bridge.receipts = receipt
            opening = receipt.opened if receipt else {}
            session = REPLSession(config_path=self.config, session_id=session_id, engine="lite", record_turns=True,
                                  resume_turn=receipt, provider=opening.get("provider"), model=opening.get("model"),
                                  persona=opening.get("persona"), router_enabled=False if receipt and receipt.pool else None)
            await session.initialize()
            session.attach_ui(bridge)
            if resume:
                await session.resume_recorded_turn()
            else:
                await session._chat(text)
            return await self._finish_prompt(bridge)
        finally:
            try:
                if session is not None:
                    session.attach_ui(None)
                    await session.cleanup()
            finally:
                self.active.pop(session_id, None)

    async def _finish_prompt(self, bridge):
        receipts = bridge.receipts
        if receipts is None:
            if bridge.cancel_id:
                return PromptResponse(stop_reason="cancelled")
            raise RequestError.internal_error({"message": bridge.error_message or "No recorded turn was admitted"})
        await asyncio.to_thread(receipts.load)
        await bridge.sync_tools()
        meta = {"wairu.dev/turnId": receipts.id}
        if bridge.question_command:
            meta["wairu.dev/questionCommand"] = bridge.question_command
        if receipts.cancelled:
            return PromptResponse(stop_reason="cancelled", field_meta=meta)
        if not receipts.closed:
            if bridge.parked_question:
                self.replayed_tools[bridge.session_id] = bridge.tools
                question = await self._pending_question(receipts.id)
                if question and question["question_id"] == bridge.parked_question and question["state"] == "pending":
                    await bridge.send_text(question_notice(question))
                    meta["wairu.dev/pendingQuestion"] = question_address(question)
                else:
                    await bridge.send_text("Enter resume to continue the recorded turn.")
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if bridge.question_command and bridge.question_command["state"] == "answered":
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text("Answer recorded. Enter resume if the recorded turn still needs to continue.")
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if bridge.question_command and bridge.question_command["state"] == "queued":
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text("Stop requested. Enter resume if the recorded turn still needs to finish stopping.")
                return PromptResponse(stop_reason="cancelled", field_meta=meta)
            raise RequestError.internal_error({**meta, "message": "The turn remains pending. Enter resume to recover it.",
                                               "state": (receipts.blocked or {}).get("state", "pending")})
        response = receipts.closed["response"]
        streamed = "".join(bridge.stream)
        if response.strip() != streamed.strip():
            if streamed and response.startswith(streamed):
                await bridge.send_text(response[len(streamed):], message_id=bridge.stream_id)
            else:
                await bridge.send_text(response, message_id=f"{receipts.id}/turn.closed")
        last = receipts.steps[max(receipts.steps)] if receipts.steps else {}
        if last.get("stream_finish_reason") == "length":
            reason = "max_tokens"
        elif not last and response.startswith("Blocked by moderation:"):
            reason = "refusal"
        else:
            reason = "end_turn"
        return PromptResponse(stop_reason=reason, field_meta=meta)

    async def cancel(self, session_id, **kwargs):
        if bridge := self.active.get(session_id):
            await bridge.cancel()


async def serve_acp(workspace, config):
    """Give protocol framing its own pipe descriptor and send all other output to stderr."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=_ACP_BUFFER)
    read_transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(os.dup(0), "rb", buffering=0),
    )
    sys.stdout.flush()
    protocol_pipe = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    try:
        transport, protocol = await loop.connect_write_pipe(
            lambda: asyncio.streams.FlowControlMixin(loop=loop), protocol_pipe,
        )
        writer = asyncio.StreamWriter(transport, protocol, None, loop)
        await run_agent(WairuAcp(workspace, config), writer, reader)
    finally:
        read_transport.close()
        protocol_pipe.close()
