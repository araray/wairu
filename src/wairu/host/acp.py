"""ACP v1 adapter for Wairu's recorded Lite sessions."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import sys
from base64 import b64decode
from contextlib import AsyncExitStack, suppress
from functools import partial
from pathlib import Path
from uuid import uuid4

from acp import RequestError, run_agent
from acp.connection import StreamDirection, StreamEvent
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
    PromptCapabilities,
    PromptResponse,
    SessionUpdateNotice,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)

from wairu import __version__
from wairu.config.resolver import resolve_config
from wairu.host.acp_prompt import prepare_attachments, prompt_caption
from wairu.host.acp_questions import (
    BACKGROUND_ADDRESS,
    background_address,
    background_page_cursors,
    background_page_token,
    elicitation_answer,
    elicitation_schema,
    question_address,
    question_notice,
)
from wairu.host.acp_swarm import (
    SWARM_CONTROL_METHODS,
    TERMINAL_SWARM_ACTIONS,
    control_member,
    format_swarm_recovery,
    format_swarm_status,
    inspect_session_swarm_usage,
    inspect_session_swarms,
    inspect_turn_swarms,
    parse_member_control,
    read_swarm_progress,
    swarm_coordinator_present,
)
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.plugins.patch_files import MAX_BYTES, PATCH_FILES
from wairu.plugins.text_edits import byte_revision, file_revision
from wairu.sessions.background_questions import background_answer_text, next_background_followup
from wairu.sessions.coding_archive import describe_archive, inspect_archive
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn, pending_interactive
from wairu.sessions.conversation_index import conversation_parent
from wairu.sessions.editor_edit import (
    EDITOR_APPLY_CAPABILITY,
    EDITOR_APPLY_METHOD,
    EDITOR_APPLY_VERSION,
    EDITOR_EDIT_CONFLICT,
)
from wairu.sessions.foreground_goals import ForegroundGoalDriver, format_goal_driver
from wairu.sessions.journal import JournalConflict, contract_digest, default_journal, keep_coding_journal_open_from_config
from wairu.sessions.live_response import VisibleResponse
from wairu.sessions.managed_jobs import START_MANAGED_JOB
from wairu.sessions.process_jobs import START_TERMINAL, TERMINAL_CONTROL_TOOLS, ProcessJobs
from wairu.sessions.provider_failure import format_provider_failure
from wairu.sessions.provider_replay import parse_retry_read_timeout, replay_change_labels
from wairu.sessions.required_check import required_check_summary
from wairu.sessions.session_plans import format_plan, plan_address, plan_command, read_plan
from wairu.sessions.swarm_parent import coding_swarm_effects
from wairu.sessions.tool_outcomes import tool_effect_ok
from wairu.sessions.transcript_tool_text import TOOL_TEXT_KIND
from wairu.sessions.turn_cancellation import queue_cancel
from wairu.sessions.response_schema import ResponseSchema, response_failure_text
from wairu.sessions.turn_submissions import (
    TurnSubmission,
    next_submission,
    submission_status,
    validate_prompt,
)
from wairu.sessions.user_questions import now_ms, validate_answer
from wairu.sessions.verified_goals import format_verified_goal, verified_goal_command
from wairu.spec_verification import spec_completion_notices, spec_completion_summary

_SESSION_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_ACP_BUFFER = 16 * 1024 * 1024
_REVIEW_BYTES = 128 * 1024
_CHUNK_CHARS = 16 * 1024
_BACKGROUND_PAGE_SIZE = 8
_TURN_ID = re.compile(r"[a-f0-9]{32}")
_EDITOR_APPROVAL_PENDING = "awaiting_editor_approval"
_SWARM_REFRESH_SECONDS = 0.25
_COMMANDS = {
    "resume": "Resume a pending turn or run a queued answer or prompt",
    "status": "Show offline provider diagnostics (/status providers [INSTANCE])",
    "swarm": "Launch, inspect, stop, steer, or recover recorded swarm workers",
    "council": "Inspect /council memo, ballots or audits, draft a follow-up with /council discuss, or use /council plan",
    "recovery": "Inspect an unsettled model request",
    "retry-provider": "Authorize one resend, optionally with --retry-read-timeout SECONDS",
    "archive-review": "Inspect the verified-prefix archive and uncertain effects",
    "archive": "Archive the reviewed turn and continue from its pre-turn history",
    "questions": "Browse open background questions and queued answers",
    "question": "Review a background question by its displayed address",
    "answer": "Answer a recorded Wairu question",
    "cancel": "Stop the recorded turn at its pending question",
    "plan": "Enter read-only planning or review an exact plan revision",
    "goal": "Track, run and verify an accepted worktree plan",
    "todos": "Inspect recorded tasks and linked criterion evidence",
    "jobs": "List, read, stop, or detach local jobs",
}


def _invalid(message):
    return RequestError.invalid_params({"message": message})


def _prompt_submission(receipt):
    return {"commandId": receipt["command_id"], "turnId": receipt["turn_id"], "at": receipt["at"],
            "state": receipt["state"],
            **({"responseSchemaSha256": receipt["response_schema_sha256"]} if "response_schema_sha256" in receipt else {})}


def _submission_hint(turn_id):
    return f"A companion prompt is queued. Enter `resume {turn_id}` to run it."


def _provider_recovery_hint(snapshot, *, blocked=False):
    if (snapshot.get("coordinator_active") or snapshot.get("pool_retry_at_ms")
            or snapshot.get("blocked") == "pool_cooling_down"):
        from wairu.sessions.turn_recovery import format_turn_recovery

        return format_turn_recovery(snapshot, surface="acp", can_authorize=not snapshot.get("coordinator_active"))
    recovery = snapshot["recovery"]
    step, attempt = recovery["step"] + 1, recovery["attempt_sequence"]
    if snapshot.get("blocked") == "provider_credentials_required":
        return ("This turn needs credentials for its recorded route. Update the credential in the editor's launch "
                "environment or run `wairu auth add INSTANCE` using the same profile. Reopen the session and enter `resume`.")
    card, openrouter = snapshot.get("card_native_reply"), snapshot.get("openrouter_native_reply")
    if (snapshot.get("blocked") == "budget_unconfirmed" or card in {"conflicting", "overrun"}
            or openrouter == "overrun"):
        return ("The recorded charge needs review before the turn can continue. "
                f"Inspect it with `wairu turn recovery {snapshot['turn_id']}`.")
    if card or openrouter:
        return (f"Model step {step}, request #{attempt}, has a saved reply tied to the original charge. "
                "Enter `resume` to use the original reply.")
    if recovery["state"] == "capacity_queued" or recovery.get("source") == "capacity_queue":
        return f"Model step {step}, request #{attempt}, waited for capacity before sending. Enter `resume` to continue."
    if recovery["state"] == "openai_response_accepted":
        return f"OpenAI accepted model step {step}, request #{attempt}. Enter `resume` to look up the original reply."
    if recovery["state"] == "unadmitted" or recovery.get("source") == "spend_ledger":
        return f"Model step {step}, request #{attempt}, has no spending admission. Enter `resume` to continue."
    if recovery.get("source") == "buffered_unsent":
        return f"Model step {step}, request #{attempt}, never left the client. Enter `resume` to retry the saved input."
    if recovery.get("source") == "rate_limit":
        from wairu.sessions.recorded_throttle import throttle_retry_status

        return f"Model step {step}, request #{attempt} · {throttle_retry_status(recovery['retry_at_ms'])}. Enter `resume` to continue."
    if recovery["state"] == "authorized":
        timeout = recovery.get("http_read_timeout")
        detail = f" The resend will use a {timeout}s HTTP read timeout." if timeout else ""
        return f"A resend is authorized for model step {step}, request #{attempt}.{detail} Enter `resume` to continue this turn."
    hint = (f"Wairu could not verify a completed reply for model step {step}, request #{attempt}." if blocked else
            f"Model step {step} has a started request at journal #{attempt}. Enter `resume` to check for a saved reply.")
    if failure := (snapshot.get("provider_outcome") or {}).get("failure"):
        hint += f" {format_provider_failure(failure)}"
    if recovery["retry_eligible"]:
        hint += (f"\n\nTo authorize a resend, enter `retry-provider {snapshot['turn_id']} {snapshot['through_seq']}`. "
                 "The earlier request may have incurred usage charges.")
    elif blocked:
        hint += f" Inspect the recorded turn with `wairu turn show {snapshot['turn_id']}`."
    return hint


def _archive_hint(review):
    detail = describe_archive(review)
    if review["state"] != "archived":
        detail += f"\n\nEnter `archive {review['turn_id']} {review['reviewed_at']}` to continue from the verified prefix."
    return detail


def _tool_id(turn, step, wire_id):
    return contract_digest({"turn": turn, "step": step, "call": wire_id})


def _tool_kind(name):
    if name in ("patch_file", "edit_file", "write_file", PATCH_FILES):
        return "edit"
    if name in ("run_command", START_TERMINAL, START_MANAGED_JOB, "stop_managed_job") or name in TERMINAL_CONTROL_TOOLS:
        return "execute"
    if name.startswith(("read_", "list_")):
        return "read"
    return "other"


def _text_content(text):
    return [ContentToolCallContent(content=TextContentBlock(text=text))]


class EditorTurn:
    """Project the live native receipts and return editor decisions to the owner."""

    requires_editor_buffer_check = True

    @property
    def program_editor_mode(self):
        if self.read_buffer:
            return "handoff" if self.requires_editor_edit_handoff else "buffer"
        return None

    def __init__(self, connection, session_id, workspace, read_buffer, *, elicit_form=False, edit_handoff=False,
                 versioned_edit=False):
        self.connection = connection
        self.session_id = session_id
        self.workspace = workspace
        self.read_buffer = read_buffer
        self.elicit_form = elicit_form
        self.requires_editor_edit_handoff = edit_handoff
        self.versioned_edit = versioned_edit
        self.receipts = None
        self.trace = None
        self.cancel_id = None
        self.tools = {}
        self.progress_titles = set()
        self.stream = []
        self.steering = []
        self.stream_id = None
        self.visible = VisibleResponse()
        self.error_message = None
        self.parked_question = None
        self.question_command = None
        self.background_form = None
        self.followup = None
        self.swarm_observer = None

    async def recorded_turn_started(self, receipts):
        self.receipts = receipts
        if self.cancel_id:
            await self.cancel()
        if receipts.opened.get("swarm_scope") and self.swarm_observer is None:
            self.swarm_observer = asyncio.create_task(self._observe_swarms(receipts))
        if self.followup:
            if self.question_command:
                self.question_command = {**self.question_command, "state": "admitted"}
            text = receipts.opened["display_prompt"]
            if "background_reply" in receipts.opened:
                text = background_answer_text(text)
            await self.send_text(text, user=True, message_id=f"{receipts.id}/turn.opened")

    async def _observe_swarms(self, receipts):
        cursors = {}
        finished = set()
        parent = receipts.opened["llmcore_session_id"]
        while True:
            for effect in coding_swarm_effects(receipts):
                batch_id = effect["batch"]
                identifier = _tool_id(receipts.id, effect["step"], effect["call_id"])
                if batch_id in finished or identifier not in self.tools:
                    continue
                try:
                    batch = await asyncio.to_thread(
                        read_swarm_progress, receipts.journal, receipts.workspace, parent,
                        effect, after=cursors.get(batch_id),
                    )
                    if batch is None:
                        continue
                    running = await asyncio.to_thread(
                        swarm_coordinator_present, receipts.journal, receipts.workspace, parent, batch,
                    )
                    await self.publish_swarm_members(batch, identifier, running=running)
                    cursors[batch_id] = batch["through_seq"]
                    if batch["state"] != "open":
                        finished.add(batch_id)
                except (ValueError, OSError, sqlite3.Error, RequestError):
                    # Progress is a read-only view. A slow or lost editor must
                    # never prevent the coordinator from settling worker work.
                    continue
            await asyncio.sleep(_SWARM_REFRESH_SECONDS)

    async def stop_swarm_observer(self):
        observer, self.swarm_observer = self.swarm_observer, None
        if observer is not None:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)

    async def publish_swarm_members(self, batch, parent, *, running=False):
        for member in batch["members"]:
            ordinal, state = member["ordinal"], member["state"]
            if state == "started" and running:
                status = "in_progress"
            else:
                status = {"completed": "completed", "cancelled": "failed", "failed": "failed",
                          "stop_unconfirmed": "failed"}.get(state, "pending")
            unconfirmed = member["dispatch_unconfirmed"] and not running
            identity = f"{batch['batch_id']}/{ordinal}"
            identifier = contract_digest({"swarm_worker": identity})
            signature = (status, state, member["generation"], unconfirmed)
            previous = self.tools.get(identifier)
            if previous == signature:
                continue
            meta = {"wairu.dev/swarmWorker": {
                "batchId": batch["batch_id"], "memberId": identity, "ordinal": ordinal,
                "parentToolCallId": parent, "generation": member["generation"], "state": state,
                "dispatchUnconfirmed": unconfirmed,
            }}
            detail = ("Provider outcome unconfirmed." if unconfirmed else state.replace("_", " ").capitalize())
            if status == "pending" and state == "started" and not unconfirmed:
                detail = "Awaiting recovery."
            fields = {"status": status, "content": _text_content(detail), "field_meta": meta}
            if previous is None:
                title = f"Swarm worker {ordinal} · {member['item']}"
                update = ToolCallStart(tool_call_id=identifier, title=title, name="swarm_worker", kind="other", **fields)
            else:
                update = ToolCallProgress(tool_call_id=identifier, **fields)
            await self.connection.session_update(self.session_id, update)
            self.tools[identifier] = signature

    def recorded_trace_opened(self, path):
        self.trace = {"file": path.name} if path is not None else {"state": "unavailable"}

    async def cancel(self):
        if not self.cancel_id:
            self.cancel_id = uuid4().hex
        if self.receipts:
            with suppress(JournalConflict):
                await asyncio.to_thread(queue_cancel, self.receipts.journal, self.workspace,
                                        self.receipts.id, self.cancel_id, None)
        elif self.background_form:
            self.background_form.cancel()

    async def send_text(self, text, *, user=False, message_id=None):
        model = UserMessageChunk if user else AgentMessageChunk
        for offset in range(0, len(text), _CHUNK_CHARS):
            await self.connection.session_update(
                self.session_id, model(content=TextContentBlock(text=text[offset:offset + _CHUNK_CHARS]), message_id=message_id),
            )

    def recorded_steering(self, row):
        self.steering.append(row)

    async def send_steering(self, turn, command_id, text):
        await self.send_text(f"Steer · {text}", user=True, message_id=f"{turn}/steering/{command_id}")

    async def send_verification(self, turn, check):
        await self.send_text(f"Required shell check {required_check_summary(check)}.", message_id=f"{turn}/verification")

    async def send_spec_verification(self, turn, spec, check):
        for index, notice in enumerate(spec_completion_notices(spec, show_verdict=not check or check["status"] == "passed")):
            await self.send_text(notice, message_id=f"{turn}/spec-verification/{index}")

    async def token(self, delta):
        attempt = self.receipts.provider_attempt
        # Settled tool text precedes its tool start, as it does on replay.
        if not attempt or attempt["step"] not in self.receipts.steps:
            await self.sync_tools()
        message_id = f"{self.receipts.id}/attempt/{attempt['sequence']}" if attempt else None
        if self.stream_id != message_id:
            self.stream.clear()
            self.stream_id = message_id
            self.visible = VisibleResponse()
        if visible := self.visible.feed(delta):
            self.stream.append(visible)
            await self.send_text(visible, message_id=message_id)

    async def tool_activity(self, tool_name, arguments, status):
        if status == "progress":
            receipts = self.receipts
            if receipts is None:
                return
            step, call_id = arguments["step"], arguments["call_id"]
            key = receipts.call_key(step, call_id)
            identifier = _tool_id(receipts.id, step, call_id)
            effect_at = receipts.effect_sequences.get(key)
            if (effect_at is None or effect_at != arguments.get("effect_at") or key in receipts.results
                    or self.tools.get(identifier) != "in_progress"):
                return
            progress, total = arguments["progress"], arguments["total"]
            amount = f"{progress:.6g}/{total:.6g}" if total is not None else f"{progress:.6g}"
            self.progress_titles.add(identifier)
            await self.connection.session_update(self.session_id, ToolCallProgress(
                tool_call_id=identifier,
                status="in_progress",
                title=f"{tool_name} · MCP progress {amount}",
                field_meta={"wairu.dev/mcpProgress": {"progress": progress, "total": total}},
            ))
            return
        if status == "start":
            self.stream.clear()
        await self.sync_tools()
        if tool_name == "run_command" and status in ("foreground", "detached") and "job_id" in arguments:
            job = {"id": arguments["job_id"], "attachment": status}
            if reason := arguments.get("detach_reason"):
                job["detach_reason"] = reason
            await self.connection.session_update(self.session_id, ToolCallProgress(
                tool_call_id=_tool_id(self.receipts.id, arguments["step"], arguments["call_id"]),
                status="in_progress",
                field_meta={"wairu.dev/job": job},
            ))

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
                    status = "completed" if tool_effect_ok(name, result["result"]) else "failed"
                elif key in receipts.effects:
                    status = "in_progress"
                else:
                    status = "pending"
                prior = self.tools.get(identifier)
                detail = str(result["result"].get("error") or "Tool failed") if result and status == "failed" else None
                meta = None
                if name == START_TERMINAL and status == "completed":
                    admission = result["result"]["result"]
                    if (
                        isinstance(admission, dict) and admission.get("terminal") == "pty"
                        and isinstance(admission.get("job_id"), str)
                    ):
                        meta = {"wairu.dev/job": {"id": admission["job_id"], "terminal": "pty"}}
                if name == START_MANAGED_JOB and status == "completed":
                    admission = result["result"]["result"]
                    fields = ("operation_key", "generation", "owner")
                    if isinstance(admission, dict) and all(isinstance(admission.get(field), str) for field in fields):
                        job = {field: admission[field] for field in fields}
                        source = admission.get("source")
                        if isinstance(source, dict) and isinstance(source.get("revision"), str):
                            job["source_revision"] = source["revision"]
                        meta = {"wairu.dev/managedJob": job}
                await self._publish_tool(identifier, name, status, detail, meta=meta)
                if (proof := (receipts.effects.get(key, {}).get("proof") or {}).get("program")) and (
                    prior != status or status == "in_progress"
                ):
                    await self._sync_program_tools(proof, identifier)

    async def _publish_tool(self, identifier, name, status, detail=None, *, meta=None):
        previous = self.tools.get(identifier)
        if previous == status:
            return
        self.tools[identifier] = status
        if previous is None:
            update = ToolCallStart(tool_call_id=identifier, title=name, name=name, kind=_tool_kind(name), status=status)
        else:
            update = ToolCallProgress(tool_call_id=identifier, status=status)
            if identifier in self.progress_titles:
                self.progress_titles.remove(identifier)
                update.title = name
        if detail:
            update.content = _text_content(detail[:4096])
        if meta:
            update.field_meta = meta
        await self.connection.session_update(self.session_id, update)

    async def _sync_program_tools(self, effect, parent):
        from wairu.sessions.workflows import Workflows

        owner = effect["owner"]
        store = Workflows(self.receipts.journal, Path(self.workspace))
        run = await asyncio.to_thread(store.show, effect["workflow"])
        if run["plan"]["sha256"] != effect["plan_sha256"] or run["plan"].get("program_owner") != owner:
            raise ValueError("The editor program differs from its recorded coding turn")
        for sid, child in run["steps"].items():
            if "program_step" not in child or not child.get("call_id"):
                continue
            state = child["state"]
            status = {
                "succeeded": "completed", "running": "in_progress", "failed": "failed",
                "denied": "failed", "unconfirmed": "failed", "skipped": "failed",
            }.get(state, "pending")
            await self._publish_tool(
                _tool_id(owner["turn"], owner["step"], child["call_id"]),
                child["program_tool"].rsplit(".", 1)[1], status, child.get("reason"),
                meta={"wairu.dev/programCall": {"workflowId": run["id"], "step": sid, "parentToolCallId": parent}},
            )

    async def approve(self, definition, arguments, context=None):
        receipts = self.receipts
        digest = contract_digest(arguments)
        candidate = next((request for request in reversed(list(receipts.pending_approval_requests()))
                          if request["tool"] == definition.name
                          and request["arguments_sha256"] == digest), None)
        if candidate is None:
            raise UnsettledTurn("approval_changed", "The editor request lacks an exact published proposal")
        identifier = _tool_id(receipts.id, candidate["step"], candidate["call_id"])
        review = getattr(context, "review_arguments", None) or arguments
        return await self._permission(identifier, definition, review, getattr(context, "preview", None))

    async def approve_program(self, definition, arguments, preview, owner, workflow, sid, offer):
        if self.receipts.id != owner["turn"]:
            raise UnsettledTurn("approval_changed", "The program approval belongs to a different editor turn")
        parent = _tool_id(owner["turn"], owner["step"], owner["call_id"])
        identifier = parent if sid == "program" else _tool_id(owner["turn"], owner["step"], offer["call_id"])
        return await self._permission(
            identifier, definition, arguments, preview,
            versioned="versioned" in offer["request"],
            meta={"wairu.dev/programApproval": {
                "workflowId": workflow, "step": sid, "digest": offer["approval"], "parentToolCallId": parent,
            }},
        )

    async def _permission(self, identifier, definition, arguments, preview, *, meta=None, versioned=None):
        if getattr(preview, "files", None):
            details = preview.diff
            locations = [ToolCallLocation(path=file["path"]) for file in preview.files]
        else:
            details = json.dumps(arguments, ensure_ascii=False, indent=2, sort_keys=True)
            if preview and preview.diff:
                details += "\n" + preview.diff
            locations = [ToolCallLocation(path=preview.path)] if preview else None
        handoff = (self.receipts.opened.get("editor_edit_handoff") if self.receipts
                   else self.requires_editor_edit_handoff)
        if preview and handoff:
            automatic = self.versioned_edit if versioned is None else versioned
            if automatic:
                details += "\n\nReview the proposed change. An approved edit can be applied by the editor."
            else:
                details += "\n\nReview the proposed change. Wairu will ask you to apply and save it after approval."
        if len(details.encode()) > _REVIEW_BYTES:
            return False
        try:
            await self.sync_tools()
            decision = await self.connection.request_permission(
                self.session_id,
                ToolCallUpdate(tool_call_id=identifier, title=definition.name, kind=_tool_kind(definition.name),
                               content=_text_content(details), locations=locations, field_meta=meta),
                [PermissionOption(option_id="allow-once", kind="allow_once", name="Allow once"),
                 PermissionOption(option_id="reject-once", kind="reject_once", name="Reject once")],
            )
        except (OSError, RequestError, ValueError) as exc:
            raise UnsettledTurn(_EDITOR_APPROVAL_PENDING, "The editor did not return a decision.") from exc
        if decision.outcome.outcome == "cancelled":
            await self.cancel()
            return False
        option = decision.outcome.option_id
        if option not in {"allow-once", "reject-once"}:
            raise UnsettledTurn(_EDITOR_APPROVAL_PENDING, "The editor returned an unknown permission option.")
        return option == "allow-once"

    async def prompt_question(self, question):
        await self.sync_tools()
        identifier = _tool_id(question["turn_id"], question["step"], question["call_id"])
        if "answer_window_seconds" in question:
            return await self.form_answer({**question, "stage": "foreground"}, tool_call_id=identifier)
        if (answer := await self.form_answer(question, tool_call_id=identifier)) is not None:
            return answer
        self.parked_question = question["question_id"]
        raise UnsettledTurn("awaiting_editor_answer", "Answer the recorded question from the editor composer")

    async def form_answer(self, question, *, tool_call_id=None):
        if not self.elicit_form:
            return None
        mode = ElicitationFormSessionMode(session_id=self.session_id, tool_call_id=tool_call_id,
                                          requested_schema=elicitation_schema(question))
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
        return None

    async def inspect_background_form(self, question, read_current):
        if not self.elicit_form:
            return None
        deadline = question.get("answer_deadline_ms", question["deadline_ms"])
        task = self.background_form = asyncio.create_task(self.form_answer(question))
        try:
            while (time_left := (deadline - now_ms()) / 1000) > 0:
                done, _ = await asyncio.wait({task}, timeout=min(0.25, time_left))
                if done:
                    return task.result()
                current = await read_current()
                if current["at"] != question["at"] or current["state"] not in ("open", "pending"):
                    break
        except asyncio.CancelledError:
            if not self.cancel_id:
                raise
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.background_form = None
        return None

    async def check_editor_buffer(self, preview):
        return await self._compare_editor_file(preview.path, preview.revision)

    async def check_editor_patch(self, files, image):
        try:
            async with asyncio.timeout(15):
                for file in files:
                    if problem := await self._compare_editor_file(file["path"], file[image], check_disk=False):
                        return f"{Path(file['path']).name}: {problem}"
        except TimeoutError:
            return "Editor buffer verification for the patch timed out"
        return None

    async def read_navigation_buffer(self, path: Path) -> str:
        if not self.read_buffer or not path.is_absolute() or not path.is_relative_to(self.workspace):
            raise ValueError("Editor buffer access is unavailable for this path")
        try:
            response = await self.connection.read_text_file(self.session_id, str(path))
        except RequestError as exc:
            raise ValueError("Editor declined the document read") from exc
        return response.content

    async def _compare_editor_file(self, target, revision, *, check_disk=True):
        path = Path(target)
        if not path.is_relative_to(self.workspace):
            return "Editor edit target is outside the ACP workspace"
        if not self.read_buffer:
            return "Editor file reads are required to compare the buffer with the approved file"
        try:
            response = await asyncio.wait_for(self.connection.read_text_file(self.session_id, target), timeout=10)
        except RequestError as exc:
            if exc.code == -32002 and revision == "absent" and (
                not check_disk or await asyncio.to_thread(file_revision, path) == "absent"
            ):
                return None
            return "Editor could not verify the approved file revision"
        except TimeoutError:
            return "Editor buffer check timed out"
        try:
            observed = (None if not check_disk and len(response.content) > MAX_BYTES
                        else byte_revision(response.content.encode()))
        except UnicodeError:
            return "Editor buffer has no exact UTF-8 representation"
        if observed != revision:
            return "Editor buffer differs from the approved file. Save or reconcile it before retrying the edit."
        if check_disk and await asyncio.to_thread(file_revision, path) != revision:
            return "Workspace file changed after approval"
        return None

    async def confirm_editor_edit(self, request, *, versioned=None):
        if not self.read_buffer:
            raise UnsettledTurn("editor_handoff_pending", "Reopen this turn in an editor with ACP file-read support.")
        files = request.get("files")
        targets = files or [request["file"]]
        if any(not Path(file["path"]).is_relative_to(self.workspace) for file in targets):
            raise UnsettledTurn("editor_handoff_changed", "The approved edit target is outside the ACP workspace.")
        if versioned is None:
            if not await self._request_saved_edit(request, files, targets):
                return False
        elif await self._apply_reviewed_edit(request, targets, versioned) == EDITOR_EDIT_CONFLICT:
            return EDITOR_EDIT_CONFLICT

        if files:
            if problem := await self.check_editor_patch(files, "after"):
                raise UnsettledTurn("editor_handoff_unverified", f"{problem} The handoff still needs every reviewed file state.")
            return True
        file = targets[0]
        try:
            resolved = await asyncio.to_thread(Path(file["path"]).resolve)
        except (OSError, RuntimeError):
            raise UnsettledTurn("editor_handoff_changed", "The approved edit target cannot be resolved.") from None
        if str(resolved) != file["path"] or not resolved.is_relative_to(self.workspace):
            raise UnsettledTurn("editor_handoff_changed", "The approved edit target changed before verification.")
        if problem := await self._compare_editor_file(file["path"], file["after"]):
            raise UnsettledTurn("editor_handoff_unverified", f"{problem} The handoff still needs the saved reviewed bytes.")
        return True

    async def _apply_reviewed_edit(self, request, files, operation):
        if not self.versioned_edit:
            raise UnsettledTurn("editor_handoff_pending", "Reopen this edit in an ACP editor that supports versioned apply.")
        ident = request["request_id"]
        params = {"sessionId": self.session_id, "requestId": ident,
                  "toolCallId": _tool_id(request["turn_id"], request["step"], request["call_id"]),
                  "files": [{**file, "text": text} for file, text in zip(files, operation["texts"], strict=True)]}
        if "workflow_id" in request:
            params.update(
                workflowId=request["workflow_id"], step=request["workflow_step"],
                parentToolCallId=_tool_id(request["turn_id"], request["step"], request["parent_call_id"]),
            )
        try:
            await self.sync_tools()
            reply = await asyncio.wait_for(self.connection.ext_method(EDITOR_APPLY_METHOD, params), timeout=30)
        except (OSError, RequestError, ValueError, TimeoutError) as exc:
            raise UnsettledTurn("editor_handoff_pending", "The versioned edit result is pending. Resume to check the same edit.") from exc
        if (not isinstance(reply, dict) or reply.get("requestId") != ident
                or reply.get("outcome") not in ("applied", "already_applied", EDITOR_EDIT_CONFLICT)):
            raise UnsettledTurn("editor_handoff_pending", "The editor did not confirm the versioned edit request.")
        return reply["outcome"]

    async def _request_saved_edit(self, request, files, targets):
        identifier = _tool_id(request["turn_id"], request["step"], request["call_id"])
        subject = "patch" if files else "edit"
        details = (f"Apply the reviewed {subject} in the editor, save the files, then choose Verify saved {subject}. "
                   f"Keep any unsaved draft while reviewing the change.\n\n{request['diff']}")
        if len(details.encode()) > _REVIEW_BYTES:
            raise UnsettledTurn("editor_handoff_pending", "The reviewed diff exceeds the editor handoff limit.")
        meta = {"requestId": request["request_id"]}
        if files:
            meta["files"] = files
        else:
            meta.update(before=targets[0]["before"], after=targets[0]["after"])
        if "workflow_id" in request:
            meta.update(
                workflowId=request["workflow_id"], step=request["workflow_step"],
                parentToolCallId=_tool_id(request["turn_id"], request["step"], request["parent_call_id"]),
            )
        try:
            await self.sync_tools()
            decision = await self.connection.request_permission(
                self.session_id,
                ToolCallUpdate(tool_call_id=identifier, title=f"Verify the saved {subject}", kind="edit",
                               content=_text_content(details), locations=[ToolCallLocation(path=file["path"]) for file in targets],
                               field_meta={"wairu.dev/editorHandoff": meta}),
                [PermissionOption(option_id="verify-saved", kind="allow_once", name=f"Verify saved {subject}"),
                 PermissionOption(option_id="skip-edit", kind="reject_once", name=f"Skip this {subject}")],
            )
        except (OSError, RequestError, ValueError) as exc:
            raise UnsettledTurn("editor_handoff_pending", "The editor did not acknowledge the saved change.") from exc
        if decision.outcome.outcome != "selected":
            raise UnsettledTurn("editor_handoff_pending", "Reopen the handoff after saving the reviewed edit.")
        if decision.outcome.option_id == "skip-edit":
            return False
        if decision.outcome.option_id != "verify-saved":
            raise UnsettledTurn("editor_handoff_pending", f"Choose Verify saved {subject} after saving the reviewed change.")
        return True

    def error(self, text):
        self.error_message = text

    def system(self, text):
        pass

    assistant_message = usage = todos = attached_prompt = system


class WairuAcp:
    engine = "lite"
    session_table = "acp_sessions"
    commands = _COMMANDS

    def __init__(self, workspace, config=None, *, edit_handoff=False, trace_options=None):
        self.workspace = str(workspace)
        self.config = config
        self.edit_handoff = edit_handoff
        self.trace_options = trace_options or {}
        self.journal = default_journal()
        self.host = HostService(self.journal, self.workspace, config_path=config)
        self.initialized = False
        self.read_buffer = False
        self.versioned_edit = False
        self.elicit_form = False
        self.sessions = set()
        self.loading = set()
        self._command_setup_requests: dict[int | str | None, str | None] = {}
        self.active = {}
        self.replayed_tools = {}
        self.inbox_monitor = None
        self.noticed_followups = {}
        self.job_notices = {}
        self.review_notices = {}
        self.goal_drivers = {}
        self.goal_notices = False
        self.closing = False

    def on_connect(self, connection):
        self.connection = connection

    async def initialize(self, protocol_version, client_capabilities=None, **kwargs):
        if self.initialized:
            raise _invalid("The ACP connection is already initialized")
        self.initialized = True
        fs = client_capabilities.fs if client_capabilities else None
        self.read_buffer = bool(fs and fs.read_text_file)
        metadata = (client_capabilities.field_meta or {}) if client_capabilities else {}
        version = metadata.get(EDITOR_APPLY_CAPABILITY)
        self.versioned_edit = (
            self.read_buffer and type(version) is int and version == EDITOR_APPLY_VERSION
        )
        elicitation = client_capabilities.elicitation if client_capabilities else None
        self.elicit_form = elicitation is not None and elicitation.form is not None
        session = client_capabilities.session if client_capabilities else None
        if self.engine == "lite" and session is not None and session.notices is not None:
            self.goal_notices = True
            self.inbox_monitor = asyncio.create_task(self._watch_inbox())
        return InitializeResponse(protocol_version=1,
                                  agent_capabilities=AgentCapabilities(
                                      load_session=True, prompt_capabilities=PromptCapabilities(
                                          image=True, embedded_context=True,
                                      ),
                                      field_meta={"wairu.dev/responseSchema": 1, "wairu.dev/engine": self.engine,
                                                  **({EDITOR_APPLY_CAPABILITY: EDITOR_APPLY_VERSION} if self.versioned_edit else {})},
                                  ),
                                  agent_info=Implementation(name="wairu", title="Wairu", version=__version__),
                                  field_meta={"wairu.dev/swarmControl": {
                                      action: "_" + method for method, action in SWARM_CONTROL_METHODS.items()
                                  }} if self.engine == "lite" else None)

    def _check_scope(self, cwd, additional_directories, mcp_servers):
        if not self.initialized:
            raise _invalid("Initialize the ACP connection first")
        if not Path(cwd).is_absolute() or str(Path(cwd).resolve()) != self.workspace:
            raise _invalid("Use the workspace selected when launching wairu acp")
        if additional_directories or mcp_servers:
            raise _invalid("Configure workspace roots and MCP servers in the Wairu profile")

    def _register(self, session_id):
        with self.journal.transaction(write=True) as db:
            db.execute(f"CREATE TABLE IF NOT EXISTS {self.session_table} "
                       "(workspace TEXT, id TEXT, PRIMARY KEY (workspace,id)) WITHOUT ROWID")
            db.execute(f"INSERT INTO {self.session_table} VALUES (?,?)", (self.workspace, session_id))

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
            AvailableCommand(name=name, description=description) for name, description in sorted(self.commands.items())
        ]))

    def _advertise_commands_after_setup(self, event: StreamEvent):
        # Editors register a new session from its reply. The SDK observes the
        # outgoing reply only after writing it, before we publish the catalog.
        message = event.message
        if "id" not in message or type(request_id := message["id"]) not in (int, str, type(None)):
            return None
        if event.direction is StreamDirection.INCOMING:
            if message.get("method") == "session/new":
                self._command_setup_requests[request_id] = None
            elif message.get("method") == "session/load" and isinstance(params := message.get("params"), dict):
                if isinstance(session_id := params.get("sessionId"), str):
                    self._command_setup_requests[request_id] = session_id
            return None
        if "method" in message or request_id not in self._command_setup_requests:
            return None
        session_id = self._command_setup_requests.pop(request_id)
        if isinstance(result := message.get("result"), dict):
            session_id = session_id or result.get("sessionId")
            if isinstance(session_id, str) and session_id in self.sessions and not self.closing:
                return self._command_palette(session_id)
        return None

    async def new_session(self, cwd, additional_directories=None, mcp_servers=None, **kwargs):
        self._check_scope(cwd, additional_directories, mcp_servers)
        session_id = uuid4().hex
        await asyncio.to_thread(self._register, session_id)
        if self.engine == "lite":
            await self._prime_job_notices(session_id)
        self.sessions.add(session_id)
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
            await self._prime_job_notices(session_id)
            self.replayed_tools.pop(session_id, None)
            meta = {}
            if anchor:
                self.replayed_tools[session_id] = await self._replay(session_id, anchor)
                bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
                pending = await asyncio.to_thread(pending_interactive, self.journal, self.workspace, session_id)
                if pending and (question := await self._pending_question(pending)) and question["state"] == "pending":
                    await bridge.send_text(question_notice(question, can_resume_form=self.elicit_form))
                if pending:
                    turn = CodingReceipts(self.journal, self.workspace, pending, parent=session_id)
                    await asyncio.to_thread(turn.load)
                    if (turn.blocked or {}).get("state") == _EDITOR_APPROVAL_PENDING and any(turn.pending_approval_requests()):
                        meta["wairu.dev/editorApproval"] = _EDITOR_APPROVAL_PENDING
                    if turn.opened.get("swarm_scope"):
                        view = await self._swarm_view(turn, pending=True)
                        blocked = turn.blocked or {}
                        if blocked.get("state") == "swarm_pending":
                            await bridge.send_text(format_swarm_recovery(view, blocked["detail"]))
                            meta["wairu.dev/swarm"] = view
                        elif view["batches"]:
                            await bridge.send_text(format_swarm_status(view) + "\nSend `/resume` to reconcile the recorded swarm.")
                            meta["wairu.dev/swarm"] = view
                    snapshot = await self._provider_recovery(turn.id)
                    if snapshot["recovery"] or snapshot.get("pool_retry_at_ms"):
                        await bridge.send_text("\n\n" + _provider_recovery_hint(snapshot))
                        meta["wairu.dev/providerRecovery"] = snapshot
                    review = await asyncio.to_thread(inspect_archive, turn)
                    if review and (review["state"] == "reserved" or review["unconfirmed"]["effect_count"]
                                   or review["unconfirmed"]["session_hook"]):
                        await bridge.send_text("\n\n" + _archive_hint(review))
                        meta["wairu.dev/turnArchive"] = review
                await self._show_background(bridge, anchor)
                if not pending and (submission := await self._next_submission(session_id)):
                    await bridge.send_text("\n\n" + _submission_hint(submission.turn_id))
                    if self.inbox_monitor:
                        self.noticed_followups[session_id, "prompt"] = submission.turn_id
                    meta["wairu.dev/promptSubmission"] = _prompt_submission({
                        "command_id": submission.command_id, "turn_id": submission.turn_id, "at": submission.at,
                        "state": "queued",
                        **({"response_schema_sha256": submission.response_schema["sha256"]}
                           if submission.response_schema is not None else {}),
                    })
            self.sessions.add(session_id)
            return LoadSessionResponse(field_meta=meta or None)
        finally:
            self.loading.discard(session_id)

    async def _replay(self, session_id, anchor):
        bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer)
        args = {"anchor_turn_id": anchor, "limit": 80, "include_tool_text": True}
        projected, latest = set(), {}
        swarm_turn = None
        swarm_calls = {}
        while True:
            page = await asyncio.to_thread(self.host.call, "conversation.transcript", args)
            for row in page["records"]:
                turn, seq, kind = row["turn_id"], row["seq"], row["kind"]
                for entry in row.get("steering", ()):
                    await bridge.send_steering(turn, entry["command_id"], entry["text"])
                if kind in ("turn.opened", "turn.closed", TOOL_TEXT_KIND):
                    text = row["text"]
                    if len(text.encode()) < row["text_bytes"]:
                        text = await self._full_text(turn, seq, include_tool_text=kind == TOOL_TEXT_KIND)
                    if row.get("background_reply"):
                        text = background_answer_text(text)
                    address = f"attempt/{row['attempt_seq']}" if kind == TOOL_TEXT_KIND else kind
                    await bridge.send_text(text, user=kind == "turn.opened", message_id=f"{turn}/{address}")
                    if check := row.get("required_check"):
                        await bridge.send_verification(turn, check)
                    if spec := row.get("spec_verification"):
                        await bridge.send_spec_verification(turn, spec, check)
                elif kind in ("approval.requested", "tool.result") and "step" in row and "call_id" in row:
                    identifier = _tool_id(turn, row["step"], row["call_id"])
                    status = ("pending" if kind == "approval.requested" else
                              "completed" if row["state"] in ("succeeded", "detached") else "failed")
                    update = (ToolCallProgress(tool_call_id=identifier, status=status) if identifier in projected else
                              ToolCallStart(tool_call_id=identifier, title=row["tool"], name=row["tool"],
                                            kind=_tool_kind(row["tool"]), status=status))
                    projected.add(identifier)
                    if turn == anchor:
                        latest[identifier] = status
                    await self.connection.session_update(session_id, update)
                    if row["tool"] == "agent_swarm":
                        if turn != swarm_turn:
                            swarm_turn = turn
                            bridge.tools.clear()
                            swarm_calls = await asyncio.to_thread(self._replay_swarm_calls, session_id, turn)
                        if snapshot := swarm_calls.pop((row["step"], row["call_id"]), None):
                            batch, running = snapshot
                            await bridge.publish_swarm_members(batch, identifier, running=running)
                            if turn == anchor:
                                latest.update(bridge.tools)
                elif kind == "turn.archived":
                    await bridge.send_text("\n\nTurn archived. Subsequent prompts use its verified pre-turn conversation.",
                                           message_id=f"{turn}/turn.archived")
            if not page["has_more"]:
                return latest
            args.update(after_position=page["next_after"], through_position=page["through_position"])

    def _replay_swarm_calls(self, session_id, turn_id):
        receipts = CodingReceipts(self.journal, self.workspace, turn_id, parent=session_id)
        try:
            receipts.load()
            if receipts.opened.get("parent_session") != session_id:
                return {}
            parent = receipts.opened["llmcore_session_id"]
            batches = {
                batch["batch_id"]: (batch, swarm_coordinator_present(self.journal, self.workspace, parent, batch))
                for batch in inspect_turn_swarms(receipts)["batches"]
            }
            return {
                (effect["step"], effect["call_id"]): batches[effect["batch"]]
                for effect in coding_swarm_effects(receipts) if effect["batch"] in batches
            }
        except (ValueError, OSError, sqlite3.Error):
            return {}

    async def _full_text(self, turn, seq, *, include_tool_text=False):
        content, offset = bytearray(), 0
        while offset is not None:
            part = await asyncio.to_thread(self.host.call, "session.transcript.text",
                                           {"turn_id": turn, "seq": seq, "offset": offset,
                                            "include_tool_text": include_tool_text})
            content.extend(b64decode(part["base64"]))
            offset = part["next_offset"]
        return content.decode()

    async def _pending_question(self, turn):
        for method in ("question.pending", "question.form.pending"):
            result = await asyncio.to_thread(self.host.call, method, {"turn_id": turn})
            if result["question"]:
                return result["question"]
        return None

    async def _next_background(self, session_id):
        return await asyncio.to_thread(next_background_followup, self.journal, self.workspace, session_id)

    async def _next_submission(self, session_id):
        return await asyncio.to_thread(next_submission, self.journal, self.workspace, session_id)

    async def _provider_recovery(self, turn_id):
        return await asyncio.to_thread(self.host.call, "turn.provider_retry.inspect", {"turn_id": turn_id})

    async def _provider_status(self, bridge, arguments):
        from wairu.provider_status import provider_status, provider_status_args, provider_status_rows

        try:
            instance = provider_status_args(arguments or "providers")
            view = await asyncio.to_thread(provider_status, self.config, instance=instance)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        await bridge.send_text("\n".join(f"{label} · {value}" for label, value in provider_status_rows(view)))
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/providers": view})

    async def _recovery_command(self, bridge, pending):
        from wairu.sessions.turn_recovery import format_turn_recovery

        snapshot = await self._provider_recovery(pending) if pending else None
        if snapshot:
            await bridge.send_text(format_turn_recovery(snapshot, surface="acp", can_authorize=True))
        else:
            await bridge.send_text("There is no pending recorded turn in this Wairu session.")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/providerRecovery": snapshot})

    async def _retry_provider(self, bridge, parts):
        if (len(parts) not in (3, 5) or not _TURN_ID.fullmatch(parts[1])
                or not re.fullmatch(r"[1-9][0-9]{0,18}", parts[2])
                or (len(parts) == 5 and parts[3] != "--retry-read-timeout")):
            raise _invalid("Use retry-provider TURN_ID CURSOR [--retry-read-timeout SECONDS] from recovery")
        turn_id, at = parts[1], int(parts[2])
        await asyncio.to_thread(self._check_conversation_turn, bridge.session_id, turn_id)
        try:
            params = {"turn_id": turn_id, "at": at}
            if len(parts) == 5:
                params["http_read_timeout"] = parse_retry_read_timeout(parts[4])
            receipt = await asyncio.to_thread(self.host.call, "turn.provider_retry.authorize", params)
        except (HostError, ValueError) as exc:
            raise _invalid(str(exc)) from exc
        snapshot = await self._provider_recovery(turn_id)
        recovery = snapshot["recovery"]
        if recovery and recovery.get("authorization_sequence") == receipt["sequence"]:
            await bridge.send_text(_provider_recovery_hint(snapshot))
        else:
            await bridge.send_text(f"Resend authorization recovered at journal #{receipt['sequence']}.")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/providerRetry": receipt})

    async def _archive_review(self, bridge, turn_id):
        review = None
        if turn_id:
            review = (await asyncio.to_thread(self.host.call, "turn.archive.inspect", {"turn_id": turn_id}))["archive"]
        await bridge.send_text(_archive_hint(review) if review else "There is no pending turn to archive in this Wairu session.")
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/turnArchive": review})

    async def _archive_turn(self, bridge, parts, pending):
        if len(parts) != 3 or not _TURN_ID.fullmatch(parts[1]) or not re.fullmatch(r"[1-9][0-9]{0,18}", parts[2]):
            raise _invalid("Use archive TURN_ID CURSOR from archive-review")
        turn_id, at = parts[1], int(parts[2])
        await asyncio.to_thread(self._check_conversation_turn, bridge.session_id, turn_id)
        try:
            result = await asyncio.to_thread(self.host.call, "turn.archive", {"turn_id": turn_id, "at": at})
        except HostError as exc:
            raise _invalid(str(exc)) from exc
        if pending == turn_id:
            self.replayed_tools.pop(bridge.session_id, None)
        review = result["archive"]
        await bridge.send_text(describe_archive(review))
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/turnArchive": review})

    async def _select_followup(self, session_id, selected):
        answer = await self._next_background(session_id)
        if answer and selected in (None, answer.turn_id):
            return answer
        submission = await self._next_submission(session_id)
        if submission and selected in (None, submission.turn_id):
            return submission
        if selected:
            raise _invalid("That turn is no longer ready in this Wairu session. Reload the session before resuming")
        raise _invalid("There is no pending turn, queued background answer or companion prompt to resume")

    def _job_access(self, session_id):
        from wairu.host.job_access import LocalJobAccess

        return LocalJobAccess(ProcessJobs(self.journal, self.workspace, session_id))

    async def _prime_job_notices(self, session_id):
        if self.inbox_monitor is None or session_id in self.job_notices:
            return
        from wairu.host.job_access import JobNotices

        self.job_notices[session_id] = JobNotices()
        self.review_notices[session_id] = JobNotices(reviewers=True)
        access = self._job_access(session_id)
        for notices in (self.job_notices[session_id], self.review_notices[session_id]):
            try:
                await notices.prime(access)
            except (OSError, ValueError, sqlite3.Error):
                continue

    async def _job_notice(self, session_id, row):
        from wairu.host.job_access import job_notice

        if session_id in self.sessions and not self.closing:
            await self.connection.session_update(session_id, SessionUpdateNotice(
                severity="info",
                title=job_notice(row),
                description="Use /jobs to inspect background output.",
                field_meta={"wairu.dev/jobCompletion": row} if row is not None else None,
            ))
            return True
        return False

    async def _review_notice(self, session_id, row):
        from wairu.host.job_access import review_notice

        if session_id in self.sessions and not self.closing:
            await self.connection.session_update(session_id, SessionUpdateNotice(
                severity="info",
                title=review_notice(row),
                field_meta={"wairu.dev/swarmReviewCompletion": row} if row is not None else None,
            ))
            return True
        return False

    async def _watch_inbox(self):
        # Advisory only. Prompt and load handlers read the durable queue again.
        while True:
            await asyncio.sleep(1)
            for session_id in tuple(self.sessions):
                access = self._job_access(session_id)
                for monitors, display in ((self.job_notices, self._job_notice), (self.review_notices, self._review_notice)):
                    if notices := monitors.get(session_id):
                        try:
                            await notices.poll(access, partial(display, session_id))
                        except (OSError, ValueError, RequestError, sqlite3.Error):
                            continue
            for session_id in tuple(self.sessions - self.active.keys()):
                try:
                    answer = await self._next_background(session_id)
                    submission = await self._next_submission(session_id)
                except (JournalConflict, OSError, sqlite3.Error):
                    continue
                notices = (
                    ("answer", answer, "Wairu received a background answer", None),
                    ("prompt", submission, "Wairu received a companion prompt",
                     _submission_hint(submission.turn_id) if submission else None),
                )
                for kind, followup, title, description in notices:
                    if session_id not in self.sessions or session_id in self.active:
                        break
                    key = (session_id, kind)
                    if followup and self.noticed_followups.get(key) != followup.turn_id:
                        await self.connection.session_update(
                            session_id, SessionUpdateNotice(severity="info", title=title, description=description),
                        )
                        self.noticed_followups[key] = followup.turn_id

    async def close(self):
        self.closing = True
        await asyncio.gather(*(driver.close() for driver in self.goal_drivers.values()))
        if self.inbox_monitor:
            self.inbox_monitor.cancel()
            await asyncio.gather(self.inbox_monitor, return_exceptions=True)

    def _goal_driver(self, session_id):
        if session_id not in self.goal_drivers:
            from wairu.sessions.trace_capture import WorkerCapture

            async def notify(view):
                if self.goal_notices and not self.closing:
                    status = {key: value for key, value in view.items() if key != "reason"}
                    await self.connection.session_update(session_id, SessionUpdateNotice(
                        severity="info", title=format_goal_driver(status),
                        description="Use /goal status for the recorded round.",
                        field_meta={"wairu.dev/goalDriver": status},
                    ))

            capture = None
            options = self.trace_options
            http_bodies = options.get("trace_worker_http_bodies")
            if options.get("trace_dir") and (options.get("trace_workers") or http_bodies is not None):
                capture = WorkerCapture(options["trace_dir"], context=options.get("trace_context", False),
                                        http=options.get("trace_http", False), http_bodies=http_bodies)
            self.goal_drivers[session_id] = ForegroundGoalDriver(
                self.journal, self.workspace, session_id, self.config,
                local_idle=lambda: not self.closing and session_id in self.sessions and session_id not in self.active,
                notify=notify, worker_capture=capture,
            )
        return self.goal_drivers[session_id]

    def _check_conversation_turn(self, session_id, turn):
        with self.journal.transaction() as db:
            if conversation_parent(db, self.workspace, turn) != session_id:
                raise _invalid("Use a turn from this Wairu session")

    async def _background_listing(self, anchor, turn=None, *, after=0, through=None):
        if not anchor:
            if after:
                raise _invalid("There is no recorded conversation at this page")
            return {"questions": [], "foreground": None, "through": 0, "next_after": None}
        params = {"turn_id": turn} if turn else {"anchor_turn_id": anchor}
        if through is not None:
            params["through"] = through
        try:
            return await asyncio.to_thread(self.host.call, "question.background.page",
                                           {**params, "after": after, "limit": _BACKGROUND_PAGE_SIZE})
        except HostError as exc:
            raise _invalid(str(exc)) from exc

    def _background_scope(self, session_id, turn):
        return {"workspace": self.workspace, "session": session_id, "turn": turn}

    async def _show_background(self, bridge, anchor, *, turn=None, cursor=None, explicit=False):
        scope = self._background_scope(bridge.session_id, turn)
        try:
            after, through = background_page_cursors(scope, cursor) if cursor else (0, None)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        page = await self._background_listing(anchor, turn, after=after, through=through)
        questions = ([page["foreground"]] if page["foreground"] else []) + page["questions"]
        listing = {"questions": questions, "has_more": page["next_after"] is not None}
        followup = await self._next_background(bridge.session_id)
        queued = followup.turn_id if followup else None
        lines = [f"- {question['title']} · `question {background_address(question)}`"
                 for question in listing["questions"]]
        if len(lines) == 1 and not listing["has_more"] and not turn and not after:
            lines.insert(0, "Send `question` to review the available form.")
        if (next_after := page["next_after"]) is not None:
            token = background_page_token(scope, next_after, page["through"])
            listing["nextPage"] = f"questions {turn or 'page'} {token}"
            lines.append(f"Next page · `{listing['nextPage']}`")
        if after:
            if not lines:
                lines.append("There are no open background questions on this page.")
            start = f"questions {turn}" if turn else "questions"
            lines.append(f"First page · `{start}`")
        if queued:
            lines.append("A background answer is queued. Send `resume` to continue with it.")
            if self.inbox_monitor:
                self.noticed_followups[bridge.session_id, "answer"] = queued
        if lines or explicit:
            await bridge.send_text("\n\n" + "\n".join(["Wairu background questions", "", *lines]) if lines else
                                   "There are no open background questions or runnable background answers.")
        return {**listing, **({"followupTurnId": queued} if queued else {})}

    async def _list_question_pages(self, bridge, parts):
        turn = parts[1] if len(parts) > 1 and parts[1] != "page" else None
        cursor = parts[2] if len(parts) == 3 else None
        if len(parts) > 1 and turn is None and not cursor:
            raise _invalid("Use questions page CURSOR with the displayed page cursor")
        if turn:
            await asyncio.to_thread(self._check_conversation_turn, bridge.session_id, turn)
        anchor = await asyncio.to_thread(self._anchor, bridge.session_id)
        listing = await self._show_background(bridge, anchor, turn=turn, cursor=cursor, explicit=True)
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/backgroundQuestions": listing})

    async def _background_command(self, bridge, command, parts, *, store=None):
        token = parts[1] if len(parts) > 1 else ""
        match = BACKGROUND_ADDRESS.fullmatch(token)
        if not match or len(parts) != (3 if command == "answer" else 2):
            raise _invalid(f"Use {command} TURN_ID/QUESTION_ID@REVISION" + (" JSON_ANSWER" if command == "answer" else ""))
        turn, identifier, revision = match.groups()
        if store is None:
            await asyncio.to_thread(self._check_conversation_turn, bridge.session_id, turn)
        params = {"turn_id": turn, "question_id": identifier}

        async def read_current():
            if store is not None:
                return await asyncio.to_thread(store.read, turn, identifier)
            return await asyncio.to_thread(self.host.call, "question.background.read", params)

        try:
            question = await read_current()
            if question["at"] != int(revision):
                raise _invalid("The question revision changed. Send questions to review the current address.")
            if command == "question":
                if question["state"] not in ("open", "pending"):
                    raise _invalid("The answer window is closed or has already been answered")
                answer = await bridge.inspect_background_form(question, read_current)
                if bridge.cancel_id:
                    return PromptResponse(stop_reason="cancelled")
                if answer is None:
                    current = await read_current()
                    if current["at"] == question["at"] and current["state"] in ("open", "pending"):
                        await bridge.send_text(question_notice(question))
                        return PromptResponse(stop_reason="end_turn",
                                              field_meta={"wairu.dev/backgroundQuestion": question_address(question)})
                    if current["state"] in ("queued", "admitted"):
                        bridge.question_command = current
                        return await self._background_acknowledgment(bridge)
                    await bridge.send_text("The answer window changed. Send `questions` for the current offers.")
                    return PromptResponse(stop_reason="end_turn")
            else:
                answer = json.loads(parts[2])
            if question["state"] in ("open", "pending"):
                validate_answer(question, answer)
            # The same reviewed address and answer recover a lost RPC reply
            # without creating a second delivery or replacing a companion answer.
            command_id = contract_digest({"session": bridge.session_id, "address": token, "answer": answer})[:32]
            if store is None:
                bridge.question_command = await asyncio.to_thread(
                    self.host.call, "question.background.answer", {**params, "at": int(revision),
                                                                   "command_id": command_id, "answer": answer},
                )
            else:
                bridge.question_command = await asyncio.to_thread(store.answer, question, command_id, answer)
        except (HostError, ValueError, JournalConflict) as exc:
            raise _invalid(str(exc)) from exc
        return None

    async def _background_acknowledgment(self, bridge):
        receipt = bridge.question_command
        if receipt["state"] == "queued":
            message = "Background answer queued. Send `resume` after the active work finishes."
        elif receipt["state"] == "admitted":
            message = "This background answer was already admitted. Send `resume` if its turn is still pending."
        else:
            message = "Answer recorded for the original turn."
        await bridge.send_text(message)
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/questionCommand": receipt})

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
        if self.closing or session_id not in self.sessions or session_id in self.active:
            raise _invalid("Load or create an idle Wairu session before prompting")
        try:
            text, attachments = prompt_caption(prompt)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        from wairu.repl.command_input import is_credential_command

        if is_credential_command(text):
            raise _invalid("Manage provider keys in a local Wairu terminal with /auth.")
        try:
            validate_prompt(text)
            schema = ResponseSchema(kwargs["wairu.dev/responseSchema"]) if "wairu.dev/responseSchema" in kwargs else None
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        bridge = EditorTurn(self.connection, session_id, self.workspace, self.read_buffer, elicit_form=self.elicit_form,
                            edit_handoff=self.edit_handoff, versioned_edit=self.versioned_edit)
        self.active[session_id] = bridge
        session = None
        try:
            parts = text.split(maxsplit=2)
            command = parts[0]
            if schema is not None and (command in {"resume", "answer", "cancel", "/resume"}
                    or (command.startswith("/") and command[1:] in _COMMANDS)):
                raise _invalid("Response schemas belong to fresh prompts. A resumed turn keeps its saved schema.")
            if attachments:
                if (command.startswith("/") and command[1:] in _COMMANDS) or text.strip() == "resume":
                    raise _invalid("Send ACP commands separately from prompts with attachments")
                # Captions may begin with a bare command word. Attachments belong to a fresh model turn.
                command = ""
            name = command.removeprefix("/")
            swarm_task = False
            swarm_retry = None
            if command == "/swarm":
                if len(parts) == 1 or parts[1].lower() == "status":
                    return await self._swarm_status(bridge, parts[2:])
                action = parts[1].lower()
                if action == "usage":
                    return await self._swarm_usage(bridge, parts[2] if len(parts) == 3 else "")
                if action in {"stop", "steer"}:
                    try:
                        target = parse_member_control(action, parts[2] if len(parts) > 2 else "")
                    except ValueError as exc:
                        raise _invalid(str(exc)) from exc
                    result = await self._swarm_control(session_id, action, target)
                    label = "Stop requested" if action == "stop" else "Instruction accepted"
                    await bridge.send_text(f"{label} for worker {result['ordinal']} in generation {result['generation']}.")
                    return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/swarmControl": result})
                if action == "recover":
                    swarm_retry = self._swarm_retry(parts[2:])
                else:
                    if (action in TERMINAL_SWARM_ACTIONS or action.startswith("-")
                            or (action == "task" and len(parts) < 3)):
                        raise _invalid("Use /swarm task TEXT, /swarm status [BATCH], or /swarm recover BATCH --generation G")
                    swarm_task = True
                    text = parts[2] if action == "task" else text.split(maxsplit=1)[1]
            if command == "/status":
                return await self._provider_status(bridge, " ".join(parts[1:]))
            if command == "/todos":
                from wairu.sessions.session_tasks import format_tasks, read_tasks

                if len(parts) != 1:
                    raise _invalid("Use /todos")
                try:
                    tasks = await asyncio.to_thread(read_tasks, self.journal, self.workspace, session_id)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(format_tasks(tasks))
                return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/todos": tasks})
            if command == "/jobs":
                from wairu.host.job_access import run_job_command

                try:
                    message = await run_job_command(self._job_access(session_id), parts[1:])
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(message)
                return PromptResponse(stop_reason="end_turn")
            if command == "/plan":
                try:
                    view = await plan_command(self.journal, self.workspace, session_id, " ".join(parts[1:]))
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(format_plan(view))
                return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/plan": plan_address(view)})
            if command == "/council" and parts[1:2] in (["memo"], ["ballots"], ["audits"]):
                from wairu.cli.commands.council import council_audits_command, council_ballots_command, council_memo_command

                try:
                    read = {"memo": council_memo_command, "ballots": council_ballots_command,
                            "audits": council_audits_command}[parts[1]]
                    text = await read(parts[2] if len(parts) > 2 else "", self.journal, self.workspace)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(text)
                return PromptResponse(stop_reason="end_turn")
            if command == "/council" and parts[1:2] == ["discuss"]:
                from wairu.cli.commands.council import council_discussion_command

                try:
                    text = await council_discussion_command(parts[2] if len(parts) > 2 else "",
                                                            self.journal, self.workspace, session_id)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(text)
                return PromptResponse(stop_reason="end_turn")
            if command == "/council" and parts[1:2] == ["plan"]:
                from wairu.cli.commands.council import council_plan_command, format_council_plan

                try:
                    view = await council_plan_command(parts[2] if len(parts) > 2 else "", session_id)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                await bridge.send_text(format_council_plan(view))
                meta = {"wairu.dev/councilPlan": {"council": view["council"], "state": view["state"]}}
                if view["state"] != "preview":
                    meta["wairu.dev/plan"] = plan_address(view)
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if command == "/goal":
                from wairu.sessions.goal_run_requests import (
                    control_goal_run, format_goal_run_request, goal_run_status, parse_goal_run_control,
                )

                action = parts[1] if len(parts) > 1 else "status"
                driver = run_request = None
                try:
                    if action == "run":
                        arguments = parts[2] if len(parts) > 2 else ""
                        if control := parse_goal_run_control(arguments):
                            run_request = await asyncio.to_thread(
                                control_goal_run, self.journal, self.workspace, session_id, *control,
                            )
                            await bridge.send_text(format_goal_run_request(run_request))
                            return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/goalRunRequest": run_request})
                        goal, driver = await self._goal_driver(session_id).arm(arguments)
                    else:
                        goal = await asyncio.to_thread(
                            verified_goal_command, self.journal, self.workspace, session_id, " ".join(parts[1:]),
                        )
                        if action == "status":
                            current = self.goal_drivers.get(session_id)
                            driver = current.view if current else {"state": "idle"}
                            run_request = await asyncio.to_thread(goal_run_status, self.journal, self.workspace, session_id)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                report = format_verified_goal(goal)
                if run_request:
                    report += "\n" + format_goal_run_request(run_request)
                await bridge.send_text(f"{format_goal_driver(driver)}\n\n{report}" if driver else report)
                if "events" in goal:
                    return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/goalHistory": goal})
                return PromptResponse(stop_reason="end_turn", field_meta={
                    "wairu.dev/goal": {key: value for key, value in goal.items() if key != "objective"},
                    **({"wairu.dev/goalDriver": driver} if driver is not None else {}),
                    **({"wairu.dev/goalRunRequest": run_request} if run_request else {}),
                })
            if name == "questions" and (command.startswith("/") or len(parts) == 1 or parts[1] == "page"
                                        or (len(parts) == 2 and _SESSION_ID.fullmatch(parts[1]))
                                        or (len(parts) == 3 and _TURN_ID.fullmatch(parts[1]))):
                return await self._list_question_pages(bridge, parts)

            pending = await asyncio.to_thread(pending_interactive, self.journal, self.workspace, session_id)
            if swarm_retry and not pending:
                raise _invalid("This editor session has no pending recorded swarm")
            if name == "recovery" and len(parts) == 1:
                return await self._recovery_command(bridge, pending)
            if name == "retry-provider" and (pending or command.startswith("/") or len(parts) > 1):
                return await self._retry_provider(bridge, text.split())
            if name == "archive-review" and len(parts) == 1:
                return await self._archive_review(bridge, pending)
            if name == "archive" and (command.startswith("/") or (len(parts) > 1 and _TURN_ID.fullmatch(parts[1]))):
                return await self._archive_turn(bridge, parts, pending)
            if name == "question" and len(parts) == 1:
                anchor = await asyncio.to_thread(self._anchor, session_id)
                page = await self._background_listing(anchor)
                offers = ([page["foreground"]] if page["foreground"] else []) + page["questions"]
                if len(offers) != 1 or page["next_after"] is not None:
                    current = await self._show_background(bridge, anchor, explicit=True)
                    return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/backgroundQuestions": current})
                parts.append(background_address(offers[0]))
            background_command = command == "/question" or (name in ("question", "answer") and
                                                            len(parts) > 1 and "/" in parts[1] and "@" in parts[1])
            if background_command:
                if (reply := await self._background_command(bridge, name, parts)) is not None:
                    return reply
                delivery = bridge.question_command
                if not pending and delivery["state"] == "queued":
                    followup = await self._next_background(session_id)
                    if followup and followup.turn_id == delivery["followup_turn_id"]:
                        bridge.followup = followup
                if not bridge.followup:
                    return await self._background_acknowledgment(bridge)
            else:
                question_command = command in ("/answer", "/cancel") or (pending and command in ("answer", "cancel"))
                if question_command:
                    bridge.question_command = await self._question_command(pending, text)
                selected = None
                if name == "resume" and len(parts) > 1:
                    if len(parts) == 2 and _TURN_ID.fullmatch(parts[1]):
                        selected = parts[1]
                    elif command == "/resume":
                        raise _invalid("Use /resume or /resume TURN_ID")
                resume = (question_command or selected or swarm_retry
                          or (not swarm_task and text.strip() in ("resume", "/resume")))
                if pending and not resume:
                    raise _invalid("Enter resume for the pending recorded turn")
                if pending and selected and selected != pending:
                    raise _invalid("Resume the pending turn before starting another turn in this session")
                if resume and not pending:
                    bridge.followup = await self._select_followup(session_id, selected)
            receipt = None
            if pending:
                receipt = CodingReceipts(self.journal, self.workspace, pending, parent=session_id)
                await asyncio.to_thread(receipt.load)
                bridge.receipts = receipt
            if swarm_retry:
                batch, options = swarm_retry
                if (receipt.blocked or {}).get("state") != "swarm_pending":
                    raise _invalid("Enter /resume to settle the recorded turn up to its swarm")
                try:
                    view = await asyncio.to_thread(inspect_turn_swarms, receipt, batch=batch, pending=True)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise _invalid(str(exc)) from exc
                generation = view["batches"][0]["generation"]
                if options["generation"] != generation:
                    raise _invalid(f"The swarm is on generation {generation}. Inspect it with /swarm status {batch}.")
            opening = receipt.opened if receipt else {}
            if receipt and (editor_mode := opening.get("editor_patch") or receipt.program_editor_mode):
                bridge.requires_editor_edit_handoff = editor_mode == "handoff"
            images, model_prompt = None, None
            if attachments:
                try:
                    images, model_prompt = await asyncio.to_thread(prepare_attachments, prompt, self.workspace, text)
                except ValueError as exc:
                    raise _invalid(str(exc)) from exc
                if bridge.cancel_id:
                    return PromptResponse(stop_reason="cancelled")
            # Keep SDK and provider imports out of the editor handshake and read-only requests.
            from wairu.repl.session import REPLSession

            session = REPLSession(config_path=self.config, session_id=session_id, engine="lite", record_turns=True,
                                  resume_turn=receipt, provider=opening.get("provider"), model=opening.get("model"),
                                  persona=opening.get("persona"), router_enabled=False if receipt and receipt.pool else None,
                                  **({"response_schema": schema} if schema is not None else {}),
                                  **self.trace_options)
            await session.initialize()
            if images:
                try:
                    session.check_draft_image_route(text)
                except ValueError as exc:
                    raise _invalid(str(exc)) from exc
            bridge.tools = self.replayed_tools.pop(session_id, {})
            session.attach_ui(bridge)
            if swarm_retry:
                await session.recover_recorded_swarm(batch, expected_turn=pending, **options)
            elif pending:
                await session.resume_recorded_turn()
            elif bridge.followup:
                if isinstance(bridge.followup, TurnSubmission):
                    if not session.accepts_attached_prompts:
                        raise _invalid("Enable accept_attached_prompts in the Wairu profile to run a companion prompt")
                elif not session.accepts_background_replies:
                    raise _invalid("Enable background_questions in the original Wairu profile to resume this answer")
                await session.accept_attached_prompt(bridge.followup)
            else:
                await session._chat(text, **({"swarm_task": True} if swarm_task else {}),
                                    **({"draft_images": images} if images else {}),
                                    **({"model_prompt": model_prompt} if model_prompt else {}))
            return await self._finish_prompt(bridge)
        finally:
            try:
                await bridge.stop_swarm_observer()
                if session is not None:
                    session.attach_ui(None)
                    await session.cleanup()
            finally:
                self.active.pop(session_id, None)

    async def _swarm_status(self, bridge, args):
        tokens = args[0].split() if args else []
        if len(tokens) > 1 or (tokens and not _TURN_ID.fullmatch(tokens[0])):
            raise _invalid("Use /swarm status [BATCH]")
        batch = tokens[0] if tokens else None
        turn_id = await asyncio.to_thread(self._anchor, bridge.session_id) if batch is None else None
        try:
            view = await asyncio.to_thread(inspect_session_swarms, self.journal, self.workspace,
                                           bridge.session_id, turn_id, batch)
        except (ValueError, OSError, sqlite3.Error) as exc:
            raise _invalid("No verifiable matching swarm in this editor session") from exc
        await bridge.send_text(format_swarm_status(view))
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/swarm": view})

    async def _swarm_usage(self, bridge, args):
        from wairu.sessions.swarm_usage import format_swarm_usage, parse_swarm_usage_args

        try:
            batch, options = parse_swarm_usage_args(args)
            report = await asyncio.to_thread(
                inspect_session_swarm_usage, self.journal, self.workspace, bridge.session_id, batch, **options,
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            raise _invalid("Could not read swarm usage for this editor session. Use /swarm usage BATCH [--tree] [--attempts].") from exc
        await bridge.send_text(format_swarm_usage(report))
        return PromptResponse(stop_reason="end_turn", field_meta={"wairu.dev/swarmUsage": report})

    @staticmethod
    def _swarm_retry(args):
        from wairu.sessions.swarm_retry import parse_retry_options

        tokens = args[0].split() if args else []
        if not tokens or not _TURN_ID.fullmatch(tokens[0]):
            raise _invalid("Use /swarm recover BATCH --generation G [--member N] [--retry-unknown] [--restart]")
        try:
            options = parse_retry_options(tokens[1:])
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
        if "generation" not in options:
            raise _invalid("/swarm recover requires the inspected --generation G")
        return tokens[0], options

    @staticmethod
    async def _swarm_view(receipts, *, pending=False):
        try:
            return await asyncio.to_thread(inspect_turn_swarms, receipts, pending=pending)
        except (ValueError, OSError, sqlite3.Error):
            return {"turn_id": receipts.id, "batches": [], "unavailable": True}

    async def _finish_prompt(self, bridge):
        await bridge.stop_swarm_observer()
        receipts = bridge.receipts
        if receipts is None:
            if bridge.cancel_id:
                return PromptResponse(stop_reason="cancelled")
            raise RequestError.internal_error({"message": bridge.error_message or "No recorded turn was admitted"})
        await asyncio.to_thread(receipts.load)
        await bridge.sync_tools()
        meta = {"wairu.dev/turnId": receipts.id}
        blocked = receipts.blocked or {}
        swarm_pending = not receipts.closed and blocked.get("state") == "swarm_pending"
        if swarm_pending or receipts.opened.get("swarm_scope"):
            view = await self._swarm_view(receipts)
            parents = {effect["batch"]: _tool_id(receipts.id, effect["step"], effect["call_id"])
                       for effect in coding_swarm_effects(receipts)}
            for batch in view["batches"]:
                await bridge.publish_swarm_members(batch, parents[batch["batch_id"]])
            if swarm_pending:
                pending_batches = {effect["batch"] for effect in coding_swarm_effects(receipts, pending=True)}
                view["batches"] = [batch for batch in view["batches"] if batch["batch_id"] in pending_batches]
            if view["batches"] or swarm_pending:
                meta["wairu.dev/swarm"] = view
        if receipts.opened.get("task_policy"):
            from wairu.sessions.session_tasks import read_tasks

            tasks = await asyncio.to_thread(read_tasks, self.journal, self.workspace, bridge.session_id)
            if tasks["at"]:
                meta["wairu.dev/todos"] = tasks
        if receipts.planning:
            plan = await asyncio.to_thread(read_plan, self.journal, self.workspace, bridge.session_id)
            meta["wairu.dev/plan"] = plan_address(plan)
        if bridge.trace is not None:
            meta["wairu.dev/trace"] = bridge.trace
        if command_id := receipts.opened.get("submission_id"):
            status = await asyncio.to_thread(submission_status, self.journal, self.workspace, bridge.session_id, command_id)
            if status and status["turn_id"] == receipts.id:
                meta["wairu.dev/promptSubmission"] = _prompt_submission(status)
        if bridge.question_command:
            meta["wairu.dev/questionCommand"] = bridge.question_command
        if receipts.cancelled:
            return PromptResponse(stop_reason="cancelled", field_meta=meta)
        if not receipts.closed:
            review = await asyncio.to_thread(inspect_archive, receipts)
            if review and (review["state"] == "reserved" or blocked.get("state") == "outcome_unknown"):
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text("\n\n" + _archive_hint(review))
                meta["wairu.dev/turnArchive"] = review
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if swarm_pending:
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text(format_swarm_recovery(view, blocked["detail"]))
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            snapshot = receipts.provider_recovery_status()
            has_provider_recovery = snapshot["recovery"] is not None or blocked.get("state") == "pool_cooling_down"
            if has_provider_recovery and blocked.get("state") in {
                "provider_outcome_unknown", "provider_rate_limited", "history_changed", "history_unavailable",
                "provider_retry_changed", "contract_changed", "provider_retry_refused", "provider_credentials_required",
                "budget_unconfirmed", "pool_cooling_down",
            }:
                self.replayed_tools[bridge.session_id] = bridge.tools
                snapshot = await self._provider_recovery(receipts.id)
                if blocked["state"] in {"provider_outcome_unknown", "provider_rate_limited",
                                       "provider_credentials_required", "budget_unconfirmed", "pool_cooling_down"}:
                    hint = (
                        _provider_recovery_hint(snapshot, blocked=True)
                        if snapshot["recovery"] or snapshot.get("blocked") == "pool_cooling_down"
                        else "The recorded turn advanced. Enter `recovery` to review its current state."
                    )
                else:
                    hint = "The recorded input could not be verified. Restore the original Wairu profile and session, then enter `resume`."
                    if labels := replay_change_labels(snapshot.get("replay_changes")):
                        hint += f" The authorized resend differs in {labels}."
                await bridge.send_text("\n\n" + hint)
                meta["wairu.dev/providerRecovery"] = {**snapshot, "blocked": blocked["state"]}
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if blocked.get("state", "").startswith("editor_handoff_"):
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text(blocked["detail"] + " Send `resume` to reopen the recorded handoff.")
                meta["wairu.dev/editorHandoff"] = blocked["state"]
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
            if blocked.get("state") == _EDITOR_APPROVAL_PENDING:
                self.replayed_tools[bridge.session_id] = bridge.tools
                await bridge.send_text(blocked["detail"] + " Send `resume` to continue the recorded approval.")
                meta["wairu.dev/editorApproval"] = _EDITOR_APPROVAL_PENDING
                return PromptResponse(stop_reason="end_turn", field_meta=meta)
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
        if validation := receipts.closed.get("response_validation"):
            meta["wairu.dev/responseValidation"] = validation
            if reason := validation.get("reason"):
                response = response_failure_text(reason)
        streamed = "".join(bridge.stream)
        if response.strip() != streamed.strip():
            if streamed and response.startswith(streamed):
                await bridge.send_text(response[len(streamed):], message_id=bridge.stream_id)
            else:
                await bridge.send_text(response, message_id=f"{receipts.id}/turn.closed")
        if check := receipts.closed.get("required_check"):
            meta["wairu.dev/requiredCheck"] = check
            await bridge.send_verification(receipts.id, check)
        if spec := spec_completion_summary(receipts.closed.get("spec_verification")):
            meta["wairu.dev/specVerification"] = spec
            await bridge.send_spec_verification(receipts.id, spec, check)
        for row in bridge.steering:
            await bridge.send_steering(row["turn_id"], row["command_id"], row["content"])
        if receipts.background_questions and (
            any("answer_window_seconds" in question for question in receipts.questions.values())
            or await self._next_background(bridge.session_id)
        ):
            await self._show_background(bridge, receipts.id)
        last = receipts.steps[max(receipts.steps)] if receipts.steps else {}
        if receipts.closed.get("output_truncated") or last.get("stream_finish_reason") == "length":
            reason = "max_tokens"
        elif not last and response.startswith("Blocked by moderation:"):
            reason = "refusal"
        else:
            reason = "end_turn"
        return PromptResponse(stop_reason=reason, field_meta=meta)

    async def _swarm_control(self, session_id, action, target):
        if self.closing or not isinstance(session_id, str) or session_id not in self.sessions:
            raise _invalid("Load the owning Wairu session before controlling a swarm worker")
        try:
            return await asyncio.to_thread(control_member, self.journal, self.workspace, session_id, action, target)
        except (ValueError, OSError, sqlite3.Error) as exc:
            raise _invalid(str(exc)) from exc

    async def ext_method(self, method, params):
        action = SWARM_CONTROL_METHODS.get(method)
        if action is None:
            raise RequestError.method_not_found("_" + method)
        required = {"sessionId", "batchId", "ordinal", "generation"}
        if action == "steer":
            required |= {"messageId", "text"}
        if not isinstance(params, dict) or required != set(params) - {"_meta"}:
            raise _invalid("Supply " + ", ".join(sorted(required)))
        return await self._swarm_control(params["sessionId"], action, params)

    async def cancel(self, session_id, **kwargs):
        if bridge := self.active.get(session_id):
            await bridge.cancel()


def _keep_acp_journal_open(config, workspace):
    _, settings = resolve_config(config, scope="runtime", workspace=workspace).lookup(("wairu", "protocol"))
    # Keep offline commands and recovery available if the coding setting is invalid.
    with suppress(ValueError):
        return keep_coding_journal_open_from_config(settings)
    return False


async def serve_acp(workspace, config, *, engine="lite", edit_handoff=False, trace_options=None):
    """Give protocol framing its own pipe descriptor and send all other output to stderr."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=_ACP_BUFFER)
    read_transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(os.dup(0), "rb", buffering=0),
    )
    sys.stdout.flush()
    protocol_pipe = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    agent_class = WairuAcp
    if engine == "darwin":
        from wairu.host.acp_darwin import DarwinAcp

        agent_class = DarwinAcp
    async with AsyncExitStack() as lifetime:
        lifetime.callback(protocol_pipe.close)
        lifetime.callback(read_transport.close)
        keep_wal = await asyncio.to_thread(_keep_acp_journal_open, config, workspace)
        agent = agent_class(workspace, config, edit_handoff=edit_handoff, trace_options=trace_options)
        await lifetime.enter_async_context(agent.journal.retain_wal(enabled=keep_wal))
        lifetime.push_async_callback(agent.close)
        transport, protocol = await loop.connect_write_pipe(
            lambda: asyncio.streams.FlowControlMixin(loop=loop), protocol_pipe,
        )
        writer = asyncio.StreamWriter(transport, protocol, None, loop)
        await run_agent(agent, writer, reader, observers=[agent._advertise_commands_after_setup])
