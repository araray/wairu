"""Watch and review recorded turns through the workspace companion socket."""

import asyncio
import json
import re
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from hashlib import sha256
from time import time_ns
from uuid import uuid4

from avui import Application, LifecycleError
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentTranscript,
    AgentTranscriptModel,
    Label,
    Stack,
    TextView,
    TranscriptRole,
    TranscriptStatus,
)

from wairu.host.client import attach_host, interaction_arguments
from wairu.host.job_access import HostJobAccess, JobNotices, plain_output, run_job_command
from wairu.host.protocol import INTERACTION_DENIAL_REASON, TRANSCRIPT_WINDOW_LIMIT, TURN_RECEIPT_DARWIN, HostError
from wairu.sessions.coding_archive import describe_archive
from wairu.sessions.conversation_goals import format_conversation_goal, format_upcoming_goals, parse_upcoming_goal
from wairu.sessions.darwin_activity import format_darwin_receipt
from wairu.sessions.darwin_retry import format_darwin_provider_retry
from wairu.sessions.goal_run_requests import format_goal_run_request, parse_goal_run_control
from wairu.sessions.journal import JournalConflict
from wairu.sessions.provider_replay import parse_retry_read_timeout
from wairu.sessions.required_check import required_check_failed
from wairu.sessions.tool_outcomes import recorded_reply_notices, shell_exit_label
from wairu.sessions.transcript_tool_text import TOOL_TEXT_KIND
from wairu.sessions.turn_cancellation import describe_cancellation
from wairu.sessions.turn_recovery import format_turn_recovery, resend_cursor, retry_timeout_cursor
from wairu.sessions.turn_steering import describe_steering
from wairu.sessions.user_questions import (
    FORM_COMMANDS,
    QuestionFormDraft,
    describe_question,
    parse_question_command,
)
from wairu.spec_verification import spec_completion_failed
from wairu.tui.draft_editor import DraftComposer
from wairu.tui.interrupt import InterruptSurface
from wairu.tui.notices import ActivityNotices
from wairu.tui.tool_activity import tool_activity_label

_SYSTEM_ROWS = {
    "turn.cancelled": "Turn cancelled. Recorded effects remain available.",
    "turn.paused": "Headless turn paused. Resume from the owner CLI with its original profile.",
    "turn.resumed": "Headless turn resumed.",
    "archive.requested": "Turn archive requested.",
    "turn.archived": "Turn archived.",
    "recovery.blocked": "Turn recovery blocked.",
}
_APPROVAL_BYTES = 128 * 1024
_BACKGROUND_PAGE_SIZE = 8
_PAUSE_REPLY_UNAVAILABLE = "Pause reply unavailable. Retry /pause after reconnecting"
_CANCEL_REPLY_UNAVAILABLE = "Cancellation reply unavailable. Retry /cancel after reconnecting"
_STEER_REPLY_UNAVAILABLE = "Steering reply unavailable. Retry the unchanged correction after reconnecting"
_RESEND_REPLY_UNAVAILABLE = "Reply unavailable. Repeat the same /retry-provider command after reconnecting"
_ARCHIVE_REPLY_UNAVAILABLE = "Archive reply unavailable. Checking the original receipt. Repeat /archive to retry"
_ANSWER_REPLY_UNAVAILABLE = "Answer reply unavailable. Repeat the unchanged answer after reconnecting"
_DECISION_REPLY_UNAVAILABLE = "Decision reply unavailable. Repeat the same decision after reconnecting"
_PROMPT_REPLY_UNAVAILABLE = "Prompt reply unavailable. Retry the unchanged draft after reconnecting"
_DARWIN_PHASE_LABEL = {
    "plan": "Planning",
    "think": "Choosing the next action",
    "think_activity": "Choosing the next activity",
    "reflect": "Reviewing tool results",
    "finalize": "Writing the final answer",
    "response_repair": "Checking the structured response",
}


@dataclass(frozen=True)
class _AttachedReview:
    position: int
    engine: str
    turn_id: str
    request_id: str
    at: int
    arguments_digest: str | None = None


def _question_method(question, action):
    if "stage" in question:
        return f"question.background.{action}"
    return f"question.form.{action}" if "questions" in question else f"question.{action}"


def _review_details(title, arguments, diff):
    text = json.dumps(arguments, indent=2)
    if diff:
        if any(ch != "\n" and not ch.isprintable() for ch in diff):
            diff = "\n".join(json.dumps(line) for line in diff.split("\n"))
        text += f"\n{diff}"
    if len(title.encode("utf-8")) + 1 + len(text.encode("utf-8")) > _APPROVAL_BYTES or text.count("\n") >= 4096:
        raise ValueError("Approval details exceed the terminal review limit")
    return text


class TurnObserver:
    def __init__(self, endpoint, workspace, turn_id, *, conversation=False, include_darwin=False, backend=None,
                 config_path=None):
        self.endpoint = endpoint
        self.workspace = workspace
        self.turn_id = turn_id
        self.conversation = conversation
        self.include_darwin = include_darwin
        self.darwin = False if conversation else None
        self.darwin_transcript = False
        self.cursor = 0
        self.opened_transcript = False
        self.opening_through = None
        self.history_view = None
        self.goal_queue = None
        self.goal_view = None
        self.unconfirmed_goal_run = None
        self.goal_run_watch = None
        self.unconfirmed_schedule_change = None
        self.text_view = None
        self.receipt_available = False
        self.receipt_output = None
        self.pending = {}
        self.approval_notices = {}
        self.approval_view = None
        self.review = None
        self.unconfirmed = None
        self.approval_message = None
        self.latest_state = "open"
        self.client = None
        self._operator_peer = ContextVar("attached_operator_peer", default=None)
        self.action = None
        self.ready_position = 0
        self.unconfirmed_prompt = None
        self.submission = None
        self.cancel_target = None
        self.cancellation = None
        self.unconfirmed_cancel = None
        self.pause_target = None
        self.pause_receipt = None
        self.unconfirmed_pause = None
        self.steering = None
        self.unconfirmed_steer = None
        self.darwin_steering_at = None
        self.mixed_steering_target = None
        self.provider_retry_review = None
        self.provider_retry_unconfirmed = False
        self.archive_review = None
        self.unconfirmed_archive = None
        self.question = None
        self.question_notice = None
        self.question_block = None
        self.question_form = None
        self.unconfirmed_answer = None
        self.background_selection = None
        self.darwin_background_questions = False
        self.background_available = False
        self.background_page = None
        self.background_starts = (0,)
        self.live_key = None
        self.live_text = ""
        self.live_offset = 0
        self.live_visible = False
        self.live_progress = None
        self.live_darwin = None
        self.artifact_browser = None
        self.job_output = None
        self.attempt_view = None
        self.job_notices = JobNotices()
        self.review_notices = JobNotices(reviewers=True)
        self.jobs = HostJobAccess(self._connected, turn_id, conversation=conversation,
                                  output_connection=self._operator_connection)
        self.model = AgentTranscriptModel()
        self.transcript = AgentTranscript(WidgetConfig("turn-transcript", tab_index=2), model=self.model)
        title = "Wairu conversation" if conversation else "Wairu recorded turn"
        if include_darwin:
            title = "Wairu mixed conversation"
        self.app = Application(id="wairu-turn", title=title, backend=backend)
        from wairu.tui.theme_view import ThemeController

        self.theme = ThemeController(self.app, config_path)
        self.theme_picker = None
        self.composer = DraftComposer(
            WidgetConfig("turn-command", focusable=True, tab_index=1),
            suspend=getattr(self.app, "suspend_for", None), notice=lambda message: self.notices.announce(message),
            steering=True,
        )
        self.composer.set_submission_handler(self._submit)
        self.status = Label("Connecting to shared host…")
        self.live_heading = Label("")
        self.live_body = TextView(WidgetConfig("live-response", focusable=False))
        self.live_body.set_follow(True)
        self.question_view = TextView(WidgetConfig("question-form", focusable=True, tab_index=3))
        self.question_view.set_visibility(Visibility.HIDDEN)
        number = "position" if conversation else "sequence"
        self.approval_hint = f"/review [{number}] · /allow {number} · /deny {number} · /notices · Ctrl+Q"
        if include_darwin:
            self.approval_hint = "/history · /text POSITION · /notices · Ctrl+Q"
        self.help = Label(self.approval_hint)
        self.root = Stack(
            self.transcript, self.live_heading, self.live_body, self.question_view, self.status, self.help, self.composer,
        )
        self._layout_live(False)
        self.notices = ActivityNotices()
        self.surface = Stack(self.root, self.notices)
        self.surface.set_tracks([Length.fill(), Length.cells(0)])
        self.app.set_root(InterruptSurface(
            self.surface, interrupt=self._interrupt_foreground, notice=self.notices.announce,
            quit_terminal=lambda: self.app.stop(reason="quit confirmed"), review_approval=self._review_approval_shortcut,
        ))

    def _layout_live(self, visible):
        self.root.set_tracks([
            Length.fill(), Length.cells(1 if visible or self.live_progress or self.live_darwin else 0),
            Length.cells(5 if visible else 0),
            Length.cells(11 if self.question_form else 0), Length.cells(1), Length.cells(1), Length.cells(3),
        ])

    def _show_live(self, snapshot=None, *, disconnected=False):
        state = snapshot["state"] if snapshot else "idle"
        progress = snapshot.get("tool_progress") if snapshot else None
        darwin = self.live_darwin if disconnected else (
            snapshot if snapshot and snapshot.get("engine") == "darwin" and state != "idle" else None
        )
        progress_changed = bool(progress or darwin) != bool(self.live_progress or self.live_darwin)
        self.live_progress = progress
        self.live_darwin = darwin
        if not disconnected:
            key = (snapshot["turn_id"], snapshot["attempt_seq"]) if state != "idle" else None
            if key != self.live_key:
                self.live_key = key
                if self.live_text:
                    self.live_body.set_text("")
                self.live_text = ""
                self.live_offset = 0
            if state == "streaming":
                if (snapshot["offset"], len(snapshot["text"].encode())) >= (
                    self.live_offset, len(self.live_text.encode()),
                ):
                    if self.live_text != snapshot["text"]:
                        self.live_text = snapshot["text"]
                        self.live_body.set_text(self.live_text)
                    self.live_offset = snapshot["offset"]
        visible = bool(self.live_text)
        if visible != self.live_visible or progress_changed:
            self.live_visible = visible
            self._layout_live(visible)
        if visible:
            heading = "Live response" if state == "streaming" else "Live response paused · partial"
            if self.live_offset:
                heading += " · earlier text clipped"
            self.live_heading.set_text(heading)
        elif progress:
            self.live_heading.set_text(tool_activity_label(progress["name"], progress, "progress"))
        elif darwin:
            phase = _DARWIN_PHASE_LABEL.get(darwin["phase"], "Model request")
            if disconnected or state == "unavailable":
                detail = " · progress unavailable"
            elif frames := darwin["frames"]:
                detail = f" · {frames} stream {'frame' if frames == 1 else 'frames'}"
            else:
                detail = ""
            self.live_heading.set_text(f"Darwin · {phase}{detail}")

    def _clear_settled_preview(self, row, kind):
        turn_id = row.get("turn_id", self.turn_id)
        if kind == TOOL_TEXT_KIND and self.live_key == (turn_id, row["attempt_seq"]):
            self._show_live()
        if (
            self.live_key and self.live_key[0] == turn_id
            and kind in ("turn.closed", "turn.cancelled", "turn.paused", "archive.requested", "turn.archived", "recovery.blocked")
        ):
            self._show_live()

    def _record(self, row):
        kind, position = row["kind"], row.get("position", row["seq"])
        if kind == "recovery.blocked" and row.get("state") == "turn_cancelled":
            kind = "turn.cancelled"
        turn_id = row.get("turn_id", self.turn_id)
        self._clear_settled_preview(row, kind)
        if kind in ("turn.closed", "turn.cancelled", "archive.requested", "turn.archived"):
            self.pending = {key: request for key, request in self.pending.items()
                            if request.get("turn_id", self.turn_id) != turn_id}
        decision_position = None
        if kind == "approval.requested":
            self.pending[position] = row
        elif kind == "approval.decided":
            for request_position, request in self.pending.items():
                if request.get("turn_id", self.turn_id) == turn_id and request["request_id"] == row["request_id"]:
                    decision_position = request_position
                    break
            if decision_position is not None:
                del self.pending[decision_position]
        elif kind == "tool.result" and "call_id" in row and "step" in row:
            self.pending = {key: request for key, request in self.pending.items() if (
                request.get("turn_id", self.turn_id), request.get("step"), request.get("call_id"),
            ) != (turn_id, row["step"], row["call_id"])}
        self._append_record(self.model, row, decision_position=decision_position)

    def _append_record(self, model, row, *, decision_position=None, historical=False):
        kind, position = row["kind"], row.get("position", row["seq"])
        if kind == "recovery.blocked" and row.get("state") == "turn_cancelled":
            kind = "turn.cancelled"
        role, status = TranscriptRole.SYSTEM, TranscriptStatus.COMPLETE
        for entry in row.get("steering", ()):
            timestamp = int(datetime.fromisoformat(entry["timestamp"]).timestamp() * 1000)
            model.append_block(TranscriptRole.USER, f"Steer · {entry['text']}", timestamp)
        if kind in ("turn.opened", "turn.closed", TOOL_TEXT_KIND):
            role = TranscriptRole.USER if kind == "turn.opened" else TranscriptRole.ASSISTANT
            if (row.get("tool_stop") or (row.get("response_validation") or {}).get("status") == "invalid_response"
                    or required_check_failed(row.get("required_check"))
                    or spec_completion_failed(row.get("spec_verification"))):
                status = TranscriptStatus.FAILED
            text = row["text"]
            if len(text.encode("utf-8")) < row["text_bytes"]:
                text += f"\n[Preview · {row['text_bytes']} bytes · /text {position}]"
        elif kind == "approval.requested":
            if historical:
                text = f"{row['tool']} requested approval · {position}"
            else:
                text = f"{row['tool']} requires approval · Alt+R or /review {position}"
                status = TranscriptStatus.PENDING
        elif kind == "approval.decided":
            approval = f"Approval {decision_position}" if decision_position is not None else "Approval"
            text = f"{approval} {'allowed' if row['approved'] else 'denied'}."
        elif kind == "tool.result":
            text = f"{row['tool']} · {row['state']}"
            if error := row.get("error_code"):
                if error.replace("_", " ") != row["state"]:
                    text += " · " + error.replace("_", " ")
            if "exit_code" in row:
                text += " · " + shell_exit_label(row)
            if row["state"] in ("failed", "stale target"):
                status = TranscriptStatus.FAILED
                if self.receipt_available:
                    text += f" · /tools receipt {position}"
        elif not historical and kind == "recovery.blocked" and row.get("state") == "provider_outcome_unknown":
            text = "Model request unsettled · enter /recovery to inspect it"
        elif not historical and kind == "recovery.blocked" and row.get("state") == "outcome_unknown":
            text = "Unconfirmed operation · enter /archive-review to inspect the verified history"
        else:
            text = _SYSTEM_ROWS[kind]
        timestamp = int(datetime.fromisoformat(row["at"]).timestamp() * 1000)
        block = model.append_block(role, text, timestamp, status)
        if kind == "turn.closed":
            for notice in recorded_reply_notices(row):
                model.append_block(TranscriptRole.SYSTEM, notice, timestamp)
        return block

    def _sync_approval_notices(self):
        for position in self.approval_notices.keys() - self.pending.keys():
            self.notices.resolved(self.approval_notices.pop(position))
        for position in self.pending.keys() - self.approval_notices.keys():
            notice = self.notices.waiting(f"Approval waiting · Alt+R or /review {position}")
            if notice is not None:
                self.approval_notices[position] = notice

    def _pages(self, client, after, through, *, follow):
        options = {"follow": follow, "include_tool_text": True, "limit": TRANSCRIPT_WINDOW_LIMIT}
        if self.conversation:
            if self.include_darwin:
                options["include_darwin"] = True
                if follow and client.hello.get("mixed_turn_controls") == 1:
                    options["include_controls"] = True
            return client.conversation_pages(self.turn_id, after_position=after, through_position=through, **options)
        return client.transcript_pages(self.turn_id, after_seq=after, through_seq=through, **options)

    async def _open_transcript(self, client):
        if self.opened_transcript:
            return
        if "transcript.window" in client.hello["capabilities"]:
            mode = {"include_darwin": True} if self.include_darwin else {}
            window = await client.transcript_window(self.turn_id, conversation=self.conversation, **mode)
            self.cursor, self.opening_through = window["after"], window["through"]
            self.pending.update((row.get("position", row["seq"]), row) for row in window["pending_approvals"])
            if self.cursor:
                self.model.append_block(TranscriptRole.SYSTEM, "Earlier transcript available · /history", 0)
        self.opened_transcript = True

    async def _follow(self):
        method = "conversation.transcript" if self.conversation else "session.transcript"
        while True:
            try:
                async with attach_host(self.endpoint, workspace=self.workspace, request_timeout=3) as client:
                    if self.include_darwin:
                        await self._follow_mixed(client)
                        return
                    if self.darwin is not False and "darwin.turn.follow" in client.hello["capabilities"]:
                        await self._follow_darwin(client)
                    if self.darwin is True:
                        raise HostError("unavailable", "Shared host does not offer Darwin activity")
                    if method not in client.hello["capabilities"]:
                        self.status.set_text("Shared host does not offer the requested transcript")
                        return
                    methods = client.hello["capabilities"]
                    self.receipt_available = "turn.receipt" in methods
                    hint = "Enter sends · /review · /allow · /deny · /notices · Ctrl+Q" if (
                        self.conversation and "turn.submit" in methods
                    ) else self.approval_hint
                    if self.conversation and "conversation.usage" in methods:
                        hint = hint.replace("/notices", "/usage · /notices")
                    if self.conversation and "goal.queue.read" in methods:
                        hint = hint.replace("/notices", "/goal · /notices")
                    if "turn.attempts" in methods:
                        hint = hint.replace("/notices", "/status attempts · /notices")
                    if "turn.cancel" in methods:
                        hint = hint.replace("Ctrl+Q", "Ctrl+C stops · Ctrl+Q")
                    if "turn.steer" in methods:
                        hint = "Ctrl+S steer · " + hint
                    if "turn.provider_retry.inspect" in methods:
                        hint = hint.replace("Ctrl+Q", "/recovery · Ctrl+Q")
                    if "artifact.list" in methods:
                        hint = hint.replace("Ctrl+Q", "/artifacts · Ctrl+Q")
                    if "job.list" in methods:
                        hint = hint.replace("Ctrl+Q", "/jobs · Ctrl+Q")
                    if "schedule.list" in methods:
                        hint = "/schedule · " + hint
                    hint = f"/history · {hint}"
                    self.help.set_text(hint)
                    await self._open_transcript(client)
                    while True:
                        async for page in self._pages(client, self.cursor, self.opening_through, follow=True):
                            for row in page["records"]:
                                self._record(row)
                            self.cursor = page["next_after"]
                            if page["has_more"]:
                                continue
                            self.opening_through = None
                            self._sync_approval_notices()
                            self.ready_position = self.cursor
                            state = page.get("turn_state")
                            changed = self.client is None or self.latest_state != state
                            self.client = client
                            self.latest_state = state
                            if "turn.cancel" in methods and state in (None, "open", "paused"):
                                self.cancel_target = await client.cancellation_target(
                                    self.turn_id, conversation=self.conversation,
                                )
                            else:
                                self.cancel_target = None
                            if not self.conversation and "turn.pause" in methods and state in ("open", "paused"):
                                self.pause_target = await client.pause_target(self.turn_id)
                            else:
                                self.pause_target = None
                            can_pause = self.pause_target and self.pause_target["state"] == "ready"
                            self.help.set_text(f"/pause · {hint}" if can_pause else hint)
                            if changed and not self.action:
                                scope = f"turn {state}" if state else "watching conversation"
                                status = self.approval_message or f"Shared host connected · {scope}"
                                self.status.set_text(_STEER_REPLY_UNAVAILABLE if self.unconfirmed_steer else status)
                            if "session.live" in methods and state in (None, "open"):
                                self._show_live(await client.read_live_response(
                                    self.turn_id, conversation=self.conversation,
                                ))
                            else:
                                self._show_live()
                            if "question.pending" in methods and not self.action:
                                await self._refresh_question(client, reconnect=changed)
                            if "job.completions" in methods and not self.action:
                                await self.job_notices.poll(self.jobs, self.notices.job_completed)
                            if "job.review-completions" in methods and not self.action:
                                await self.review_notices.poll(self.jobs, self.notices.review_completed)
                            await self._refresh_submission(client)
                            if self.goal_run_watch and "goal.verified.run.status" in methods and not self.action:
                                receipt = await client.verified_goal_run_status(self.turn_id, self.goal_run_watch)
                                if receipt["state"] != "queued":
                                    self.goal_run_watch = None
                                    self.notices.announce(format_goal_run_request(receipt))
                            await self._refresh_cancellation(client)
                            await self._refresh_pause(client)
                            await self._refresh_steering(client)
                            await self._refresh_archive(client)
                        # A lost decision reply may remain unconfirmed even
                        # after the original coordinator closes the turn.
                        await asyncio.sleep(0.5)
            except (OSError, HostError) as exc:
                self.client = None
                self.cancel_target = None
                self.pause_target = None
                self.help.set_text(self.approval_hint)
                self._show_live(disconnected=True)
                if self.unconfirmed_pause is not None:
                    self.status.set_text(_PAUSE_REPLY_UNAVAILABLE)
                elif self.unconfirmed_cancel is not None:
                    self.status.set_text(_CANCEL_REPLY_UNAVAILABLE)
                elif self.unconfirmed_steer is not None:
                    self.status.set_text(_STEER_REPLY_UNAVAILABLE)
                elif self.provider_retry_unconfirmed:
                    self.status.set_text(_RESEND_REPLY_UNAVAILABLE)
                elif self.unconfirmed_answer is not None:
                    self.status.set_text(_ANSWER_REPLY_UNAVAILABLE)
                elif self.unconfirmed is not None:
                    self.status.set_text(_DECISION_REPLY_UNAVAILABLE)
                elif self.unconfirmed_prompt is not None:
                    self.status.set_text(_PROMPT_REPLY_UNAVAILABLE)
                else:
                    self.status.set_text(f"Shared host unavailable · {exc}")
                await asyncio.sleep(0.5)
            finally:
                self.client = None
                self.darwin_steering_at = None
                self.mixed_steering_target = None

    async def _follow_mixed(self, client):
        if client.hello.get("transcript_mixed") != 1:
            raise HostError("unavailable", "Shared host does not offer mixed conversation transcripts")
        await self._open_transcript(client)
        questions = client.hello.get("question_conversation_mixed") == 1
        methods = client.hello["capabilities"]
        self.receipt_available = TURN_RECEIPT_DARWIN in methods
        approvals = "conversation.approvals" in methods
        live = client.hello.get("darwin_live") == 1 and "session.live" in methods
        hint = self.approval_hint
        if "goal.queue.read" in methods:
            hint = f"/goal · {hint}"
        if self.receipt_available:
            hint = f"/tools receipt POSITION · {hint}"
        if approvals:
            hint = f"Alt+R or /review · {hint}"
        if questions and "question.background.list" in methods:
            hint = f"/questions · {hint}"
        if client.hello.get("darwin_jobs") == 1:
            hint = f"/jobs · {hint}"
        if client.hello.get("mixed_turn_submissions") == 1 and "turn.submit" in methods:
            hint = f"Enter sends · {hint}"
        self.help.set_text(hint)
        async for page in self._pages(client, self.cursor, self.opening_through, follow=True):
            for row in page["records"]:
                self._clear_settled_preview(row, row["kind"])
                self._append_record(self.model, row, historical=True)
            self.cursor = page["next_after"]
            if not page["has_more"]:
                self.opening_through = None
                self.ready_position = self.cursor
                connected = self.client is None
                if connected:
                    writable = any(method in methods for method in (
                        "question.answer", "interaction.decide", "darwin.review.decide", "turn.steer", "turn.pause", "turn.cancel",
                        "turn.submit",
                    ))
                    label = "writable host" if writable else "read-only"
                    if self.unconfirmed_answer is not None:
                        label = "repeat the unchanged answer to check its receipt"
                    elif self.unconfirmed is not None:
                        label = "repeat the same decision to check its receipt"
                    elif self.unconfirmed_pause is not None:
                        label = "repeat /pause to check its receipt"
                    elif self.unconfirmed_cancel is not None:
                        label = "repeat /cancel to check its receipt"
                    elif self.unconfirmed_steer is not None:
                        label = "retry the unchanged correction to check its receipt"
                    elif self.unconfirmed_prompt is not None:
                        label = "retry the unchanged prompt to check its receipt"
                    self.status.set_text(self.approval_message or f"Mixed transcript connected · {label}")
                    self.client = client
                self._mixed_control_targets(page.get("controls"), methods, hint)
                if live:
                    preview = await client.read_live_response(self.turn_id, conversation=True, include_darwin=True)
                    if preview["position"] is None or preview["position"] <= self.cursor:
                        self._show_live(preview)
                elif connected:
                    self._show_live()
                if not self.action:
                    pending = await client.mixed_pending_approvals(self.turn_id) if approvals else ()
                    self.pending = {row["position"]: row for row in pending if row["position"] <= self.cursor}
                    self._sync_approval_notices()
                if questions and "question.pending" in methods and not self.action:
                    await self._refresh_question(client, reconnect=connected)
                await self._refresh_cancellation(client)
                await self._refresh_pause(client)
                await self._refresh_steering(client)
                await self._refresh_submission(client)
                await self._refresh_archive(client)

    def _mixed_control_targets(self, controls, methods, hint):
        self.mixed_steering_target = self.cancel_target = self.pause_target = None
        if controls:
            turn, at = controls["turn_id"], controls["steering_at"]
            if at is not None and "turn.steer" in methods:
                self.mixed_steering_target = (turn, at)
            if interrupt := controls["interrupt"]:
                target = {"turn_id": turn, "at": interrupt["at"], "state": interrupt["state"]}
                if interrupt["action"] == "pause" and "turn.pause" in methods:
                    self.pause_target = target
                elif interrupt["action"] == "cancel" and "turn.cancel" in methods:
                    self.cancel_target = target
        if self.mixed_steering_target or self.unconfirmed_steer:
            hint = f"Ctrl+S steer · {hint}"
        if self.unconfirmed_pause or (self.pause_target and self.pause_target["state"] == "ready"):
            hint = f"Ctrl+C or /pause · {hint}"
        elif self.unconfirmed_cancel or (self.cancel_target and self.cancel_target["state"] == "ready"):
            hint = f"Ctrl+C or /cancel · {hint}"
        self.help.set_text(hint)

    async def _follow_darwin(self, client):
        try:
            page = await client.darwin_activity(self.turn_id, after=self.cursor)
        except HostError as exc:
            if self.darwin is not None or exc.error["code"] != "not_found":
                raise
            self.darwin = False
            return
        self.darwin = True
        self.client = client
        self.receipt_available = TURN_RECEIPT_DARWIN in client.hello["capabilities"]
        previous_status = None
        interactive = page.get("interactive", True)
        live = interactive and client.hello.get("darwin_live") == 1 and "session.live" in client.hello["capabilities"]
        writable = "darwin.review.decide" in client.hello["capabilities"]
        self.darwin_transcript = client.hello.get("transcript_darwin") == 1
        hint = self.approval_hint if writable else "Alt+R or /review · Read-only host · /notices · Ctrl+Q"
        if not interactive:
            hint = "/notices · Ctrl+Q"
        if self.darwin_transcript:
            hint = f"/history · /text SEQUENCE · {hint}"
        if self.receipt_available:
            hint = f"/tools receipt SEQUENCE · {hint}"
        if client.hello.get("darwin_provider_retry") == 1:
            hint = f"/recovery · Ctrl+Q · {hint.removesuffix(' · Ctrl+Q')}"
        if client.hello.get("darwin_jobs") == 1:
            hint = f"/jobs · {hint}"
        self.help.set_text(hint)
        while True:
            dialogue = {}
            if self.darwin_transcript and any(event["type"] in {"darwin.opened", "darwin.completed"}
                                              for row in page["records"] for event in row["events"]):
                async for transcript in self._pages(client, self.cursor, page["next_after"], follow=False):
                    dialogue.update((row["seq"], row) for row in transcript["records"]
                                    if row["kind"] in {"turn.opened", "turn.closed"})
            for row in page["records"]:
                if message := dialogue.get(row["seq"]):
                    self._record(message)
                    continue
                text = format_darwin_receipt({**row, "sequence": row["seq"]})
                stamp = int(datetime.fromisoformat(row["at"]).timestamp() * 1000)
                self.model.append_block(TranscriptRole.SYSTEM, plain_output(text), stamp)
            self.cursor = page["next_after"]
            self.ready_position = self.cursor
            if not page["has_more"]:
                state = self.latest_state = page["state"]
                steerable = state == "open" and page.get("steering_enabled") and "turn.steer" in client.hello["capabilities"]
                self.darwin_steering_at = page["through_seq"] if steerable else None
                self.darwin_background_questions = page.get("background_questions_enabled", False)
                pause = page.get("pause_target") or {}
                self.pause_target = pause if client.hello.get("darwin_pause") == 1 and "turn.pause" in client.hello["capabilities"] else None
                controls = f"Ctrl+S steer · {hint}" if steerable else hint
                if self.pause_target and pause["state"] == "ready":
                    controls = "Ctrl+C or /pause · " + controls
                if self.darwin_background_questions:
                    controls = "/questions · " + controls
                if controls != self.help.text:
                    self.help.set_text(controls)
                review = page["review"]
                self.pending = {review["seq"]: review} if review else {}
                self._sync_approval_notices()
                status = f"Shared Darwin · {state}"
                if state == "open":
                    status += " · owner active" if page["owner_active"] else " · owner offline"
                if page["local_review"]:
                    status += " · review in the owning terminal"
                if pause.get("state") in ("queued", "paused"):
                    status = self._pause_label(pause["state"])
                if status != previous_status and not self.action:
                    message = self.approval_message or status
                    if self.unconfirmed_steer:
                        message = _STEER_REPLY_UNAVAILABLE
                    elif self.provider_retry_unconfirmed:
                        message = _RESEND_REPLY_UNAVAILABLE
                    elif self.unconfirmed_pause:
                        message = _PAUSE_REPLY_UNAVAILABLE
                    self.status.set_text(message)
                    previous_status = status
                await self._refresh_pause(client)
                await self._refresh_steering(client)
                if live:
                    preview = await client.read_live_response(self.turn_id, include_darwin=True)
                    if preview["attempt_seq"] is None or preview["attempt_seq"] <= self.cursor:
                        self._show_live(preview)
                if page.get("questions_enabled") and client.hello.get("darwin_questions") == 1 and not self.action:
                    await self._refresh_question(client)
                await asyncio.sleep(0.5)
            page = await client.darwin_activity(self.turn_id, after=self.cursor)

    def _interrupt_foreground(self):
        if self.theme_picker is not None:
            asyncio.get_running_loop().call_soon(self.theme_picker.restore)
            return True
        if self.goal_queue is not None:
            return True
        if self.text_view is not None:
            asyncio.get_running_loop().call_soon(self._close_text)
            return True
        if self.history_view is not None:
            asyncio.get_running_loop().call_soon(self._close_history)
            return True
        if self.approval_view is not None:
            asyncio.get_running_loop().call_soon(self.approval_view.back)
            return True
        if self.unconfirmed_pause or (
            not self.unconfirmed_cancel and (self.darwin or self.include_darwin)
            and self.pause_target and self.pause_target["state"] == "ready"
        ):
            self._submit("/pause", self._interrupt_result)
            return True
        if not self.unconfirmed_cancel and (not self.cancel_target or self.cancel_target["state"] == "idle"):
            return False
        self._submit("/cancel", self._interrupt_result)
        return True

    def _interrupt_result(self, accepted, message):
        if not accepted:
            self.notices.waiting(message)

    def _submit(self, draft, done):
        if self.action is not None:
            done(False, "A review or decision is in progress")
            return
        self.approval_message = None
        self.action = asyncio.create_task(self._command(draft, done, steer=self.composer.steering_submission))

    async def _command(self, draft, done, *, steer=False):
        connections = AsyncExitStack()
        try:
            words = draft.split()
            if not words:
                raise ValueError("Enter /review, /allow, or /deny")
            command, *rest = words
            receipt_command = command == "/tools" and rest[:1] == ["receipt"]
            if steer or (command not in {"/quit", "/editor", "/notices", "/theme", "/history", "/text"}
                         and not receipt_command):
                await connections.enter_async_context(self._operator_connection())
            peer = self._operator_or_watcher()
            darwin_jobs = peer is not None and peer.hello.get("darwin_jobs") == 1
            if self.include_darwin:
                allowed = {"/history", "/text", "/theme", "/notices", "/quit"}
                if receipt_command and self.receipt_available:
                    allowed.add("/tools")
                if peer is not None:
                    if "goal.queue.read" in peer.hello["capabilities"] and (not rest or rest[0] in {"status", "next"}):
                        allowed.add("/goal")
                    if darwin_jobs:
                        allowed.add("/jobs")
                    if peer.hello.get("question_conversation_mixed") == 1:
                        allowed.update(FORM_COMMANDS, ("/questions", "/question", "/withdraw"))
                    if "conversation.approvals" in peer.hello["capabilities"]:
                        allowed.update(("/review", "/allow", "/deny"))
                    if peer.hello.get("mixed_turn_controls") == 1:
                        allowed.update(("/pause", "/cancel", "/steer"))
                    if peer.hello.get("mixed_turn_submissions") == 1:
                        allowed.add("/send")
                if self.unconfirmed is not None:
                    allowed.update(("/allow", "/deny"))
                if self.unconfirmed_pause is not None:
                    allowed.add("/pause")
                if self.unconfirmed_cancel is not None:
                    allowed.add("/cancel")
                if self.unconfirmed_steer is not None:
                    allowed.add("/steer")
                if self.unconfirmed_prompt is not None:
                    allowed.add("/send")
                selected = "/steer" if steer else command if command.startswith("/") else "/send"
                if selected not in allowed:
                    raise ValueError("Attach to the source turn for that action.")
            if steer:
                await self._steer_turn(draft.strip())
            elif command == "/quit" and not rest:
                self.app.stop(reason="operator quit")
            elif command == "/editor":
                args = draft.split(maxsplit=1)
                self.notices.announce(self.composer.configure_editor(args[1].strip() if rest else ""))
            elif command == "/notices":
                if rest:
                    raise ValueError("Use /notices")
                if not self.notices.open_history():
                    raise ValueError("Notification history unavailable")
            elif command == "/theme":
                await self._theme_command(draft.split(maxsplit=1)[1] if rest else "")
            elif self.darwin and command not in ("/review", "/allow", "/deny", "/steer", "/pause", "/recovery", "/retry-provider", *FORM_COMMANDS) and not (
                (self.darwin_transcript and command in ("/history", "/text"))
                or (self.receipt_available and receipt_command)
                or (darwin_jobs and command == "/jobs")
                or (self.darwin_background_questions and command in ("/questions", "/question", "/withdraw"))
            ):
                extra = ", /history, /text SEQUENCE" if self.darwin_transcript else ""
                raise ValueError(f"Use /review, /allow SEQUENCE, /deny SEQUENCE{extra}, or /quit")
            elif command == "/history" and not rest:
                await self._open_history()
            elif command == "/text":
                if len(rest) != 1 or not re.fullmatch(r"[1-9][0-9]{0,18}", rest[0]):
                    coordinate = "POSITION" if self.conversation else "SEQUENCE"
                    raise ValueError(f"Use /text {coordinate}, or open /history and press Enter on saved text")
                await self._open_text(int(rest[0]))
            elif receipt_command:
                await self._show_tool_receipt(" ".join(rest[1:]))
            elif command == "/usage":
                if rest or not self.conversation:
                    raise ValueError("Use /usage when attached with --conversation")
                await self._show_usage()
            elif command == "/goal":
                await self._goal_command(draft.split(maxsplit=2)[1:])
            elif command == "/schedule":
                await self._schedule_command(draft.split(maxsplit=1)[1] if rest else "")
            elif command == "/status" and rest[:1] == ["attempts"]:
                await self._open_attempts(rest[1:])
            elif command == "/cancel" and not rest:
                await self._cancel_turn()
            elif command == "/pause" and not rest:
                await self._pause_turn()
            elif command == "/steer":
                if not rest:
                    raise ValueError("Enter /steer followed by the correction")
                await self._steer_turn(draft.split(maxsplit=1)[1])
            elif command == "/recovery" and not rest:
                await self._review_provider_recovery()
            elif command == "/retry-provider":
                if (len(rest) not in (1, 3) or not re.fullmatch(r"[1-9][0-9]{0,18}", rest[0])
                        or (len(rest) == 3 and rest[1] != "--retry-read-timeout")):
                    raise ValueError("Use /retry-provider CURSOR [--retry-read-timeout SECONDS] from /recovery")
                seconds = parse_retry_read_timeout(rest[2]) if len(rest) == 3 else None
                await self._authorize_provider_retry(int(rest[0]), http_read_timeout=seconds)
            elif command == "/archive-review" and not rest:
                await self._review_archive()
            elif command == "/archive":
                if len(rest) != 1 or not re.fullmatch(r"[1-9][0-9]{0,18}", rest[0]):
                    raise ValueError("Use /archive CURSOR from /archive-review")
                await self._archive_turn(int(rest[0]))
            elif command in FORM_COMMANDS:
                await self._answer_question(draft)
            elif command == "/questions":
                if len(rest) > 1 or (rest and rest[0] not in ("next", "back", "refresh")):
                    raise ValueError("Use /questions [next|back|refresh]")
                await self._list_background_questions(rest[0] if rest else None)
            elif command == "/question" and len(rest) == 1:
                await self._select_background_question(rest[0])
            elif command == "/withdraw" and len(rest) == 1:
                await self._withdraw_question(rest[0])
            elif command == "/artifacts":
                if len(rest) > 1:
                    raise ValueError("Use /artifacts [TURN_ID]")
                await self._open_artifacts(rest[0] if rest else self.turn_id)
            elif command == "/jobs":
                await self._job_command(rest)
            elif self.conversation and (not command.startswith("/") or (command == "/send" and rest)):
                text = draft.split(maxsplit=1)[1] if command == "/send" else draft
                await self._send_prompt(text)
            elif command == "/review" and not rest and len(self.pending) == 1:
                await self._review(next(iter(self.pending)))
            elif command == "/deny" and rest and re.fullmatch(r"[1-9][0-9]{0,18}", rest[0]):
                reason = draft.split(maxsplit=2)[2] if len(rest) > 1 else None
                await self._decide(int(rest[0]), False, reason=reason)
            elif len(rest) == 1 and re.fullmatch(r"[1-9][0-9]{0,18}", rest[0]):
                seq = int(rest[0])
                if command == "/review":
                    await self._review(seq)
                elif command == "/allow":
                    await self._decide(seq, True)
                else:
                    raise ValueError("Enter /review, /allow, or /deny")
            else:
                coordinate = "position" if self.conversation else "sequence"
                raise ValueError(f"Use /review [{coordinate}], /allow {coordinate}, /deny {coordinate} [reason], or /quit")
        except (OSError, ValueError, LifecycleError) as exc:
            self.status.set_text(str(exc))
            done(False, str(exc))
        else:
            done(True, "")
        finally:
            try:
                await connections.aclose()
            finally:
                self.action = None

    def _current_operator(self):
        peer = self._operator_peer.get()
        return peer[1] if peer and peer[0] is asyncio.current_task() else None

    def _operator_or_watcher(self):
        return self._current_operator() or self.client

    @asynccontextmanager
    async def _operator_connection(self):
        """Share one socket within an action and keep it separate from transcript polling."""
        if client := self._current_operator():
            yield client
            return
        async with attach_host(self.endpoint, workspace=self.workspace, request_timeout=3) as client:
            token = self._operator_peer.set((asyncio.current_task(), client))
            try:
                yield client
            finally:
                self._operator_peer.reset(token)

    def _connected(self, method):
        peer = self._operator_or_watcher()
        if peer is None:
            raise ValueError("Wait for the shared host to reconnect")
        if method not in peer.hello["capabilities"]:
            if method in ("interaction.decide", "darwin.review.decide", "job.stop", "job.detach"):
                raise ValueError("Shared host is read-only")
            if method == "turn.submit":
                raise ValueError("Prompt submission unavailable on this host")
            if method.startswith("goal."):
                raise ValueError("This host does not offer that goal operation")
            if method.startswith("schedule."):
                raise ValueError("This host does not offer that schedule operation")
            if method == "turn.cancel":
                raise ValueError("Cancellation unavailable on this host")
            if method == "turn.pause":
                raise ValueError("Pause unavailable on this host")
            if method == "turn.steer":
                raise ValueError("Steering unavailable on this host")
            if method == "turn.provider_retry.authorize":
                raise ValueError("This shared host does not authorize provider resends")
            if method == "turn.archive":
                raise ValueError("This shared host does not archive turns")
            if method in ("question.answer", "question.form.answer", "question.background.answer",
                          "question.background.withdraw"):
                raise ValueError("This shared host does not accept answers")
            raise ValueError("Review unavailable")
        return peer

    async def _show_usage(self):
        from wairu.repl.usage_stats import format_attached_conversation_usage

        report = await self._connected("conversation.usage").read_conversation_usage(self.turn_id)
        text = format_attached_conversation_usage(report)
        self.model.append_block(TranscriptRole.SYSTEM, text, 0, TranscriptStatus.COMPLETE)

    async def _schedule_command(self, arguments):
        from wairu.repl.schedule_commands import format_schedule_view, parse_schedule_command

        operation, params = parse_schedule_command(arguments)
        client = self._connected(f"schedule.{operation}")
        if operation == "change":
            if self.unconfirmed_schedule_change is None or self.unconfirmed_schedule_change[0] != params:
                self.unconfirmed_schedule_change = params, uuid4().hex
            try:
                view = await client.schedule_view(operation, **params, command_id=self.unconfirmed_schedule_change[1])
            except HostError:
                self.unconfirmed_schedule_change = None
                raise
            self.unconfirmed_schedule_change = None
        else:
            view = await client.schedule_view(operation, **params)
        text = format_schedule_view(operation, view, params)
        self.model.append_block(TranscriptRole.SYSTEM, text, time_ns() // 1_000_000, TranscriptStatus.COMPLETE)

    async def _theme_command(self, arguments):
        text = await self.theme.command(arguments, self._open_theme_picker)
        if text:
            self.model.append_block(TranscriptRole.SYSTEM, text, time_ns() // 1_000_000, TranscriptStatus.COMPLETE)

    def _open_theme_picker(self):
        from wairu.tui.theme_view import ThemePicker

        if self.root.visibility is not Visibility.VISIBLE:
            raise ValueError("Close the current inspection view first")
        view = ThemePicker(self.theme, self._close_theme_picker)
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self.theme_picker = view
        self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
        self.root.set_visibility(Visibility.HIDDEN)
        tree.focus_manager.request_focus(view.choices, "theme-picker")

    def _close_theme_picker(self, view, text):
        if self.theme_picker is view and (tree := self.surface.tree) is not None:
            self.theme_picker = None
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-theme-picker")
            tree.unmount(view.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])
            if text:
                self.model.append_block(TranscriptRole.SYSTEM, text, time_ns() // 1_000_000, TranscriptStatus.COMPLETE)

    async def upcoming_goals(self, action="list", identifier=None, value=None, *, expected=None):
        async with self._operator_connection():
            if action == "list" or self.goal_view is None:
                self.goal_view = await self._connected("goal.queue.read").read_goal_queue(self.turn_id)
            if action != "list":
                view = self.goal_view
                if expected is not None and view["entries"] != expected:
                    raise JournalConflict("The upcoming goals changed. Review the updated queue and try again.")
                try:
                    self.goal_view = await self._connected("goal.queue.change").change_goal_queue(
                        self.turn_id, action, at=view["at"], identifier=identifier, value=value,
                    )
                except HostError as exc:
                    if exc.error["code"] == "conflict":
                        self.goal_view = None
                        raise JournalConflict(str(exc)) from exc
                    raise
        return self.goal_view["entries"], None

    async def _goal_command(self, words):
        from wairu.sessions.verified_goals import (
            VERIFIED_CHANGE_FIELDS, _revision, format_verified_goal, parse_verified_goal_change,
        )

        if not self.conversation:
            raise ValueError("Use /goal when attached with --conversation")
        args = words[1].strip() if len(words) > 1 else ""
        if not words or words == ["status"]:
            await self.upcoming_goals()
            text = format_conversation_goal(self.goal_view["goal"], armed=None)
            if self.goal_view["start_requested"]:
                text += "\nStart requested · waiting for the owner · /goal next withdraw"
            methods = self._connected("goal.queue.read").hello["capabilities"]
            if "goal.verified.read" in methods:
                client = self._connected("goal.verified.read")
                text += "\n\n" + format_verified_goal(await client.read_verified_goal(self.turn_id))
                receipt = await client.verified_goal_run_status(self.turn_id) if "goal.verified.run.status" in methods else None
                if receipt:
                    text += "\n" + format_goal_run_request(receipt)
        elif words[0] == "next":
            entries, _ = await self.upcoming_goals(*parse_upcoming_goal(args))
            if args == "manage":
                from wairu.tui.goal_queue import GoalQueue

                read_only = "goal.queue.change" not in self._connected("goal.queue.read").hello["capabilities"]
                view = GoalQueue(self, entries, self._close_goal_queue, read_only=read_only)
                tree = self.surface.tree
                tree.mount(self.surface, view)
                self.goal_queue = view
                self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
                self.root.set_visibility(Visibility.HIDDEN)
                tree.focus_manager.request_focus(view.choices, "goal-queue")
                return
            text = format_upcoming_goals(entries, start_requested=self.goal_view["start_requested"])
        elif words[0] == "history":
            view = await self._connected("goal.verified.history").verified_goal_history(
                self.turn_id, after=_revision(args) if args else 0,
            )
            text = format_verified_goal(view)
        elif words[0] == "run":
            text = await self._goal_run_command(args)
        elif words[0] in VERIFIED_CHANGE_FIELDS:
            action = words[0]
            at, fields = parse_verified_goal_change(action, args)
            client = self._connected("goal.verified.change")
            if at is None:
                at = (await client.read_verified_goal(self.turn_id))["at"]
            text = format_verified_goal(await client.change_verified_goal(self.turn_id, action, at=at, **fields))
        else:
            raise ValueError("Use /goal status, /goal next, /goal history or /goal run AT")
        self.model.append_block(TranscriptRole.SYSTEM, text, time_ns() // 1_000_000, TranscriptStatus.COMPLETE)

    async def _goal_run_command(self, args):
        from wairu.sessions.foreground_goals import parse_goal_run

        control = parse_goal_run_control(args)
        if control and control[0] == "status":
            receipt = await self._connected("goal.verified.run.status").verified_goal_run_status(
                self.turn_id, control[1],
            )
        elif control:
            receipt = await self._connected("goal.verified.run.withdraw").withdraw_verified_goal_run(self.turn_id, control[1])
        else:
            at, options = parse_goal_run(args)
            client = self._connected("goal.verified.run.submit")
            if self.unconfirmed_goal_run is None or self.unconfirmed_goal_run[:2] != (at, options):
                self.unconfirmed_goal_run = at, options, uuid4().hex
            try:
                receipt = await client.submit_verified_goal_run(self.turn_id, self.unconfirmed_goal_run[2], at=at, **options)
            except HostError:
                self.unconfirmed_goal_run = None
                raise
            self.unconfirmed_goal_run = None
        if receipt and receipt["state"] == "queued":
            self.goal_run_watch = receipt["command_id"]
        elif receipt and receipt["command_id"] == self.goal_run_watch:
            self.goal_run_watch = None
        return format_goal_run_request(receipt)

    def _close_goal_queue(self, view):
        if self.goal_queue is view and (tree := self.surface.tree) is not None:
            self.goal_queue = None
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-goal-queue")
            tree.unmount(view.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])

    async def _show_tool_receipt(self, query):
        from wairu.host.artifact_access import visible_artifact_text
        from wairu.repl.tool_inventory import parse_tool_receipt_options
        from wairu.sessions.tool_inventory_receipts import format_tool_receipt

        coordinate, options = parse_tool_receipt_options(query, attached=True)
        expected = None
        if options.output and options.offset and self.receipt_output and self.receipt_output[0] == coordinate:
            expected = self.receipt_output[1]
        async with attach_host(self.endpoint, workspace=self.workspace) as client:
            report = await client.read_tool_receipt(
                self.turn_id, coordinate, conversation=self.conversation, output=options.output,
                include_darwin=self.include_darwin,
                offset=options.offset or 0, limit=options.limit, expected=expected,
            )
        if options.output:
            self.receipt_output = (coordinate, report)
        text = format_tool_receipt(report, coordinate=coordinate)
        self.model.append_block(TranscriptRole.SYSTEM, visible_artifact_text(text), time_ns() // 1_000_000,
                                TranscriptStatus.COMPLETE)

    async def _open_history(self):
        from wairu.tui.transcript_history import TranscriptHistoryView

        async def read(after, through):
            async with attach_host(self.endpoint, workspace=self.workspace) as client:
                return [row async for page in self._pages(client, after, through, follow=False) for row in page["records"]]

        through = self.ready_position
        after = max(0, through - TRANSCRIPT_WINDOW_LIMIT)
        records = await read(after, through)
        view = TranscriptHistoryView(
            records, through, read, self._append_record, self._open_text, self._close_history,
            conversation=self.conversation,
        )
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self.history_view = view
        self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
        self.root.set_visibility(Visibility.HIDDEN)
        tree.focus_manager.request_focus(view.transcript, "transcript-history")

    def _close_history(self):
        if self.history_view is not None and (tree := self.surface.tree) is not None:
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-transcript-history")
            tree.unmount(self.history_view.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])
            self.history_view = None

    async def _open_text(self, coordinate, record=None):
        from wairu.tui.transcript_text import TEXT_PAGE_REQUEST, TranscriptTextView

        async def read(offset, expected):
            async with attach_host(self.endpoint, workspace=self.workspace) as client:
                mode = {"include_darwin": True} if self.include_darwin else {}
                return await client.transcript_text_range(
                    self.turn_id, coordinate, conversation=self.conversation, offset=offset,
                    limit=TEXT_PAGE_REQUEST, expected=expected, **mode,
                )

        page, data = await read(0, record)
        title = f"Transcript text · sequence {page['seq']}"
        if self.conversation:
            source = page["turn_id"] if self.include_darwin else page["turn_id"][:8]
            title += f" · position {coordinate} · turn {source}"
        view = TranscriptTextView(page, data, title, read, self._close_text)
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self.text_view = view
        previous = self.history_view or self.root
        previous.set_visibility(Visibility.HIDDEN)
        self.surface.set_tracks([Length.cells(0)] * (3 if self.history_view else 2) + [Length.fill()])
        tree.focus_manager.request_focus(view.body, "transcript-text")

    def _close_text(self):
        if self.text_view is not None and (tree := self.surface.tree) is not None:
            previous = self.history_view or self.root
            previous.set_visibility(Visibility.VISIBLE)
            target = self.history_view.transcript if self.history_view else self.composer
            tree.focus_manager.request_focus(target, "close-transcript-text")
            tree.unmount(self.text_view.identifier)
            tracks = [Length.cells(0), Length.cells(0), Length.fill()] if self.history_view else [Length.fill(), Length.cells(0)]
            self.surface.set_tracks(tracks)
            self.text_view = None

    async def _open_attempts(self, terms):
        from wairu.sessions.recorded_provider import parse_turn_attempt_options
        from wairu.tui.attempt_history import AttemptHistoryView

        if self.artifact_browser is not None or self.job_output is not None or self.attempt_view is not None:
            raise ValueError("Close the current inspection view first")
        options = parse_turn_attempt_options(terms, default_turn=self.turn_id)
        turn_id = options["turn_id"]
        if not self.conversation and turn_id != self.turn_id:
            raise ValueError("Request history must use the attached turn")

        async def read(before):
            async with self._operator_connection() as client:
                return await client.read_turn_attempts(
                    turn_id, anchor_turn_id=self.turn_id if self.conversation else None,
                    limit=options.get("limit", 12), before=before,
                )

        async def read_tools(sequence):
            async with self._operator_connection() as client:
                return await client.turn_tools(turn_id, attempt=sequence)

        before = options.get("before")
        report = await read(before)
        peer = self._operator_or_watcher()
        tools = read_tools if peer is not None and "turn.tools" in peer.hello["capabilities"] else None
        view = AttemptHistoryView(report, before, read, tools, self._close_attempts)
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
        view.focus()
        self.root.set_visibility(Visibility.HIDDEN)
        self.attempt_view = view

    def _close_attempts(self):
        if self.attempt_view is not None and (tree := self.surface.tree) is not None:
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-attempt-history")
            tree.unmount(self.attempt_view.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])
            self.attempt_view = None

    async def _job_command(self, args):
        if args[:1] != ["follow"]:
            self.model.append_block(TranscriptRole.SYSTEM, await run_job_command(self.jobs, args), 0, TranscriptStatus.COMPLETE)
            return
        if self.artifact_browser is not None or self.job_output is not None:
            raise ValueError("Close the current inspection view first")
        from wairu.tui.job_output import open_job_output

        view = await open_job_output(self.jobs, args[1:], self._close_job_output)
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
        tree.focus_manager.request_focus(view.body, "follow-job")
        self.root.set_visibility(Visibility.HIDDEN)
        self.job_output = view

    def _close_job_output(self):
        if self.job_output is not None and (tree := self.surface.tree) is not None:
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-job")
            tree.unmount(self.job_output.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])
            self.job_output = None

    async def _open_artifacts(self, turn):
        from wairu.host.artifact_access import ArtifactAccess
        from wairu.tui.artifact_browser import ArtifactBrowser

        if self.job_output is not None:
            raise ValueError("Close the job output first")
        self._connected("artifact.list")
        access = ArtifactAccess(self.workspace, "turn", turn, socket_path=self.endpoint)
        catalog = await access.catalog()
        browser = ArtifactBrowser(access, catalog, self._close_artifacts)
        tree = self.surface.tree
        tree.mount(self.surface, browser)
        self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
        tree.focus_manager.request_focus(browser.selection, "open-artifacts")
        self.root.set_visibility(Visibility.HIDDEN)
        self.artifact_browser = browser

    def _close_artifacts(self):
        asyncio.get_running_loop().call_soon(self._return_to_turn)

    def _return_to_turn(self):
        if self.artifact_browser is not None and (tree := self.surface.tree) is not None:
            self.root.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(self.composer, "close-artifacts")
            tree.unmount(self.artifact_browser.identifier)
            self.surface.set_tracks([Length.fill(), Length.cells(0)])
            self.artifact_browser = None

    def _show_cancellation(self, receipt):
        self.cancellation = receipt
        self.status.set_text(describe_cancellation(receipt))

    async def _refresh_cancellation(self, client):
        receipt = self.cancellation
        if ("turn.cancel.status" in client.hello["capabilities"] and receipt and not self.action
                and receipt["state"] in ("queued", "stopped")):
            current = await client.turn_cancellation(receipt["turn_id"], receipt["command_id"])
            if current != receipt:
                self._show_cancellation(current)

    async def _cancel_turn(self):
        recovering = self.unconfirmed_cancel is not None
        client = self._connected("turn.cancel.status" if recovering else "turn.cancel")
        writable = "turn.cancel" in client.hello["capabilities"]
        if recovering:
            turn, command, at = self.unconfirmed_cancel
        else:
            target = self.cancel_target
            if target and target["state"] == "queued":
                raise ValueError("Cancellation is already queued for this turn")
            if not target or target["state"] != "ready":
                raise ValueError("No recorded turn to cancel")
            turn, at = target["turn_id"], target["at"]
            command = uuid4().hex
        try:
            if writable:
                receipt = await client.cancel_turn(turn, command, at=at)
            else:
                receipt = await client.turn_cancellation(turn, command)
        except OSError as exc:
            self.unconfirmed_cancel = (turn, command, at)
            raise ValueError(_CANCEL_REPLY_UNAVAILABLE) from exc
        except HostError as exc:
            if writable or exc.error["code"] != "not_found":
                self.unconfirmed_cancel = None
            raise
        if (receipt.get("turn_id"), receipt.get("command_id"), receipt.get("at")) != (turn, command, at):
            raise ValueError("Cancellation receipt does not match the original request")
        self.unconfirmed_cancel = None
        self._show_cancellation(receipt)

    def _show_pause(self, receipt):
        self.pause_receipt = receipt
        self.status.set_text(self._pause_label(receipt["state"]))

    def _pause_label(self, state):
        darwin = self.darwin or self.include_darwin
        return {
            "queued": "Darwin pause queued" if darwin else "Pause queued · active work can settle",
            "paused": "Darwin turn paused · resume from the original owner" if darwin else "Headless turn paused · resume from the owner CLI",
            "resumed": "Darwin turn resumed" if darwin else "Headless turn resumed",
            "superseded": "Turn ended before continuation",
        }[state]

    async def _refresh_pause(self, client):
        if ("turn.pause.status" in client.hello["capabilities"] and self.pause_receipt and not self.action
                and self.pause_receipt["state"] in ("queued", "paused")):
            current = await client.turn_pause(self.pause_receipt["turn_id"], self.pause_receipt["command_id"])
            if current != self.pause_receipt:
                self._show_pause(current)

    async def _pause_turn(self):
        if self.conversation and not self.include_darwin:
            raise ValueError("Attach directly to a recorded turn to pause it")
        recovering = self.unconfirmed_pause is not None
        client = self._connected("turn.pause.status" if recovering else "turn.pause")
        writable = "turn.pause" in client.hello["capabilities"]
        target = self.pause_target
        if recovering:
            turn, command, at = self.unconfirmed_pause
        elif ((self.darwin or self.include_darwin) and self.pause_receipt and self.pause_receipt["state"] == "queued"
              and target and target["turn_id"] == self.pause_receipt["turn_id"]):
            turn, command, at = (self.pause_receipt[key] for key in ("turn_id", "command_id", "at"))
        else:
            if target and target["state"] == "queued":
                raise ValueError("Pause is already queued for this turn")
            if target and target["state"] == "paused":
                raise ValueError(self._pause_label("paused"))
            if not target or target["state"] != "ready":
                raise ValueError("This turn cannot accept a pause now")
            turn, command, at = target["turn_id"], uuid4().hex, target["at"]
        try:
            if writable:
                receipt = await client.pause_turn(turn, command, at=at)
            else:
                receipt = await client.turn_pause(turn, command)
        except OSError as exc:
            self.unconfirmed_pause = (turn, command, at)
            raise ValueError(_PAUSE_REPLY_UNAVAILABLE) from exc
        except HostError as exc:
            if writable or exc.error["code"] != "not_found":
                self.unconfirmed_pause = None
            raise
        if (receipt.get("turn_id"), receipt.get("command_id"), receipt.get("at")) != (turn, command, at):
            raise ValueError("Pause receipt does not match the original request")
        self.unconfirmed_pause = None
        self._show_pause(receipt)

    def _show_steering(self, receipt):
        self.steering = receipt
        self.status.set_text(describe_steering(receipt))

    async def _refresh_steering(self, client):
        current = self.steering
        if ("turn.steer.status" in client.hello["capabilities"] and current and not self.action
                and current["state"] in ("queued", "admitted")):
            updated = await client.turn_steering(current["turn_id"], current["command_id"])
            if updated != current:
                self._show_steering(updated)

    async def _steer_turn(self, text):
        recovering = self.unconfirmed_steer is not None
        client = self._connected("turn.steer.receipt" if recovering else "turn.steer")
        writable = "turn.steer" in client.hello["capabilities"]
        if recovering:
            turn, command, at, original = self.unconfirmed_steer
            if text != original:
                raise ValueError("Retry the unchanged correction to check its receipt first")
        elif self.include_darwin:
            if self.mixed_steering_target is None:
                raise ValueError("The active turn has not offered shared steering")
            turn, at = self.mixed_steering_target
            command = uuid4().hex
        elif self.darwin:
            if self.darwin_steering_at is None:
                raise ValueError("This Darwin turn cannot accept steering now")
            turn, at, command = self.turn_id, self.darwin_steering_at, uuid4().hex
        else:
            target = self.cancel_target
            if not target or target["state"] != "ready":
                raise ValueError("No recorded turn to steer")
            turn, at = target["turn_id"], target["at"]
            command = uuid4().hex
        try:
            if writable:
                receipt = await client.steer_turn(turn, command, at=at, text=text)
            else:
                receipt = await client.steering_receipt(turn, command, at=at, text_sha256=sha256(text.encode()).hexdigest())
        except OSError as exc:
            self.unconfirmed_steer = (turn, command, at, text)
            raise ValueError(_STEER_REPLY_UNAVAILABLE) from exc
        except HostError as exc:
            if writable or exc.error["code"] != "not_found":
                self.unconfirmed_steer = None
            raise
        if (receipt.get("turn_id"), receipt.get("command_id"), receipt.get("at")) != (turn, command, at):
            raise ValueError("Steering receipt does not match the original request")
        self.unconfirmed_steer = None
        self._show_steering(receipt)

    async def _review_provider_recovery(self):
        client = self._connected("turn.provider_retry.inspect")
        if self.darwin and client.hello.get("darwin_provider_retry") != 1:
            raise ValueError("This host does not offer Darwin provider recovery")
        turn_id = self.turn_id
        if self.conversation:
            target = await client.cancellation_target(self.turn_id, conversation=True)
            turn_id = target["turn_id"]
            if turn_id is None and "turn.archive.inspect" in client.hello["capabilities"]:
                review = await client.inspect_archive(self.turn_id, conversation=True)
                turn_id = review["turn_id"] if review else None
        snapshot = await client.provider_recovery(turn_id) if turn_id else None
        self.provider_retry_review = None
        self.provider_retry_unconfirmed = False
        if not snapshot:
            self.status.set_text("No pending recorded turn in this conversation")
            return
        can_authorize = "turn.provider_retry.authorize" in client.hello["capabilities"]
        if self.darwin:
            plain_at, timeout_at = snapshot["retry_at"], None
            detail = format_darwin_provider_retry(snapshot, can_authorize=can_authorize)
        else:
            plain_at = resend_cursor(snapshot)
            timeout_at = retry_timeout_cursor(snapshot, require_verified_route=False)
            detail = format_turn_recovery(snapshot, surface="observer", can_authorize=can_authorize)
        if can_authorize and (plain_at is not None or timeout_at is not None):
            self.provider_retry_review = (turn_id, plain_at, timeout_at)
        self.model.append_block(TranscriptRole.SYSTEM, detail, int(datetime.now().timestamp() * 1000))

    async def _authorize_provider_retry(self, at, *, http_read_timeout=None):
        self._connected("turn.provider_retry.authorize")
        turn_id, plain_at, timeout_at = self.provider_retry_review or (None, None, None)
        if at != (timeout_at if http_read_timeout is not None else plain_at):
            raise ValueError("Use /recovery to inspect the exact resend cursor first")
        connect = partial(attach_host, self.endpoint, workspace=self.workspace)
        self.status.set_text("Recording resend authorization")
        try:
            # Loading a cold provider profile can take longer than a transcript poll.
            async with connect() as control:
                receipt = await control.authorize_provider_retry(
                    turn_id, at=at, http_read_timeout=http_read_timeout, reconnect=connect,
                )
        except OSError as exc:
            self.provider_retry_unconfirmed = True
            raise ValueError(_RESEND_REPLY_UNAVAILABLE) from exc
        except HostError:
            self.provider_retry_unconfirmed = False
            raise
        self.provider_retry_unconfirmed = False
        timeout = receipt.get("http_read_timeout")
        limit = f" · {timeout}s read timeout" if timeout is not None else ""
        self.status.set_text(f"Resend authorized · journal #{receipt['sequence']}{limit} · resume from the owner client")

    async def _review_archive(self):
        client = self._connected("turn.archive.inspect")
        review = await client.inspect_archive(self.turn_id, conversation=self.conversation)
        self.archive_review = None
        if review is None:
            self.status.set_text("No pending turn to archive in this view")
            return
        detail = describe_archive(review)
        if review["state"] != "archived" and "turn.archive" in client.hello["capabilities"]:
            self.archive_review = review["turn_id"], review["reviewed_at"]
            detail += f"\n/archive {review['reviewed_at']} continues from the verified prefix."
        self.model.append_block(TranscriptRole.SYSTEM, detail, int(datetime.now().timestamp() * 1000))

    async def _archive_turn(self, at):
        self._connected("turn.archive")
        if not self.archive_review or self.archive_review[1] != at:
            raise ValueError("Use /archive-review to inspect the exact cursor first")
        turn_id, _ = self.archive_review
        try:
            # The history store may take longer to open than the transcript
            # poll. Keep that poll running on its own connection.
            async with attach_host(self.endpoint, workspace=self.workspace) as control:
                archived = await control.archive_turn(turn_id, at=at)
        except OSError as exc:
            self.unconfirmed_archive = turn_id, at
            raise ValueError(_ARCHIVE_REPLY_UNAVAILABLE) from exc
        if not isinstance(archived, dict) or (
            archived.get("turn_id"), archived.get("reviewed_at"), archived.get("state"),
        ) != (turn_id, at, "archived"):
            self.unconfirmed_archive = turn_id, at
            raise ValueError("Archive receipt does not match the original request")
        self._show_archived(archived)

    async def _refresh_archive(self, client):
        if self.action or self.unconfirmed_archive is None or "turn.archive.inspect" not in client.hello["capabilities"]:
            return
        turn_id, at = self.unconfirmed_archive
        archived = await client.inspect_archive(turn_id)
        if (not self.action and self.unconfirmed_archive == (turn_id, at)
                and isinstance(archived, dict) and archived.get("state") == "archived"
                and (archived.get("turn_id"), archived.get("reviewed_at")) == (turn_id, at)):
            self._show_archived(archived)

    def _show_archived(self, archived):
        coordinates = archived["turn_id"], archived["reviewed_at"]
        if self.archive_review == coordinates:
            self.archive_review = None
        if self.unconfirmed_archive == coordinates:
            self.unconfirmed_archive = None
        self.model.append_block(TranscriptRole.SYSTEM, describe_archive(archived), int(datetime.now().timestamp() * 1000))

    async def _refresh_question(self, client, *, reconnect=False):
        methods = client.hello["capabilities"]
        current = (await self._read_active_background(client)
                   if (not self.darwin or self.darwin_background_questions) and "question.background.read" in methods else None)
        scope = {"conversation": self.conversation}
        if self.include_darwin:
            scope["include_darwin"] = True
        if current is None and "question.form.pending" in methods:
            current = await client.pending_question(self.turn_id, form=True, **scope)
        if current is None:
            current = await client.pending_question(self.turn_id, **scope)
        previous = self.question
        if current == previous:
            if reconnect and self.question_form:
                self._show_question_form()
            return
        if previous and (not current or previous["question_id"] != current["question_id"]):
            if "stage" in previous and "question.background.read" in methods:
                receipt = await self._read_background(client, (previous["turn_id"], previous["question_id"]))
            elif "stage" not in previous and _question_method(previous, "read") in methods:
                receipt = await client.read_question(previous["turn_id"], previous["question_id"], form="questions" in previous)
            else:
                receipt = {"state": "interrupted"}
            self.notices.resolved(self.question_notice)
            self.question_notice = None
            if self.question_form is not None:
                self.question_form = None
                self.question_view.set_text("")
                self.question_view.set_visibility(Visibility.HIDDEN)
                self._layout_live(self.live_visible)
            else:
                self.model.set_status(self.question_block, TranscriptStatus.COMPLETE)
            state = receipt["state"] if receipt else "interrupted"
            labels = {"answered": "Question answered", "expired": "Question expired", "interrupted": "Question interrupted",
                      "queued": "Background answer queued", "admitted": "Background answer admitted",
                      "withdrawn": "Background question withdrawn"}
            if state in labels:
                self.model.append_block(
                    TranscriptRole.SYSTEM, labels[state], int(datetime.now().timestamp() * 1000),
                )
        if current and (not previous or previous["question_id"] != current["question_id"]):
            self.question_notice = self.notices.waiting("Question waiting · see the current question to answer")
            if "questions" in current:
                self.question_form = QuestionFormDraft(current)
                self.question_view.set_visibility(Visibility.VISIBLE)
                self._layout_live(self.live_visible)
            else:
                text = describe_question(current)
                if "question.answer" not in methods:
                    text = text.rsplit("\n", 1)[0] + "\nWaiting for an answer on a writable client"
                self.question_block = self.model.append_block(
                    TranscriptRole.SYSTEM, text, int(datetime.now().timestamp() * 1000), TranscriptStatus.PENDING,
                )
        self.question = current
        if self.question_form is not None:
            self.question_form.request = current
            self._show_question_form()

    def _show_question_form(self):
        writable = self._can_answer_question(self.client, self.question)
        self.question_view.set_text(self.question_form.describe(writable=writable))
        self.question_view.scroll_to_line(0)

    @staticmethod
    def _can_answer_question(client, question):
        return (question["state"] in ("pending", "open")
                and _question_method(question, "answer") in client.hello["capabilities"])

    @staticmethod
    async def _read_background(client, address):
        try:
            return await client.read_background_question(*address)
        except HostError as exc:
            if exc.error["code"] != "not_found":
                raise
            return None

    async def _read_active_background(self, client):
        selected = self.background_selection
        if selected is None and self.question and self.question.get("stage") == "foreground":
            selected = (self.question["turn_id"], self.question["question_id"])
        if selected is not None:
            record = await self._read_background(client, selected)
            if record and record["state"] in ("open", "pending", "expiring") and "questions" in record:
                return record
            self.background_selection = None

        page = await self._background_page(client, limit=1)
        available = any(item["stage"] == "background" for item in page["questions"])
        if available and not self.background_available:
            self.notices.announce("Background question available · /questions")
        self.background_available = available
        if offered := next((item for item in page["questions"] if item["stage"] == "foreground"), None):
            address = (offered["turn_id"], offered["question_id"])
            record = await self._read_background(client, address)
            if record and "questions" in record and record["state"] in ("open", "pending", "expiring"):
                self.background_selection = address
                return record
        return None

    async def _background_page(self, client, *, after=0, through=None, limit=_BACKGROUND_PAGE_SIZE):
        if "question.background.page" in client.hello["capabilities"]:
            page = await client.background_question_page(self.turn_id, conversation=self.conversation,
                                                         after=after, through=through, limit=limit)
            offers = ([page["foreground"]] if page["foreground"] else []) + page["questions"]
            return {"questions": offers, "through": page["through"], "next_after": page["next_after"]}
        listing = await client.background_questions(self.turn_id, conversation=self.conversation)
        return {**listing, "through": None, "next_after": None}

    async def _list_background_questions(self, move):
        client = self._connected("question.background.list")
        paged = "question.background.page" in client.hello["capabilities"]
        starts, through = self.background_starts, self.background_page["through"] if self.background_page else None
        if move == "refresh" or not paged:
            starts, through = (0,), None
        if move in ("next", "back"):
            if not paged or through is None:
                raise ValueError("Open /questions on a host that supports pages")
            if move == "next" and self.background_page["next_after"] is not None:
                starts = (*starts, self.background_page["next_after"])
            elif move == "back" and len(starts) > 1:
                starts = starts[:-1]
            else:
                raise ValueError("No question page in that direction")
        page = await self._background_page(client, after=starts[-1], through=through)
        self.background_page, self.background_starts = page, starts
        rows = [f"/question {item['question_id'][:12]}  {item['title']}" for item in page["questions"]]
        if not rows:
            rows.append("No open background questions on this page")
        if paged:
            rows.insert(0, f"Background questions · Page {len(starts)}")
            navigation = [command for enabled, command in (
                (len(starts) > 1, "/questions back"),
                (page["next_after"] is not None, "/questions next"),
            ) if enabled]
            rows.append(" · ".join([*navigation, "/questions refresh"]))
        elif page["has_more"]:
            rows.append("More questions are available by origin turn")
        self.model.append_block(TranscriptRole.SYSTEM, "\n".join(rows),
                                int(datetime.now().timestamp() * 1000))

    async def _select_background_question(self, token):
        client = self._connected("question.background.read")
        page = self.background_page if self.background_page is not None else await self._background_page(client)
        matches = [item for item in page["questions"] if token in (item["question_id"][:12], item["question_id"])]
        if len(matches) != 1:
            raise ValueError("Use /questions to find the exact background question on the displayed page")
        offer = matches[0]
        address = (offer["turn_id"], offer["question_id"])
        current = await self._read_background(client, address)
        if not current or current["at"] != offer["at"] or current["state"] not in ("open", "pending"):
            raise ValueError("That window changed. Use /questions to review the current page")
        self.background_selection = address
        await self._refresh_question(client)

    async def _withdraw_question(self, token):
        client = self._connected("question.background.withdraw")
        question = self.question
        if not question or question.get("state") != "open" or token != question["question_id"][:12]:
            raise ValueError("Select the open background question to withdraw")
        await client.withdraw_background_question(
            question["turn_id"], question["question_id"], uuid4().hex, at=question["at"],
        )
        await self._refresh_question(client)

    async def _answer_question(self, draft):
        if self.unconfirmed_answer is not None:
            question, command, answer = self.unconfirmed_answer
            if "questions" in question:
                same = draft.split() == ["/submit", question["question_id"][:12]]
            else:
                same = parse_question_command(question, draft) == answer
            if not same:
                raise ValueError("Repeat the unchanged answer to check its receipt first")
        else:
            question = self.question
            if not question:
                raise ValueError("No answerable question in this view")
            command = uuid4().hex
            if self.question_form is not None:
                client = self._connected("question.background.list" if "stage" in question else "question.form.pending")
                writable = self._can_answer_question(client, question)
                answer = self.question_form.apply(draft, writable=writable)
                if answer is None:
                    self._show_question_form()
                    if draft.split(maxsplit=1)[0] in ("/choose", "/answer"):
                        self.status.set_text("Draft answer saved")
                    return
            elif question["state"] == "pending":
                answer = parse_question_command(question, draft)
            else:
                raise ValueError("No answerable question in this view")
        client = self._connected(_question_method(question, "answer"))
        try:
            address = (question["turn_id"], question["question_id"], command)
            if "stage" in question:
                receipt = await client.answer_background_question(*address, at=question["at"], answer=answer)
            else:
                receipt = await client.answer_question(*address, at=question["at"], answer=answer, form="questions" in question)
        except OSError as exc:
            self.unconfirmed_answer = (question, command, answer)
            raise ValueError(_ANSWER_REPLY_UNAVAILABLE) from exc
        except HostError:
            self.unconfirmed_answer = None
            raise
        self.unconfirmed_answer = None
        if receipt["state"] in ("queued", "admitted"):
            self.status.set_text(f"Background answer {receipt['state']}")
        else:
            self.status.set_text(f"Answer recorded · sequence {receipt['sequence']}")

    def _show_submission(self, receipt):
        self.submission = receipt
        label = {
            "queued": "Prompt queued · waiting for owner",
            "admitted": "Prompt admitted",
            "superseded": "Prompt superseded by another turn",
        }[receipt["state"]]
        self.status.set_text(label)

    async def _refresh_submission(self, client):
        if self.submission and self.submission["state"] == "queued" and not self.action:
            current = await client.turn_submission(
                self.turn_id, self.submission["command_id"], include_darwin=self.include_darwin,
            )
            if current != self.submission:
                self._show_submission(current)

    async def _send_prompt(self, text):
        recovering = self.unconfirmed_prompt is not None
        client = self._connected("turn.submit.status" if recovering else "turn.submit")
        writable = "turn.submit" in client.hello["capabilities"]
        if recovering:
            old_text, command_id, at = self.unconfirmed_prompt
            if old_text != text:
                raise ValueError("Retry the unchanged prompt to check its receipt first")
        else:
            command_id, at = uuid4().hex, self.ready_position
        try:
            if writable:
                receipt = await client.submit_turn(self.turn_id, command_id, at=at, text=text,
                                                   include_darwin=self.include_darwin)
            else:
                from wairu.sessions.turn_submissions import submission_digest

                digest = submission_digest(at, text, include_darwin=self.include_darwin)
                receipt = await client.turn_submission(
                    self.turn_id, command_id, include_darwin=self.include_darwin, digest=digest,
                )
        except OSError as exc:
            self.unconfirmed_prompt = (text, command_id, at)
            raise ValueError(_PROMPT_REPLY_UNAVAILABLE) from exc
        except HostError as exc:
            if writable or exc.error["code"] != "not_found":
                self.unconfirmed_prompt = None
            raise
        if receipt["at"] != at:
            raise ValueError("The recorded prompt does not match the original cursor")
        self.unconfirmed_prompt = None
        self._show_submission(receipt)
        if receipt["state"] == "superseded":
            raise ValueError("Prompt superseded. Review the updated conversation before sending again")

    def _review_approval_shortcut(self, focused):
        if focused is not self.composer or not self.pending or self.action is not None or self.composer.editor_active:
            return False
        self.action = asyncio.create_task(self._open_approval_view(min(self.pending)))
        return True

    async def _open_approval_view(self, seq):
        from wairu.tui.approval_view import ApprovalView

        try:
            async with self._operator_connection():
                title, details, diff, pin, writable = await self._read_approval(seq)
            tree = self.surface.tree
            if tree is None or tree.focused_widget is not self.composer:
                return

            async def decide(approved):
                if self.review is not pin or (seq not in self.pending and self.unconfirmed is None):
                    raise ValueError("The approval has already been resolved. Press Esc to return.")
                async with self._operator_connection():
                    await self._decide(seq, approved)

            view = ApprovalView(title, details, self._close_approval_view, diff=diff, workspace=self.workspace,
                                decide=decide if writable else None)
            tree.mount(self.surface, view)
            self.approval_view, self.review = view, pin
            self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
            self.root.set_visibility(Visibility.HIDDEN)
            tree.focus_manager.request_focus(view.review_focus, "review-approval")
        except (OSError, ValueError) as exc:
            self.status.set_text(str(exc))
            self.notices.waiting(str(exc))
        finally:
            self.action = None

    def _close_approval_view(self, view):
        if self.approval_view is view:
            self.approval_view = None
            if (tree := self.surface.tree) is not None:
                self.root.set_visibility(Visibility.VISIBLE)
                tree.focus_manager.request_focus(self.composer, "close-approval-review")
                tree.unmount(view.identifier)
                self.surface.set_tracks([Length.fill(), Length.cells(0)])

    async def _review(self, seq):
        title, details, _, self.review, writable = await self._read_approval(seq)
        self.model.append_block(TranscriptRole.SYSTEM, f"{title}\n{details}", int(datetime.now().timestamp() * 1000))
        if writable:
            self.status.set_text(f"Reviewed {seq} · /allow {seq} or /deny {seq}")
        else:
            self.status.set_text(f"Reviewed {seq} · shared host is read-only")

    async def _read_approval(self, seq):
        if self.unconfirmed is not None:
            raise ValueError("Repeat the unconfirmed decision to check its receipt first")
        request = self.pending.get(seq)
        if request is None:
            raise ValueError("Select a pending approval")
        engine = request.get("engine", "darwin" if self.darwin else "lite")
        turn_id, request_id = request.get("turn_id", self.turn_id), request["request_id"]
        self.review = None
        self.approval_message = None
        if engine == "darwin":
            client = self._connected("darwin.review.read")
            page = await client.call("darwin.review.read", turn_id=turn_id)
            view = page.get("review") or {}
            if (self.pending.get(seq) != request or page.get("turn_id") != turn_id
                    or view.get("review_id") != request_id or view.get("at") != request["seq"]
                    or view.get("tool") != request["tool"] or view.get("decision") != "waiting"):
                raise ValueError("Approval has changed. Wait for the activity to refresh")
            title = f"{view['tool']} review {seq}"
            diff = view.get("diff") or (view.get("file") or {}).get("diff")
            text = _review_details(title, view.get("coordination") or view.get("shell") or view["arguments"], diff)
            pin = _AttachedReview(seq, engine, turn_id, request_id, request["seq"])
            return title, text, diff, pin, "darwin.review.decide" in client.hello["capabilities"]
        client = self._connected("interaction.read")
        record = await client.call("interaction.read", turn_id=turn_id, request_id=request_id)
        if (
            self.pending.get(seq) != request or record.get("state") != "pending" or record["sequence"] != request["seq"]
            or record["request_id"] != request_id or record["turn_id"] != turn_id
        ):
            raise ValueError("Approval has changed. Wait for the transcript to refresh")
        title = f"{record['tool']} review {seq}"
        diff = record.get("diff")
        text = _review_details(title, interaction_arguments(record), diff)
        pin = _AttachedReview(seq, engine, turn_id, request_id, record["through_seq"], record["arguments_sha256"])
        return title, text, diff, pin, "interaction.decide" in client.hello["capabilities"]

    async def _decide(self, seq, approved, *, reason=None):
        pin = self.review
        if pin is None or pin.position != seq:
            if seq not in self.pending:
                coordinate = "position" if self.conversation else "sequence"
                raise ValueError(f"No pending approval at {coordinate} {seq}.")
            raise ValueError(f"Use /review {seq} before deciding")
        darwin = pin.engine == "darwin"
        method = "darwin.review.decide" if darwin else "interaction.decide"
        recovering = self.unconfirmed is not None
        client = None if recovering else self._connected(method)
        if reason is not None:
            from wairu.sessions.tool_outcomes import normalize_denial_reason

            if darwin or (client is not None and INTERACTION_DENIAL_REASON not in client.hello["capabilities"]):
                raise ValueError("The connected host does not support denial reasons")
            reason = normalize_denial_reason(reason)
        choice = (approved, reason)
        if recovering and choice != self.unconfirmed:
            raise ValueError("Repeat the same decision to confirm its receipt")
        field = "review_id" if darwin else "request_id"
        identity = {"turn_id": pin.turn_id, field: pin.request_id}
        intent = {**identity, "approved": approved}
        if not darwin:
            intent.update(arguments_sha256=pin.arguments_digest, at=pin.at)
        if reason is not None:
            intent["denial_reason"] = reason
        recover = self._recover_darwin_decision if darwin else self._recover_decision
        if not recovering:
            try:
                receipt = await client.call(method, **intent)
            except OSError:
                self.unconfirmed = choice
                recovering = True
            except HostError as exc:
                if exc.error["code"] in ("conflict", "not_found"):
                    self.review = self.unconfirmed = None
                raise
        if recovering:
            receipt = await recover(intent)
            if receipt is None:
                raise ValueError(_DECISION_REPLY_UNAVAILABLE)
        if (any(receipt.get(key) != value for key, value in identity.items()) or type(receipt.get("approved")) is not bool
                or type(receipt.get("sequence")) is not int or receipt["sequence"] <= pin.at
                or (not recovering and receipt["approved"] is not approved)):
            self.review = self.unconfirmed = None
            raise ValueError("The recorded decision does not match the reviewed approval")
        label = ("Approval confirmed" if receipt["approved"] else "Denial confirmed") if recovering else "Decision recorded"
        self.review = self.unconfirmed = None
        note = " · a different decision was recorded" if receipt["approved"] is not approved else ""
        self.approval_message = f"{label} · sequence {receipt['sequence']}{note}"
        self.status.set_text(self.approval_message)

    async def _recover_darwin_decision(self, intent):
        target = {key: intent[key] for key in ("turn_id", "review_id")}
        try:
            async with attach_host(self.endpoint, workspace=self.workspace, request_timeout=3) as client:
                if "darwin.turn.follow" not in client.hello["capabilities"]:
                    return None
                report = await client.call("darwin.review.read", **target)
                if report.get("turn_id") != target["turn_id"]:
                    return None
                if receipt := report.get("decision"):
                    sequence, through = receipt.get("sequence"), report.get("through_seq")
                    return receipt if type(sequence) is int and type(through) is int and sequence <= through else None
                review = report.get("review") or {}
                if ("darwin.review.decide" in client.hello["capabilities"]
                        and review.get("review_id") == target["review_id"] and review.get("decision") == "waiting"):
                    receipt = await client.call("darwin.review.decide", **intent)
                    return receipt if receipt.get("approved") is intent["approved"] else None
        except (OSError, HostError):
            return None

    async def _recover_decision(self, intent):
        """Check the receipt first and retry only the original pending review."""
        target = {field: intent[field] for field in ("turn_id", "request_id")}
        try:
            async with attach_host(self.endpoint, workspace=self.workspace, request_timeout=3) as client:
                receipt = await client.call("interaction.read", **target)
                if any(receipt.get(field) != value for field, value in target.items()):
                    return None
                if (
                    receipt.get("state") == "decided" and "denial_reason" in intent
                    and INTERACTION_DENIAL_REASON in client.hello["capabilities"]
                ):
                    return await client.call("interaction.decide", **intent)
                if (
                    receipt.get("state") == "pending" and receipt.get("through_seq") == intent["at"]
                    and receipt.get("arguments_sha256") == intent["arguments_sha256"]
                    and "interaction.decide" in client.hello["capabilities"]
                ):
                    return await client.call("interaction.decide", **intent)
        except (OSError, HostError):
            return None
        if (
            "denial_reason" not in intent and receipt.get("state") == "decided" and type(receipt.get("approved")) is bool
            and type(receipt.get("sequence")) is int and type(receipt.get("through_seq")) is int
            and intent["at"] < receipt["sequence"] <= receipt["through_seq"]
        ):
            return receipt
        return None

    async def run(self):
        update = asyncio.create_task(self._follow())
        try:
            await self.app.run_until_stopped()
        finally:
            await self.composer.shutdown_editor()
            if self.action is not None:
                await asyncio.gather(self.action, return_exceptions=True)
            if self.approval_view is not None and self.approval_view.task is not None:
                await asyncio.gather(self.approval_view.task, return_exceptions=True)
            update.cancel()
            await asyncio.gather(update, return_exceptions=True)
            if self.job_output is not None:
                await self.job_output.shutdown()
