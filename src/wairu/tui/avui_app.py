"""Interactive AVUI client over the existing Wairu session UI contract."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sqlite3
import time
from argparse import Namespace
from collections import Counter, deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from avui import Application, LifecycleError
from avui.commands import KeyBinding, KeymapLayer
from avui.core import Visibility
from avui.input import make_chord
from avui.layout import Length
from avui.text import graphemes
from avui.widget import WidgetConfig
from avui.widgets import (
    DEFAULT_COMPOSER_PASTE_BYTES,
    AgentTranscript,
    AgentTranscriptModel,
    Dialog,
    Label,
    NotificationSeverity,
    Stack,
    TextView,
    TextWrap,
    TranscriptRole,
    TranscriptStatus,
)
from rich.text import Text

from wairu.credentials import ProviderKeyStorage
from wairu.host.job_access import JobNotices, LocalJobAccess, plain_output, run_job_command
from wairu.repl.command_input import (
    DRAFT_PARK_PREFIX,
    command_token,
    credential_command_has_extra_input,
    is_credential_command,
    slash_completion_prefix,
    split_path_argument,
)
from wairu.repl.mcp_commands import is_mcp_update
from wairu.repl.prompt_prediction import DEBOUNCE_SECONDS, VISIBLE_SECONDS, PromptPrediction
from wairu.repl.provider_attempt import current_attempt_row
from wairu.repl.skill_actions import RecipeError, parse_skill_request, prepare_recipe, select_skill, skill_text
from wairu.repl.tower import is_tower_inspection, is_tower_runner, run_tower, tower_report
from wairu.repl.usage_stats import (
    Rows,
    TerminalActivity,
    budget_balance,
    status_rows,
    status_title,
    usage_rows,
    usage_turn_number,
)
from wairu.sessions.followups import StaleFollowup, format_followups, parse_queue_command, select_followup
from wairu.sessions.handoff_images import VisionRouteUnavailable
from wairu.sessions.journal import JournalConflict, default_journal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.recorded_http import format_wire_transfer
from wairu.sessions.recorded_provider import (
    format_client_timing,
    format_budget_admission,
    format_dispatch_timing,
    format_native_input,
    format_prepared_change,
    format_prepared_context,
    format_provider_phase,
    format_stream_activity,
    live_model_activity,
    provider_activity_fields,
)
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.swarm_broadcast import format_broadcast
from wairu.sessions.tool_outcomes import recorded_reply_notices
from wairu.sessions.trace_context import context_packing_rows
from wairu.sessions.turn_cancellation import describe_cancellation, queue_cancel
from wairu.sessions.turn_steering import describe_steering, queue_steering, steering_status
from wairu.sessions.user_questions import (
    FORM_COMMANDS,
    QuestionFormDraft,
    describe_question,
    parse_question_command,
)
from wairu.tui.clipboard import (
    ClipboardFiles,
    ClipboardImage,
    clipboard_file_list,
    clipboard_helpers,
    path_from_file_uri,
    read_clipboard,
)
from wairu.tui.draft_editor import DraftComposer
from wairu.tui.file_picker import (
    DraftFiles,
    FilePicker,
    file_reference_text,
    format_mention,
    mention_at_cursor,
)
from wairu.tui.followups import TerminalFollowups
from wairu.tui.interrupt import InterruptSurface
from wairu.tui.notices import ActivityNotices
from wairu.tui.slash_menu import SlashMenu
from wairu.tui.tool_activity import tool_activity_label

if TYPE_CHECKING:
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import DarwinRecording


class _WorkspaceSurface(Stack):
    def __init__(self, root, notices, recipe_review, shortcut):
        super().__init__(root, notices, recipe_review, id="wairu-workspace")
        self._shortcut = shortcut
        self._recipe_review = recipe_review
        self._recipe_bindings = []
        self._router = None
        self._handlers = ()

    def on_mount(self):
        super().on_mount()
        if self.tree is not None and self.tree.router is not None:
            self._router = self.tree.router
            # Modal focus suppresses application and framework shortcuts.
            # Register on mount so the first key works even before the
            # overlay's deferred panel handlers attach.
            for chord, command in (
                (make_chord("C", ("ctrl",)), "dialog.cancel"),
                (make_chord("Tab"), "focus.next"),
                (make_chord("Tab", ("shift",)), "focus.previous"),
            ):
                binding = self._router.keymap.add_binding_tracked(KeyBinding(
                    KeymapLayer.MODAL_SCOPE, chord, scope=self._recipe_review.overlay_root_id,
                    command=command, provenance="wairu:recipe-review",
                ))
                if binding is not None:
                    self._recipe_bindings.append(binding)
            self._handlers = tuple(self._router.add_handler(self, event, self._shortcut, capture=True)
                                   for event in ("input.key.pressed", "input.paste"))

    def on_unmount(self):
        for binding in self._recipe_bindings:
            self._router.keymap.remove_binding(binding)
        self._recipe_bindings.clear()
        for handler in self._handlers:
            self._router.remove_handler(handler)
        self._handlers = ()
        self._router = None
        super().on_unmount()


@dataclass
class _ForegroundChat:
    previous_usage_turn: int
    queued_compaction: Namespace | None = None
    finished: bool = False
    cancelled: bool = False
    compacting: bool = False


@dataclass(frozen=True)
class _InlineReport:
    transcript: str
    status: TranscriptStatus
    owner: asyncio.Task | None


def _statistics_transcript_rows(rows: Rows, token: str, activity: TerminalActivity) -> Rows:
    # The transcript follows its bottom edge, even for a report opened during streaming.
    summary_labels = {
        "Required shell check", "Local tool calls", "Tool round limit", "Tool stop",
        "Shell feedback offload", "File feedback offload",
    }
    activity_rows = set()
    if activity.current_turn_meter is None:
        summary_labels.add("Model requests")
    else:
        activity_rows.update((("Activity", activity.label), *activity.request_rows))
    labels = {name for name, _ in rows}
    if token == "usage" and {"Saved model steps", "Recorded input / output"} <= labels:
        summary_labels.update({
            "Current recorded turn", "Last recorded turn", "Recorded turn", "Recorded headless turn",
            "Model requests", "Saved model steps", "Recorded input / output", "Model-card estimate",
            "Provider-reported fees", "Saved reply awaiting recovery", "Turn spending · USD", "First streamed text",
        })
    if "Darwin · recorded turn" in labels:
        summary_labels.update({"Darwin · recorded turn", "Model requests", "Darwin · input", "Darwin · output",
                               "Darwin · total", "Unconfirmed request", "Older attempts"})
    if "Inspected turn" in labels:
        summary_labels.update({"Inspected turn", "Recorded turn route", "Last context", "Prepared wire input",
                               "Unconfirmed request"})

    def priority(row: tuple[str, str]) -> int:
        return 2 if row in activity_rows else int(row[0] in summary_labels)

    return sorted(rows, key=priority)


@dataclass
class _RecordedTurn:
    owner: asyncio.Task
    receipts: CodingReceipts
    started: asyncio.Future[None]


@dataclass
class _ModelRequest:
    step: int
    sequence: int
    started_ns: int
    fields: dict = field(default_factory=dict)
    first_visible_ms: int | None = None
    finished: bool = False

    def observe(self, summary):
        self.fields = provider_activity_fields(summary)

    def first_visible(self, elapsed_ns):
        self.first_visible_ms = elapsed_ns // 1_000_000

    def finish(self):
        self.finished = True

    def label(self):
        activity = live_model_activity(self.fields, visible_text=self.first_visible_ms is not None)
        label = {
            "reasoning": "Receiving reasoning", "text": "Receiving text", "tool_call": "Receiving tool fragments",
            "usage": "Receiving usage", "awaiting_payload": "Waiting for model output", "waiting": "Waiting for model",
            "settling_reply": "Provider stream drained · settling reply",
        }[activity]
        parts = [label]
        if "status_code" in self.fields:
            parts.append(f"HTTP {self.fields['status_code']}")
        if (transfer := self.fields.get("http_transfer")) and "response_bytes" in transfer:
            prefix = "" if self.fields.get("http_outcome") == "eof" else "prefix "
            parts.append(f"{prefix}{transfer['response_bytes']:,} B")
        parts.append(f"{(time.monotonic_ns() - self.started_ns) // 1_000_000_000:,}s")
        return " · ".join(parts)

    def rows(self):
        fields = self.fields
        progress = [f"#{self.sequence} · step {self.step}"]
        if "instance" in fields:
            progress.append(redact_known_secrets(f"{fields['instance']}:{fields['model']}"))
        if phase := fields.get("provider_phase"):
            progress.append(f"last observed {format_provider_phase(phase)}")
        rows = [("Model request", " · ".join(progress))]
        if timing := format_dispatch_timing(fields.get("dispatch_timing")):
            rows.append(("Dispatch timing", " · ".join(timing)))
        if budget := format_budget_admission(fields.get("budget_admission")):
            rows.append(("Budget admission", budget))
        if timing := format_client_timing(fields):
            rows.append(("Observed client timing", " · ".join(timing)))
        if self.first_visible_ms is not None:
            rows.append(("First visible text", f"{self.first_visible_ms:,} ms"))
        if prepared := format_prepared_context(fields.get("prepared_context", {})):
            rows.append(("Prepared input", " · ".join(prepared)))
        if native := format_native_input(fields.get("native_input")):
            rows.append(("Prepared wire input", native))
        if change := format_prepared_change(fields.get("context_change")):
            rows.append(("Prepared input change", change))
        if "exchange" in fields:
            transfer = format_wire_transfer(fields.get("http_transfer"), outcome=fields.get("http_outcome"))
            rows.append(("HTTP transfer", " · ".join([f"exchange {fields['exchange']}", *transfer])))
        if activity := format_stream_activity(fields.get("stream_activity")):
            rows.append(("Stream activity", " · ".join(activity)))
        if packing := fields.get("context_packing"):
            rows.extend(context_packing_rows(packing))
        return tuple(rows)


class WairuAvui:
    accepts_owner_steering = True
    manages_draft_images = True
    has_recovery_picker = True

    def __init__(self, session: Any, backend: Any = None) -> None:
        self.session = session
        self._closing = False
        self._quit_wait: asyncio.Task | None = None
        self.app = Application(id="wairu", title="Wairu", backend=backend)
        from wairu.tui.theme_view import ThemeController

        next_profile = getattr(session, "next_profile", False) is True
        self.theme = ThemeController(self.app, getattr(session, "config_path", None), next_profile=next_profile)
        self.theme_picker = None
        self.model = AgentTranscriptModel()
        self.transcript = AgentTranscript(
            WidgetConfig("conversation", focusable=False), model=self.model
        )
        self.composer = DraftComposer(
            WidgetConfig("prompt", focusable=True, tab_index=1),
            suspend=getattr(self.app, "suspend_for", None), notice=lambda message: self.notices.announce(message),
            setting=getattr(session, "draft_editor_command", None), steering=True,
        )
        self.composer.set_submission_handler(self.submit)
        def label(identifier, role):
            return Label(WidgetConfig(identifier, style_role=role)) if next_profile else Label("")

        self.status = label("next-shortcuts", "next-hints")
        self.status.set_text(
            "Enter sends · F6 models · F3 council · @ Tab files · Ctrl+F search · Ctrl+G edits · F9 skills · F8 questions"
            if self._background_enabled() else
            "Enter sends · F6 models · F3 council · @ Tab files · Ctrl+F search · Ctrl+G edits · F9 skills · Ctrl+C stops"
        )
        self.inline_view = TextView(WidgetConfig("inline-details", focusable=True, tab_index=2))
        self.inline_view.set_visibility(Visibility.HIDDEN)
        self.followup_status = Label("")
        self.image_status = Label("")
        self.swarm_progress = label("next-swarm-progress", "next-activity")
        self.live_activity = label("next-live-activity", "next-activity")
        self.slash_menu = SlashMenu()
        self._inline_lines = 0
        self.root = Stack(self.transcript, self.inline_view, self.followup_status, self.image_status, self.swarm_progress,
                          self.live_activity, self.slash_menu, self.status, self.composer)
        self.chat_page = Stack(self.root)
        self.chat_page.set_tracks([Length.fill()])
        self._layout_chat()
        self.notices = ActivityNotices(review_history=True)
        self.recipe_review = Dialog(WidgetConfig("recipe-review"))
        self.recipe_review.set_auto_open(False)
        self.recipe_review.set_dismiss_policy("dismiss")
        self.recipe_plan = TextView(WidgetConfig("recipe-plan", focusable=True))
        self.recipe_plan.set_wrap(TextWrap.CHAR)
        self.recipe_review.set_body_widget(self.recipe_plan)
        self.recipe_review.set_actions([
            {"label": "Cancel", "role": "cancel"},
            {"label": "Render", "variant": "primary"},
        ])
        self.surface = _WorkspaceSurface(self.chat_page, self.notices, self.recipe_review, self._terminal_shortcut)
        self._composer_observer = self.composer.buffer.add_observer(self._composer_changed)
        self.surface.set_tracks([Length.fill(), Length.cells(0), Length.cells(0)])
        self.stage = None
        if next_profile:
            from wairu.tui.views.projection import snapshot
            from wairu.tui.views.stage import Stage

            self.stage = Stage(self.surface, self.theme, partial(snapshot, self))
        self.app.set_root(InterruptSurface(
            self.stage if self.stage is not None else self.surface, interrupt=self._interrupt_foreground, notice=self.notices.announce,
            quit_terminal=self._request_exit, review_approval=self._review_approval_shortcut,
        ))
        self.picker = None
        self._council_origin = None
        self.file_picker = None
        self.code_search = None
        self.lsp_results = None
        self.skill_picker = None
        self.route_picker = None
        self.evidence = None
        self.trace_browser = None
        self.attempt_history = None
        self.shell_checks = None
        self.live_shell_output = None
        self._shell_capture = None
        self.turn_diff_view = None
        self.tower_batches = None
        self.question_inbox = None
        self.swarm_board = None
        self.swarm_launch_view = None
        self.job_output = None
        self.managed_jobs = None
        self.followup_editor = None
        self.followup_manager = None
        self.goal_queue = None
        self.task_browser = None
        self.swarm_comparison = None
        self.swarm_assignment = None
        self.swarm_history = None
        self.swarm_roster = None
        self.swarm_roster_watch: asyncio.Task | None = None
        self.session_browser = None
        self.rewind_view = None
        self.settings_view = None
        self.swarm_picker = None
        self.recovery_view = None
        self.council_retry_view = None
        self.council_desk = None
        self.next_panel = None
        self.council_history = None
        self.artifact_browser = None
        self.artifact_library = None
        self.side_chat = None
        self._side_chat_session = None
        self.foreground_job_id = None
        self._running_tools: dict[asyncio.Task, tuple[str, str]] = {}
        self.turn: asyncio.Task | None = None
        self._held_slash_command = None
        self._held_slash_status = ""
        self._recorded_turn: _RecordedTurn | None = None
        self._darwin_turn: tuple[asyncio.Task, DarwinRecording] | None = None
        self._darwin_interrupt: tuple[asyncio.Task, bool] | None = None
        self._model_request: _ModelRequest | None = None
        self._cancel_attempt: tuple[_RecordedTurn, str] | None = None
        self._unconfirmed_steer = None
        self._steering_action: asyncio.Task | None = None
        recorded_queue = getattr(session, "recorded_followup_queue", None)
        self.followups = TerminalFollowups(recorded_queue() if callable(recorded_queue) else None)
        self.followup_action: asyncio.Task | None = None
        self.followup_attempt = None
        self._image_submission = None
        self.followup_blocked = False
        self._opening_followup = None
        self.tower_runs: dict[str, asyncio.Task] = {}
        self._foreground_chat: _ForegroundChat | None = None
        self.inspection: asyncio.Task | None = None
        self.member_actions: set[asyncio.Task] = set()
        self.pending: asyncio.Future[bool] | None = None
        self._approval_context = None
        self.approval_view = None
        self._approval_content = None
        self.pending_question: tuple[dict, asyncio.Future[dict]] | None = None
        self.question_form: QuestionFormDraft | None = None
        self.decision_id = 0
        self._temporary_decisions = 0
        self.streaming_block: int | None = None
        self._stream_report: _InlineReport | None = None
        self._deferred_reports: deque[tuple[str, TranscriptStatus, str]] = deque(maxlen=64)
        self._omitted_reports: Counter[str] = Counter()
        self.prediction = PromptPrediction(session)
        self._prediction_task: asyncio.Task | None = None
        self._prediction_hint = None

    def _append(
        self, role: TranscriptRole, text: str, status: TranscriptStatus = TranscriptStatus.COMPLETE
    ) -> int:
        return self.model.append_block(role, text, time.time_ns() // 1_000_000, status)

    def token(self, delta: str) -> None:
        if self.streaming_block is None:
            self.streaming_block = self._append(
                TranscriptRole.ASSISTANT, "", TranscriptStatus.STREAMING
            )
        self.model.append_chunk(self.streaming_block, delta)

    def _settle_stream(self, status: TranscriptStatus, *, tool_activity: bool = False) -> None:
        if self.streaming_block is not None:
            self.model.set_status(self.streaming_block, status)
            self.streaming_block = None
        report = self._stream_report
        if report is not None and (not tool_activity or not self._owns_live_report(report.owner)):
            self._close_stream_report()
            self._append(TranscriptRole.SYSTEM, report.transcript, report.status)
        self._flush_deferred_reports()

    def assistant_message(self, text: str) -> None:
        streamed = (
            self.model.block(self.streaming_block) if self.streaming_block is not None else None
        )
        self._settle_stream(TranscriptStatus.COMPLETE)
        if streamed is None or streamed.content.strip() != text.strip():
            self._append(TranscriptRole.ASSISTANT, text)

    def tool_activity(self, tool_name: str, arguments: dict, status: str) -> None:
        if status == "progress":
            for owner, (name, _) in self._running_tools.items():
                if name == tool_name and not owner.done():
                    self._running_tools[owner] = (name, tool_activity_label(name, arguments, status))
            return
        if self.turn is not None and not self.turn.done() and (task := asyncio.current_task()) is not None:
            # Each parallel read has its own task. One result only releases its own slot.
            if status == "start":
                name = " ".join(plain_output(redact_known_secrets(tool_name)).split())[:40]
                self._running_tools[task] = (tool_name, name or "tool")
            elif status in {"success", "error", "denied", "detached"}:
                self._running_tools.pop(task, None)
        self._settle_stream(TranscriptStatus.COMPLETE, tool_activity=True)
        if status == "error" and arguments.get("error_code") == "stale_target":
            self._append(TranscriptRole.SYSTEM, tool_activity_label(tool_name, arguments, status), TranscriptStatus.FAILED)
            return
        if tool_name == "run_command":
            if status == "foreground":
                self.foreground_job_id = arguments["job_id"]
                if arguments.get("attachment_required"):
                    message = f"Required verifier job {self.foreground_job_id} · waiting for exit"
                else:
                    message = f"Shell job {self.foreground_job_id} · /detach to keep it running"
                self._append(TranscriptRole.SYSTEM, message)
                return
            if status in ("start", "success", "detached", "error"):
                self.foreground_job_id = None
            if status == "detached" and "job_id" in arguments:
                message = f"Shell job {arguments['job_id']} continues in the background"
                if arguments.get("detach_reason") == "foreground_deadline":
                    message += " after the foreground wait"
                self._append(TranscriptRole.SYSTEM, message)
                return
        terminal_state = TranscriptStatus.FAILED if status in {"error", "denied"} else TranscriptStatus.COMPLETE
        self._append(TranscriptRole.SYSTEM, tool_activity_label(tool_name, arguments, status), terminal_state)

    def attached_prompt(self, text: str) -> None:
        self._append(TranscriptRole.USER, text)
        if self._opening_followup is not None:
            self.followups.admitted(self._opening_followup)
            self._show_followups()

    def recorded_steering(self, row: dict) -> None:
        self._append_transcript_row(row)

    def darwin_turn_preparing(self, recording: DarwinRecording) -> None:
        owner = asyncio.current_task()
        if owner is not None and owner is self.turn:
            self._darwin_turn = owner, recording

    def darwin_turn_started(self, recording: DarwinRecording) -> None:
        self.darwin_turn_preparing(recording)
        if self.followups.opening_image is not None and recording.opening.get("terminal_images"):
            self.followups.settle_image(admitted=True)
            self._show_followups()

    def claim_darwin_interrupt(self) -> bool:
        owner = asyncio.current_task()
        if owner is None or self._darwin_interrupt != (owner, True) or owner.cancelling() != 1:
            return False
        self._darwin_interrupt = owner, False
        owner.uncancel()
        return True

    def recorded_turn_preparing(self, receipts):
        owner = asyncio.current_task()
        if owner is not None and owner is self.turn:
            target = self._recorded_turn
            if (target is not None and target.owner is owner and not target.started.done()
                    and not target.receipts.opened):
                # A context refresh replaces only the unadmitted opening. A
                # cancel already waiting on this user turn must reach its new receipt.
                target.receipts = receipts
            else:
                self._recorded_turn = _RecordedTurn(owner, receipts, asyncio.get_running_loop().create_future())

    def recorded_model_activity(self, receipts, step, sequence, started_ns):
        target = self._active_recorded_turn()
        if target is not None and target.receipts is receipts:
            self._model_request = _ModelRequest(step, sequence, started_ns)
            return self._model_request
        return None

    def start_shell_output(self, receipts, step, effect_sequence, _call_id):
        from wairu.sessions.local_process import LiveShellOutput

        target = self._active_recorded_turn()
        if target is None or target.receipts is not receipts:
            return None
        self._shell_capture = LiveShellOutput(receipts.id, step, effect_sequence)
        return self._shell_capture

    async def recorded_turn_started(self, receipts):
        owner = asyncio.current_task()
        if owner is None or owner is not self.turn:
            return
        target = self._active_recorded_turn()
        if target is None or target.receipts is not receipts:
            target = self._recorded_turn = _RecordedTurn(owner, receipts, asyncio.get_running_loop().create_future())
        if not target.started.done():
            target.started.set_result(None)
        action = self.followup_action
        if action is not None and self._cancel_attempt is not None and self._cancel_attempt[0] is target:
            await action

    def _active_recorded_turn(self):
        target = self._recorded_turn
        if (
            target is not None
            and target.owner is self.turn
            and not target.owner.done()
            and target.receipts.closed is None
            and target.receipts.archived is None
        ):
            return target
        return None

    def _append_transcript_row(self, row: dict) -> None:
        role = row.get("role")
        if role not in ("user", "assistant"):
            return
        try:
            timestamp = max(0, int(datetime.fromisoformat(row.get("timestamp")).timestamp() * 1000))
        except (TypeError, ValueError, OSError, OverflowError):
            timestamp = time.time_ns() // 1_000_000
        text = str(row.get("content", ""))
        for notice in recorded_reply_notices(row):
            self.model.append_block(TranscriptRole.SYSTEM, notice, timestamp)
        if row.get("kind") == "steering":
            text = f"Steer · {text}"
        status = TranscriptStatus.FAILED if row.get("kind") == "diagnostic" else TranscriptStatus.COMPLETE
        self.model.append_block(TranscriptRole(role), text, timestamp, status)

    def recorded_turn_cancelled(self) -> None:
        if chat := self._foreground_chat:
            chat.cancelled = True
            self._discard_queued_compaction(chat)
        self.foreground_job_id = None
        self._running_tools.clear()
        self._settle_stream(TranscriptStatus.CANCELLED)
        self.status.set_text("Turn cancelled")

    def system(self, markup: str) -> None:
        self._append(TranscriptRole.SYSTEM, Text.from_markup(markup).plain)

    def error(self, text: str) -> None:
        self._settle_stream(TranscriptStatus.FAILED)
        self._append(TranscriptRole.SYSTEM, text, TranscriptStatus.FAILED)

    def usage(self, footer: str) -> None:
        if self.pending is None:
            self.status.set_text(Text.from_markup(footer).plain)

    def todos(self, todos: list) -> None:
        from wairu.sessions.session_tasks import task_evidence_label

        if todos:
            self._append(
                TranscriptRole.SYSTEM,
                "\n".join(
                    f"{item.get('status', '')}  {item.get('content', item.get('title', ''))}{task_evidence_label(item)}"
                    for item in todos
                    if isinstance(item, dict)
                ),
            )

    async def prompt_provider_key_storage(self, instance: str, *, vault_available: bool = True) -> ProviderKeyStorage | None:
        """Hand the terminal to the key source and storage dialog before hidden input."""
        from wairu.credentials import read_provider_key_storage

        return await self.app.suspend_for(lambda: read_provider_key_storage(instance, vault_available=vault_available))

    async def prompt_provider_secret(self, prompt: str) -> str | None:
        """Suspend AVUI input before reading a key in a separate terminal prompt."""
        from wairu.credentials import read_provider_secret

        return await self.app.suspend_for(lambda: read_provider_secret(prompt))

    async def approve(self, tool_def: Any, arguments: dict, context: Any = None) -> bool:
        if self.pending is not None:
            return False
        self._cancel_prediction()
        self._settle_stream(TranscriptStatus.COMPLETE)
        workflow_approval = getattr(context, "workflow_approval", None)
        reference = workflow_approval or getattr(context, "recorded_number", None)
        if reference is None:
            self._temporary_decisions += 1
            reference = self._temporary_decisions
        self.decision_id = reference
        future = self.pending = asyncio.get_running_loop().create_future()
        self._approval_context = context
        separator = "\n" if workflow_approval else " or "
        prompt = f"{tool_def.name} · /allow {self.decision_id}{separator}/deny {self.decision_id}"
        if getattr(context, "recorded_review", False):
            prompt += " [reason]"
        self.status.set_text(f"Alt+R review · {prompt}")
        notice = self.notices.waiting(f"Approval waiting · Alt+R review · /allow {self.decision_id} or /deny {self.decision_id}")
        if getattr(context, "can_remember_shell", False):
            prompt += f"\n/allow {self.decision_id} --remember · allow this exact command for 1h in this conversation"
        if self.question_inbox:
            self.question_inbox.attention.set_text("Current turn needs approval · F8 returns to chat")
        if self.swarm_board:
            self.swarm_board.attention.set_text("Chat needs approval · Esc returns to chat")
        if self.side_chat:
            self.side_chat.attention.set_text("Main chat needs approval · Esc returns to chat")
        review = getattr(context, "review_arguments", None) or arguments
        details = json.dumps(review, ensure_ascii=False, indent=2, default=str)
        diff = getattr(getattr(context, "preview", None), "diff", None)
        if diff:
            details += f"\n{diff}"
        self._approval_content = (f"Review approval {self.decision_id} · {tool_def.name}", details, diff)
        self._append(TranscriptRole.SYSTEM, f"{prompt}\n{details}")
        try:
            return await future
        finally:
            self.pending = None
            self._approval_context = None
            self._approval_content = None
            if self.approval_view is not None:
                self._close_approval_view(self.approval_view)
            self.notices.resolved(notice)
            self._flush_deferred_reports()
            self.status.set_text("Decision closed")
            if self.question_inbox:
                self.question_inbox.attention.set_text("")
            if self.swarm_board:
                self.swarm_board.attention.set_text("")
            if self.side_chat:
                self.side_chat.attention.set_text("")

    def _review_approval_shortcut(self, focused):
        future = self.pending
        if focused is not self.composer or future is None or future.done() or self.recipe_review.is_open:
            return False
        asyncio.get_running_loop().call_soon(self._open_approval_view, future)
        return True

    def _open_approval_view(self, future):
        from wairu.tui.approval_view import ApprovalView

        tree = self.surface.tree
        if (self._closing or tree is None or tree.focused_widget is not self.composer or self._inspection_open()
                or self.pending is not future or future.done() or self.composer.editor_active
                or self._approval_content is None):
            return

        approval_context = self._approval_context

        async def decide(approved, *, remember=False):
            if self.pending is not future or future.done():
                raise ValueError("The approval has already been resolved.")
            if remember:
                approval_context.remember_shell = True
            future.set_result(approved)

        title, details, diff = self._approval_content
        remember = partial(decide, True, remember=True) if getattr(approval_context, "can_remember_shell", False) else None
        view = ApprovalView(title, details, self._close_approval_view, diff=diff, workspace=Path.cwd(),
                            decide=decide, remember=remember)
        self._mount_view(view, view.review_focus)
        self.approval_view = view

    def _close_approval_view(self, view):
        if self.approval_view is view:
            self.approval_view = None
            if self.surface.tree is not None:
                self._unmount_view(view)

    async def prompt_question(self, question: dict) -> dict:
        self._cancel_prediction()
        self._settle_stream(TranscriptStatus.COMPLETE)
        future = asyncio.get_running_loop().create_future()
        self.pending_question = (question, future)
        block = None
        if "questions" in question:
            self.question_form = QuestionFormDraft(question)
            self._show_inline(self.question_form.describe(), lines=11)
        else:
            block = self._append(TranscriptRole.SYSTEM, describe_question(question), TranscriptStatus.PENDING)
        self.status.set_text("Waiting for a question answer")
        notice = self.notices.waiting("Question waiting · return to chat to answer")
        if self.question_inbox:
            self.question_inbox.attention.set_text("Current turn is waiting for an answer · F8 returns to chat")
        if self.swarm_board:
            self.swarm_board.attention.set_text("Chat needs an answer · Esc returns to chat")
        if self.side_chat:
            self.side_chat.attention.set_text("Main chat needs an answer · Esc returns to chat")
        try:
            return await future
        finally:
            self.pending_question = None
            self.notices.resolved(notice)
            if self.question_form is not None:
                self.question_form = None
                self._hide_inline()
            elif block is not None:
                self.model.set_status(block, TranscriptStatus.COMPLETE)
            self.status.set_text("Question closed")
            self._flush_deferred_reports()
            if self.question_inbox:
                self.question_inbox.attention.set_text("")
            if self.swarm_board:
                self.swarm_board.attention.set_text("")
            if self.side_chat:
                self.side_chat.attention.set_text("")

    def submit(self, draft: str, done: Callable[[bool, str], None]) -> Callable[[], bool] | None:
        from wairu.repl.participants import live_participant_command

        self._cancel_prediction()
        command = draft.strip()
        token = command_token(command)
        self._hide_slash_menu()
        if self.composer.steering_submission:
            if self._staged_images():
                self._reject_steering("Ctrl+S sends text. Use Enter to queue the draft with its images.", done)
            else:
                self._start_steering_text(command, done)
            return
        if credential_command_has_extra_input(command):
            self.composer.set_text("")
            self.error("Use /help auth for key setup. Only enter the key at the hidden prompt.")
            done(False, "Use the hidden key prompt")
            return
        model_picker = None
        if token in {"model", "models"}:
            from wairu.repl.route_picker import model_picker_request

            _, *args = command.split(maxsplit=1)
            try:
                model_picker = model_picker_request(self.session, args[0] if args else "")
            except ValueError as exc:
                done(False, str(exc))
                return
        if token in {"quit", "exit", "q"}:
            args = command.split()[1:]
            if args not in ([], ["--after-turn"]):
                done(False, "Use /quit or /quit --after-turn.")
                return
            self._request_exit(after_turn=bool(args))
        elif command == "/cancel":
            self._request_cancel(done)
            return
        elif token == "queue":
            args = draft.split(maxsplit=1)
            self._start_queue_action(self._queue_command, done, args[1] if len(args) > 1 else "")
            return
        elif token == "steer":
            self._start_steering(command, done)
            return
        elif participant_action := live_participant_command(command):
            self._append(TranscriptRole.USER, draft)
            action = asyncio.create_task(self._report_live_participant(participant_action))
            self.member_actions.add(action)
            action.add_done_callback(self.member_actions.discard)
        elif token in {"goal", "g"} and (goal_parts := command.split(maxsplit=2))[1:2] == ["next"]:
            self._start_queue_action(self._upcoming_goal_command, done, goal_parts[2] if len(goal_parts) == 3 else "")
            return
        elif token in {"goal", "g"} and command.split()[1:] in (["pause"], ["cancel"]):
            self._start_queue_action(self._control_conversation_goal, done, command.split()[1])
            return
        elif (token in {"goal", "g"} and command.split()[1:] in ([], ["status"])
                and self.turn is not None and not self.turn.done()):
            self._start_queue_action(self._control_conversation_goal, done, "status")
            return
        elif token == "compact" and command.casefold().split(maxsplit=2)[1:2] in (["audit"], ["history"], ["show"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._inspect_compactions(command.split(maxsplit=1)[1]))
        elif token == "compact" and (chat := self._foreground_chat) is not None:
            if command.casefold().split(maxsplit=2)[1:2] == ["restore"]:
                done(False, "Finish the current turn before restoring a handoff")
                return
            parts = command.split(maxsplit=1)
            if problem := self._queue_compaction(chat, parts[1] if len(parts) == 2 else ""):
                done(False, problem)
                return
        elif self.picker is not None or self.council_retry_view is not None:
            done(False, "Finish or close the council picker")
            return
        elif self.route_picker is not None:
            done(False, "Finish or close the model picker")
            return
        elif self.swarm_launch_view is not None:
            done(False, "Finish or close the review swarm draft")
            return
        elif self.swarm_picker is not None:
            done(False, "Finish or close the swarm picker")
            return
        elif token == "editor":
            args = command.split(maxsplit=1)
            try:
                self.notices.announce(self.composer.configure_editor(args[1] if len(args) == 2 else ""))
            except ValueError as exc:
                self.notices.waiting(str(exc))
                done(False, str(exc))
                return
        elif token == "open":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current inspection before opening a file")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._open_workspace_source(parts[1] if len(parts) == 2 else ""))
        elif token == "quote":
            if (self.inspection is not None and not self.inspection.done()) or self._inspection_open():
                done(False, "Finish the current inspection before quoting a file")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._quote_file(draft, parts[1] if len(parts) == 2 else "", done))
            return
        elif token == "dictate":
            if (self.inspection is not None and not self.inspection.done()) or self._inspection_open():
                done(False, "Finish the current inspection before dictating")
                return
            self.inspection = asyncio.create_task(self._dictate_file(draft, done))
            return self.inspection.cancel
        elif token == "context" and command.casefold().split()[1:3] == ["preset", "use"]:
            if (self.inspection is not None and not self.inspection.done()) or self._inspection_open():
                done(False, "Finish the current inspection before staging context")
                return
            self.inspection = asyncio.create_task(self._stage_context_preset(draft, command.split(maxsplit=2)[2], done))
            return
        elif token == "search":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current inspection before searching code")
                return
            parts = command.split(maxsplit=1)
            asyncio.get_running_loop().call_soon(self._open_code_search, parts[1] if len(parts) == 2 else "")
        elif token == "lsp":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current inspection before navigating code")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._inspect_lsp(parts[1] if len(parts) == 2 else ""))
        elif token in ("image", "img", "image-ref"):
            parts = command.split(maxsplit=1)
            args = parts[1] if len(parts) == 2 else ""
            self._start_queue_action(self._image_command, done, args, token == "image-ref")
            return
        elif token == "attach":
            parts = command.split(maxsplit=1)
            self._start_queue_action(self._attach_files_command, done, parts[1] if len(parts) == 2 else "",
                                     self._clipboard_draft())
            return
        elif token == "draft":
            if self._inspection_open() or self.pending or self.pending_question:
                done(False, "Return to the conversation before managing saved drafts")
                return
            submitted = draft.lstrip()
            args = submitted[len(submitted.split(maxsplit=1)[0]):]
            self._start_queue_action(self._saved_draft_command, done, draft, args)
            return
        elif token in {"btw", "side"}:
            parts = command.split(maxsplit=1)
            try:
                self._open_side_chat(parts[1] if len(parts) == 2 else "")
            except ValueError as exc:
                done(False, str(exc))
                return
        elif token == "copy":
            if command.casefold() != "/copy":
                done(False, "Use /copy without arguments.")
                return
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._copy_reply())
        elif self.stage is not None and (words := command.casefold().split()) in (
            ["/help", "--browse"], ["/h", "--browse"], ["/?", "--browse"],
            ["/usage", "view"], ["/status", "view"], ["/s", "view"],
            ["/status", "workspace", "view"], ["/s", "workspace", "view"],
        ):
            if self._inspection_open():
                done(False, "Close the current inspection view first")
                return
            if words[1:] == ["workspace", "view"]:
                panel = "queue"
            else:
                panel = "usage" if token == "usage" else "status" if token in ("status", "s") else "commands"
            asyncio.get_running_loop().call_soon(self._open_next_panel, panel)
        elif token in {"status", "s", "usage"}:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=1)
            args = parts[1] if len(parts) == 2 else ""
            self.inspection = asyncio.create_task(self._inspect_statistics(token, args))
        elif token in {"provider", "providers"} and command.casefold().split(maxsplit=2)[1:2] == ["check"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, _, *args = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._inspect_provider_check(args[0] if args else ""))
        elif token == "diff" or (token == "worktree" and command.casefold().split()[1:2] == ["diff"]):
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection view first")
                return
            worktree = token == "worktree"
            parts = command.split(maxsplit=2 if worktree else 1)
            offset = 2 if worktree else 1
            self.inspection = asyncio.create_task(self._inspect_turn_diff(
                parts[offset] if len(parts) > offset else "", worktree=worktree,
            ))
        elif token == "theme":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection view first")
                return
            _, *args = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._theme_command(args[0] if args else ""))
        elif token == "settings":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection view first")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._open_settings(parts[1] if len(parts) == 2 else ""))
        elif token == "mcp" and not is_mcp_update(command):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, *args = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._inspect_mcp(args[0] if args else ""))
        elif token == "context" and (context_args := command.split(maxsplit=2)[1:2]) in ([], ["--recovery"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            args = command.split(maxsplit=1)[1] if context_args else ""
            self.inspection = asyncio.create_task(self._inspect_context(args))
        elif token in {"recovery", "archive-review"}:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=1)
            args = parts[1] if len(parts) == 2 else ""
            if token == "recovery" and args.casefold() in {"pick", "route"}:
                self.inspection = asyncio.create_task(self._open_recovery(route_change=args.casefold() == "route"))
            elif token == "recovery" and (fields := args.split())[:1] == ["draft"]:
                if len(fields) != 2:
                    done(False, "Use /recovery draft TURN_ID.")
                else:
                    self.inspection = asyncio.create_task(self._stage_archived_prompt(draft, fields[1], done))
                return
            else:
                self.inspection = asyncio.create_task(self._inspect_turn_recovery(token, args))
        elif token == "tools" and command.casefold().split(maxsplit=2)[1:2] not in (["limit"], ["schema-budget"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._inspect_tools(parts[1] if len(parts) == 2 else ""))
        elif token == "artifacts":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection view first")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._inspect_artifacts(parts[1] if len(parts) == 2 else ""))
        elif token == "notices":
            if len(command.split()) != 1:
                done(False, "Use /notices")
                return
            if not self.notices.open_history():
                done(False, "Notification history unavailable")
                return
        elif token == "tower" and is_tower_runner(command):
            if command in self.tower_runs:
                done(False, "This Tower command is already running")
                return
            task = asyncio.create_task(self._run_tower(command.split(maxsplit=1)[1]))
            self.tower_runs[command] = task
            task.add_done_callback(lambda _: self.tower_runs.pop(command, None))
        elif token == "tower" and command.casefold().split(maxsplit=2)[1:2] == ["timeline"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, _, *args = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._open_swarm_timeline("tower", args[0] if args else ""))
        elif token == "tower" and command.casefold().split(maxsplit=2)[1:2] == ["batches"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, _, *args = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._open_tower_batches(args[0] if args else ""))
        elif token == "tower" and (
            is_tower_inspection(command)
            or command.casefold().split(maxsplit=2)[1:2] in (["pause"], ["stop"], ["send"], ["broadcast"], ["revoke-peers"])
        ):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=1)
            self.inspection = asyncio.create_task(self._inspect_tower(parts[1] if len(parts) == 2 else ""))
        elif command == "/questions":
            if problem := self._open_questions():
                done(False, problem)
                return
        elif token == "swarm" and command.casefold().split()[1:2] == ["pick"]:
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current inspection before choosing workers")
                return
            if self._queue_busy() or (self.turn is not None and not self.turn.done()):
                done(False, "Finish the current turn before choosing workers")
                return
            _, _, *args = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._open_swarm_picker(args[0] if args else ""))
        elif token in {"tasks", "task"} or command.casefold() == "/swarm":
            from wairu.sessions.swarm_job_notices import parse_review_history_args

            fields = command.casefold().split()[1:]
            try:
                before = parse_review_history_args(fields) if fields else None
            except ValueError as exc:
                done(False, str(exc))
                return
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._open_tasks(reviews=bool(fields), before=before,
                                                                  swarms_only=token == "swarm"))
        elif command.startswith("!") or token == "shell":
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection view first")
                return
            parts = draft.lstrip().split(maxsplit=1)
            shell_command = draft.lstrip()[1:] if command.startswith("!") else (parts[1] if len(parts) == 2 else "")
            self.inspection = asyncio.create_task(self._start_operator_shell(shell_command, done))
            return
        elif command == "/detach" or command.split()[:1] == ["/jobs"]:
            if command == "/detach":
                if self.foreground_job_id is None:
                    done(False, "No foreground shell job to detach")
                    return
                command = f"/jobs detach {self.foreground_job_id}"
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._job_command(command.split()[1:]))
        elif command.split()[:1] in (["/allow"], ["/deny"]):
            operation, *decision = command.split(maxsplit=2)
            if (
                self.pending is None
                or self.pending.done()
                or not decision or decision[0] != str(self.decision_id)
            ):
                self.status.set_text("No matching pending decision")
                done(False, "No matching pending decision")
                return
            if len(decision) == 2:
                from wairu.sessions.tool_outcomes import normalize_denial_reason

                try:
                    if operation == "/allow" and decision[1] == "--remember":
                        if not getattr(self._approval_context, "can_remember_shell", False):
                            raise ValueError("Remembering is available for exact local shell commands.")
                        self._approval_context.remember_shell = True
                    elif operation != "/deny" or not getattr(self._approval_context, "recorded_review", False):
                        raise ValueError("A reason requires a recorded /deny decision")
                    else:
                        self._approval_context.denial_reason = normalize_denial_reason(decision[1])
                except ValueError as exc:
                    self.status.set_text(str(exc))
                    done(False, str(exc))
                    return
            self.pending.set_result(operation == "/allow")
        elif command and command.split(maxsplit=1)[0] in FORM_COMMANDS:
            try:
                if self.pending_question is None or self.pending_question[1].done():
                    raise ValueError("No matching pending question")
                question, answer = self.pending_question
                if self.question_form is None:
                    answer.set_result(parse_question_command(question, draft))
                elif payload := self.question_form.apply(draft):
                    answer.set_result(payload)
                else:
                    self.inline_view.set_text(self.question_form.describe())
                    self.inline_view.scroll_to_line(0)
                    if command.startswith("/choose "):
                        self.status.set_text("Draft selection saved")
            except ValueError as exc:
                done(False, str(exc))
                return
        elif command.split()[:1] == ["/trace"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            args = command[len("/trace"):].lstrip()
            self.inspection = asyncio.create_task(self._inspect_recorded_trace(args))
        elif token == "plan" and command.casefold().split()[1:] in ([], ["show"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._inspect_plan())
        elif command.split()[:2] == ["/council", "inspect"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._open_evidence(command.split(maxsplit=1)[1]))
        elif command.split()[:2] == ["/council", "timeline"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            args = command.split(maxsplit=2)[2:]
            self.inspection = asyncio.create_task(self._open_council_timeline(args[0] if args else ""))
        elif token == "council" and command.casefold().split()[1:2] == ["history"]:
            args = command.split()[2:]
            if args not in ([], ["--workspace"]):
                done(False, "Use /council history [--workspace].")
                return
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection before opening council history")
                return
            self.inspection = asyncio.create_task(self._open_council_history(whole_workspace=bool(args)))
        elif (self.stage is not None and token == "council" and len(command.split()) == 3
              and command.split()[1] in {"polls", "workgroups", "requests"} and not command.split()[2].startswith("-")):
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection before opening Council records")
                return
            _, tab, parent = command.split()
            try:
                parent = UUID(parent).hex
            except ValueError:
                done(False, "Enter the full parent Council ID")
                return
            asyncio.get_running_loop().call_soon(self._open_council_desk, parent, tab)
        elif command.split()[:2] in (["/council", "list"], ["/council", "polls"], ["/council", "show"], ["/council", "diff"],
                                     ["/council", "compare"], ["/council", "rank"], ["/council", "sources"],
                                     ["/council", "reads"], ["/council", "requests"], ["/council", "presets"],
                                     ["/council", "preview-memory"],
                                     ["/council", "memo"], ["/council", "discuss"], ["/council", "usage"], ["/council", "workgroups"],
                                     ["/council", "index-search-revoke"], ["/council", "pause"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            self.inspection = asyncio.create_task(self._council(command))
        elif command.split()[:2] in (["/swarm", "timeline"], ["/swarm", "lineage"], ["/swarm", "tree"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, action, *args = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._open_swarm_timeline(action, args[0] if args else ""))
        elif token == "swarm" and command.lower().split()[1:2] == ["usage"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._inspect_swarm_usage(parts[2] if len(parts) == 3 else ""))
        elif token == "swarm" and command.casefold().split()[1:2] == ["watch"]:
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection before opening the swarm roster")
                return
            parts = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._open_swarm_roster(parts[2] if len(parts) == 3 else ""))
        elif token == "swarm" and command.casefold().split()[1:2] == ["brief"]:
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=2)
            self.inspection = asyncio.create_task(self._stage_swarm_brief(draft, parts[2] if len(parts) == 3 else "", done))
            return
        elif token == "review":
            from wairu.repl.swarm_launch import review_launch_arguments

            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Close the current inspection before opening a Git review")
                return
            try:
                _, *parts = command.split(maxsplit=1)
                args = review_launch_arguments(parts[0] if parts else "")
            except ValueError as exc:
                done(False, str(exc))
                return
            self.inspection = asyncio.create_task(self._operator_swarm("launch", args))
        elif token == "swarm" and command.lower().split()[1:2] in (
            ["assignment"], ["commit"], ["compare"], ["continue"], ["diff"], ["find"], ["launch"], ["follow"], ["pause"],
            ["list"], ["preview-memory"], ["recovery"], ["relaunch"], ["research-findings"], ["retry"], ["settle"],
            ["status"], ["result"], ["withhold"],
        ):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            _, action, *args = command.split(maxsplit=2)
            if action.lower() == "status" and not args:
                self.inspection = asyncio.create_task(self._inspect_swarm())
            else:
                self.inspection = asyncio.create_task(self._operator_swarm(action.lower(), args[0] if args else ""))
        elif command.split()[:2] == ["/swarm", "board"]:
            if self.inspection is None or self.inspection.done():
                self.inspection = asyncio.create_task(self._inspect_swarm_board(command.split()[2:]))
        elif command.split()[:2] in (
            ["/swarm", "steer"], ["/swarm", "broadcast"], ["/swarm", "revoke-peers"],
            ["/swarm", "withdraw"],
            ["/swarm", "address"], ["/swarm", "steer-worker"], ["/swarm", "wake-worker"],
            ["/swarm", "revoke-peer-group"], ["/swarm", "revoke-peer-wake"],
        ):
            tokens = command.split(maxsplit=3)
            swarm = self._active_swarm()
            try:
                if swarm is None:
                    raise ValueError("Local swarm unavailable")
                if tokens[1] == "withdraw":
                    from wairu.sessions.swarm_inbox import parse_withdrawal

                    request = swarm.withdraw_active_message(*parse_withdrawal(command.split()[2:]))
                elif tokens[1] == "broadcast":
                    payload = command.split(maxsplit=2)
                    if len(payload) != 3:
                        raise ValueError("Usage: /swarm broadcast TEXT")
                    request = swarm.broadcast_active_members(payload[2])
                elif tokens[1] == "revoke-peers":
                    if len(tokens) != 3 or not tokens[2].isascii() or not tokens[2].isdecimal():
                        raise ValueError("Usage: /swarm revoke-peers GENERATION")
                    request = swarm.revoke_active_peers(int(tokens[2]))
                elif tokens[1] == "revoke-peer-wake":
                    if len(tokens) != 4 or len(tokens[3].split()) != 1:
                        raise ValueError("Usage: /swarm revoke-peer-wake GROUP GRANT")
                    request = swarm.revoke_worker_wake(tokens[2], tokens[3])
                elif tokens[1] == "revoke-peer-group":
                    if len(tokens) != 3:
                        raise ValueError("Usage: /swarm revoke-peer-group ID")
                    request = swarm.revoke_worker_group(tokens[2])
                elif tokens[1] == "address":
                    if len(tokens) != 3:
                        raise ValueError("Usage: /swarm address WORKER")
                    request = swarm.worker_address(tokens[2])
                elif tokens[1] in {"steer-worker", "wake-worker"}:
                    from wairu.sessions.swarm_addresses import worker_message_args

                    payload = command.split(maxsplit=2)
                    fields = worker_message_args(payload[2] if len(payload) == 3 else "")
                    operation = swarm.steer_worker if tokens[1] == "steer-worker" else swarm.request_worker_wake
                    request = operation(*fields)
                else:
                    if len(tokens) != 4 or not tokens[2].isascii() or not tokens[2].isdecimal():
                        raise ValueError("Usage: /swarm steer MEMBER TEXT")
                    request = swarm.steer_active_member(int(tokens[2]), tokens[3])
            except ValueError as exc:
                done(False, str(exc))
                return
            action = asyncio.create_task(self._report_message(request, done))
            self.member_actions.add(action)
            action.add_done_callback(self.member_actions.discard)
            return
        elif command.split()[:2] == ["/swarm", "stop"]:
            from wairu.sessions.swarm_control import prepare_active_stop

            swarm = self._active_swarm()
            try:
                if swarm is None:
                    raise ValueError("Local swarm unavailable")
                request = prepare_active_stop(swarm, command.casefold().split()[2:])
            except ValueError as exc:
                done(False, str(exc))
                return
            action = asyncio.create_task(self._report_member_stop(request))
            self.member_actions.add(action)
            action.add_done_callback(self.member_actions.discard)
        elif command and not command.startswith("/"):
            if ((self.turn is None or self.turn.done()) and not self._inspection_open() and not self._queue_busy()
                    and (command.startswith("@") or callable(getattr(self.session, "_pending_recorded_turn", None))
                         or self._staged_images()
                         or getattr(self.session, "needs_model_selection", False) is True)):
                if self.inspection is not None and not self.inspection.done():
                    done(False, "Inspection in progress")
                else:
                    self.inspection = asyncio.create_task(self._prepare_chat_draft(draft, done))
            else:
                self._send_chat_draft(draft, done)
            return
        elif self.turn is not None and not self.turn.done():
            self._hold_busy_slash_command(draft)
            done(False, "Turn in progress")
            return
        elif token == "resume-turn" and self._staged_images():
            done(False, "Clear staged images with /image clear before reopening this turn.")
            return
        elif token == "rewind":
            from wairu.repl.rewind import parse_rewind

            if self._inspection_open() or self._queue_busy() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current operation before rewinding")
                return
            parts = command.split(maxsplit=1)
            try:
                turn, name = parse_rewind(parts[1] if len(parts) == 2 else "")
            except ValueError as exc:
                done(False, str(exc))
                return
            self.turn = asyncio.create_task(self._process(draft) if turn else self._open_rewind(name))
        elif token == "sessions" or command.casefold().split() in (["/resume"], ["/resume", "--pending"]):
            if self.inspection is not None and not self.inspection.done():
                done(False, "Inspection in progress")
                return
            parts = command.split(maxsplit=1)
            query = parts[1].strip() if len(parts) > 1 else None
            self.inspection = asyncio.create_task(self._open_session_browser(query))
        elif token == "council" and command.casefold().split()[1:2] in ([], ["pick"], ["ask"]):
            _, *parts = command.split(maxsplit=2)
            arguments = parts[1] if len(parts) == 2 else ""
            picker_options = {"draft_args": arguments} if parts and parts[0].casefold() == "ask" else {"read_args": arguments}
            self.turn = asyncio.create_task(self._open_picker(**picker_options))
        elif token in {"model", "models"} and command.casefold().split()[1:] in (["saved"], ["recent"]):
            asyncio.get_running_loop().call_soon(partial(self._open_route_picker, route_group=command.casefold().split()[1]))
        elif model_picker is not None:
            provider, query = model_picker
            open_picker = partial(self._open_route_picker, provider=provider, model_query=query)
            asyncio.get_running_loop().call_soon(open_picker)
        elif token in {"provider", "providers"} and command.casefold().split()[1:] in ([], ["pick"]):
            asyncio.get_running_loop().call_soon(self._open_route_picker, True)
        elif token in {"provider", "providers"} and command.casefold().split(maxsplit=2)[1:2] == ["credentials"]:
            parts = shlex.split(command)
            provider = parts[2] if len(parts) == 3 else None
            open_keys = partial(self._open_route_picker, provider_only=True, provider=provider, key_menu=True)
            asyncio.get_running_loop().call_soon(open_keys)
        elif command.casefold().split() in (["/provider", "add"], ["/providers", "add"]):
            asyncio.get_running_loop().call_soon(self._open_route_picker, True, False, True)
        elif command.casefold().split() in (["/secondary-model"], ["/secondary-model", "pick"]):
            asyncio.get_running_loop().call_soon(self._open_route_picker, False, True)
        elif command.split(maxsplit=1)[:1] == ["/context"]:
            self.turn = asyncio.create_task(self._process(draft))
        elif command.casefold().split(maxsplit=2)[:2] == ["/participants", "use"]:
            self._append(TranscriptRole.USER, draft)
            self._start_foreground_chat(self._process, draft)
        elif token == "findings" and command.casefold().split()[1:2] == ["run"]:
            if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
                done(False, "Finish the current inspection before running a findings review")
                return
            parts = command.split(maxsplit=2)
            self._start_foreground_chat(self._review_findings, parts[2] if len(parts) == 3 else "")
        elif token == "skills" and len(parts := command.split(maxsplit=2)) > 1 and parts[1].lower() in {"pick", "run", "use"}:
            _, action, *args = parts
            arguments = args[0] if args else ""
            if action.lower() == "pick":
                asyncio.get_running_loop().call_soon(self._open_skill_picker, arguments)
            elif action.lower() == "run":
                self._append(TranscriptRole.USER, draft)
                self.turn = asyncio.create_task(self._run_prompt_recipe(arguments))
            else:
                if self.inspection is not None and not self.inspection.done():
                    done(False, "Finish the current inspection before applying a skill")
                else:
                    self.inspection = asyncio.create_task(self._prepare_chat_draft(draft, done, skill_args=arguments))
                return
        elif command:
            if not is_credential_command(draft):
                self._append(TranscriptRole.USER, draft)
            self.turn = asyncio.create_task(self._process(draft))
        done(True, "")

    async def _prepare_chat_draft(self, draft, done, *, skill_args=None):
        from wairu.repl.route_picker import check_selected_effort

        image_draft = skill_args is None and bool(self._staged_images())
        try:
            if skill_args is None and draft.lstrip().startswith("@"):
                from wairu.repl.participants import participant_mention

                if mention := await participant_mention(self.session, draft.lstrip()):
                    if image_draft:
                        done(False, "Participant questions take text. Clear the staged images before sending.")
                        return
                    if self._closing or self.composer.value != draft or not self.composer.submission_pending:
                        done(False, "The participant draft changed.")
                        return
                    self._append(TranscriptRole.USER, draft)
                    self.turn = asyncio.create_task(self._process(mention))
                    done(True, "")
                    return
            check = getattr(self.session, "_pending_recorded_turn", None)
            pending = await check() if callable(check) else None
        except (OSError, ValueError, sqlite3.Error):
            done(False, "Could not check for a pending turn. Press Enter to retry.")
            return
        if self._closing or self.composer.value != draft or not self.composer.submission_pending:
            done(False, "Draft changed. Press Enter to send.")
        elif pending:
            done(False, "Draft kept · Recover the pending turn first")
            await self._open_recovery()
        elif getattr(self.session, "needs_model_selection", False) is True:
            done(False, "Choose a model to send this draft")
            self._open_route_picker(vision_required=image_draft, draft=draft if skill_args is None else None)
        else:
            if image_draft:
                try:
                    self.session.check_draft_image_route(draft)
                except VisionRouteUnavailable:
                    done(False, "Choose a vision model to send this draft")
                    self._open_route_picker(vision_required=True, draft=draft)
                    return
                except ValueError as exc:
                    done(False, str(exc))
                    self.status.set_text(str(exc))
                    return
            problem = None
            try:
                await check_selected_effort(self.session)
            except ValueError as exc:
                problem = str(exc)
            if self._closing or self.composer.value != draft or not self.composer.submission_pending:
                done(False, "Draft changed. Press Enter to send.")
            elif problem:
                done(False, problem)
                self._show_report(problem)
                self._open_route_picker(provider=self.session.provider, effort_model=self.session.model,
                                        draft=draft if skill_args is None else None)
            elif skill_args is not None:
                await self._send_skill_draft(draft, skill_args, done)
            else:
                self._send_chat_draft(draft, done)

    async def _send_skill_draft(self, draft, args, done):
        try:
            request, selected = await select_skill(self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            reason = skill_text(str(exc))
            self.notices.waiting(reason)
            self.status.set_text("Skill needs review · F9 opens the picker")
            done(False, reason)
            return
        if self._closing or self.composer.value != draft or not self.composer.submission_pending:
            done(False, "Draft changed. Press Enter to send.")
        elif self.turn is not None and not self.turn.done():
            done(False, "Turn in progress. Press Enter to retry.")
        else:
            self._append(TranscriptRole.USER, request)
            self._start_foreground_chat(self._process, request, selected)
            done(True, "")

    def _send_chat_draft(self, draft, done):
        if (self._foreground_chat is not None or self.followups.entries or self.followup_attempt is not None
                or self._queue_busy() or self._staged_images()):
            self._start_queue_action(self._queue_prompt, done, draft)
        elif self.turn is not None and not self.turn.done():
            self.notices.waiting("Turn in progress. Press Enter to retry.")
            done(False, "Turn in progress")
        else:
            self._append(TranscriptRole.USER, draft)
            self._start_foreground_chat(self._process, draft, predict=True)
            done(True, "")

    def _start_steering(self, command, done):
        parts = command.split(maxsplit=1)
        if len(parts) != 2:
            self._reject_steering("Use /steer TEXT to guide the active recorded turn", done)
            return
        self._start_steering_text(parts[1], done)

    def _active_steering_source(self):
        target = self._active_recorded_turn()
        if target is not None and target.started.done() and target.receipts.steering_enabled:
            return target.receipts
        if self._darwin_turn is not None:
            owner, recording = self._darwin_turn
            if owner is self.turn and not owner.done() and recording.pending and recording.opening.get("darwin_owner_steering"):
                return recording.writer
        return None

    def _start_steering_text(self, text, done):
        if self._steering_action is not None and not self._steering_action.done():
            self._reject_steering("Wait for the current steering request to settle", done)
            return
        source = self._active_steering_source()
        if self._unconfirmed_steer is not None and self._unconfirmed_steer[2] == text:
            attempt = self._unconfirmed_steer
        elif source is not None:
            attempt = (source, uuid4().hex, text)
        else:
            self._reject_steering("No active recorded turn that supports steering", done)
            return
        action = asyncio.create_task(self._submit_steering(attempt, done))
        self._steering_action = action
        self.member_actions.add(action)
        action.add_done_callback(self.member_actions.discard)

    async def _submit_steering(self, attempt, done):
        source, command_id, text = attempt
        journal, workspace, turn_id = source.journal, source.workspace, source.id
        active = source is self._active_steering_source()

        def send():
            if active:
                return queue_steering(journal, workspace, turn_id, command_id, None, text)
            with journal.transaction() as db:
                if receipt := steering_status(db, workspace, turn_id, command_id):
                    return receipt
            raise ValueError("The selected turn ended before steering was queued")

        try:
            receipt = await asyncio.to_thread(send)
        except (OSError, sqlite3.Error):
            self._unconfirmed_steer = attempt
            self._reject_steering("Steering receipt unavailable. Retry the unchanged correction with Ctrl+S or /steer", done)
        except ValueError as exc:
            self._unconfirmed_steer = None
            self._reject_steering(str(exc), done)
        else:
            self._unconfirmed_steer = None
            self.notices.announce(describe_steering(receipt))
            done(True, "")

    def _reject_steering(self, message, done):
        self.notices.announce(message, NotificationSeverity.WARNING)
        done(False, message)

    def _interrupt_foreground(self):
        if self.next_panel is not None:
            asyncio.get_running_loop().call_soon(self.next_panel.back)
            return True
        if self.council_desk is not None:
            asyncio.get_running_loop().call_soon(self.council_desk.back)
            return True
        if self.theme_picker is not None:
            asyncio.get_running_loop().call_soon(self.theme_picker.restore)
            return True
        if self.approval_view is not None:
            asyncio.get_running_loop().call_soon(self.approval_view.back)
            return True
        if self.followup_editor is not None:
            if not self._queue_busy():
                asyncio.get_running_loop().call_soon(self._close_followup_editor, self.followup_editor)
            return True
        if self.followup_manager is not None:
            asyncio.get_running_loop().call_soon(self.followup_manager.back)
            return True
        if self.file_picker is not None:
            asyncio.get_running_loop().call_soon(self.file_picker.close, self.file_picker, None)
            return True
        if self.settings_view is not None:
            asyncio.get_running_loop().call_soon(self._close_settings)
            return True
        if self.swarm_picker is not None:
            asyncio.get_running_loop().call_soon(self._close_swarm_picker)
            return True
        if self.side_chat is not None:
            task = self.side_chat.task
            if task is None or task.done():
                return False
            self.side_chat.cancel()
            return True
        if not (
            self.picker is not None or self.route_picker is not None or self._cancel_attempt is not None
            or (self.turn is not None and not self.turn.done())
        ):
            return False
        self._cancel_prediction()
        self._request_cancel(self._interrupt_result)
        return True

    def _interrupt_result(self, accepted, message):
        if not accepted:
            self.notices.announce(message, NotificationSeverity.WARNING)

    def _request_exit(self, *, after_turn=False):
        if self._quit_wait is not None:
            if not after_turn:
                self.app.stop(reason="exit requested again")
            return
        owner, target = self.turn, self._recorded_turn
        owns_recording = target is not None and target.owner is owner
        sealing = owns_recording and (target.receipts.sealing_reply or target.receipts.closed is not None)
        request = self._model_request
        visible_answer = (
            owns_recording and self.streaming_block is not None and request is not None
            and request.first_visible_ms is not None
            and (attempt := target.receipts.provider_attempt or {}).get("sequence") == request.sequence
            and attempt.get("tool_inventory", {}).get("counts", {}).get("requested") == 0
        )
        grace = getattr(self.session, "quit_reply_grace_seconds", 2.0)
        if owner is None or owner.done() or not (after_turn or (grace and (sealing or visible_answer))):
            self.app.stop(reason="operator quit")
            return
        if not after_turn:
            target.receipts.exit_after_reply = True
        self._closing = True
        if after_turn:
            message = "Quitting after the current turn"
        else:
            message = "Saving the completed turn" if sealing else "Waiting for the final reply"
        self.notices.announce(f"{message} · /quit exits now")
        self._quit_wait = asyncio.create_task(self._exit_when_settled(owner, timeout=None if after_turn else grace))

    async def _exit_when_settled(self, owner, *, timeout):
        await asyncio.wait({owner}, timeout=timeout)
        self.app.stop(reason="operator quit after turn")

    def _request_cancel(self, done):
        if self.recipe_review.is_open:
            self.recipe_review.cancel()
        elif self.picker is not None:
            self._close_picker(None)
        elif self.route_picker is not None:
            self.route_picker.cancel()
        elif self._start_recorded_cancel(done):
            return
        elif self.followups.entries:
            self._start_queue_action(self._cancel_with_queue, done, self.turn)
            return
        else:
            self._cancel_turn(self.turn)
        done(True, "")

    def _cancel_turn(self, turn):
        if turn is not None and not turn.done():
            if self._darwin_turn is not None and self._darwin_turn[0] is turn:
                if self._darwin_interrupt is not None or turn.cancelling() or not self._darwin_turn[1].pending:
                    return
                self._darwin_interrupt = turn, True
                self.status.set_text("Stopping recorded Darwin turn")
            chat, self._foreground_chat = self._foreground_chat, None
            if chat is not None:
                self._discard_queued_compaction(chat)
            turn.cancel()

    def _discard_queued_compaction(self, chat):
        if chat.queued_compaction is not None:
            chat.queued_compaction = None
            self._append(TranscriptRole.SYSTEM, "Queued compaction cancelled with the turn.")

    def _start_recorded_cancel(self, done):
        attempt = self._cancel_attempt
        if attempt is None:
            target = self._active_recorded_turn()
            if target is None:
                return False
            attempt = (target, uuid4().hex)
        if self._queue_busy():
            done(False, "A queue action is still settling")
            return True
        self._cancel_attempt = attempt
        self._start_queue_action(self._cancel_recorded, done, *attempt)
        return True

    async def _cancel_recorded(self, target, command_id):
        if not target.started.done():
            # Await admission or failure of this exact task. Interrupting an
            # admission write can leave a committed turn needing recovery.
            await asyncio.wait((target.started, target.owner), return_when=asyncio.FIRST_COMPLETED)
        receipts = target.receipts
        try:
            receipt = await asyncio.to_thread(
                queue_cancel, receipts.journal, receipts.workspace, receipts.id, command_id, None, pause_queue=True,
            )
        except (OSError, sqlite3.Error) as exc:
            self.followup_blocked = True
            self._show_followups()
            raise ValueError("Cancellation receipt unavailable. Repeat /cancel to check the original request") from exc
        except ValueError:
            self._cancel_attempt = None
            raise
        self._cancel_attempt = None
        if receipt["state"] in ("queued", "stopped", "archived"):
            self.followup_blocked = True
            try:
                await self.followups.update("list" if self.followups.store is not None else "pause", hold=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.notices.announce(f"Could not refresh follow-ups: {exc}", NotificationSeverity.WARNING)
            else:
                self.followup_blocked = False
        self.notices.announce(describe_cancellation(receipt))

    def _queue_busy(self):
        return self.followup_action is not None and not self.followup_action.done()

    def _start_queue_action(self, action, done, *args):
        if self._queue_busy():
            done(False, "A queue action is still settling")
            return
        self.followup_action = asyncio.create_task(self._queue_action(action, done, *args))

    async def _queue_action(self, action, done, *args):
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
            done(False, str(exc))
        else:
            self._show_followups()
            done(True, "")

    async def _queue_prompt(self, draft):
        if queue := getattr(self.session, "recorded_followup_queue", None):
            await self.followups.select_store(queue())
        images = self._staged_images()
        if self.followup_attempt is None or self.followup_attempt[:2] != (draft, images):
            self.followup_attempt = draft, images, uuid4().hex
        await self.followups.add(self.followup_attempt[2], draft, images)
        if images:
            self.session.release_staged_images(images)
        self.followup_attempt = None
        self._image_submission = None

    def _staged_images(self):
        return getattr(self.session, "staged_images", ())

    async def _saved_draft_command(self, draft, args):
        from wairu.sessions.saved_drafts import SavedDraft

        def same_draft():
            return not self._closing and self.composer.value == draft and self.composer.submission_pending

        result = await self.session.manage_saved_draft(args, accept=same_draft)
        if isinstance(result, SavedDraft):
            self._replace_submitted_draft(draft, result.text)
            self.session.append_prepared_draft_images(result.images)
            self.notices.announce(f"Restored draft {result.name} · Enter sends")
        else:
            self._show_report(result)

    async def _image_command(self, args, saved):
        if not callable(getattr(self.session, "stage_draft_image", None)):
            raise ValueError("Image attachments are unavailable in this session")
        try:
            source, text = split_path_argument(args)
        except ValueError as exc:
            raise ValueError("Quote image paths with spaces. Use /image PATH [MESSAGE]") from exc
        if saved and source == "list":
            self._show_report(await self.session.saved_dialogue_image_report(text))
            return
        if not saved and source in (None, "list") and not text:
            images = self._staged_images()
            labels = [image.get("media_type", "saved image") for image in images]
            self._show_report("\n".join(f"{index}. {label}" for index, label in enumerate(labels, 1))
                              if labels else "No images staged. Use /image PATH or /image paste.")
            return
        if not saved and source == "paste":
            if text:
                raise ValueError("Use /image paste to stage the image, then send a prompt")
            helpers = clipboard_helpers()
            if not helpers:
                raise ValueError("Image paste needs wl-paste on Wayland or xclip on X11. A local path also works")
            await self._paste_desktop_clipboard(helpers, self._clipboard_draft(), image_only=True)
            return
        if not saved and source in ("remove", "clear"):
            if source == "clear" and not text:
                self.session.remove_staged_image(None)
                self._show_report("Cleared staged images.")
            elif source == "remove" and text.isascii() and text.isdecimal() and len(text) <= 3:
                self.session.remove_staged_image(int(text))
            else:
                raise ValueError("Use /image clear or /image remove NUMBER")
            self._image_submission = None
            return
        if not source:
            raise ValueError("Use /image-ref REF [MESSAGE]" if saved else "Use /image PATH [MESSAGE]")
        if text.startswith("/"):
            raise ValueError("Give the image a prompt, or omit the message to stage it")

        attempt = source, saved, text
        if not text or self._image_submission != attempt:
            if saved:
                await self.session.stage_saved_image(source)
            else:
                await self.session.stage_draft_image(source)
        if text:
            self._image_submission = attempt
            try:
                await self._queue_prompt(text)
            finally:
                self._show_followups()
        else:
            self.notices.announce("Image staged · Send a prompt to use it")

    def _clipboard_draft(self):
        return (self.composer.value, self.composer.cursor, self.composer.selection, self.composer.submission_pending)

    def _same_paste_draft(self, draft):
        tree = self.composer.tree
        return (not self._closing and tree is not None and tree.focused_widget is self.composer
                and self._clipboard_draft() == draft)

    async def _attach_files_command(self, args, draft):
        try:
            parts = shlex.split(args)
        except ValueError as exc:
            raise ValueError("Quote paths with spaces. Use /attach PATH [PATH …]") from exc
        if not parts or not all(parts):
            raise ValueError("Use /attach PATH [PATH …]")
        paths = tuple(path_from_file_uri(part) if part.casefold().startswith("file:") else Path(part) for part in parts)
        await self._stage_file_selection(paths, draft, replace_command=True)

    async def _stage_file_selection(self, paths, draft, *, image_only=False, replace_command=False):
        staged = self._staged_images()
        references, images = await asyncio.to_thread(
            self._draft_files().prepare_attachments, paths, staged, image_only=image_only,
        )
        if not self._same_paste_draft(draft) or self._staged_images() != staged:
            raise ValueError("The draft changed while the files were being prepared. Try again")
        append = getattr(self.session, "append_prepared_draft_images", None)
        if images and not callable(append):
            raise ValueError("Image attachments are unavailable in this session")
        if references:
            if replace_command:
                self.composer.select_all()
            if not self.composer.paste(file_reference_text(self.composer, references)):
                self.composer.clear_selection()
                raise ValueError("The file references could not be inserted")
        if images:
            append(images)

    async def _paste_desktop_clipboard(self, helpers, draft, *, image_only=False):
        selection = await read_clipboard(helpers, image_only=image_only)

        if not self._same_paste_draft(draft):
            raise ValueError("The draft changed before the clipboard paste finished. Paste again")
        if isinstance(selection, ClipboardImage):
            stage = getattr(self.session, "stage_clipboard_image", None)
            if not callable(stage):
                raise ValueError("Image attachments are unavailable in this session")
            await stage(selection.data, selection.media_type, accept=lambda: self._same_paste_draft(draft))
            self.notices.announce("Image staged · Send a prompt to use it")
        elif isinstance(selection, ClipboardFiles):
            await self._stage_file_selection(selection.paths, draft, image_only=image_only)
        elif image_only:
            raise ValueError("Copy a PNG, JPEG, GIF or WebP image first")
        elif isinstance(selection, str):
            if not self.composer.paste(selection.replace("\r\n", "\n")):
                raise ValueError("The clipboard text could not be inserted")
        elif not self.composer.paste_clipboard():
            raise ValueError("The clipboard has no supported text or image")

    async def _queue_command(self, args):
        action, identifier, value = parse_queue_command(args)
        if action == "manage":
            await self._open_followup_manager()
            return
        if action == "edit" and value is None:
            await self._open_followup_editor(identifier)
            return
        if action == "add":
            await self._queue_prompt(value)
        else:
            await self.followups.update(action, identifier, value)
        if action == "resume" or not self.followups.entries:
            self.followup_blocked = False
        entries = self.followups.entries
        self._show_report(format_followups(entries, held=not entries and await self.followups.held()))

    async def _open_followup_manager(self):
        from wairu.tui.followup_queue import FollowupQueue

        if self._inspection_open():
            raise ValueError("Close the current view before opening the follow-up queue.")
        snapshot = await self.followups.snapshot()
        if self._closing or self.surface.tree is None:
            return
        view = FollowupQueue(snapshot, self._update_followup_manager, self._edit_managed_followup,
                             self._close_followup_manager)
        self._mount_view(view, view.choices)
        self.followup_manager = view

    async def _update_followup_manager(self, action, identifier, value, expected):
        if action != "list":
            await self.followups.update(action, identifier, value, expected=expected)
        snapshot = await self.followups.snapshot()
        if action == "resume" or not snapshot.entries:
            self.followup_blocked = False
        if self.surface.tree is not None:
            self._show_followups()
        return snapshot

    def _close_followup_manager(self, view):
        if self.followup_manager is view and self.followup_editor is None and self.surface.tree is not None:
            self.followup_manager = None
            self._unmount_view(view)

    async def _edit_managed_followup(self, view, entry):
        await self._open_followup_editor(entry.turn_id, manager=view, expected=entry)

    async def _open_followup_editor(self, identifier, *, manager=None, expected=None):
        from avui.widgets import AgentComposer, AgentComposerConfig

        if (self._inspection_open() if manager is None else
                self.followup_manager is not manager or self.followup_editor is not None):
            raise ValueError("Close the current view before editing a queued prompt.")
        await self.followups.update("list")
        if expected is not None and expected not in self.followups.entries:
            raise JournalConflict("The queued prompt changed. Review the current list and try again.")
        selected = select_followup(self.followups.entries, identifier)
        if self._closing or self.surface.tree is None:
            return
        title = f"Edit queued prompt {selected.turn_id[:8]}"
        if selected.image_count:
            title += f" · {selected.image_count} attached {'image' if selected.image_count == 1 else 'images'}"
        editor = AgentComposer(WidgetConfig("followup-prompt", focusable=True), AgentComposerConfig(persist_history=False))
        editor.set_text(selected.text)
        if editor.value != selected.text:
            raise ValueError("That queued prompt could not be opened in the editor.")
        hint = Label("Enter saves · Ctrl+J inserts a newline · Esc cancels")
        view = Stack(Label(title), editor, hint, id="followup-editor")
        view.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])

        def submit(text, done):
            def complete(ok, message):
                done(ok, message)
                if not ok:
                    hint.set_text(plain_output(message))

            self._start_queue_action(self._save_followup_edit, complete, view, selected, text)

        editor.set_submission_handler(submit)
        self._mount_view(view, editor, covered=manager)
        self.followup_editor = view

    async def _save_followup_edit(self, view, selected, text):
        if self.followup_editor is not view:
            raise ValueError("Open the queued prompt again to edit it.")
        snapshot = await self.followups.edit(selected, text)
        if self.followup_manager is not None:
            self.followup_manager.show_snapshot(snapshot)
        else:
            self._show_report(format_followups(self.followups.entries))
        asyncio.get_running_loop().call_soon(self._close_followup_editor, view)

    def _close_followup_editor(self, view):
        if self.followup_editor is view and self.surface.tree is not None:
            self.followup_editor = None
            if (manager := self.followup_manager) is None:
                self._unmount_view(view)
            else:
                self.surface.tree.unmount(view.identifier)
                self._show_top_view()
                manager.set_visibility(Visibility.VISIBLE)
                self.surface.tree.focus_manager.request_focus(manager.choices, "return-to-followups")

    async def _control_conversation_goal(self, action):
        self._show_report(await self.session.conversation_goal_command(action))

    async def _upcoming_goal_command(self, arguments):
        if arguments != "manage":
            self._show_report(await self.session.upcoming_goal_command(arguments))
            return
        if self._inspection_open() or (self.turn is not None and not self.turn.done()):
            raise ValueError("Open the goal manager when the turn is idle. Use /goal next list for the queue now.")
        from wairu.tui.goal_queue import GoalQueue

        entries, _ = await self.session.upcoming_goals()
        if self._closing:
            return
        view = GoalQueue(self.session, entries, self._close_goal_queue)
        self._mount_view(view, view.choices)
        self.goal_queue = view

    def _close_goal_queue(self, view):
        if self.goal_queue is view:
            self.goal_queue = None
            self._unmount_view(view)

    async def _cancel_with_queue(self, turn):
        self.followup_blocked = True
        self._show_followups()
        try:
            await self.followups.update("pause", hold=False)
        finally:
            self._cancel_turn(turn)

    def _show_followups(self):
        count = len(self.followups.entries)
        state = "waiting" if self._ready_followup() else "paused"
        self.followup_status.set_text(f"{count} {state} · /queue · Alt+Q" if count else "")
        images = len(self._staged_images())
        self.image_status.set_text(f"{images} staged {'image' if images == 1 else 'images'} · /image" if images else "")
        self._layout_chat()

    def _layout_chat(self):
        self.root.set_tracks([Length.fill(), Length.cells(self._inline_lines),
                              Length.cells(int(bool(self.followup_status.text))),
                              Length.cells(int(bool(self.image_status.text))),
                              Length.cells(int(bool(self.swarm_progress.text))), Length.cells(int(bool(self.live_activity.text))),
                              Length.cells(self.slash_menu.rows),
                              Length.cells(1), Length.cells(3)])

    def _ready_followup(self):
        return None if self.followup_blocked else self.followups.ready

    @property
    def command_help_width(self):
        return self.surface.content_rect.size.width

    @property
    def has_waiting_followups(self):
        return bool(self.followups.entries) or self._queue_busy()

    @property
    def has_live_waiting_followups(self):
        return self.followups.store is None and self.has_waiting_followups

    async def _pause_followups_after_error(self):
        if self._ready_followup() is None and not self._queue_busy():
            return
        self.followup_blocked = True
        try:
            await self.followups.update("pause", hold=False)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.error(f"Could not persist the paused queue: {exc}")
        if not self.followups.entries:
            self.followup_blocked = False
        self._show_followups()

    def _queue_compaction(self, chat: _ForegroundChat, args: str) -> str | None:
        from wairu.repl.commands import parse_compaction
        from wairu.repl.compaction_commands import supports_lite_compaction

        if args.casefold() == "cancel":
            queued = chat.queued_compaction is not None
            chat.queued_compaction = None
            self._show_report("Queued compaction cancelled." if queued else "No compaction is queued.")
            return None
        if chat.cancelled:
            return "The recorded turn is being cancelled"
        if chat.finished:
            return "Compaction is already running"
        if chat.queued_compaction is not None:
            return "Compaction is already queued. Use /compact cancel to remove it."
        if not supports_lite_compaction(self.session):
            return "Compaction requires Lite or recorded Auto"
        try:
            flags = parse_compaction(args)
            if flags.commit is not None:
                raise ValueError("Commit a reviewed extract after the active turn settles.")
        except ValueError as exc:
            return str(exc)
        chat.queued_compaction = flags
        self._show_report("Compaction queued for the end of this turn.")
        return None

    def _start_foreground_chat(self, operation, *args, predict=False):
        self._cancel_prediction()
        chat = self._foreground_chat = _ForegroundChat(usage_turn_number(self.session))
        self.turn = asyncio.create_task(self._drive_foreground_chat(chat, operation, args, predict=predict))

    async def _drive_foreground_chat(self, chat, operation, args, *, predict=False):
        from wairu.repl.commands import format_compaction

        try:
            anchor = None
            capture = getattr(self.session, "compaction_anchor", None)
            if callable(capture):
                try:
                    anchor = await capture()
                except (OSError, ValueError, sqlite3.Error):
                    pass  # A failed inspection leaves the foreground turn available.
            result = await operation(*args)
            chat.finished = True
            if chat.cancelled:
                return
            if result is False:
                await self._pause_followups_after_error()
            flags, chat.queued_compaction = chat.queued_compaction, None
            if flags is None or self._closing:
                if flags is None and predict and result is True and not self._closing and not self._ready_followup():
                    self._start_prediction()
                return
            if result is False or anchor is None:
                self._append(TranscriptRole.SYSTEM, "Skipped queued compaction. No settled Lite conversation was available.")
                return
            chat.compacting = True
            try:
                result = await self.session.compact_history(**vars(flags), anchor=anchor)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self._append(TranscriptRole.SYSTEM, str(exc))
            else:
                self._append(TranscriptRole.SYSTEM, format_compaction(result, flags))
        except Exception as exc:
            self.error(str(exc))
            await self._pause_followups_after_error()
        finally:
            if self._recorded_turn is not None and self._recorded_turn.owner is asyncio.current_task():
                self._recorded_turn = None
                self._model_request = None
            self._running_tools.clear()
            self._foreground_chat = None

    def _mount_view(self, view, focus, *, covered=None):
        if covered is None and self._inspection_open():
            raise ValueError("Close the current inspection view first")
        self._cancel_prediction()
        tree = self.surface.tree
        tree.mount(self.surface, view)
        self._show_top_view()
        tree.focus_manager.request_focus(focus, "open-view")
        if covered is not None:
            covered.set_visibility(Visibility.HIDDEN)
        self.root.set_visibility(Visibility.HIDDEN)

    def _show_top_view(self):
        self.surface.set_tracks([Length.cells(0)] * (len(self.surface.children) - 1) + [Length.fill()])

    def _unmount_view(self, view):
        tree = self.surface.tree
        self.root.set_visibility(Visibility.VISIBLE)
        tree.focus_manager.request_focus(self.composer, "close-view")
        tree.unmount(view.identifier)
        self.surface.set_tracks([Length.fill(), Length.cells(0), Length.cells(0)])

    def _inspection_open(self):
        return any(view is not None for view in (self.picker, self.file_picker, self.code_search, self.lsp_results,
                                                self.skill_picker, self.evidence,
                                                self.trace_browser, self.attempt_history, self.shell_checks,
                                                self.live_shell_output,
                                                self.turn_diff_view, self.question_inbox,
                                                self.swarm_board, self.job_output, self.managed_jobs, self.session_browser,
                                                self.route_picker, self.side_chat, self.tower_batches, self.task_browser,
                                                self.settings_view, self.next_panel, self.theme_picker, self.swarm_picker, self.recovery_view,
                                                self.council_retry_view, self.rewind_view,
                                                self.swarm_launch_view, self.swarm_comparison, self.swarm_assignment, self.swarm_history,
                                                self.swarm_roster, self.council_history, self.council_desk, self.artifact_browser,
                                                self.artifact_library, self.followup_editor, self.followup_manager, self.goal_queue,
                                                self.approval_view))

    def _draft_files(self):
        from wairu.workspace_instructions import instruction_scope

        allowed = getattr(self.session, "draft_file_roots", None)
        directory = Path.cwd().resolve()
        root, _ = instruction_scope(directory)
        return DraftFiles(root, allowed() if callable(allowed) else (), directory=directory)

    def _open_file_picker(self, prefix, start, add_space, draft, cursor):
        if self._closing or self._inspection_open() or self.composer.value != draft or self.composer.cursor != cursor:
            return

        def close(picker, path):
            if self.file_picker is not picker or self.surface.tree is None:
                return
            self.file_picker = None
            self._unmount_view(picker)
            if path is not None and self.composer.value == draft and self.composer.cursor == cursor:
                self.composer.set_cursor(replace(cursor, grapheme=start), extend_selection=True)
                if not self.composer.insert(format_mention(path) + (" " if add_space else "")):
                    self.composer.set_cursor(cursor)

        try:
            source = self._draft_files()
        except (OSError, ValueError) as exc:
            self.notices.waiting(str(exc))
            return
        picker = FilePicker(source, prefix, close)
        self._mount_view(picker, picker.query)
        self.file_picker = picker

    def _replace_submitted_draft(self, draft, text):
        if self._closing or self.composer.value != draft or not self.composer.submission_pending:
            raise ValueError("The draft changed while the text was being prepared. Try again")
        self.composer.select_all()
        if not self.composer.paste(text):
            self.composer.clear_selection()
            raise ValueError("The prepared text could not be inserted")

    async def _quote_file(self, draft, args, done):
        try:
            quote = await asyncio.to_thread(self._draft_files().quote, args)
            self._replace_submitted_draft(draft, quote)
        except (OSError, ValueError) as exc:
            self.notices.waiting(str(exc))
            done(False, str(exc))
        else:
            done(True, "")
            self.notices.announce("Quote added to draft · Enter sends")

    async def _dictate_file(self, draft, done):
        progress = None
        try:
            header, _, existing = draft.lstrip(" \t").partition("\n")
            _, *args = header.split(maxsplit=1)
            prepare = getattr(self.session, "prepare_dictation", None)
            if not callable(prepare):
                raise ValueError("Dictation is unavailable in this session")
            progress = self.notices.waiting("Transcribing recording into the draft")
            arguments = f"{args[0] if args else ''}\n{existing}"
            prepared = await prepare(arguments)
            self._replace_submitted_draft(draft, prepared)
        except (OSError, ValueError) as exc:
            message = plain_output(str(exc))
            self.notices.waiting(message)
            done(False, message)
        else:
            done(True, "")
            message = "Transcript added to draft · Enter sends"
            if self.turn is None or self.turn.done():
                self.status.set_text(message)
            else:
                self.notices.announce(message, NotificationSeverity.SUCCESS)
        finally:
            self.notices.resolved(progress)

    async def _open_workspace_source(self, args):
        from wairu.tui.draft_editor import source_open_args

        try:
            path, line = source_open_args(args)
            message = await self.composer.open_source(self._draft_files(), path, line)
        except (OSError, ValueError) as exc:
            self.notices.waiting(plain_output(str(exc)))
        else:
            self.notices.announce(plain_output(message))

    async def _stage_context_preset(self, draft, args, done):
        from wairu.repl.context_presets import context_preset_command

        try:
            prepared = await context_preset_command(self.session, args)
            self._replace_submitted_draft(draft, prepared.text)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.notices.waiting(str(exc))
            done(False, str(exc))
        else:
            done(True, "")
            self.notices.announce(f"Context preset {prepared.name} added to draft · Enter sends")

    def _open_code_search(self, args=""):
        from wairu.repl.code_search import search_workspace, workspace_keyword_indexes
        from wairu.tui.code_search import CodeSearchView

        if self._closing or self._inspection_open() or self.composer.submission_pending or self.composer.editor_active:
            return
        if self.inspection is not None and not self.inspection.done():
            self.notices.waiting("Finish the current inspection before searching code")
            return
        try:
            source = self._draft_files()
            view = CodeSearchView(source, self._close_code_search,
                                  search=partial(search_workspace, self.session, verify_source=source.verify_search_hit),
                                  add_quote=self._append_code_search_quote,
                                  indexes=partial(workspace_keyword_indexes, self.session),
                                  open_source=self.composer.open_source)
            self._mount_view(view, view.query)
        except (OSError, ValueError) as exc:
            self.notices.waiting(str(exc))
        else:
            self.code_search = view
            if args:
                view.query.set_value(args)
                view.query.move_end()
                view.query.submit()

    async def _inspect_compactions(self, args):
        from wairu.repl.compaction_commands import compaction_command

        try:
            report = await compaction_command(self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            self._show_report(report)

    async def _inspect_mcp(self, args):
        from wairu.repl.mcp_commands import mcp_report

        try:
            report = await mcp_report(self.session, args)
        except (LookupError, OSError, ValueError) as exc:
            self._show_report(plain_output(str(exc)), TranscriptStatus.FAILED)
        else:
            self._show_report(plain_output(report))

    async def _inspect_lsp(self, args):
        from wairu.repl.lsp_commands import format_navigation, navigate, navigation_entries
        from wairu.tui.lsp_results import LspResults

        try:
            report = await navigate(self.session, args)
            if "error" in report:
                self._show_report(format_navigation(report), TranscriptStatus.FAILED)
                return
            entries = navigation_entries(report)
            if not entries:
                self._show_report(format_navigation(report))
                return
            if self._closing:
                return
            view = LspResults(report, entries, self._draft_files(), self._close_lsp_results,
                              open_source=self.composer.open_source)
            self._mount_view(view, view.selection)
        except (OSError, ValueError) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            self.lsp_results = view

    def _close_lsp_results(self, view, quote):
        if self._closing or self.lsp_results is not view or self.surface.tree is None or self.composer.submission_pending:
            return
        if quote is not None:
            if not self._append_draft_text(quote):
                view.status.set_text("The excerpt would exceed the draft limits")
                return
            self.notices.announce("Source excerpt added to draft · Enter sends")
        self.lsp_results = None
        self._unmount_view(view)

    def _close_code_search(self, view):
        if self._closing or self.code_search is not view or self.surface.tree is None:
            return
        if view.added:
            self.notices.announce("Search excerpt added to draft · Enter sends")
        self.code_search = None
        self._unmount_view(view)

    def _append_code_search_quote(self, view, quote):
        if self._closing or self.code_search is not view or self.composer.submission_pending:
            return False
        if not self._append_draft_text(quote):
            view.status.set_text("The excerpt would exceed the draft limits")
            return False
        return True

    def _append_draft_text(self, text):
        cursor = self.composer.cursor
        self.composer.move_document_edge(True)
        prefix = "\n\n" if self.composer.value else ""
        if not self.composer.paste(prefix + text):
            self.composer.set_cursor(cursor)
            return False
        return True

    def _open_skill_picker(self, query=""):
        from wairu.tui.skill_picker import SkillPicker

        if self._closing or self._inspection_open() or self.composer.submission_pending or self.composer.editor_active:
            return
        if self.inspection is not None and not self.inspection.done():
            self.notices.waiting("Finish the current inspection before browsing skills")
            return
        view = SkillPicker(self.session, self._close_skill_picker)
        if query:
            view.query.set_value(query)
        self._mount_view(view, view.choices)
        self.skill_picker = view

    def _close_skill_picker(self, view, choice):
        if self._closing or self.skill_picker is not view or self.surface.tree is None:
            return
        if choice is not None:
            reference, expected = choice
            draft = self.composer.value
            parts = draft.split(maxsplit=2)
            if [part.casefold() for part in parts[:2]] == ["/skills", "use"]:
                try:
                    _, _, draft = parse_skill_request(parts[2] if len(parts) == 3 else "")
                except ValueError as exc:
                    view.hint.set_text(str(exc))
                    return
            self.composer.select_all()
            if not self.composer.paste(f"/skills use --expect {expected} {reference} {draft}"):
                self.composer.clear_selection()
                view.hint.set_text("The selected skill would exceed the draft limits")
                return
            self.status.set_text(f"Skill staged · {reference} · Enter sends")
        self.skill_picker = None
        self._unmount_view(view)

    def _side_chat_source(self):
        return getattr(self.session, "session_id", None), getattr(self.session, "llmcore_session_id", None)

    def _open_side_chat(self, question=""):
        from wairu.repl.side_chat import SideConversation, validate_question
        from wairu.tui.side_chat import SideChatView

        if self._closing:
            return
        if self._inspection_open():
            raise ValueError("Close the current inspection view first")
        if question:
            question = validate_question(question)
        source = self._side_chat_source()
        hidden_source, hidden_view = self._side_chat_session or (None, None)
        if hidden_view is not None and source == hidden_source and not question:
            view = hidden_view
        else:
            view = SideChatView(SideConversation(self.session), self._close_side_chat, self._side_chat_finished)
            if hidden_view is not None:
                self._close_side_chat(hidden_view)
            self.surface.tree.mount(self.chat_page, view)
        self._cancel_prediction()
        view.set_visibility(Visibility.VISIBLE)
        self.chat_page.set_tracks([Length.cells(0), Length.fill()])
        self.surface.tree.focus_manager.request_focus(view.composer, "open-side-chat")
        self.root.set_visibility(Visibility.HIDDEN)
        self.side_chat = view
        self._side_chat_session = (source, view)
        if self.pending is not None and not self.pending.done():
            view.attention.set_text("Main chat needs approval · Esc returns to chat")
        elif self.pending_question is not None and not self.pending_question[1].done():
            view.attention.set_text("Main chat needs an answer · Esc returns to chat")
        else:
            view.attention.set_text("")
        if question:
            view.start(question)

    def _toggle_side_chat(self):
        if self.side_chat is not None:
            self._hide_side_chat()
        else:
            try:
                self._open_side_chat()
            except ValueError as exc:
                self.notices.announce(str(exc), NotificationSeverity.WARNING)

    def _hide_side_chat(self):
        if (view := self.side_chat) is None or self.surface.tree is None:
            return
        self.side_chat = None
        self.root.set_visibility(Visibility.VISIBLE)
        self.surface.tree.focus_manager.request_focus(self.composer, "hide-side-chat")
        view.set_visibility(Visibility.HIDDEN)
        self.chat_page.set_tracks([Length.fill(), Length.cells(0)])

    def _side_chat_finished(self, view):
        if (not self._closing and self.side_chat is None
                and self._side_chat_session == (self._side_chat_source(), view)):
            self.notices.announce("Side question finished · /btw opens it")

    def _close_side_chat(self, view):
        if self._side_chat_session is None or self._side_chat_session[1] is not view:
            return
        if self.side_chat is view:
            self._hide_side_chat()
        self._side_chat_session = None
        self._retire_side_chat(view)

    def conversation_rebound(self):
        if self._side_chat_session is None:
            return
        source, view = self._side_chat_session
        if source != self._side_chat_source():
            self._close_side_chat(view)

    def _retire_side_chat(self, view):
        view.cancel()
        if view.tree is not None:
            view.tree.unmount(view.identifier)
            self.chat_page.set_tracks([Length.fill()])
        cleanup = asyncio.create_task(view.shutdown())
        self.member_actions.add(cleanup)
        cleanup.add_done_callback(self.member_actions.discard)

    def _open_route_picker(self, provider_only=False, worker=False, start_add=False, *, provider=None, route_group=None,
                           effort_model=None, model_query=None, vision_required=False, draft=None, key_menu=False):
        from wairu.tui.route_picker import RoutePicker

        if not (worker or key_menu) and (pool := getattr(self.session, "recorded_pool_name", None)):
            self.system(f"Guarded model pool · {pool}")
            return
        if self._inspection_open():
            self.error("Close the current inspection view first")
            return
        try:
            picker = RoutePicker(
                self.session, self._close_route_picker, provider_only=provider_only, worker=worker, start_add=start_add,
                provider=provider, route_group=route_group, effort_model=effort_model, model_query=model_query,
                vision_required=vision_required, draft=draft, key_menu=key_menu,
            )
            self._mount_view(picker.root, picker.search if start_add else picker.list)
        except ValueError as exc:
            self.error(str(exc))
        else:
            self.route_picker = picker

    def _open_model_shortcut(self):
        if self._closing or self._inspection_open():
            return
        if (self._queue_busy() or self.composer.submission_pending or self.composer.editor_active
                or (self.turn is not None and not self.turn.done())
                or (self.inspection is not None and not self.inspection.done())):
            self.notices.waiting("Wait for the current action before changing models")
            return
        draft = self.composer.value.strip()
        self._open_route_picker(draft=draft if draft and not draft.startswith("/") else None,
                                vision_required=bool(self._staged_images()))

    def _close_route_picker(self, route):
        picker = self.route_picker
        if picker is None or self.surface.tree is None:
            return
        self.route_picker = None
        self._unmount_view(picker.root)
        if route:
            from wairu.repl.route_picker import worker_route_text

            selected = worker_route_text(self.session) if picker.worker else f"Route selected · {route}"
            self._append(TranscriptRole.SYSTEM, selected)
        if self.composer.value.strip() and not self.composer.value.lstrip().startswith("/"):
            hint = "Enter opens model picker" if getattr(self.session, "needs_model_selection", False) is True else "Enter sends"
            self.status.set_text(f"Draft kept · {hint}")
        cleanup = asyncio.create_task(picker.shutdown())
        self.member_actions.add(cleanup)
        cleanup.add_done_callback(self.member_actions.discard)

    async def _open_session_browser(self, query):
        from wairu.host.conversation_history import ConversationHistory
        from wairu.sessions.session_history import session_search_args
        from wairu.tui.session_browser import SessionBrowser, _PAGE_SIZE

        history = ConversationHistory(Path.cwd(), journal=default_journal())
        try:
            query, by_turn, pending_only = session_search_args(query)
            page = await history.browse(
                query=query, limit=_PAGE_SIZE, by_turn=by_turn,
                pending_only=pending_only,
            )
            if self.turn is not None and not self.turn.done():
                raise ValueError("Turn in progress")
            browser = SessionBrowser(history, page, query, self._close_session_browser,
                                     self._select_session, by_turn=by_turn, pending_only=pending_only)
            self._mount_view(browser, browser.list if browser.rows or pending_only else browser.search)
            self.session_browser = browser
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.error(str(exc))

    def _close_session_browser(self):
        asyncio.get_running_loop().call_soon(self._unmount_session_browser)

    def _unmount_session_browser(self):
        if self.session_browser is not None and self.surface.tree is not None:
            view, self.session_browser = self.session_browser, None
            self._unmount_view(view)

    def _select_session(self, selection):
        if self.session_browser is not None and not self._closing:
            self.session.select_conversation(selection)
            self.app.stop(reason="open recorded session")

    async def _open_rewind(self, name):
        from wairu.repl.rewind import ConversationRewind
        from wairu.tui.session_browser import RewindBrowser

        try:
            rewind = ConversationRewind(self.session, name)
            page = await rewind.page()
            if not self._closing:
                view = RewindBrowser(rewind, page, self._close_rewind, self._open_rewound_session)
                self._mount_view(view, view.list)
                self.rewind_view = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.error(str(exc))

    def _close_rewind(self, view):
        if self.rewind_view is view and self.surface.tree is not None:
            self.rewind_view = None
            self._unmount_view(view)

    def _open_rewound_session(self):
        if not self._closing:
            self.app.stop(reason="rewind conversation")

    async def _theme_command(self, arguments):
        try:
            text = await self.theme.command(arguments, self._open_theme_picker)
        except (OSError, ValueError, LifecycleError) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            if text:
                self._show_report(text)

    def _open_next_panel(self, name):
        tree = self.surface.tree
        if (self._closing or self.stage is None or tree is None or tree.focused_widget is not self.composer
                or self.composer.editor_active or self.composer.submission_pending or self._inspection_open()):
            return
        self._hide_slash_menu()
        if name == "commands":
            from wairu.tui.views.commands import CommandBrowser

            registry = getattr(getattr(self.session, "_command_handler", None), "registry", None)
            editable = not (self._staged_images() or self.composer.has_selection or self._held_slash_command)
            view = CommandBrowser(registry, self._close_next_panel, self._clipboard_draft(), editable)
            self._mount_view(view, view.query)
        else:
            from wairu.tui.views.activity import QUEUE_PAGE, ActivityDashboard

            view = ActivityDashboard(self.session, self._statistics_rows, self._close_next_panel,
                                     initial={"status": 2, "queue": QUEUE_PAGE}.get(name, 0))
            self._mount_view(view, view.choices)
        self.next_panel = view

    def _close_next_panel(self, view, name):
        if self._closing or self.surface.tree is None or self.next_panel is not view:
            return
        if name is not None:
            registry = getattr(getattr(self.session, "_command_handler", None), "registry", None)
            if (not view.can_stage or self._clipboard_draft() != view.draft or self._staged_images()
                    or self.composer.editor_active or self._held_slash_command):
                view.hint.set_text("Draft protected · Esc back")
                return
            if (registry is None or name not in view.specs or registry.resolve(name) is not view.specs[name]
                    or view.specs[name].name != name):
                view.hint.set_text("Commands changed · Esc and reopen")
                return
            text = "/" + name + " "
            if view.draft[0]:
                self.composer.set_cursor(replace(self.composer.cursor, grapheme=0))
                self.composer.move_document_edge(True, extend_selection=True)
            if not self.composer.insert(text):
                self.composer.set_cursor(view.draft[1])
                view.hint.set_text("Command did not fit · Esc back")
                return
        self.next_panel = None
        self._unmount_view(view)
        if name is not None:
            self.notices.announce("Command staged · review before Enter")

    def _open_theme_picker(self):
        from wairu.tui.theme_view import ThemePicker

        view = ThemePicker(self.theme, self._close_theme_picker)
        self._mount_view(view, view.choices)
        self.theme_picker = view

    def _close_theme_picker(self, view, text):
        if self.theme_picker is view and self.surface.tree is not None:
            self.theme_picker = None
            self._unmount_view(view)
            if text:
                self._show_report(text)

    async def _open_settings(self, args):
        from wairu.repl.settings import inspect_settings
        from wairu.tui.settings_view import SettingsView

        try:
            inspection, key = await inspect_settings(self.session, args)
            if not self._closing:
                view = SettingsView(inspection, key)
                self._mount_view(view, view.detail if key else view.selection)
                self.settings_view = view
        except ValueError as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)

    def _close_settings(self):
        if self.settings_view is not None and self.surface.tree is not None:
            view, self.settings_view = self.settings_view, None
            self._unmount_view(view)

    async def _open_swarm_picker(self, args):
        from wairu.repl.swarm_picker import inspect_swarm_choices
        from wairu.tui.swarm_picker import SwarmPicker

        try:
            choices, options = await asyncio.to_thread(inspect_swarm_choices, self.session, args)
            if not self._closing:
                view = SwarmPicker(choices, options, self._enable_swarm_choice)
                self._mount_view(view, view.selection)
                self.swarm_picker = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(plain_output(str(exc)), TranscriptStatus.FAILED)

    def _enable_swarm_choice(self, view, args):
        if self._closing or self.swarm_picker is not view:
            return
        if self._queue_busy() or (self.turn is not None and not self.turn.done()):
            view.hint.set_text("Finish the current turn before enabling workers")
            return
        self._close_swarm_picker()
        self.turn = asyncio.create_task(self._process(f"/swarm {args}"))

    def _close_swarm_picker(self):
        if self.swarm_picker is not None and self.surface.tree is not None:
            view, self.swarm_picker = self.swarm_picker, None
            self._unmount_view(view)

    def _job_access(self):
        if not (session := getattr(self.session, "session_id", None)):
            raise ValueError("No open Wairu conversation")
        return LocalJobAccess(ProcessJobs(default_journal(), Path.cwd(), session))

    def _open_task_shortcut(self):
        if self._closing or self._inspection_open() or self.composer.submission_pending or self.composer.editor_active:
            return
        if self.inspection is None or self.inspection.done():
            self.inspection = asyncio.create_task(self._open_tasks())

    async def _open_tasks(self, *, reviews=False, before=None, swarms_only=False, launch=None):
        from wairu.sessions.tasks import ConversationTasks
        from wairu.tui.task_browser import TaskBrowser

        try:
            store = ConversationTasks.for_session(self.session)
            rows = [] if reviews or launch is not None else await asyncio.to_thread(store.rows, swarms_only=swarms_only)
            history = await asyncio.to_thread(store.jobs.review_history, before) if reviews else None
            if not self._closing:
                browser = TaskBrowser(store, rows, self._close_tasks, self._tasks_council, self._review_swarm_comparison,
                                      review_edit=self._tasks_edit_council, review_page=history, review_before=before,
                                      review_result=self._tasks_result_council, review_batch=self._tasks_batch_council,
                                      review_checked_result=self._tasks_checked_draft_council,
                                      launch_swarm=self._launch_from_tasks if swarms_only else None,
                                      draft_findings=self._stage_task_findings, draft_assignment=self._stage_swarm_assignment,
                                      focused_launch=launch is not None)
                self._mount_view(browser, browser.selection)
                self.task_browser = browser
                if launch is not None:
                    browser.follow_launch(launch.batch, launch.job)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)

    def _close_tasks(self, browser):
        asyncio.get_running_loop().call_soon(self._finish_tasks, browser)

    def _finish_tasks(self, browser):
        if self.task_browser is browser and self.surface.tree is not None:
            self.task_browser = None
            self._unmount_view(browser)

    def _stage_task_findings(self, browser, view):
        if self._closing or self.task_browser is not browser or self.surface.tree is None:
            return
        if browser.comparison is view:
            pages = tuple(report.page for report in view.reports)
            hint = view.hint
        elif browser.result_page is view and browser.comparison is None and browser.worker_diff is None:
            pages, hint = (view,), browser.hint
        else:
            return
        if self._add_swarm_findings(pages, hint):
            self._finish_tasks(browser)
            self.notices.announce("Swarm findings added to draft · Enter sends")

    def _add_swarm_findings(self, pages, hint):
        if any(page.state != "completed" for page in pages):
            return False
        try:
            excerpts = tuple(page.quote() for page in pages)
        except ValueError as exc:
            hint.set_text(str(exc))
            return False
        return self._add_swarm_evidence(
            excerpts, hint,
            "Review the saved swarm findings below and report what action the evidence supports.",
        )

    def _add_swarm_evidence(self, excerpts, hint, instruction):
        draft = self.composer.value
        if self.composer.submission_pending or self.composer.editor_active or draft.lstrip().startswith("/"):
            hint.set_text("Return to a chat draft before adding excerpts.")
            return False
        quotes = [quote for quote in excerpts if quote not in draft]
        if not quotes:
            hint.set_text("These pages are already in the draft · Esc back")
            return False
        if not draft.strip():
            quotes.insert(0, instruction)
        if not self._append_draft_text("\n\n".join(quotes)):
            hint.set_text("The excerpts would exceed the draft limits.")
            return False
        return True

    def _tasks_council(self, browser, batch, ordinal, digest, budget):
        if self.task_browser is not browser:
            return
        if (self.turn is not None and not self.turn.done()
                and (refs := browser.result_targets.get(f"{batch}/{ordinal}"))):
            self._open_swarm_council(refs[-1:], browser.hint, partial(self._finish_tasks, browser))
        elif self._can_open_swarm_council(browser.hint):
            self.turn = asyncio.create_task(self._open_picker(
                read_args=batch, findings={ordinal: digest}, finding_budget=budget, from_tasks=browser,
            ))

    def _tasks_edit_council(self, browser, view):
        if self.task_browser is browser and browser.worker_diff is view and self._can_open_swarm_council(view.hint):
            self.turn = asyncio.create_task(self._open_picker(
                read_args=view.report["batch_id"], from_tasks=browser, from_edit=view,
            ))

    def _tasks_result_council(self, browser, result):
        if (self.task_browser is browser and browser.result_page is result and browser.worker_diff is None
                and browser.comparison is None):
            self._open_swarm_council(
                (result.ref,), browser.hint, partial(self._finish_tasks, browser),
                read_args=result.ref.batch, from_tasks=browser, from_result=result,
            )

    def _tasks_checked_draft_council(self, browser, result):
        from wairu.repl.council_draft import checked_review_arguments

        if (self.task_browser is browser and browser.result_page is result and browser.worker_diff is None
                and browser.comparison is None):
            self._open_swarm_council(
                (result.ref,), browser.hint, partial(self._finish_tasks, browser),
                read_args=result.ref.batch, from_tasks=browser, from_result=result,
                draft_args=checked_review_arguments(result.ref),
            )

    def _roster_result_is_open(self, roster, result):
        return (self.swarm_roster is roster and roster.result_view is not None and roster.result_view.page is result
                and roster.diff_view is None and roster.comparison_view is None and roster.tree_view is None)

    def _follow_roster_result(self, store, roster, result):
        if (not self._closing and self._roster_result_is_open(roster, result) and self.swarm_launch_view is None
                and (self.inspection is None or self.inspection.done())):
            self.inspection = asyncio.create_task(self._open_roster_follow_up(store, roster, result))

    def _follow_verifier_failure(self, roster, result):
        if (not self._closing and self._roster_result_is_open(roster, result) and self.swarm_launch_view is None
                and (self.inspection is None or self.inspection.done())):
            self.inspection = asyncio.create_task(self._open_verifier_follow_up(roster, result))

    async def _open_verifier_follow_up(self, roster, result):
        from wairu.repl.swarm_launch import OperatorSwarmLaunch
        from wairu.sessions.swarm_follow_up import writer_failure_choices

        try:
            reviewer, choices = await asyncio.to_thread(writer_failure_choices, roster.journal, roster.workspace, result.ref)
            if not choices:
                raise ValueError("No failed checks for this writer's current commit")
            if (not self._closing and self._roster_result_is_open(roster, result)
                    and roster.surface.visibility is Visibility.VISIBLE):
                launch = OperatorSwarmLaunch.for_session(self.session, "")
                self._open_swarm_launch(launch, from_roster=roster, reviewer=reviewer, failed_checks=choices)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if not self._closing and self._roster_result_is_open(roster, result):
                roster.result_view.show_hint(plain_output(str(exc)))

    async def _hold_background_swarm_dispatch(self, store, batch, generation, *, pause):
        from wairu.sessions.swarm_control import set_dispatch_hold

        def change():
            if not store.owns_background_swarm(batch):
                raise ValueError("This background swarm is no longer owned by this conversation")
            return set_dispatch_hold(store.journal, store.workspace, batch, generation, pause=pause)

        return await asyncio.to_thread(change)

    async def _open_roster_follow_up(self, store, roster, result):
        from wairu.repl.swarm_launch import OperatorSwarmLaunch

        try:
            reviewer = await asyncio.to_thread(store.reviewer_at, result.ref)
            if (not self._closing and self._roster_result_is_open(roster, result)
                    and roster.surface.visibility is Visibility.VISIBLE):
                launch = OperatorSwarmLaunch.for_session(self.session, "")
                self._open_swarm_launch(launch, from_roster=roster, reviewer=reviewer)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if not self._closing and self._roster_result_is_open(roster, result):
                roster.result_view.hint.set_text(plain_output(str(exc)))

    def _review_roster_result(self, roster, result):
        if self._roster_result_is_open(roster, result):
            self._open_swarm_council(
                (result.ref,), roster.result_view.hint, partial(self._leave_roster_for_chat, roster),
                read_args=result.ref.batch, from_roster=roster, from_result=result,
            )

    def _review_roster_checked_draft(self, roster, result):
        from wairu.repl.council_draft import checked_review_arguments

        if self._roster_result_is_open(roster, result):
            self._open_swarm_council(
                (result.ref,), roster.result_view.hint, partial(self._leave_roster_for_chat, roster),
                read_args=result.ref.batch, from_roster=roster, from_result=result,
                draft_args=checked_review_arguments(result.ref),
            )

    def _roster_can_stage_council(self, roster):
        return (self.swarm_roster is roster and roster.result_view is None and roster.tree_view is None
                and roster.diff_view is None and roster.usage_panel is None)

    def _review_roster_findings(self, roster, refs):
        if self._roster_can_stage_council(roster):
            self._open_swarm_council(
                refs, roster.status, partial(self._leave_roster_for_chat, roster),
                read_args=roster.batch, from_roster=roster, from_batch=refs,
            )

    def _tasks_batch_council(self, browser, refs):
        if self.task_browser is browser:
            self._open_swarm_council(
                refs, browser.hint, partial(self._finish_tasks, browser),
                read_args=browser.batch, from_tasks=browser, from_batch=refs,
            )

    def _open_swarm_council(self, refs, hint, leave, **options):
        if self._closing or not refs:
            return
        if self.turn is None or self.turn.done():
            if self._can_open_swarm_council(hint):
                opening = asyncio.create_task(self._open_picker(**options))
                if options.get("from_swarm_search") is not None:
                    self.inspection = opening
                else:
                    self.turn = opening
            return
        if (self.pending is not None or self.pending_question is not None or self._queue_busy()):
            hint.set_text("Finish the pending decision before staging a council.")
            return
        if (self.composer.value or self.composer.submission_pending or self.composer.editor_active
                or self._staged_images()):
            hint.set_text("Save or clear the chat draft before staging a council.")
            return
        from wairu.repl.council_draft import swarm_council_draft

        draft_args = options.get("draft_args")
        command = f"/council ask {draft_args}" if draft_args else swarm_council_draft(refs)
        self.composer.set_text(command)
        if self.composer.value != command:
            self.composer.set_text("")
            hint.set_text("The selected findings exceed the draft limit. Select fewer workers.")
            return
        leave()
        self.notices.announce("Council draft staged · Send it after the current turn")

    def _can_open_swarm_council(self, hint):
        if self._closing:
            return False
        if ((self.turn is not None and not self.turn.done()) or (self.pending is not None and not self.pending.done())
                or (self.pending_question is not None and not self.pending_question[1].done()) or self._queue_busy()):
            hint.set_text("Wait for the current turn before opening a council.")
            return False
        if getattr(self.session, "_llmcore", None) is None:
            hint.set_text("Choose a model in chat before opening a council.")
            return False
        return True

    def _comparison_is_open(self, view, browser, roster=None):
        if browser is not None:
            return self.task_browser is browser and browser.comparison is view
        if roster is not None:
            return self.swarm_roster is roster and roster.comparison_view is view
        return self.swarm_comparison is view

    def _review_swarm_comparison(self, view, *, browser=None, roster=None):
        if self._comparison_is_open(view, browser, roster):
            refs = tuple(report.page.ref for report in view.reports)
            leave = (partial(self._leave_roster_for_chat, roster) if roster is not None else
                     partial(self._finish_tasks, browser) if browser is not None else
                     partial(self._close_swarm_comparison, view))
            self._open_swarm_council(refs, view.hint, leave, read_args=refs[0].batch, from_tasks=browser,
                                     from_comparison=view, from_roster=roster)

    async def _open_job_output(self, access, args):
        from wairu.tui.job_output import open_job_output

        view = await open_job_output(access, args, self._close_job_output)
        self._mount_view(view, view.body)
        self.job_output = view

    async def _start_operator_shell(self, shell, done):
        try:
            if not shell.strip() and not callable(getattr(self.app, "suspend_for", None)):
                raise ValueError("Terminal takeover requires AVUI terminal handoff. Use /shell COMMAND.")
            access = self._job_access()
            job = await access.start_shell(shell, self.session._config)
        except (ValueError, OSError, sqlite3.Error) as exc:
            done(False, str(exc))
            return
        job_id = job["job_id"]
        done(True, "")
        try:
            if job.get("terminal") == "pty":
                self._append(TranscriptRole.SYSTEM, f"Interactive shell {job_id} · /jobs attach {job_id}")
                await self._attach_job(access.store, [job_id])
            else:
                self._append(TranscriptRole.SYSTEM, f"Started shell job {job_id} · /jobs follow {job_id}")
                await self._open_job_output(access, [job_id])
        except (LifecycleError, OSError, ValueError, sqlite3.Error) as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)

    async def _job_command(self, args):
        try:
            if args == ["managed"]:
                await self._open_managed_jobs()
                return
            access = self._job_access()
            if args[:1] == ["follow"]:
                await self._open_job_output(access, args[1:])
            elif args[:1] == ["attach"]:
                await self._attach_job(access.store, args[1:])
            else:
                self._append(TranscriptRole.SYSTEM, await run_job_command(access, args))
        except (LifecycleError, OSError, ValueError, sqlite3.Error) as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)

    async def _open_managed_jobs(self):
        from wairu.host.managed_job_access import ManagedJobAccess
        from wairu.tui.managed_jobs_view import ManagedJobsView

        access = ManagedJobAccess.for_session(self.session)
        view = ManagedJobsView(access, await access.list(), self._close_managed_jobs)
        self._mount_view(view, view.list)
        self.managed_jobs = view

    def _close_managed_jobs(self):
        if self.managed_jobs is not None and self.surface.tree is not None:
            view, self.managed_jobs = self.managed_jobs, None
            self._unmount_view(view)

    async def _attach_job(self, jobs, args):
        if len(args) not in (1, 2):
            raise ValueError("Use /jobs attach ID [OFFSET]")
        if self._inspection_open():
            raise ValueError("Close the current view before attaching to a terminal")
        suspend = getattr(self.app, "suspend_for", None)
        if not callable(suspend) or os.name != "posix":
            raise ValueError("Terminal takeover requires AVUI terminal handoff on POSIX. Use wairu jobs attach.")
        from wairu.sessions.job_terminal import attach_terminal, terminal_job

        job_id = args[0]
        offset = int(args[1]) if len(args) == 2 else 0
        await asyncio.to_thread(terminal_job, jobs, job_id)
        await asyncio.to_thread(jobs.read, job_id, "stdout", offset, 1)
        outcome = await suspend(lambda: attach_terminal(jobs, job_id, offset))
        label = "Terminal ended" if outcome == "settled" else "Terminal detached"
        self._append(TranscriptRole.SYSTEM, f"{label} · Returned to chat")

    def _close_job_output(self):
        if self.job_output is not None and self.surface.tree is not None:
            self._unmount_view(self.job_output)
            self.job_output = None

    async def _follow_jobs(self):
        try:
            access = self._job_access()
        except ValueError:
            return
        jobs = JobNotices()
        reviews = JobNotices(reviewers=True)

        while True:
            for notices, display in ((jobs, self.notices.job_completed), (reviews, self.notices.review_completed)):
                try:
                    await notices.poll(access, display)
                except (OSError, ValueError, sqlite3.Error):
                    pass
            await asyncio.sleep(0.4)

    async def _follow_activity(self):
        cursor = None
        while True:
            self._show_live_activity()
            if self.stage is not None and self.stage.mounted:
                self.stage.refresh_context()
                if self.swarm_roster is not None and self.swarm_roster.progress_grid is not None:
                    self.swarm_roster.progress_grid.follow_cursor()
            swarm = self._active_swarm() if self.swarm_roster is None else None
            refresh = getattr(swarm, "active_progress", None)
            try:
                cursor, text = await refresh(cursor) if callable(refresh) else (None, "")
                if text is not None:
                    label = f"{text} · F2 workers" if text else ""
                    if label != self.swarm_progress.text:
                        self.swarm_progress.set_text(label)
                        self._layout_chat()
            except (OSError, ValueError, sqlite3.Error):
                pass
            await asyncio.sleep(0.25)

    def _background_enabled(self):
        return getattr(self.session, "accepts_background_replies", False) is True

    def _slash_prefix(self, draft):
        if self.composer.has_selection or not draft.lstrip().startswith("/") or "\n" in draft or "\r" in draft:
            return None
        cursor = len("".join(graphemes(draft)[:self.composer.cursor.grapheme]))
        return slash_completion_prefix(draft, cursor)

    def _hold_busy_slash_command(self, draft):
        """Keep a slash draft from a busy turn and cue the operator without dispatching."""
        owner = self.turn
        if owner is None or owner.done():
            return
        if self._held_slash_command is None:
            self._held_slash_status = self.status.text
        self._held_slash_command = (draft, owner)
        self.status.set_text("Command kept · Wait for the turn to finish")
        self.notices.waiting("Command kept · Wait for the turn to finish")

    def _discard_held_slash_command(self):
        if self._held_slash_command is None:
            return
        self._held_slash_command = None
        if self.status.text in {"Command kept · Wait for the turn to finish", "Command kept · Enter runs it"}:
            self.status.set_text(self._held_slash_status)
        if self.live_activity.text == "Command kept · Enter runs it":
            self.live_activity.set_text("")
            self._layout_chat()

    def _held_slash_ready(self):
        held = self._held_slash_command
        return (not self._closing and held is not None and held[1].done()
                and self.turn is held[1] and self.composer.value == held[0])

    def _composer_changed(self, _change):
        if self._held_slash_command is not None and self.composer.value != self._held_slash_command[0]:
            self._discard_held_slash_command()
        if self.composer.value or self._prediction_hint is not None:
            self._cancel_prediction()
        tree = self.composer.tree
        if tree is None or tree.focused_widget is not self.composer:
            return
        # The buffer notifies before AVUI moves the caret after an edit.
        asyncio.get_running_loop().call_soon(self._show_slash_menu)

    def _show_slash_menu(self, *, reopen=False):
        tree = self.composer.tree
        if tree is None or tree.focused_widget is not self.composer or self.composer.editor_active:
            return
        rows = self.slash_menu.rows
        handler = getattr(self.session, "_command_handler", None)
        prefix = self._slash_prefix(self.composer.value)
        choices = handler.registry.complete(prefix) if handler is not None and prefix is not None else []
        self.slash_menu.update(prefix, choices, reopen=reopen)
        if rows != self.slash_menu.rows:
            self._layout_chat()

    def _hide_slash_menu(self, *, dismiss=False):
        was_open = bool(self.slash_menu.rows)
        self.slash_menu.hide(dismiss=dismiss)
        if was_open:
            self._layout_chat()

    def _slash_key(self, key):
        if self.surface.tree.focused_widget is not self.composer or self.composer.editor_active:
            return False
        if key in {"Esc", "Escape"} and self.slash_menu.rows:
            self._hide_slash_menu(dismiss=True)
            return True
        if key not in {"Tab", "Enter", "Up", "Down", "PageUp", "PageDown"}:
            if key in {"Left", "Right", "Home", "End", "Ctrl+Left", "Ctrl+Right", "Ctrl+A", "Ctrl+E"}:
                if self.composer.value.lstrip().startswith("/"):
                    asyncio.get_running_loop().call_soon(self._show_slash_menu)
            return False
        draft = self.composer.value
        prefix = self._slash_prefix(draft)
        if prefix is None:
            return False
        if key == "Tab":
            self._show_slash_menu(reopen=True)
        if not self.slash_menu.rows or self.slash_menu.draft != prefix:
            return False
        if key in {"Up", "Down", "PageUp", "PageDown"}:
            self.slash_menu.move(key)
            return True
        if key == "Enter" and not self.slash_menu.selected:
            return False
        text = self.slash_menu.completion()
        if prefix != draft:
            text = text.rstrip(" ")
        if text == prefix or len(text) < len(prefix):
            if key == "Enter":
                self._hide_slash_menu(dismiss=True)
                return True
            return False
        cursor = self.composer.cursor
        self.composer.set_cursor(replace(cursor, grapheme=0), extend_selection=True)
        if not self.composer.insert(text):
            self.composer.set_cursor(cursor)
        return True

    def _start_prediction(self):
        if self._prediction_task is not None and not self._prediction_task.done():
            return
        if request := self.prediction.capture():
            self._prediction_task = asyncio.create_task(self._offer_prediction(request))

    def _prediction_current(self, request):
        tree = self.composer.tree
        return (not self._closing and not self.composer.value and not self.composer.submission_pending
                and not self._staged_images()
                and not self.composer.editor_active
                and tree is not None and tree.focused_widget is self.composer
                and self.root.visibility is Visibility.VISIBLE and not self._inspection_open()
                and not self.pending and not self.pending_question and not self.tower_runs
                and (self.turn is None or self.turn.done()) and (self.inspection is None or self.inspection.done())
                and self.prediction.current(request))

    async def _offer_prediction(self, request):
        try:
            await asyncio.sleep(DEBOUNCE_SECONDS)
            if self._prediction_current(request) and (text := await self.prediction.ask(request)):
                if self._prediction_current(request) and not asyncio.current_task().cancelling():
                    previous = self.status.text
                    hint = f"Tab inserts · Esc dismisses · {text}"
                    expires = asyncio.get_running_loop().time() + VISIBLE_SECONDS
                    self._prediction_hint = (request, text, hint, previous, expires)
                    self.status.set_text(hint)
                    await asyncio.sleep(VISIBLE_SECONDS)
        finally:
            self._hide_prediction()

    def _hide_prediction(self):
        if self._prediction_hint is not None:
            _, _, hint, previous, _ = self._prediction_hint
            self._prediction_hint = None
            if self.status.text == hint:
                self.status.set_text(previous)

    def _cancel_prediction(self):
        task = self._prediction_task
        if task is not None and not task.done() and not task.cancelling():
            task.cancel()
        self._hide_prediction()

    def _terminal_shortcut(self, context):
        if self.recipe_review.is_open:
            return
        if context.event.type == "input.paste":
            self._terminal_file_paste(context)
            return
        key = context.event.payload.get("key")
        if key == "Alt+Z" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if (not context.event.payload.get("repeat") and not self._inspection_open() and not self._queue_busy()
                    and not self.pending and not self.pending_question and not self.composer.editor_active
                    and not self.composer.submission_pending and not self._held_slash_command
                    and self.composer.value.strip() and not self.composer.value.lstrip().startswith(("/", "!"))):
                self._cancel_prediction()
                self.composer.move_document_edge(False)
                self.composer.insert(DRAFT_PARK_PREFIX)
                self.notices.announce("Enter saves this draft · edit the name or keep -")
            return
        if key in ("Alt+K", "Alt+U") and self.stage is not None and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._open_next_panel, "commands" if key == "Alt+K" else "usage")
            return
        if key == "Alt+V" and self.stage is not None and self.theme_picker is None and self.theme.available:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                self.theme.cycle()
            return
        if self._prediction_hint is not None and key in ("Tab", "Esc", "Escape"):
            request, text, hint, _, expires = self._prediction_hint
            offered = (asyncio.get_running_loop().time() < expires
                       and self.status.text == hint and self._prediction_current(request))
            self._cancel_prediction()
            if offered:
                if key == "Tab":
                    self.composer.insert(text)
                context.mark_handled()
                context.prevent_default()
                context.stop_propagation()
                return
        elif key in ("Tab", "Esc", "Escape"):
            self._cancel_prediction()
        if key in ("Esc", "Escape") and self.picker is not None:
            self._close_picker(None)
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            return
        if key in ("Esc", "Escape") and (view := self.recovery_view or self.council_retry_view or self.rewind_view) is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            asyncio.get_running_loop().call_soon(view.back)
            return
        if key in ("Esc", "Escape") and self.settings_view is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            asyncio.get_running_loop().call_soon(self._close_settings)
            return
        if key in ("Esc", "Escape") and self.swarm_picker is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            asyncio.get_running_loop().call_soon(self._close_swarm_picker)
            return
        if key in ("Esc", "Escape") and self.followup_editor is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not self._queue_busy():
                asyncio.get_running_loop().call_soon(self._close_followup_editor, self.followup_editor)
            return
        if key == "Alt+B" and (self.side_chat is not None or (
            self.surface.tree.focused_widget is self.composer and not self.composer.submission_pending
            and not self.composer.editor_active and not self._inspection_open()
        )):
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._toggle_side_chat)
            return
        if key in ("Esc", "Escape") and self.side_chat is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            asyncio.get_running_loop().call_soon(self._hide_side_chat)
            return
        if self.side_chat is not None:
            return
        if key == "Alt+Q" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not (context.event.payload.get("repeat") or self.composer.submission_pending or self.composer.editor_active):
                self._start_queue_action(self._open_followup_manager, self._interrupt_result)
            return
        if key == "F2":
            if self.code_search is not None and self.code_search.indexes is not None:
                context.mark_handled()
                context.prevent_default()
                context.stop_propagation()
                if not context.event.payload.get("repeat"):
                    asyncio.get_running_loop().call_soon(self.code_search.choose_index)
                return
            roster = self.swarm_roster
            scope = self._active_swarm_scope() if self.surface.tree.focused_widget is self.composer else None
            if roster is not None or scope is not None:
                context.mark_handled()
                context.prevent_default()
                context.stop_propagation()
                if not context.event.payload.get("repeat"):
                    if roster is not None:
                        asyncio.get_running_loop().call_soon(self._close_swarm_roster, roster)
                    elif not self._inspection_open() and (self.inspection is None or self.inspection.done()):
                        self.inspection = asyncio.create_task(self._open_swarm_roster(scope=scope))
                return
        if key == "Ctrl+F" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._open_code_search)
            return
        if key == "F9" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._open_skill_picker)
            return
        if key == "F7" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._open_task_shortcut)
            return
        if key == "F6" and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                asyncio.get_running_loop().call_soon(self._open_model_shortcut)
            return
        if key in {"F3", "F4", "F5"} and self.surface.tree.focused_widget is self.composer:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if not context.event.payload.get("repeat"):
                if key == "F5":
                    self._open_council_history_from_draft()
                elif key == "F3":
                    self._open_council_from_draft()
                else:
                    self._open_recent_council_draft()
            return
        if key == "Ctrl+V" and self.surface.tree.focused_widget is self.composer and (helpers := clipboard_helpers()):
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            if context.event.payload.get("repeat"):
                return
            if self._queue_busy() or self.composer.submission_pending or self.composer.editor_active:
                self.notices.waiting("Wait for the current composer action before pasting")
            else:
                self._start_queue_action(self._paste_desktop_clipboard, lambda *_: None, helpers, self._clipboard_draft())
            return
        if key == "Tab" and self.surface.tree.focused_widget is self.composer:
            if not self._inspection_open() and (match := mention_at_cursor(self.composer)) is not None:
                context.mark_handled()
                context.prevent_default()
                context.stop_propagation()
                asyncio.get_running_loop().call_soon(
                    self._open_file_picker, *match, self.composer.value, self.composer.cursor,
                )
                return
        if self._slash_key(key):
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            return
        if key in ("Esc", "Escape") and self._stream_report is not None and self.root.visibility is Visibility.VISIBLE:
            self._close_stream_report()
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            return
        self._question_shortcut(context)

    def _terminal_file_paste(self, context):
        if self.surface.tree.focused_widget is not self.composer or self.composer.value.lstrip().startswith("/"):
            return
        payload = context.event.payload
        text = payload.get("text")
        size = payload.get("size", 0)
        if (not isinstance(text, str) or payload.get("truncated") or text.lstrip()[:5].casefold() != "file:"
                or (isinstance(size, int) and size > DEFAULT_COMPOSER_PASTE_BYTES)
                or len(text.encode("utf-8")) > DEFAULT_COMPOSER_PASTE_BYTES):
            return
        try:
            selection = clipboard_file_list(text)
        except ValueError as exc:
            problem = str(exc)
        else:
            if selection is None:
                return
            problem = None
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if problem is not None:
            self.notices.waiting(problem)
        elif self._queue_busy() or self.composer.submission_pending or self.composer.editor_active:
            self.notices.waiting("Wait for the current composer action before pasting files")
        else:
            self._start_queue_action(self._stage_file_selection, lambda *_: None, selection.paths,
                                     self._clipboard_draft())

    def _question_shortcut(self, context):
        if context.event.payload.get("key") in ("Esc", "Escape") and self.route_picker is not None:
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            self.route_picker.cancel()
            return
        if context.event.payload.get("key") != "F8" or not self._background_enabled():
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if context.event.payload.get("repeat") is not True:
            asyncio.get_running_loop().call_soon(self._toggle_questions)

    def _toggle_questions(self):
        if self.question_inbox:
            self.question_inbox.request_close()
        elif problem := self._open_questions():
            self.status.set_text(problem)

    def _open_questions(self):
        from wairu.tui.background_inbox import BackgroundInbox

        if not self._background_enabled():
            return "Enable background questions in the recorded turn profile"
        if self._inspection_open() or (self.inspection is not None and not self.inspection.done()):
            return "Close the current inspection view first"
        if self.pending is not None or self.pending_question is not None:
            return "Finish the current approval or question before opening other questions"
        inbox = BackgroundInbox(self.session.background_question_store(), self._close_questions, self._question_accepted)
        self._mount_view(inbox.root, inbox.menu)
        self.question_inbox = inbox
        inbox.start()
        return None

    def _close_questions(self, inbox):
        asyncio.get_running_loop().call_soon(self._finish_questions, inbox)

    def _finish_questions(self, inbox):
        if self.question_inbox is inbox and self.surface.tree is not None:
            self.question_inbox = None
            self._unmount_view(inbox.root)

    def _question_accepted(self, message):
        if self.pending is None and self.pending_question is None:
            self.status.set_text(message)

    async def _open_evidence(self, args, *, replacing=None, selected_entry=None, from_history=None):
        from wairu.cli.commands.council import council_evidence_snapshot
        from wairu.tui.council_evidence import CouncilEvidence

        try:
            snapshot, as_json = await council_evidence_snapshot(
                args, config_path=getattr(self.session, "config_path", None),
            )
            if as_json:
                self._append(TranscriptRole.SYSTEM, json.dumps(snapshot, ensure_ascii=True, indent=2))
                return
            if from_history is not None:
                history, memo = from_history
                if self._closing or self.council_history is not history or history.memo is not memo:
                    return

                def back_to_history():
                    asyncio.get_running_loop().call_soon(self._return_from_council_evidence, evidence, history)

                label = "Back to ballots" if history.ballot_round is not None else "Back to decision memo"
                evidence = CouncilEvidence(snapshot, back_to_history, close_label=label)
                self._mount_view(evidence.root, evidence.selection, covered=history)
                self.evidence = evidence
                return
            evidence = CouncilEvidence(
                snapshot, self._close_evidence, draft=self._close_evidence,
                compare=self._compare_evidence, selected_entry=selected_entry,
            )
            if replacing is not None:
                if self.evidence is not replacing or self.surface.tree is None:
                    return
                self._finish_evidence(replacing, None)
            self._mount_view(evidence.root, evidence.selection)
            self.evidence = evidence
        except Exception as exc:
            if from_history is not None:
                history, memo = from_history
                if self.council_history is history and history.memo is memo:
                    history.hint.set_text(plain_output(str(exc)))
            elif replacing is None:
                self._append(TranscriptRole.SYSTEM, f"Could not inspect council evidence. {exc}",
                             TranscriptStatus.FAILED)
            elif self.evidence is replacing:
                replacing.comparison_error(exc)

    def _compare_evidence(self, arguments, selected_entry):
        if self.evidence is not None and (self.inspection is None or self.inspection.done()):
            self.inspection = asyncio.create_task(self._open_evidence(
                shlex.join(arguments), replacing=self.evidence, selected_entry=selected_entry,
            ))

    def _close_evidence(self, arguments=None):
        asyncio.get_running_loop().call_soon(self._finish_evidence, self.evidence, arguments)

    def _finish_evidence(self, evidence, arguments):
        if evidence is None or self.evidence is not evidence or self.surface.tree is None:
            return
        self.evidence = None
        self._unmount_view(evidence.root)
        if arguments:
            self.composer.set_text(shlex.join(["/council", *arguments]))

    def _return_from_council_evidence(self, evidence, history):
        tree = self.surface.tree
        if tree is not None and self.evidence is evidence and self.council_history is history:
            self.evidence = None
            tree.unmount(evidence.root.identifier)
            self._show_top_view()
            history.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(history.selection, "return-to-council-memo")

    async def _open_picker(
        self, prior=None, reason=None, *, read_args="", draft_args=None, findings=None, finding_budget=None,
        from_tasks=None, from_comparison=None, from_edit=None, from_result=None, from_batch=(), from_roster=None,
        from_history=None, from_worktree=None, from_swarm_search=None, chat_draft=None,
    ) -> None:
        from wairu.cli.main import _load_toml_config
        from wairu.sessions.council_presets import council_presets_for_profile
        from wairu.tui.council_picker import CouncilPicker

        try:
            batch = source_ref = None
            source_workspace = False
            preview_draft = False
            if prior is not None:
                batch, source_ref = prior.read_batch, prior.source_ref
                source_workspace = prior.source_workspace
            else:
                match shlex.split(read_args):
                    case []:
                        pass
                    case [*batches, "--source-workspace"] if len(batches) <= 1:
                        batch = batches[0] if batches else None
                        source_workspace = True
                    case [batch]:
                        pass
                    case ["--source-ref", source_ref]:
                        pass
                    case [batch, "--source-ref", source_ref]:
                        pass
                    case _:
                        raise ValueError("Use /council pick [BATCH] [--source-ref COMMIT | --source-workspace]")
            config = await asyncio.to_thread(_load_toml_config, self.session.config_path)
            section = await asyncio.to_thread(
                council_presets_for_profile, self.session.config_path, config.get("wairu", {}).get("council", {}),
            )
            saved_findings = None
            initial = None
            worktree_evidence = None
            if draft_args is not None:
                from wairu.repl.council_draft import parse_council_draft
                from wairu.sessions.council_decision import validate_council_rounds

                initial = await asyncio.to_thread(parse_council_draft, draft_args)
                if initial.max_rounds is not None:
                    validate_council_rounds(initial.max_rounds, section)
                if initial.swarm_draft and batch is None:
                    from wairu.sessions.council_swarm_draft import parse_draft_selector

                    batch = parse_draft_selector(initial.swarm_draft)[0]
                if initial.worktree is not None:
                    from wairu.repl.council_draft import load_worktree_council
                    from wairu.sessions.worktree_advice import WORKTREE_REVIEW_QUESTION, worktree_council_arguments

                    worktree_evidence = await asyncio.to_thread(load_worktree_council, initial)
                    if self._closing or (from_worktree is not None and self.turn_diff_view is not from_worktree):
                        return
                    if worktree_evidence.get("reviewer_profile_sha256"):
                        if (initial.preset or initial.roster_from or initial.budget or initial.cite or initial.require_citations
                                or initial.max_rounds is not None or initial.review_between_rounds
                                or initial.question != WORKTREE_REVIEW_QUESTION):
                            raise ValueError("The worktree's pinned profile supplies the reviewers, rounds, brief, sources and budget.")
                        if from_worktree is not None:
                            self._close_turn_diff(from_worktree)
                        command = ["/council", "run", "--preview-roster", *worktree_council_arguments(worktree_evidence)]
                        await self._council(shlex.join(command))
                        return
                if initial.swarm_evidence is not None or initial.findings:
                    from wairu.cli.commands.council import draft_swarm_findings
                    from wairu.sessions.council_blind import bind_swarm_budget

                    batch, saved_findings, finding_budget = await asyncio.to_thread(
                        draft_swarm_findings, initial.swarm_evidence, initial.members, initial.findings,
                    )
                    bind_swarm_budget(initial.budget, finding_budget)
            worker_edit = None
            if from_edit is not None:
                from wairu.cli.commands.council import read_swarm_edit_evidence

                report = from_edit.report
                selector = (f"{batch}/{report['member']}@{report['generation']}:{report['selected']['operation']}")
                packet, budget = await asyncio.to_thread(read_swarm_edit_evidence, selector, receipt=report["receipt"])
                if from_tasks.worker_diff is not from_edit or from_edit.report is not report:
                    return
                worker_edit = selector, packet, budget
            refs = from_batch
            swarm_draft = initial.swarm_draft if initial is not None else None
            if from_result is not None and not swarm_draft:
                refs = (from_result.ref,)
            elif from_comparison is not None:
                refs = tuple(report.page.ref for report in from_comparison.reports)
            if refs:
                from wairu.cli.commands.council import saved_swarm_findings

                qualified = len({ref.batch for ref in refs}) > 1
                bound = {
                    (f"{ref.batch}:" if qualified else "") + f"{ref.ordinal}@{ref.generation}": ref.receipt
                    for ref in refs
                }
                rows, finding_budget = await asyncio.to_thread(saved_swarm_findings, batch, list(bound))
                saved_findings = {
                    (row["id"].replace("/", ":", 1) if qualified else row["id"].rsplit("/", 1)[-1]): row for row in rows
                }
                if {key: row["result_sequence"] for key, row in saved_findings.items()} != bound:
                    raise ValueError("A saved report changed. Open the result again.")
                if self._closing or (from_comparison is not None and
                                     not self._comparison_is_open(from_comparison, from_tasks, from_roster)):
                    return
            recent_roster = prior.recent_roster if prior is not None else None
            finding_roster = (saved_findings or swarm_draft) and (
                initial is None or not (initial.preset or initial.roster_from)
            )
            if (chat_draft is not None or finding_roster) and (parent := getattr(self.session, "session_id", None)):
                from wairu.sessions.council_history import read_recorded_council_roster

                with suppress(OSError, ValueError, sqlite3.Error):
                    recent_roster = await asyncio.to_thread(
                        read_recorded_council_roster, default_journal(), str(Path.cwd().resolve()), "latest",
                        conversation=parent,
                    )
            if chat_draft is not None:
                if not self._same_paste_draft(chat_draft) or self._inspection_open():
                    return
            picker = CouncilPicker(
                self.session, section, self._close_picker, read_batch=batch, source_ref=source_ref,
                source_workspace=source_workspace, findings=findings, finding_budget=finding_budget,
                saved_findings=saved_findings, worker_edit=worker_edit, worktree_evidence=worktree_evidence,
                swarm_draft=swarm_draft, repair_only=initial.repair_only if initial else False,
                draft_paths=initial.draft_paths if initial else (),
                recent_roster=recent_roster,
                return_to=("council memo" if from_history is not None else "saved result" if from_result is not None
                           else "swarm findings" if from_swarm_search is not None else "swarm roster" if from_batch
                           else "worktree diff" if from_worktree else "chat"),
            )
            if prior is not None:
                picker.restore(prior, reason)
            elif initial is not None:
                picker.question, picker.options = initial.question, list(initial.options)
                picker.budget = initial.budget
                picker.cite = initial.cite
                picker.require_citations = initial.require_citations
                picker.swarm_passages_only = initial.swarm_passages_only
                if initial.max_rounds is not None:
                    picker.set_rounds(initial.max_rounds)
                picker.pause_rounds = initial.review_between_rounds
                if initial.preset is not None:
                    picker.use_preset(initial.preset)
                    preview_draft = bool(saved_findings or worktree_evidence or swarm_draft or initial.cite) and len(initial.options) >= 2
                elif initial.roster_from is not None:
                    from wairu.sessions.council_history import read_recorded_council_roster

                    roster = await asyncio.to_thread(
                        read_recorded_council_roster, default_journal(), str(Path.cwd().resolve()), initial.roster_from,
                        conversation=self.session.session_id,
                    )
                    picker.use_recorded_roster(roster)
                    preview_draft = len(initial.options) >= 2
            origin = None
            if from_worktree is not None:
                origin = from_worktree, from_worktree.list, partial(self._close_turn_diff, from_worktree)
            elif from_swarm_search is not None:
                if self._closing or self.swarm_history is not from_swarm_search or self.swarm_roster is not None:
                    return
                origin = (from_swarm_search, from_swarm_search.selection,
                          partial(self._finish_swarm_history, from_swarm_search))
            elif from_history is not None:
                from wairu.sessions.council_history import read_recorded_council_roster

                view, memo = from_history
                roster = await asyncio.to_thread(
                    read_recorded_council_roster, default_journal(), str(Path.cwd().resolve()), memo["source"],
                )
                if self._closing or self.council_history is not view or view.memo is not memo:
                    return
                picker.use_recorded_roster(roster)
                origin = view, view.selection, partial(self._close_council_history, view, None)
            elif from_tasks is not None:
                if self._closing or self.task_browser is not from_tasks or from_tasks.batch != batch:
                    return
                if from_result is not None or from_batch:
                    if (from_tasks.result_page is not from_result or from_tasks.worker_diff is not None
                            or from_tasks.comparison is not None or from_tasks.swarm_inspection is not None
                            or from_tasks.message_target is not None or from_tasks.inbox_position is not None):
                        return
                    focus = from_tasks.detail if from_result is not None else from_tasks.selection
                    origin = from_tasks, focus, partial(self._finish_tasks, from_tasks)
                else:
                    self._finish_tasks(from_tasks)
            elif from_result is not None and from_roster is not None:
                if not self._roster_result_is_open(from_roster, from_result):
                    return
                origin = from_roster.surface, from_roster.result_view.text, partial(self._leave_roster_for_chat, from_roster)
            elif from_batch and from_roster is not None:
                if self._closing or not self._roster_can_stage_council(from_roster):
                    return
                origin = from_roster.surface, from_roster.graph.tree_view, partial(self._leave_roster_for_chat, from_roster)
            elif from_comparison is not None:
                if from_roster is not None:
                    self._leave_roster_for_chat(from_roster)
                else:
                    self._close_swarm_comparison(from_comparison)
            self._mount_view(picker.root, picker.list, covered=origin[0] if origin is not None else None)
            self.picker = picker
            self._council_origin = origin
            if preview_draft and picker.question and (not picker.swarm_passages_only or picker.cite_findings):
                picker.start_preview()
        except Exception as exc:
            message = f"Could not open council picker. {exc}"
            if from_worktree is not None and self.turn_diff_view is from_worktree:
                from_worktree.hint.set_text(plain_output(str(exc)))
            elif from_swarm_search is not None and self.swarm_history is from_swarm_search:
                from_swarm_search.hint.set_text(plain_output(str(exc)))
            elif from_history is not None:
                view, memo = from_history
                if self.council_history is view and view.memo is memo:
                    view.hint.set_text(plain_output(str(exc)))
            elif from_comparison is not None and self._comparison_is_open(from_comparison, from_tasks, from_roster):
                from_comparison.hint.set_text(plain_output(message))
            elif from_result is not None and from_roster is not None and self._roster_result_is_open(from_roster, from_result):
                from_roster.result_view.show_hint(plain_output(message))
            elif from_batch and from_roster is not None and self._roster_can_stage_council(from_roster):
                from_roster.status.set_text(plain_output(message))
            elif from_edit is not None and self.task_browser is from_tasks and from_tasks.worker_diff is from_edit:
                from_edit.hint.set_text(plain_output(message))
            elif from_tasks is not None and self.task_browser is from_tasks:
                from_tasks.hint.set_text(plain_output(message))
            else:
                self.error(message)

    def _close_picker(self, command: str | None, *, draft: bool = False) -> None:
        if self.picker is not None:
            # Leave the current list or editor's input dispatch before removing its widgets.
            asyncio.get_running_loop().call_soon(self._finish_picker, self.picker, command, draft)

    def _finish_picker(self, picker, command, draft) -> None:
        if self.picker is not picker or self.surface.tree is None:
            return
        if draft and self.composer.value:
            picker.hint.set_text("Chat has an unsent draft. Start the vote here or return to keep editing it.")
            return
        self.picker = None
        picker.cancel()
        cleanup = asyncio.create_task(picker.shutdown())
        self.member_actions.add(cleanup)
        cleanup.add_done_callback(self.member_actions.discard)
        origin, self._council_origin = self._council_origin, None
        if origin is None:
            self._unmount_view(picker.root)
        else:
            covered, focus, finish = origin
            tree = self.surface.tree
            tree.unmount(picker.root.identifier)
            if command:
                finish()
            else:
                self._show_top_view()
                covered.set_visibility(Visibility.VISIBLE)
                tree.focus_manager.request_focus(focus, "council-return")
        if draft:
            self.composer.set_text(command)
        elif command:
            self._append(TranscriptRole.USER, f"Consult council · {picker.question}")
            self.turn = asyncio.create_task(self._council(command, picker))

    async def _report_live_participant(self, arguments):
        from wairu.repl.participants import participants_command

        try:
            report = await participants_command(self.session, arguments)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.error(str(exc))
        else:
            self._append(TranscriptRole.SYSTEM, report)

    async def _report_message(self, request, done) -> None:
        try:
            receipt = await request
        except Exception as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)
            done(False, str(exc))
            return
        if receipt.get("state") == "withdrawn":
            text = f"Withdrew message {receipt['sequence']} for member {receipt['member']}."
        elif "broadcast_id" in receipt:
            text = format_broadcast(receipt)
        elif receipt.get("peer_messages") == "revoked":
            text = f"Peer messaging revoked for generation {receipt['generation']}."
        elif receipt.get("revoked") and "activation_limit" in receipt:
            text = f"Wake grant {receipt['id']} revoked."
        elif receipt.get("revoked") and "group_id" in receipt:
            text = f"Peer group {receipt['group_id']} revoked."
        elif "accepts_messages" in receipt:
            availability = receipt.get("reason", "accepting messages")
            text = (
                f"Worker {receipt['worker_id']} · {receipt['target']} "
                f"· generation {receipt['generation']} · {availability}"
            )
            if receipt.get("can_wake"):
                text += f" · wake generation {receipt['wake_generation']}"
        elif "source_generation" in receipt and "id" in receipt:
            text = f"Wake {receipt['state']} · request {receipt['id']}"
        elif "worker_id" in receipt:
            text = (
                f"Queued message {receipt['sequence']} · {receipt['target']} "
                f"· generation {receipt['generation']} · ID {receipt['message_id']}"
            )
        else:
            text = f"Queued message {receipt['sequence']} for member {receipt['member']} in generation {receipt['generation']}."
        self._append(TranscriptRole.SYSTEM, text)
        done(True, "")

    async def _report_member_stop(self, request) -> None:
        from wairu.sessions.swarm_control import format_members_stop

        try:
            self._append(TranscriptRole.SYSTEM, format_members_stop(await request))
        except Exception as exc:
            self._append(TranscriptRole.SYSTEM, f"Could not stop member: {exc}", TranscriptStatus.FAILED)

    async def _inspect_recorded_trace(self, args: str) -> None:
        from wairu.sessions.trace import inspect_trace_command
        from wairu.sessions.trace_capture import interactive_trace_capture
        from wairu.sessions.trace_catalog import RecordedTrace, conversation_trace
        from wairu.sessions.trace_find import TraceSearch, trace_find_command

        try:
            if message := interactive_trace_capture(self.session, args):
                self._show_report(message)
                return
            action = args.split(maxsplit=1)[:1]
            if action in (["browse"], ["follow"]):
                await self._open_trace_browser(args)
                return
            if not action or action == ["timeline"]:
                await self._open_trace_timeline(args)
                return
            conversation = getattr(self.session, "session_id", None)
            if action == ["find"]:
                text = await asyncio.to_thread(
                    trace_find_command, shlex.split(args), conversation=conversation, interactive_recent=True,
                )
                if isinstance(text, TraceSearch):
                    from wairu.tui.trace_browser import TraceSearchView

                    view = TraceSearchView(text, str(Path.cwd().resolve()), self._close_trace_browser)
                    self._mount_view(view, view.selection)
                    self.trace_browser = view
                    return
                self._show_report(text)
                return
            text = await asyncio.to_thread(
                conversation_trace, args, conversation, latest=getattr(self.session, "latest_darwin_trace", None),
            )
            if isinstance(text, RecordedTrace):
                follower, first = await asyncio.to_thread(text.follow)
                self._mount_trace_browser(first.report, follower=follower, update=first)
                return
            if text is None:
                text = await asyncio.to_thread(inspect_trace_command, args, conversation=conversation)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            self._show_report(text)

    async def _inspect_provider_check(self, args: str) -> None:
        from wairu.repl.provider_check import check_provider_command, format_provider_check

        try:
            report = await check_provider_command(self.session, shlex.split(args))
        except (OSError, ValueError) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            status = TranscriptStatus.FAILED if report["status"] != "responded" else TranscriptStatus.COMPLETE
            self._show_report(format_provider_check(report), status)

    async def _open_trace_browser(self, args: str) -> None:
        from wairu.sessions.trace_follow import read_trace_snapshot, start_trace_follow

        parts = shlex.split(args)
        if len(parts) != 2:
            raise ValueError("Usage: /trace browse FILE or /trace follow FILE")
        path = Path(parts[1])
        if parts[0] == "follow":
            follower, first = await asyncio.to_thread(start_trace_follow, path)
            self._mount_trace_browser(first.report, follower=follower, update=first)
        else:
            report, checkpoint = await asyncio.to_thread(read_trace_snapshot, path)
            self._mount_trace_browser(report, path=path, checkpoint=checkpoint)

    def _mount_trace_browser(self, report, *, follower=None, update=None, path=None, checkpoint=None) -> None:
        from wairu.tui.trace_browser import TraceBrowser

        assert report is not None
        browser = TraceBrowser(report, str(Path.cwd().resolve()), self._close_trace_browser,
                               follow_state=update.state if update else None, path=follower.path if follower else path,
                               checkpoint=update.checkpoint if update else checkpoint)
        self._mount_view(browser, browser.selection)
        browser.bind_keys()
        self.trace_browser = browser
        if follower is not None and not update.terminal:
            browser.follow(follower)

    async def _open_trace_timeline(self, args: str) -> None:
        from wairu.sessions.trace_timeline import focus_coding_timeline, inspect_trace_timeline_command

        conversation = getattr(self.session, "session_id", None)
        parts = shlex.split(args)[1:]
        report = await asyncio.to_thread(inspect_trace_timeline_command, parts, conversation=conversation)
        if parts:
            self._mount_timeline(report)
            return

        async def refresh():
            return await asyncio.to_thread(inspect_trace_timeline_command, ["--turn", report["turn_id"]],
                                           conversation=conversation)

        self._mount_timeline(report, selected=focus_coding_timeline(report), refresh=refresh)

    async def _open_council_timeline(self, args: str) -> None:
        from wairu.cli.commands.council import council_timeline_snapshot

        try:
            self._mount_timeline(await council_timeline_snapshot(args))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)

    async def _open_swarm_timeline(self, action: str, args: str) -> None:
        from wairu.sessions.swarm_lineage import inspect_swarm_lineage_command
        from wairu.sessions.swarm_timeline import inspect_swarm_timeline_command
        from wairu.sessions.swarm_tree import inspect_swarm_tree_command
        from wairu.sessions.tower_timeline import inspect_tower_timeline_command

        try:
            inspect = {
                "lineage": inspect_swarm_lineage_command,
                "timeline": inspect_swarm_timeline_command,
                "tree": inspect_swarm_tree_command,
                "tower": inspect_tower_timeline_command,
            }[action]
            report = await asyncio.to_thread(inspect, args)
        except (OSError, ValueError) as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)
        else:
            selected = len(report["batch_events"]) if action == "tower" else None
            self._mount_timeline(report, selected=selected)

    def _mount_timeline(self, report, *, selected=None, refresh=None) -> None:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.swarm_timeline import read_timeline_inbox_text
        from wairu.sessions.swarm_tree import SCHEMA, inspect_local_swarm_tree
        from wairu.tui.trace_timeline_view import TraceTimelineView

        async def load_tree(batch, *, before):
            return await asyncio.to_thread(inspect_local_swarm_tree, batch, before=before)

        async def read_inbox(batch, event, receipt):
            return await asyncio.to_thread(
                read_timeline_inbox_text, default_journal(), str(Path.cwd().resolve()), batch, event, receipt,
            )

        view = TraceTimelineView(report, self._close_trace_browser, selected=selected,
                                 tree_loader=load_tree if report["schema"] == SCHEMA else None,
                                 inbox_reader=read_inbox, refresh=refresh,
                                 capture_scope=(default_journal(), str(Path.cwd().resolve())))
        self._mount_view(view, view.selection)
        self.trace_browser = view

    def _close_trace_browser(self):
        asyncio.get_running_loop().call_soon(self._finish_trace_browser, self.trace_browser)

    def _finish_trace_browser(self, browser):
        if browser is not None and self.trace_browser is browser and self.surface.tree is not None:
            self.trace_browser = None
            self._unmount_view(browser)

    async def _open_tower_batches(self, args):
        from wairu.repl.commands import _escape_terminal_controls
        from wairu.sessions.tower_dashboard import batch_history_args, local_batch_page
        from wairu.tui.tower_batches import TowerBatches

        try:
            before = batch_history_args(shlex.split(args))
            page = await asyncio.to_thread(local_batch_page, before)
            view = TowerBatches(page, before, self._close_tower_batches, self._select_tower_timeline)
            if not self._closing:
                self._mount_view(view, view.selection)
                self.tower_batches = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(_escape_terminal_controls(str(exc)), TranscriptStatus.FAILED)

    def _close_tower_batches(self, view):
        asyncio.get_running_loop().call_soon(self._finish_tower_batches, view)

    def _finish_tower_batches(self, view):
        if self.tower_batches is view and self.surface.tree is not None:
            self.tower_batches = None
            self._unmount_view(view)

    def _select_tower_timeline(self, view, batch):
        if self.inspection is None or self.inspection.done():
            self.inspection = asyncio.create_task(self._tower_batch_timeline(view, batch))

    async def _tower_batch_timeline(self, view, batch):
        from wairu.sessions.tower_timeline import inspect_tower_timeline_command

        try:
            report = await asyncio.to_thread(inspect_tower_timeline_command, batch)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.tower_batches is view:
                view.show_error(exc)
        else:
            if not self._closing and self.tower_batches is view:
                self._finish_tower_batches(view)
                self._mount_timeline(report, selected=len(report["batch_events"]))

    async def _inspect_swarm(self) -> None:
        # Read receipts directly. Capturing the shared REPL console during a
        # running turn could intercept other output or disturb a pending approval.
        swarm = self._active_swarm()
        try:
            text = await swarm.status_text() if swarm else "Local swarm unavailable."
            self._show_report(text)
        except Exception as exc:
            self._show_report(f"Could not inspect swarm: {exc}", TranscriptStatus.FAILED)

    def _active_swarm(self):
        return getattr(self.session, "_recovering_swarm", None) or getattr(self.session, "_swarm", None)

    def _active_swarm_scope(self):
        read_scope = getattr(self._active_swarm(), "active_batch_scope", None)
        return read_scope() if callable(read_scope) else None

    async def _open_swarm_roster(self, args="", *, scope=None, history=None, finding=None):
        from wairu.repl.commands import _escape_terminal_controls
        from wairu.sessions.swarm_retry import foreground_retry_mode
        from wairu.sessions.swarm_submissions import operator_manifest
        from wairu.sessions.tasks import ConversationTasks
        from wairu.tui.swarm_inspector import SwarmInspector

        try:
            tokens = shlex.split(args)
            if len(tokens) > 1:
                raise ValueError("Use /swarm watch [BATCH|history]")
            active = self._active_swarm_scope()
            if (tokens and tokens[0].casefold() == "history") or (not tokens and scope is None and active is None):
                await self._open_swarm_history(active)
                return
            if tokens:
                batch = UUID(tokens[0]).hex
                scope = active if active is not None and active[2] == batch else (
                    default_journal(), str(Path.cwd().resolve()), batch,
                )
            if scope is None:
                scope = active
            owner = self._active_swarm() if scope == active else None
            follow = None
            verifier_follow = None
            hold_dispatch = None
            background_tasks = None
            stage_retry = None
            scoped_owner_recovery = False
            if owner is None and getattr(self.session, "session_id", None):
                store = ConversationTasks.for_session(self.session)
                with suppress(OSError, ValueError, sqlite3.Error):
                    opening = await asyncio.to_thread(operator_manifest, *scope)
                    if opening and opening["operator_submission"]["version"] == 4:
                        verifier_follow = self._follow_verifier_failure
                with suppress(OSError, sqlite3.Error):
                    if await asyncio.to_thread(store.owns_background_swarm, scope[2]):
                        follow = partial(self._follow_roster_result, store)
                        hold_dispatch = partial(self._hold_background_swarm_dispatch, store, scope[2])
                        background_tasks = store
            swarm = getattr(self.session, "_swarm", None)
            parent = getattr(self.session, "llmcore_session_id", None)
            lite = (getattr(self.session, "active_engine", None) == "lite"
                    or getattr(self.session, "recorded_auto", False) is True)
            if owner is None and background_tasks is None and swarm is not None and parent:
                operation = await asyncio.to_thread(foreground_retry_mode, *scope, parent)
                recorded_darwin = getattr(self.session, "_recorded_darwin_swarm", None)
                scoped_owner_recovery = operation == "recover" and (lite or bool(recorded_darwin and recorded_darwin()))
                if scoped_owner_recovery or (operation == "resume" and lite and swarm.enabled):
                    stage_retry = partial(self._stage_owned_swarm_retry, operation)
            from wairu.config import load_default_config
            from wairu.sessions.swarm_brief import check_brief_read_bytes

            key = "swarm_brief_read_bytes"
            defaults = load_default_config()["wairu"]["interactive"]
            config = getattr(self.session, "_config", None) or {}
            interactive = config.get("wairu", {}).get("interactive", {})
            read_bytes = check_brief_read_bytes(interactive.get(key, defaults[key]), f"wairu.interactive.{key}")
            view = SwarmInspector(*scope, close=self._close_swarm_roster, owner=owner, progress=self.stage is not None,
                                  close_label="Esc history" if history is not None else "Esc chat",
                                  stage_comparison=self._stage_roster_comparison,
                                  review_comparison=self._review_swarm_comparison,
                                  stage_result=self._stage_roster_result, review_result=self._review_roster_result,
                                  review_checked_result=self._review_roster_checked_draft,
                                  stage_brief=self._request_roster_brief, review_findings=self._review_roster_findings,
                                  follow_result=follow, hold_background_dispatch=hold_dispatch,
                                  verifier_follow=verifier_follow,
                                  reuse_roster=self._request_swarm_reuse, background_tasks=background_tasks,
                                  stage_retry=stage_retry, stage_read=self._stage_roster_read, brief_read_bytes=read_bytes,
                                  scoped_owner_recovery=scoped_owner_recovery)
            await view._update()
            if self._closing or (history is not None and self.swarm_history is not history):
                return
            self._mount_view(view.surface, view.graph.tree_view, covered=history)
            self.swarm_roster = view
            watch = self.swarm_roster_watch = asyncio.create_task(view.follow_in_owner())
            self.member_actions.add(watch)
            watch.add_done_callback(self.member_actions.discard)
            if finding is not None:
                view._request_result(finding.ref, finding.page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = _escape_terminal_controls(str(exc))
            if history is not None and self.swarm_history is history:
                history.hint.set_text(message)
            elif history is None:
                self._show_report(message, TranscriptStatus.FAILED)

    async def _open_swarm_history(self, active, *, find=None):
        from wairu.sessions.swarm_view import read_swarm_batch_page
        from wairu.tui.swarm_history import SwarmHistory

        journal, workspace = active[:2] if active else (default_journal(), str(Path.cwd().resolve()))
        before = None
        if find is None:
            page = await asyncio.to_thread(read_swarm_batch_page, journal, workspace)
        else:
            from wairu.sessions.swarm_finding_search import parse_swarm_find, search_swarm_findings

            query, options = parse_swarm_find(find)
            before = options.get("before")
            page = await asyncio.to_thread(search_swarm_findings, journal, workspace, query, **options)
        if not self._closing:
            view = SwarmHistory(
                journal, workspace, page, self._select_swarm_history, self._close_swarm_history, before=before,
                finding_action=self._act_on_swarm_findings if find is not None else None,
            )
            self._mount_view(view, view.selection)
            self.swarm_history = view

    def _act_on_swarm_findings(self, view, action, findings):
        if self._closing or self.swarm_history is not view or self.swarm_roster is not None:
            return
        if self.inspection is not None and not self.inspection.done():
            view.hint.set_text("Inspection in progress")
            return
        if action == "v":
            refs = tuple(finding.ref for finding in findings)
            batch = refs[0].batch if all(ref.batch == refs[0].batch for ref in refs) else ""
            self._open_swarm_council(refs, view.hint, partial(self._finish_swarm_history, view),
                                     read_args=batch, from_batch=refs, from_swarm_search=view)
        else:
            self.inspection = asyncio.create_task(self._stage_swarm_search(view, findings, self.composer.value))

    async def _stage_swarm_search(self, view, findings, draft):
        from wairu.sessions.swarm_view import read_worker_result_page

        def read_pages():
            return tuple(read_worker_result_page(view.journal, view.workspace, hit.ref, hit.page) for hit in findings)

        try:
            pages = await asyncio.to_thread(read_pages)
        except (OSError, ValueError, sqlite3.Error) as exc:
            view.hint.set_text(plain_output(str(exc)))
            return
        if self._closing or self.swarm_history is not view or self.swarm_roster is not None:
            return
        if self.composer.value != draft:
            view.hint.set_text("The chat draft changed. Press a again to add the findings.")
        elif self._add_swarm_findings(pages, view.hint):
            self._finish_swarm_history(view)
            self.notices.announce("Swarm findings added to draft · Enter sends")

    def _select_swarm_history(self, view, item):
        from wairu.sessions.swarm_finding_search import SwarmFinding

        if self.swarm_history is view and (self.inspection is None or self.inspection.done()):
            finding = item if isinstance(item, SwarmFinding) else None
            batch = finding.ref.batch if finding else item
            scope = view.journal, view.workspace, batch
            self.inspection = asyncio.create_task(self._open_swarm_roster(scope=scope, history=view, finding=finding))

    def _close_swarm_history(self, view):
        asyncio.get_running_loop().call_soon(self._finish_swarm_history, view)

    def _finish_swarm_history(self, view):
        if self.swarm_history is view and self.swarm_roster is None and self.surface.tree is not None:
            self.swarm_history = None
            self._unmount_view(view)

    def _close_swarm_roster(self, view):
        if self.swarm_roster is view:
            self.swarm_roster = None
            if self.swarm_roster_watch is not None:
                self.swarm_roster_watch.cancel()
                self.swarm_roster_watch = None
            if view.surface.tree is not None:
                history = self.swarm_history
                if history is None:
                    self._unmount_view(view.surface)
                else:
                    tree = self.surface.tree
                    tree.unmount(view.surface.identifier)
                    self.surface.set_tracks([Length.cells(0)] * 3 + [Length.fill()])
                    history.set_visibility(Visibility.VISIBLE)
                    tree.focus_manager.request_focus(history.selection, "swarm-history-return")

    async def _inspect_swarm_usage(self, args: str, *, owner: asyncio.Task | None = None) -> None:
        from wairu.sessions.swarm_usage import format_swarm_usage, swarm_usage_command

        try:
            report = await asyncio.to_thread(swarm_usage_command, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED, owner=owner)
        else:
            self._show_report(format_swarm_usage(report), owner=owner)

    async def _stage_swarm_brief(self, draft, args, done):
        from wairu.sessions.swarm_brief import swarm_brief_command

        try:
            brief = await asyncio.to_thread(swarm_brief_command, args)
            if self._closing or self.composer.value != draft or not self.composer.submission_pending:
                raise ValueError("The draft changed. Run /swarm brief again.")
            self.composer.select_all()
            if not self.composer.paste(brief):
                self.composer.clear_selection()
                raise ValueError("The swarm brief exceeds the draft limits.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            done(False, str(exc))
        else:
            done(True, "")
            self.notices.announce("Swarm brief added to draft · Enter sends")

    async def _operator_swarm(self, action: str, args: str) -> None:
        try:
            from wairu.repl.swarm_launch import OperatorSwarmLaunch, operator_swarm_command

            if action == "assignment":
                await self._open_swarm_assignment(args)
                return
            elif action == "compare":
                await self._open_swarm_comparison(args)
                return
            elif action == "find":
                await self._open_swarm_history(None, find=args)
                return
            elif action == "launch":
                launch = OperatorSwarmLaunch.for_session(self.session, args)
                if launch.guided:
                    await launch.capture_changes()
                    await launch.capture_reused_assignments()
                    if launch.continued:
                        await asyncio.to_thread(launch.review_sources)
                    if launch.flags.preset is not None:
                        await asyncio.to_thread(launch.review_preset)
                    self._open_swarm_launch(launch)
                    return
                receipt = await asyncio.to_thread(launch.submit)
                report = receipt.message()
                if launch.flags.watch:
                    self._show_report(report)
                    await self._open_tasks(swarms_only=True, launch=receipt)
                    return
            else:
                report = await operator_swarm_command(self.session, action, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        except Exception as exc:
            self._show_report(f"/swarm {action} stopped unexpectedly ({type(exc).__name__}).", TranscriptStatus.FAILED)
        else:
            self._show_report(report)

    async def _open_swarm_assignment(self, args):
        from wairu.sessions.swarm_assignments import workspace_worker_assignment
        from wairu.tui.swarm_assignment_view import SwarmAssignmentView

        assignment, page = await asyncio.to_thread(workspace_worker_assignment, args)
        if not self._closing:
            view = SwarmAssignmentView(
                assignment, page, self._close_swarm_assignment, stage=partial(self._stage_swarm_assignment, None),
            )
            self._mount_view(view, view.body)
            self.swarm_assignment = view

    def _close_swarm_assignment(self, view):
        if self.swarm_assignment is view and self.surface.tree is not None:
            self.swarm_assignment = None
            self._unmount_view(view)

    def _stage_swarm_assignment(self, browser, view):
        if self._closing:
            return
        if browser is None:
            active = self.swarm_assignment is view
        else:
            active = self.task_browser is browser and browser.assignment_view is view
        if not active or not self._add_swarm_evidence(
            view.quotes(), view.hint, "Review the saved swarm evidence below and report what action it supports.",
        ):
            return
        if browser is None:
            self._close_swarm_assignment(view)
        else:
            self._finish_tasks(browser)
        self.notices.announce("Swarm evidence added to draft · Enter sends")

    async def _open_swarm_comparison(self, args):
        from wairu.sessions.swarm_view import (
            parse_swarm_comparison,
            read_worker_comparison,
            read_worker_result_page,
        )
        from wairu.tui.swarm_comparison import SwarmComparison

        journal, workspace = default_journal(), str(Path.cwd().resolve())
        fields, pages = parse_swarm_comparison(args)
        if pages.pop("metrics", False):
            from wairu.sessions.swarm_comparison import format_swarm_metrics_comparison, read_swarm_metrics_comparison

            report = await asyncio.to_thread(read_swarm_metrics_comparison, journal, workspace, *fields)
            if not self._closing:
                self._show_report(format_swarm_metrics_comparison(report), lines=16)
            return
        reports = await asyncio.to_thread(read_worker_comparison, journal, workspace, *fields, **pages)
        if not self._closing:
            view = SwarmComparison(
                reports, partial(read_worker_result_page, journal, workspace), self._close_swarm_comparison,
                review=self._review_swarm_comparison, stage=self._stage_swarm_comparison,
            )
            self._mount_view(view, view.focus)
            self.swarm_comparison = view

    def _close_swarm_comparison(self, view):
        if self.swarm_comparison is view and self.surface.tree is not None:
            self.swarm_comparison = None
            self._unmount_view(view)

    def _stage_swarm_comparison(self, view):
        if self._closing or self.swarm_comparison is not view:
            return
        pages = tuple(row.page for row in view.reports)
        if self._add_swarm_findings(pages, view.hint):
            self._close_swarm_comparison(view)
            self.notices.announce("Swarm findings added to draft · Enter sends")

    def _stage_roster_comparison(self, roster, view):
        if self._closing or self.swarm_roster is not roster or roster.comparison_view is not view:
            return
        if self._add_swarm_findings(tuple(row.page for row in view.reports), view.hint):
            self._leave_roster_for_chat(roster)
            self.notices.announce("Swarm findings added to draft · Enter sends")

    def _stage_roster_result(self, roster, result):
        if self._closing or not self._roster_result_is_open(roster, result):
            return
        if self._add_swarm_findings((result,), roster.result_view.hint):
            self._leave_roster_for_chat(roster)
            self.notices.announce("Swarm finding added to draft · Enter sends")

    def _stage_roster_read(self, roster, report):
        from wairu.sessions.swarm_reads import worker_read_quote

        if self._closing or self.swarm_roster is not roster:
            return "This swarm view has closed."
        try:
            quote = worker_read_quote(report)
        except ValueError as exc:
            return str(exc)
        if not self._add_swarm_evidence((quote,), roster.status, "Review the historical file evidence below."):
            return roster.status.text
        self._leave_roster_for_chat(roster)
        self.notices.announce("Worker read added to draft · Enter sends")
        return None

    def _request_roster_brief(self, roster, refs, read_bytes):
        if self._closing or self.swarm_roster is not roster:
            return
        if self.inspection is not None and not self.inspection.done():
            roster.status.set_text("Inspection in progress")
            return
        self.inspection = asyncio.create_task(self._stage_roster_brief(roster, self.composer.value, refs, read_bytes))

    async def _stage_roster_brief(self, roster, draft, refs, read_bytes):
        from wairu.sessions.swarm_brief import SYNTHESIS_INSTRUCTION, read_swarm_brief

        try:
            brief = await asyncio.to_thread(
                read_swarm_brief, roster.journal, roster.workspace, roster.batch, refs=refs, read_bytes=read_bytes,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            roster.status.set_text(plain_output(str(exc)))
            return
        if self._closing or self.swarm_roster is not roster:
            return
        if self.composer.value != draft:
            roster.status.set_text("The chat draft changed. Draft the brief again.")
        elif self._add_swarm_evidence((brief,), roster.status, SYNTHESIS_INSTRUCTION):
            self._leave_roster_for_chat(roster)
            self.notices.announce("Swarm brief added to draft · Enter sends")

    def _leave_roster_for_chat(self, roster):
        self._close_swarm_roster(roster)
        if self.swarm_history is not None:
            self._finish_swarm_history(self.swarm_history)

    def _stage_owned_swarm_retry(self, operation, roster, generation, cursor, members, unconfirmed, fresh, *,
                                 retry_unknown_members=()):
        from wairu.sessions.swarm_retry import swarm_recovery_command

        if self._closing or self.swarm_roster is not roster:
            return
        if self.turn is not None and not self.turn.done():
            roster.status.set_text("Finish the active turn before retrying these workers.")
            return
        if self.composer.value or self.composer.submission_pending or self._staged_images():
            roster.status.set_text("Save or clear the chat draft before staging a worker retry.")
            return
        if (roster.last_roster or {}).get("resume_after_parent_result"):
            if retry_unknown_members:
                roster.status.set_text("The parent result is sealed. Refresh the roster before retrying.")
                return
            if not getattr(self.session._swarm, "enabled", False):
                roster.status.set_text("Enable the original Swarm grant with /swarm on before retrying.")
                return
            operation = "resume"
        command = swarm_recovery_command(f"/swarm {operation}", roster.batch, generation, cursor, members, fresh, unconfirmed,
                                         retry_unknown_members=retry_unknown_members)
        self._leave_roster_for_chat(roster)
        self.composer.set_text(command)
        if fresh and len(fresh) < len(members):
            status = "Mixed recovery staged · Enter resumes checkpoints and starts fresh readers"
            if unconfirmed or retry_unknown_members:
                status += " · another charge is possible"
        elif fresh:
            status = "Fresh worker restart staged · Enter starts a new child session"
            if unconfirmed or retry_unknown_members:
                status += " and may incur another charge"
        elif unconfirmed:
            status = "Worker outcome unconfirmed · Enter may incur another charge"
        elif retry_unknown_members:
            status = "Enter authorizes resend for workers " + ", ".join(map(str, retry_unknown_members))
        else:
            status = "Worker retry staged · Enter authorizes retry"
        self.status.set_text(status)

    def _launch_from_tasks(self, browser):
        from wairu.repl.swarm_launch import OperatorSwarmLaunch

        if self.task_browser is browser and self.swarm_launch_view is None and not self._closing:
            try:
                self._open_swarm_launch(OperatorSwarmLaunch.for_session(self.session, ""), from_tasks=browser)
            except ValueError as exc:
                browser.hint.set_text(plain_output(str(exc)))

    def _request_swarm_reuse(self, roster):
        if (not self._closing and self.swarm_roster is roster and self.swarm_launch_view is None
                and (self.inspection is None or self.inspection.done())):
            self.inspection = asyncio.create_task(self._open_swarm_reuse(roster))

    async def _open_swarm_reuse(self, roster):
        from wairu.repl.swarm_launch import OperatorSwarmLaunch

        try:
            launch = OperatorSwarmLaunch.for_session(self.session, f"--reuse {roster.batch}")
            await launch.capture_reused_assignments()
            if not self._closing and self.swarm_roster is roster and roster.surface.visibility is Visibility.VISIBLE:
                self._open_swarm_launch(launch, from_roster=roster)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.swarm_roster is roster:
                roster.status.set_text(plain_output(str(exc)))

    def _open_swarm_launch(self, launch, *, from_tasks=None, from_roster=None, reviewer=None, failed_checks=None):
        from wairu.tui.swarm_launch_view import SwarmLaunchView

        if self._closing:
            return
        view = SwarmLaunchView(launch, partial(self._close_swarm_launch, from_tasks=from_tasks, from_roster=from_roster))
        covered = from_roster.surface if from_roster is not None else from_tasks
        self._mount_view(view, view.editor, covered=covered)
        self.swarm_launch_view = view
        if failed_checks is not None:
            view.start_verification_follow_up(reviewer, failed_checks)
        elif reviewer is not None:
            view.start_follow_up(reviewer)

    def _close_swarm_launch(self, view, receipt=None, *, from_tasks=None, from_roster=None):
        if self._closing or self.swarm_launch_view is not view or self.surface.tree is None:
            return
        self.swarm_launch_view = None
        if from_roster is not None:
            tree = self.surface.tree
            tree.unmount(view.identifier)
            self._show_top_view()
            from_roster.surface.set_visibility(Visibility.VISIBLE)
            result_view = from_roster.result_view
            focus = result_view.text if result_view is not None else from_roster.graph.tree_view
            tree.focus_manager.request_focus(focus, "swarm-launch-return")
            if receipt:
                if result_view is not None:
                    result_view.show_hint(f"Follow-up queued · {receipt.batch}")
                else:
                    from_roster.status.set_text(f"Background swarm {receipt.batch} queued")
        elif from_tasks is None:
            self._unmount_view(view)
        else:
            tree = self.surface.tree
            tree.unmount(view.identifier)
            self.surface.set_tracks([Length.cells(0)] * 3 + [Length.fill()])
            from_tasks.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(from_tasks.selection, "swarm-launch-return")
            if receipt and not view.launch.flags.watch:
                from_tasks.refresh()
        if receipt:
            self._show_report(receipt.message())
            if view.launch.flags.watch:
                if from_tasks is None:
                    self.inspection = asyncio.create_task(self._open_tasks(swarms_only=True, launch=receipt))
                else:
                    from_tasks.follow_launch(receipt.batch, receipt.job)

    async def _copy_reply(self):
        from wairu.repl.transcript import copy_last_reply

        try:
            summary = await copy_last_reply(self.session.get_transcript(), suspend=self.app.suspend_for)
        except (OSError, RuntimeError, ValueError) as exc:
            self.notices.announce(str(exc), NotificationSeverity.WARNING)
        else:
            self.notices.announce(summary)

    def _show_live_activity(self):
        held = self._held_slash_command
        if held is not None and (self._closing or self.turn is not held[1] or self.composer.value != held[0]):
            self._discard_held_slash_command()
        label = ""
        if self.turn is not None and not self.turn.done() and self.pending is None and self.pending_question is None:
            label = self._terminal_activity(compact=True).label
        if not label and self._held_slash_ready():
            label = "Command kept · Enter runs it"
        if label != self.live_activity.text:
            changed_height = bool(label) != bool(self.live_activity.text)
            self.live_activity.set_text(label)
            if changed_height:
                self._layout_chat()
        if self._held_slash_ready() and self.status.text == "Command kept · Wait for the turn to finish":
            self.status.set_text("Command kept · Enter runs it")

    def _terminal_activity(self, *, compact=False) -> TerminalActivity:
        chat = self._foreground_chat
        target = self._recorded_turn
        lite_turn_id = target.receipts.id if target and target.owner is self.turn and target.started.done() else None
        recorded_turn_id = lite_turn_id
        if self._darwin_turn is not None:
            owner, recording = self._darwin_turn
            if owner is self.turn and recording.writer.tail:
                recorded_turn_id = recording.writer.id
        tools = [label for task, (_, label) in self._running_tools.items() if not task.done()]
        request = self._model_request
        request_rows = ()
        if self.pending is not None and not self.pending.done():
            label = f"Waiting for approval · /allow {self.decision_id} or /deny {self.decision_id}"
        elif self.pending_question is not None and not self.pending_question[1].done():
            label = "Waiting for a question answer"
        elif self.foreground_job_id is not None:
            label = f"Waiting for shell job {self.foreground_job_id}"
        elif self._shell_capture is not None and not self._shell_capture.finished:
            label = "Running shell command · /tools live"
        elif request is not None and not request.finished and lite_turn_id:
            label = request.label()
            if not compact:
                request_rows = request.rows()
        elif self.streaming_block is not None:
            label = "Receiving a response"
        elif tools:
            label = f"Running {tools[0]}" if len(tools) == 1 else f"Running {len(tools)} tools · {tools[0]}"
        elif chat is not None and chat.finished:
            return TerminalActivity("Compacting conversation" if chat.compacting else "Finishing the turn")
        elif chat is not None or recorded_turn_id:
            if attempt := current_attempt_row(self.session):
                label = "Waiting for model"
                if compact:
                    label += f" · {attempt[1]}"
            else:
                label = "Working on a turn"
        elif self.turn is not None and not self.turn.done():
            return TerminalActivity("Running a command")
        else:
            return TerminalActivity("Idle")
        observed = chat is None or usage_turn_number(self.session) != chat.previous_usage_turn
        return TerminalActivity(label, current_turn_meter=observed, recorded_turn_id=recorded_turn_id,
                                request_rows=request_rows, read_from_end=self.streaming_block is None)

    async def _statistics_rows(self, token, args, *, activity=None):
        reader = usage_rows if token == "usage" else status_rows
        rows = await reader(self.session, args, activity=activity or self._terminal_activity())
        prediction = self.prediction
        if prediction.enabled and token == "status" and not args.strip():
            rows.append(("Prompt suggestions", prediction.unavailable or f"On · {prediction.route}"))
        elif (token == "usage" and prediction.enabled and not prediction.unavailable
              and args.strip().lower() in ("", "run")):
            tally = prediction.tally
            observed = f"{tally.input_tokens:,} in / {tally.output_tokens:,} out · {tally.calls} metered"
            if tally.unmetered_calls:
                observed += f" · {tally.unmetered_calls} unmetered"
            rows.append(("Prompt prediction · this run", observed))
            rows.append(("Prediction budget · USD", await budget_balance(prediction.budget)))
        return rows

    async def _inspect_statistics(self, token: str, args: str) -> None:
        # The foreground handler may be streaming, using the shared console
        # capture, or awaiting an approval. Only append the independent read.
        activity = self._terminal_activity()
        owner = self.turn if activity.current_turn_meter is not None and self.question_form is None else None
        if owner is not None:
            activity = replace(activity, read_from_end=False)
        scope = args.split(maxsplit=1)
        if token == "usage" and scope and scope[0].casefold() == "swarm":
            await self._inspect_swarm_usage(scope[1] if len(scope) == 2 else "", owner=owner)
            return
        title = "Usage" if token == "usage" else status_title(args)
        lines_visible = 8
        transcript_report = None
        try:
            parts = args.split()
            if token != "usage" and len(parts) >= 2 and parts[0].casefold() == "attempts" and parts[1] == "--turn":
                await self._open_attempt_history(parts[1:])
                return
            rows = await self._statistics_rows(token, args, activity=activity)
            if any(name == "Dispatch timing" for name, _ in rows):
                lines_visible = 9
        except ValueError as exc:
            report, report_status = str(exc), TranscriptStatus.FAILED
        except Exception:
            report, report_status = "Could not read local statistics.", TranscriptStatus.FAILED
        else:
            live = self._owns_live_report(owner)
            transcript_rows = _statistics_transcript_rows(rows, token, activity)
            if live and (not scope or (token == "usage" and len(scope) == 1 and scope[0].casefold() in {"run", "last"})):
                labels = {name for name, _ in rows}
                run_counts = ("This run · Lite calls", "This run · side questions") if token == "usage" else ()
                if token == "usage" and args.strip().casefold() == "last":
                    tool_summary = ("Local tool calls", "Shell feedback offload", "File feedback offload")
                    spending = ("Current recorded turn", "Saved model steps")
                    hold_prefix = "Turn · "
                    if "Turn spending · USD" in labels:
                        lines_visible = 9
                else:
                    tool_summary = ()
                    spending = ("Workspace spending · USD",)
                    hold_prefix = "Workspace · "
                check_summary = ("Required shell check", *tool_summary)
                request_summary = ("Model request", "Dispatch timing", "First visible text") if token == "status" else ()
                funds = (*spending, *(name for name, _ in rows if name.startswith(hold_prefix)))
                if token == "status":
                    status_spending = ("Current provider attempt", *funds)
                    provider_details = ("Provider recovery",)
                else:
                    status_spending = ()
                    provider_details = ("Current provider attempt", "Provider recovery", *funds)
                lines_visible += sum(name in labels for name in check_summary)
                priority = {name: order for order, name in enumerate((
                    "Activity", *check_summary, *request_summary,
                    "Recorded route" if "Recorded route" in labels else "Model route",
                    *status_spending,
                    "Provider-reported fees", "This run · provider-reported fees", "Current turn · provider-reported fees",
                    "Recorded input / output", "This run · token sources", "This run · cache read", "This run · reasoning output",
                    "This run · input / output", *run_counts, "This run · Darwin input / output", "Model requests",
                    "Provider capacity", *provider_details,
                    "Turn spending · USD",
                ))}
                rows.sort(key=lambda row: priority.get(row[0], len(priority)))
            if live:
                transcript_report = "\n".join([title, *(f"{name} · {value}" for name, value in transcript_rows)])
            else:
                rows = transcript_rows
            lines = [title, *(f"{name} · {value}" for name, value in rows)]
            report, report_status = "\n".join(lines), TranscriptStatus.COMPLETE
        self._show_report(report, report_status, lines=lines_visible, owner=owner, transcript=transcript_report)

    async def _open_attempt_history(self, terms):
        from wairu.sessions.journal import default_journal
        from wairu.sessions.recorded_provider import parse_turn_attempt_options, read_turn_attempts
        from wairu.sessions.tool_inventory_receipts import read_tool_inventory
        from wairu.tui.attempt_history import AttemptHistoryView

        parent = self.session.get_session_info().get("session_id")
        options = parse_turn_attempt_options(terms)
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        turn_id = options["turn_id"]

        async def read(before):
            return await asyncio.to_thread(read_turn_attempts, journal, workspace, turn_id, parent=parent,
                                           limit=options.get("limit", 12), before=before, include_headless=True)

        async def tools(sequence):
            return await asyncio.to_thread(read_tool_inventory, journal, workspace, turn_id, sequence)

        before = options.get("before")
        view = AttemptHistoryView(await read(before), before, read, tools, self._close_attempt_history, return_to="Chat")
        self._mount_view(view, view.selection if view.requests else view.body)
        self.attempt_history = view

    def _close_attempt_history(self):
        if self.attempt_history is not None and self.surface.tree is not None:
            self._unmount_view(self.attempt_history)
            self.attempt_history = None

    async def _inspect_context(self, args: str) -> None:
        try:
            report = await self.session.inspect_context(args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            self._show_report(report)

    async def _inspect_turn_recovery(self, token: str, args: str) -> None:
        try:
            report = await self.session.turn_recovery.command(token, args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
        else:
            self._show_report(report)

    async def _open_recovery(self, *, route_change=False):
        from wairu.tui.recovery_view import DarwinRecoveryView, RecoveryView

        try:
            recovery = self.session.turn_recovery
            if darwin := await recovery.inspect_darwin():
                if route_change:
                    self._show_report(darwin.details)
                elif not self._closing:
                    view = DarwinRecoveryView(recovery, darwin, can_change=self._can_change_recovery,
                                              resume=self._resume_from_darwin_recovery, close=self._close_recovery)
                    self._mount_view(view, view.selection)
                    self.recovery_view = view
                return
            if report := await recovery.darwin_command("recovery", ""):
                self._show_report(report)
                return
            snapshot, review = await recovery.inspect()
            if not self._closing:
                restore = None if getattr(self.session, "recorded_pool_name", None) else self._archive_and_pick_route
                view = RecoveryView(recovery, snapshot, review, can_change=self._can_change_recovery,
                                    resume=self._resume_from_recovery, close=self._close_recovery, restore_draft=restore)
                if route_change:
                    if not self._can_change_recovery():
                        raise ValueError("Wait for the active turn before reviewing a model change.")
                    await view.preview_route_change()
                if self._closing:
                    return
                self._mount_view(view, view.selection)
                self.recovery_view = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(plain_output(str(exc)), TranscriptStatus.FAILED)

    def _can_change_recovery(self):
        return (not self._closing and (self.turn is None or self.turn.done())
                and (self.pending is None or self.pending.done())
                and (self.pending_question is None or self.pending_question[1].done())
                and not self._queue_busy())

    async def _resume_from_darwin_recovery(self, review, action):
        if self._staged_images():
            raise ValueError("Clear staged images with /image clear before reopening this turn.")
        self._finish_recovery(self.recovery_view)
        self._start_foreground_chat(self._apply_darwin_recovery, review, action)

    async def _apply_darwin_recovery(self, review, action):
        response = await self.session.turn_recovery.apply_darwin(review, action)
        return self.session.present_darwin_recovery_reply(response)

    async def _resume_from_recovery(self, review, *, authorize_resend=False):
        if self._staged_images():
            raise ValueError("Clear staged images with /image clear before reopening this turn.")
        draft = self.composer.value
        skill_prompt = draft.casefold().split(maxsplit=2)[:2] == ["/skills", "use"]
        keep_draft = skill_prompt or not draft.lstrip().startswith("/")
        message = await self.session.turn_recovery.resume(review, draft=draft if keep_draft else "",
                                                          authorize_resend=authorize_resend)
        if message is None:
            self.app.stop(reason="reopen saved turn")
        return message

    async def _archive_and_pick_route(self, review):
        view = self.recovery_view
        if self.composer.value or self._staged_images():
            raise ValueError("Clear the current draft or save it before restoring the original prompt.")
        detail, draft = await self.session.turn_recovery.archive_for_draft(review)
        if self._closing or self.recovery_view is not view:
            return
        self._finish_recovery(view)
        self._show_report(f"{detail}\nRestore the original draft again with /recovery draft {review.turn_id}.")
        if self.composer.value or self._staged_images() or not self.composer.paste(draft.prompt):
            self.notices.waiting("The original draft is still available in the archived turn.")
            return
        if draft.images:
            self.session.append_prepared_draft_images(draft.images)
        self._open_route_picker(vision_required=bool(draft.images), draft=draft.prompt)

    async def _stage_archived_prompt(self, submitted, turn_id, done):
        try:
            draft = await self.session.turn_recovery.archived_draft(turn_id)
            if self._closing or self.composer.value != submitted or not self.composer.submission_pending or self._staged_images():
                raise ValueError("Clear staged images or finish the current draft before restoring this prompt.")
            self.composer.select_all()
            if not self.composer.paste(draft.prompt):
                self.composer.clear_selection()
                raise ValueError("The archived prompt exceeds the draft limits.")
            if draft.images:
                self.session.append_prepared_draft_images(draft.images)
        except (OSError, ValueError, sqlite3.Error) as exc:
            done(False, str(exc))
        else:
            done(True, "")
            label = f" with {len(draft.images)} image(s)" if draft.images else ""
            self.notices.announce(f"Original prompt restored{label} · Enter sends")

    def _close_recovery(self):
        asyncio.get_running_loop().call_soon(self._finish_recovery, self.recovery_view)

    def _finish_recovery(self, view):
        if view is not None and self.recovery_view is view and self.surface.tree is not None:
            self.recovery_view = None
            self._unmount_view(view)

    async def _inspect_tower(self, args: str) -> None:
        from wairu.repl.commands import _escape_terminal_controls

        try:
            report = await asyncio.to_thread(tower_report, args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._show_report(_escape_terminal_controls(str(exc)), TranscriptStatus.FAILED)
        else:
            self._show_report(_escape_terminal_controls(report))

    async def _inspect_plan(self) -> None:
        from wairu.repl.commands import _escape_terminal_controls

        try:
            report = await self.session.review_session_plan("show")
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._show_report(_escape_terminal_controls(str(exc)), TranscriptStatus.FAILED)
        else:
            self._show_report(_escape_terminal_controls(report))

    async def _inspect_tools(self, args: str) -> None:
        from wairu.repl.commands import _escape_terminal_controls
        from wairu.repl.tool_inventory import inventory_report

        try:
            fields = args.split()
            if fields and fields[0].casefold() == "live":
                self._open_live_shell_output(fields[1:])
                return
            if [field.casefold() for field in fields[:2]] == ["checks", "pick"]:
                if len(fields) > 3:
                    raise ValueError("Use /tools checks pick [TURN].")
                await self._open_shell_checks(fields[2] if len(fields) == 3 else None)
                return
            if fields and fields[0].casefold() == "output":
                if len(fields) <= 2:
                    await self._open_tool_output(fields[1] if len(fields) == 2 else None)
                    return
                from wairu.sessions.turn_checks import tool_output_report

                report = await tool_output_report(self.session.session_id, " ".join(fields[1:]))
            else:
                report = await asyncio.to_thread(inventory_report, self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(_escape_terminal_controls(str(exc)), TranscriptStatus.FAILED)
        else:
            self._show_report(_escape_terminal_controls(report))

    async def _open_tool_output(self, turn_id):
        from wairu.sessions.turn_checks import tool_output_access

        if self._inspection_open():
            raise ValueError("Close the current inspection before opening tool output.")
        access = await asyncio.to_thread(tool_output_access, self.session.session_id, turn_id)
        await self._open_artifact_browser(access)

    async def _open_shell_checks(self, turn_id):
        from wairu.sessions.turn_checks import shell_check_snapshot
        from wairu.tui.shell_checks import ShellCheckBrowser

        snapshot = await asyncio.to_thread(shell_check_snapshot, self.session.session_id, turn_id)
        if not self._closing:
            view = ShellCheckBrowser(snapshot, self._open_check_output, self._close_shell_checks)
            self._mount_view(view, view.selection)
            self.shell_checks = view

    def _close_shell_checks(self):
        if self.shell_checks is not None and self.artifact_browser is None and self.surface.tree is not None:
            self._unmount_view(self.shell_checks)
            self.shell_checks = None

    async def _open_check_output(self, view, receipts):
        from wairu.host.artifact_access import ArtifactAccess
        from wairu.sessions.turn_checks import shell_check_output_catalog

        snapshot = view.snapshot
        catalog = await asyncio.to_thread(shell_check_output_catalog, snapshot, receipts)
        if self._closing or self.shell_checks is not view or self.artifact_browser is not None:
            return
        access = ArtifactAccess(snapshot["workspace"], "turn", snapshot["turn_id"])
        self._mount_artifact_browser(access, catalog, covered=view)

    async def _inspect_artifacts(self, args):
        from wairu.host.artifact_access import ArtifactAccess
        from wairu.repl.artifact_commands import artifact_command_report, parse_artifact_command
        from wairu.repl.commands import _escape_terminal_controls
        from wairu.sessions.produced_artifacts import produced_catalog_page
        from wairu.tui.artifact_browser import ArtifactLibrary

        try:
            kind, before, catalog, artifact, offset = parse_artifact_command(args)
            workspace = str(Path.cwd().resolve())
            if artifact is not None:
                report = await artifact_command_report(kind, before, catalog, artifact, offset)
                self._show_report(_escape_terminal_controls(report))
            elif catalog is not None:
                await self._open_artifact_browser(ArtifactAccess(workspace, kind, catalog))
            else:
                journal = default_journal()

                async def read_page(cursor):
                    return await asyncio.to_thread(produced_catalog_page, journal, workspace, kind=kind, before=cursor)

                async def open_catalog(library, row):
                    access = ArtifactAccess(workspace, row["kind"], row["catalog_id"])
                    await self._open_artifact_browser(access, library=library)

                page = await read_page(before)
                if not self._closing:
                    view = ArtifactLibrary(page, before, read_page, open_catalog, self._close_artifact_library)
                    self._mount_view(view, view.selection)
                    self.artifact_library = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(_escape_terminal_controls(str(exc)), TranscriptStatus.FAILED)

    def _open_live_shell_output(self, streams):
        from wairu.tui.shell_checks import LiveShellOutputView

        if len(streams) > 1 or (streams and streams[0].casefold() not in {"stdout", "stderr"}):
            raise ValueError("Use /tools live [stdout|stderr].")
        if self._inspection_open():
            raise ValueError("Close the current inspection before opening live shell output.")
        capture = self._shell_capture
        if capture is None or capture.finished:
            hint = f" Use /jobs follow {self.foreground_job_id} for this shell job." if self.foreground_job_id else " Use /tools checks for recorded results."
            raise ValueError("No approved local shell command is running in this terminal." + hint)
        view = LiveShellOutputView(capture, streams[0].casefold() if streams else "stdout", self._close_live_shell_output)
        self._mount_view(view, view.body)
        self.live_shell_output = view

    def _close_live_shell_output(self):
        if self.live_shell_output is not None and self.surface.tree is not None:
            self._unmount_view(self.live_shell_output)
            self.live_shell_output = None

    def _close_artifact_library(self, view):
        asyncio.get_running_loop().call_soon(self._finish_artifact_library, view)

    def _finish_artifact_library(self, view):
        if self.artifact_library is view and self.artifact_browser is None and self.surface.tree is not None:
            self.artifact_library = None
            self._unmount_view(view)

    async def _open_artifact_browser(self, access, *, library=None):
        catalog = await access.catalog()
        if not self._closing and (library is None or self.artifact_library is library):
            self._mount_artifact_browser(access, catalog, covered=library)

    def _mount_artifact_browser(self, access, catalog, *, covered=None):
        from wairu.tui.artifact_browser import ArtifactBrowser

        def close():
            asyncio.get_running_loop().call_soon(self._close_artifact_browser, view, covered)

        view = ArtifactBrowser(access, catalog, close)
        self._mount_view(view, view.selection, covered=covered)
        self.artifact_browser = view

    def _close_artifact_browser(self, view, covered):
        if self.artifact_browser is view and self.surface.tree is not None:
            self.artifact_browser = None
            if covered is None:
                self._unmount_view(view)
            else:
                tree = self.surface.tree
                covered.set_visibility(Visibility.VISIBLE)
                tree.focus_manager.request_focus(covered.selection, "return-from-artifacts")
                tree.unmount(view.identifier)
                self._show_top_view()

    def _tower_report(self, text: str, status=TranscriptStatus.COMPLETE) -> None:
        from wairu.repl.commands import _escape_terminal_controls

        self._defer_report(_escape_terminal_controls(text), status, "Tower updates · /tower batches")

    def _defer_report(self, text: str, status: TranscriptStatus, label: str) -> None:
        if self._closing:
            return
        if len(self._deferred_reports) == self._deferred_reports.maxlen:
            self._omitted_reports[self._deferred_reports[0][2]] += 1
        self._deferred_reports.append((text, status, label))
        self._flush_deferred_reports()

    def _flush_deferred_reports(self) -> None:
        if self._closing or self.streaming_block is not None or self.pending is not None or self.pending_question:
            return
        for label, count in self._omitted_reports.items():
            self._append(TranscriptRole.SYSTEM, f"{count} earlier {label}")
        self._omitted_reports.clear()
        while self._deferred_reports:
            text, status, _ = self._deferred_reports.popleft()
            self._append(TranscriptRole.SYSTEM, text, status)

    async def _run_tower(self, args: str) -> None:
        progress_notice = None

        def progress(text: str) -> None:
            nonlocal progress_notice
            if not self._closing and progress_notice is None:
                progress_notice = self.notices.announce("Tower progress · /tower batches")
            self._tower_report(text)

        try:
            report = await run_tower(args, self.session.config_path, progress)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.notices.resolved(progress_notice)
            self.notices.announce("Tower operation failed · /tower batches", NotificationSeverity.ERROR)
            self._tower_report(str(exc), TranscriptStatus.FAILED)
        else:
            self.notices.resolved(progress_notice)
            self.notices.announce("Tower report ready · /tower batches")
            self._tower_report(report)

    async def _inspect_turn_diff(self, args, *, worktree=False):
        from wairu.sessions.turn_diff import format_turn_diff, read_turn_diff, turn_diff_command
        from wairu.sessions.workspace_diff import format_workspace_diff, workspace_diff_command, worktree_diff_command
        from wairu.tui.turn_diff_view import TurnDiffView

        workspace = Path.cwd().resolve()
        parent = self.session.session_id
        try:
            fields = args.split(maxsplit=1)
            if worktree:
                from wairu.repl.worktree_commands import land_worktree_diff

                report, read = await worktree_diff_command(args)
                formatter = format_workspace_diff
                land = partial(land_worktree_diff, workspace, report["assignment"], report["candidate"])
                view_options = {"title": "Worktree candidate", "review": self._council_from_worktree_diff, "land": land}
            elif fields and fields[0].casefold() == "workspace":
                report, read = await workspace_diff_command(fields[1] if len(fields) > 1 else "")
                formatter = format_workspace_diff
                view_options = {"title": "Workspace Git changes"}
            else:
                report = await asyncio.to_thread(turn_diff_command, parent, args)
                read = partial(read_turn_diff, default_journal(), str(workspace), report["turn_id"], parent=parent)
                formatter = partial(format_turn_diff, workspace=workspace)
                undo = getattr(getattr(self.session, "_tool_dispatcher", None), "undo_patch_at", None)
                view_options = {"undo": partial(undo, report["turn_id"])} if callable(undo) else {}
            if self._closing:
                return
            if ((report["selected"] is None and not report.get("landing_pending")) or self.streaming_block is not None
                    or (self.turn is not None and not self.turn.done())
                    or (self.pending is not None and not self.pending.done())):
                self._show_report(formatter(report))
                return
            view = TurnDiffView(report, workspace, read, self._close_turn_diff, formatter=formatter, **view_options)
            self._mount_view(view, view.list if report["selected"] is not None else view.detail)
            self.turn_diff_view = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)

    def _close_turn_diff(self, view):
        if self.turn_diff_view is view and self.surface.tree is not None:
            self.turn_diff_view = None
            self._unmount_view(view)

    def _council_from_worktree_diff(self, view):
        if (self.turn_diff_view is not view or self._closing
                or (self.inspection is not None and not self.inspection.done())):
            return
        base, head = view.report["candidate"]
        args = shlex.join(["--worktree", view.report["assignment"], "--base", base, "--head", head])
        self.inspection = asyncio.create_task(self._open_picker(draft_args=args, from_worktree=view))

    def _owns_live_report(self, owner: asyncio.Task | None) -> bool:
        return owner is not None and owner is self.turn and not owner.done() and self.question_form is None

    def _show_report(
        self, report: str, status: TranscriptStatus = TranscriptStatus.COMPLETE, *, lines=8,
        owner: asyncio.Task | None = None, transcript: str | None = None,
    ) -> None:
        if owner is None:
            current = self._stream_report
            if current is not None and self._owns_live_report(current.owner):
                owner = current.owner
            inline = self.streaming_block is not None or owner is not None
        else:
            inline = self._owns_live_report(owner)
        text = report if transcript is None else transcript
        if not inline:
            if self.streaming_block is not None:
                # AVUI appends chunks only to the last transcript block.
                self._defer_report(text, status, "inspection reports")
            else:
                self._append(TranscriptRole.SYSTEM, text, status)
            return
        # Keep active tool output and answer chunks independent of the inspection.
        self._stream_report = _InlineReport(text, status, owner)
        self._show_inline(f"Esc hides · Tab to scroll\n{report}", lines=lines)

    def _show_inline(self, text: str, *, lines: int) -> None:
        self.inline_view.set_text(text)
        self.inline_view.scroll_to_line(0)
        self.inline_view.set_visibility(Visibility.VISIBLE)
        self._inline_lines = lines
        self._layout_chat()

    def _hide_inline(self) -> None:
        tree = self.inline_view.tree
        if tree is not None and tree.focused_widget is self.inline_view:
            tree.focus_manager.request_focus(self.composer, "close-inline-details")
        self.inline_view.set_text("")
        self.inline_view.set_visibility(Visibility.HIDDEN)
        self._inline_lines = 0
        self._layout_chat()

    def _close_stream_report(self) -> None:
        self._stream_report = None
        self._hide_inline()

    async def _inspect_swarm_board(self, arguments) -> None:
        from wairu.host.swarm_board_access import LocalBoardAccess
        from wairu.tui.swarm_board import SwarmBoardView

        swarm = getattr(self.session, "_swarm", None)
        try:
            if not swarm or len(arguments) != 1:
                raise ValueError("Use /swarm board ID in a Lite session")
            access = LocalBoardAccess(swarm.journal, str(Path.cwd().resolve()), swarm.dispatcher.session_id, arguments[0])
            board = SwarmBoardView(access, self._close_swarm_board)
            board.show(await access.snapshot())
            self._mount_view(board, board.graph)
            self.swarm_board = board
            if self.pending is not None:
                board.attention.set_text("Chat needs approval · Esc returns to chat")
            elif self.pending_question is not None:
                board.attention.set_text("Chat needs an answer · Esc returns to chat")
            board.start()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._append(TranscriptRole.SYSTEM, str(exc), TranscriptStatus.FAILED)

    def _close_swarm_board(self):
        if self.swarm_board is not None and self.inspection is not None and self.inspection.done():
            self.inspection = asyncio.create_task(self._finish_swarm_board(self.swarm_board))

    async def _finish_swarm_board(self, board):
        await board.shutdown()
        if self.swarm_board is board and self.surface.tree is not None:
            self.swarm_board = None
            self._unmount_view(board)

    def _present_council_preview(self, report: dict, draft: str, submitted: str) -> str:
        from wairu.sessions.spending import format_usd
        from wairu.sessions.worktree_advice import worktree_council_summary
        from wairu.tui.council_picker import council_generation_lines

        roster = report["roster_preview"]
        evidence = report.get("evidence_preview", {})
        ceiling = roster["one_attempt_total_nusd"]
        price = "unknown" if ceiling is None else format_usd(ceiling)
        lines = [
            "Council evidence preview" if evidence else "Council roster preview",
            json.dumps(report["question"], ensure_ascii=True),
            "Options · " + ", ".join(json.dumps(option, ensure_ascii=True) for option in report["options"]),
            f"Up to {roster['max_model_calls']} calls · one attempt per call · {price}",
        ]
        lines.extend(council_generation_lines(roster.get("generation_policy", {})))
        if swarm := evidence.get("swarm"):
            passages_only = report.get("swarm_passages_only", False)
            if passages_only:
                lines.append("Swarm report delivery · checked excerpts only")
            if edit := swarm.get("edit"):
                lines.append(f"All voters · worker {edit['member']}@{edit['generation']} · result #{edit['receipt']}"
                             f" · operation {edit['operation']} · {edit['state']}")
                lines.extend(f"  {file['path']} · {file['state']}" for file in edit["files"])
            elif draft_evidence := swarm.get("draft"):
                from wairu.sessions.council_swarm_draft import format_draft_review

                lines.extend(format_draft_review(draft_evidence))
            else:
                for source in swarm.get("sources") or [swarm]:
                    members = ", ".join(
                        f"{row['id'].rsplit('/', 1)[-1]} ({row['state']}, result #{row['result_sequence']})"
                        if "result_sequence" in row else f"{row['id'].rsplit('/', 1)[-1]} ({row['state']})"
                        for row in swarm["members"]
                        if "sources" not in swarm or row["id"].partition("/")[0] == source["batch_id"]
                    )
                    audience = "Selected" if passages_only else "All voters"
                    lines.append(f"{audience} · swarm {source['batch_id']} through #{source['through_seq']} · members {members}")
            if swarm.get("blind"):
                lines.append("Blind findings · separate order per seat · attribution in the saved memo")
        if worktree := evidence.get("worktree"):
            lines.extend(worktree_council_summary(worktree))
        sources = evidence.get("sources") or {}
        if commit := sources.get("commit"):
            lines.append(f"Git · {commit}")
        if index := sources.get("index"):
            lines.append(f"Index · {index['id']}")
        for seat in roster["seats"]:
            route = f"pool:{seat['pool_name']}" if seat.get("pool_name") else f"{seat['instance']}/{seat['model']}"
            lines.append(f"{seat['name']} · {route}")
            for entry_id in sources.get("seats", {}).get(seat["name"], []):
                row = sources["entries"][entry_id]
                path = json.dumps(row["source"], ensure_ascii=True)
                lines.append(f"  {row['origin']} {path} · bytes [{row['start']}, {row['end']})")

        current = self.composer.value
        if current in ("", submitted) and not self._closing:
            self.composer.set_text(draft)
            if self.composer.value == draft:
                lines.append("Pinned council draft ready. Enter sends it.")
            else:
                self.composer.set_text(current)
                lines.append("The pinned command exceeds the composer limits. Preview and run it from the CLI.")
        else:
            lines.append("Your current draft is intact. Recall the preview command to stage the pinned run.")
        return "\n".join(lines)

    async def _council(self, command: str, picker=None) -> None:
        from wairu.cli.commands.council import CouncilEvidenceChanged, council_command
        from wairu.sessions.council import CouncilRosterChanged

        try:
            parts = command.split(maxsplit=1)
            text = await council_command(
                self.session, parts[1] if len(parts) == 2 else "",
                on_run_preview=lambda report, draft: self._present_council_preview(report, draft, command),
                on_retry_review=lambda report: self._open_council_retry(report, command),
                on_discussion=lambda draft: self._stage_council_discussion(draft, command),
                on_archive_proposal=lambda draft: self._stage_council_archive_proposal(draft, command),
            )
            if text:
                self._show_report(text)
        except (CouncilRosterChanged, CouncilEvidenceChanged) as exc:
            if picker is not None:
                await self._open_picker(picker, exc)
            self.error(str(exc))
        except Exception as exc:
            self._show_report(f"Council command failed. {exc}", TranscriptStatus.FAILED)

    def _stage_council_archive_proposal(self, draft, submitted):
        current = self.composer.value
        if not self._closing and current in ("", submitted):
            self.composer.set_text(draft)
            if self.composer.value == draft:
                self.composer.move_document_edge(True)
                return "Archived Council grant ready. Enter enables it."
            self.composer.set_text(current)
        return f"Run the reviewed command to enable this grant.\n{draft}"

    def _stage_council_discussion(self, draft, submitted):
        current = self.composer.value
        if self._closing or current not in ("", submitted):
            return "Your draft changed. Run /council discuss again to stage the memo."
        self.composer.set_text(draft)
        if self.composer.value != draft:
            self.composer.set_text(current)
            return "The council discussion exceeds the composer limits."
        self.composer.move_document_edge(True)
        return "Council discussion added to the draft · Enter sends"

    def _open_council_followups(self, history, memo):
        asyncio.get_running_loop().call_soon(self._open_council_desk, memo["source"]["id"], "polls", history)

    def _open_council_desk(self, parent, tab, history=None):
        from wairu.tui.council_desk import CouncilDesk

        if self._closing or self.stage is None or self.council_desk is not None:
            return
        if history is None:
            if self._inspection_open():
                return
        elif (self.council_history is not history or not history.memo
              or history.memo["source"]["id"] != parent or self.surface.children[-1] is not history):
            return
        view = CouncilDesk(self.session, parent, tab, self._close_council_desk)
        self._mount_view(view, view.choices, covered=history)
        self.council_desk = view

    def _close_council_desk(self, view, command):
        tree, history = self.surface.tree, self.council_history
        if self._closing or tree is None or self.council_desk is not view:
            return
        if command is not None:
            if view.mode != "preview" or command != view.command or str(Path.cwd().resolve()) != view.workspace:
                view.hint.set_text("Review expired. Open the poll again.")
                return
            if self.composer.value or self.composer.submission_pending or self.composer.editor_active:
                view.hint.set_text("Draft preserved. Clear your composer before staging a poll.")
                return
            self.composer.set_text(command)
            if self.composer.value != command:
                self.composer.set_text("")
                view.hint.set_text("Command exceeds composer limits. Shorten the poll.")
                return
            self.composer.move_document_edge(True)
        self.council_desk = None
        if history is None:
            self._unmount_view(view)
        else:
            tree.unmount(view.identifier)
            self._show_top_view()
            history.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(history.selection, "return-to-council-memo")
            if command is not None:
                self._close_council_history(history, None)
        if command is not None:
            self.notices.announce("Poll staged · review then Enter to launch")

    def _open_council_history_from_draft(self):
        if self._closing or self._inspection_open() or self.composer.submission_pending or self.composer.editor_active:
            return
        if self.composer.value.lstrip().startswith("/"):
            self.notices.waiting("Use a chat draft before adding a council decision.")
            return
        if self.inspection is None or self.inspection.done():
            self.inspection = asyncio.create_task(self._open_council_history())

    async def _open_council_history(self, *, whole_workspace=False):
        from wairu.sessions.council_ballot_audit import read_ballot_audits
        from wairu.sessions.council_comparison import read_council_comparison
        from wairu.sessions.council_history import read_council_decision_page
        from wairu.sessions.council_memo import read_council_memo
        from wairu.sessions.council_plan import council_plan
        from wairu.sessions.session_plans import change_plan
        from wairu.tui.council_history import CouncilHistory

        journal, workspace = default_journal(), str(Path.cwd().resolve())
        destination = self.session.session_id
        parent = None if whole_workspace else destination
        can_plan = (getattr(self.session, "_record_coding_turns", False) is True
                    and getattr(self.session, "active_engine", None) == "lite")

        async def read_page(before):
            return await asyncio.to_thread(read_council_decision_page, journal, workspace, parent=parent, before=before)

        async def read_memo(identifier):
            return await asyncio.to_thread(read_council_memo, journal, workspace, identifier)

        async def read_audits(identifier, *, round_number=None):
            return await asyncio.to_thread(read_ballot_audits, journal, workspace, identifier, round_number=round_number)

        async def compare(selections):
            return await asyncio.to_thread(read_council_comparison, journal, workspace, selections)

        def check_plan_destination(view, *, write=False):
            if (self._closing or self.council_history is not view or self.session.session_id != destination
                    or self.session.active_engine != "lite" or self.session._record_coding_turns is not True):
                raise ValueError("The destination conversation changed. Reopen the council memo.")
            if write and self.turn is not None and not self.turn.done():
                raise ValueError("Finish the current turn before changing the session plan.")

        async def preview_plan(view, source, option):
            check_plan_destination(view)
            preview = await asyncio.to_thread(
                council_plan, journal, workspace, destination, source["id"], option=option,
                memo_sha256=source["memo_sha256"],
            )
            if preview["council"]["memo_seq"] != source["memo_seq"]:
                raise ValueError("Council memo changed. Reopen it before staging the plan.")
            return preview

        async def stage_plan(view, preview):
            check_plan_destination(view, write=True)
            source = preview["council"]
            return await asyncio.to_thread(
                council_plan, journal, workspace, destination, source["id"], option=source["option"],
                at=source["memo_seq"], plan_at=preview["plan_at"], memo_sha256=source["memo_sha256"],
            )

        async def accept_plan(view, plan):
            check_plan_destination(view, write=True)
            return await asyncio.to_thread(
                change_plan, journal, workspace, destination, "accept",
                revision=plan["revision"], digest=plan["digest"],
            )

        def close(view, memo=None):
            asyncio.get_running_loop().call_soon(self._close_council_history, view, memo)

        def reuse_roster(view, memo):
            if self.turn is not None and not self.turn.done():
                view.hint.set_text("Finish the current turn before reusing a council roster.")
            elif self.inspection is None or self.inspection.done():
                self.inspection = asyncio.create_task(self._open_picker(from_history=(view, memo)))

        def open_evidence(view, memo, number):
            if self.inspection is None or self.inspection.done():
                args = shlex.join(["inspect", memo["source"]["id"], "--sealed-sources", "--round", str(number)])
                self.inspection = asyncio.create_task(self._open_evidence(args, from_history=(view, memo)))

        try:
            page = await read_page(None)
            if not self._closing:
                view = CouncilHistory(
                    page, scope="workspace" if whole_workspace else "conversation",
                    read_page=read_page, read_memo=read_memo, compare=compare, add_to_draft=close, close=close,
                    preview_plan=preview_plan if can_plan else None,
                    stage_plan=stage_plan if can_plan else None, accept_plan=accept_plan if can_plan else None,
                    reuse_roster=reuse_roster, open_evidence=open_evidence, read_audits=read_audits,
                    open_followups=self._open_council_followups if self.stage is not None else None,
                )
                self._mount_view(view, view.selection)
                self.council_history = view
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)

    def _close_council_history(self, view, memo):
        if self._closing or self.council_history is not view or self.surface.tree is None:
            return
        if memo is not None:
            added, message = self._add_council_to_draft(memo)
            if not added:
                view.hint.set_text(message)
                return
        self.council_history = None
        self._unmount_view(view)
        if memo is not None:
            self.notices.announce(message)

    def _open_recent_council_draft(self):
        if self._closing or self._inspection_open() or self.composer.submission_pending or self.composer.editor_active:
            return
        if self.composer.value.lstrip().startswith("/"):
            self.notices.waiting("Use a chat draft before adding a council decision.")
            return
        if self.inspection is None or self.inspection.done():
            self.inspection = asyncio.create_task(self._append_recent_council(self._clipboard_draft()))

    def _open_council_from_draft(self):
        if self._closing or self._inspection_open():
            return
        if (self._queue_busy() or self.composer.submission_pending or self.composer.editor_active
                or (self.turn is not None and not self.turn.done())
                or (self.inspection is not None and not self.inspection.done())):
            self.notices.waiting("Wait for the current action before opening a council")
            return
        draft = self._clipboard_draft()
        question = draft[0].strip()
        if question.startswith("/"):
            self.notices.waiting("Use a chat draft as the council question.")
            return
        args = f"--question={shlex.quote(question)}" if question else None
        self.inspection = asyncio.create_task(self._open_picker(draft_args=args, chat_draft=draft))

    async def _append_recent_council(self, draft):
        from wairu.sessions.council_memo import read_council_memo

        try:
            memo = await asyncio.to_thread(
                read_council_memo, default_journal(), str(Path.cwd().resolve()), "latest",
                conversation=self.session.session_id,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._show_report(str(exc), TranscriptStatus.FAILED)
            return
        if not self._same_paste_draft(draft):
            self.notices.waiting("Draft changed while opening the council. Press F4 again.")
            return
        added, message = self._add_council_to_draft(memo)
        (self.notices.announce if added else self.notices.waiting)(message)

    def _add_council_to_draft(self, memo):
        from wairu.sessions.council_memo import format_council_discussion, quote_council_decision

        draft = self.composer.value
        if self.composer.submission_pending or draft.lstrip().startswith("/"):
            return False, "Use a chat draft before adding a council decision."
        text = quote_council_decision(memo) if draft.strip() else format_council_discussion(memo)
        if text in draft:
            return True, "This council is already in the draft."
        if not self._append_draft_text(text):
            return False, "The council discussion exceeds the composer limits."
        return True, "Council discussion added to the draft · Enter sends"

    def _open_council_retry(self, report, submitted):
        from wairu.tui.council_retry_view import CouncilRetryView

        if self._closing:
            return ""

        def close(command):
            asyncio.get_running_loop().call_soon(self._finish_council_retry, view, command, submitted)

        view = CouncilRetryView(report, close)
        self._mount_view(view, view.selection)
        self.council_retry_view = view
        return ""

    def _finish_council_retry(self, view, command, submitted):
        if self.council_retry_view is not view or self.surface.tree is None:
            return
        self.council_retry_view = None
        self._unmount_view(view)
        if command is None:
            return
        current = self.composer.value
        if current in ("", submitted):
            self.composer.set_text(command)
            if self.composer.value == command:
                self._show_report("Council retry ready. Enter sends it.")
                return
            self.composer.set_text(current)
        self._show_report(f"Prepared council retry\n{command}")

    async def _run_prompt_recipe(self, ritual_id: str) -> None:
        prior_status = self.status.text
        status = "Inspecting recipe · /cancel"
        self.status.set_text(status)
        try:
            recipe = await asyncio.to_thread(prepare_recipe, self.session, ritual_id)
            plan = recipe.describe()
            if not recipe.plan.ok:
                self.error(f"{recipe.heading}\n{plan}\nCannot run this recipe with missing spells.")
                return
            if self._inspection_open():
                raise RecipeError("Close the current view to review the recipe.")
            status = "Review recipe · Tab selects · Esc cancels"
            self.status.set_text(status)
            if not await self._review_prompt_recipe(recipe.heading, plan):
                self._append(TranscriptRole.SYSTEM, "Recipe run cancelled", TranscriptStatus.CANCELLED)
                return
            status = "Rendering recipe · /cancel"
            self.status.set_text(status)
            self._show_report(await asyncio.to_thread(recipe.render))
        except asyncio.CancelledError:
            if not self._closing:
                self._append(TranscriptRole.SYSTEM, "Recipe run cancelled", TranscriptStatus.CANCELLED)
            raise
        except RecipeError as exc:
            self.error(skill_text(str(exc)))
        finally:
            if self.status.text == status:
                self.status.set_text(prior_status)

    async def _review_prompt_recipe(self, heading: str, plan: str) -> bool:
        decision = asyncio.get_running_loop().create_future()

        def closed(result):
            if not decision.done():
                decision.set_result(result.action_index == 1)

        self.recipe_review.set_title(heading)
        self.recipe_review.set_body(plan[:256])
        self.recipe_plan.set_text(plan)
        self.recipe_plan.scroll_to_line(0)
        self.recipe_review.set_close_callback(closed)
        try:
            if not self.recipe_review.open():
                raise RecipeError("Could not open the recipe review.")
            return await decision
        finally:
            self.recipe_review.set_close_callback(None)
            if self.recipe_review.is_open:
                self.recipe_review.cancel()
            self.recipe_plan.set_text("")

    async def _review_findings(self, args) -> bool:
        from wairu.repl.findings_commands import prepare_findings_request

        try:
            prompt, contract = await asyncio.to_thread(prepare_findings_request, self.session, args)
        except (OSError, ValueError) as exc:
            self._show_report(plain_output(str(exc)), TranscriptStatus.FAILED)
            return False
        self._append(TranscriptRole.USER, prompt)
        return await self.session._chat(prompt, darwin_findings=contract)

    async def _process(self, draft: str, selected_skill: dict | None = None, *, draft_images=None) -> bool | None:
        try:
            if selected_skill is not None:
                return await self.session._chat(draft, selected_skill=selected_skill)
            fields = draft.split(maxsplit=2)
            if [field.casefold() for field in fields[:2]] == ["/participants", "use"]:
                from wairu.repl.participants import participant_main_turn

                return await participant_main_turn(self.session, fields[2] if len(fields) == 3 else "")
            if draft.split(maxsplit=1)[:1] == ["/council"]:
                await self._council(draft)
            elif draft.lstrip().startswith("/"):
                from wairu.repl import commands

                with commands.console.capture() as capture:
                    keep_running = await self.session._command_handler.handle(draft.strip())
                output = Text.from_ansi(capture.get()).plain.strip()
                if fields[0].casefold() == "/engine" and (queue := getattr(self.session, "recorded_followup_queue", None)):
                    try:
                        await self.followups.select_store(queue())
                    except (OSError, ValueError, sqlite3.Error) as exc:
                        self.error(f"Could not save the live follow-up queue: {exc}")
                    else:
                        self._show_followups()
                if output:
                    self._append(TranscriptRole.SYSTEM, output)
                if not keep_running:
                    self.app.stop(reason="operator quit")
            else:
                return await self.session._chat(draft, **({"draft_images": draft_images} if draft_images else {}))
        except asyncio.CancelledError:
            self._settle_stream(TranscriptStatus.CANCELLED)
            self.status.set_text("Turn cancelled")
            raise
        except Exception as exc:
            self.error("Credential command failed." if is_credential_command(draft) else str(exc))
            return False
        finally:
            self.foreground_job_id = None
            self._running_tools.clear()
            if self._darwin_turn is not None and self._darwin_turn[0] is asyncio.current_task():
                if self.followups.opening_image is not None and self._darwin_turn[1].writer.tail:
                    self.followups.settle_image(admitted=True)
                    self._show_followups()
                self._darwin_turn = None
                self._darwin_interrupt = None
            self._settle_stream(TranscriptStatus.COMPLETE)

    def restore_unsent_draft(self, draft: str) -> None:
        if self.followups.opening_image is not None and asyncio.current_task() is self.turn:
            return  # The queue still owns the caption and the images.
        if not self._closing and not self.composer.value and self.composer.paste(draft):
            self.notices.waiting("Draft kept in the composer.")

    def _retry_owner(self, grant="accept_attached_retries"):
        swarm = getattr(self.session, "_swarm", None)
        if (
            swarm is not None
            and getattr(swarm, grant, False) is True
            and swarm.enabled
            and (self.session.active_engine == "lite" or getattr(self.session, "recorded_auto", False) is True)
            and self.picker is None
            and self.recovery_view is None
            and self.council_retry_view is None
            and self.council_history is None
            and self.artifact_browser is None
            and self.artifact_library is None
            and self.shell_checks is None
            and self.live_shell_output is None
            and self.file_picker is None
            and self.route_picker is None
            and self.question_inbox is None
            and self.session_browser is None
            and self.rewind_view is None
            and self.goal_queue is None
            and self.followup_manager is None
            and not self.composer.editor_active
            and not self._ready_followup()
            and not self._queue_busy()
            and (self.turn is None or self.turn.done())
        ):
            return swarm
        return None

    async def _follow_retry_requests(self) -> None:
        last_error = None
        while True:
            await asyncio.sleep(0.5)
            swarm = self._retry_owner()
            wake_owner = self._retry_owner("accept_worker_wakes")
            if swarm is None and wake_owner is None:
                continue
            try:
                request = await swarm.queued_retry() if swarm else None
                wake = await wake_owner.queued_wake() if not request and wake_owner else None
            except Exception as exc:
                if str(exc) != last_error:
                    self.error(f"Could not read swarm requests: {exc}")
                    last_error = str(exc)
                continue
            last_error = None
            if request and self._retry_owner() is swarm:
                self._cancel_prediction()
                self.turn = asyncio.create_task(self._accept_attached_retry(swarm, request))
            elif wake and self._retry_owner("accept_worker_wakes") is wake_owner:
                self._cancel_prediction()
                self.turn = asyncio.create_task(self._accept_worker_wake(wake_owner, wake))

    def goal_idle(self):
        return (
            self._idle_for_prompt()
            and not self.composer.value.strip()
            and not self._staged_images()
            and not self._ready_followup()
        )

    def _idle_for_prompt(self):
        return (
            not self._closing
            and (self.turn is None or self.turn.done())
            and not self._inspection_open()
            and (self.inspection is None or self.inspection.done())
            and (self.pending is None or self.pending.done())
            and (self.pending_question is None or self.pending_question[1].done())
            and not self.composer.submission_pending and not self.composer.editor_active and not self._queue_busy()
        )

    def _can_accept_prompt(self):
        return (
            (getattr(self.session, "accepts_attached_prompts", False) is True
             or getattr(self.session, "accepts_background_replies", False) is True)
            and self._idle_for_prompt()
            and not self._ready_followup()
            and not self.composer.value.strip()
            and not self._staged_images()
        )

    async def _follow_attached_prompts(self):
        from wairu.sessions.background_questions import BackgroundFollowup

        attempted, attempted_at, last_error = None, 0.0, None
        attempted_goal, attempted_goal_at, goal_error = None, 0.0, None
        waiting_goal = None
        verified_checked_at, verified_error = 0.0, None
        while True:
            if self._idle_for_prompt() and (followup := self._ready_followup()) is not None:
                self._start_foreground_chat(self._send_followup, followup, predict=True)
            elif self._can_accept_prompt():
                try:
                    request = await self.session.next_attached_prompt()
                except Exception as exc:
                    if str(exc) != last_error:
                        self.error(f"Could not read attached prompts: {exc}")
                        last_error = str(exc)
                else:
                    last_error = None
                    now = time.monotonic()
                    if request and self._can_accept_prompt() and (
                        request.turn_id != attempted or (isinstance(request, BackgroundFollowup) and now - attempted_at >= 3)
                    ):
                        attempted, attempted_at = request.turn_id, now
                        self._start_foreground_chat(self._accept_attached_prompt, request)
            if (armed_goal := getattr(self.session, "conversation_goal_armed", None)) and self.goal_idle():
                try:
                    round_ = await self.session.next_conversation_goal_round()
                except sqlite3.OperationalError:
                    if waiting_goal != armed_goal:
                        self.system("Conversation goal is waiting for the journal. Wairu will retry.")
                        waiting_goal = armed_goal
                else:
                    waiting_goal = None
                    if round_ is not None and self.goal_idle():
                        self._start_foreground_chat(self.session.run_conversation_goal_round, round_)
            elif getattr(self.session, "accepts_queued_goal_start", False) is True and self.goal_idle():
                try:
                    round_ = await self.session.next_queued_goal_round()
                except (OSError, ValueError, sqlite3.Error) as exc:
                    if str(exc) != goal_error:
                        self.error(f"Could not read the goal queue: {exc}")
                        goal_error = str(exc)
                else:
                    goal_error = None
                    now = time.monotonic()
                    if round_ and self.goal_idle() and (round_ != attempted_goal or now - attempted_goal_at >= 3):
                        attempted_goal, attempted_goal_at = round_, now
                        self._start_foreground_chat(self.session.accept_queued_goal_round, round_)
            now = time.monotonic()
            accept_goal = getattr(self.session, "accept_queued_verified_goal", None)
            if (accept_goal is not None and getattr(self.session, "accepts_attached_prompts", False) is True
                    and self.goal_idle() and now - verified_checked_at >= 1):
                verified_checked_at = now
                try:
                    await accept_goal()
                except (OSError, ValueError, sqlite3.Error) as exc:
                    if str(exc) != verified_error:
                        self.error(f"Could not admit the verified goal request: {exc}")
                        verified_error = str(exc)
                else:
                    verified_error = None
            await asyncio.sleep(0.25)

    async def _send_followup(self, request):
        if self.followups.store is None and (queue := getattr(self.session, "recorded_followup_queue", None)):
            await self.followups.select_store(queue())
            if self.followups.store is not None:
                self._show_followups()
                return None  # Re-read the durable head before sending.
        if self.followups.store is None:
            images = self.followups.live_images(request)
            if images:
                self.session.check_draft_image_route(request.text)
            reserve_image = bool(images and getattr(self.session, "active_engine", None) == "darwin")
            if not await self.followups.take(request, reserve_image=reserve_image):
                return None
            self._show_followups()
            self._append(TranscriptRole.USER, request.text)
            try:
                return await self._process(request.text, draft_images=images)
            finally:
                if self.followups.opening_image is not None:
                    self.followups.settle_image(admitted=False)
                    self._show_followups()
        self._opening_followup = request.turn_id
        try:
            return await self.session.run_recorded_followup(request)
        except StaleFollowup:
            return None  # Refresh and allow the newly selected head to start.
        except asyncio.CancelledError:
            self._settle_stream(TranscriptStatus.CANCELLED)
            self.status.set_text("Turn cancelled")
            raise
        finally:
            self._opening_followup = None
            if self._darwin_turn is not None and self._darwin_turn[0] is asyncio.current_task():
                self._darwin_turn = None
                self._darwin_interrupt = None
            self._settle_stream(TranscriptStatus.COMPLETE)
            await self.followups.update("list")
            self._show_followups()

    async def _follow_question_offers(self):
        if not self._background_enabled():
            return
        through = 0
        while True:
            await asyncio.sleep(1)
            try:
                read = self.session.background_question_store().page
                page = await asyncio.to_thread(read, limit=1)
                boundary = page["through"]
                if boundary == through:
                    continue
                if 0 < through < boundary and page["questions"]:
                    page = await asyncio.to_thread(read, after=through, through=boundary, limit=1)
            except (OSError, ValueError, sqlite3.Error):
                continue
            if not page["questions"] or self.notices.announce("Background question available · F8 questions"):
                through = boundary

    async def _accept_attached_prompt(self, request):
        try:
            return await self.session.accept_attached_prompt(request)
        except asyncio.CancelledError:
            self._settle_stream(TranscriptStatus.CANCELLED)
            self.status.set_text("Turn cancelled")
            raise
        except Exception as exc:
            self.error(str(exc))
            return False
        finally:
            self._settle_stream(TranscriptStatus.COMPLETE)

    async def _accept_worker_wake(self, swarm, request) -> None:
        try:
            result = await swarm.accept_wake(request["id"])
            receipt = result.get("wake", {})
            if receipt.get("destination"):
                self._append(
                    TranscriptRole.SYSTEM,
                    f"Wake {receipt.get('delivery', 'admitted')} · batch {receipt['destination']}",
                )
            elif not result["ok"]:
                self.error(f"Worker wake: {result['error']}")
        except asyncio.CancelledError:
            self.status.set_text("Wake interrupted")
            raise
        except Exception as exc:
            self.error(f"Worker wake: {exc}")

    async def _accept_attached_retry(self, swarm, request) -> None:
        try:
            if request.get("coding_turn"):
                result = await self.session.accept_swarm_retry(request["id"])
            else:
                result = await swarm.accept_retry(request["id"])
            if result.get("retry_pending") or result.get("request", {}).get("state") == "queued":
                return
            receipt = result.get("request", {})
            if receipt.get("state") == "admitted":
                members = ", ".join(map(str, request["members"]))
                outcome = result.get("error") or (
                    "completed" if result["ok"] else "partial" if result.get("members") else "admitted"
                )
                self._append(
                    TranscriptRole.SYSTEM,
                    f"Attached retry · generation {receipt['admitted_generation']} · members {members}"
                    f" · {outcome}",
                )
            elif not result["ok"]:
                self.error(f"Attached retry: {result['error']}")
        except asyncio.CancelledError:
            self.status.set_text("Retry cancelled")
            raise
        except Exception as exc:
            self.error(f"Attached retry: {exc}")

    async def _resume_with_draft(self, draft):
        try:
            return await self.session.resume_recorded_turn()
        finally:
            if draft and not self._closing:
                if not self.composer.value and not self.composer.submission_pending and not self.composer.editor_active:
                    self.composer.set_text(draft)
                else:
                    self.composer.import_history([draft])
                    self.notices.announce("Recovered draft is in prompt history. Press Alt+Up to recall it.")

    async def run(self, *, draft: str = ""):
        transcript = self.session.get_transcript()
        self.composer.restore_prompt_history(transcript)
        for row in transcript:
            self._append_transcript_row(row)
        self.session.attach_ui(self)
        if self.followups.store is not None:
            try:
                await self.followups.update("list")
                self._show_followups()
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.error(f"Could not read the follow-up queue: {exc}")
        follow_retries = asyncio.create_task(self._follow_retry_requests())
        follow_prompts = asyncio.create_task(self._follow_attached_prompts())
        follow_questions = asyncio.create_task(self._follow_question_offers())
        follow_jobs = asyncio.create_task(self._follow_jobs())
        follow_activity = asyncio.create_task(self._follow_activity())
        try:
            if getattr(self.session, "has_turn_to_resume", False):
                self._start_foreground_chat(self._resume_with_draft, draft)
            elif draft:
                self.composer.set_text(draft)
            await self.app.run_until_stopped()
        finally:
            self._closing = True
            if self._quit_wait is not None:
                self._quit_wait.cancel()
                await asyncio.gather(self._quit_wait, return_exceptions=True)
            await self.composer.shutdown_editor()
            self._cancel_prediction()
            if self._prediction_task is not None:
                await asyncio.gather(self._prediction_task, return_exceptions=True)
            self.composer.buffer.remove_observer(self._composer_observer)
            follow_retries.cancel()
            follow_prompts.cancel()
            follow_questions.cancel()
            follow_jobs.cancel()
            follow_activity.cancel()
            await asyncio.gather(follow_retries, follow_prompts, follow_questions, follow_jobs, follow_activity,
                                 return_exceptions=True)
            if self.followup_action is not None:
                await asyncio.gather(self.followup_action, return_exceptions=True)
            if self.followup_manager is not None and self.followup_manager.task is not None:
                await asyncio.gather(self.followup_manager.task, return_exceptions=True)
            if self.picker is not None:
                await self.picker.shutdown()
            if self.route_picker is not None:
                await self.route_picker.shutdown()
            if self.question_inbox is not None:
                await self.question_inbox.shutdown()
            if self._side_chat_session is not None:
                await self._side_chat_session[1].shutdown()
            if self.pending is not None and not self.pending.done():
                self.pending.set_result(False)
            if self.turn is not None:
                self.turn.cancel()
                await asyncio.gather(self.turn, return_exceptions=True)
            tower_runs = tuple(self.tower_runs.values())
            for task in tower_runs:
                task.cancel()
            await asyncio.gather(*tower_runs, return_exceptions=True)
            if self.inspection is not None:
                self.inspection.cancel()
                await asyncio.gather(self.inspection, return_exceptions=True)
            if self.swarm_board is not None:
                await self.swarm_board.shutdown()
            if self.swarm_launch_view is not None:
                await self.swarm_launch_view.shutdown()
            if self.swarm_roster is not None:
                self._close_swarm_roster(self.swarm_roster)
            if self.job_output is not None:
                await self.job_output.shutdown()
            if self.live_shell_output is not None:
                await self.live_shell_output.shutdown()
            if self.managed_jobs is not None:
                await self.managed_jobs.shutdown()
            if self.task_browser is not None:
                await self.task_browser.shutdown()
            if self.recovery_view is not None:
                await self.recovery_view.shutdown()
            if self.rewind_view is not None:
                await self.rewind_view.shutdown()
            if self.member_actions:
                await asyncio.gather(*self.member_actions, return_exceptions=True)
            self.session.attach_ui(None)
        return getattr(self.session, "session_selection", None)
