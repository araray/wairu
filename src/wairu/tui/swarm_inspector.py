"""AVUI observer for workspace swarms, including shared-host attachments."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import uuid
from dataclasses import replace
from functools import partial
from pathlib import Path

from avui import Application
from avui.commands import CommandResult
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    AgentGraph,
    AgentGraphNode,
    AgentTaskActionService,
    AgentTaskState,
    Dialog,
    Label,
    Stack,
    TextBuffer,
    TextBufferConfig,
    TextLocation,
    TextView,
    TextWrap,
)

from wairu.host.client import HostConnectionError
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.repl.council_draft import checked_review_arguments, swarm_council_draft
from wairu.sessions.journal import SessionJournal
from wairu.sessions.live_response import live_response_supported
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES
from wairu.sessions.swarm_addresses import (
    WORKER_MESSAGE_HISTORY,
    WORKER_MESSAGE_HISTORY_SCHEMA,
    WORKER_MESSAGE_PAGE_SIZE,
    format_worker_messages,
    worker_message_args,
)
from wairu.sessions.swarm_broadcast import format_broadcast
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_control import format_dispatch_hold, format_members_stop
from wairu.sessions.swarm_diff import SWARM_DIFF_READ, format_swarm_diff, read_swarm_diff
from wairu.sessions.swarm_live import SWARM_LIVE
from wairu.sessions.swarm_peer_authority import (
    PEER_AUTHORITY_PLAN,
    PEER_CANDIDATES,
    format_peer_authority,
    validate_peer_request,
)
from wairu.sessions.swarm_recovery_view import parse_swarm_recovery_members
from wairu.sessions.swarm_reads import READ_PAGE_SIZE, WORKER_READ_PAGE, WORKER_READ_SCHEMA
from wairu.sessions.swarm_retry import parse_retry_options
from wairu.sessions.swarm_tree import SCHEMA as SWARM_TREE_SCHEMA
from wairu.sessions.swarm_usage import format_swarm_usage, parse_swarm_usage_args, read_swarm_usage
from wairu.sessions.swarm_view import (
    SWARM_RESULT_READ,
    WorkerResultRef,
    decode_worker_result_page,
    project_swarm_view,
    read_swarm_roster,
)
from wairu.sessions.swarm_wake_history import PAGE_SIZE, WAKE_HISTORY_SCHEMA, format_batch_wakes
from wairu.tui.swarm_connection import SwarmConnection
from wairu.tui.swarm_peer_picker import PeerPicker
from wairu.tui.trace_timeline_view import TraceTimelineView
from wairu.tui.worker_live_view import WorkerLiveDialog
from wairu.tui.worker_read_view import WorkerReadDialog

_STATES = {
    "queued": AgentTaskState.PENDING,
    "saved tool request": AgentTaskState.PENDING,
    "saved worktree feedback": AgentTaskState.PENDING,
    "saved provider reply": AgentTaskState.PENDING,
    "result settlement pending": AgentTaskState.PENDING,
    "open": AgentTaskState.RUNNING,
    "started": AgentTaskState.RUNNING,
    "request active": AgentTaskState.RUNNING,
    "waiting for provider": AgentTaskState.PENDING,
    "provider cooldown": AgentTaskState.PENDING,
    "account cooldown": AgentTaskState.PENDING,
    "overload cooldown": AgentTaskState.PENDING,
    "waiting for overload probe": AgentTaskState.PENDING,
    "dispatch held": AgentTaskState.PENDING,
    "stop_requested": AgentTaskState.RUNNING,
    "completed": AgentTaskState.SUCCEEDED,
    "cancelled": AgentTaskState.CANCELLED,
}
_PEER_PREVIEW = "swarm.peer_authority.preview"
_PEER_APPLY = "swarm.peer_authority.apply"
_PEER_CANDIDATES = "swarm.peer_authority.candidates"
_PEER_RECEIPT = "swarm.peer_authority.receipt"
_WAKE_HISTORY = "swarm.wake.history"
_WORKER_MESSAGES = ("swarm.address", "swarm.steer", "swarm.wake")
_TREE = "swarm.tree"
_TIMELINE = "swarm.timeline"
_LINEAGE = "swarm.lineage"
_TIMELINE_INBOX = "swarm.timeline.inbox"
_TOOL_RECEIPT = "swarm.receipt"
_USAGE = "swarm.usage"
_RECOVERY = "swarm.recovery"
_USAGE_ROW_LIMIT = 512
_READ_PAGE = "swarm.reads"
_READ_EVIDENCE = "swarm.read.evidence"
_DISPATCH = "swarm.dispatch.set"
_STOPS = {"swarm.stop", "swarm.stop.members"}
_WITHDRAW = "swarm.steer.withdraw"
_OWNER_ACTIONS = _STOPS | {_DISPATCH, "swarm.steer.member", _WITHDRAW}
_PEER_COMMANDS = {
    "/peer-group-create": ("create_group", ()),
    "/link-peers": ("link", ("sender", "recipient")),
    "/grant-peer-wake": ("wake", ("sender", "recipient", "activation_limit", "ttl_seconds")),
}
_COMMAND_IDS = {
    "swarm.retry": "request_id",
    "swarm.steer": "message_id",
    "swarm.steer.member": "message_id",
    "swarm.broadcast": "broadcast_id",
    "swarm.wake": "message_id",
    _PEER_APPLY: "command_id",
}


class _InspectorSurface(Stack):
    def __init__(self, root, key_handler):
        super().__init__(root, id="swarm-inspector")
        self.key_handler = key_handler
        self.router = None
        self.handles = ()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handles = tuple(self.router.add_handler(self, kind, self.key_handler, capture=True)
                             for kind in ("input.text", "input.key.pressed"))

    def on_unmount(self):
        for handle in self.handles:
            self.router.remove_handler(handle)
        self.handles = ()
        self.router = None
        super().on_unmount()


class _WorkerResultView(Stack):
    def __init__(self, page, refs, *, edits=False, predecessor=False, stage=False, review=False, follow=False,
                 verifier_follow=False, timeline=False, review_label="v Council", checked_review_label=""):
        self.refs = refs
        self.edits = edits
        self.predecessor = predecessor
        self.stage = stage
        self.review = review
        self.review_label = review_label
        self.checked_review_label = checked_review_label
        self.follow = follow
        self.verifier_follow = verifier_follow
        self.timeline = timeline
        self.title = Label("")
        self.text = TextView(
            WidgetConfig("swarm-result-text", focusable=True),
            TextBuffer(TextBufferConfig(max_lines=2000, max_line_bytes=8192)),
        )
        self.text.set_wrap(TextWrap.CHAR)
        self.text.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.text, self.hint, id="swarm-result")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.show(page)

    def show(self, page):
        self.page = page
        ref = page.ref
        state = page.state.replace("_", " ")
        self.title.set_text(f"Worker {ref.ordinal} · generation {ref.generation} · {state} · {page.label}")
        self.text.set_text(page.display_text)
        self.text.scroll_to_line(0)
        self.show_hint()

    def show_hint(self, prefix=""):
        completed = self.page.state == "completed"
        hints = [prefix, "←/→ pages" if self.page.count > 1 else "",
                 "[/] generations" if len(self.refs) > 1 else "", "p Edits" if self.edits else "",
                 "a Draft page" if completed and self.stage and not self.page.owner_only else "",
                 self.review_label if completed and self.review else "",
                 self.checked_review_label if completed and self.page.verified_draft else "",
                 "f Follow up" if self.can_follow else "",
                 "F Failed checks" if self.verifier_follow else "",
                 "t Timeline" if self.timeline else "",
                 "b Compare predecessor" if self.predecessor else "", "Esc roster"]
        self.hint.set_text(" · ".join(filter(None, hints)))

    @property
    def can_follow(self):
        return self.follow and (self.page.state == "completed" or (self.page.state == "failed" and not self.verifier_follow))


class SwarmInspector(AgentTaskActionService):
    def __init__(self, journal: SessionJournal | None, workspace: str, batch: str, *, socket_path=None, backend=None,
                 close=None, owner=None, close_label="Esc chat", stage_comparison=None, review_comparison=None,
                 stage_result=None, review_result=None, stage_brief=None, review_findings=None, follow_result=None,
                 verifier_follow=None, hold_background_dispatch=None, reuse_roster=None, background_tasks=None, stage_retry=None,
                 stage_read=None, review_checked_result=None, peer_receipt_retries=None, brief_read_bytes=0,
                 scoped_owner_recovery=False, progress=False):
        if socket_path is not None:
            if peer_receipt_retries is None:
                from wairu.config import load_default_config

                peer_receipt_retries = load_default_config()["wairu"]["interactive"]["peer_receipt_retries"]
            if type(peer_receipt_retries) is not int or peer_receipt_retries < 0:
                raise ValueError("wairu.interactive.peer_receipt_retries must be a non-negative integer")
        self.journal = journal
        self.workspace = workspace
        self.batch = batch
        self.connection = SwarmConnection(socket_path, workspace) if socket_path is not None else None
        self.embedded_close = close
        self.close_label = close_label
        self.owner = owner
        self.hold_background_dispatch = hold_background_dispatch
        self.background_tasks = background_tasks
        self.stage_retry = stage_retry
        self.scoped_owner_recovery = scoped_owner_recovery
        self.retry_job = None
        self.stage_comparison = stage_comparison
        self.review_comparison = review_comparison
        self.stage_result = stage_result
        self.review_result = review_result or (self._copy_result_council if close is None else None)
        self.review_checked_result = review_checked_result or (self._copy_checked_council if close is None else None)
        self.follow_result = follow_result
        self.verifier_follow = verifier_follow
        self.stage_brief = stage_brief
        self.brief_read_bytes = brief_read_bytes
        self.review_findings = review_findings or (self._copy_roster_council if close is None else None)
        self.reuse_roster = reuse_roster
        self._service = HostService(journal, workspace, read_only=close is not None) if self.connection is None else None
        self.eligible: dict[str, tuple[int, int]] = {}
        self.retryable: dict[str, tuple[int, bool]] = {}
        self.pending: dict[str, asyncio.Task] = {}
        self.last_roster: dict | None = None
        self.read_error = self.connection is not None
        self.optional_actions = set()
        self._unconfirmed: dict[str, str] = {}
        self._unconfirmed_peer_plans: dict[str, tuple[dict, str | None]] = {}
        self._peer_receipt_retries = peer_receipt_retries
        self._peer_receipt_lookups: dict[str, int] = {}
        self.peer_review = None
        self.peer_picker = PeerPicker()
        self.graph = AgentGraph(WidgetConfig("roster", tab_index=1))
        self.status = Label("")
        self.tree_view = None
        self.usage_panel = self.usage_return_focus = None
        self.result_view = None
        self.result_return_focus = None
        self.comparison_view = None
        self.diff_view = self.diff_return_focus = None
        self.live_dialog = WorkerLiveDialog(self._read_live)
        self.wake_dialog = Dialog(WidgetConfig("wake-history"))
        self.wake_dialog.set_auto_open(False)
        self.wake_dialog.set_dismiss_policy("dismiss")
        self.wake_dialog.set_close_callback(self._close_receipt_page)
        self.wake_view = TextView(
            WidgetConfig("wake-receipts", focusable=True),
            TextBuffer(TextBufferConfig(max_lines=256, max_line_bytes=4096)),
        )
        self.wake_view.set_wrap(TextWrap.CHAR)
        self.wake_view.set_selectable(True)
        self.wake_dialog.set_body_widget(self.wake_view)
        self.receipt_page_actions: dict[int, int | None] = {}
        self.receipt_worker: str | None = None
        self.worker_reads = WorkerReadDialog(self._choose_read, self._move_reads,
                                             partial(stage_read, self) if stage_read else None)
        self.read_member = self.read_before = None
        self.peer_dialog = Dialog(WidgetConfig("peer-permission"))
        self.peer_dialog.set_auto_open(False)
        self.peer_dialog.set_dismiss_policy("dismiss")
        self.peer_dialog.set_close_callback(self._close_peer_review)
        self.peer_view = TextView(
            WidgetConfig("peer-permission-detail", focusable=True),
            TextBuffer(TextBufferConfig(max_lines=48, max_line_bytes=1024)),
        )
        self.peer_view.set_wrap(TextWrap.CHAR)
        self.peer_view.set_selectable(True)
        self.peer_dialog.set_body_widget(self.peer_view)
        self.supports_actions = "agent_task_action_service" in inspect.signature(Application).parameters
        self.app = None if close is not None else Application(
            id="wairu-swarm",
            title="Wairu swarm",
            backend=backend,
            **({"agent_task_action_service": self} if self.supports_actions else {}),
        )
        self.graph_hint = Label("↑↓ Select · Enter Details · Ctrl+Q Quit")
        self.graph_shortcuts = Label("")
        self.composer_hint = Label("")
        self.recovery_hint = Label("")
        self.recovery_hint_text = ""
        self.progress_grid = None
        if progress:
            from wairu.tui.views.progress import ProgressGrid

            self.progress_grid = ProgressGrid(self)
        self.root = Stack(self.progress_grid if progress else self.graph, self.status, self.graph_hint, self.graph_shortcuts, self.wake_dialog,
                          self.peer_dialog, self.worker_reads, self.peer_picker, self.live_dialog, self.recovery_hint)
        self.composer = None
        self._layout_roster()
        self.surface = _InspectorSurface(self.root, self._graph_key)
        self.surface.set_tracks([Length.fill()])
        if self.app is not None:
            self.app.set_root(self.surface)

    def _layout_roster(self):
        self.root.set_tracks([
            Length.fill(), *([Length.cells(1)] * 3), *([Length.cells(0)] * 5),
            Length.cells(1 if self.recovery_hint_text else 0),
            *([Length.cells(1), Length.cells(3)] if self.composer is not None else []),
        ])

    def _show_composer(self):
        self.composer = AgentComposer(WidgetConfig("steer", focusable=True, tab_index=2),
                                     AgentComposerConfig(persist_history=False))
        self.composer.set_submission_handler(self._submit_message)
        tree = self.root.tree
        if tree is None:
            self.root.add_child(self.composer_hint)
            self.root.add_child(self.composer)
        else:
            tree.mount(self.root, self.composer_hint)
            tree.mount(self.root, self.composer)
        self._layout_roster()

    def _set_recovery_hint(self, text):
        if text == self.recovery_hint_text:
            return
        self.recovery_hint_text = text
        self.recovery_hint.set_text(text)
        self._layout_roster()

    def _composer_commands(self, view):
        commands = ["/usage"] if self._permits(_USAGE) else []
        if self._permits(_DISPATCH) and (action := view.get("dispatch_action")):
            commands.append(f"/{action}")
        retry = "/retry GEN CURSOR MEMBER …"
        if view.get("steering") and self._permits("swarm.steer.member"):
            commands.append("GEN MEMBER TEXT")
        if view.get("steering") and self._permits(_WITHDRAW):
            commands.append("/withdraw GEN MEMBER SEQUENCE")
        if self.background_tasks is not None:
            retry += " [--retry-unknown | --retry-unknown-member N]"
        elif not view.get("steering"):
            retry += " [--retry-unknown]"
        commands.extend(
            command for method, command in (
                ("swarm.retry", retry), ("swarm.stop.members", "/stop GEN MEMBER … or all"),
                (_TIMELINE, "/timeline [MEMBER]"), ("swarm.broadcast", "/broadcast GEN TEXT"),
                (_LINEAGE, "/lineage WORKER"), (_TREE, "/tree"), ("swarm.address", "/address WORKER"),
            ) if self._permits(method)
        )
        if self._permits("swarm.broadcast.status") and not self._permits("swarm.broadcast"):
            commands.append("/broadcast-status ID")
        if view.get("peer_messages") and self._permits("swarm.peers.revoke"):
            commands.append("/revoke-peers GENERATION")
        if view.get("peer_group") and self._permits(_PEER_CANDIDATES) and self._permits(_PEER_APPLY):
            commands.append("/link-peers")
        return commands

    def _reject(self, done, message):
        self.status.set_text(message)
        done(False, message)

    def _submit_message(self, draft, done):
        parts = draft.split(maxsplit=2)
        if self.read_error or not self.last_roster:
            self._reject(done, "Roster unavailable")
            return
        if parts[:1] in (["/pause"], ["/continue"]):
            if len(parts) != 1:
                self._reject(done, "Enter /pause or /continue for the displayed generation")
            else:
                self._queue_dispatch(parts[0][1:], done)
            return
        if parts and parts[0] in _PEER_COMMANDS:
            self._queue_peer_review(draft.split(), done)
            return
        if parts[:1] == ["/tree"] or parts[:1] in (["/timeline"], ["/lineage"]):
            method = _TREE if parts[0] == "/tree" else (_TIMELINE if parts[0] == "/timeline" else _LINEAGE)
            worker = parts[1] if len(parts) > 1 else None
            if method == _LINEAGE:
                if len(parts) != 2:
                    self._reject(done, "Enter /lineage WORKER")
                    return
                try:
                    member_ref(worker)
                except ValueError as exc:
                    self._reject(done, str(exc))
                    return
            elif worker is not None and (
                len(parts) != 2 or not worker.isascii() or not worker.isdecimal()
                or len(worker) > 3 or not 1 <= int(worker) <= 128
            ):
                self._reject(done, "Enter /timeline [MEMBER]")
                return
            if not self._permits(method):
                self._reject(done, "This view is unavailable on the host")
            elif self.tree_view is not None or self.diff_view is not None or self.comparison_view is not None \
                    or self.pending.keys() & {_TREE, _TIMELINE, _LINEAGE}:
                self._reject(done, "Close the current swarm inspection first")
            else:
                member = int(worker) if method != _LINEAGE and worker is not None else worker
                self.pending[method] = asyncio.create_task(self._open_inspection(method, done, member))
            return
        if parts[:1] == ["/usage"]:
            if not self._permits(_USAGE):
                self._reject(done, "Usage inspection is unavailable on this host")
                return
            if _USAGE in self.pending or self.usage_panel is not None:
                self._reject(done, "A usage report is already open")
                return
            try:
                _, scope = parse_swarm_usage_args(self.batch + draft.strip()[len("/usage"):])
            except ValueError:
                self._reject(done, "Enter /usage [--tree | [--member N] [--generation G]] [--attempts]")
                return
            self.pending[_USAGE] = asyncio.create_task(self._open_usage(scope, done))
            return
        if parts[:1] == ["/recovery"]:
            if not self._permits(_RECOVERY):
                self._reject(done, "Recovery inspection is unavailable on this host")
                return
            if _USAGE in self.pending or _RECOVERY in self.pending or self.usage_panel is not None:
                self._reject(done, "A report is already open")
                return
            try:
                members = parse_swarm_recovery_members(draft.strip()[len("/recovery"):])
            except ValueError as exc:
                self._reject(done, str(exc))
                return
            self.pending[_RECOVERY] = asyncio.create_task(self._open_recovery(members, done))
            return
        if parts[:1] == ["/retry"]:
            tokens = draft.split()[1:]
            boundary = next((n for n, token in enumerate(tokens) if token.startswith("--")), len(tokens))
            numbers, flags = tokens[:boundary], tokens[boundary:]
            if (len(numbers) < 3 or not all(p.isascii() and p.isdecimal() and len(p) <= 19 for p in numbers)
                    or any(p.startswith("--") and p not in {"--retry-unknown", "--retry-unknown-member"} for p in flags)):
                self._reject(done, "Enter /retry GEN CURSOR MEMBER … [--retry-unknown]")
                return
            generation, cursor = map(int, numbers[:2])
            positions = [value for member in numbers[2:] for value in ("--member", member)]
            try:
                options = parse_retry_options([*positions, *flags], allow_unknown_members=self.background_tasks is not None)
            except ValueError as exc:
                self._reject(done, str(exc))
                return
            self._enqueue_retry(generation, cursor, options["members"], options.get("retry_unknown", False), done,
                                retry_unknown_members=options.get("retry_unknown_members"))
            return
        if parts[:1] == ["/address"]:
            if len(parts) != 2:
                self._reject(done, "Enter /address WORKER")
                return
            target = parts[1]
            method = "swarm.address"
            params = {"worker_id": target, "batch_id": self.batch}
        elif parts[:1] in (["/steer-worker"], ["/wake-worker"]):
            try:
                payload = draft.split(maxsplit=1)[1] if len(parts) > 1 else ""
                worker, target, generation, text = worker_message_args(payload)
            except ValueError as exc:
                self._reject(done, str(exc))
                return
            method = "swarm.wake" if parts[0] == "/wake-worker" else "swarm.steer"
            params = {"worker_id": worker, "target": target, "generation": generation, "text": text, "batch_id": self.batch}
        elif parts[:1] == ["/broadcast"]:
            if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdecimal():
                self._reject(done, "Enter /broadcast GENERATION TEXT")
                return
            target = self.batch
            method = "swarm.broadcast"
            params = {"batch_id": self.batch, "generation": int(parts[1]), "text": parts[2]}
        elif parts[:1] == ["/broadcast-status"]:
            if len(parts) != 2:
                self._reject(done, "Enter /broadcast-status ID")
                return
            target = self.batch
            method = "swarm.broadcast.status"
            params = {"batch_id": self.batch, "broadcast_id": parts[1]}
        elif parts[:1] == ["/withdraw"]:
            from wairu.sessions.swarm_inbox import parse_withdrawal

            try:
                generation, member, sequence = parse_withdrawal(draft.split()[1:])
                if generation != self.last_roster["generation"]:
                    raise ValueError("Use the generation displayed in the roster")
            except ValueError as exc:
                self._reject(done, str(exc))
                return
            target = f"{self.batch}/{member}"
            method = _WITHDRAW
            params = {"batch_id": self.batch, "generation": generation, "member": member, "sequence": sequence}
        elif parts[:1] == ["/stop"]:
            generation, *members = draft.split()[1:] or [""]
            all_members = members == ["all"]
            if (not generation.isascii() or not generation.isdecimal() or len(generation) > 19
                    or not members or (not all_members and any(self._member_ordinal(f"{self.batch}/{member}") is None
                                                               for member in members))):
                self._reject(done, "Enter /stop GEN MEMBER … or /stop GEN all")
                return
            generation = int(generation)
            if generation != self.last_roster["generation"]:
                self._reject(done, "Use the generation displayed in the roster")
                return
            target = self.batch
            method = "swarm.stop.members"
            params = {"batch_id": self.batch, "generation": generation,
                      "members": None if all_members else list(map(int, members))}
        elif parts[:1] == ["/revoke-peer-wake"]:
            if len(parts) != 3 or parts[1] != self.last_roster.get("peer_group") or len(parts[2].split()) != 1:
                self._reject(done, "Enter /revoke-peer-wake GROUP GRANT for the inspected group")
                return
            target = self.batch
            method = "swarm.peer_wake.revoke"
            params = {"batch_id": self.batch, "group": parts[1], "grant": parts[2]}
        elif parts[:1] == ["/revoke-peer-group"]:
            if len(parts) != 2 or parts[1] != self.last_roster.get("peer_group"):
                self._reject(done, "Use /revoke-peer-group with the inspected group ID")
                return
            target = self.batch
            method = "swarm.peer_group.revoke"
            params = {"batch_id": self.batch, "group": parts[1]}
        elif parts[:1] == ["/revoke-peers"]:
            if len(parts) != 2 or not parts[1].isascii() or not parts[1].isdecimal():
                self._reject(done, "Enter /revoke-peers GENERATION")
                return
            generation = int(parts[1])
            target = self.batch
            if (not self.last_roster.get("peer_messages") or target in self.pending
                    or generation != self.last_roster["generation"]):
                self._reject(done, "No peer grant in that generation")
                return
            method = "swarm.peers.revoke"
            params = {"batch_id": self.batch, "generation": generation}
        else:
            if not self._permits("swarm.steer.member"):
                self._reject(done, "Use a command shown under the roster")
                return
            if len(parts) != 3 or not all(p.isascii() and p.isdecimal() for p in parts[:2]):
                self._reject(done, "Enter GENERATION MEMBER MESSAGE")
                return
            generation, member = map(int, parts[:2])
            target = f"{self.batch}/{member}"
            if self.eligible.get(target) != (member, generation) or target in self.pending:
                self._reject(done, "Member is unavailable in that generation")
                return
            method = "swarm.steer.member"
            params = {"batch_id": self.batch, "member": member, "generation": generation, "text": parts[2]}

        if target in self.pending:
            self._reject(done, "Another action is pending for that worker")
            return

        async def send():
            try:
                receipt = await self._action(method, params)
            except (ValueError, OSError, sqlite3.Error) as exc:
                self._reject(done, str(exc))
            else:
                if method == _WITHDRAW:
                    self.status.set_text(f"Withdrew message {receipt['sequence']} for member {receipt['member']}")
                elif "broadcast_id" in receipt:
                    self.status.set_text(format_broadcast(receipt))
                elif method == "swarm.stop.members":
                    self.status.set_text(format_members_stop(receipt).replace("\n", " · "))
                elif receipt.get("peer_messages") == "revoked":
                    self.status.set_text(f"Peer messaging revoked for generation {receipt['generation']}")
                elif receipt.get("revoked") and "activation_limit" in receipt:
                    self.status.set_text(f"Wake grant {receipt['id']} revoked")
                elif receipt.get("revoked") and "group_id" in receipt:
                    self.status.set_text(f"Peer group {receipt['group_id']} revoked")
                elif "accepts_messages" in receipt:
                    if receipt.get("can_wake"):
                        self.status.set_text(f"Head {receipt['target']} · wake generation {receipt['wake_generation']}")
                    else:
                        phase = "open" if receipt["accepts_messages"] else "unavailable"
                        self.status.set_text(f"Head {receipt['target']} · generation {receipt['generation']} · {phase}")
                elif "source_generation" in receipt and "id" in receipt:
                    self.status.set_text(f"Wake {receipt['state']} · request {receipt['id']}")
                elif method == "swarm.steer":
                    self.status.set_text(
                        f"Queued message {receipt['sequence']} · {receipt['target']} · g{receipt['generation']}"
                    )
                else:
                    self.status.set_text(f"Queued message {receipt['sequence']} for member {receipt['member']}")
                done(True, "")
            finally:
                self.pending.pop(target, None)
        self.pending[target] = asyncio.create_task(send())

    def _queue_dispatch(self, action, done):
        if not self._permits(_DISPATCH) or not self.last_roster:
            self._reject(done, "Dispatch controls are unavailable in this roster")
            return
        if self.last_roster.get("dispatch_action") != action:
            self._reject(done, "Use the dispatch action shown for this generation")
            return
        if self.batch in self.pending:
            self._reject(done, "Another action is pending for this batch")
            return
        params = {"batch_id": self.batch, "generation": self.last_roster["generation"], "pause": action == "pause"}

        async def send():
            try:
                receipt = await self._action(_DISPATCH, params)
                await self._update()
            except (ValueError, OSError, sqlite3.Error) as exc:
                self._reject(done, str(exc))
            else:
                self.status.set_text(format_dispatch_hold(receipt))
                done(True, "")
            finally:
                self.pending.pop(self.batch, None)

        self.pending[self.batch] = asyncio.create_task(send())

    def _permits(self, method):
        if self.embedded_close is not None and self._service is not None:
            if method == _DISPATCH and self.hold_background_dispatch is not None:
                return not self.read_error
            if method == "swarm.retry" and self.background_tasks is not None:
                return not self.read_error
            if method in _OWNER_ACTIONS:
                return (not self.read_error and self.owner is not None
                        and self.owner.active_batch_scope() == (self.journal, self.workspace, self.batch))
            return not self.read_error and method in self._service.capabilities
        if method == SWARM_LIVE and self.connection is None:
            return not self.read_error and live_response_supported()
        return not self.read_error and (self.connection is None or self.connection.permits(method))

    async def _action(self, method, params):
        if not self._permits(method):
            raise ValueError("This attachment cannot issue that action")
        if method == _DISPATCH:
            if self.owner is not None:
                return await self.owner.hold_roster_dispatch(self.batch, params["generation"], pause=params["pause"])
            if self.hold_background_dispatch is not None:
                return await self.hold_background_dispatch(params["generation"], pause=params["pause"])
        if self.owner is not None and method in _STOPS:
            members = [params["member"]] if method == "swarm.stop" else params["members"]
            return await self.owner.stop_roster_members(self.batch, params["generation"], members)
        if self.owner is not None and method == _WITHDRAW:
            return await self.owner.withdraw_active_message(params["generation"], params["member"], params["sequence"])
        field = _COMMAND_IDS.get(method)
        key = json.dumps([method, params], sort_keys=True) if field else None
        if field:
            command_id = self._unconfirmed.get(key) or uuid.uuid4().hex
            params = {**params, field: command_id}
        if method == "swarm.retry" and self.background_tasks is not None:
            return await asyncio.to_thread(
                self.background_tasks.retry_background_swarm, self.batch, params["generation"], params["at"],
                params["members"], params["retry_unknown"], params["request_id"],
                **({"retry_unknown_members": params["retry_unknown_members"]} if "retry_unknown_members" in params else {}),
            )
        if self.owner is not None and method == "swarm.steer.member":
            return await self.owner.steer_roster_member(
                self.batch, params["generation"], params["member"], params["text"],
                message_id=params["message_id"],
            )
        if self.connection is None:
            return await asyncio.to_thread(self._service.call, method, params)
        try:
            receipt = await self.connection.call(method, params)
            if method == _PEER_RECEIPT and (
                not isinstance(receipt, dict) or receipt.keys() != {"receipt"}
                or (receipt["receipt"] is not None and not self._matches_peer_receipt(receipt["receipt"], params))
            ):
                raise HostConnectionError("The saved peer permission differs from the review")
            if method == _PEER_APPLY and not self._matches_peer_receipt(receipt, params):
                raise HostConnectionError("The peer permission acknowledgment differs from the review")
        except OSError as exc:
            self.read_error = True
            if field:
                self._unconfirmed[key] = command_id
            message = "Shared host disconnected" if method in (_TREE, _TIMELINE, _LINEAGE, _TIMELINE_INBOX, _TOOL_RECEIPT, _USAGE, _WAKE_HISTORY, WORKER_MESSAGE_HISTORY, _PEER_PREVIEW, _PEER_CANDIDATES, _PEER_RECEIPT,
                                                               _READ_PAGE, _READ_EVIDENCE, SWARM_LIVE, SWARM_RESULT_READ, SWARM_DIFF_READ) else (
                "Shared host disconnected · action outcome unconfirmed"
            )
            raise HostConnectionError(message) from exc
        if key:
            self._unconfirmed.pop(key, None)
        return receipt

    async def _read_tree(self, batch, *, before=None):
        params = {"batch_id": batch, **({"before": before} if before is not None else {})}
        report = await self._action(_TREE, params)
        if report.get("schema") != SWARM_TREE_SCHEMA or report.get("selected_batch") != batch:
            raise ValueError("The host returned a different review tree")
        return report

    async def _read_timeline_inbox(self, batch, event, receipt):
        if self.connection is not None:
            return await self._action(_TIMELINE_INBOX, {"batch_id": batch, "event": event, "receipt": receipt})
        from wairu.sessions.swarm_timeline import read_timeline_inbox_text

        return await asyncio.to_thread(read_timeline_inbox_text, self.journal, self.workspace, batch, event, receipt)

    async def _read_tool_receipt(self, batch, turn, sequence, *, offset, expected):
        return await self._action(_TOOL_RECEIPT, {
            "batch_id": batch, "turn_id": turn, "sequence": sequence, "output": True,
            "offset": offset, "expected": expected,
        })

    async def _open_inspection(self, method, done, member, *, result=None):
        from wairu.sessions.swarm_timeline import inspect_swarm_timeline, swarm_result_event_index

        page = result.page if result is not None else None
        try:
            if method == _TREE:
                report = await self._read_tree(self.batch)
            elif method == _LINEAGE:
                from wairu.sessions.swarm_lineage import inspect_swarm_lineage

                if self.connection is not None:
                    report = await self._action(_LINEAGE, {"worker_id": member})
                else:
                    report = await asyncio.to_thread(inspect_swarm_lineage, self.journal, self.workspace, member)
            elif self.connection is not None:
                report = await self._action(_TIMELINE, {"batch_id": self.batch, "member": member})
            else:
                report = await asyncio.to_thread(inspect_swarm_timeline, self.journal, self.workspace, self.batch, member,
                                                 recorded_captures=True)
            tree = self.surface.tree
            if tree is None or (result is not None and (self.result_view is not result or result.page is not page)):
                return
            if result is None and self.result_view is not None:
                raise ValueError("Close the current worker result first")
            if self.tree_view is not None or self.diff_view is not None or self.comparison_view is not None:
                return
            selected = swarm_result_event_index(report, page.ref) if page is not None else None
            view = TraceTimelineView(
                report, self._close_tree, selected=selected,
                return_label="Return to result" if result is not None else "Return to roster",
                tree_loader=self._read_tree if method == _TREE else None,
                inbox_reader=self._read_timeline_inbox if self._permits(_TIMELINE_INBOX) else None,
                tool_reader=self._read_tool_receipt if self.connection is not None and self._permits(_TOOL_RECEIPT) else None,
                capture_scope=(self.journal, self.workspace) if self.connection is None and method != _LINEAGE else None,
            )
            tree.mount(self.surface, view)
            previous = result if result is not None else self.root
            previous.set_visibility(Visibility.HIDDEN)
            self.surface.set_tracks([Length.cells(0)] * (2 if result is not None else 1) + [Length.fill()])
            self.tree_view = view
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if self.result_view is result and result is not None:
                result.show_hint(f"Cannot open timeline · {exc}")
            if done is not None:
                self._reject(done, str(exc))
        else:
            if done is not None:
                done(True, "")
            tree.focus_manager.request_focus(view.selection, "swarm-inspection")
        finally:
            self.pending.pop(method, None)

    def _close_tree(self):
        asyncio.get_running_loop().call_soon(self._restore_inspection_parent)

    async def _open_usage(self, scope, done):
        await self._open_report(
            _USAGE,
            formatter=lambda report: format_swarm_usage(report, row_limit=_USAGE_ROW_LIMIT),
            done=done,
            local=partial(asyncio.to_thread, read_swarm_usage, self.journal, self.workspace, self.batch, **scope),
            params=scope,
        )

    async def _open_recovery(self, members, done):
        from wairu.sessions.swarm_recovery_view import format_swarm_recovery, read_swarm_recovery

        await self._open_report(
            _RECOVERY, formatter=format_swarm_recovery, done=done,
            local=partial(asyncio.to_thread, read_swarm_recovery, self.journal, self.workspace, self.batch, members),
            params={"members": members},
        )

    async def _open_report(self, method, *, formatter, done, local, params):
        try:
            if self.connection is None:
                report = await local()
            else:
                report = await self._action(method, {"batch_id": self.batch, **params})
            content = formatter(report)
            tree = self.surface.tree
            if tree is None or self.tree_view is not None or self.result_view is not None or self.diff_view is not None:
                raise ValueError("Return to the roster to open a report")
            text = TextView(
                WidgetConfig("swarm-usage-report", focusable=True),
                TextBuffer(TextBufferConfig(max_lines=content.count("\n") + 1, max_line_bytes=4096)),
            )
            text.set_wrap(TextWrap.CHAR)
            text.set_selectable(True)
            text.set_text(content)
            panel = Stack(text, Label("↑↓ Scroll · PgUp/PgDn Page · Home/End · Esc Roster"), id="swarm-usage")
            panel.set_tracks([Length.fill(), Length.cells(1)])
            self.usage_return_focus = tree.focused_widget
            tree.mount(self.surface, panel)
            self.usage_panel = panel
            self.root.set_visibility(Visibility.HIDDEN)
            self.surface.set_tracks([Length.cells(0), Length.fill()])
            tree.focus_manager.request_focus(text, "swarm-usage")
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            self._reject(done, str(exc))
        else:
            done(True, "")
        finally:
            self.pending.pop(method, None)

    def _close_usage(self):
        tree, panel = self.surface.tree, self.usage_panel
        if tree is None or panel is None:
            return
        self.usage_panel = None
        self.root.set_visibility(Visibility.VISIBLE)
        tree.focus_manager.request_focus(self.usage_return_focus or self.graph, "swarm-roster")
        self.usage_return_focus = None
        tree.unmount(panel.identifier)
        self.surface.set_tracks([Length.fill()])

    def _restore_inspection_parent(self):
        tree, view = self.surface.tree, self.tree_view
        if tree is not None and view is not None:
            result = self.result_view
            previous = result if result is not None else self.root
            previous.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(result.text if result is not None else self.composer, "swarm-inspection-close")
            tree.unmount(view.identifier)
            self.surface.set_tracks([Length.cells(0), Length.fill()] if result is not None else [Length.fill()])
            self.tree_view = None

    def _graph_key(self, context):
        if self.tree_view is not None or self.diff_view is not None or self.comparison_view is not None:
            return
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if self.usage_panel is not None:
            if key not in ("Esc", "Escape"):
                return
            asyncio.get_running_loop().call_soon(self._close_usage)
        elif self.result_view is not None:
            view = self.result_view
            if key in ("Esc", "Escape"):
                asyncio.get_running_loop().call_soon(self._close_result)
            elif key in ("Left", "Right"):
                current = view.page
                page = current.number + (1 if key == "Right" else -1)
                if 1 <= page <= current.count:
                    self._request_result(current.ref, page, continuing=True)
            elif key in ("[", "]"):
                index = view.refs.index(view.page.ref) + (1 if key == "]" else -1)
                if 0 <= index < len(view.refs):
                    self._request_result(view.refs[index], 1, continuing=True)
            elif key == "a" and self.stage_result is not None and view.page.state == "completed":
                asyncio.get_running_loop().call_soon(self.stage_result, self, view.page)
            elif key == "v" and view.review and view.page.state == "completed":
                asyncio.get_running_loop().call_soon(self.review_result, self, view.page)
            elif key == "V" and self.review_checked_result is not None and view.page.verified_draft:
                asyncio.get_running_loop().call_soon(self.review_checked_result, self, view.page)
            elif key == "f" and view.can_follow:
                asyncio.get_running_loop().call_soon(self.follow_result, self, view.page)
            elif key == "F" and view.verifier_follow:
                asyncio.get_running_loop().call_soon(self.verifier_follow, self, view.page)
            elif key == "p" and view.edits:
                self._request_diff(view.page.ref)
            elif key == "b" and view.predecessor:
                self._request_comparison()
            elif key == "t" and view.timeline:
                if not self.pending.keys() & {_TREE, _TIMELINE, SWARM_RESULT_READ, SWARM_DIFF_READ, "swarm.compare"}:
                    self.pending[_TIMELINE] = asyncio.create_task(
                        self._open_inspection(_TIMELINE, None, view.page.ref.ordinal, result=view),
                    )
            else:
                return
        elif (key == "Alt+P" and self.progress_grid is not None
              and self.surface.tree.focused_widget in (self.graph, self.graph.tree_view)):
            if not event.payload.get("repeat"):
                self.progress_grid.cycle()
        elif (self.embedded_close is not None and key in ("Esc", "Escape") and self.tree_view is None
              and not self.graph.detail_focused
              and self.surface.tree.focused_widget in (self.graph, self.graph.tree_view, self.composer)):
            asyncio.get_running_loop().call_soon(self.embedded_close, self)
        elif (self.owner is not None and key == "c"
              and self.surface.tree.focused_widget in (self.graph, self.graph.tree_view)
              and self._permits("swarm.stop")):
            selected = self.graph.selected_node
            if selected is not None and self.can_cancel(selected, None):
                self.cancel(selected, None)
            else:
                self.status.set_text("Select queued or running workers with no stop already pending")
        elif ((self.background_tasks is not None or self.stage_retry is not None) and key == "r"
              and self.surface.tree.focused_widget in (self.graph, self.graph.tree_view)):
            selected = self.graph.selected_node
            if self.retry_job is not None:
                self.status.set_text("Background retry already queued for this batch")
            elif selected is not None and self.can_retry(selected, None):
                self.retry(selected, None)
            else:
                self.status.set_text("Select or mark workers eligible for retry")
        elif (key == "P" and self.surface.tree.focused_widget in (self.graph, self.graph.tree_view, self.graph.detail_view)
              and self._permits(_DISPATCH) and self.last_roster and (action := self.last_roster.get("dispatch_action"))):
            self._queue_dispatch(action, lambda *_: None)
        elif (self.stage_brief is not None and (key == "a" or key == "A" and self.brief_read_bytes)
              and self.tree_view is None
              and self.surface.tree.focused_widget in {self.graph, self.graph.tree_view, self.graph.detail_view}):
            try:
                refs = self.brief_refs()
            except ValueError as exc:
                self.status.set_text(str(exc))
            else:
                read_bytes = self.brief_read_bytes if key == "A" else 0
                asyncio.get_running_loop().call_soon(self.stage_brief, self, refs, read_bytes)
        elif (key == "R" and self._can_reuse(self.last_roster) and self.tree_view is None
              and self.surface.tree.focused_widget in {self.graph, self.graph.tree_view, self.graph.detail_view}):
            asyncio.get_running_loop().call_soon(self.reuse_roster, self)
        elif (self.review_findings is not None and key == "v" and self.tree_view is None
              and self.surface.tree.focused_widget in {self.graph, self.graph.tree_view, self.graph.detail_view}):
            self._open_council_findings()
        elif key in {"i", "m", "o", "p", "L", "l"} and self.surface.tree.focused_widget in {self.graph, self.graph.tree_view, self.graph.detail_view}:
            selected = self.graph.selected_node
            if key == "l":
                if self.embedded_close is None or selected is None or not self.can_open_log(selected, None):
                    return
                self.open_log(selected, None)
            elif key == "L":
                self._open_live(selected)
            elif key == "m":
                self._queue_worker_draft(selected)
            elif key == "i":
                if not self._permits(WORKER_MESSAGE_HISTORY):
                    self.status.set_text("Message history is unavailable on this host")
                elif worker := self._worker_id(selected):
                    self._request_receipt_page(None, worker)
                else:
                    self.status.set_text("Select a worker to inspect messages")
            elif key == "p":
                ref = self._selected_result(selected.task_id) if selected else None
                if ref and self._has_edits(ref):
                    self._request_diff(ref)
                else:
                    self.status.set_text("Select a worktree worker with a saved result")
            elif not self._permits(SWARM_RESULT_READ):
                self.status.set_text("Result paging is unavailable on this host")
            elif selected and (ref := self._selected_result(selected.task_id)):
                self._request_result(ref, 1)
            else:
                self.status.set_text("Select a worker or generation with a saved result")
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _can_reuse(self, view):
        return self.reuse_roster is not None and view and view["nodes"] and view["nodes"][0]["state"] != "open"

    def _open_live(self, node):
        target = self.eligible.get(node.task_id) if node else None
        if not self._permits(SWARM_LIVE):
            self.status.set_text("Live worker previews are unavailable on this host")
        elif target is None or len(self.graph.selected_task_ids) > 1:
            self.status.set_text("Select one active worker for its live preview")
        elif not self.live_dialog.show_worker(self.batch, *target):
            self.status.set_text("Could not open the live preview")

    async def _read_live(self, batch, member, generation):
        return await self._action(SWARM_LIVE, {"batch_id": batch, "member": member, "generation": generation})

    def _worker_id(self, node):
        if node is None or self.last_roster is None:
            return None
        return next((entry.get("worker_id") for entry in self.last_roster["nodes"] if entry["id"] == node.task_id), None)

    def _queue_worker_draft(self, node):
        if self.owner is not None:
            if not self.last_roster or not self.last_roster.get("steering") or not self._permits("swarm.steer.member"):
                self.status.set_text("Steering is unavailable for this roster")
                return
            target = self.eligible.get(node.task_id) if node else None
            if target is None or len(self.graph.selected_task_ids) > 1:
                self.status.set_text("Select one queued or running worker to message")
                return
            if self.composer.value or self.composer.submission_pending:
                self.status.set_text("The composer already has a draft")
                return
            member, generation = target
            self._stage_worker_message(f"{generation} {member} ", f"Message to member {member} · g{generation} · Enter queues")
            return
        if not self._can_draft_worker_message():
            self.status.set_text("Worker messaging is unavailable on this host")
            return
        worker = self._worker_id(node)
        if worker is None:
            self.status.set_text("Select a worker to message")
            return
        if self.composer.value or self.composer.submission_pending:
            self.status.set_text("The composer already has a draft")
            return
        if "swarm.address" not in self.pending:
            self.pending["swarm.address"] = asyncio.create_task(self._open_worker_draft(worker, node.task_id))

    async def _open_worker_draft(self, worker, position):
        try:
            member_ref(worker)
            address = await self._action("swarm.address", {"worker_id": worker, "batch_id": self.batch})
            if (address["worker_id"], address["workspace"]) != (worker, self.workspace):
                raise ValueError("The host returned a different worker address")
            target = address["target"]
            if member_ref(target) != (address["batch_id"], address["member"]):
                raise ValueError("The host returned a different worker position")
            if address["accepts_messages"] and self._permits("swarm.steer"):
                command, generation = "/steer-worker", address["generation"]
                heading = "Message to"
            elif address.get("can_wake") and self._permits("swarm.wake"):
                command, generation = "/wake-worker", address["wake_generation"]
                heading = "Wake instruction for"
            else:
                raise ValueError(address.get("reason") or "This worker is unavailable for messages")
            if type(generation) is not int or generation < 1:
                raise ValueError("The host returned an invalid worker generation")
            tree = self.surface.tree
            selected = self.graph.selected_node
            if tree is None or selected is None or selected.task_id != position:
                return
            if tree.focused_widget not in {self.graph, self.graph.tree_view, self.graph.detail_view}:
                return
            if self.composer.value or self.composer.submission_pending:
                raise ValueError("The composer already has a draft")
            prefix = f"{command} {worker} {target} {generation} "
            self._stage_worker_message(prefix, f"{heading} {target} · g{generation} · Enter queues")
        except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
            self.status.set_text(str(exc))
        finally:
            self.pending.pop("swarm.address", None)

    def _stage_worker_message(self, prefix, status):
        self.composer.set_text(prefix)
        self.composer.set_cursor(TextLocation(self.composer.cursor.line_id, len(prefix)))
        self.surface.tree.focus_manager.request_focus(self.composer, "worker-message")
        self.status.set_text(status)

    def _can_draft_worker_message(self):
        address, *actions = _WORKER_MESSAGES
        return self._permits(address) and any(self._permits(method) for method in actions)

    def _selected_result(self, node_id):
        node = next((item for item in self.last_roster["nodes"] if item["id"] == node_id), None)
        return self._result_ref(node) if node else None

    def brief_refs(self):
        """Capture the report receipts shown for the marked workers or focused node."""
        focused = self.graph.selected_node
        if self.last_roster is None or focused is None:
            raise ValueError("Choose the swarm or a worker with a saved report.")
        marked = set(self.graph.selected_task_ids)
        if not marked and focused.task_id == self.batch:
            return None
        selected = marked or {focused.task_id}
        refs = tuple(ref for node in self.last_roster["nodes"] if node["id"] in selected
                     and (ref := self._result_ref(node)) is not None)
        if len(refs) != len(selected):
            raise ValueError("Select only workers with saved reports.")
        return refs

    def _open_council_findings(self):
        target = self.graph.selected_node
        if self.last_roster is None or target is None:
            return
        marked = set(self.graph.selected_task_ids)
        nodes = self.last_roster["nodes"]
        targets = marked or (
            {node["id"] for node in nodes if node["parent"] == self.batch}
            if target.task_id == self.batch else {target.task_id}
        )
        receipts = self.last_roster.get("council_receipts", ())
        refs = tuple(
            ref for node in nodes if node["id"] in targets
            and (ref := self._result_ref(node)) and ref.receipt in receipts
        )
        if marked and len(refs) != len(marked):
            self.status.set_text("Mark only workers with completed findings")
        elif refs:
            asyncio.get_running_loop().call_soon(self.review_findings, self, refs)
        else:
            self.status.set_text("Choose the swarm or a worker with a completed finding")

    def _copy_roster_council(self, _inspector, refs):
        self._queue_council_copy(swarm_council_draft(refs), self.status.set_text)

    def _copy_result_council(self, _inspector, page):
        view = self.result_view
        if view is not None and view.page is page:
            self._queue_council_copy(swarm_council_draft((page.ref,)), view.show_hint)

    def _copy_checked_council(self, _inspector, page):
        view = self.result_view
        if view is not None and view.page is page:
            command = f"/council ask {checked_review_arguments(page.ref)}"
            self._queue_council_copy(command, view.show_hint)

    def _queue_council_copy(self, command, notice):
        if "council.copy" not in self.pending:
            self.pending["council.copy"] = asyncio.create_task(self._copy_council(command, notice))

    async def _copy_council(self, command, notice):
        from wairu.tui.clipboard import copy_text

        try:
            target = await copy_text(command, suspend=self.app.suspend_for)
            message = "Copied council draft" if target == "desktop" else "Terminal copy requested"
            notice(f"{message} · Paste into Wairu to choose the council")
        except (OSError, RuntimeError, ValueError) as exc:
            notice(str(exc))
        finally:
            self.pending.pop("council.copy", None)

    def _has_edits(self, ref):
        return any(node.get("worktree_edits") is True and self._result_ref(node) == ref
                   for node in self.last_roster["nodes"])

    def _result_ref(self, node):
        data = node.get("result")
        if not isinstance(data, dict) or data.get("batch_id") != self.batch:
            return None
        member, generation, receipt = (data.get(key) for key in ("member", "generation", "receipt"))
        if not all(type(value) is int and value > 0 for value in (member, generation, receipt)):
            return None
        if (member > 128 or generation > self.last_roster["generation"] or receipt > self.last_roster["through_seq"]
                or node["id"] not in {f"{self.batch}/{member}", f"{self.batch}/{member}/generation/{generation}"}):
            return None
        return WorkerResultRef(self.batch, member, generation, receipt)

    def _request_result(self, ref, page, *, continuing=False):
        if SWARM_RESULT_READ not in self.pending:
            self.pending[SWARM_RESULT_READ] = asyncio.create_task(self._open_result(ref, page, continuing))

    async def _open_result(self, ref, page, continuing):
        try:
            data = await self._action(SWARM_RESULT_READ, {**ref.coordinates(), "page": page})
            result = decode_worker_result_page(data, ref, page)
            tree, view = self.surface.tree, self.result_view
            if tree is None or (continuing and view is None):
                return
            can_review = (self.review_result is not None
                          and ref.receipt in self.last_roster.get("council_receipts", ()))
            can_follow_check = self.verifier_follow is not None and (
                (result.state == "completed" and self._has_edits(ref))
                or ref.receipt in self.last_roster.get("failed_draft_receipts", ())
            )
            if view is not None:
                if result.ref == view.page.ref and result.count != view.page.count:
                    raise ValueError("The host returned a different page count for this result.")
                view.review = can_review
                view.verifier_follow = can_follow_check
                view.show(result)
                return
            if self.tree_view is not None or self.diff_view is not None:
                return
            refs = {ref}
            refs.update(candidate for node in self.last_roster["nodes"]
                        if (candidate := self._result_ref(node)) and candidate.ordinal == ref.ordinal)
            position = f"{ref.batch}/{ref.ordinal}"
            predecessor = self.connection is None and any(
                node["id"] == position and node.get("worker_id") not in (None, position)
                for node in self.last_roster["nodes"]
            )
            checked_label = ""
            if self.review_checked_result is not None:
                checked_label = ("V Copy checked review" if self.review_checked_result == self._copy_checked_council
                                 else "V Checked draft")
            view = _WorkerResultView(result, sorted(refs, key=lambda item: item.generation),
                                     edits=self._permits(SWARM_DIFF_READ) and self._has_edits(ref),
                                     predecessor=predecessor, stage=self.stage_result is not None,
                                     review=can_review, follow=self.follow_result is not None,
                                     verifier_follow=can_follow_check,
                                     timeline=self._permits(_TIMELINE),
                                     review_label="v Copy council draft" if self.review_result == self._copy_result_council
                                     else "v Council", checked_review_label=checked_label)
            self.result_return_focus = tree.focused_widget
            tree.mount(self.surface, view)
            self.surface.set_tracks([Length.cells(0), Length.fill()])
            self.root.set_visibility(Visibility.HIDDEN)
            self.result_view = view
            tree.focus_manager.request_focus(view.text, "swarm-result")
        except (OSError, ValueError, sqlite3.Error) as exc:
            target = self.result_view.hint if self.result_view is not None else self.status
            target.set_text(f"Cannot read result page · {exc}")
        finally:
            self.pending.pop(SWARM_RESULT_READ, None)

    def _request_comparison(self):
        if not self.pending.keys() & {SWARM_RESULT_READ, SWARM_DIFF_READ, "swarm.compare"}:
            self.pending["swarm.compare"] = asyncio.create_task(self._open_comparison(self.result_view))

    async def _open_comparison(self, result):
        from wairu.sessions.swarm_view import read_worker_comparison, read_worker_result_page
        from wairu.tui.swarm_comparison import SwarmComparison

        try:
            page = result.page
            ref = page.ref
            reports = await asyncio.to_thread(
                read_worker_comparison, self.journal, self.workspace, ref.batch, f"{ref.ordinal}@{ref.generation}",
                "previous", left_page=page.number, left_receipt=ref.receipt,
            )
            tree = self.surface.tree
            if tree is None or self.result_view is not result or result.page is not page or self.diff_view is not None:
                return
            view = SwarmComparison(
                reports, partial(read_worker_result_page, self.journal, self.workspace), self._close_comparison,
                stage=partial(self.stage_comparison, self) if self.stage_comparison is not None else None,
                review=partial(self.review_comparison, roster=self) if self.review_comparison is not None else None,
            )
            tree.mount(self.surface, view)
            self.surface.set_tracks([Length.cells(0), Length.cells(0), Length.fill()])
            result.set_visibility(Visibility.HIDDEN)
            self.comparison_view = view
            tree.focus_manager.request_focus(view.focus, "compare-predecessor")
        except (OSError, ValueError, sqlite3.Error) as exc:
            result.show_hint(str(exc))
        finally:
            self.pending.pop("swarm.compare", None)

    def _close_comparison(self, view):
        tree, result = self.surface.tree, self.result_view
        if tree is not None and result is not None and self.comparison_view is view:
            self.comparison_view = None
            result.set_visibility(Visibility.VISIBLE)
            tree.focus_manager.request_focus(result.text, "swarm-result")
            tree.unmount(view.identifier)
            self.surface.set_tracks([Length.cells(0), Length.fill()])

    def _close_result(self):
        tree, view = self.surface.tree, self.result_view
        if tree is None or view is None:
            return
        self.result_view = None
        self.root.set_visibility(Visibility.VISIBLE)
        tree.focus_manager.request_focus(self.result_return_focus or self.graph, "swarm-roster")
        self.result_return_focus = None
        tree.unmount(view.identifier)
        self.surface.set_tracks([Length.fill()])

    def _request_diff(self, ref):
        if not self._permits(SWARM_DIFF_READ):
            target = self.result_view.hint if self.result_view is not None else self.status
            target.set_text("Edit review is unavailable on this host")
        elif SWARM_DIFF_READ not in self.pending and SWARM_RESULT_READ not in self.pending:
            self.pending[SWARM_DIFF_READ] = asyncio.create_task(self._open_diff(ref))

    async def _read_diff(self, ref, *, operation=None, page=1):
        if self.connection is None:
            return await asyncio.to_thread(read_swarm_diff, self.journal, self.workspace, ref.batch, ref.ordinal,
                                           generation=ref.generation, receipt=ref.receipt, operation=operation, page=page)
        options = {"operation": operation} if operation is not None else {}
        return await self._action(SWARM_DIFF_READ, {**ref.coordinates(), "page": page, **options})

    async def _open_diff(self, ref):
        from wairu.tui.turn_diff_view import TurnDiffView

        parent = self.result_view or self.root
        try:
            report = await self._read_diff(ref)
            tree = self.surface.tree
            if tree is None or self.tree_view is not None or parent is not (self.result_view or self.root):
                return
            if self.result_view and self.result_view.page.ref != ref:
                return
            if not report["operations"]:
                raise ValueError("No recorded file edits for this worker result")
            view = TurnDiffView(report, Path(report["checkout"]), partial(self._read_diff, ref), self._close_diff,
                                formatter=format_swarm_diff, return_to="result" if self.result_view else "roster",
                                read_async=True)
            self.diff_return_focus = tree.focused_widget
            tree.mount(self.surface, view)
            parent.set_visibility(Visibility.HIDDEN)
            self.diff_view = view
            self.surface.set_tracks([*([Length.cells(0)] * (2 if self.result_view else 1)), Length.fill()])
            tree.focus_manager.request_focus(view.list, "swarm-diff")
        except (OSError, ValueError, sqlite3.Error) as exc:
            target = self.result_view.hint if self.result_view is not None else self.status
            target.set_text(f"Cannot read worker edits · {exc}")
        finally:
            self.pending.pop(SWARM_DIFF_READ, None)

    def _close_diff(self, view):
        tree = self.surface.tree
        if self.diff_view is not view or tree is None:
            return
        self.diff_view = None
        (self.result_view or self.root).set_visibility(Visibility.VISIBLE)
        tree.focus_manager.request_focus(self.diff_return_focus or self.graph, "swarm-diff-close")
        self.diff_return_focus = None
        tree.unmount(view.identifier)
        self.surface.set_tracks([Length.cells(0), Length.fill()] if self.result_view else [Length.fill()])

    def _queue_peer_review(self, tokens, done):
        action, fields = _PEER_COMMANDS[tokens[0]]
        picker = tokens == ["/link-peers"] and self._permits(_PEER_CANDIDATES)
        if not picker and len(tokens) != 1 + len(fields):
            usage = " ".join((tokens[0], *(field.upper() for field in fields)))
            self._reject(done, f"Enter {usage}")
            return
        if not self._permits(_PEER_APPLY) or not self._permits(_PEER_PREVIEW):
            self._reject(done, "This attachment cannot grant peer permissions")
            return
        if (self.peer_review or self.peer_picker.callback is not None
                or any(method in self.pending for method in (_PEER_PREVIEW, _PEER_APPLY, _PEER_CANDIDATES, _PEER_RECEIPT))):
            self._reject(done, "A peer permission is already being reviewed")
            return
        if picker:
            saved = next((plan for plan, _ in self._unconfirmed_peer_plans.values() if "heads" in plan["request"]), None)
            if saved is not None:
                self._review_peer_request(saved["request"], done)
            elif not self.last_roster.get("peer_group"):
                self._reject(done, "Choose a batch enrolled in a peer group")
            elif self.last_roster.get("peer_group_revoked"):
                self._reject(done, "The peer group has been revoked")
            else:
                self._queue_peer_candidates(done)
            return
        request = {"action": action, **dict(zip(fields, tokens[1:], strict=True))}
        if action == "wake":
            for name in ("activation_limit", "ttl_seconds"):
                value = request[name]
                if len(value) > 19 or not value.isascii() or not value.isdecimal():
                    self._reject(done, "Use positive integer activation count and lifetime")
                    return
                request[name] = int(value)
        self._review_peer_request(request, done)

    def _queue_peer_candidates(self, done, sender=None, after=None):
        self.pending[_PEER_CANDIDATES] = asyncio.create_task(self._open_peer_candidates(done, sender, after))

    async def _open_peer_candidates(self, done, sender, after):
        params = {"batch_id": self.batch}
        if sender is not None:
            params["exclude"] = sender["target"]
        if after is not None:
            params["after"] = after
        try:
            page = await self._action(_PEER_CANDIDATES, params)
            if (page.get("schema"), page.get("batch_id"), page.get("group_id")) != (
                PEER_CANDIDATES, self.batch, self.last_roster.get("peer_group"),
            ):
                raise ValueError("The host returned a different peer group")
            if not page["candidates"]:
                raise ValueError("No active reviewers in another batch" if sender else "No active reviewers in this group")
            if not self.peer_picker.show(page, sender, partial(self._choose_peer, done, sender)):
                raise ValueError("Could not open the peer picker")
        except (TypeError, KeyError, ValueError, OSError, sqlite3.Error) as exc:
            self._reject(done, str(exc))
        finally:
            self.pending.pop(_PEER_CANDIDATES, None)

    def _choose_peer(self, done, sender, chosen, after):
        if after is not None:
            self._queue_peer_candidates(done, sender, after)
        elif chosen is None:
            self._reject(done, "Peer picker closed")
        elif sender is None:
            self._queue_peer_candidates(done, chosen)
        else:
            roles = {"sender": sender, "recipient": chosen}
            self._review_peer_request({
                "action": "link", **{role: row["worker_id"] for role, row in roles.items()},
                "heads": {role: {field: row[field] for field in ("target", "generation")} for role, row in roles.items()},
            }, done)

    def _review_peer_request(self, request, done):
        try:
            validate_peer_request(request)
        except ValueError as exc:
            self._reject(done, str(exc))
            return
        key = json.dumps(request, sort_keys=True)
        self.pending[_PEER_PREVIEW] = asyncio.create_task(self._open_peer_review(key, request, done))

    async def _open_peer_review(self, key, request, done):
        try:
            saved = self._unconfirmed_peer_plans.get(key)
            plan = saved[0] if saved else await self._action(_PEER_PREVIEW, {"batch_id": self.batch, "request": request})
            if (plan.get("schema"), plan.get("batch_id"), plan.get("request")) != (
                PEER_AUTHORITY_PLAN, self.batch, request,
            ):
                raise ValueError("The host returned a different peer permission")
            body = format_peer_authority(plan)
            self.peer_dialog.set_title("Review peer permission" if key not in self._unconfirmed_peer_plans else
                                       "Recover confirmed peer permission")
            self.peer_dialog.set_body(body[:256])
            self.peer_view.set_text(body)
            self.peer_view.scroll_to_line(0)
            self.peer_dialog.set_actions([{"label": "Back", "role": "default"}, {"label": "Confirm"}])
            self.peer_review = (key, plan, done)
            if not self.peer_dialog.open():
                raise ValueError("Could not open the peer permission review")
        except (TypeError, KeyError, ValueError, OSError, sqlite3.Error) as exc:
            self.peer_review = None
            self._reject(done, str(exc))
        finally:
            self.pending.pop(_PEER_PREVIEW, None)

    def _close_peer_review(self, result):
        review, self.peer_review = self.peer_review, None
        if review is None:
            return
        key, plan, done = review
        if result.reason == "action" and result.action_index == 1:
            self.pending[_PEER_APPLY] = asyncio.create_task(self._commit_peer_review(key, plan, done))
        else:
            self._reject(done, "Peer permission review closed")

    async def _commit_peer_review(self, key, plan, done):
        draft = self.composer.value if self.composer is not None and self.composer.submission_pending else None
        try:
            if not self._permits(_PEER_APPLY):
                self._reject(done, "A writable shared host is unavailable")
                return
            receipt = await self._action(_PEER_APPLY, self._peer_confirmation_args(plan))
        except OSError as exc:
            self._unconfirmed_peer_plans[key] = (plan, draft)
            self._reject(done, str(exc))
        except (ValueError, sqlite3.Error) as exc:
            self._unconfirmed_peer_plans.pop(key, None)
            self._reject(done, str(exc))
        else:
            self._unconfirmed_peer_plans.pop(key, None)
            self._show_peer_receipt(receipt)
            done(True, "")
        finally:
            self.pending.pop(_PEER_APPLY, None)

    def _peer_confirmation_args(self, plan):
        return {"batch_id": self.batch, "request": plan["request"], "expected": plan["digest"]}

    @staticmethod
    def _matches_peer_receipt(receipt, params):
        return (
            isinstance(receipt, dict) and receipt.get("digest") == params["expected"]
            and receipt.get("action") == params["request"]["action"]
            and isinstance(receipt.get("group_id"), str)
            and (receipt["action"] != "wake" or isinstance(receipt.get("id"), str))
        )

    def _show_peer_receipt(self, receipt):
        if receipt["action"] == "wake":
            message = f"Wake grant {receipt['id']} recorded"
        elif receipt["action"] == "link":
            message = f"Peer direction linked · {receipt['group_id']}"
        else:
            message = f"Peer group {receipt['group_id']} created"
        self.status.set_text(message)

    async def _recover_peer_confirmations(self):
        try:
            for key, retries in tuple(self._peer_receipt_lookups.items()):
                self._peer_receipt_lookups.pop(key, None)
                saved = self._unconfirmed_peer_plans.get(key)
                if saved is None:
                    continue
                plan, draft = saved
                params = self._peer_confirmation_args(plan)
                command_key = json.dumps([_PEER_APPLY, params], sort_keys=True)
                command_id = self._unconfirmed.get(command_key)
                if command_id is None:
                    continue
                try:
                    response = await self._action(_PEER_RECEIPT, {**params, "command_id": command_id})
                except OSError:
                    self.status.set_text("Shared host unavailable · action outcome unconfirmed")
                    return
                except HostError as exc:
                    if retries and exc.error["code"] in {"busy", "unavailable", "internal_error"}:
                        self._peer_receipt_lookups[key] = retries - 1
                        self.status.set_text(f"Peer confirmation pending · {exc}")
                    else:
                        self.status.set_text(f"Peer confirmation unconfirmed · {exc}")
                    continue
                except ValueError as exc:
                    self.status.set_text(str(exc))
                    continue
                if response["receipt"] is None:
                    self.status.set_text("Peer confirmation pending · reopen the review to retry")
                    continue
                self._unconfirmed_peer_plans.pop(key)
                self._unconfirmed.pop(command_key, None)
                if self.composer is not None and not self.composer.submission_pending and self.composer.value == draft:
                    self.composer.set_text("")
                self._show_peer_receipt(response["receipt"])
        finally:
            self.pending.pop(_PEER_RECEIPT, None)

    def _stop_selection(self, node):
        selected = self.graph.selected_task_ids
        if not selected and self.graph.selected_node == node:
            selected = (node.task_id,)
        if (node.task_id not in selected or self.batch in self.pending
                or any(task_id not in self.eligible or task_id in self.pending for task_id in selected)):
            return None
        return [self.eligible[task_id] for task_id in selected]

    def can_cancel(self, node, context) -> bool:
        selection = self._stop_selection(node)
        if not selection:
            return False
        method = "swarm.stop" if len(selection) == 1 else "swarm.stop.members"
        return self._permits(method) and len({generation for _, generation in selection}) == 1

    def cancel(self, node, context) -> CommandResult:
        if not self.can_cancel(node, context):
            return CommandResult.failed("Select active members of the current generation")
        selection = self._stop_selection(node)
        member, generation = selection[0]
        if len(selection) == 1:
            target = node.task_id
            method, params = "swarm.stop", {"member": member}
        else:
            target = self.batch
            method, params = "swarm.stop.members", {"members": [ordinal for ordinal, _ in selection]}
        self.pending[target] = asyncio.create_task(self._stop(target, method, generation, params))
        return CommandResult.pending()

    async def _stop(self, target, method, generation, params) -> None:
        try:
            receipt = await self._action(method, {"batch_id": self.batch, "generation": generation, **params})
            self.status.set_text(format_members_stop(receipt).replace("\n", " · "))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(str(exc))
        finally:
            self.pending.pop(target, None)

    def can_retry(self, node, context):
        return bool((self.stage_retry is not None or self._permits("swarm.retry")) and not self.read_error
                    and self.batch not in self.pending
                    and self.retry_job is None and self._retry_selection(node))

    def _retry_selection(self, node):
        if self.graph.selected_node != node:
            return None
        marked = self.graph.selected_task_ids or (node.task_id,)
        restartable = (self.last_roster or {}).get("restartable", {}) if self.stage_retry is not None else {}
        available = {**self.retryable, **restartable}
        if any(key not in available for key in marked):
            return None
        targets = sorted(tuple(available[key]) for key in marked)
        if (self.stage_retry is not None or self.background_tasks is not None
                or (len(targets) == 1 and node.task_id in marked and not targets[0][1])):
            fresh = sorted(restartable[key][0] for key in marked if key in restartable)
            return targets, fresh
        return None

    def can_raise_approval(self, node, context):
        return False

    def can_open_log(self, node, context):
        if self.graph.selected_node != node or len(self.graph.selected_task_ids) > 1:
            return False
        if node.task_id == self.batch:
            return self._permits(_WAKE_HISTORY) and _WAKE_HISTORY not in self.pending and not self.wake_dialog.is_open
        return (self._member_ordinal(node.task_id) is not None and self._permits(_READ_PAGE)
                and self._permits(_READ_EVIDENCE) and _READ_PAGE not in self.pending and not self.worker_reads.is_open)

    def _member_ordinal(self, node_id):
        prefix, _, member = node_id.partition("/")
        if prefix == self.batch and len(member) <= 3 and member.isascii() and member.isdecimal() and 1 <= int(member) <= 128:
            return int(member)
        return None

    def retry(self, node, context):
        if not self.can_retry(node, context):
            return CommandResult.failed("Select workers eligible for retry")
        targets, fresh = self._retry_selection(node)
        generation, cursor = self.last_roster["generation"], self.last_roster["through_seq"]
        members = [ordinal for ordinal, _ in targets]
        unconfirmed = [ordinal for ordinal, unknown in targets if unknown]
        if self.stage_retry is not None:
            stage = self.stage_retry
            if self.scoped_owner_recovery and 0 < len(unconfirmed) < len(members):
                stage = partial(stage, retry_unknown_members=unconfirmed)
                unconfirmed = []
            asyncio.get_running_loop().call_soon(stage, self, generation, cursor, members, bool(unconfirmed), fresh)
        elif unconfirmed:
            numbers = " ".join(map(str, members))
            options = "--retry-unknown"
            hint = "Worker outcome unconfirmed · Enter authorizes retry"
            if self.background_tasks is not None and len(unconfirmed) < len(members):
                options = " ".join(f"--retry-unknown-member {ordinal}" for ordinal in unconfirmed)
                hint = "Enter authorizes resend for workers " + ", ".join(map(str, unconfirmed))
            self._stage_worker_message(f"/retry {generation} {cursor} {numbers} {options}", hint)
        else:
            self._enqueue_retry(generation, cursor, members, False)
        return CommandResult.pending()

    def _enqueue_retry(self, generation, cursor, members, unknown, done=None, *, retry_unknown_members=None):
        if self.batch in self.pending or self.retry_job is not None:
            if done:
                done(False, "Another batch request is being sent")
            return
        async def send():
            try:
                receipt = await self._action("swarm.retry", {
                    "batch_id": self.batch, "generation": generation, "at": cursor,
                    "members": members, "retry_unknown": unknown,
                    **({"retry_unknown_members": retry_unknown_members} if retry_unknown_members is not None else {}),
                })
                if job := receipt.get("job_id"):
                    self.retry_job = job
                    self.graph.tree_view.clear_selection()
                    self.status.set_text(f"Background retry {receipt['state']} · job {job}")
                else:
                    self.status.set_text(f"Retry {receipt['state']} for generation {generation}")
                if done:
                    done(True, "")
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.status.set_text(str(exc))
                if done:
                    done(False, str(exc))
            finally:
                self.pending.pop(self.batch, None)

        self.pending[self.batch] = asyncio.create_task(send())

    def raise_approval(self, node, context):
        return CommandResult.failed("No member approval")

    def open_log(self, node, context):
        if not self.can_open_log(node, context):
            return CommandResult.failed("Select a worker or the swarm batch")
        self.graph.focus_graph()
        if node.task_id == self.batch:
            self._request_receipt_page(None)
        else:
            self.read_member = self._member_ordinal(node.task_id)
            self._move_reads(None)
        return CommandResult.pending()

    def _move_reads(self, before):
        return self._request_reads(before=before)

    def _choose_read(self, read_id):
        return self._request_reads(read_id=read_id, before=self.read_before)

    def _request_reads(self, *, read_id=None, before=None):
        if _READ_PAGE in self.pending:
            return False
        self.pending[_READ_PAGE] = asyncio.create_task(self._load_reads(self.read_member, read_id, before))
        return True

    async def _load_reads(self, member, read_id, before):
        try:
            scope = {"batch_id": self.batch, "member": member}
            if read_id is None:
                page = await self._action(_READ_PAGE, {**scope, **({"before": before} if before is not None else {})})
                cursor = page.get("next_before")
                if (page.get("schema") != WORKER_READ_PAGE or page.get("batch_id") != self.batch or page.get("member") != member
                        or not isinstance(page.get("reads"), list) or len(page["reads"]) > READ_PAGE_SIZE
                        or (cursor is not None and (type(cursor) is not int or cursor < 1 or (before is not None and cursor >= before)))):
                    raise ValueError("The host returned a different worker read page")
                self.read_before = before
                self.worker_reads.display_page(page, before)
            else:
                report = await self._action(_READ_EVIDENCE, {**scope, "read_id": read_id})
                receipt = report.get("receipt", {})
                if (report.get("schema") != WORKER_READ_SCHEMA or report.get("batch_id") != self.batch
                        or receipt.get("member") != member or receipt.get("id") != read_id):
                    raise ValueError("The host returned a different worker read")
                self.worker_reads.display_read(report, before=before)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            self.status.set_text(f"Cannot inspect worker reads · {exc}")
        finally:
            self.pending.pop(_READ_PAGE, None)

    def _request_receipt_page(self, before, worker=None):
        if self.wake_dialog.is_open or _WAKE_HISTORY in self.pending:
            return
        self.pending[_WAKE_HISTORY] = asyncio.create_task(self._open_receipt_page(before, worker))

    async def _open_receipt_page(self, before, worker):
        title = "Worker messages" if worker else "Wake history"
        try:
            params = {"batch_id": self.batch, **({"before": before} if before is not None else {})}
            if worker:
                member_ref(worker)
                history = await self._action(WORKER_MESSAGE_HISTORY, {**params, "worker_id": worker})
                scope_matches = (history.get("schema"), history.get("worker_id")) == (WORKER_MESSAGE_HISTORY_SCHEMA, worker)
                page_size = WORKER_MESSAGE_PAGE_SIZE
            else:
                history = await self._action(_WAKE_HISTORY, params)
                scope_matches = (history.get("schema"), history.get("batch_id")) == (WAKE_HISTORY_SCHEMA, self.batch)
                page_size = PAGE_SIZE
            cursor = history.get("next_before")
            entries = history.get("entries")
            if (
                not scope_matches or not isinstance(entries, list) or len(entries) > page_size
                or (cursor is not None and (type(cursor) is not int or cursor < 1
                                           or (before is not None and cursor >= before)))
            ):
                raise ValueError("The host returned a different receipt history page")
            content = format_worker_messages(history) if worker else format_batch_wakes(history)
            actions = [{"label": "Back", "role": "default"}]
            self.receipt_worker = worker
            self.receipt_page_actions = {}
            if cursor is not None:
                self.receipt_page_actions[len(actions)] = cursor
                actions.append({"label": "Older"})
            if before is not None:
                self.receipt_page_actions[len(actions)] = None
                actions.append({"label": "Latest"})
            self.wake_dialog.set_title(title)
            self.wake_dialog.set_body(content[:256])
            self.wake_view.set_text(content)
            self.wake_view.scroll_to_line(0)
            self.wake_dialog.set_actions(actions)
            self.wake_dialog.open()
        except (TypeError, KeyError, OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(f"Cannot inspect {title.lower()} · {exc}")
        finally:
            self.pending.pop(_WAKE_HISTORY, None)

    def _close_receipt_page(self, result):
        if result.reason == "action" and result.action_index in self.receipt_page_actions:
            self._request_receipt_page(self.receipt_page_actions[result.action_index], self.receipt_worker)

    def _put(self, node: AgentGraphNode) -> None:
        model = self.graph.model
        previous = model.node(node.task_id)
        if previous is None:
            model.add_node(node)
        elif previous != node:
            if (
                previous.state in {AgentTaskState.FAILED, AgentTaskState.CANCELLED}
                and node.state
                in {AgentTaskState.SUCCEEDED, AgentTaskState.FAILED, AgentTaskState.CANCELLED}
                and previous.state != node.state
            ):
                # This reader may have missed the queued state of a new generation.
                model.replace_node(replace(previous, state=AgentTaskState.PENDING))
            model.replace_node(node)

    def _snapshot(self) -> dict:
        return read_swarm_roster(self.journal, self.workspace, self.batch, include_result_sequences=True)

    def show(self, roster: dict) -> None:
        self._show_view(project_swarm_view(self.batch, roster, owner_controls=self.stage_retry is not None))

    def _show_view(self, view: dict) -> None:
        previous = self.last_roster
        optional = {method for method in (_TREE, _TIMELINE, _USAGE, _WAKE_HISTORY, WORKER_MESSAGE_HISTORY, *_WORKER_MESSAGES, _PEER_APPLY, _PEER_CANDIDATES, _READ_PAGE,
                                          _READ_EVIDENCE, SWARM_RESULT_READ, SWARM_DIFF_READ, SWARM_LIVE, "swarm.stop", "swarm.retry",
                                          _DISPATCH)
                    if self._permits(method)}
        commands = self._composer_commands(view)
        has_worker = any(node.get("worker_id") for node in view["nodes"])
        if self.owner is not None:
            can_message = bool(view.get("steering") and view["eligible"] and self._permits("swarm.steer.member"))
        else:
            can_message = has_worker and self._can_draft_worker_message()
        if self.composer is None and (commands or can_message or _PEER_APPLY in optional
                                      or self._permits(_RECOVERY)):
            self._show_composer()
        if self.composer is not None:
            self.composer_hint.set_text(" · ".join(("Tab", *commands)))
        self._set_recovery_hint("/recovery · recover interrupted workers" if self._permits(_RECOVERY) else "")
        if previous == view and optional == self.optional_actions:
            return
        self.optional_actions = optional
        navigation = ["↑↓ Select", "Enter Details"]
        if "swarm.stop" in optional:
            if self.supports_actions or self.owner is not None:
                navigation.extend(("Space Mark", "c Stop selected members"))
            else:
                navigation.append("wairu swarm stop")
        elif ((self.background_tasks is not None or self.stage_retry is not None) and view["retryable"]
              or self.stage_retry is not None and view.get("restartable")):
            navigation.append("Space Mark")
        elif not (_DISPATCH in optional and view.get("dispatch_action")) and (
            self.connection is not None or self.embedded_close is not None
        ):
            navigation.insert(0, "Read-only roster")
        if self.review_findings is not None and view.get("council_receipts") and "Space Mark" not in navigation:
            navigation.append("Space Mark findings")
        navigation.append(self.close_label if self.embedded_close is not None else "Ctrl+Q Quit")
        if self.progress_grid is not None:
            navigation.insert(0, "Alt+P progress")
        self.graph_hint.set_text(" · ".join(navigation))
        shortcuts = ["o Result"] if SWARM_RESULT_READ in optional else []
        if _DISPATCH in optional and (action := view.get("dispatch_action")):
            shortcuts.insert(0, f"P {action.capitalize()} dispatch")
        if self.stage_brief is not None:
            shortcuts.append("a Brief to chat (selection)")
            if self.brief_read_bytes:
                shortcuts.append("A Brief with sources")
        if self._can_reuse(view):
            shortcuts.insert(0, "R Reuse assignments")
        if self.review_findings is not None and view.get("council_receipts"):
            shortcuts.append("v Copy council draft" if self.review_findings == self._copy_roster_council else "v Council")
        if SWARM_LIVE in optional:
            shortcuts.append("L Live")
        if SWARM_DIFF_READ in optional and any(node.get("worktree_edits") is True for node in view["nodes"]):
            shortcuts.append("p Edits")
        if can_message:
            shortcuts.append("m Message")
        if WORKER_MESSAGE_HISTORY in optional and has_worker:
            shortcuts.append("i Messages")
        if (self.supports_actions or self.embedded_close is not None) and (
            _WAKE_HISTORY in optional or {_READ_PAGE, _READ_EVIDENCE} <= optional
        ):
            shortcuts.append("l Reads/Wakes")
        if view["retryable"] and (self.stage_retry is not None or (
            "swarm.retry" in optional and (self.supports_actions or self.background_tasks is not None)
        )):
            shortcuts.insert(0, "r Retry workers")
        elif self.stage_retry is not None and view.get("restartable"):
            shortcuts.insert(0, "r Restart workers")
        self.graph_shortcuts.set_text(" · ".join(shortcuts))
        current = set()
        for item in view["nodes"]:
            current.add(item["id"])
            is_root = item["id"] == self.batch
            detail = item["detail"]
            if item.get("worker_id") and WORKER_MESSAGE_HISTORY in optional:
                detail += "\ni Messages"
            if is_root and _PEER_APPLY in optional:
                commands = "/peer-group-create"
                if view.get("peer_group"):
                    commands += "\n/link-peers" if _PEER_CANDIDATES in optional else "\n/link-peers SENDER RECIPIENT"
                    if not view.get("peer_tree_root") or view.get("peer_wake_tools"):
                        commands += "\n/grant-peer-wake SENDER RECIPIENT COUNT TTL_SECONDS"
                detail = detail + "\n\nPeer permissions in the composer\n" + commands
            log = "wake history" if is_root and _WAKE_HISTORY in optional else ""
            if self._member_ordinal(item["id"]) is not None and {_READ_PAGE, _READ_EVIDENCE} <= optional:
                log = "worker file reads"
            self._put(AgentGraphNode(
                item["id"], item["label"], delegated_by=item["parent"],
                log_link=log,
                state=_STATES.get(item.get("activity"), _STATES.get(item["state"], AgentTaskState.FAILED)), detail=detail,
            ))
        if previous is None:
            self.graph.tree_view.expand(self.batch)
        else:
            for item in reversed(previous["nodes"]):
                if item["id"] not in current:
                    self.graph.model.remove_node(item["id"])
        self.eligible = {key: tuple(value) for key, value in view["eligible"].items()}
        finding_receipts = view.get("council_receipts", ())
        finding_nodes = {node["id"] for node in view["nodes"]
                         if node.get("result", {}).get("receipt") in finding_receipts}
        if self.owner is not None and (marked := self.graph.selected_task_ids):
            if previous is not None and view["generation"] != previous["generation"]:
                self.graph.tree_view.clear_selection()
            else:
                self.graph.tree_view.replace_selection(tuple(key for key in marked if key in self.eligible or key in finding_nodes))
        if self.embedded_close is None and previous is not None and view["generation"] != previous["generation"]:
            self.graph.tree_view.clear_selection()
        self.retryable = {key: tuple(value) for key, value in view["retryable"].items()}
        if (self.background_tasks is not None or self.stage_retry is not None) and previous is not None:
            if view["generation"] != previous["generation"]:
                self.graph.tree_view.clear_selection()
            elif view["through_seq"] != previous["through_seq"] and (marked := self.graph.selected_task_ids):
                self.graph.tree_view.replace_selection(tuple(key for key in marked if key in finding_nodes))
        self.last_roster = view
        if self.progress_grid is not None:
            self.progress_grid.update_roster(view)
        if (notice := view["retry_notice"]) and notice != (previous or {}).get("retry_notice"):
            self.status.set_text(notice)

    async def _read_view(self):
        if self.connection is None:
            def project():
                return project_swarm_view(self.batch, self._snapshot(), owner_controls=self.stage_retry is not None)

            return await asyncio.to_thread(project)
        view = await self.connection.read(self.batch)
        previous = self.last_roster
        if previous and (view["through_seq"] < previous["through_seq"] or view["generation"] < previous["generation"]):
            raise ValueError("Shared host roster moved behind the last verified cursor")
        return view

    async def _update(self):
        try:
            view = await self._read_view()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.read_error = True
            self.composer_hint.set_text("Host unavailable")
            self._set_recovery_hint("")
            if self.connection is None and self.last_roster is None:
                raise
            if self.connection and self._unconfirmed_peer_plans:
                self.status.set_text("Shared host unavailable · action outcome unconfirmed")
            else:
                label = "Shared host unavailable" if self.connection else "Could not refresh roster"
                self.status.set_text(f"{label} · {exc}")
        else:
            was_unavailable = self.read_error
            self.read_error = False
            self._show_view(view)
            if was_unavailable:
                status = "Shared host connected · roster verified" if self.connection else "Roster refreshed"
                self.status.set_text(status)
                if self.diff_view is not None:
                    target = "result" if self.result_view else "roster"
                    self.diff_view.hint.set_text(f"Shared host reconnected · ←/→ pages · Esc {target}")
                elif self.result_view is not None:
                    self.result_view.show_hint("Shared host reconnected")
                if self.connection:
                    self._peer_receipt_lookups = (
                        dict.fromkeys(self._unconfirmed_peer_plans, self._peer_receipt_retries)
                        if self._permits(_PEER_RECEIPT) else {}
                    )
            if (
                self._peer_receipt_lookups and self._permits(_PEER_RECEIPT)
                and not self.peer_review and self.peer_picker.callback is None
                and not any(method in self.pending
                            for method in (_PEER_PREVIEW, _PEER_APPLY, _PEER_CANDIDATES, _PEER_RECEIPT))
            ):
                self.pending[_PEER_RECEIPT] = asyncio.create_task(self._recover_peer_confirmations())
        if self.retry_job is not None:
            await self._update_retry_job()

    async def _update_retry_job(self):
        job_id = self.retry_job
        try:
            job = await asyncio.to_thread(self.background_tasks.jobs.inspect, job_id)
        except (OSError, ValueError, sqlite3.Error):
            self.status.set_text(f"Could not read retry job {job_id}")
            return
        if job["state"] not in ACTIVE_JOB_STATES:
            self.retry_job = None
            message = "Background retry completed" if job["returncode"] == 0 else "Background retry did not complete"
            self.status.set_text(f"{message} · job {job_id}")

    async def _refresh(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            await self._update()

    async def follow_in_owner(self) -> None:
        try:
            await self._refresh()
        finally:
            pending = tuple(self.pending.values())
            if self.owner is None:
                for target, task in self.pending.items():
                    if target != self.batch or self.background_tasks is None:
                        task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def run(self) -> None:
        try:
            await self._update()
            async with asyncio.TaskGroup() as group:
                refresh = group.create_task(self._refresh())
                try:
                    await self.app.run_until_stopped()
                finally:
                    refresh.cancel()
                    if self.pending:
                        await asyncio.gather(*list(self.pending.values()))
        finally:
            if self.connection is not None:
                await self.connection.close()
