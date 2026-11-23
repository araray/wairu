"""AVUI task graph, revision review and native receipt history."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace

from avui import Application
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    AgentGraph,
    AgentGraphNode,
    AgentTaskState,
    Label,
    Stack,
    TextView,
    TextWrap,
)

from wairu.host.protocol import HostError
from wairu.sessions.journal import JournalConflict
from wairu.tui.trace_browser import TraceEntryList
from wairu.tui.trace_timeline_view import TraceTimelineView

_STATES = {
    "pending": AgentTaskState.PENDING, "claimed": AgentTaskState.RUNNING,
    "submitted": AgentTaskState.WAITING_APPROVAL, "completed": AgentTaskState.SUCCEEDED,
    "cancelled": AgentTaskState.CANCELLED,
}
_DECISIONS = {"claimed": ("release",), "submitted": ("accept", "return")}
_ERRORS = (OSError, ValueError, sqlite3.Error)


def _text_view(identifier):
    view = TextView(WidgetConfig(identifier, focusable=True))
    view.set_wrap(TextWrap.WORD)
    view.set_selectable(True)
    return view


def _detail(task):
    lines = [f"{task['id']} · revision {task['revision']}", task["subject"], "", task["description"]]
    if task["depends"]:
        lines.append("Prerequisites · " + ", ".join(task["depends"]))
    if task.get("blocked_by"):
        lines.append("Waiting for · " + ", ".join(task["blocked_by"]))
    if owner := task.get("owner"):
        lines.extend(("", f"Claim · {owner['worker_id']} · generation {owner['generation']}",
                      f"Worker turn {owner['turn']} · step {owner['step']} · {owner['call_id']}"))
    if submission := task.get("submission"):
        lines.extend(("", "Submitted report", submission["report"],
                      f"Worker turn {submission['turn']} · step {submission['step']} · {submission['call_id']}"))
    if decision := task.get("decision"):
        lines.extend(("", f"Operator · {decision['action']}", decision["reason"]))
    return "\n".join(lines)


class SwarmBoardView(Stack):
    def __init__(self, access, close):
        self.access, self.close = access, close
        self.snapshot = None
        self.online = True
        self.operation = None
        self.poll = None
        self.offer = None
        self.history = None
        self.older = []
        self.timeline = None
        self._router = None
        self._key_handlers = []

        self.title = Label("Swarm tasks")
        self.graph = AgentGraph(WidgetConfig("swarm-board-graph", focusable=True))
        self.graph_hint = Label("")
        self.overview = Stack(self.title, self.graph, self.graph_hint)
        self.overview.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])

        self.review_title, self.review_hint = Label(""), Label("")
        self.report = _text_view("swarm-board-report")
        self.reason = AgentComposer(WidgetConfig("swarm-board-reason", focusable=True),
                                    AgentComposerConfig(persist_history=False))
        self.reason.set_submission_handler(self._submit_decision)
        self.review = Stack(self.review_title, self.report, self.review_hint, self.reason)
        self.review.set_tracks([Length.cells(1), Length.fill(), Length.cells(2), Length.cells(3)])

        self.history_title = Label("")
        self.entries = TraceEntryList(self._activate_history, identifier="swarm-board-history")
        self.event_detail = _text_view("swarm-board-event")
        self.history_pane = Stack(self.history_title, self.entries, Label("Enter inspect · w worker receipt · Esc board"),
                                  self.event_detail)
        self.history_pane.set_tracks([Length.cells(1), Length.cells(7), Length.cells(1), Length.fill()])

        self.panes = Stack(self.overview, self.review, self.history_pane)
        self.pane = self.overview
        self.feedback = Label("")
        self.attention = Label("")
        super().__init__(self.panes, self.feedback, self.attention, id="swarm-task-board")
        self.set_tracks([Length.fill(), Length.cells(1), Length.cells(1)])
        self._show_pane(self.overview, self.graph)

    def on_mount(self):
        super().on_mount()
        self._router = self.tree.router
        for event in ("input.key.pressed", "input.text"):
            handler = self._router.add_handler(self, event, self._on_key, capture=True)
            self._key_handlers.append(handler)

    def on_unmount(self):
        for handler in self._key_handlers:
            self._router.remove_handler(handler)
        self._key_handlers.clear()
        self._router = None
        super().on_unmount()

    def _show_pane(self, pane, focus):
        self.pane = pane
        self.panes.set_tracks([Length.fill() if child is pane else Length.cells(0) for child in self.panes.children])
        for child in self.panes.children:
            child.set_visibility(Visibility.VISIBLE if child is pane else Visibility.HIDDEN)
        if self.tree is not None:
            self.tree.focus_manager.request_focus(focus, "swarm-board-pane")

    def show(self, snapshot):
        if self.snapshot is not None and snapshot["at"] < self.snapshot["at"]:
            return
        self.online = True
        self.title.set_text(f"Swarm tasks · board #{snapshot['at']}" + (" · revoked" if snapshot["revoked"] else ""))
        writable = not (self.access.read_only or snapshot["revoked"])
        self.graph_hint.set_text("Enter inspect · l history" + (" · a review" if writable else " · read-only") + " · Esc close")
        if snapshot == self.snapshot:
            return
        board = snapshot["id"]
        model = self.graph.model
        previous = {task["id"]: task for task in self.snapshot["tasks"]} if self.snapshot else {}
        if model.node(board) is None:
            model.add_node(AgentGraphNode(board, "Task board", detail=board))
        # Insert new task rows first. Drop superseded edges before adding any of
        # the new ones, so the view never mixes graphs into a transient cycle.
        changes = []
        for task in snapshot["tasks"]:
            if previous.get(task["id"]) == task:
                continue
            node = self._node(board, task)
            prior = model.node(node.task_id)
            if prior is None:
                model.add_node(replace(node, dependencies=()))
            elif prior.dependencies and prior.dependencies != node.dependencies:
                model.replace_node(replace(prior, dependencies=()))
            changes.append(node)
        for node in changes:
            model.replace_node(node)
        if not previous and snapshot["tasks"]:
            self.graph.tree_view.expand(board)
            self.graph.tree_view.move_cursor_edge(False)
            self.graph.tree_view.move_cursor(1)
        self.snapshot = snapshot

    @staticmethod
    def _node(board, task):
        state = "ready" if task["ready"] else "blocked" if task["state"] == "pending" else task["state"]
        return AgentGraphNode(f"{board}/{task['id']}", f"{task['id']} · r{task['revision']} {state} · {task['subject']}",
                              state=_STATES[task["state"]], delegated_by=board,
                              dependencies=tuple(f"{board}/{dep}" for dep in task["depends"]), detail=_detail(task))

    def _selected_task(self):
        node = self.graph.selected_node
        if not node or "/" not in node.task_id or not self.snapshot:
            return None
        key = node.task_id.partition("/")[2]
        return next((task for task in self.snapshot["tasks"] if task["id"] == key), None)

    def _on_key(self, context):
        payload = context.event.payload
        if not isinstance(payload, dict):
            return
        key = payload.get("key") or payload.get("text")
        if self.pane is self.timeline:
            return  # The timeline owns Escape and row navigation.
        if key == "Esc":
            if self.pane is self.overview and self.graph.detail_focused:
                return
            if not self.operation:
                action = self.close if self.pane is self.overview else self._return_to_board
                asyncio.get_running_loop().call_soon(action)
        elif key in {"a", "l"} and self.pane is self.overview and not self.graph.detail_focused:
            task = self._selected_task()
            if task and not self.operation:
                if key == "a":
                    self._review(task)
                else:
                    self.older.clear()
                    self._start(self._load_history(task["id"]))
        elif key == "w" and self.pane is self.history_pane:
            entry = self._entry(self.entries.cursor_key)
            if entry and "worker" in entry and not self.operation:
                self._start(self._open_timeline(entry))
        else:
            return
        context.mark_handled()
        context.prevent_default()

    def _return_to_board(self):
        self.offer = None
        self._show_pane(self.overview, self.graph)

    def _review(self, task):
        if not self.online or self.access.read_only or self.snapshot["revoked"]:
            self.feedback.set_text("The task board is read-only")
            return
        if not (actions := _DECISIONS.get(task["state"])):
            self.feedback.set_text("Select a claim or submitted report to review")
            return
        self.offer = (task["id"], task["revision"], actions)
        self.review_title.set_text(f"Review {task['id']} · revision {task['revision']}")
        self.report.set_text(_detail(task))
        self.report.scroll_to_line(0)
        self.review_hint.set_text(" or ".join(f"/{action} REASON" for action in actions) + " · Esc back")
        self.reason.set_text("")
        self.feedback.set_text("")
        self._show_pane(self.review, self.reason)

    def _submit_decision(self, draft, done):
        if not self.offer or self.operation:
            done(False, "No review is ready")
            return
        key, revision, actions = self.offer
        words = draft.strip().split(maxsplit=1)
        if len(words) != 2 or words[0] not in {f"/{action}" for action in actions} or len(words[1].encode()) > 1024:
            done(False, "Enter a displayed action and a reason of up to 1,024 bytes")
            return
        if not self.online or self.access.read_only or self.snapshot["revoked"]:
            done(False, "The task board is read-only")
            return
        self._start(self._decide(key, revision, words[0][1:], words[1], done))

    async def _decide(self, key, revision, action, reason, done):
        try:
            task = await self.access.decide(key, revision, action, reason)
        except _ERRORS as exc:
            if isinstance(exc, JournalConflict) or (isinstance(exc, HostError) and exc.error["code"] == "conflict"):
                feedback = "Task changed · review the current revision"
            elif isinstance(exc, OSError):
                feedback = "Decision reply unconfirmed · inspect board history"
            else:
                feedback = str(exc)
            done(False, feedback)
        else:
            feedback = f"Decision recorded · {key} · revision {task['revision']}"
            done(True, "")
        await self.refresh()
        self.feedback.set_text(feedback)
        self._return_to_board()

    def _start(self, operation):
        async def run():
            try:
                await operation
            except _ERRORS as exc:
                self.feedback.set_text(str(exc))
            finally:
                self.operation = None

        self.operation = asyncio.create_task(run())

    def _entry(self, sequence):
        return next((row for row in self.history["entries"] if row["sequence"] == sequence), None) if self.history else None

    async def _load_history(self, key, before=None, through=None, *, shift=None):
        page = await self.access.history(key, before=before, through=through)
        if shift == "older":
            self.older.append(self.history.get("before"))
        elif shift == "newer":
            self.older.pop()
        self.history = {**page, "before": before}
        self.history_title.set_text(f"{key} history · board through #{page['through']}")
        rows = [{"id": "newer", "label": "Newer entries"}] if self.older else []
        for entry in page["entries"]:
            rows.append({"id": entry["sequence"],
                         "label": f"#{entry['sequence']} · revision {entry['task']['revision']} · {entry['action']}"})
        if page["older_before"]:
            rows.append({"id": "older", "label": "Older entries"})
        self.entries.model.replace_all(rows)
        self.entries.move_cursor_edge(False)
        if self.older:
            self.entries.move_cursor(1)
        self._activate_history(page["entries"][0]["sequence"])
        self._show_pane(self.history_pane, self.entries)

    def _activate_history(self, key):
        if key in ("older", "newer") and not self.operation:
            before = self.older[-1] if key == "newer" else self.history["older_before"]
            self._start(self._load_history(self.history["id"], before, self.history["through"], shift=key))
        elif entry := self._entry(key):
            self.event_detail.set_text(f"{entry['action']} · {entry['time']}\n\n" + _detail(entry["task"]))
            self.event_detail.scroll_to_line(0)

    async def _open_timeline(self, entry):
        result = await self.access.timeline(self.history["id"], entry["sequence"])
        if self.tree is None:
            return
        view = TraceTimelineView(result["timeline"], self._close_timeline, selected=result["selected"],
                                 return_label="Return to task history")
        self.tree.mount(self.panes, view)
        self.timeline = view
        self._show_pane(view, view.selection)

    def _close_timeline(self):
        def close():
            view, self.timeline = self.timeline, None
            if view and self.tree is not None:
                self.tree.unmount(view.identifier)
                self._show_pane(self.history_pane, self.entries)

        asyncio.get_running_loop().call_soon(close)

    async def refresh(self):
        try:
            revision = self.snapshot["at"] if self.snapshot else None
            snapshot = await self.access.snapshot(if_at=revision)
            if snapshot.get("unchanged"):
                snapshot = self.snapshot
            self.show(snapshot)
        except _ERRORS:
            self.online = False
            self.title.set_text("Swarm tasks · board unavailable · retrying")

    def start(self):
        async def poll():
            while True:
                await asyncio.sleep(0.35)
                await self.refresh()

        self.poll = asyncio.create_task(poll())

    async def shutdown(self):
        if self.poll:
            self.poll.cancel()
            await asyncio.gather(self.poll, return_exceptions=True)
        if self.operation:
            await asyncio.gather(self.operation, return_exceptions=True)


async def inspect_board(access, *, backend=None):
    app = Application(id="wairu-swarm-board", title="Wairu shared tasks", backend=backend)
    view = SwarmBoardView(access, lambda: app.stop(reason="board closed"))
    view.show(await access.snapshot())
    app.set_root(view)
    view.start()
    try:
        await app.run_until_stopped()
    finally:
        await view.shutdown()
