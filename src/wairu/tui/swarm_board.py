"""AVUI task graph, revision review and native receipt history."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, replace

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


@dataclass(frozen=True)
class _Review:
    key: str
    revision: int | str  # Task revision or exact proposal digest.
    actions: tuple[str, ...]
    evidence_sha256: str | None = None


def _text_view(identifier):
    view = TextView(WidgetConfig(identifier, focusable=True))
    view.set_wrap(TextWrap.WORD)
    view.set_selectable(True)
    return view


def _detail(task):
    lines = [f"{task['id']} · revision {task['revision']}", task["subject"], "", task["description"]]
    if spec := task.get("spec_task"):
        row = spec["task"]
        lines.extend(("", f"Spec task {row['id']} · {row['path']}:{row['line']}", f"SHA-256 {row['sha256']}"))
        for source in spec["sources"]:
            lines.append(f"Requirement · {source['path']}:{source['first']}-{source['last']}")
    if task["depends"]:
        lines.append("Prerequisites · " + ", ".join(task["depends"]))
    if task.get("blocked_by"):
        lines.append("Waiting for · " + ", ".join(task["blocked_by"]))
    if offer := task.get("offer"):
        lines.append(f"Offered to · {offer['worker_id']}")
    if owner := task.get("owner"):
        lines.extend(("", f"Claim · {owner['worker_id']} · generation {owner['generation']}",
                      f"Worker turn {owner['turn']} · step {owner['step']} · {owner['call_id']}"))
    if submission := task.get("submission"):
        lines.extend(("", "Submitted report", submission["report"],
                      f"Worker turn {submission['turn']} · step {submission['step']} · {submission['call_id']}"))
        if worktree := submission.get("worktree"):
            lines.append(f"Worktree · {worktree['assignment']}")
    if decision := task.get("decision"):
        lines.extend(("", f"Operator · {decision['action']}", decision["reason"]))
        if verification := decision.get("verification"):
            lines.extend(_verification_lines(verification))
        if reconciliation := decision.get("reconciliation"):
            lines.append(f"Spec reconciliation · {reconciliation['sha256']}")
    if proposal := task.get("proposal"):
        lines.extend(("", f"Proposed graph · {proposal['id']}", f"Coordinator turn · {proposal['turn']}"))
    if owner := task.get("coordinator"):
        lines.extend(("", f"Coordinator turn · {owner['turn']} · step {owner['step']} · {owner['call_id']}"))
    if plan := task.get("criterion_plan"):
        lines.append(f"Plan revision {plan['revision']} · acceptance #{plan['at']} · criterion {task['criterion_id']}")
        if criterion := task.get("criterion"):
            lines.extend((criterion["description"], "Checks · " + ", ".join(criterion["checks"])))
    return "\n".join(lines)


def _verification_lines(verification):
    lines = ["", f"Worktree verification · {verification['state']}"]
    if "head" in verification:
        lines.extend((f"Base {verification['base']}", f"Head {verification['head']}"))
    if reason := verification.get("reason"):
        lines.append(reason)
    for check in verification["checks"]:
        label = check.get("name") or f"Check {check['run'][:8]}"
        receipt = f" · receipt #{check['seq']}" if "seq" in check else ""
        lines.append(f"{label} · {check['state']}{receipt}")
    return lines


def _proposal_detail(proposal):
    lines = [f"Proposal {proposal['id']}", f"Digest {proposal['digest']}",
             f"Drafted on board #{proposal['board_at']} · {proposal['eligibility'].replace('_', ' ')}",
             f"Coordinator turn {proposal['source']['turn']} · step {proposal['source']['step']}"]
    if plan := proposal["plan"]:
        lines.extend(("", f"Reviewed plan revision {plan['revision']} · acceptance #{plan['at']}", plan["digest"]))
    if reason := proposal.get("reason"):
        lines.extend(("", f"Decision · {proposal['state']}", reason))
    for task in proposal["tasks"]:
        lines.extend(("", f"{task['id']} · {task['subject']}", task["description"]))
        if task["depends"]:
            lines.append("Prerequisites · " + ", ".join(task["depends"]))
        if criterion := task.get("criterion_id"):
            mapping = next(row for row in plan["criteria"] if row["id"] == criterion)
            lines.extend((f"Criterion {criterion} · {mapping['description']}", "Checks · " + ", ".join(mapping["checks"])))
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
        self.proposal_rows = None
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
        self.list_hint = Label("")
        self.history_pane = Stack(self.history_title, self.entries, self.list_hint, self.event_detail)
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
        actions = " · a actions" if self.access.can_assign else " · a review"
        self.graph_hint.set_text("Enter inspect · l history · p proposals"
                                 + (actions if writable else " · read-only") + " · Esc close")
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
        state = task["state"]
        if state == "pending":
            state = "offered" if task.get("offer") else "ready" if task["ready"] else "blocked"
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
        elif key == "p" and self.pane is self.overview and not self.graph.detail_focused:
            if not self.operation:
                self._start(self._load_proposals())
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
        writable = self.online and not (self.access.read_only or self.snapshot["revoked"])
        if self.online and task["state"] == "submitted" and task["submission"].get("worktree"):
            self._start(self._review_worktree(task, writable))
            return
        if not writable:
            self.feedback.set_text("The task board is read-only")
            return
        actions = _DECISIONS.get(task["state"], ())
        title = "Review"
        if self.access.can_assign and task["state"] == "pending":
            actions = () if task["blocked_by"] else ("offer",)
            if task.get("offer"):
                actions += ("withdraw",)
            title = "Assign"
        if not actions:
            self.feedback.set_text("No action is available for this task")
            return
        self._show_review(f"{title} {task['id']} · revision {task['revision']}", _detail(task),
                          _Review(task["id"], task["revision"], actions))

    async def _review_worktree(self, task, writable):
        detail = _detail(task)
        digest = None
        actions = ("return",)
        try:
            evidence = await self.access.evidence(task["id"], task["revision"])
            verification = evidence["verification"]
            detail += "\n".join(["", *_verification_lines(verification)])
            if not verification["required"] or verification["state"] == "passed":
                actions = ("accept", "return")
                digest = evidence["sha256"]
        except _ERRORS as exc:
            detail += f"\n\nWorktree verification unavailable · {exc}"
        self._show_review(f"Review {task['id']} · revision {task['revision']}", detail,
                          _Review(task["id"], task["revision"], actions, digest) if writable else None)

    def _show_review(self, title, detail, offer):
        self.offer = offer
        self.review_title.set_text(title)
        self.report.set_text(detail)
        self.report.scroll_to_line(0)
        labels = {"offer": "/offer WORKER_ID", "withdraw": "/withdraw"}
        commands = [labels.get(action, f"/{action} REASON") for action in offer.actions] if offer else []
        self.review_hint.set_text(" or ".join(commands) + " · Esc back" if commands else "Esc back")
        self.reason.set_text("")
        self.reason.set_visibility(Visibility.VISIBLE if offer else Visibility.HIDDEN)
        self.review.set_tracks([Length.cells(1), Length.fill(), Length.cells(2), Length.cells(3 if offer else 0)])
        self.feedback.set_text("")
        self._show_pane(self.review, self.reason if offer else self.report)

    def _submit_decision(self, draft, done):
        if not self.offer or self.operation:
            done(False, "No review is ready")
            return
        offer = self.offer
        words = draft.split(maxsplit=1)
        command = words[0] if words else ""
        action = command.removeprefix("/")
        argument = words[1].strip() if len(words) == 2 else ""
        if (not command.startswith("/") or action not in offer.actions or len(argument.encode()) > 1024
            or bool(argument) != (action != "withdraw")):
            done(False, "Enter one of the displayed commands")
            return
        is_proposal = isinstance(offer.revision, str)
        writable = self.access.can_review_proposals if is_proposal else not (self.access.read_only or self.snapshot["revoked"])
        if not self.online or not writable or (action in {"offer", "withdraw"} and not self.access.can_assign):
            done(False, "The task board is read-only")
            return
        self._start(self._decide(offer, action, argument, done))

    async def _decide(self, offer, action, argument, done):
        is_proposal = isinstance(offer.revision, str)
        try:
            if action in {"offer", "withdraw"}:
                decision = await self.access.assign(offer.key, offer.revision, argument or None)
            elif is_proposal:
                decision = await self.access.decide_proposal(offer.key, offer.revision, action, argument)
            else:
                evidence = offer.evidence_sha256 if action == "accept" else None
                decision = await self.access.decide(offer.key, offer.revision, action, argument, evidence_sha256=evidence)
        except _ERRORS as exc:
            if isinstance(exc, JournalConflict) or (isinstance(exc, HostError) and exc.error["code"] == "conflict"):
                feedback = str(exc) if is_proposal or offer.evidence_sha256 else "Task changed · review the current revision"
            elif isinstance(exc, OSError):
                feedback = "Decision reply unconfirmed · inspect board history"
            else:
                feedback = str(exc)
            done(False, feedback)
        else:
            if is_proposal:
                feedback = (f"Proposal accepted · {len(decision['published'])} tasks published"
                            if decision["state"] == "accepted" else "Proposal rejected")
            elif action in {"offer", "withdraw"}:
                result = "Offer recorded" if action == "offer" else "Offer withdrawn"
                feedback = f"{result} · {offer.key} · revision {decision['revision']}"
            else:
                feedback = f"Decision recorded · {offer.key} · revision {decision['revision']}"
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
        self.proposal_rows = None
        self.history_title.set_text(f"{key} history · board through #{page['through']}")
        self.list_hint.set_text("Enter inspect · w worker receipt · Esc board")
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
        if self.proposal_rows is not None:
            if key in self.proposal_rows and not self.operation:
                self._start(self._open_proposal(key))
        elif key in ("older", "newer") and not self.operation:
            before = self.older[-1] if key == "newer" else self.history["older_before"]
            self._start(self._load_history(self.history["id"], before, self.history["through"], shift=key))
        elif entry := self._entry(key):
            self.event_detail.set_text(f"{entry['action']} · {entry['time']}\n\n" + _detail(entry["task"]))
            self.event_detail.scroll_to_line(0)

    async def _load_proposals(self):
        view = await self.access.proposals()
        self.history = None
        self.proposal_rows = {entry["id"]: entry for entry in view["proposals"]}
        self.history_title.set_text(f"Task proposals · board #{view['board_at']}")
        self.list_hint.set_text("Enter inspect proposal · Esc board")
        rows = []
        for entry in self.proposal_rows.values():
            status = entry["eligibility"].replace("_", " ")
            tasks = ", ".join(entry["tasks"][:3])
            if len(entry["tasks"]) > 3:
                tasks += f" +{len(entry['tasks']) - 3}"
            rows.append({"id": entry["id"], "label": f"{status} · {tasks}"})
        self.entries.model.replace_all(rows)
        self.entries.move_cursor_edge(False)
        self.event_detail.set_text("Select a draft to inspect its tasks, prerequisites and criteria."
                                   if self.proposal_rows else "No coordinator task proposals yet.")
        self._show_pane(self.history_pane, self.entries)

    async def _open_proposal(self, identifier):
        proposal = await self.access.proposal(identifier)
        offer = None
        if self.access.can_review_proposals and proposal["state"] == "proposed":
            actions = ("accept", "reject") if proposal["eligibility"] == "ready" else ("reject",)
            offer = _Review(identifier, proposal["digest"], actions)
        self._show_review(f"Review task proposal · board #{proposal['board_at']}", _proposal_detail(proposal), offer)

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
