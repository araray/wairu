"""Inspect the conversation's jobs and swarm workers through AVUI."""

from __future__ import annotations

import asyncio
import sqlite3
from functools import partial
from uuid import uuid4

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, Stack, TextView, TextWrap

from wairu.host.job_access import LocalJobAccess, plain_output
from wairu.sessions.live_response import live_response_supported
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_job_notices import review_history_label
from wairu.sessions.swarm_view import WorkerResultRef
from wairu.sessions.tasks import task_label
from wairu.tui.job_output import open_job_output
from wairu.tui.trace_browser import TraceEntryList
from wairu.tui.worker_live_view import WorkerLiveDialog


class TaskBrowser(Stack):
    def __init__(self, store, rows, close, open_council, review_comparison, review_edit=None, *,
                 review_page=None, review_before=None, review_result=None, review_batch=None, launch_swarm=None,
                 draft_findings=None, draft_assignment=None, focused_launch=False, review_checked_result=None):
        self.store, self.close = store, close
        self.open_council = open_council
        self.review_comparison = review_comparison
        self.review_edit = review_edit
        self.review_result = review_result
        self.review_checked_result = review_checked_result
        self.review_batch = review_batch
        self.launch_swarm = launch_swarm
        self.focused_launch = focused_launch
        self.pending_launch = None
        self.draft_findings = draft_findings
        self.draft_assignment = draft_assignment
        self.batch = self.worker = self.output = self.operation = None
        self.swarm_inspection = self.tree_root = None
        self.has_review_tree = False
        self.watch = None
        self.output_scroll = 0
        self.router = None
        self.key_handlers = []
        self.rows = {}
        self.review_page = review_page
        self.review_cursors = [review_before]
        self.review_selection = None
        self.nodes = {}
        self.stop_targets = {}
        self.message_targets = {}
        self.message_target = self.message_attempt = None
        self.message_inboxes = {}
        self.inbox_position = self.inbox_body = None
        self.follow_targets = {}
        self.follow_up = False
        self.retry_targets = {}
        self.retry_marks = {}
        self.council_targets = {}
        self.result_targets = {}
        self.edit_targets = {}
        self.worker_diff = self.assignment_view = None
        self.result_page = None
        self.result_refs = ()
        self.compare_ref = self.comparison = None
        self.retry_review = self.retry_attempt = self.retry_job = None
        self.retry_failure = None
        self.settlement = None
        self.title = Label("Tasks")
        self.hint = Label("")
        self.selection = TraceEntryList(self.activate, identifier="task-entries")
        self.detail = TextView(WidgetConfig("task-detail", focusable=True, tab_index=2))
        self.detail.set_selectable(True)
        self.detail.set_wrap(TextWrap.WORD)
        self.editor = AgentComposer(
            WidgetConfig("task-worker-message", focusable=True, tab_index=3),
            AgentComposerConfig(persist_history=False),
        )
        self.editor.set_submission_handler(self._submit_message)
        self.editor.set_visibility(Visibility.HIDDEN)
        self.live = WorkerLiveDialog(self._read_live)
        self.panel = Stack(self.title, self.selection, self.detail, self.hint, self.editor, self.live, id="task-list")
        super().__init__(self.panel, id="task-browser")
        self.set_tracks([Length.fill()])
        if review_page is not None:
            self._show_reviews(review_page)
        else:
            self.show_tasks(rows)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handlers = [
            self.router.add_handler(self, kind, self._key, capture=True)
            for kind in ("input.key.pressed", "input.text")
        ]

    def on_unmount(self):
        for handle in self.key_handlers:
            self.router.remove_handler(handle)
        self.key_handlers.clear()
        if self.operation is not None and not self.operation.done():
            self.operation.cancel()
        if self.watch is not None:
            self.watch.cancel()
        super().on_unmount()

    async def shutdown(self):
        if self.operation is not None and not self.operation.done():
            self.operation.cancel()
            await asyncio.gather(self.operation, return_exceptions=True)
        if self.watch is not None:
            self.watch.cancel()
            await asyncio.gather(self.watch, return_exceptions=True)
        if self.output is not None:
            await self.output.shutdown()

    def _key(self, context):
        if (self.live.is_open or self.comparison is not None or self.worker_diff is not None
                or self.assignment_view is not None or self.swarm_inspection is not None):
            return
        payload = context.event.payload
        key = payload.get("text") if context.event.type == "input.text" else payload.get("key")
        if self.result_page is not None:
            if key in ("Esc", "Escape"):
                if self.operation is None or self.operation.done():
                    self._close_worker_result()
            elif key in ("Left", "Right", "[", "]"):
                self._step_worker_result(key)
            elif key == "d":
                self._compare_result(self.result_page.ref)
            elif key == "p":
                self._request_worker_diff(self.result_page.ref)
            elif key == "t":
                self._start(self._open_worker_timeline, self.result_page)
            elif key == "x":
                ref = self.result_page.ref
                self._start(self._open_worker_assignment, ref.batch, ref.ordinal)
            elif (key == "v" and self.review_result is not None and self.result_page.state == "completed"
                  and not self.result_page.owner_only):
                if self.operation is None or self.operation.done():
                    asyncio.get_running_loop().call_soon(self.review_result, self, self.result_page)
            elif key == "V" and self.review_checked_result is not None and self.result_page.verified_draft:
                if self.operation is None or self.operation.done():
                    asyncio.get_running_loop().call_soon(self.review_checked_result, self, self.result_page)
            elif key == "a" and self.draft_findings is not None and self.result_page.state == "completed":
                if self.operation is None or self.operation.done():
                    asyncio.get_running_loop().call_soon(self.draft_findings, self, self.result_page)
            else:
                return
        elif self.retry_review is not None:
            if key in ("Esc", "Escape"):
                if self.operation is None or self.operation.done():
                    self._close_retry_review()
            elif key == "Enter":
                self._request_retry(self.retry_review)
            else:
                return
        elif self.inbox_position is not None:
            if key in ("Esc", "Escape"):
                self._close_inbox()
            elif key == "r":
                self._start(self._refresh_swarm, self.batch)
            else:
                return
        elif key in ("Esc", "Escape"):
            if self.output is not None:
                self._start(self._close_output)
            elif self.message_target is not None:
                if self.editor.submission_pending or (self.operation is not None and not self.operation.done()):
                    self.hint.set_text("Queuing follow-up…" if self.follow_up else "Sending message…")
                else:
                    self._close_message()
            elif self.tree_root:
                self._start(self._refresh_swarm, self.tree_root)
            elif self.pending_launch is not None:
                self._leave_launch()
            elif self.batch and not self.focused_launch:
                self._start(self._refresh_tasks)
            else:
                self.close(self)
        elif self.output is not None or self.message_target is not None:
            return
        elif self.pending_launch is not None:
            if key == "r":
                self._watch_launch()
            elif key in ("o", "s") and (job := self.pending_launch[1]):
                self._start(self._follow, job, "stderr" if key == "s" else "stdout")
            else:
                return
        elif self.launch_swarm is not None and self.batch is None and (key == "F2" or (key == "Enter" and not self.rows)):
            if self.operation is None or self.operation.done():
                asyncio.get_running_loop().call_soon(self.launch_swarm, self)
        elif key == "n" and self.has_review_tree:
            self._start(self._open_swarm_tree)
        elif key == "i" and self.batch:
            position = self._selected_worker()
            if position not in self.message_inboxes:
                self.hint.set_text("Select a worker with recorded messages.")
            elif self.operation is not None and not self.operation.done():
                self.hint.set_text("Wait for the roster to finish updating, then press i again.")
            else:
                self.inbox_position = self.worker = position
                self._render_inbox()
                self._focus(self.selection)
        elif key == "L" and self.batch and live_response_supported():
            target = self.stop_targets.get(self._selected_worker())
            if target is None:
                self.hint.set_text("Select one active worker for its live preview")
            elif not self.live.show_worker(*member_ref(target.position), target.generation):
                self.hint.set_text("Could not open the live preview")
        elif key == "c" and self.batch:
            target = self.stop_targets.get(self._selected_worker())
            if target is None:
                self.hint.set_text("Select a queued or running worker to stop.")
            elif not self._start(self._stop_worker, self.batch, target):
                self.hint.set_text("Wait for the current roster operation, then press c again.")
        elif key in ("m", "f") and self.batch:
            follow = key == "f"
            targets = self.follow_targets if follow else self.message_targets
            target = targets.get(self._selected_worker())
            if target is None:
                self.hint.set_text("Select a settled reviewer with a saved conversation." if follow
                                   else "Select a worker with an open inbox.")
            elif self.operation is not None and not self.operation.done():
                self.hint.set_text(f"Wait for the current roster operation, then press {key} again.")
            else:
                self._open_message(target, follow=follow)
        elif key == "S" and self.batch and self.settlement is not None:
            self._start(self._settle_swarm, self.batch, self.settlement)
        elif key in ("Space", " ") and self.batch and self.tree.focused_widget is self.selection:
            self._mark_retry(self.selection.cursor_key)
        elif key == "t" and self.batch:
            selected = self._selected_worker()
            target = self.retry_targets.get(selected)
            targets = tuple(sorted(self.retry_marks.values(), key=lambda item: item.ordinal))
            if not targets and target is not None:
                targets = (target,)
            if self.retry_job is not None:
                self.hint.set_text("A background retry is already queued or running.")
            elif not targets:
                self.hint.set_text("Select a worker eligible for retry.")
            elif self.operation is not None and not self.operation.done():
                self.hint.set_text("Wait for the current roster operation, then press t again.")
            elif self._clear_stale_retry_marks():
                self._render_swarm(self.selection.cursor_key)
                self.hint.set_text("The roster changed. Review and mark the workers again.")
            elif any(item.unknown for item in targets):
                self._review_retry(selected, targets)
            else:
                self._request_retry(targets)
        elif key == "v" and self.batch:
            position = self._selected_worker()
            if self.operation is not None and not self.operation.done():
                self.hint.set_text("Wait for the roster to finish updating, then press v again.")
            elif position == self.batch and self.review_batch is not None and self.council_targets:
                refs = tuple(self.result_targets[key][-1] for key in self.council_targets if key in self.result_targets)
                if refs:
                    self.review_batch(self, refs)
                else:
                    self.hint.set_text("No completed results have a saved receipt.")
            elif target := self.council_targets.get(position):
                self.open_council(self, self.batch, *target)
            else:
                self.hint.set_text("Select a completed reviewer with a saved finding.")
        elif key == "o" and self.batch:
            refs = self.result_targets.get(self._selected_worker())
            if not refs:
                self.hint.set_text("Select a worker with a saved result.")
            elif not self._start(self._open_worker_result, refs, refs[-1], 1):
                self.hint.set_text("Wait for the current roster operation, then press o again.")
        elif key == "x" and self.batch:
            position = self._selected_worker()
            if position not in self.nodes or position == self.batch:
                self.hint.set_text("Select a worker to read its recorded assignment.")
            else:
                self._start(self._open_worker_assignment, *member_ref(position))
        elif key == "d" and self.batch:
            refs = self.result_targets.get(self._selected_worker())
            self._compare_result(refs[-1] if refs else None)
        elif key == "p" and self.batch:
            refs = self.edit_targets.get(self._selected_worker())
            self._request_worker_diff(refs[-1] if refs else None)
        elif key == "s" and self.batch and self.retry_failure is not None:
            self._start(self._follow, self.retry_failure, "stderr")
        elif key == "r":
            if self.batch:
                self._start(self._refresh_swarm, self.batch)
            else:
                self.refresh()
        elif self.review_page is not None and self.batch is None and key in ("[", "]"):
            if key == "[" and self.review_page["next_before"] is not None:
                self._start(self._read_reviews, [*self.review_cursors, self.review_page["next_before"]])
            elif key == "]" and len(self.review_cursors) > 1:
                self._start(self._read_reviews, self.review_cursors[:-1])
        elif key in ("s", "o") and not self.batch:
            row = self.rows.get(self.selection.cursor_key)
            if not row or row["kind"] == "review":
                return
            job = row["id"] if row["kind"] == "job" else row.get("job_id")
            if job is None:
                return
            self._start(self._follow, job, "stderr" if key == "s" else "stdout")
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _selected_worker(self):
        return self.selection.cursor_key if self.tree.focused_widget is self.selection else self.worker

    async def _read_live(self, batch, member, generation):
        return await asyncio.to_thread(self.store.live_worker, batch, member, generation)

    def _start(self, action, *args):
        if self.operation is not None and not self.operation.done():
            return False
        self.operation = asyncio.create_task(self._run(action, *args))
        return True

    def refresh(self):
        self._start(self._refresh_tasks)

    def follow_launch(self, batch, job):
        if not self.mounted or self.pending_launch is not None:
            return
        self.pending_launch = (batch, job)
        self.title.set_text(f"Background swarm {batch}")
        self._menu([{"id": batch, "label": "Checking swarm admission…"}], batch)
        self._show_detail(f"Job {job}" if job is not None else "")
        self.hint.set_text(self._launch_actions())
        self._focus(self.selection)
        self._watch_launch()

    def _launch_actions(self):
        back = "Esc chat" if self.focused_launch else "Esc swarms" if self.launch_swarm is not None else "Esc tasks"
        logs = "o stdout · s stderr · " if self.pending_launch[1] is not None else ""
        return f"{logs}r refresh · {back}"

    def _watch_launch(self):
        if self.watch is None or self.watch.done():
            self.watch = asyncio.create_task(self._follow_launch(self.pending_launch))

    async def _follow_launch(self, target):
        while self.pending_launch == target:
            if self.output is None:
                self._start(self._refresh_launch, *target)
            await asyncio.sleep(0.3)

    async def _refresh_launch(self, batch, job):
        try:
            row = await asyncio.to_thread(self.store.review_launch, batch, job) if job is not None else None
            if row is None:
                await self._refresh_swarm(batch)
                self.pending_launch = None
                return
        except (OSError, ValueError, sqlite3.Error):
            self._stop_watch()
            raise
        if not row["active"]:
            self._stop_watch()
        launch_state = "Waiting for swarm admission" if row["active"] else f"Swarm {row['state']}"
        state = f"{launch_state} · {row['label']}"
        if row["returncode"] is not None:
            state += f" · exit {row['returncode']}"
        self._menu([{"id": batch, "label": state}], batch)
        detail = f"Job {job}"
        if row["state"] == "launch never started":
            detail += f"\nUse /swarm relaunch {batch} from chat."
        self._show_detail(detail)
        self.hint.set_text(self._launch_actions())

    def _stop_watch(self):
        if self.watch is not None:
            self.watch.cancel()
            self.watch = None

    def _leave_launch(self):
        self.pending_launch = None
        self._stop_watch()
        if self.operation is not None and not self.operation.done():
            self.operation.cancel()
            self.operation = None
        if self.focused_launch:
            self.close(self)
        else:
            self._start(self._refresh_tasks)

    async def _run(self, action, *args):
        operation = self.operation
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.operation is operation:
                self.hint.set_text(plain_output(str(exc)))

    def _menu(self, entries, previous):
        self.selection.model.replace_all(entries)
        self.selection.move_cursor_edge(False)
        keys = [entry["id"] for entry in entries]
        if previous in keys:
            self.selection.move_cursor(keys.index(previous))
        self.panel.set_tracks([Length.cells(1), Length.cells(min(8, max(1, len(entries)))),
                               Length.fill(), Length.cells(1), Length.cells(0), Length.cells(0)])

    def _focus(self, widget):
        if self.tree is not None:
            self.tree.focus_manager.request_focus(widget, "tasks")

    def _show_detail(self, text):
        self.detail.set_text(plain_output(text))
        self.detail.scroll_to_line(0)

    def show_tasks(self, rows, *, previous=None):
        self._stop_watch()
        self.pending_launch = None
        self.batch = self.worker = None
        self.tree_root = None
        self.has_review_tree = False
        self.nodes = {}
        self.stop_targets = {}
        self.message_targets = {}
        self.message_inboxes = {}
        self.inbox_position = self.inbox_body = None
        self.follow_targets = {}
        self.retry_targets = {}
        self.retry_marks.clear()
        self.council_targets = {}
        self.result_targets = {}
        self.edit_targets = {}
        self.compare_ref = None
        self.retry_attempt = self.retry_job = None
        self.retry_failure = None
        self.settlement = None
        self.rows = {f"{row['kind']}:{row['id']}": row for row in rows}
        self.title.set_text("Swarms" if self.launch_swarm is not None else "Tasks")
        label = review_history_label if self.review_page is not None else task_label
        self._menu([{"id": key, "label": label(row)} for key, row in self.rows.items()], previous)
        if self.launch_swarm is not None:
            self._show_detail("" if rows else "No swarms in this conversation.")
            enter = "Enter opens" if rows else "Enter launches"
            self.hint.set_text(f"{enter} · F2 new swarm · r refreshes · Esc chat")
        else:
            self._show_detail("" if rows else "No jobs or swarms in this conversation.")
            self.hint.set_text("Enter opens · o stdout · s stderr · r refreshes · Esc chat")
        self._focus(self.selection)

    async def _refresh_tasks(self):
        if self.review_page is not None:
            if self.batch is None:
                self.review_selection = self.selection.cursor_key
            await self._read_reviews(self.review_cursors, previous=self.review_selection)
            return
        selected = f"swarm:{self.batch}" if self.batch else self.selection.cursor_key
        rows = await asyncio.to_thread(self.store.rows, swarms_only=self.launch_swarm is not None)
        self.show_tasks(rows, previous=selected)

    def _show_reviews(self, page, *, previous=None):
        self.review_page = page
        self.show_tasks([{"kind": "review", "id": row["sequence"], **row} for row in page["records"]], previous=previous)
        self.title.set_text("Saved background reviews")
        self._show_detail("" if self.rows else "No saved background reviews on this page.")
        actions = ["Enter opens result", "r refresh", "Esc chat"]
        if page["next_before"] is not None:
            actions.insert(1, "[ older")
        if len(self.review_cursors) > 1:
            actions.insert(1, "] newer")
        self.hint.set_text(" · ".join(actions))

    async def _read_reviews(self, cursors, *, previous=None):
        page = await asyncio.to_thread(self.store.jobs.review_history, cursors[-1])
        self.review_cursors = cursors
        self._show_reviews(page, previous=previous)

    async def _open_review(self, row):
        ref = WorkerResultRef(row["batch_id"], row["member"], row["generation"], row["receipt"])
        await self._refresh_swarm(ref.batch)
        refs = self.result_targets.get(f"{ref.batch}/{ref.ordinal}", ())
        if ref not in refs:
            raise ValueError("The saved review no longer matches this result receipt.")
        await self._open_worker_result(refs, ref, 1)

    async def _refresh_swarm(self, batch, following=False, *, tree_root=None):
        operation = self.operation
        finished_retry = None
        if (self.message_target is not None or self.retry_review is not None or self.result_page is not None
                or self.comparison is not None or self.worker_diff is not None or self.assignment_view is not None):
            return
        if self.batch == batch and self.retry_job is not None:
            job = await asyncio.to_thread(self.store.jobs.inspect, self.retry_job)
            if job["state"] not in ACTIVE_JOB_STATES:
                finished_retry = job
        view = await asyncio.to_thread(self.store.swarm, batch)
        # A watch read can overlap an owner action. Keep the newer view if
        # that action started, even if it has already completed.
        if (self.operation is not operation
                or self.message_target is not None or self.retry_review is not None or self.result_page is not None
                or self.comparison is not None or self.worker_diff is not None or self.assignment_view is not None):
            return
        nodes = {node["id"]: node for node in view["nodes"] if node.get("parent") in (None, batch)}
        targets = view["stop_targets"]
        messages = view["message_targets"]
        inboxes = view.get("message_inboxes", {})
        retries = view["retry_targets"]
        follows = view["follow_targets"]
        findings = view["council_targets"]
        results = view["result_targets"]
        edits = view.get("edit_targets", {})
        if following and finished_retry is None and (
            self.nodes, self.stop_targets, self.message_targets, self.retry_targets, self.follow_targets, self.council_targets,
            self.result_targets, self.edit_targets, self.message_inboxes, self.settlement,
        ) == (
            nodes, targets, messages, retries, follows, findings, results, edits, inboxes, view.get("settlement"),
        ):
            return
        previous = self.selection.cursor_key if self.batch == batch else batch
        if self.batch != batch:
            if self.watch is not None:
                self.watch.cancel()
                self.watch = None
            self.tree_root = tree_root
            self.worker = None
            self.retry_marks.clear()
            self.retry_attempt = self.retry_job = None
            self.retry_failure = None
            self.compare_ref = None
        if finished_retry:
            self.retry_job = None
            if (finished_retry["state"], finished_retry["returncode"]) != ("exited", 0):
                self.retry_failure = finished_retry["id"]
        self.batch = batch
        self.has_review_tree = view.get("has_review_tree", False)
        self.nodes = nodes
        self.stop_targets = targets
        self.message_targets = messages
        inbox_changed = self.message_inboxes.get(self.inbox_position) != inboxes.get(self.inbox_position)
        self.message_inboxes = inboxes
        self.retry_targets = retries
        self.follow_targets = follows
        self.council_targets = findings
        self.result_targets = results
        self.edit_targets = edits
        self.settlement = view.get("settlement")
        if self.inbox_position is None:
            self._render_swarm(previous)
            if not following:
                self._focus(self.selection)
        elif inbox_changed or not following:
            self._render_inbox(previous, keep_scroll=True)
        if nodes[batch]["state"] == "open" or view["retry_pending"] or self.retry_job is not None:
            if self.watch is None or self.watch.done():
                self.watch = asyncio.create_task(self._follow_swarm(batch))
        elif self.watch is not None:
            self.watch.cancel()
            self.watch = None
        if self.inbox_position is None and finished_retry and self.retry_failure == finished_retry["id"]:
            self._show_detail(f"Background retry did not complete · job {self.retry_failure}\n"
                              f"/jobs read {self.retry_failure} stderr")

    def _render_swarm(self, previous):
        self._show_swarm_title()
        self._menu([
            {"id": key, "label": ("[x] " if key in self.retry_marks else "")
             + plain_output(f"{node['state'].replace('_', ' ')} · {node['label']}")}
            for key, node in self.nodes.items()
        ], previous)
        self._show_detail(self._worker_detail(self.worker))
        back = "Esc chat" if self.focused_launch else "Esc tasks"
        if self.tree_root:
            back = "Esc root roster"
        elif self.review_page is not None:
            back = "Esc reviews"
        elif self.launch_swarm is not None and not self.focused_launch:
            back = "Esc swarms"
        actions = [back, "Enter details"]
        if self.follow_targets:
            actions.append("f follow up")
        if self.message_targets:
            actions.append("m message")
        if self.council_targets:
            actions.append("v council")
        if self.has_review_tree:
            actions.append("n tree")
        if self.retry_targets:
            actions.append("Space mark")
        if self.retry_marks:
            actions.append(f"{len(self.retry_marks)} marked")
        if self.retry_targets or self.retry_marks:
            actions.append("t retry")
        if self.settlement:
            actions.append("S settle")
        if self.retry_failure is not None:
            actions.append("s retry stderr")
        actions.append("r refresh")
        if self.message_inboxes:
            actions.append("i inbox")
        if self.result_targets:
            actions.extend(("o result", "d compare"))
        actions.append("x assignment")
        if self.edit_targets:
            actions.append("p edits")
        if self.stop_targets:
            actions.append("c stop")
            if live_response_supported():
                actions.append("L live")
        self.hint.set_text(" · ".join(actions))

    async def _settle_swarm(self, batch, offer):
        roster = await self.store.settle_background_swarm(batch, offer["generation"], offer["through_seq"])
        await self._refresh_swarm(batch)
        status = "Saved results published" if roster["state"] == "open" else "Swarm settled"
        self.hint.set_text(f"{status} · generation {roster['generation']} · {roster['state']}")

    def _show_swarm_title(self):
        title = f"Swarm {self.batch}"
        if self.compare_ref is not None:
            title += f" · d compare with {self.compare_ref.ordinal}@{self.compare_ref.generation}"
        self.title.set_text(title)

    def _worker_detail(self, position):
        detail = self.nodes.get(position, self.nodes[self.batch])["detail"]
        if position in (None, self.batch) and self.review_batch is not None and self.council_targets:
            return f"{len(self.council_targets)} completed findings · v opens a council\n\n{detail}"
        return detail

    async def _follow_swarm(self, batch):
        while self.batch == batch:
            await asyncio.sleep(1)
            if (self.batch == batch and (self.operation is None or self.operation.done())
                    and self.swarm_inspection is None
                    and self.message_target is None and self.retry_review is None
                    and self.result_page is None and self.comparison is None and self.worker_diff is None
                    and self.assignment_view is None):
                await self._run(self._refresh_swarm, batch, True)

    async def _load_swarm_tree(self, batch, *, before=None):
        return await asyncio.to_thread(self.store.swarm_tree, batch, before=before)

    async def _open_swarm_tree(self):
        from wairu.tui.trace_timeline_view import TraceTimelineView

        report = await self._load_swarm_tree(self.batch)
        view = TraceTimelineView(
            report, self._return_from_swarm_inspection,
            return_label="Return to roster", tree_loader=self._load_swarm_tree,
            open_roster=lambda batch: self._start(self._enter_tree_roster, batch, report["root_batch"]),
        )
        self._show_swarm_inspection(view)

    async def _open_worker_timeline(self, result):
        from wairu.sessions.swarm_timeline import swarm_result_event_index
        from wairu.tui.trace_timeline_view import TraceTimelineView

        report = await asyncio.to_thread(self.store.worker_timeline, result.ref)
        if self.tree is None or self.result_page is not result:
            return
        view = TraceTimelineView(
            report, self._return_from_swarm_inspection,
            selected=swarm_result_event_index(report, result.ref), return_label="Return to result",
        )
        self._show_swarm_inspection(view)

    def _show_swarm_inspection(self, view):
        self.tree.mount(self, view)
        self.swarm_inspection = view
        self.set_tracks([Length.cells(0), Length.fill()])
        self.panel.set_visibility(Visibility.HIDDEN)
        self._focus(view.selection)

    def _return_from_swarm_inspection(self):
        asyncio.get_running_loop().call_soon(self._close_swarm_inspection)

    def _close_swarm_inspection(self):
        view = self.swarm_inspection
        if view is not None and self.tree is not None:
            self.swarm_inspection = None
            self.panel.set_visibility(Visibility.VISIBLE)
            self.tree.unmount(view.identifier)
            self.set_tracks([Length.fill()])
            self._focus(self.detail if self.result_page is not None else self.selection)

    async def _enter_tree_roster(self, batch, root):
        self._close_swarm_inspection()
        await self._refresh_swarm(batch, tree_root=root if batch != root else None)

    async def _open_worker_result(self, refs, ref, page):
        result = await asyncio.to_thread(self.store.worker_result, ref, page)
        self.result_page, self.result_refs = result, refs
        self.worker = f"{ref.batch}/{ref.ordinal}"
        self.selection.set_visibility(Visibility.HIDDEN)
        self.panel.set_tracks([Length.cells(1), Length.cells(0), Length.fill(), Length.cells(1), Length.cells(0), Length.cells(0)])
        state = result.state.replace("_", " ")
        self.title.set_text(f"Worker {ref.ordinal} · generation {ref.generation} · {state} · {result.label}")
        self.detail.set_text(result.display_text)
        self.detail.scroll_to_line(0)
        pages = "←/→ pages · [/] saved generations" if len(refs) > 1 else "←/→ pages"
        edits = " · p edits" if ref in self.edit_targets.get(self.worker, ()) else ""
        shareable = result.state == "completed" and not result.owner_only
        council = " · v council" if self.review_result is not None and shareable else ""
        checked = " · V checked draft" if self.review_checked_result is not None and result.verified_draft else ""
        draft = " · a draft" if self.draft_findings is not None and shareable else ""
        self.hint.set_text(f"{pages}{council}{checked} · x assignment · d compare · t timeline{edits}{draft} · Esc roster")
        self._focus(self.detail)

    def _step_worker_result(self, key):
        result = self.result_page
        if key in ("Left", "Right"):
            page = result.number + (1 if key == "Right" else -1)
            if 1 <= page <= result.count:
                self._start(self._open_worker_result, self.result_refs, result.ref, page)
        else:
            index = self.result_refs.index(result.ref) + (1 if key == "]" else -1)
            if 0 <= index < len(self.result_refs):
                self._start(self._open_worker_result, self.result_refs, self.result_refs[index], 1)

    def _close_worker_result(self):
        self.result_page = None
        self.result_refs = ()
        self.selection.set_visibility(Visibility.VISIBLE)
        self._render_swarm(self.worker)
        self._focus(self.selection)

    async def _open_worker_assignment(self, batch, ordinal):
        from wairu.tui.swarm_assignment_view import SwarmAssignmentView

        assignment = await asyncio.to_thread(self.store.worker_assignment, batch, ordinal)
        finding = self.result_page if self.result_page and self.result_page.state == "completed" else None
        view = SwarmAssignmentView(
            assignment, 1, self._close_worker_assignment, finding=finding,
            stage=partial(self.draft_assignment, self) if self.draft_assignment else None,
        )
        self.tree.mount(self, view)
        self.assignment_view = view
        self.panel.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self._focus(view.body)

    def _close_worker_assignment(self, view):
        if self.assignment_view is not view or self.tree is None:
            return
        self.assignment_view = None
        self.panel.set_visibility(Visibility.VISIBLE)
        self._focus(self.detail if self.result_page else self.selection)
        self.tree.unmount(view.identifier)
        self.set_tracks([Length.fill()])

    def _render_inbox(self, previous=None, *, keep_scroll=False):
        position = self.inbox_position
        receipts = self.message_inboxes.get(position, ())
        self.title.set_text(f"Worker {position.rsplit('/', 1)[1]} inbox")
        self._menu([
            {"id": row["sequence"], "label": f"#{row['sequence']} · g{row['generation']} · {row['state'].replace('_', ' ')}"}
            for row in reversed(receipts)
        ], previous)
        self.hint.set_text("Enter reads message · r refresh · Esc roster")
        if self.inbox_body is None:
            self._show_detail("Select a receipt to read the recorded message.")
            return
        sequence, text = self.inbox_body
        receipt = next((row for row in receipts if row["sequence"] == sequence), None)
        if receipt is None:
            self._show_detail("The selected receipt is unavailable.")
            return
        source = receipt.get("source")
        sender = "operator"
        if source:
            batch = source.get("batch_id") or self.batch
            sender = f"worker {batch}/{source['member']} · generation {source['generation']}"
        lines = [f"Message #{sequence} · from {sender}",
                 f"Queued in generation {receipt['generation']} · {receipt['state'].replace('_', ' ')}"]
        lines.extend(f"Generation {row['generation']} · {row['state'].replace('_', ' ')}"
                     for row in receipt["attempts"])
        scroll = self.detail.scroll_line if keep_scroll else 0
        self._show_detail("\n".join([*lines, "", text]))
        if scroll:
            self.detail.scroll_to_line(scroll)

    async def _read_inbox_message(self, position, sequence):
        text = await asyncio.to_thread(self.store.worker_message_text, position, sequence)
        if self.inbox_position == position:
            self.inbox_body = sequence, text
            self._render_inbox(sequence)
            self._focus(self.detail)

    def _close_inbox(self):
        self.inbox_position = self.inbox_body = None
        self._render_swarm(self.worker)
        self._focus(self.selection)

    def _request_worker_diff(self, ref):
        if ref is None or ref not in self.edit_targets.get(f"{ref.batch}/{ref.ordinal}", ()):
            self.hint.set_text("Select a worktree worker with a saved result.")
        elif not self._start(self._open_worker_diff, ref):
            self.hint.set_text("Wait for the current roster operation, then press p again.")

    async def _open_worker_diff(self, ref):
        from pathlib import Path

        from wairu.sessions.swarm_diff import format_swarm_diff
        from wairu.tui.turn_diff_view import TurnDiffView

        read = partial(self.store.worker_edits, ref)
        report = await asyncio.to_thread(read)
        if not report["operations"]:
            self.hint.set_text("No recorded file edits for this worker result.")
            return
        view = TurnDiffView(report, Path(report["checkout"]), read, self._close_worker_diff,
                            formatter=format_swarm_diff, return_to="result" if self.result_page else "roster",
                            review=partial(self.review_edit, self) if self.review_edit else None,
                            commit=partial(self.store.commit_worker, ref) if report["state"] == "completed" else None)
        self.tree.mount(self, view)
        self.worker_diff = view
        self.panel.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self._focus(view.list)

    def _close_worker_diff(self, view):
        if self.worker_diff is not view or self.tree is None:
            return
        self.worker_diff = None
        self.panel.set_visibility(Visibility.VISIBLE)
        self._focus(self.detail if self.result_page else self.selection)
        self.tree.unmount(view.identifier)
        self.set_tracks([Length.fill()])

    def _compare_result(self, ref):
        if ref is None:
            self.hint.set_text("Select a worker with a saved result.")
        elif self.operation is not None and not self.operation.done():
            self.hint.set_text("Wait for the roster to finish updating, then press d again.")
        elif self.compare_ref is not None and self.compare_ref != ref:
            self._start(self._open_comparison, self.compare_ref, ref)
        else:
            if self.compare_ref is None:
                self.compare_ref = ref
                self.hint.set_text(f"Pinned {ref.ordinal}@{ref.generation} · press d on another saved result")
            else:
                self.compare_ref = None
                self.hint.set_text("Comparison selection cleared.")
            if self.result_page is None:
                self._show_swarm_title()

    async def _open_comparison(self, left, right):
        from wairu.tui.swarm_comparison import SwarmComparison

        reports = await asyncio.to_thread(self.store.compare_workers, left, right)
        view = SwarmComparison(
            reports, self.store.worker_result, self._close_comparison,
            review=partial(self.review_comparison, browser=self),
            stage=partial(self.draft_findings, self) if self.draft_findings is not None else None,
        )
        self.tree.mount(self, view)
        self.comparison = view
        self.panel.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self._focus(view.focus)

    def _close_comparison(self, view):
        if self.comparison is not view or self.tree is None:
            return
        self.comparison = None
        self.panel.set_visibility(Visibility.VISIBLE)
        self._focus(self.detail if self.result_page else self.selection)
        self.tree.unmount(view.identifier)
        self.set_tracks([Length.fill()])
        if self.result_page is None:
            self._render_swarm(self.selection.cursor_key)

    async def _stop_worker(self, batch, target):
        receipt = await asyncio.to_thread(self.store.stop_worker, target)
        message = f"Stop requested for worker {receipt['member']} · generation {receipt['generation']}"
        try:
            await self._refresh_swarm(batch, True)
        except (OSError, ValueError, sqlite3.Error):
            message += " · roster refresh unavailable"
        self.hint.set_text(message)

    def _open_message(self, target, *, follow=False):
        self.message_target = target
        self.message_attempt = None
        self.follow_up = follow
        self.worker = target.position
        self.title.set_text("Follow up with reviewer" if follow else "Message to worker")
        node = self.nodes[target.position]
        self._show_detail(node["detail"] if follow else (
            f"{node['label']}\nWorker {target.worker_id}\nPosition {target.position} · generation {target.generation}"
        ))
        self.hint.set_text("Enter queues the follow-up · Esc discards draft" if follow
                           else "Enter queues the message · Esc discards draft")
        self.selection.set_visibility(Visibility.HIDDEN)
        self.editor.set_text("")
        self.editor.set_visibility(Visibility.VISIBLE)
        self.panel.set_tracks([Length.cells(1), Length.cells(0), Length.fill(), Length.cells(1), Length.cells(4), Length.cells(0)])
        self._focus(self.editor)

    def _close_message(self):
        position = self.message_target.position
        self.message_target = self.message_attempt = None
        self.follow_up = False
        self.editor.set_visibility(Visibility.HIDDEN)
        self.editor.set_text("")
        self.selection.set_visibility(Visibility.VISIBLE)
        self._render_swarm(position)
        self._focus(self.selection)

    def _submit_message(self, draft, done):
        if self.message_target is None or not draft.strip():
            done(False, "Enter a follow-up for the selected reviewer." if self.follow_up
                 else "Enter a message for the selected worker.")
            return
        if self.message_attempt is None or self.message_attempt[0] != draft:
            self.message_attempt = draft, uuid4().hex
        if self._start(self._send_message, self.message_target, self.message_attempt[1], draft, done):
            self.hint.set_text("Queuing follow-up…" if self.follow_up else "Sending message…")
        else:
            done(False, "Wait for the current roster operation, then press Enter again.")

    async def _send_message(self, target, message_id, text, done):
        follow = self.follow_up
        operation = self.store.follow_worker if follow else self.store.message_worker
        try:
            receipt = await asyncio.to_thread(operation, target, message_id, text)
        except (OSError, ValueError, sqlite3.Error) as exc:
            error = plain_output(str(exc))
            self.hint.set_text(error)
            done(False, error)
            return
        done(True, "")
        self._close_message()
        if follow:
            batch = receipt["batch_id"]
            status = f"Follow-up {receipt['state']} · swarm {batch}"
            detail = f"{status}\n/swarm status {batch}"
            if job := receipt.get("job_id"):
                detail += f"\n/jobs read {job} stderr"
            self._show_detail(detail)
            self.hint.set_text(status)
            return
        status = f"Queued message {receipt['sequence']} for worker {receipt['member']} · generation {receipt['generation']}"
        try:
            await self._refresh_swarm(receipt["batch_id"], True)
        except (OSError, ValueError, sqlite3.Error):
            status += " · roster refresh unavailable"
        self.hint.set_text(f"{status} · i inbox")

    def _clear_stale_retry_marks(self):
        if all(self.retry_targets.get(position) == target for position, target in self.retry_marks.items()):
            return False
        self.retry_marks.clear()
        return True

    def _mark_retry(self, position):
        if self.operation is not None and not self.operation.done():
            return
        target = self.retry_targets.get(position)
        if target is None:
            self.hint.set_text("Select a worker eligible for retry.")
            return
        self._clear_stale_retry_marks()
        if position in self.retry_marks:
            del self.retry_marks[position]
        else:
            self.retry_marks[position] = target
        self._render_swarm(position)

    def _review_retry(self, position, targets):
        self.retry_review = targets
        self.worker = position
        self.title.set_text("Retry unconfirmed worker" if len(targets) == 1 else "Retry selected workers")
        ordinals = ", ".join(str(target.ordinal) for target in targets)
        unconfirmed = ", ".join(str(target.ordinal) for target in targets if target.unknown)
        details = "\n\n".join(self.nodes[f"{target.batch}/{target.ordinal}"]["detail"] for target in targets)
        self._show_detail(
            f"Unconfirmed requests · workers {unconfirmed}\nRetrying can incur another charge.\n\n"
            f"Selected {ordinals} · generation {targets[0].generation}\nRoster cursor {targets[0].cursor}\n\n{details}",
        )
        self.hint.set_text("Enter requests this retry · Esc returns to roster")
        self._focus(self.detail)

    def _close_retry_review(self):
        self.retry_review = None
        self._render_swarm(self.worker)
        self._focus(self.selection)

    def _request_retry(self, targets):
        if self.retry_attempt is None or self.retry_attempt[0] != targets:
            self.retry_attempt = targets, uuid4().hex
        if self._start(self._send_retry, targets, self.retry_attempt[1]):
            self.hint.set_text("Requesting retry…")

    async def _send_retry(self, targets, request_id):
        try:
            receipt = await asyncio.to_thread(self.store.retry_workers, targets, request_id)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.retry_review is not None:
                self._close_retry_review()
            self.hint.set_text(plain_output(str(exc)))
            return
        self.retry_attempt = None
        self.retry_marks.clear()
        if self.retry_review is not None:
            self._close_retry_review()
        else:
            self._render_swarm(self.selection.cursor_key)
        target = targets[0]
        workers = "worker" if len(targets) == 1 else "workers"
        ordinals = ", ".join(str(item.ordinal) for item in targets)
        status = f"Retry {receipt['state']} for {workers} {ordinals} · generation {target.generation}"
        if job := receipt.get("job_id"):
            self.retry_job = job
            self.retry_failure = None
            self._show_detail(f"Background {status.lower()}\nJob {job}\n/jobs read {job} stderr")
            self.hint.set_text(f"Background {status.lower()}")
            if self.watch is None or self.watch.done():
                self.watch = asyncio.create_task(self._follow_swarm(target.batch))
            return
        try:
            await self._refresh_swarm(target.batch, True)
        except (OSError, ValueError, sqlite3.Error):
            status += " · roster refresh unavailable"
        detail = f"{status}\nRequest {receipt['id']}"
        if receipt["state"] == "queued":
            detail += f"\nAutomatic with --accept-retries when chat is idle\n/swarm accept {receipt['id']}"
        self._show_detail(detail)
        self.hint.set_text(status)

    def activate(self, key):
        if self.retry_review is not None or self.pending_launch is not None:
            return
        if self.inbox_position is not None:
            self._start(self._read_inbox_message, self.inbox_position, key)
        elif self.batch and key in self.nodes:
            self.worker = key
            self._show_detail(self._worker_detail(key))
            self._focus(self.detail)
        elif row := self.rows.get(key):
            if row.get("unadmitted"):
                asyncio.get_running_loop().call_soon(self.follow_launch, row["id"], row["job_id"])
            elif row["kind"] == "swarm":
                self._start(self._refresh_swarm, row["id"])
            elif row["kind"] == "review":
                self.review_selection = key
                self._start(self._open_review, row)
            else:
                self._start(self._follow, row["id"], "stdout")

    async def _follow(self, job, stream):
        access = LocalJobAccess(self.store.jobs)
        view = await open_job_output(access, [job, stream], lambda: self._start(self._close_output))
        self.output_scroll = self.selection.scroll_row
        self.tree.mount(self, view)
        self.output = view
        self.set_tracks([Length.cells(0), Length.fill()])
        self.panel.set_visibility(Visibility.HIDDEN)
        self._focus(view.body)

    async def _close_output(self):
        await self.output.shutdown()
        self.panel.set_visibility(Visibility.VISIBLE)
        self.tree.unmount(self.output.identifier)
        self.output = None
        self.set_tracks([Length.fill()])
        self._focus(self.selection)
        self.selection.scroll_to(self.output_scroll)
