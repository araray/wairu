"""Inspect the conversation's jobs and swarm workers through AVUI."""

from __future__ import annotations

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import LocalJobAccess, plain_output
from wairu.sessions.tasks import task_label
from wairu.tui.job_output import open_job_output
from wairu.tui.trace_browser import TraceEntryList


class TaskBrowser(Stack):
    def __init__(self, store, rows, close):
        self.store, self.close = store, close
        self.batch = self.worker = self.output = self.operation = None
        self.watch = None
        self.output_scroll = 0
        self.router = None
        self.key_handlers = []
        self.rows = {}
        self.nodes = {}
        self.stop_targets = {}
        self.title = Label("Tasks")
        self.hint = Label("")
        self.selection = TraceEntryList(self.activate, identifier="task-entries")
        self.detail = TextView(WidgetConfig("task-detail", focusable=True, tab_index=2))
        self.detail.set_selectable(True)
        self.detail.set_wrap(TextWrap.WORD)
        self.panel = Stack(self.title, self.selection, self.detail, self.hint, id="task-list")
        super().__init__(self.panel, id="task-browser")
        self.set_tracks([Length.fill()])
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
        payload = context.event.payload
        key = payload.get("text") if context.event.type == "input.text" else payload.get("key")
        if key in ("Esc", "Escape"):
            if self.output is not None:
                self._start(self._close_output)
            elif self.batch:
                self._start(self._refresh_tasks)
            else:
                self.close(self)
        elif self.output is not None:
            return
        elif key == "c" and self.batch:
            selected = self.selection.cursor_key if self.tree.focused_widget is self.selection else self.worker
            target = self.stop_targets.get(selected)
            if target is None:
                self.hint.set_text("Select a queued or running worker to stop.")
            elif not self._start(self._stop_worker, self.batch, target):
                self.hint.set_text("Wait for the current roster operation, then press c again.")
        elif key == "r":
            if self.batch:
                self._start(self._refresh_swarm, self.batch)
            else:
                self._start(self._refresh_tasks)
        elif key == "s" and not self.batch:
            row = self.rows.get(self.selection.cursor_key)
            if not row or row["kind"] != "job":
                return
            self._start(self._follow, row["id"], "stderr")
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _start(self, action, *args):
        if self.operation is not None and not self.operation.done():
            return False
        self.operation = asyncio.create_task(self._run(action, *args))
        return True

    async def _run(self, action, *args):
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))

    def _menu(self, entries, previous):
        self.selection.model.replace_all(entries)
        self.selection.move_cursor_edge(False)
        keys = [entry["id"] for entry in entries]
        if previous in keys:
            self.selection.move_cursor(keys.index(previous))
        self.panel.set_tracks([Length.cells(1), Length.cells(min(8, max(1, len(entries)))),
                               Length.fill(), Length.cells(1)])

    def _focus(self, widget):
        if self.tree is not None:
            self.tree.focus_manager.request_focus(widget, "tasks")

    def _show_detail(self, text):
        self.detail.set_text(plain_output(text))
        self.detail.scroll_to_line(0)

    def show_tasks(self, rows, *, previous=None):
        if self.watch is not None:
            self.watch.cancel()
            self.watch = None
        self.batch = self.worker = None
        self.nodes = {}
        self.stop_targets = {}
        self.rows = {f"{row['kind']}:{row['id']}": row for row in rows}
        self.title.set_text("Tasks")
        self._menu([{"id": key, "label": task_label(row)} for key, row in self.rows.items()], previous)
        self._show_detail("" if rows else "No jobs or swarms in this conversation.")
        self.hint.set_text("Enter opens · s shows job stderr · r refreshes · Esc returns to chat")
        self._focus(self.selection)

    async def _refresh_tasks(self):
        selected = f"swarm:{self.batch}" if self.batch else self.selection.cursor_key
        self.show_tasks(await asyncio.to_thread(self.store.rows), previous=selected)

    async def _refresh_swarm(self, batch, following=False):
        view = await asyncio.to_thread(self.store.swarm, batch)
        nodes = {node["id"]: node for node in view["nodes"] if node.get("parent") in (None, batch)}
        targets = view["stop_targets"]
        if following and self.nodes == nodes and self.stop_targets == targets:
            return
        previous = self.selection.cursor_key if self.batch == batch else batch
        if self.batch != batch:
            self.worker = None
        self.batch = batch
        self.nodes = nodes
        self.stop_targets = targets
        self.title.set_text(f"Swarm {batch}")
        self._menu([
            {"id": key, "label": plain_output(f"{node['state'].replace('_', ' ')} · {node['label']}")}
            for key, node in self.nodes.items()
        ], previous)
        self._show_detail(self.nodes.get(self.worker, self.nodes[batch])["detail"])
        action = " · c stops worker" if self.stop_targets else ""
        self.hint.set_text(f"Enter shows worker output{action} · r refreshes · Esc returns to tasks")
        if not following:
            self._focus(self.selection)
        if nodes[batch]["state"] == "open":
            if self.watch is None or self.watch.done():
                self.watch = asyncio.create_task(self._follow_swarm(batch))
        elif self.watch is not None:
            self.watch.cancel()
            self.watch = None

    async def _follow_swarm(self, batch):
        while self.batch == batch:
            await asyncio.sleep(1)
            if self.batch == batch:
                self._start(self._refresh_swarm, batch, True)

    async def _stop_worker(self, batch, target):
        receipt = await asyncio.to_thread(self.store.stop_worker, target)
        message = f"Stop requested for worker {receipt['member']} · generation {receipt['generation']}"
        try:
            await self._refresh_swarm(batch, True)
        except (OSError, ValueError, sqlite3.Error):
            message += " · roster refresh unavailable"
        self.hint.set_text(message)

    def activate(self, key):
        if self.batch and key in self.nodes:
            self.worker = key
            self._show_detail(self.nodes[key]["detail"])
            self._focus(self.detail)
        elif row := self.rows.get(key):
            if row["kind"] == "swarm":
                self._start(self._refresh_swarm, row["id"])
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
