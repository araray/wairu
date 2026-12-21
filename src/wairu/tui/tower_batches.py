"""Keyboard-navigable Tower batch history in AVUI."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.repl.commands import _escape_terminal_controls
from wairu.sessions.tower_dashboard import batch_detail, batch_heading, local_batch_page
from wairu.tui.trace_browser import TraceEntryList


class TowerBatches(Stack):
    def __init__(self, page, before, close, timeline):
        self.before, self.previous = before, []
        self.close, self.timeline = close, timeline
        self.load_task = None
        self.selection = TraceEntryList(self.activate, identifier="tower-batch-entries")
        self.details = TextView(WidgetConfig("tower-batch-details", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.notice = Label("↑↓ Choose · Enter details · T timeline · R refresh · Esc close")
        super().__init__(Label("Tower batch history"), self.selection, self.notice, self.details, id="tower-batch-history")
        self._show(page)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = [self.router.add_handler(self, kind, self._on_key, capture=True)
                         for kind in ("input.key.pressed", "input.text")]

    def on_unmount(self):
        if self.load_task is not None:
            self.load_task.cancel()
        for handler in self.handlers:
            self.router.remove_handler(handler)
        super().on_unmount()

    def _on_key(self, context):
        payload = context.event.payload
        if not isinstance(payload, dict):
            return
        key = (payload.get("key") or payload.get("text") or "").casefold()
        if key == "esc":
            self.close(self)
        elif key == "r":
            self._load(self.before, self.previous)
        elif key == "t" and self.selection.cursor_key in self.batches:
            self.timeline(self, self.selection.cursor_key)
        else:
            return
        context.mark_handled()
        context.stop_propagation()

    def _show(self, page):
        selected = self.selection.cursor_key
        self.batches = {batch["id"]: batch for batch in page["batches"]}
        self.next = page["next"]
        rows = [{"id": key, "label": _escape_terminal_controls(batch_heading(row, short=True))}
                for key, row in self.batches.items()]
        if self.previous:
            rows.append({"id": "newer", "label": "Newer batches"})
        if self.next:
            rows.append({"id": "older", "label": "Older batches"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        if selected in self.batches:
            self.selection.move_cursor(list(self.batches).index(selected))
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(rows))), Length.cells(1), Length.fill()])
        if self.batches:
            self.activate(self.selection.cursor_key)
        else:
            self.details.set_text("No Tower batches on this page.")

    def activate(self, key):
        if key == "close":
            self.close(self)
        elif key == "newer":
            self._load(self.previous[-1], self.previous[:-1])
        elif key == "older":
            self._load(self.next, [*self.previous, self.before])
        elif key in self.batches:
            self.details.set_text(_escape_terminal_controls(batch_detail(self.batches[key])))
            self.details.scroll_to_line(0)

    def show_error(self, exc):
        self.details.set_text(_escape_terminal_controls(str(exc)))
        self.details.scroll_to_line(0)

    def _load(self, before, previous):
        if self.load_task is None:
            self.load_task = asyncio.create_task(self._read_page(before, previous))

    async def _read_page(self, before, previous):
        try:
            page = await asyncio.to_thread(local_batch_page, before)
            self.before, self.previous = before, previous
            self._show(page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.show_error(exc)
        finally:
            self.load_task = None
