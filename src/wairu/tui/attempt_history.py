"""Browse recorded model requests and the tools they admitted."""

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.repl.tool_inventory import format_saved_tool_inventory
from wairu.sessions.recorded_provider import turn_attempt_rows


class _RequestList(ListView):
    def __init__(self, choose, preview):
        super().__init__(WidgetConfig("attempt-list", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.choose, self.preview = choose, preview

    def activate_cursor(self):
        return self.cursor_key is not None and self.choose(int(self.cursor_key))

    def move_cursor(self, delta):
        moved = super().move_cursor(delta)
        if moved:
            self.preview(self.cursor_key)
        return moved

    def move_cursor_edge(self, end):
        moved = super().move_cursor_edge(end)
        self.preview(self.cursor_key)
        return moved

    def type_ahead(self, text):
        moved = super().type_ahead(text)
        if moved:
            self.preview(self.cursor_key)
        return moved

    def click_row(self, row):
        clicked = super().click_row(row)
        self.preview(self.cursor_key)
        return clicked


class AttemptHistoryView(Stack):
    def __init__(self, report, before, read, read_tools, close, *, return_to="Transcript"):
        self.read, self.read_tools, self.close = read, read_tools, close
        self.return_to = return_to
        self.cursors = [before]
        self.task = self.tool_request = None
        self.handlers = ()
        self.title = Label("")
        self.selection = _RequestList(self._choose, self._preview)
        self.body = TextView(
            WidgetConfig("turn-attempt-history-body", focusable=True, tab_index=2),
            TextBuffer(TextBufferConfig(max_lines=512, max_line_bytes=8192)),
        )
        self.body.set_wrap(TextWrap.CHAR)
        self.body.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.body, self.hint, id="turn-attempt-history")
        self.show(report)

    def show(self, report, *, selected=None):
        self.report = report
        self.tool_request = None
        self.requests = {str(row["request_sequence"]): row for row in report["requests"]}
        self.title.set_text(f"Provider request history · page {len(self.cursors)}")
        self.set_tracks([Length.cells(1), Length.cells(min(5, len(self.requests))), Length.fill(), Length.cells(1)])
        self.selection.set_visibility(Visibility.VISIBLE if self.requests else Visibility.HIDDEN)
        self.selection.model.replace_all([
            {"id": key, "label": f"Request #{key} · step {row['step'] + 1} · {row['state']}"}
            for key, row in self.requests.items()
        ])
        self.selection.move_cursor_edge(False)
        if selected in self.requests:
            self.selection.move_cursor(list(self.requests).index(selected))
        self._preview(self.selection.cursor_key)
        hints = [f"Esc {self.return_to}", "Tab Scroll", "r Refresh"]
        if self.requests and self.read_tools is not None:
            hints.insert(0, "Enter Tools")
        if report["next_before"] is not None:
            hints.append("] Older")
        if len(self.cursors) > 1:
            hints.append("[ Newer")
        self.hint.set_text(" · ".join(hints))

    def _preview(self, key):
        row = self.requests.get(key)
        report = {**self.report, "requests": [row] if row is not None else [], "next_before": None}
        self._set_text("\n".join(f"{label}: {value}" for label, value in turn_attempt_rows(report)))

    def _set_text(self, text):
        self.body.set_text(text)
        self.body.scroll_to_line(0)

    def focus(self):
        if self.tree is not None:
            target = self.selection if self.requests and self.tool_request is None else self.body
            self.tree.focus_manager.request_focus(target, "turn-attempt-history")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                              for kind in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        if self.task is not None:
            self.task.cancel()
        for handle in self.handlers:
            self.router.remove_handler(handle)
        super().on_unmount()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            close = self._back_to_requests if self.tool_request is not None else self.close
            asyncio.get_running_loop().call_soon(close)
        elif key not in ("[", "]", "r"):
            return
        elif self.task is None:
            if self.tool_request is not None:
                if key == "r":
                    self._choose(self.tool_request)
            elif key == "]" and (before := self.report["next_before"]) is not None:
                self.task = asyncio.create_task(self._page([*self.cursors, before]))
            elif key == "[" and len(self.cursors) > 1:
                self.task = asyncio.create_task(self._page(self.cursors[:-1]))
            elif key == "r":
                self.task = asyncio.create_task(self._page(self.cursors, selected=self.selection.cursor_key))
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _page(self, cursors, *, selected=None):
        try:
            report = await self.read(cursors[-1])
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(f"{exc} · r Retry")
        else:
            self.cursors = cursors
            self.show(report, selected=selected)
            self.focus()
        finally:
            self.task = None

    def _choose(self, sequence):
        if self.task is not None or self.read_tools is None:
            return False
        self.task = asyncio.create_task(self._show_tools(sequence))
        return True

    async def _show_tools(self, sequence):
        try:
            report = await self.read_tools(sequence)
            if report["turn_id"] != self.report["turn_id"] or report["selected_attempt"] != sequence:
                raise ValueError("Tool history belongs to a different request")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(f"{exc} · Esc Back")
        else:
            self.tool_request = sequence
            self.title.set_text(f"Tools · request #{sequence}")
            self.selection.set_visibility(Visibility.HIDDEN)
            self.set_tracks([Length.cells(1), Length.cells(0), Length.fill(), Length.cells(1)])
            self._set_text(format_saved_tool_inventory(report, include_attempts=False))
            self.hint.set_text("Esc Requests · PgUp/PgDn Scroll · r Refresh")
            self.focus()
        finally:
            self.task = None

    def _back_to_requests(self):
        if self.task is not None:
            self.task.cancel()
        self.show(self.report, selected=str(self.tool_request))
        self.focus()
