"""Browse private edit receipts and their saved patches in AVUI."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.turn_diff import format_turn_diff
from wairu.tui.trace_browser import TraceEntryList


class TurnDiffView(Stack):
    def __init__(self, report, workspace, read, close):
        self.workspace, self.read, self.close = workspace, read, close
        self.report = report
        self.router = self.key_handler = self.pending = None
        self.list = TraceEntryList(self._activate, identifier="turn-diff-operations")
        self.detail = TextView(WidgetConfig("turn-diff-preview", focusable=True, tab_index=2))
        self.detail.set_selectable(True)
        self.detail.set_wrap(TextWrap.CHAR)
        self.hint = Label("")
        super().__init__(Label("Recorded file edits"), self.list, self.detail, self.hint, id="turn-diff")
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(report["operations"]))), Length.fill(), Length.cells(1)])
        self.list.model.replace_all([{
            "id": str(row["operation"]), "label": self._label(row),
        } for row in report["operations"]])
        self.list.move_cursor_edge(False)
        self.list.move_cursor(report["selected"]["operation"] - 1)
        self._render(report)

    def _label(self, row):
        path = row["files"][0]["path"].rsplit("/", 1)[-1] if row["files"] else row["tool"]
        return plain_output(f"{row['operation']} · {row['state']} · {path}")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = self.router = None
        if self.pending is not None:
            self.pending.cancel()
        super().on_unmount()

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in {"Esc", "Escape"}:
            asyncio.get_running_loop().call_soon(self.close, self)
        elif key in {"Left", "Right"}:
            current = self.report["selected"]
            page = current["page"] + (1 if key == "Right" else -1)
            if 1 <= page <= current["page_count"]:
                self._start(current["operation"], page)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _activate(self, key):
        return self._start(int(key), 1)

    def _start(self, operation, page):
        if self.pending is not None and not self.pending.done():
            return False
        self.pending = asyncio.create_task(self._load(operation, page))
        return True

    async def _load(self, operation, page):
        try:
            report = await asyncio.to_thread(self.read, operation=operation, page=page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))
        else:
            self._render(report)

    def _render(self, report):
        self.report = report
        self.detail.set_text(format_turn_diff(report, self.workspace, inventory=False))
        self.detail.scroll_to_line(0)
        self.hint.set_text("Enter selects · Tab to diff · ←/→ pages · Esc chat")
