"""Read-only keyboard navigation over a multi-capture timeline."""

from __future__ import annotations

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.sessions.trace_timeline import (
    format_timeline_capture,
    format_timeline_entry,
    timeline_title,
)
from wairu.tui.trace_browser import TraceEntryList

_PAGE_SIZE = 256


class TraceTimelineView(Stack):
    def __init__(self, report, close):
        self.report = report
        self.close = close
        self.start = 0
        self.count = len(report["captures"]) + len(report["events"])
        self.router = self.key_handler = None
        self.selection = TraceEntryList(self.activate)
        self.details = TextView(WidgetConfig("trace-timeline-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        super().__init__(
            Label(timeline_title(report)), self.selection, Label("↑↓ Choose · Enter inspect · Tab read · Esc close"),
            self.details, id="trace-timeline",
        )
        self._populate()
        self.activate(0)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._on_key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
        super().on_unmount()

    def _on_key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _text(self, index):
        captures = self.report["captures"]
        if index < len(captures):
            return format_timeline_capture(captures[index])
        return format_timeline_entry(self.report["events"][index - len(captures)])

    def _populate(self):
        rows = [{"id": "previous", "label": "Previous entries"}] if self.start else []
        end = min(self.count, self.start + _PAGE_SIZE)
        for index in range(self.start, end):
            rows.append({"id": index, "label": self._text(index).partition("\n")[0]})
        if end < self.count:
            rows.append({"id": "next", "label": "Next entries"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        if self.start:
            self.selection.move_cursor(1)
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(rows))), Length.cells(1), Length.fill()])

    def activate(self, key):
        if key == "close":
            self.close()
        elif key in ("next", "previous"):
            self.start += _PAGE_SIZE if key == "next" else -_PAGE_SIZE
            self._populate()
        elif type(key) is int:
            self.details.set_text(self._text(key))
            self.details.scroll_to_line(0)
