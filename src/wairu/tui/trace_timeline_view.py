"""Read-only keyboard navigation over recorded timelines."""

from __future__ import annotations

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.sessions.swarm_lineage import format_lineage_row, swarm_lineage_title
from wairu.sessions.swarm_timeline import (
    format_swarm_event,
    swarm_event_count,
    swarm_timeline_title,
)
from wairu.sessions.swarm_tree import SCHEMA as SWARM_TREE_SCHEMA
from wairu.sessions.swarm_tree import format_swarm_tree_row, swarm_tree_title
from wairu.sessions.trace_timeline import (
    format_timeline_capture,
    format_timeline_entry,
    timeline_title,
)
from wairu.tui.trace_browser import TraceEntryList

_PAGE_SIZE = 256


class TraceTimelineView(Stack):
    def __init__(self, report, close, *, selected=None, return_label="Return to chat", tree_loader=None):
        self.report = report
        self.close = close
        self.return_label = return_label
        self.start = 0
        self.tree_loader = tree_loader
        self.tree_load = None
        schema = report["schema"]
        self.swarm = schema == "wairu.swarm.timeline.v1"
        self.lineage = schema == "wairu.swarm.lineage.v1"
        self.swarm_tree = schema == SWARM_TREE_SCHEMA
        self.count = len(report.get("captures", ()))
        if self.swarm_tree:
            self.count = len(report["nodes"])
            title = swarm_tree_title(report)
        elif self.lineage:
            self.count += sum(1 + swarm_event_count(position) for position in report["positions"])
            title = swarm_lineage_title(report)
        elif self.swarm:
            self.count += swarm_event_count(report)
            title = swarm_timeline_title(report)
        else:
            self.count += len(report["events"])
            title = timeline_title(report)
        self.router = self.key_handler = None
        self.selection = TraceEntryList(self.activate)
        self.details = TextView(WidgetConfig("trace-timeline-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.title = Label(title)
        super().__init__(
            self.title, self.selection, Label("↑↓ Choose · Enter inspect · Tab read · Esc close"),
            self.details, id="trace-timeline",
        )
        if self.swarm_tree:
            selected = next(i for i, node in enumerate(report["nodes"]) if node["batch_id"] == report["selected_batch"])
        selected = selected or 0
        if not 0 <= selected < self.count:
            selected = 0
        self.start = selected // _PAGE_SIZE * _PAGE_SIZE
        self._populate()
        if selected and selected != self.start:
            self.selection.move_cursor(selected - self.start)
        self.activate(selected)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._on_key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
        if self.tree_load is not None:
            self.tree_load.cancel()
        super().on_unmount()

    def _on_key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _text(self, index):
        if self.swarm_tree:
            return format_swarm_tree_row(self.report, self.report["nodes"][index])
        captures = self.report["captures"]
        if index < len(captures):
            return format_timeline_capture(captures[index])
        index -= len(captures)
        if self.lineage:
            for position in self.report["positions"]:
                count = 1 + swarm_event_count(position)
                if index < count:
                    return format_lineage_row(position, index)
                index -= count
            raise IndexError("Lineage row outside the report")
        if self.swarm:
            return format_swarm_event(self.report, index)
        return format_timeline_entry(self.report["events"][index])

    def _populate(self):
        rows = [{"id": "previous", "label": "Previous entries"}] if self.start else []
        end = min(self.count, self.start + _PAGE_SIZE)
        for index in range(self.start, end):
            rows.append({"id": index, "label": self._text(index).partition("\n")[0]})
        if end < self.count:
            rows.append({"id": "next", "label": "Next entries"})
        if self.tree_loader and (page := self.report.get("wake_page")):
            if page["next_before"] is not None:
                rows.append({"id": "older-wakes", "label": "Older peer wakes"})
            if page["before"] is not None:
                rows.append({"id": "latest-wakes", "label": "Latest peer wakes"})
        rows.append({"id": "close", "label": self.return_label})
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
        elif key in ("older-wakes", "latest-wakes") and self.tree_load is None:
            before = self.report["wake_page"]["next_before"] if key == "older-wakes" else None
            self.tree_load = asyncio.create_task(self._load_tree(before))
        elif type(key) is int:
            self.details.set_text(self._text(key))
            self.details.scroll_to_line(0)

    async def _load_tree(self, before):
        try:
            report = await self.tree_loader(self.report["root_batch"], before=before)
        except (OSError, ValueError) as exc:
            self.details.set_text(str(exc))
        else:
            self.show_tree(report)
        finally:
            self.tree_load = None

    def show_tree(self, report):
        self.report = report
        self.count = len(report["nodes"])
        self.start = 0
        self.title.set_text(swarm_tree_title(report))
        self._populate()
        selected = next(i for i, node in enumerate(report["nodes"]) if node["batch_id"] == report["selected_batch"])
        self.selection.move_cursor(selected)
        self.activate(selected)
