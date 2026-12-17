"""Read-only keyboard navigation over recorded timelines."""

from __future__ import annotations

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.sessions.swarm_lineage import format_lineage_row, swarm_lineage_title
from wairu.sessions.swarm_timeline import (
    format_swarm_event,
    read_swarm_tool_receipt,
    swarm_event_count,
    swarm_timeline_title,
)
from wairu.sessions.swarm_tree import SCHEMA as SWARM_TREE_SCHEMA
from wairu.sessions.swarm_tree import format_swarm_tree_row, swarm_tree_title
from wairu.sessions.tool_inventory_receipts import format_tool_receipt
from wairu.sessions.trace_timeline import (
    format_timeline_capture,
    format_timeline_entry,
    timeline_title,
)
from wairu.tui.trace_browser import TraceEntryList

_PAGE_SIZE = 256
_TIMELINE_KEYS = "↑↓ Choose · Enter inspect · Tab read · Esc close"


class TraceTimelineView(Stack):
    def __init__(self, report, close, *, selected=None, return_label="Return to chat", tree_loader=None,
                 inbox_reader=None, tool_reader=None, open_roster=None, refresh=None, capture_scope=None):
        self.report = report
        self.close = close
        self.return_label = return_label
        self.start = 0
        self.tree_loader = tree_loader
        self.open_roster = open_roster
        self.refresh = refresh
        self.refresh_task = None
        self.timeline_keys = (
            "↑↓ Choose · Enter inspect · o roster · r refresh · Esc back" if open_roster
            else "↑↓ Choose · Enter inspect · Tab read · r refresh · Esc close" if refresh
            else _TIMELINE_KEYS
        )
        self.tree_load = None
        self.inbox_reader = inbox_reader
        self.inbox_selection = None
        self.inbox_open = False
        self.inbox_load = None
        self.tool_reader = tool_reader
        self.tool_target = self.tool_report = self.tool_load = None
        self.capture_scope = capture_scope
        self.capture_browser = None
        self.capture_load = None
        schema = report["schema"]
        self.swarm = schema == "wairu.swarm.timeline.v1"
        self.lineage = schema == "wairu.swarm.lineage.v1"
        self.swarm_tree = schema == SWARM_TREE_SCHEMA
        self.council = report.get("council_id")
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
        workflow = report.get("workflow")
        if self.swarm and (parent := report.get("parent")) and parent["kind"] == "workflow":
            workflow = {**parent, "started_sequence": parent["start_sequence"]}
        if workflow:
            title = (f"Workflow step {workflow['step']} · approval #{workflow['approval_sequence']} · "
                     f"start #{workflow['started_sequence']} · {title}")
        self.key_handlers = []
        self.selection = TraceEntryList(self.activate, identifier="trace-timeline-entries")
        self.details = TextView(WidgetConfig("trace-timeline-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.title = Label(title)
        self.instructions = Label(self.timeline_keys)
        self.timeline = Stack(self.title, self.selection, self.instructions, self.details)
        super().__init__(self.timeline, id="trace-timeline")
        self.set_tracks([Length.fill()])
        if self.swarm_tree:
            selected = next(i for i, node in enumerate(report["nodes"]) if node["batch_id"] == report["selected_batch"])
        self._select(selected)

    def _select(self, selected):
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
        self.key_handlers = [self.router.add_handler(self, event, self._on_key, capture=True)
                             for event in ("input.key.pressed", "input.text")]

    def on_unmount(self):
        for handler in self.key_handlers:
            self.router.remove_handler(handler)
        self.key_handlers.clear()
        if self.tree_load is not None:
            self.tree_load.cancel()
        if self.inbox_load is not None:
            self.inbox_load.cancel()
        if self.tool_load is not None:
            self.tool_load.cancel()
        if self.refresh_task is not None:
            self.refresh_task.cancel()
        if self.capture_load is not None:
            self.capture_load.cancel()
        super().on_unmount()

    def _on_key(self, context):
        payload = context.event.payload
        if self.capture_browser is not None or not isinstance(payload, dict):
            return
        key = payload.get("key")
        shortcut = key or payload.get("text")
        if key in ("Esc", "Escape"):
            if self.tool_target is not None:
                self._close_tool()
            elif self.inbox_open:
                self._close_inbox()
            else:
                self.close()
        elif self.tool_target is not None:
            if key not in ("F5", "F6"):
                return
            if self.tool_load is None and self.tool_report is not None:
                page = self.tool_report["output"]
                offset = page["next_offset"] if key == "F5" else max(0, page["offset"] - page["limit"])
                if offset is not None and offset != page["offset"]:
                    self.tool_load = asyncio.create_task(self._read_tool(offset))
        elif key == "F5" and not self.inbox_open:
            target = self._tool_at(self.selection.cursor_key)
            if target is None:
                return
            self.tool_target = target
            self.tool_load = asyncio.create_task(self._read_tool(0))
        elif key == "F4" and not self.inbox_open and self.capture_load is None:
            target = self._capture_target(self.selection.cursor_key)
            if target is None:
                return
            self.capture_load = asyncio.create_task(self._open_capture(*target))
        elif (self.swarm_tree and self.open_roster is not None and shortcut in ("o", "r")
              and self.tree_load is None):
            cursor = self.selection.cursor_key
            batch = self.report["nodes"][cursor]["batch_id"] if type(cursor) is int else self.report["selected_batch"]
            if shortcut == "o" and type(cursor) is int:
                self.open_roster(batch)
            elif shortcut == "r" and self.tree_loader is not None:
                self.tree_load = asyncio.create_task(self._load_tree(None, batch=batch))
        elif shortcut in ("r", "R") and self.inbox_selection and not self.inbox_open:
            self._open_inbox()
        elif shortcut in ("r", "R") and self.refresh is not None:
            if self.refresh_task is None or self.refresh_task.done():
                self.refresh_task = asyncio.create_task(self._refresh())
        else:
            return
        context.mark_handled()
        context.prevent_default()

    async def _refresh(self):
        selected = self.selection.cursor_key
        captures = self.report["captures"]
        sequence = run = None
        if type(selected) is int:
            if selected < len(captures):
                run = captures[selected]["run"]
            else:
                sequence = self.report["events"][selected - len(captures)]["sequence"]
        try:
            report = await self.refresh()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.instructions.set_text(f"Timeline refresh failed · {exc}")
            return
        self.report = report
        self.title.set_text(timeline_title(report))
        captures, events = report["captures"], report["events"]
        self.count = len(captures) + len(events)
        if sequence is not None:
            selected = next((len(captures) + index for index, row in enumerate(events)
                             if row["sequence"] == sequence), None)
        elif run is not None:
            selected = next((index for index, row in enumerate(captures) if row["run"] == run), None)
        self._select(selected if type(selected) is int else self.count - 1)

    def _entry(self, index):
        if self.swarm_tree:
            return format_swarm_tree_row(self.report, self.report["nodes"][index]), None
        captures = self.report["captures"]
        if index < len(captures):
            return format_timeline_capture(captures[index]), None
        index -= len(captures)
        if self.lineage:
            position, index = self._lineage_at(index)
            return format_lineage_row(position, index), self._inbox_at(position, index - 1)
        if self.swarm:
            return format_swarm_event(self.report, index), self._inbox_at(self.report, index)
        return format_timeline_entry(self.report["events"][index]), None

    def _lineage_at(self, index):
        for position in self.report["positions"]:
            count = 1 + swarm_event_count(position)
            if index < count:
                return position, index
            index -= count
        raise IndexError("Lineage row outside the report")

    @staticmethod
    def _worker_at(report, index):
        index -= len(report["batch_events"]) + len(report.get("tower_events", ()))
        if 0 <= index < len(report["worker_events"]):
            return report["worker_events"][index]

    def _inbox_at(self, report, index):
        if self.inbox_reader and (event := self._worker_at(report, index)) is not None:
            receipts = [
                receipt for kind in ("archived_inputs", "copied_inputs", "inbox_delivery")
                for receipt in (event.get(kind) or {}).get("entries", ())
            ]
            if receipts:
                return report["batch_id"], event, receipts

    def _tool_at(self, key):
        if (not (self.swarm or self.lineage) or (self.tool_reader is None and self.capture_scope is None)
                or type(key) is not int):
            return None
        index = key - len(self.report["captures"])
        if index < 0:
            return None
        if self.lineage:
            report, index = self._lineage_at(index)
            index -= 1
        else:
            report = self.report
        if (event := self._worker_at(report, index)) is not None and event["kind"] == "tool.result":
            return key, report["batch_id"], event

    async def _read_tool(self, offset):
        from wairu.repl.commands import _escape_terminal_controls

        task = asyncio.current_task()
        _, batch, event = self.tool_target
        turn, sequence = event["turn_id"], event["sequence"]
        expected = self.tool_report
        self.instructions.set_text("Reading tool output · Esc return to timeline")
        try:
            if self.tool_reader is not None:
                report = await self.tool_reader(batch, turn, sequence, offset=offset, expected=expected)
            else:
                journal, workspace = self.capture_scope
                report = await asyncio.to_thread(read_swarm_tool_receipt, journal, workspace, batch, turn, sequence,
                                                 output=True, offset=offset)
            worker = {"batch": batch, **{key: event[key] for key in ("member", "origin", "iteration")}}
            page = report["output"]
            if (report["worker"] != worker or (report["turn_id"], report["receipt"]) != (turn, sequence)
                    or (expected and page["text_sha256"] != expected["output"]["text_sha256"])):
                raise ValueError("Saved tool output differs from the selected receipt")
            if (shown := event.get("draft_check")) and (check := report.get("draft_check")):
                if any(shown[key] != check[key] for key in ("run", "check", "draft_commit")):
                    raise ValueError("Saved draft check differs from the selected receipt")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.details.set_text(_escape_terminal_controls(str(exc)))
            self.instructions.set_text("Esc return to timeline")
        else:
            self.tool_report = report
            keys = ["F5 Next page"] if page["next_offset"] is not None else []
            if page["offset"]:
                keys.append("F6 Previous page")
            self.instructions.set_text(" · ".join([*keys, "Esc return to timeline"]))
            self.details.set_text(format_tool_receipt(report, command=None))
            if self.tree is not None:
                self.tree.focus_manager.request_focus(self.details, "read-worker-tool-output")
        finally:
            if self.tool_load is task:
                self.details.scroll_to_line(0)
                self.tool_load = None

    def _clear_tool(self):
        if self.tool_load is not None:
            self.tool_load.cancel()
        self.tool_target = self.tool_report = self.tool_load = None

    def _close_tool(self):
        index = self.tool_target[0]
        self._select(index)
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.selection, "return-to-worker-timeline")

    def _capture_target(self, key):
        if not self.capture_scope or not (self.swarm or self.lineage or self.council) or type(key) is not int:
            return None
        captures = self.report["captures"]
        if key < len(captures):
            capture = captures[key]
            if capture.get("path") and "source_state" not in capture:
                if self.council:
                    return self.council, None, capture["run"], None
                worker = capture["worker"]
                return worker["batch"], worker["member"], capture["run"], None
            return None
        index = key - len(captures)
        if self.lineage:
            report, index = self._lineage_at(index)
            index -= 1
        else:
            report = self.report
        event = report["events"][index] if self.council else self._worker_at(report, index)
        if event is None:
            return None
        available = {row["number"]: row for row in captures if row.get("path") and "source_state" not in row}
        for observation in event.get("observed_in", ()):
            if (capture := available.get(observation["capture"])) and (routes := observation.get("routes")):
                if self.council:
                    return self.council, None, capture["run"], routes[0]["number"]
                return report["batch_id"], event["member"], capture["run"], routes[0]["number"]

    async def _open_capture(self, batch, member, run, attempt):
        from wairu.sessions.trace_catalog import find_council_capture, find_worker_capture
        from wairu.sessions.trace_follow import read_trace_snapshot
        from wairu.tui.trace_browser import TraceBrowser

        journal, workspace = self.capture_scope

        def read():
            source = (find_council_capture(journal, workspace, batch, run) if member is None
                      else find_worker_capture(journal, workspace, batch, member, run))
            report, checkpoint = read_trace_snapshot(source.path, binding=source.binding)
            if attempt is not None and not 1 <= attempt <= len(report.get("provider_attempts", ())):
                raise ValueError("The selected provider attempt is no longer available")
            return source.path, report, checkpoint

        try:
            path, report, checkpoint = await asyncio.to_thread(read)
        except (OSError, ValueError, sqlite3.Error):
            subject = "council" if self.council else "worker"
            self.instructions.set_text(f"Registered {subject} capture unavailable · Esc back")
        else:
            if self.tree is not None:
                browser = TraceBrowser(report, workspace, self._close_capture, attempt=attempt,
                                       path=path, checkpoint=checkpoint, close_label="Return to timeline")
                self.tree.mount(self, browser)
                browser.bind_keys()
                self.capture_browser = browser
                self.timeline.set_visibility(Visibility.HIDDEN)
                self.set_tracks([Length.cells(0), Length.fill()])
                self.tree.focus_manager.request_focus(browser.selection, "open-worker-capture")
        finally:
            self.capture_load = None

    def _close_capture(self):
        asyncio.get_running_loop().call_soon(self._restore_timeline)

    def _restore_timeline(self):
        if self.capture_browser is None or self.tree is None:
            return
        self.tree.unmount(self.capture_browser.identifier)
        self.capture_browser = None
        self.timeline.set_visibility(Visibility.VISIBLE)
        self.set_tracks([Length.fill()])
        self.tree.focus_manager.request_focus(self.selection, "return-to-worker-timeline")

    def _populate(self):
        rows = [{"id": "previous", "label": "Previous entries"}] if self.start else []
        end = min(self.count, self.start + _PAGE_SIZE)
        for index in range(self.start, end):
            label, _ = self._entry(index)
            rows.append({"id": index, "label": label.partition("\n")[0]})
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
        self.timeline.set_tracks([Length.cells(1), Length.cells(min(6, len(rows))), Length.cells(1), Length.fill()])

    def activate(self, key):
        if self.tool_target is not None:
            self._clear_tool()
        if self.inbox_open:
            if key == "back":
                self._close_inbox()
            else:
                self._select_receipt(key)
        elif key == "close":
            self.close()
        elif key in ("next", "previous"):
            self.inbox_selection = None
            self.instructions.set_text(self.timeline_keys)
            self.start += _PAGE_SIZE if key == "next" else -_PAGE_SIZE
            self._populate()
        elif key in ("older-wakes", "latest-wakes") and self.tree_load is None:
            before = self.report["wake_page"]["next_before"] if key == "older-wakes" else None
            self.tree_load = asyncio.create_task(self._load_tree(before))
        elif type(key) is int:
            text, inbox = self._entry(key)
            self.inbox_selection = (key, *inbox) if inbox else None
            keys = "R Open inbox · ↑↓ Choose · Enter inspect · Esc close" if inbox else self.timeline_keys
            if self._capture_target(key) is not None:
                keys = "F4 Trace · " + keys
            if target := self._tool_at(key):
                keys = ("F5 Draft check output · " if target[2].get("draft_check") else "F5 Tool output · ") + keys
            self.instructions.set_text(keys)
            self.details.set_text(text)
            self.details.scroll_to_line(0)

    def _open_inbox(self):
        _, _, event, receipts = self.inbox_selection
        rows = []
        for index, receipt in enumerate(receipts):
            member = receipt.get("member", event["member"])
            label = f"Receipt #{receipt['sequence']} · recipient member {member}"
            if prefix := receipt.get("prefix_position"):
                label += f" · prefix {prefix}"
            rows.append({"id": index, "label": label})
        rows.append({"id": "back", "label": "Return to timeline"})
        self.inbox_open = True
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.timeline.set_tracks([Length.cells(1), Length.cells(min(6, len(rows))), Length.cells(1), Length.fill()])
        self.instructions.set_text("↑↓ Choose receipt · Enter read · Tab select text · Esc back")
        self.details.set_text("Choose an inbox receipt to read its saved message.")
        self.details.scroll_to_line(0)
        if len(receipts) == 1:
            self._select_receipt(0)

    def _close_inbox(self):
        if self.inbox_load is not None:
            self.inbox_load.cancel()
            self.inbox_load = None
        key = self.inbox_selection[0]
        self.inbox_open = False
        self._populate()
        self.selection.move_cursor(key - self.start)
        self.activate(key)

    def _select_receipt(self, index):
        if self.inbox_load is not None:
            self.inbox_load.cancel()
        _, batch, event, receipts = self.inbox_selection
        receipt = receipts[index]
        self.details.set_text(f"Reading inbox receipt #{receipt['sequence']}…")
        self.inbox_load = asyncio.create_task(self._read_receipt(batch, event, receipt))

    async def _read_receipt(self, batch, event, receipt):
        from wairu.repl.commands import _escape_terminal_controls

        try:
            text = await self.inbox_reader(batch, event, receipt)
        except (OSError, ValueError) as exc:
            self.details.set_text(str(exc))
        else:
            label = ("Copied inbox receipt" if "prefix_position" in receipt
                     else "Archived inbox receipt" if event.get("archived_inputs") else "Inbox receipt")
            self.details.set_text(f"{label} #{receipt['sequence']} · saved message\n\n"
                                  + _escape_terminal_controls(text))
        self.details.scroll_to_line(0)

    async def _load_tree(self, before, *, batch=None):
        try:
            report = await self.tree_loader(batch or self.report["root_batch"], before=before)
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
