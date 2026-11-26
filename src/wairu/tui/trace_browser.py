"""Keyboard navigation for saved and changing read-only trace snapshots."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack, TextBuffer, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.journal import default_journal
from wairu.sessions.trace_ancestry import format_ancestry, inspect_ancestry
from wairu.sessions.trace_context import compare_contexts, format_context_diff
from wairu.sessions.trace_council_inputs import (
    format_council_inputs,
    inspect_council_inputs,
    inspect_local_council_inputs,
)
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_find import format_trace_query
from wairu.sessions.trace_follow import TraceFollower, TraceSourceChanged
from wairu.sessions.trace_http import format_http, inspect_http
from wairu.sessions.trace_links import describe_effect_link, format_effect_link, inspect_effect_link
from wairu.sessions.trace_timing import TraceTiming, format_trace_timing
from wairu.sessions.trace_tool_calls import describe_tool_call, tool_call_timings
from wairu.sessions.trace_tools import format_attempt_tools

_PAGE_SIZE = 256


def read_browser_snapshot(path: Path) -> dict:
    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the trace path") from exc
    timing = TraceTiming()
    snapshot = read_trace_report(path, include_context=True, on_record=timing.observe)
    return timing.augment(snapshot)


class TraceEntryList(ListView):
    def __init__(self, activate, pin=None, *, identifier="trace-entries"):
        super().__init__(WidgetConfig(identifier, tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate
        self.pin = pin

    def activate_cursor(self):
        if self.cursor_key is None:
            return False
        self.activate(self.cursor_key)
        return True

    def toggle_selection(self):
        if self.pin is None:
            return False
        self.pin(self.cursor_key)
        return True

    def type_ahead(self, text):
        if text == " ":
            return self.toggle_selection()
        return super().type_ahead(text)


class TraceBrowser(Stack):
    def __init__(self, report, workspace, close, *, follow_state=None, attempt=None, close_label="Return to chat"):
        self._load_report(report)
        self.workspace = workspace
        self.close = close
        self.close_label = close_label
        self.follow_state = follow_state
        position = (attempt or 1) - 1
        self.page_start = position // _PAGE_SIZE * _PAGE_SIZE
        self.base: str | None = None
        self.detail_attempt: tuple[str, str | None] | None = None
        self.detail_tool: str | None = None
        self.detail_timing = False
        self.follow_task: asyncio.Task | None = None
        self.lookup: asyncio.Task | None = None
        self.router = None
        self.key_handler: int | None = None
        self.instructions = Label("")
        self.selection = TraceEntryList(self.activate, self.pin)
        self.details = TextView(WidgetConfig("trace-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.title = Label(self._title())
        self.page_rows = []
        super().__init__(self.title, self.selection, self.instructions, self.details, id="trace-browser")
        self._populate(reset=True)
        self._instructions()
        if attempt is None:
            self._initial_detail()
        else:
            self.selection.move_cursor(position - self.page_start)
            self.activate(self.row_keys[position])

    def _load_report(self, report):
        self.report = report
        self.portable = report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
        self.attempts = report["attempts"] if self.portable else report.get("provider_attempts", ())
        self.attempt_indices = {
            f"attempt:{index + 1 if self.portable else item['provider_attempt']}": index
            for index, item in enumerate(self.attempts)
        }
        self.effects = {f"effect:{link['journal_seq']}": link for link in report.get("effect_links", ())}
        self.tool_calls = {} if self.portable else {f"call:{item['call']}": item for item in report.get("tool_calls", ())}
        self.row_keys = [*self.attempt_indices, *self.effects, *self.tool_calls]
        self.row_positions = {key: index for index, key in enumerate(self.row_keys)}

    def _initial_detail(self):
        if self.attempts:
            self.detail_attempt = (next(iter(self.attempt_indices)), None)
            self._show_attempt()
        elif self.effects:
            self._set_detail("Select a tool effect or approval decision to look up its local receipt.")
        elif self.tool_calls:
            self.detail_tool = next(iter(self.tool_calls))
            self._show_tool_call()
        elif self.follow_state in ("following", "catching up", "waiting for header", "writer status unknown"):
            self._set_detail("Waiting for recorded attempts or tool results.")
        else:
            self._set_detail("The capture has no selectable provider attempts or effect links.")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.follow_task is not None:
            self.follow_task.cancel()
        if self.lookup is not None:
            self.lookup.cancel()
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = None
            self.router = None
        super().on_unmount()

    def follow(self, follower: TraceFollower):
        self.follow_task = asyncio.create_task(self._follow(follower))

    async def _follow(self, follower):
        while True:
            await asyncio.sleep(0.05 if self.follow_state == "catching up" else 0.25)
            try:
                update = await asyncio.to_thread(follower.poll, include_timing=self.detail_timing)
            except TraceSourceChanged:
                self._set_follow_state("source changed")
                return
            except OSError:
                self._set_follow_state("source unavailable")
                return
            except ValueError:
                self._set_follow_state("invalid source")
                return
            if update.report is not None:
                had_rows = bool(self.row_keys)
                self._load_report(update.report)
                self._populate(reset=not had_rows)
                if self.detail_timing:
                    self._show_timing(reset_scroll=False)
                elif not had_rows and self.row_keys:
                    self._initial_detail()
                elif self.detail_attempt:
                    self._show_attempt(reset_scroll=False)
                elif self.detail_tool:
                    self._show_tool_call(reset_scroll=False)
            self._set_follow_state(update.state)
            if update.terminal:
                return

    def _set_follow_state(self, state):
        self.follow_state = state
        self.title.set_text(self._title())
        if not self.row_keys and not self.detail_timing:
            self._initial_detail()

    def _key(self, context):
        payload = context.event.payload
        if not isinstance(payload, dict):
            return
        if payload.get("key") == "Esc":
            self.close()
            context.mark_handled()
        elif payload.get("key") == "F6" and self._has_timing():
            if self.lookup is not None:
                self.lookup.cancel()
                self.lookup = None
            self.detail_attempt = self.detail_tool = None
            self.detail_timing = True
            self._show_timing()
            context.mark_handled()
            context.prevent_default()
        elif (payload.get("key") == "F4" and "council_id" in self.report
              and (index := self.attempt_indices.get(self.selection.cursor_key)) is not None):
            if self.lookup is not None:
                self.lookup.cancel()
            self.detail_attempt = None
            self.detail_tool = None
            self.detail_timing = False
            self._set_detail("Looking up local council sources…")
            self.lookup = asyncio.create_task(self._open_local_sources(self.report, str(index + 1)))
            context.mark_handled()
            context.prevent_default()

    def _title(self):
        state = "closed" if self.report["closed"] else "open or interrupted"
        if self.portable:
            title, capture = "Shareable trace", self.report["capture"]
            gaps = capture["missing_file_events"]
            missing = capture["missing_provider_observations"]
        else:
            title, gaps = "Saved trace", self.report["missing_events"]
            missing = self.report.get("provider_capture", {}).get("missing_observations")
            if self.follow_state is not None:
                title, state = "Live trace", self.follow_state
        coverage = "provider observations unavailable" if missing is None else f"{missing} missing provider observations"
        return f"{title} · {state} · {gaps} missing file events · {coverage}"

    def _route(self, index):
        item = self.attempts[index]
        route = f"Attempt {index + 1} · route {item['route_ordinal']}"
        if self.portable:
            return f"{route} · request {item['request']}"
        instance = item["configured_instance"] or item["provider"] or "unknown provider"
        identity = f"{instance}/{item['model']}" if item["model"] else instance
        return f"{route} · {identity}"

    def _populate(self, *, reset=False):
        cursor = None if reset else self.selection.cursor_key
        if cursor in self.row_positions:
            self.page_start = self.row_positions[cursor] // _PAGE_SIZE * _PAGE_SIZE
        rows = []
        if self.page_start:
            rows.append({"id": "previous", "label": "Previous entries"})
        end = min(self.page_start + _PAGE_SIZE, len(self.row_keys))
        for key in self.row_keys[self.page_start:end]:
            if key in self.attempt_indices:
                index = self.attempt_indices[key]
                label = f"{self._route(index)} · {self.attempts[index]['outcome']}"
            elif key in self.effects:
                label = describe_effect_link(self.effects[key])
            else:
                label = describe_tool_call(self.tool_calls[key])
            rows.append({"id": key, "label": label})
        if end < len(self.row_keys):
            rows.append({"id": "next", "label": "Next entries"})
        rows.append({"id": "close", "label": self.close_label})
        if rows != self.page_rows:
            self.selection.model.replace_all(rows)
            self.page_rows = rows
            self.set_tracks([Length.cells(1), Length.cells(min(5, len(rows))), Length.cells(1), Length.fill()])
        if reset:
            self.selection.move_cursor_edge(False)
            if self.page_start:
                self.selection.move_cursor(1)
        elif cursor in self.row_positions and cursor != self.selection.cursor_key:
            row = self.row_positions[cursor] - self.page_start + bool(self.page_start)
            self.selection.move_cursor(row - self.selection.cursor_row)

    def _instructions(self):
        if self.base is None:
            prompt = "↑↓ Choose · Enter inspect · Space pin base · Tab read · Esc close"
        else:
            number = self.attempt_indices[self.base] + 1
            prompt = f"Base attempt {number} · Enter compare · Space clear/change · Tab read · Esc close"
        if "council_id" in self.report:
            prompt += " · F4 local sources"
        if self._has_timing():
            prompt = "F6 timing · " + prompt
        self.instructions.set_text(prompt)

    def _has_timing(self):
        return not self.portable and (self.follow_state is not None or "timing" in self.report or "timing_error" in self.report)

    def _show_timing(self, *, reset_scroll=True):
        if timing := self.report.get("timing"):
            text = format_trace_timing(timing)
        else:
            text = self.report.get("timing_error") or "Waiting for trace timing…"
        self._set_detail(text, reset_scroll=reset_scroll)

    def _set_detail(self, text, *, reset_scroll=True):
        line = 0 if reset_scroll else self.details.scroll_line
        if text != self.details.export_text:
            self.details.set_text(text)
            self.details.scroll_to_line(line)
        elif reset_scroll:
            self.details.scroll_to_line(0)

    def _show_attempt(self, *, reset_scroll=True):
        key, base = self.detail_attempt
        index = self.attempt_indices[key]
        text = self._attempt_detail(index) if base is None else self._compare(self.attempt_indices[base], index)
        self._set_detail(text, reset_scroll=reset_scroll)

    def _show_tool_call(self, *, reset_scroll=True):
        call = self.tool_calls.get(self.detail_tool)
        if call is None:
            self._set_detail("This call is outside the recent window. Open it with /trace explain FILE CALL.")
            return
        lines = [describe_tool_call(call), *tool_call_timings(call)]
        if len(lines) == 1:
            lines.append("No complete timing interval observed.")
        self._set_detail("\n".join(lines), reset_scroll=reset_scroll)

    def _attempt_detail(self, index):
        item = self.attempts[index]
        status = f" · HTTP {item['status_code']}" if item.get("status_code") else ""
        sections = [f"{self._route(index)}\nOutcome · {item['outcome']}{status}"]
        if not self.portable and (duration := item.get("duration_ns")) is not None:
            sections.append(f"Elapsed · {duration / 1_000_000:,.1f} ms")
        if self.portable:
            request, response = (item["directions"][key]["completeness"] for key in ("request", "response"))
            sections.append(f"Semantic evidence · request {request} · response {response}")
            return "\n\n".join(sections)
        if seat := item.get("participant"):
            seat_label = f"seat {item['seat']}" if seat == "seat" else seat
            sections.append(f"Round {item['round']} · {seat_label} · model call {item['attempt']}")
        else:
            sections.append(f"Model call {item['attempt']}")
        if context := item.get("context"):
            sections.append(f"Prepared context · {context['messages']['observed']} messages · "
                            f"{context['tools']['observed']} tool declarations")
        if item.get("context_manifest"):
            sections.append(format_attempt_tools(item))
        usage = [f"{item[key]} {label}" for key, label in (
            ("prompt_tokens", "input tokens"), ("cached_prompt_tokens", "cached input tokens"),
            ("completion_tokens", "output tokens"),
        ) if key in item]
        if usage:
            sections.append("Reported usage · " + " · ".join(usage))
        selector = str(index + 1)
        if "http" in item:
            sections.append(format_http(inspect_http(self.report, selector)))
        if item.get("council_inputs_available"):
            sections.append(format_council_inputs(inspect_council_inputs(self.report, selector)))
        if "history_bindings" in self.report or item.get("required_context_source") == "history_handoff":
            ancestry = inspect_ancestry(self.report, selector)
            if ancestry["state"] != "no_handoff_evidence":
                sections.append(format_ancestry(ancestry))
        return "\n\n".join(sections)

    def pin(self, key):
        if key in self.attempt_indices:
            self.base = None if key == self.base else key
            self._instructions()

    def activate(self, key):
        if self.lookup is not None:
            self.lookup.cancel()
            self.lookup = None
        if key == "close":
            self.close()
        elif key in ("next", "previous"):
            self.page_start += _PAGE_SIZE if key == "next" else -_PAGE_SIZE
            self._populate(reset=True)
        elif key in self.attempt_indices:
            self.detail_timing = False
            self.detail_tool = None
            self.detail_attempt = (key, self.base if self.base != key else None)
            self._show_attempt()
        elif key in self.effects:
            self.detail_timing = False
            self.detail_attempt = None
            self.detail_tool = None
            link = self.effects[key]
            self._set_detail(f"Looking up effect receipt #{link['journal_seq']}…")
            self.lookup = asyncio.create_task(self._open_effect(link))
        elif key in self.tool_calls:
            self.detail_timing = False
            self.detail_attempt = None
            self.detail_tool = key
            self._show_tool_call()

    def _compare(self, base, index):
        routes = f"Before · {self._route(base)}\nAfter · {self._route(index)}"
        if self.portable:
            comparison = "Prepared context is unavailable in shareable traces."
        else:
            try:
                comparison = format_context_diff(compare_contexts(self.report, str(base + 1), str(index + 1)))
            except ValueError as exc:
                comparison = str(exc)
        return f"{routes}\n\n{comparison}"

    async def _open_effect(self, link):
        if "worker" in self.report:
            self._set_detail("Use /swarm timeline BATCH --capture FILE for worker effect receipts.")
            return
        try:
            detail = await asyncio.to_thread(
                inspect_effect_link, default_journal(), self.workspace, self.report["turn_id"], link
            )
        except (OSError, ValueError):
            self._set_detail(f"Effect receipt #{link['journal_seq']} unavailable in the local journal for this workspace.")
        else:
            self._set_detail(format_effect_link(detail))

    async def _open_local_sources(self, snapshot, attempt):
        try:
            report = await asyncio.to_thread(inspect_local_council_inputs, snapshot, attempt, workspace=self.workspace)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._set_detail(str(exc))
        else:
            self._set_detail(format_council_inputs(report))


class TraceSearchView(Stack):
    def __init__(self, search, workspace, close):
        self.search, self.workspace, self.close = search, workspace, close
        self.browser = None
        self.router = None
        self.key_handler = None
        self.selection = TraceEntryList(self._select, identifier="trace-search-results")
        title, _, coverage = format_trace_query(search.report, include_matches=False).partition("\n")
        details = TextView(WidgetConfig("trace-search-coverage", focusable=True, tab_index=2), TextBuffer())
        details.set_wrap(TextWrap.WORD)
        details.set_selectable(True)
        details.set_text(plain_output(coverage))
        entries = []
        for index, row in enumerate(search.report["matches"]):
            fields = row["fields"]
            model = fields["model"]["value"] or "Unknown model"
            instance = fields["instance"]["value"]
            route = f"{instance}:{model}" if instance else model
            status = fields["http-status"]["value"]
            duration = fields["duration-ms"]["value"]
            label = [f"Capture {row['capture']} / Attempt {row['attempt']}", fields["outcome"]["value"], route]
            if status is not None:
                label.append(f"HTTP {status}")
            if duration is not None:
                label.append(f"{duration:,} ms")
            entries.append({"id": index, "label": plain_output(" · ".join(label))})
        entries.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(entries)
        self.selection.move_cursor_edge(False)
        hint = Label("↑↓ Choose · Enter inspect · Tab read coverage · Esc close")
        self.results = Stack(Label(title), self.selection, hint, details, id="trace-search-page")
        self.results.set_tracks([Length.cells(1), Length.cells(min(7, len(entries))), Length.cells(1), Length.fill()])
        super().__init__(self.results, id="trace-search")
        self.set_tracks([Length.fill()])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = self.router = None
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if self.browser is None and isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _select(self, index):
        if index == "close":
            self.close()
            return
        row = self.search.report["matches"][index]
        snapshot = self.search.snapshots[row["capture"]]
        self.browser = TraceBrowser(snapshot, self.workspace, self._return,
                                    attempt=row["attempt"], close_label="Return to search results")
        self.tree.mount(self, self.browser)
        self.results.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self.tree.focus_manager.request_focus(self.browser.selection, "trace-search")

    def _return(self):
        asyncio.get_running_loop().call_soon(self._show_results)

    def _show_results(self):
        if self.browser is None or self.tree is None:
            return
        self.tree.unmount(self.browser.identifier)
        self.browser = None
        self.results.set_visibility(Visibility.VISIBLE)
        self.set_tracks([Length.fill()])
        self.tree.focus_manager.request_focus(self.selection, "trace-search")
