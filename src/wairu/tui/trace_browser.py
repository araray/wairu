"""Keyboard navigation for an independent, read-only trace snapshot."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack, TextBuffer, TextView, TextWrap

from wairu.sessions.journal import default_journal
from wairu.sessions.trace_ancestry import format_ancestry, inspect_ancestry
from wairu.sessions.trace_context import compare_contexts, format_context_diff
from wairu.sessions.trace_council_inputs import format_council_inputs, inspect_council_inputs
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_http import format_http, inspect_http
from wairu.sessions.trace_links import inspect_effect_link

_PAGE_SIZE = 256


def read_browser_snapshot(path: Path) -> tuple[dict, tuple[int, ...]]:
    effects: dict[int, None] = {}

    def record(row):
        if row["kind"] == "effect.reconciled":
            effects[row["journal_seq"]] = None

    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the trace path") from exc
    report = read_trace_report(path, include_context=True, on_record=record)
    return report, tuple(effects)


class _Entries(ListView):
    def __init__(self, activate, pin):
        super().__init__(WidgetConfig("trace-entries", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate
        self.pin = pin

    def activate_cursor(self):
        if self.cursor_key is None:
            return False
        self.activate(self.cursor_key)
        return True

    def toggle_selection(self):
        self.pin(self.cursor_key)
        return True

    def type_ahead(self, text):
        if text == " ":
            return self.toggle_selection()
        return super().type_ahead(text)


class TraceBrowser(Stack):
    def __init__(self, report, effects, workspace, close):
        self.report = report
        self.portable = report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
        self.attempts = report["attempts"] if self.portable else report.get("provider_attempts", ())
        self.effects = effects
        self.row_count = len(self.attempts) + len(effects)
        self.workspace = workspace
        self.close = close
        self.page_start = 0
        self.base: int | None = None
        self.lookup: asyncio.Task | None = None
        self.router = None
        self.key_handler: int | None = None
        self.instructions = Label("")
        self.selection = _Entries(self.activate, self.pin)
        self.details = TextView(WidgetConfig("trace-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        super().__init__(Label(self._title()), self.selection, self.instructions, self.details, id="trace-browser")
        self._populate()
        self._instructions()
        if self.attempts:
            self._set_detail(self._attempt_detail(0))
        elif self.effects:
            self._set_detail("Select a reconciled effect to look up its local receipt.")
        else:
            self._set_detail("The capture has no selectable provider attempts or effect links.")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.lookup is not None:
            self.lookup.cancel()
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = None
            self.router = None
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _title(self):
        state = "closed" if self.report["closed"] else "open or interrupted"
        if self.portable:
            title, capture = "Shareable trace", self.report["capture"]
            gaps = capture["missing_file_events"]
            missing = capture["missing_provider_observations"]
        else:
            title, gaps = "Saved trace", self.report["missing_events"]
            missing = self.report.get("provider_capture", {}).get("missing_observations")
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

    def _populate(self):
        rows = []
        if self.page_start:
            rows.append({"id": "previous", "label": "Previous entries"})
        end = min(self.page_start + _PAGE_SIZE, self.row_count)
        for index in range(self.page_start, end):
            if index < len(self.attempts):
                label = f"{self._route(index)} · {self.attempts[index]['outcome']}"
            else:
                label = f"Reconciled effect · journal #{self.effects[index - len(self.attempts)]}"
            rows.append({"id": index, "label": label})
        if end < self.row_count:
            rows.append({"id": "next", "label": "Next entries"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        if self.page_start:
            self.selection.move_cursor(1)
        self.set_tracks([Length.cells(1), Length.cells(min(5, len(rows))), Length.cells(1), Length.fill()])

    def _instructions(self):
        if self.base is None:
            prompt = "↑↓ Choose · Enter inspect · Space pin base · Tab read · Esc close"
        else:
            prompt = f"Base attempt {self.base + 1} · Enter compare · Space clear/change · Tab read · Esc close"
        self.instructions.set_text(prompt)

    def _set_detail(self, text):
        self.details.set_text(text)
        self.details.scroll_to_line(0)

    def _attempt_detail(self, index):
        item = self.attempts[index]
        status = f" · HTTP {item['status_code']}" if item.get("status_code") else ""
        sections = [f"{self._route(index)}\nOutcome · {item['outcome']}{status}"]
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
        if type(key) is int and key < len(self.attempts):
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
            self._populate()
        elif type(key) is int and key < len(self.attempts):
            self._set_detail(self._compare(key) if self.base not in (None, key) else self._attempt_detail(key))
        elif type(key) is int:
            sequence = self.effects[key - len(self.attempts)]
            self._set_detail(f"Looking up effect receipt #{sequence}…")
            self.lookup = asyncio.create_task(self._open_effect(sequence))

    def _compare(self, index):
        routes = f"Before · {self._route(self.base)}\nAfter · {self._route(index)}"
        if self.portable:
            comparison = "Prepared context is unavailable in shareable traces."
        else:
            try:
                comparison = format_context_diff(compare_contexts(self.report, str(self.base + 1), str(index + 1)))
            except ValueError as exc:
                comparison = str(exc)
        return f"{routes}\n\n{comparison}"

    async def _open_effect(self, sequence):
        try:
            detail = await asyncio.to_thread(
                inspect_effect_link, default_journal(), self.workspace, self.report["turn_id"], sequence
            )
        except (OSError, ValueError, sqlite3.Error):
            detail = f"Effect receipt #{sequence} unavailable. Open the trace in its original workspace and journal."
        self._set_detail(detail)
