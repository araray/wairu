"""Keyboard inspection of file settings and their provenance."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, Stack, TextView, TextWrap

from wairu.tui.trace_browser import TraceEntryList


class SettingsView(Stack):
    def __init__(self, inspection, key):
        self.inspection = inspection
        self.entries = tuple(inspection.entries())
        self.selection = TraceEntryList(self._show, identifier="settings-keys")
        self.detail = TextView(WidgetConfig("settings-detail", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.CHAR)
        self.detail.set_selectable(True)
        self.search = AgentComposer(
            WidgetConfig("settings-filter", focusable=True, tab_index=3), AgentComposerConfig(persist_history=False),
        )
        self.search.set_submission_handler(self._filter)
        self.hint = Label("Tab to detail or filter · ↑↓ and Enter to inspect · Esc returns to chat")
        super().__init__(Label(inspection.title), self.selection, self.detail, self.hint, self.search, id="settings-view")
        self.set_tracks([Length.cells(1), Length.cells(7), Length.fill(), Length.cells(1), Length.cells(3)])
        self._show_keys("")
        self._show(key)

    def _show_keys(self, query):
        matched = [{"id": key, "label": label} for key, label in self.entries if query in key.casefold()]
        self.selection.model.replace_all([{"id": 0, "label": self.inspection.overview_label}, *matched])
        self.selection.move_cursor_edge(False)
        if query and matched:
            self.selection.move_cursor(1)
        return len(matched)

    def _filter(self, text, done):
        query = text.strip().casefold()
        count = self._show_keys("" if query == "*" else query)
        self._show(self.selection.cursor_key)
        self.hint.set_text(f"{count} matching keys · Enter opens a key · Esc returns to chat")
        done(True, "")
        if self.tree is not None:
            asyncio.get_running_loop().call_soon(self.tree.focus_manager.request_focus, self.selection, "settings-filter")

    def _show(self, key):
        self.detail.set_text(self.inspection.detail(key) if key else self.inspection.overview())
        self.detail.scroll_to_line(0)
