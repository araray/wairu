"""Keyboard picker for the next foreground swarm grant."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.tui.trace_browser import TraceEntryList


class _ChoiceList(TraceEntryList):
    def __init__(self, select, inspect):
        super().__init__(select, identifier="swarm-grant-list")
        self.inspect = inspect

    def move_cursor(self, delta):
        changed = super().move_cursor(delta)
        if changed:
            self.inspect(self.cursor_key)
        return changed

    def move_cursor_edge(self, end):
        changed = super().move_cursor_edge(end)
        if changed:
            self.inspect(self.cursor_key)
        return changed

    def type_ahead(self, text):
        changed = super().type_ahead(text)
        if changed:
            self.inspect(self.cursor_key)
        return changed


class SwarmPicker(Stack):
    def __init__(self, choices, options, activate):
        self.choices, self.options, self.activate = choices, options, activate
        self.selection = _ChoiceList(self._activate, self._inspect)
        self.detail = TextView(WidgetConfig("swarm-grant-details", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.hint = Label("↑↓ Choose · Enter enables workers · Tab details · Esc cancels")
        super().__init__(Label("Choose foreground swarm workers"), self.selection, self.detail, self.hint, id="swarm-picker")
        self.set_tracks([Length.cells(1), Length.cells(min(7, len(choices))), Length.fill(), Length.cells(1)])
        self.selection.model.replace_all([
            {"id": index, "label": plain_output(row.label + (" · unavailable" if row.problem else ""))}
            for index, row in enumerate(choices)
        ])
        self.selection.move_cursor_edge(False)
        self._inspect(0)

    def _inspect(self, index):
        if index is not None:
            choice = self.choices[index]
            options = "\n\nOptions · " + " ".join(self.options) if self.options else ""
            self.detail.set_text(plain_output(choice.detail + options))
            self.detail.scroll_to_line(0)

    def _activate(self, index):
        try:
            arguments = self.choices[index].enable_arguments(self.options)
        except ValueError as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            asyncio.get_running_loop().call_soon(self.activate, self, arguments)
