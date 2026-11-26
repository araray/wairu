"""A local slash completion menu that keeps focus in the draft composer."""

from os.path import commonprefix

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack


class SlashMenu(Stack):
    def __init__(self):
        self.draft = None
        self.candidates = []
        self.selected = False
        self.dismissed = False
        self.hint = Label("")
        self.options = ListView(WidgetConfig("slash-completions", focusable=False))
        self.options.set_selection_mode(ListSelectionMode.NONE)
        self.options.set_show_count(False)
        super().__init__(self.hint, self.options, id="slash-menu")
        self.set_tracks([Length.cells(1), Length.fill()])
        self.set_visibility(Visibility.HIDDEN)

    @property
    def rows(self):
        return 1 + min(5, len(self.candidates)) if self.candidates else 0

    def hide(self, *, dismiss=False):
        self.draft = self.draft if dismiss else None
        self.dismissed = dismiss
        self.selected = False
        if self.candidates:
            self.candidates = []
            self.options.model.replace_all([])
            self.set_visibility(Visibility.HIDDEN)

    def update(self, draft, candidates, *, reopen=False):
        if not candidates:
            self.hide()
            return
        if draft == self.draft and self.dismissed and not reopen:
            return
        if draft == self.draft and candidates == self.candidates:
            return
        self.draft, self.candidates = draft, candidates
        self.selected = self.dismissed = False
        self.options.model.replace_all([
            {"id": idx, "label": self.label(text) + (f" · {help_text}" if help_text else "")}
            for idx, (text, help_text) in enumerate(candidates)
        ])
        self.options.move_cursor_edge(False)
        self.set_visibility(Visibility.VISIBLE)
        self._show_hint()

    def move(self, key):
        self.selected = True
        delta = -1 if key in {"Up", "PageUp"} else 1
        if key in {"PageUp", "PageDown"}:
            self.options.move_cursor_page(delta)
        else:
            self.options.move_cursor(delta)
        self._show_hint()

    def _show_hint(self):
        value = self.label(self.candidates[self.options.cursor_key or 0][0])
        if self.selected:
            self.hint.set_text(f"Enter inserts · {value} · Esc closes")
        else:
            self.hint.set_text(f"Tab completes · {value} · ↑↓ choose · Esc closes")

    def label(self, candidate):
        stem, space, _ = self.draft.rpartition(" ")
        return candidate.removeprefix(stem + space).strip()

    def completion(self):
        if self.selected:
            value = self.candidates[self.options.cursor_key or 0][0]
        else:
            value = commonprefix([candidate for candidate, _ in self.candidates])
            exact = self.candidates[0][0].casefold() == self.draft.casefold()
            unchanged = value.casefold() == self.draft.casefold()
            if not (len(self.candidates) == 1 or exact or unchanged):
                return value
            if unchanged and not exact:
                value = self.candidates[0][0]
        return value if value.endswith((":", " ")) else value + " "
