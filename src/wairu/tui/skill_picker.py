"""Browse and review skills before applying them to a draft."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextInput, TextView, TextWrap

from wairu.repl.skill_actions import browse_skills, read_skill, skill_text
from wairu.sessions.journal import contract_digest
from wairu.tui.trace_browser import TraceEntryList


class SkillPicker(Stack):
    def __init__(self, session, close):
        self.session, self.close = session, close
        self.rows = []
        self.preview = self.pending = self.handler = self.router = None
        self.title = Label("Choose a skill")
        self.query = TextInput(WidgetConfig("skill-filter", tab_index=2))
        self.query.set_placeholder("Filter by name, section or description")
        self.query.value_property.add_observer(self._filter)
        self.choices = TraceEntryList(self._inspect, self._stage, identifier="skill-results")
        self.detail = TextView(WidgetConfig("skill-preview", focusable=True, tab_index=3), TextBuffer())
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        self.hint = Label("Loading local skills…")
        super().__init__(self.title, self.query, self.choices, self.hint, self.detail, id="skill-picker")
        self.set_tracks([Length.cells(1), Length.cells(1), Length.cells(7), Length.cells(1), Length.fill()])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self.pending = asyncio.create_task(self._load())

    def on_unmount(self):
        if self.pending is not None:
            self.pending.cancel()
        if self.handler is not None:
            self.router.remove_handler(self.handler)
            self.handler = self.router = None
        super().on_unmount()

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in ("Esc", "Escape"):
            asyncio.get_running_loop().call_soon(self.close, self, None)
        elif key == "Enter" and self.tree.focused_widget is self.query:
            self.tree.focus_manager.request_focus(self.choices, "skill-results")
            self.choices.activate_cursor()
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _load(self):
        try:
            self.rows = await browse_skills(self.session)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(skill_text(str(exc)))
        else:
            self._filter()
        finally:
            self.pending = None

    def _filter(self, _previous=None, _current=None):
        terms = self.query.value.casefold().split()
        rows = [(name, label) for name, label in self.rows
                if all(term in f"{name} {label}".casefold() for term in terms)]
        self.choices.model.replace_all([{"id": name, "label": skill_text(f"{name} · {label}")} for name, label in rows])
        self.choices.move_cursor_edge(False)
        self.hint.set_text("Enter previews · Space stages · Tab filters or reads · Esc draft" if rows else "No matching skills · Esc draft")

    def _inspect(self, reference):
        self._start_read(reference, stage=False)

    def _stage(self, reference):
        self._start_read(reference, stage=True)

    def _start_read(self, reference, *, stage):
        if reference is not None and self.pending is None:
            self.hint.set_text("Reading skill…")
            self.pending = asyncio.create_task(self._read(reference, stage=stage))

    async def _read(self, reference, *, stage):
        try:
            if stage and self.preview is not None and self.preview[0] == reference:
                _, selected = self.preview
            else:
                selected = await read_skill(self.session, reference)
            if stage:
                asyncio.get_running_loop().call_soon(self.close, self, (reference, contract_digest(selected)))
            else:
                self.preview = (reference, selected)
                lines = [reference, f"Selection SHA-256 {contract_digest(selected)}", "", selected["instructions"]]
                self.detail.set_text(skill_text("\n".join(lines)))
                self.detail.scroll_to_line(0)
                self.hint.set_text("Space stages · Tab reads instructions · Esc draft")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(skill_text(str(exc)))
        finally:
            self.pending = None
