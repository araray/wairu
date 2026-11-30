"""Browse and edit the upcoming goals in an AVUI conversation."""

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, ListSelectionMode, ListView, Stack

from wairu.host.job_access import plain_output
from wairu.sessions.journal import JournalConflict


class GoalQueue(Stack):
    def __init__(self, session, entries, close, *, read_only=False):
        self.session, self.entries, self.close = session, entries, close
        self.read_only = read_only
        self.moving = False
        self.editing = None
        self.pending = None
        self.key_handlers = ()
        self.router = None
        self.choices = ListView(WidgetConfig("upcoming-goal-list", tab_index=1))
        self.choices.set_selection_mode(ListSelectionMode.NONE)
        self.editor = AgentComposer(WidgetConfig("upcoming-goal-editor", focusable=True),
                                    AgentComposerConfig(persist_history=False))
        self.editor.set_submission_handler(self._save)
        self.editor.set_visibility(Visibility.HIDDEN)
        self.hint = Label("")
        super().__init__(Label("Upcoming conversation goals"), self.choices, self.editor, self.hint, id="goal-queue")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1)])
        self._populate(entries, 0)
        self._instructions()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handlers = tuple(self.router.add_handler(self, event, self._key, capture=True)
                                  for event in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        for handler in self.key_handlers:
            self.router.remove_handler(handler)
        self.key_handlers = ()
        self.router = None
        super().on_unmount()

    def _instructions(self):
        if self.editing is not None:
            text = "Enter saves · Ctrl+J newline · Esc cancels"
        elif self.moving:
            text = "↑/↓ move this goal · Space finishes · Esc closes"
        elif self.entries and self.read_only:
            text = "↑/↓ browse · Esc closes"
        elif self.entries:
            text = "↑/↓ browse · Space move · E edit · D remove · Esc closes"
        else:
            text = "No queued goals · Esc closes"
        self.hint.set_text(text)

    def _populate(self, entries, index):
        self.entries = entries
        self.choices.model.replace_all([
            {"id": entry["id"], "label": f"{number}. " + " ".join(plain_output(entry["objective"]).split())}
            for number, entry in enumerate(entries, 1)
        ])
        self.choices.move_cursor_edge(False)
        if entries:
            self.choices.move_cursor(min(index, len(entries) - 1))

    def _edit(self, entry):
        self.editing = entry
        self.editor.set_text(entry["objective"])
        self._show_editor(True)

    def _show_editor(self, visible):
        self.choices.set_visibility(Visibility.HIDDEN if visible else Visibility.VISIBLE)
        self.editor.set_visibility(Visibility.VISIBLE if visible else Visibility.HIDDEN)
        self.set_tracks([Length.cells(1), Length.cells(0) if visible else Length.fill(),
                         Length.fill() if visible else Length.cells(0), Length.cells(1)])
        self.tree.focus_manager.request_focus(self.editor if visible else self.choices, "goal-queue-edit")
        self._instructions()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key", "")
        if key in {"Esc", "Escape"}:
            if self.pending is None:
                if self.editing is None:
                    asyncio.get_running_loop().call_soon(self.close, self)
                else:
                    self.editing = None
                    self._show_editor(False)
        elif self.editing is not None or not self.entries or self.read_only:
            return
        elif key in {" ", "Space"}:
            if self.pending is None:
                self.moving = not self.moving
                self._instructions()
        elif (self.moving and key in {"Up", "Down"}) or key.casefold() in {"e", "d", "delete"} or key == "Enter":
            if self.pending is None:
                index = self.choices.cursor_row
                entry = self.entries[index]
                if key in {"Up", "Down"}:
                    destination = index + (-1 if key == "Up" else 1)
                    if 0 <= destination < len(self.entries):
                        self._change("move", entry["id"], str(destination + 1), destination)
                elif key.casefold() in {"d", "delete"}:
                    self.moving = False
                    self._change("remove", entry["id"], None, index)
                else:
                    self.moving = False
                    self._edit(entry)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _save(self, value, done):
        if self.editing is None or self.pending is not None:
            done(False, "No goal is ready to edit.")
            return
        self._change("edit", self.editing["id"], value, self.choices.cursor_row, done)

    def _change(self, action, identifier, value, index, done=None):
        self.pending = asyncio.create_task(self._update(action, identifier, value, index, done))

    async def _update(self, action, identifier, value, index, done):
        try:
            entries, _ = await self.session.upcoming_goals(action, identifier, value, expected=self.entries)
        except JournalConflict:
            try:
                entries, _ = await self.session.upcoming_goals()
            except (OSError, ValueError, sqlite3.Error):
                entries = self.entries
            self._populate(entries, index)
            if done:
                done(False, "The queue changed. Reopen this goal before editing.")
                self.editing = None
                self._show_editor(False)
            self.hint.set_text("The queue changed · review the list and try again")
        except (OSError, ValueError, sqlite3.Error) as exc:
            if done:
                done(False, str(exc))
            self.hint.set_text(plain_output(str(exc)))
        else:
            if done:
                done(True, "")
                self.editing = None
                self._show_editor(False)
            self._populate(entries, index)
            self._instructions()
        finally:
            self.pending = None
