"""Inspect and change the submitted follow-ups in the owning terminal."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.journal import JournalConflict


class FollowupQueue(Stack):
    def __init__(self, snapshot, update, edit, close):
        self.snapshot, self.update, self.edit, self.close = snapshot, update, edit, close
        self.task = self.router = None
        self.handlers = ()
        self.title = Label("")
        self.choices = ListView(WidgetConfig("followup-list", tab_index=1))
        self.choices.set_selection_mode(ListSelectionMode.NONE)
        self.detail = TextView(WidgetConfig("followup-preview", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        self.hint = Label("Space pause/resume · F5 refresh · Esc returns")
        self.status = Label("")
        super().__init__(self.title, self.choices, self.detail, self.hint, self.status, id="followup-queue")
        self.show_snapshot(snapshot)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                              for kind in ("input.key.pressed", "input.text", "input.mouse.pressed"))

    def on_unmount(self):
        for handler in self.handlers:
            self.router.remove_handler(handler)
        self.handlers = ()
        self.router = None
        super().on_unmount()

    def show_snapshot(self, snapshot):
        key, index = self.choices.cursor_key, self.choices.cursor_row
        self.snapshot = snapshot
        rows = []
        for number, entry in enumerate(snapshot.entries, 1):
            text = " ".join(plain_output(entry.text).split())
            short = text[:110] + ("…" if len(text) > 110 else "")
            images = f" · {entry.image_count} attached" if entry.image_count else ""
            rows.append({"id": entry.turn_id, "label": f"{number}. {short}{images}"})
        self.choices.model.replace_all(rows)
        if rows:
            index = next((i for i, row in enumerate(rows) if row["id"] == key), min(max(0, index), len(rows) - 1))
            self.choices.move_cursor_edge(False)
            self.choices.move_cursor(index)
        state = "paused" if snapshot.paused else "waiting"
        self.title.set_text(f"Follow-ups · {len(rows)} {state}")
        self.set_tracks([Length.cells(1), Length.cells(max(1, min(6, len(rows)))), Length.fill(),
                         Length.cells(1), Length.cells(1)])
        self._preview()

    def _selected(self):
        index = self.choices.cursor_row
        return self.snapshot.entries[index] if 0 <= index < len(self.snapshot.entries) else None

    def _preview(self):
        selected = self._selected()
        text = plain_output(selected.text) if selected else "No queued prompts."
        if selected and selected.image_count:
            kind = "image" if selected.image_count == 1 else "images"
            text = f"{selected.image_count} attached {kind}\n\n{text}"
        self.detail.set_text(text)
        self.detail.scroll_to_line(0)
        self.status.set_text("Enter edit · Alt+↑/↓ reorder · Delete remove" if selected else "")

    def back(self):
        if self.task is None:
            self.close(self)

    def refresh(self):
        if self.task is None:
            self._start("list")

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        in_list = self.tree.focused_widget is self.choices
        if event.payload.get("repeat") and key in {"Enter", "Delete", "Alt+Up", "Alt+Down", "Space"}:
            return
        if key in {"Esc", "Escape"}:
            asyncio.get_running_loop().call_soon(self.back)
        elif key == "F5":
            self.refresh()
        elif in_list and key in {" ", "Space"}:
            self._start("resume" if self.snapshot.paused else "pause")
        elif in_list and key in {"Up", "Down", "PageUp", "PageDown", "Home", "End"}:
            if key in {"Home", "End"}:
                self.choices.move_cursor_edge(key == "End")
            elif key in {"PageUp", "PageDown"}:
                self.choices.move_cursor_page(-1 if key == "PageUp" else 1)
            else:
                self.choices.move_cursor(-1 if key == "Up" else 1)
            self._preview()
        elif in_list and key in {"Enter", "Delete", "Alt+Up", "Alt+Down"}:
            if entry := self._selected():
                if key == "Enter":
                    self._start("edit", entry)
                elif key == "Delete":
                    self._start("remove", entry)
                else:
                    position = self.choices.cursor_row + (0 if key == "Alt+Up" else 2)
                    if 1 <= position <= len(self.snapshot.entries):
                        self._start("move", entry, position)
        else:
            if in_list and event.type in ("input.text", "input.mouse.pressed"):
                asyncio.get_running_loop().call_soon(self._preview)
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _start(self, action, entry=None, position=None):
        if self.task is None:
            self.task = asyncio.create_task(self._apply(action, entry, position))

    async def _apply(self, action, entry, position):
        try:
            if action == "edit":
                await self.edit(self, entry)
                return
            snapshot = await self.update(action, entry.turn_id if entry else "", position, self.snapshot)
            if self.tree is not None:
                self.show_snapshot(snapshot)
        except JournalConflict as exc:
            try:
                snapshot = await self.update("list", "", None, None)
            except (OSError, ValueError, sqlite3.Error):
                snapshot = self.snapshot
            if self.tree is not None:
                self.show_snapshot(snapshot)
                self.status.set_text(plain_output(str(exc)))
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.tree is not None:
                self.status.set_text(plain_output(str(exc)))
        finally:
            self.task = None
