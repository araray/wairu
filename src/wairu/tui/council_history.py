"""Browse sealed council decisions and stage the selected memo in chat."""

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.council_comparison import MAX_COMPARED_COUNCILS, format_council_comparison
from wairu.sessions.council_memo import format_council_memo
from wairu.tui.trace_browser import TraceEntryList


class CouncilHistory(Stack):
    def __init__(self, page, *, scope, read_page, read_memo, compare, add_to_draft, close):
        self.read_page, self.read_memo = read_page, read_memo
        self.add_to_draft, self.close = add_to_draft, close
        self.scope = scope
        self.compare = compare
        self.marked = {}
        self.comparing = False
        self.cursors = [None]
        self.loading = self.memo = self.selected = None
        self.title = Label("")
        self.selection = TraceEntryList(self.activate, self._toggle_comparison_mark, identifier="council-history-entries")
        self.details = TextView(WidgetConfig("council-history-memo", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.details, self.hint, id="council-history")
        self.show_page(page)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.keys = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                          for kind in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        if self.loading is not None:
            self.loading.cancel()
        for key in self.keys:
            self.router.remove_handler(key)
        super().on_unmount()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            loop = asyncio.get_running_loop()
            if self.memo is None and not self.comparing:
                loop.call_soon(self.close, self)
            else:
                loop.call_soon(self.back)
        elif key == "d" and self.memo is None and not self.comparing and self.tree.focused_widget is self.selection:
            if self.loading is None:
                if len(self.marked) >= 2:
                    self.selected = self.selection.cursor_key
                    self.loading = asyncio.create_task(self._open_comparison(tuple(self.marked.values())))
                else:
                    self.hint.set_text("Mark at least two decisions with Space.")
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _focus_selection(self):
        if self.tree:
            self.tree.focus_manager.request_focus(self.selection, "council-history")

    def show_page(self, page, *, selected=None):
        self.page, self.memo = page, None
        self.comparing = False
        self.title.set_text(f"Council history · {self.scope}")
        self.details.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1)])
        rows = []
        for decision in page["decisions"]:
            question = " ".join(plain_output(decision["question_preview"] or "Decision").split())
            ident = decision["id"]
            mark = "[x] " if ident in self.marked else ""
            rows.append({"id": ident, "label": f"{mark}{decision['state'].title()} · {question[:72]} · {ident[:8]}"})
        if len(self.cursors) > 1:
            rows.append({"id": "newer", "label": "Newer decisions"})
        if page["next_before"] is not None:
            rows.append({"id": "older", "label": "Older decisions"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        for position, row in enumerate(rows):
            if row["id"] == selected:
                self.selection.move_cursor(position)
                break
        if page["decisions"]:
            marked = f" · {len(self.marked)} marked" if self.marked else ""
            self.hint.set_text(f"Enter memo · Space marks · d compares{marked} · Esc chat")
        else:
            self.hint.set_text("No sealed decisions here · Esc returns to chat")
        self._focus_selection()

    def back(self):
        self.show_page(self.page, selected=self.selected)

    def _toggle_comparison_mark(self, key):
        if self.loading is not None or self.memo is not None or self.comparing:
            return
        row = next((decision for decision in self.page["decisions"] if decision["id"] == key), None)
        if row is None or not row["rounds"]:
            return
        if key in self.marked:
            del self.marked[key]
        elif len(self.marked) < MAX_COMPARED_COUNCILS:
            self.marked[key] = f"{key}@{row['rounds']}"
        else:
            self.hint.set_text(f"Unmark a decision before selecting more than {MAX_COMPARED_COUNCILS}.")
            return
        self.show_page(self.page, selected=key)

    async def _open_comparison(self, selections):
        try:
            text = format_council_comparison(await self.compare(selections))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.comparing = True
            self.title.set_text("Compare council decisions")
            self.details.set_text(text)
            self.details.scroll_to_line(0)
            self.details.set_visibility(Visibility.VISIBLE)
            self.selection.model.replace_all([{"id": "back", "label": "Back to decisions"}])
            self.selection.move_cursor_edge(False)
            self.set_tracks([Length.cells(1), Length.cells(1), Length.fill(), Length.cells(1)])
            self.hint.set_text("↑/↓ scroll · Esc decisions")
            self.tree.focus_manager.request_focus(self.details, "council-comparison")
        finally:
            self.loading = None

    def activate(self, key):
        if self.loading is not None:
            return
        if key == "close":
            self.close(self)
        elif key == "back":
            self.back()
        elif key == "attach":
            self.add_to_draft(self, self.memo)
        elif key == "older":
            self.loading = asyncio.create_task(self._load_page([*self.cursors, self.page["next_before"]]))
        elif key == "newer":
            self.loading = asyncio.create_task(self._load_page(self.cursors[:-1]))
        else:
            self.loading = asyncio.create_task(self._open_memo(key))

    async def _load_page(self, cursors):
        try:
            page = await self.read_page(cursors[-1])
            self.cursors = cursors
            self.show_page(page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.loading = None

    async def _open_memo(self, identifier):
        try:
            memo = await self.read_memo(identifier)
            text = await asyncio.to_thread(format_council_memo, memo)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.memo, self.selected = memo, identifier
            self.title.set_text("Council decision memo")
            self.details.set_text(plain_output(text))
            self.details.scroll_to_line(0)
            self.details.set_visibility(Visibility.VISIBLE)
            self.selection.model.replace_all([
                {"id": "attach", "label": "Add decision to draft"},
                {"id": "back", "label": "Back to decisions"},
            ])
            self.selection.move_cursor_edge(False)
            self.set_tracks([Length.cells(1), Length.cells(2), Length.fill(), Length.cells(1)])
            self.hint.set_text("Tab to scroll memo · Esc goes back")
            self._focus_selection()
        finally:
            self.loading = None
