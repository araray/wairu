"""Find and reopen recorded conversations with AVUI's native widgets."""

from __future__ import annotations

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, ListSelectionMode, ListView, Stack, TextView, TextWrap

from wairu.sessions.session_history import SessionSelection, browse_sessions, show_session

_PAGE_SIZE = 12


class _SessionList(ListView):
    def __init__(self, activate, preview):
        super().__init__(WidgetConfig("session-history-list", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate
        self.preview = preview

    def activate_cursor(self):
        return self.cursor_key is not None and self.activate(self.cursor_key)

    def move_cursor(self, delta):
        moved = super().move_cursor(delta)
        if moved:
            self.preview(self.cursor_key)
        return moved

    def move_cursor_edge(self, end):
        moved = super().move_cursor_edge(end)
        self.preview(self.cursor_key)
        return moved

    def type_ahead(self, text):
        moved = super().type_ahead(text)
        if moved:
            self.preview(self.cursor_key)
        return moved


class SessionBrowser(Stack):
    def __init__(self, journal, workspace, first, query, close, reopen):
        self.journal = journal
        self.workspace = workspace
        self.query = query
        self.close = close
        self.reopen = reopen
        self.pages = [first]
        self.index = 0
        self.rows = {}
        self.task = None
        self.key_handler = None
        self.heading = Label("")
        self.detail = TextView(WidgetConfig("session-history-detail", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.search = AgentComposer(WidgetConfig("session-history-search", focusable=True, tab_index=3),
                                    AgentComposerConfig(persist_history=False))
        self.search.set_submission_handler(self._search)
        self.list = _SessionList(self._activate, self._preview)
        self.hint = Label("Enter opens · Tab to search · Esc back")
        super().__init__(self.heading, self.list, self.detail, self.hint, self.search, id="session-history")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(5), Length.cells(1), Length.cells(3)])
        self._display()

    def on_mount(self):
        super().on_mount()
        self.key_handler = self.tree.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.tree.router.remove_handler(self.key_handler)
            self.key_handler = None
        if self.task is not None and not self.task.done():
            self.task.cancel()
        super().on_unmount()

    def _key(self, context):
        if context.event.payload.get("key") == "Esc":
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()
            self.close()

    def _display(self):
        page = self.pages[self.index]
        heading = "Workspace sessions" + (f" · {self.query}" if self.query else "")
        self.heading.set_text(f"{heading} · page {self.index + 1}")
        self.rows = {f"session:{row['session_id']}": row for row in page["sessions"]}
        rows = [{"id": key, "label": f"{row['state']} · {row['title']}"} for key, row in self.rows.items()]
        if self.query:
            rows.append({"id": "all", "label": "All workspace sessions"})
        if page["next_cursor"] is not None:
            rows.append({"id": "older", "label": "Older results"})
        if self.index:
            rows.append({"id": "newer", "label": "Newer results"})
        self.list.model.replace_all(rows)
        self.list.move_cursor_edge(False)
        self._preview(self.list.cursor_key)
        self.hint.set_text("Enter opens · Tab to search · Esc back")

    def _preview(self, key):
        if row := self.rows.get(key):
            excerpt = row.get("excerpt") or row["preview"]
            meta = f"{row['session_id']} · {row['updated_at'][:10]} · {row['settled_turns']} settled turns"
            if row.get("source_parent"):
                meta += f"\nForked from {row['source_parent']} · {row['source_turn_id'][:8]}"
            self.detail.set_text(f"{meta}\n{excerpt}" if excerpt else meta)
        elif key in {"older", "newer"}:
            self.detail.set_text("Press Enter to load this page.")
        elif key == "all":
            self.detail.set_text("Press Enter to clear the search.")
        else:
            self.detail.set_text("No recorded sessions match.")
        self.detail.scroll_to_line(0)

    def _start(self, action, *args):
        if self.task is not None and not self.task.done():
            return False
        self.task = asyncio.create_task(self._run(action, *args))
        return True

    async def _run(self, action, *args):
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))

    def _search(self, draft, done):
        accepted = self._start(self._load, draft.strip() or None, None)
        done(accepted, "History is loading" if not accepted else "")

    def _activate(self, key):
        if self.task is not None and not self.task.done():
            return False
        if key == "all":
            return self._start(self._load, None, None)
        if key == "older" and self.index + 1 == len(self.pages):
            return self._start(self._load, self.query, self.pages[self.index]["next_cursor"])
        if key in {"older", "newer"}:
            self.index += 1 if key == "older" else -1
            self._display()
            return True
        return self._start(self._select, self.rows[key]["session_id"])

    async def _load(self, query, cursor):
        page = await asyncio.to_thread(browse_sessions, self.journal, self.workspace,
                                       query=query, cursor=cursor, limit=_PAGE_SIZE)
        if cursor is None:
            self.query, self.pages, self.index = query, [page], 0
        else:
            self.pages.append(page)
            self.index += 1
        self._display()
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.list if self.rows or self.query else self.search, "history-results")

    async def _select(self, session_id):
        current = await asyncio.to_thread(show_session, self.journal, self.workspace, session_id, limit=0)
        self.reopen(SessionSelection(session_id, current["resume_turn_id"]))
