"""Browse local swarm admissions and reopen the selected saved roster."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widgets import Label, Stack

from wairu.repl.commands import _escape_terminal_controls
from wairu.sessions.swarm_view import SWARM_BATCH_PAGE_SIZE, read_swarm_batch_page, swarm_batch_label
from wairu.tui.trace_browser import TraceEntryList


class SwarmHistory(Stack):
    def __init__(self, journal, workspace, page, open_roster, close):
        self.journal, self.workspace = journal, workspace
        self.open_roster, self.close = open_roster, close
        self.before, self.previous = None, ()
        self.loading = None
        self.selection = TraceEntryList(self.activate, identifier="swarm-history-entries")
        self.hint = Label("")
        super().__init__(Label("Swarm history"), self.selection, self.hint, id="swarm-history")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.show(page)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.keys = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.loading is not None:
            self.loading.cancel()
        self.router.remove_handler(self.keys)
        super().on_unmount()

    def _key(self, context):
        if context.event.payload.get("key") in ("Esc", "Escape"):
            self.close(self)
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()

    def show(self, page):
        batches = page[:SWARM_BATCH_PAGE_SIZE]
        self.older = (batches[-1]["created"], batches[-1]["id"]) if len(page) > len(batches) else None
        rows = [{"id": row["id"], "label": swarm_batch_label(row)} for row in batches]
        if self.previous:
            rows.append({"id": "newer", "label": "Newer batches"})
        if self.older is not None:
            rows.append({"id": "older", "label": "Older batches"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.hint.set_text("↑↓ Select · Enter opens roster · Esc chat" if rows[:-1] else "No saved swarms in this workspace · Esc chat")

    def activate(self, key):
        if key == "close":
            self.close(self)
        elif self.loading is None:
            if key == "older":
                self.loading = asyncio.create_task(self._page(self.older, (*self.previous, self.before)))
            elif key == "newer":
                self.loading = asyncio.create_task(self._page(self.previous[-1], self.previous[:-1]))
            else:
                self.open_roster(self, key)

    async def _page(self, before, previous):
        try:
            page = await asyncio.to_thread(read_swarm_batch_page, self.journal, self.workspace, before)
            self.before, self.previous = before, previous
            self.show(page)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.hint.set_text(_escape_terminal_controls(str(exc)))
        finally:
            self.loading = None
