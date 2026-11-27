"""Browse local swarm admissions or search saved findings."""

import asyncio
import sqlite3
from functools import partial

from avui.layout import Length
from avui.widgets import Label, Stack

from wairu.repl.commands import _escape_terminal_controls
from wairu.sessions.swarm_finding_search import SwarmFindings, search_swarm_findings
from wairu.sessions.swarm_view import SWARM_BATCH_PAGE_SIZE, read_swarm_batch_page, swarm_batch_label
from wairu.tui.trace_browser import TraceEntryList


class SwarmHistory(Stack):
    def __init__(self, journal, workspace, page, open_roster, close, *, before=None):
        self.journal, self.workspace = journal, workspace
        self.open_roster, self.close = open_roster, close
        self.before, self.previous = before, ()
        self.loading = None
        self.selection = TraceEntryList(self.activate, identifier="swarm-history-entries")
        self.hint = Label("")
        if isinstance(page, SwarmFindings):
            title = f"Swarm findings · {page.query}"
            self.load_page = partial(search_swarm_findings, journal, workspace, page.query, batch=page.batch)
        else:
            title = "Swarm history"
            self.load_page = partial(read_swarm_batch_page, journal, workspace)
        super().__init__(Label(title), self.selection, self.hint, id="swarm-history")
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
        if isinstance(page, SwarmFindings):
            self.older = page.next_before
            self.entries = {f"{hit.ref.batch}/{hit.ref.receipt}": hit for hit in page.hits}
            rows = [{"id": key, "label": hit.label} for key, hit in self.entries.items()]
            kind, enter, empty = "matches", "Enter reads result", "No saved swarm findings match this phrase"
        else:
            batches = page[:SWARM_BATCH_PAGE_SIZE]
            self.older = (batches[-1]["created"], batches[-1]["id"]) if len(page) > len(batches) else None
            self.entries = {row["id"]: row["id"] for row in batches}
            rows = [{"id": row["id"], "label": swarm_batch_label(row)} for row in batches]
            kind, enter, empty = "batches", "Enter opens roster", "No saved swarms in this workspace"
        if self.previous:
            rows.append({"id": "newer", "label": f"Newer {kind}"})
        if self.older is not None:
            rows.append({"id": "older", "label": f"Older {kind}"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.hint.set_text(f"↑↓ Select · {enter} · Esc chat" if rows[:-1] else f"{empty} · Esc chat")

    def activate(self, key):
        if key == "close":
            self.close(self)
        elif self.loading is None:
            if key == "older":
                self.loading = asyncio.create_task(self._page(self.older, (*self.previous, self.before)))
            elif key == "newer":
                self.loading = asyncio.create_task(self._page(self.previous[-1], self.previous[:-1]))
            else:
                self.open_roster(self, self.entries[key])

    async def _page(self, before, previous):
        try:
            page = await asyncio.to_thread(self.load_page, before=before)
            self.before, self.previous = before, previous
            self.show(page)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.hint.set_text(_escape_terminal_controls(str(exc)))
        finally:
            self.loading = None
