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
    def __init__(self, journal, workspace, page, open_roster, close, *, before=None, finding_action=None):
        self.journal, self.workspace = journal, workspace
        self.open_roster, self.close = open_roster, close
        self.before, self.previous = before, ()
        self.load_task = None
        self.finding_action = finding_action
        self.marked = {}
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
        self.keys = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                          for kind in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        if self.load_task is not None:
            self.load_task.cancel()
        for key in self.keys:
            self.router.remove_handler(key)
        super().on_unmount()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            self.close(self)
        elif (key in ("Space", " ", "a", "v") and self.finding_action is not None
              and self.tree.focused_widget is self.selection and self.load_task is None):
            cursor = self.selection.cursor_key
            if key in ("Space", " "):
                self._toggle_finding(cursor)
            else:
                findings = tuple(self.marked.values())
                if not findings and (focused := self.entries.get(cursor)) is not None:
                    findings = (focused,)
                if findings:
                    self.finding_action(self, key, findings)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def show(self, page, *, selected=None):
        self.page = page
        if isinstance(page, SwarmFindings):
            self.older = page.next_before
            self.entries = {f"{hit.ref.batch}/{hit.ref.receipt}": hit for hit in page.hits}
            rows = [{"id": key, "label": f"[x] {hit.label}" if key in self.marked else hit.label}
                    for key, hit in self.entries.items()]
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
        for position, row in enumerate(rows):
            if row["id"] == selected:
                self.selection.move_cursor(position)
                break
        if self.finding_action is not None and (self.entries or self.marked):
            count = f" · {len(self.marked)} marked" if self.marked else ""
            self.hint.set_text(f"Enter reads result · Space marks · a draft · v council{count} · Esc")
            return
        self.hint.set_text(f"↑↓ Select · {enter} · Esc chat" if rows[:-1] else f"{empty} · Esc chat")

    def _toggle_finding(self, key):
        if key not in self.entries:
            return
        if key in self.marked:
            del self.marked[key]
        else:
            self.marked[key] = self.entries[key]
        self.show(self.page, selected=key)

    def activate(self, key):
        if key == "close":
            self.close(self)
        elif self.load_task is None:
            if key == "older":
                self.load_task = asyncio.create_task(self._page(self.older, (*self.previous, self.before)))
            elif key == "newer":
                self.load_task = asyncio.create_task(self._page(self.previous[-1], self.previous[:-1]))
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
            self.load_task = None
