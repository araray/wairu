"""Inspect verified search results and stage selected source excerpts."""

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextInput, TextView, TextWrap

from wairu.exceptions import ConfigurationError
from wairu.host.job_access import plain_output
from wairu.repl.code_search import search_hit_label, search_hit_relationships, search_summary
from wairu.tui.trace_browser import TraceEntryList


class _SearchQuery(TextInput):
    def __init__(self, search):
        super().__init__(WidgetConfig("code-search-query", tab_index=3))
        self.search = search
        self.set_max_length(4096)
        self.set_placeholder("Search an identifier or code phrase")

    def submit(self):
        return self.search(self.value.strip())


class CodeSearchView(Stack):
    def __init__(self, report, source, close, *, search=None, add_quote=None, indexes=None, open_source=None):
        self.source, self.close = source, close
        self.open_source = open_source
        self.search, self.add_quote = search, add_quote
        self.indexes = indexes
        self.keyword_scope = None
        self.index_choices = None
        self.hits, self.added = (), set()
        self.pending = self.key_handler = self.router = None
        self.title = Label("Search workspace code")
        self.query = _SearchQuery(self._submit_search)
        self.query.set_visibility(Visibility.VISIBLE if search else Visibility.HIDDEN)
        self.selection = TraceEntryList(self._activate, self._stage, identifier="code-search-results")
        self.detail = TextView(WidgetConfig("code-search-detail", focusable=True, tab_index=2), TextBuffer())
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        self.coverage = ""
        self.instructions = "Enter inspect · Space add to draft · Tab read excerpt · Esc close"
        if search:
            self.instructions = "Enter inspect · Space add · Ctrl+F refine · Esc draft"
        if indexes:
            self.instructions = "Enter inspect · Space add · Ctrl+F refine · F2 index · Esc draft"
        if open_source is not None:
            self.instructions = self.instructions.replace(" · Esc", " · Ctrl+O editor · Esc")
        self.status = Label(self.instructions)
        super().__init__(self.title, self.query, self.selection, self.status, self.detail, id="code-search")
        self._show(report)

    def _show(self, report):
        self.report = report
        self.hits = report.get("results", ()) if report else ()
        summary = search_summary(report) if report else "Search workspace code"
        title, _, coverage = summary.partition("\n")
        if self.keyword_scope is not None:
            collection, generation = self.keyword_scope
            title += f" · {collection}@{generation[:12]}"
        self.title.set_text(plain_output(title))
        self.coverage = plain_output(coverage)
        self.selection.set_visibility(Visibility.VISIBLE if self.hits else Visibility.HIDDEN)
        self.selection.model.replace_all([
            {"id": index, "label": plain_output(search_hit_label(hit))} for index, hit in enumerate(self.hits)
        ])
        self.set_tracks([Length.cells(1), Length.cells(int(self.search is not None)),
                         Length.cells(min(8, len(self.hits))), Length.cells(1), Length.fill()])
        if self.hits:
            self.selection.move_cursor_edge(False)
            self.status.set_text(self.instructions)
            self._inspect(0)
        else:
            self.status.set_text("Enter searches · F2 index · Esc draft" if self.indexes else "Enter searches · Esc draft")
            self.detail.set_text(self.coverage)
            self.detail.scroll_to_line(0)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.pending is not None:
            self.pending.cancel()
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = self.router = None
        super().on_unmount()

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in {"Esc", "Escape"}:
            if self.index_choices is not None:
                self._return_to_query()
            else:
                asyncio.get_running_loop().call_soon(self.close, self, None)
        elif key == "Ctrl+F" and self.search is not None and self.index_choices is None:
            self.tree.focus_manager.request_focus(self.query, "code-search-query")
        elif (key == "Ctrl+O" and self.open_source is not None and self.pending is None and self.index_choices is None
              and self.tree.focused_widget in {self.selection, self.detail} and (index := self.selection.cursor_key) is not None):
            self.pending = asyncio.create_task(self._open_hit(self.hits[index]))
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _open_hit(self, hit):
        try:
            target = await asyncio.to_thread(self.source.search_editor_target, hit)
            self.status.set_text(plain_output(await self.open_source(self.source, *target)))
        except (OSError, ValueError) as exc:
            self.status.set_text(plain_output(str(exc)))
        finally:
            self.pending = None

    def choose_index(self):
        if self.mounted and self.indexes is not None and self.index_choices is None and self.pending is None:
            self._open_indexes()

    def _open_indexes(self, before=None):
        self.index_choices = [("Default workspace search", None)]
        self.title.set_text("Choose a keyword index for code search")
        self.query.set_visibility(Visibility.HIDDEN)
        self._show_indexes("Loading keyword indexes…")
        self.pending = asyncio.create_task(self._read_indexes(before))

    async def _read_indexes(self, before):
        try:
            page = await self.indexes(before)
        except (ConfigurationError, OSError, ValueError, sqlite3.Error) as exc:
            self._show_indexes("Enter selects · Esc back", str(exc))
        else:
            for row in page["generations"]:
                scope = row["collection"], row["generation"]
                state = "active" if row["active"] else "retained"
                self.index_choices.append((f"{scope[0]}@{scope[1]} · {state} · {row['source_root']}", scope))
            if page["next_before"] is not None:
                self.index_choices.append(("Older generations", page["next_before"]))
            if before is not None:
                self.index_choices.append(("Newest generations", "newest"))
            hint = "Enter selects · Esc back"
            if len(self.index_choices) == 1:
                hint = "No keyword indexes · build with wairu index build --keyword-only"
            self._show_indexes(hint, "A selected generation uses local keyword search. Excerpts must still match the working tree.")
        finally:
            if self.pending is asyncio.current_task():
                self.pending = None

    def _show_indexes(self, hint, detail=""):
        choices = self.index_choices
        self.selection.set_visibility(Visibility.VISIBLE)
        self.selection.model.replace_all([
            {"id": index, "label": plain_output(label)} for index, (label, _) in enumerate(choices)
        ])
        self.set_tracks([Length.cells(1), Length.cells(0), Length.cells(min(8, len(choices))), Length.cells(1), Length.fill()])
        selected = next((i for i, (_, scope) in enumerate(choices) if scope == self.keyword_scope), 0)
        self.selection.move_cursor_edge(False)
        self.selection.move_cursor(selected)
        self.status.set_text(hint)
        self.detail.set_text(plain_output(detail))
        self.detail.scroll_to_line(0)
        self.tree.focus_manager.request_focus(self.selection, "code-search-results")

    def _return_to_query(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        self.index_choices = None
        self.query.set_visibility(Visibility.VISIBLE)
        self._show(self.report)
        self.tree.focus_manager.request_focus(self.query, "code-search-query")

    def _activate(self, index):
        if self.index_choices is None:
            self._inspect(index)
        elif self.pending is None:
            _, choice = self.index_choices[index]
            if choice == "newest":
                self._open_indexes()
            elif isinstance(choice, int):
                self._open_indexes(choice)
            else:
                if choice != self.keyword_scope:
                    self.keyword_scope = choice
                    self.report = None
                self._return_to_query()

    def _submit_search(self, query):
        if not query or self.pending is not None:
            return False
        self._show(None)
        self.status.set_text("Searching workspace…")
        self.pending = asyncio.create_task(self._run_search(query))
        return True

    async def _run_search(self, query):
        try:
            report = await self.search(query, keyword_scope=self.keyword_scope)
        except (ConfigurationError, OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            if self.query.value.strip() == query:
                self._show(report)
                if self.hits:
                    self.tree.focus_manager.request_focus(self.selection, "code-search-results")
            else:
                self.status.set_text("Query changed · Enter searches")
        finally:
            self.pending = None

    def _inspect(self, index):
        hit = self.hits[index]
        detail = f"{search_hit_label(hit)}\nRevision {hit['file_revision']}\n\n{hit['content']}"
        if relationships := search_hit_relationships(hit):
            detail += "\n\n" + "\n".join(relationships)
        if self.coverage:
            detail += "\n\n" + self.coverage
        self.detail.set_text(plain_output(detail))
        self.detail.scroll_to_line(0)

    def _stage(self, index):
        if index is not None and self.pending is None and self.index_choices is None:
            self.status.set_text("Checking source revision…")
            self.pending = asyncio.create_task(self._stage_excerpt(self.hits[index]))

    async def _stage_excerpt(self, hit):
        try:
            quote = await asyncio.to_thread(self.source.quote_search_hit, hit)
        except (OSError, ValueError) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            if self.add_quote is None:
                asyncio.get_running_loop().call_soon(self.close, self, quote)
            elif quote in self.added:
                self.status.set_text("Excerpt already added")
            elif self.add_quote(self, quote):
                self.added.add(quote)
                self.status.set_text(f"Added to draft ({len(self.added)}) · {self.instructions}")
        finally:
            self.pending = None
