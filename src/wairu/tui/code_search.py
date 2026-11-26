"""Inspect verified search results and stage selected source excerpts."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.repl.code_search import search_hit_label, search_summary
from wairu.tui.trace_browser import TraceEntryList


class CodeSearchView(Stack):
    def __init__(self, report, source, close):
        self.hits, self.source, self.close = report["results"], source, close
        self.pending = self.key_handler = self.router = None
        title, _, coverage = search_summary(report).partition("\n")
        self.selection = TraceEntryList(self._inspect, self._stage, identifier="code-search-results")
        self.selection.model.replace_all([
            {"id": index, "label": plain_output(search_hit_label(hit))} for index, hit in enumerate(self.hits)
        ])
        self.selection.move_cursor_edge(False)
        self.detail = TextView(WidgetConfig("code-search-detail", focusable=True, tab_index=2), TextBuffer())
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        self.coverage = plain_output(coverage)
        self.instructions = "Enter inspect · Space add to draft · Tab read excerpt · Esc close"
        self.status = Label(self.instructions)
        super().__init__(Label(title), self.selection, self.status, self.detail, id="code-search")
        self.set_tracks([Length.cells(1), Length.cells(min(8, len(self.hits))), Length.cells(1), Length.fill()])
        self._inspect(0)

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
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            asyncio.get_running_loop().call_soon(self.close, self, None)
            context.mark_handled()

    def _inspect(self, index):
        hit = self.hits[index]
        detail = f"{search_hit_label(hit)}\nRevision {hit['file_revision']}\n\n{hit['content']}"
        if self.coverage:
            detail += "\n\n" + self.coverage
        self.detail.set_text(plain_output(detail))
        self.detail.scroll_to_line(0)

    def _stage(self, index):
        if index is not None and self.pending is None:
            self.status.set_text("Checking source revision…")
            self.pending = asyncio.create_task(self._stage_excerpt(self.hits[index]))

    async def _stage_excerpt(self, hit):
        try:
            quote = await asyncio.to_thread(self.source.quote_search_hit, hit)
        except (OSError, ValueError) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            asyncio.get_running_loop().call_soon(self.close, self, quote)
        finally:
            self.pending = None
