"""Inspect language-server locations and quote their verified source lines."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.repl.lsp_commands import navigation_summary
from wairu.tui.trace_browser import TraceEntryList


class LspResults(Stack):
    def __init__(self, report, entries, source, close, *, open_source=None):
        self.entries, self.source, self.close = entries, source, close
        self.open_source = open_source
        self.pending = self.key_handler = self.router = None
        self.selection = TraceEntryList(self.inspect, self.stage, identifier="lsp-locations")
        self.selection.model.replace_all([
            {"id": index, "label": plain_output(entry.label)} for index, entry in enumerate(entries)
        ])
        self.selection.move_cursor_edge(False)
        self.detail = TextView(WidgetConfig("lsp-details", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        editor = " · Ctrl+O editor" if open_source is not None else ""
        self.hint = f"Enter reads source · Space adds to draft{editor} · Esc chat"
        title = Label(plain_output(navigation_summary(report)))
        coverage = f"{len(entries)} {'result' if len(entries) == 1 else 'results'}"
        if omitted := report.get("omitted"):
            coverage += f" · {omitted} withheld"
        if report.get("truncated"):
            coverage += " · result limit reached"
        self.status = Label(self.hint)
        super().__init__(title, Label(coverage), self.selection, self.status, self.detail, id="lsp-results")
        self.set_tracks([Length.cells(1), Length.cells(1), Length.cells(min(8, len(entries))), Length.cells(1), Length.fill()])
        self.detail.set_text(plain_output(f"{entries[0].label}\nRevision {entries[0].revision}"))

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
            asyncio.get_running_loop().call_soon(self.close, self, None)
        elif (key == "Ctrl+O" and self.open_source is not None and self.pending is None
              and (index := self.selection.cursor_key) is not None):
            self.pending = asyncio.create_task(self._open_entry(self.entries[index]))
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _open_entry(self, entry):
        try:
            target = await asyncio.to_thread(self.source.navigation_editor_target, entry)
            self.status.set_text(plain_output(await self.open_source(self.source, *target)))
        except (OSError, ValueError) as exc:
            self.status.set_text(plain_output(str(exc)))
        finally:
            self.pending = None

    def inspect(self, index):
        self._read(index, stage=False)

    def stage(self, index):
        self._read(index, stage=True)

    def _read(self, index, *, stage):
        if index is not None and self.pending is None:
            self.status.set_text("Checking source revision…")
            self.pending = asyncio.create_task(self._quote(self.entries[index], stage))

    async def _quote(self, entry, stage):
        try:
            quote = await asyncio.to_thread(self.source.quote_navigation, entry)
        except (OSError, ValueError) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            if stage:
                asyncio.get_running_loop().call_soon(self.close, self, quote)
            else:
                self.detail.set_text(plain_output(f"{entry.label}\n\n{quote}"))
                self.detail.scroll_to_line(0)
                self.status.set_text(self.hint)
        finally:
            self.pending = None
