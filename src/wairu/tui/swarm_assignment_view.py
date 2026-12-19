"""Read and quote private swarm assignment pages in AVUI."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap


class SwarmAssignmentView(Stack):
    def __init__(self, assignment, page, close, *, stage=None, finding=None):
        self.assignment, self.page, self.close = assignment, page, close
        self.stage = stage
        self.finding = finding if finding is not None and not finding.owner_only else None
        self.router, self.handlers = None, ()
        self.heading = Label("")
        self.body = TextView(WidgetConfig("swarm-assignment-body", focusable=True))
        self.body.set_selectable(True)
        self.body.set_wrap(TextWrap.CHAR)
        if stage is None:
            draft = ""
        else:
            draft = " · a draft both" if self.finding is not None else " · a draft page"
        self.hint = Label(f"←/→ pages · ↑/↓ scroll{draft} · Esc back")
        super().__init__(self.heading, self.body, self.hint, id="swarm-assignment")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self._show_page(page)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                              for kind in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        for handler in self.handlers:
            self.router.remove_handler(handler)
        super().on_unmount()

    def _show_page(self, page):
        text = self.assignment.display(page)
        self.page = page
        self.heading.set_text(f"Worker {self.assignment.ordinal} · recorded assignment · page {page}/{len(self.assignment.pages)}")
        self.body.set_text(f"{self.assignment.coordinates(page)}\n\n{text}")
        self.body.scroll_to_line(0)

    def quotes(self):
        assignment = self.assignment.quote(self.page)
        return (assignment, self.finding.quote()) if self.finding is not None else (assignment,)

    def _key(self, context):
        key = context.event.payload.get("text" if context.event.type == "input.text" else "key")
        if key in {"Esc", "Escape"}:
            asyncio.get_running_loop().call_soon(self.close, self)
        elif key in {"Left", "Right"}:
            page = self.page + (1 if key == "Right" else -1)
            if 1 <= page <= len(self.assignment.pages):
                self._show_page(page)
        elif key == "a" and self.stage is not None:
            asyncio.get_running_loop().call_soon(self.stage, self)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
