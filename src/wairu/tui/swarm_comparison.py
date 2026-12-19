"""Compare two immutable worker-result receipts in AVUI."""

import asyncio
import sqlite3
from dataclasses import replace

from avui.layout import Axis, Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output


class SwarmComparison(Stack):
    def __init__(self, reports, load_page, close, *, review=None, stage=None):
        self.reports = list(reports)
        self.load_page, self.close = load_page, close
        completed = all(row.page.state == "completed" for row in reports)
        self.review = review if completed else None
        self.stage = stage if completed else None
        self.task = self.router = None
        self.key_handlers = []
        self.views = [
            TextView(WidgetConfig(f"swarm-compare-{side}", focusable=True, tab_index=index))
            for index, side in enumerate(("left", "right"), 1)
        ]
        for view in self.views:
            view.set_selectable(True)
            view.set_wrap(TextWrap.WORD)
        labels = [Label(report.title) for report in self.reports]
        columns = [Stack(label, view) for label, view in zip(labels, self.views, strict=True)]
        for column in columns:
            column.set_tracks([Length.cells(1), Length.fill()])
        body = Stack(columns[0], Label(""), columns[1], axis=Axis.HORIZONTAL)
        body.set_tracks([Length.fill(), Length.cells(2), Length.fill()])
        self.hint = Label("")
        super().__init__(Label("Compare swarm reports"), body, self.hint, id="swarm-comparison")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        for index in range(2):
            self._render(index)

    @property
    def focus(self):
        return self.views[0]

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handlers = [
            self.router.add_handler(self, kind, self._key, capture=True)
            for kind in ("input.key.pressed", "input.text")
        ]

    def on_unmount(self):
        for handler in self.key_handlers:
            self.router.remove_handler(handler)
        self.key_handlers.clear()
        self.router = None
        if self.task is not None:
            self.task.cancel()
        super().on_unmount()

    def _render(self, index):
        view = self.views[index]
        view.set_text(plain_output(self.reports[index].text()))
        view.scroll_to_line(0)
        shareable = all(not report.page.owner_only for report in self.reports)
        review = " · v council" if self.review and shareable else ""
        draft = " · a draft both" if self.stage and shareable else ""
        self.hint.set_text(f"Tab switches · ←/→ pages · ↑/↓ scroll{review}{draft} · Esc back")

    def _key(self, context):
        key = context.event.payload.get("text" if context.event.type == "input.text" else "key")
        if key in {"Esc", "Escape"}:
            asyncio.get_running_loop().call_soon(self.close, self)
        elif key in {"Left", "Right"}:
            index = 1 if self.tree.focused_widget is self.views[1] else 0
            page = self.reports[index].page
            target = page.number + (1 if key == "Right" else -1)
            if 1 <= target <= page.count and (self.task is None or self.task.done()):
                self.task = asyncio.create_task(self._load(index, page.ref, target))
        elif key == "v" and self.review is not None:
            asyncio.get_running_loop().call_soon(self.review, self)
        elif key == "a" and self.stage is not None:
            if self.task is None or self.task.done():
                asyncio.get_running_loop().call_soon(self.stage, self)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _load(self, index, ref, number):
        try:
            page = await asyncio.to_thread(self.load_page, ref, number)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.reports[index] = replace(self.reports[index], page=page)
            self._render(index)
