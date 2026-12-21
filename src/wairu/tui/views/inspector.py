"""One keyboard and layout contract for searchable and measured NEXT reports."""

import asyncio
from dataclasses import dataclass

from avui.core import Point, Rect, Size
from avui.layout import EllipsisPlacement
from avui.widget import InvalidationClass, WidgetConfig
from avui.widgets import Label, Stack, TextInput, TextView, TextWrap
from avui.widgets.text import display_width, ellipsize

from wairu.host.job_access import plain_output
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.tui.trace_browser import TraceEntryList


def clean(value):
    return plain_output(redact_known_secrets(str(value)))


def line(value):
    return " ".join(clean(value).split())


@dataclass(frozen=True)
class Row:
    title: str
    summary: str
    detail: str
    key: str = ""


class _Results(TraceEntryList):
    """Mirror every AVUI cursor path, including paging, clicks and type-ahead."""

    def __init__(self, panel, name):
        self.panel = panel
        super().__init__(panel.activate, identifier=name + "-rows")
        self.set_show_count(False)

    def _follow(self, changed):
        if changed:
            self.panel.describe()
        return changed

    def click_row(self, row):
        return self._follow(super().click_row(row))

    def move_cursor(self, delta):
        return self._follow(super().move_cursor(delta))

    def move_cursor_edge(self, end):
        return self._follow(super().move_cursor_edge(end))

    def type_ahead(self, inserted):
        return self._follow(super().type_ahead(inserted))


class Inspector(Stack):
    """The list owns selection. Details, counts and the optional strip only read it."""

    def __init__(self, name, close, *, search=False):
        self.close = close
        self.rows = []
        self.cards = ()
        self.caption = ""
        self.heading = Label(WidgetConfig(name + "-heading", style_role="next-activity"))
        self.hint = Label(WidgetConfig(name + "-hint", style_role="next-hints"))
        self.query = (
            TextInput(WidgetConfig(name + "-search", tab_index=0, style_role="next-input"))
            if search
            else None
        )
        self.choices = _Results(self, name)
        self.body = TextView(WidgetConfig(name + "-detail", focusable=True, tab_index=2))
        self.body.set_wrap(TextWrap.WORD)
        self.body.set_selectable(True)
        super().__init__(WidgetConfig(name, style_role="next-progress"))
        self.add_child(self.heading)
        if self.query:
            self.add_child(self.query)
        self.add_child(self.choices)
        self.add_child(self.body)
        self.add_child(self.hint)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(
            self.router.add_handler(self, kind, self._key, capture=True)
            for kind in ("input.key.pressed", "input.text")
        )

    def on_unmount(self):
        for handler in self.handlers:
            self.router.remove_handler(handler)
        super().on_unmount()

    def back(self):
        asyncio.get_running_loop().call_soon(self.close, self, None)

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key", "")
        if event.type == "input.text" and (self.query or len(key) != 1):
            return
        if key in ("Esc", "Escape"):
            self.back()
        elif not self.handle(key):
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def replace_rows(self, rows, empty, *, position=0):
        self.rows = rows
        self.empty = empty
        self.choices.model.replace_all(
            [{"id": i, "label": self.label(row)} for i, row in enumerate(rows)]
        )
        if rows:
            self.choices.click_row(min(position, len(rows) - 1))
        else:
            self.describe()
        self.mark_invalidated(InvalidationClass.ARRANGE)

    def label(self, row):
        title = ellipsize(line(row.title), self.title_width, EllipsisPlacement.END)
        return (
            "  " + title + " " * (2 + self.title_width - display_width(title)) + line(row.summary)
        )

    @property
    def selected(self):
        index = self.choices.cursor_key
        if isinstance(index, int) and 0 <= index < len(self.rows):
            return self.rows[index]
        return None

    def describe(self):
        row = self.selected
        self.body.set_text(clean(row.detail if row else self.empty))
        self.body.scroll_to_line(0)
        self.mark_content_paint_invalidated()

    def chart_height(self, width, available):
        return 0

    def paint_chart(self, put, width, height):
        pass

    def on_arrange(self, context, content):
        w, h = content.size.width, content.size.height

        def place(widget, y, height):
            rect = Rect(
                Point(content.origin.x, content.origin.y + min(h, y)),
                Size(w, max(0, min(height, h - y))),
            )
            widget.layout_node().arrange(context, rect)

        place(self.heading, 0, 1)
        self.strip = bool(self.cards and w >= 56 and h >= 17)
        y = 4 if self.strip else 1
        if self.query:
            place(self.query, y, 1)
            y += 1

        self.chart = self.chart_height(w, max(0, h - y - 13))
        y += self.chart
        count = min(len(self.rows), max(1, h - y - 7))
        place(self.choices, y, count)
        self.divider = y + count
        place(self.body, self.divider + 1, h - self.divider - 2)
        place(self.hint, max(0, h - 1), 1)

    def on_paint(self, painter):
        rect = self.content_rect
        w, h = rect.size.width, rect.size.height
        accent = self.resolved_part_style("accent")
        alternate = self.resolved_part_style("done")
        muted = self.resolved_part_style("muted")

        def put(x, y, text, style, width):
            if 0 <= y < h and 0 <= x < w and width > 0:
                painter.write_text(
                    Point(rect.origin.x + x, rect.origin.y + y),
                    ellipsize(text, min(width, w - x), EllipsisPlacement.END),
                    style,
                )

        if self.strip:
            for i, (title, value) in enumerate(self.cards):
                x = i * w // len(self.cards)
                width = (i + 1) * w // len(self.cards) - x - 3
                color = alternate if i % 2 else accent
                put(x, 1, "┏" + "━" * width, color, width + 1)
                put(x, 2, "┃ " + line(title), color, width + 1)
                put(x, 3, "┃", color, 1)
                put(x + 2, 3, line(value), self.resolved_style(), width - 1)
        if self.chart:
            self.paint_chart(put, w, self.chart)
        index = self.choices.cursor_key
        position = f"{index + 1} / {len(self.rows)}" if self.selected else "—"
        caption = "  " + line(self.caption)
        put(0, self.divider, caption, alternate, w - len(position) - 3)
        x = min(display_width(caption) + 2, w - len(position) - 2)
        put(x, self.divider, "─" * max(0, w - x - len(position) - 3), muted, w)
        put(max(0, w - len(position) - 1), self.divider, position, accent, w)
