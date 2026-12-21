"""A read-only, cursor-linked view of the current Swarm generation."""

from collections import Counter
from dataclasses import dataclass
from math import ceil

from avui.core import Point, Rect, Size
from avui.layout import EllipsisPlacement
from avui.render import Attr, Style
from avui.widget import InvalidationClass, WidgetConfig
from avui.widgets import Stack
from avui.widgets.text import ellipsize

from .projection import _safe

# Discrete host observations. Never infer percentage completed from tokens or time.
FINAL = {"completed": "done", "cancelled": "stopped", "failed": "failed"}
WAITING = {"queued", "queued for recovery", "dispatch held"}
ACTIVE = {"started", "open", "request active"}


@dataclass(frozen=True)
class Worker:
    key: str
    label: str
    phase: str
    category: str
    result: bool


def workers(view):
    rows = []
    for node in view["nodes"]:
        if node["parent"] != view["batch_id"]:
            continue
        state = node["state"]
        activity = node.get("activity") or state
        if state in FINAL:
            category, activity = FINAL[state], state
        elif activity in WAITING:
            category = "queued"
        elif "waiting" in activity or "cooldown" in activity:
            category = "waiting"
        elif state in ACTIVE or activity in ACTIVE:
            category = "working"
        else:
            category = "other"
        rows.append(
            Worker(
                node["id"],
                _safe(node["label"]),
                _safe(activity),
                category,
                bool(node.get("result")),
            )
        )
    return tuple(rows)


class ProgressGrid(Stack):
    """Keep AgentGraph as the only focus owner and page this overview to its cursor."""

    def __init__(self, roster):
        self.roster = roster
        self.rows = ()
        self.generation = None
        self.cursor = None
        self.mode = 0
        self.height = 0
        self.columns = 1
        super().__init__(WidgetConfig("swarm-progress-grid", style_role="next-progress"))
        self.add_child(roster.graph)

    def update_roster(self, view):
        self.rows = workers(view)
        self.generation = view["generation"]
        self.mark_invalidated(InvalidationClass.ARRANGE)

    def follow_cursor(self):
        # The tree can repaint one row without invalidating its parent.
        cursor = self.roster.graph.tree_view.cursor_key, self.roster.read_error
        if cursor != self.cursor:
            self.cursor = cursor
            self.mark_content_paint_invalidated()

    def cycle(self):
        self.mode = (self.mode + 1) % 3
        self.mark_invalidated(InvalidationClass.ARRANGE)

    def on_arrange(self, context, content):
        width, height = content.size.width, content.size.height
        self.columns = max(1, min(4, width // 36))
        available = height - (6 if self.mode == 1 else 9)
        capacity = max(0, (available - 2) // 2)
        if self.mode == 0:
            capacity = min(capacity, 3)
        if self.mode == 2 or not capacity or width < 38:
            self.height = 0
        else:
            self.height = 2 + 2 * min(max(1, ceil(len(self.rows) / self.columns)), capacity)
        self.roster.graph.layout_node().arrange(
            context,
            Rect(
                Point(content.origin.x, content.origin.y + self.height),
                Size(width, height - self.height),
            ),
        )

    def on_paint(self, painter):
        if not self.height:
            return
        rect = self.content_rect
        width = rect.size.width
        base = self.resolved_style()
        accent = self.resolved_part_style("accent")
        error = self.resolved_part_style("error")

        def write(x, y, text, style=base, cells=None):
            painter.write_text(
                Point(rect.origin.x + x, rect.origin.y + y),
                ellipsize(text, min(width - x, cells or width), EllipsisPlacement.END),
                style,
            )

        if self.roster.read_error or self.generation is None:
            write(0, 0, "SWARM   /   Live progress unavailable", error)
            write(0, 1, "The graph may show a previous observation.")
            return
        if not self.rows:
            write(0, 0, "SWARM   /   No current members", accent)
            return
        selected = self.roster.graph.selected_node
        current = next(
            (i for i, row in enumerate(self.rows) if selected and row.key == selected.task_id), 0
        )
        per_page = (self.height - 2) // 2 * self.columns
        start = current // per_page * per_page
        counts = Counter(row.category for row in self.rows)
        settled = sum(counts[key] for key in FINAL.values())
        prefix = f"SWARM   G{self.generation}   {settled}/{len(self.rows)} settled"
        if len(self.rows) > per_page:
            prefix += f"   {start + 1}-{min(start + per_page, len(self.rows))}"
        write(0, 0, prefix, accent)
        summary = "   ".join(
            f"{counts[key]} {key}"
            for key in ("done", "working", "waiting", "queued", "failed", "stopped", "other")
            if counts[key]
        )
        if width > len(prefix) + 4:
            write(len(prefix) + 3, 0, summary)
        write(0, 1, "─" * width, self.resolved_part_style("muted"))
        span = width // self.columns
        for slot, row in enumerate(self.rows[start : start + per_page]):
            focused = selected and selected.task_id == row.key
            x, y = slot % self.columns * span, 2 + 2 * (slot // self.columns)
            title = Style(base.fg, base.bg, base.attrs | Attr.REVERSE) if focused else base
            write(x, y, ("▸ " if focused else "  ") + row.label, title, span - 1)
            glyph = {
                "done": "■■■",
                "stopped": "x  ",
                "failed": "!  ",
                "working": "■■·",
                "waiting": "■··",
                "queued": "···",
                "other": "?  ",
            }[row.category]
            color = (
                error
                if row.category in {"failed", "stopped"}
                else self.resolved_part_style(
                    "muted"
                    if row.category in {"queued", "other"}
                    else "done"
                    if row.category == "done"
                    else "accent"
                )
            )
            write(
                x + 2,
                y + 1,
                f"{glyph} {row.phase}" + (" · result" if row.result else ""),
                color,
                span - 3,
            )
