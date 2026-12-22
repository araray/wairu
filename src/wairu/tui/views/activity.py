"""Local statistics with conversation-bound, keyboard-driven turn comparison."""

import asyncio
import sqlite3
from pathlib import Path

from wairu.repl.usage_stats import run_route_tokens
from wairu.sessions.journal import default_journal
from wairu.sessions.session_history import workspace_headless_status
from wairu.sessions.turn_comparison import read_turn_usage_history, turn_usage_history_rows
from wairu.sessions.turn_recovery import private_council_recovery_rows, recorded_route_row, repair_recovery_rows

from .inspector import Inspector, Row, line

# The only scopes this inspector can request. In particular, never call /usage account.
HISTORY_LIMIT = 10
PAGES = (
    ("Run", "usage", "run"),
    ("Last", "usage", "last"),
    ("Status", "status", ""),
    ("Saved", "usage", "recorded"),
    ("History", "usage", "history"),
    ("Workspace", "usage", "workspace"),
    ("Latency", "status", "latency"),
    ("Tools", "status", "tools"),
    ("Queue", "status", "workspace"),
)
QUEUE_PAGE = len(PAGES) - 1
TABS = " ".join(f"{i} {page[0]}" for i, page in enumerate(PAGES, 1))
BROWSE = "↑↓ inspect · Tab scroll detail · R refresh · Esc back"
HISTORY = "Enter open · A pin left · C compare · N/P page · R refresh · Esc back"


def history_rows(report):
    """Scale only fully measured totals. Preserve partial samples in the detail."""
    turns = report["turns"]
    values = {}
    for turn in turns:
        if not turn.get("unavailable"):
            sample = turn["metrics"]["provider_total_tokens"]
            if sample["possible"] and sample["measured"] == sample["possible"]:
                values[turn["turn_id"]] = sample["value"]
    maximum = max((n for n in values.values() if n is not None), default=0)
    rows = []
    for turn in turns:
        ident = turn["turn_id"]
        if turn.get("unavailable"):
            rows.append(Row(ident[:10], "Receipts unavailable", f"{ident}\nReceipts unavailable"))
            continue
        _, detail = turn_usage_history_rows({"turns": [turn], "next_before": None})[1]
        tokens = values.get(ident)
        if tokens is None:
            summary = "·" * 16 + "   incomplete"
        else:
            count = max(1, round(16 * tokens / maximum)) if tokens else 0
            summary = "━" * count + "·" * (16 - count) + f"   {tokens:,} tokens"
        summary += f"   ·   {turn['engine'].title()}   ·   {turn['phase']}"
        rows.append(
            Row(
                ident[:10],
                summary,
                f"{ident}\nMeasured / possible    ·    Fully measured provider totals set the scale.\n\n{detail}",
                ident,
            )
        )
    return rows


def queue_rows(queue):
    latest = queue["latest"]
    entries = [row for row in queue["pending"] if latest is None or row["turn_id"] != latest["turn_id"]]
    if latest:
        entries.insert(0, latest)
    finished = queue.get("latest_finished")
    if finished and (latest is None or finished["turn_id"] != latest["turn_id"]):
        entries.append(finished)
    rows = []
    for entry in entries:
        ident = entry["turn_id"]
        kind = entry["engine"].title()
        if attempt := entry.get("repair_attempt"):
            kind += f" repair {attempt['attempt']}/{attempt['limit']}"
        summary = f"{kind} · {entry['status']}"
        detail = [ident, summary]
        if entry.get("through_seq") is not None:
            detail.append(f"Recorded through #{entry['through_seq']}")
        if route := entry.get("recorded_route"):
            label, value = recorded_route_row(route)
            detail.append(f"{label} · {value}")
        if check := entry.get("required_check"):
            detail.append(f"Required shell check · {check}")
        detail.extend(f"{label} · {value}" for label, value in repair_recovery_rows(entry))
        detail.extend(f"{label} · {value}" for label, value in private_council_recovery_rows(entry))
        if command := entry.get("command"):
            detail.extend(("", "Watch this turn in a shell" if entry["coordinator_active"] else "Review in a shell", command))
        rows.append(Row(ident[:10], summary, "\n".join(detail), ident))
    return rows


class ActivityDashboard(Inspector):
    @property
    def title_width(self):
        return 12 if self.history or self.queue else 30

    def __init__(self, session, reader, close, *, initial=0):
        super().__init__("activity-dashboard", close)
        self.session = session
        self.reader = reader
        self.origin_scope = None
        self.routes = ()
        self.page = initial
        self.anchors = [None]
        self.older = self.left = self.drill = self.task = None
        self.history_key = None

    def _read_scope(self):
        info = self.session.get_session_info()
        return str(Path.cwd().resolve()), info.get("session_id")

    @property
    def screen_id(self):
        if self.drill:
            return "activity-compare" if self.drill[0] == "compare" else "activity-turn"
        if self.queue:
            return "activity-queue"
        return "activity-history" if self.history else self.identifier

    @property
    def history(self):
        return PAGES[self.page][2] == "history" and not self.drill

    @property
    def queue(self):
        return self.page == QUEUE_PAGE

    def on_arrange(self, context, content):
        title = PAGES[self.page][0]
        tabs = TABS.replace(title, title.upper(), 1)
        if content.size.width < len(tabs):
            tabs = f"{self.page + 1} {title.upper()} · 1–{len(PAGES)} pages"
        if self.heading.text != tabs:
            self.heading.set_text(tabs)
        super().on_arrange(context, content)

    def on_mount(self):
        super().on_mount()
        self.reload()

    def on_unmount(self):
        self._cancel()
        super().on_unmount()

    def _cancel(self):
        if self.task:
            self.task.cancel()
            self.task = None

    def back(self):
        if self.drill:
            self.drill = None
            self.reload(preserve=self.history_key)
        else:
            super().back()

    def reload(self, *, position=None, preserve=None):
        self._cancel()
        self.cards = ()
        self.routes = ()
        self.caption = "READING LOCAL RECORDS"
        self.hint.set_text("Esc back")
        self.replace_rows([], "Reading…")
        self.tree.focus_manager.request_focus(self.choices, "activity-page")
        self.task = asyncio.create_task(self._load(position, preserve))

    async def _load(self, position, preserve):
        current = asyncio.current_task()
        title, token, args = PAGES[self.page]
        if self.drill:
            title = "Compare" if self.drill[0] == "compare" else "Turn"
            args = " ".join(self.drill)
        routes = ()
        try:
            if self.origin_scope is None:
                self.origin_scope = self._read_scope()
            elif self.origin_scope != self._read_scope():
                raise ValueError("Conversation or workspace changed. Reopen the dashboard.")
            if self.history:
                workspace, parent = self.origin_scope
                if not isinstance(parent, str) or not parent.strip():
                    raise ValueError("Open a recorded conversation to browse turn history.")
                report = await asyncio.to_thread(
                    read_turn_usage_history,
                    default_journal(),
                    workspace,
                    parent,
                    limit=HISTORY_LIMIT,
                    before=self.anchors[-1],
                )
                rows = history_rows(report)
            elif self.queue:
                workspace, _ = self.origin_scope
                queue = await asyncio.to_thread(workspace_headless_status, default_journal(), workspace)
                rows = queue_rows(queue)
            else:
                if args == "run":
                    routes = run_route_tokens(self.session)
                data = await self.reader(token, args)
                rows = [Row(name, value, f"{name}\n\n{value}") for name, value in data]
            if self.origin_scope != self._read_scope():
                raise ValueError("Conversation or workspace changed. Reopen the dashboard.")
        except ValueError as exc:
            rows, error = [], str(exc)
        except (OSError, sqlite3.Error):
            rows, error = [], "Could not read the local journal."
        except Exception:
            rows, error = [], "Could not read local statistics."
        else:
            if self.queue:
                error = "No recorded headless turns in this workspace."
            elif self.history:
                error = "No closed recorded turns in this conversation."
            else:
                error = "No observations in this scope."
        if self.task is not current or not self.mounted:
            return
        self.task = None
        if rows:
            self.routes = sorted(
                routes, key=lambda route: route.inputs + route.outputs, reverse=True
            )
        self.caption = title.upper() + "   /   SNAPSHOT"
        self.hint.set_text(BROWSE)
        if preserve:
            position = next((i for i, row in enumerate(rows) if row.key == preserve), 0)
        if self.history:
            self.older = report["next_before"] if rows else None
            if not rows:
                self.left = None
            self._history_cards(rows)
        elif self.queue and rows:
            shown = len(queue["pending"])
            pending = queue["pending_turns"]
            if shown < pending:
                self.caption = f"QUEUE    {shown} OF {pending} OPEN SHOWN   /   SNAPSHOT"
            self.cards = (("RECORDED", str(queue["turns"])), ("OPEN", str(pending)))
        elif self.drill:
            self.hint.set_text("↑↓ inspect · Tab scroll detail · R refresh · Esc history")
            if rows and self.drill[0] == "compare":
                self.cards = (
                    ("LEFT", self.drill[1][:12]),
                    ("RIGHT", self.drill[2][:12]),
                    ("DELTA", "Full coverage only"),
                )
                # Open on measurements. The original route and provenance rows remain above.
                if position is None:
                    position = next(
                        (i for i, row in enumerate(rows) if row.title == "Measurements"), 0
                    )
        else:
            keys = {
                "Run": (
                    "This run · Lite calls",
                    "This run · input / output",
                    "This run · estimate",
                ),
                "Status": ("Model route", "Engine", "Tool permission"),
            }.get(title, ())
            featured = [row for row in rows if row.title in keys]
            self.cards = tuple(
                (row.title.removeprefix("This run · ").upper(), row.summary)
                for row in (featured or rows)[:3]
            )
        self.replace_rows(rows, error, position=position or 0)

    def chart_height(self, width, available):
        if not self.routes or width < 78 or available < 4:
            return 0
        return min(available, 3 + min(len(self.routes), 4))

    def paint_chart(self, put, width, height):
        accent = self.resolved_part_style("accent")
        other = self.resolved_part_style("done")
        muted = self.resolved_part_style("muted")
        error = self.resolved_part_style("error")
        count = height - 3
        start = min(36, width // 3)
        span = width - start - 28
        peak = max((r.inputs + r.outputs for r in self.routes if not r.incomplete), default=0)
        put(2, 5, f"ROUTE TOKENS   {count}/{len(self.routes)}", muted, start - 3)
        put(start, 5, "█ Input", accent, 10)
        put(start + 10, 5, "▓ Output", other, 10)
        put(width - 26, 5, "Tokens in / out", muted, 25)
        for y, route in enumerate(self.routes[:count], 6):
            put(2, y, f"{route.engine} · {line(route.label)}", self.resolved_style(), start - 3)
            if route.incomplete:
                put(start, y, "Partial coverage", error, span)
                put(width - 26, y, f"{route.incomplete} incomplete", error, 25)
                continue
            a = round(span * route.inputs / peak) if peak else 0
            total = round(span * (route.inputs + route.outputs) / peak) if peak else 0
            put(start, y, "█" * a, accent, a)
            put(start + a, y, "▓" * (total - a), other, total - a)
            put(start + total, y, "·" * (span - total), muted, span - total)
            put(width - 26, y, f"{route.inputs:,} / {route.outputs:,}", self.resolved_style(), 25)

    def _history_cards(self, rows):
        self.caption = f"HISTORY    PAGE {len(self.anchors)}   /   NEWEST FIRST"
        if self.left:
            self.caption += "    LEFT " + self.left[:10]
        self.hint.set_text(HISTORY)
        self.cards = (
            (
                ("PROVIDER TOKENS", "Page maximum = full bar"),
                ("LEFT TURN", self.left[:12] if self.left else "A to pin"),
                ("OLDER TURNS", "N for more" if self.older else "End of history"),
            )
            if rows
            else ()
        )

    def activate(self, index):
        row = self.selected
        if self.history and row and row.key:
            self.history_key = row.key
            self.drill = ("turn", row.key)
            self.reload()
        elif row:
            self.tree.focus_manager.request_focus(self.body, "read-activity")

    def handle(self, key):
        key = key.lower()
        if len(key) == 1 and key in "123456789":
            self.page = int(key) - 1
            self.drill = self.left = None
            self.anchors = [None]
            self.reload()
        elif key == "r":
            self.reload(
                position=self.choices.cursor_key or 0,
                preserve=self.selected.key if (self.history or self.queue) and self.selected else None,
            )
        elif not self.history or self.task:
            return False
        elif key == "n" and self.older:
            self.anchors.append(self.older)
            self.reload()
        elif key == "p" and len(self.anchors) > 1:
            self.anchors.pop()
            self.reload()
        elif key in ("a", "c"):
            row = self.selected
            if not row or not row.key:
                self.hint.set_text("Choose a turn with verified receipts · Esc back")
            elif key == "a":
                self.left = None if self.left == row.key else row.key
                self._history_cards(self.rows)
                self.mark_content_paint_invalidated()
            elif not self.left or self.left == row.key:
                self.hint.set_text("A pins the left turn · Choose a different turn and press C")
            else:
                self.history_key = row.key
                self.drill = ("compare", self.left, row.key)
                self.reload()
        else:
            return False
        return True
