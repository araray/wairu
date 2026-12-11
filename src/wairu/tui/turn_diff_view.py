"""Browse private edit receipts and their saved patches in AVUI."""

import asyncio
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.turn_diff import format_turn_diff
from wairu.sessions.turn_undo import format_turn_undo
from wairu.tui.trace_browser import TraceEntryList


class TurnDiffView(Stack):
    def __init__(self, report, workspace, read, close, *, undo=None, formatter=None, return_to="chat", read_async=False,
                 review=None, commit=None, land=None, title="Recorded file edits"):
        self.workspace, self.read, self.close = workspace, read, close
        self.report = report
        self.undo = undo
        self.formatter = formatter
        self.return_to = return_to
        self.read_async = read_async
        self.review = review
        self.commit = commit
        self.land = land
        self.landing = None
        self.commit_report = self.undo_report = self.router = self.pending = None
        self.key_handlers = []
        self.list = TraceEntryList(self._activate, identifier="turn-diff-operations")
        self.detail = TextView(WidgetConfig("turn-diff-preview", focusable=True, tab_index=2))
        self.detail.set_selectable(True)
        self.detail.set_wrap(TextWrap.CHAR)
        self.hint = Label("")
        super().__init__(Label(title), self.list, self.detail, self.hint, id="turn-diff")
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(report["operations"]))), Length.fill(), Length.cells(1)])
        self.list.model.replace_all([{
            "id": str(row["operation"]), "label": self._label(row),
        } for row in report["operations"]])
        self.list.move_cursor_edge(False)
        if report["selected"] is not None:
            self.list.move_cursor(report["selected"]["operation"] - 1)
        self._render(report)

    def _label(self, row):
        if label := row.get("label"):
            return plain_output(f"{row['operation']} · {label}")
        path = row["files"][0]["path"].rsplit("/", 1)[-1] if row["files"] else row["tool"]
        return plain_output(f"{row['operation']} · {row['state']} · {path}")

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
        if self.pending is not None:
            self.pending.cancel()
        super().on_unmount()

    def _key(self, context):
        key = context.event.payload.get("text" if context.event.type == "input.text" else "key")
        if key in {"Esc", "Escape"}:
            if not self._busy():
                if self._preview_open():
                    self._render(self.report)
                else:
                    asyncio.get_running_loop().call_soon(self.close, self)
        elif key == "u" and self._undo_available():
            if not self._busy():
                self.pending = asyncio.create_task(self._load_undo())
        elif key == "a" and self.undo_report is not None:
            if self.undo_report["state"] == "ready" and not self._busy():
                self.hint.set_text("Restoring the selected patch…")
                self.pending = asyncio.create_task(self._load_undo(self.undo_report["digest"]))
        elif key == "v" and self._review_available():
            if not self._busy():
                asyncio.get_running_loop().call_soon(self.review, self)
        elif key == "c" and self.commit is not None and self.commit_report is None:
            if not self._busy():
                self.pending = asyncio.create_task(self._load_commit())
        elif key == "a" and self.commit_report is not None:
            if self.commit_report["state"] in ("ready", "prepared") and not self._busy():
                self.hint.set_text("Committing settled worker changes…")
                self.pending = asyncio.create_task(self._load_commit(self.commit_report["sha256"]))
        elif key == "l" and self.land is not None and not self._preview_open():
            if not self._busy():
                self.pending = asyncio.create_task(self._load_landing())
        elif key == "a" and self.landing is not None:
            if self.landing["state"] == "preview" and not self._busy():
                self.hint.set_text("Integrating reviewed changes…")
                self.pending = asyncio.create_task(self._load_landing(self.landing))
        elif key in {"Left", "Right"} and not self._preview_open() and (current := self.report["selected"]):
            page = current["page"] + (1 if key == "Right" else -1)
            if 1 <= page <= current["page_count"]:
                self._start(current["operation"], page)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _activate(self, key):
        return self.commit_report is None and self.landing is None and self._start(int(key), 1)

    def _preview_open(self):
        return any(report is not None for report in (self.undo_report, self.commit_report, self.landing))

    def _busy(self):
        return self.pending is not None and not self.pending.done()

    def _start(self, operation, page):
        if self._busy():
            return False
        self.pending = asyncio.create_task(self._load(operation, page))
        return True

    async def _load(self, operation, page):
        try:
            if self.read_async:
                report = await self.read(operation=operation, page=page)
            else:
                report = await asyncio.to_thread(self.read, operation=operation, page=page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))
        else:
            self._render(report)

    def _undo_available(self):
        selected = self.report["selected"]
        return (self.undo is not None and selected is not None and (selected["recorded_patch"] or selected["single_file_undo"])
                and selected["result_sequence"] is not None)

    def _review_available(self):
        selected = self.report["selected"]
        return self.review is not None and not self._preview_open() and selected is not None and bool(selected["reviewed_diff"])

    async def _load_landing(self, preview=None):
        from wairu.repl.worktree_commands import format_landing

        try:
            report = await asyncio.to_thread(self.land, preview=preview)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.landing = report
            self.detail.set_text(plain_output(format_landing(report)))
            self.detail.scroll_to_line(0)
            if report.get("publication_confirmed"):
                hint = "a records the completed integration · Esc diff"
            else:
                hint = "a integrates the reviewed changes · Esc diff" if report["state"] == "preview" else "Esc diff"
            self.hint.set_text(hint)
            self.tree.focus_manager.request_focus(self.detail, "worktree-integration")

    async def _load_commit(self, expected=None):
        from wairu.sessions.swarm_commits import format_worker_commit

        try:
            report = await asyncio.to_thread(self.commit, expected=expected)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.commit_report = report
            self.detail.set_text(plain_output(format_worker_commit(report, prefix="/swarm")))
            self.detail.scroll_to_line(0)
            self.hint.set_text("a commits the listed files · Esc diff" if report["state"] in ("ready", "prepared")
                               else "Esc diff")
            self.tree.focus_manager.request_focus(self.detail, "worker-commit-preview")

    async def _load_undo(self, expected=None):
        try:
            report = await self.undo(operation=self.report["selected"]["operation"], expected=expected)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.undo_report = report
            self.detail.set_text(plain_output(format_turn_undo(report)))
            self.detail.scroll_to_line(0)
            self.hint.set_text("a applies undo · Esc diff" if report["state"] == "ready" else "u refreshes · Esc diff")
            self.tree.focus_manager.request_focus(self.detail, "undo-preview")

    def _render(self, report):
        self.commit_report = self.undo_report = None
        self.landing = None
        self.report = report
        self.detail.set_text(self.formatter(report, inventory=False) if self.formatter else
                             format_turn_diff(report, self.workspace, inventory=False))
        self.detail.scroll_to_line(0)
        undo = " · u undo preview" if self._undo_available() else ""
        review = " · v council" if self._review_available() else ""
        commit = " · c commit result" if self.commit is not None else ""
        land = " · l integrate" if self.land is not None else ""
        self.hint.set_text(f"Enter selects · Tab to diff · ←/→ pages{undo}{review}{commit}{land} · Esc {self.return_to}")
