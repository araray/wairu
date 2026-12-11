"""Owner-terminal review of the conversation's open background questions."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    Label,
    ListView,
    Stack,
    TextView,
    TextWrap,
)

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.user_questions import QuestionFormDraft

_PAGE_SIZE = 8


class _QuestionMenu(ListView):
    def __init__(self):
        super().__init__(WidgetConfig("background-question-menu", tab_index=1))
        self.actions = []

    def activate_cursor(self):
        index = self.cursor_key
        if type(index) is not int or not 0 <= index < len(self.actions):
            return False
        super().activate_cursor()
        self.actions[index]()
        return True


class BackgroundInbox:
    def __init__(self, store, close, accepted):
        self.store = store
        self.close = close
        self.accepted = accepted
        self.task = None
        self.page = None
        self.starts = [0]
        self.form = None
        self.reviewing = False
        self.title = Label("Background questions")
        self.menu = _QuestionMenu()
        self.body = TextView(WidgetConfig("background-question-form", focusable=True, tab_index=2))
        self.body.set_wrap(TextWrap.WORD)
        self.status = Label("Loading questions…")
        self.attention = Label("")
        self.hint = Label("F8 returns to chat")
        self.editor = AgentComposer(WidgetConfig("background-question-input", focusable=True, tab_index=3),
                                    AgentComposerConfig(persist_history=False))
        self.editor.set_submission_handler(self._submit)
        self.root = Stack(self.title, self.menu, self.body, self.status, self.attention, self.hint, self.editor,
                          id="background-inbox")
        self._show_menu([("Return to chat", self.request_close)])

    @staticmethod
    def _focus(widget):
        if widget.tree is not None:
            widget.tree.focus_manager.request_focus(widget, "background-questions")

    @property
    def busy(self):
        return self.task is not None and not self.task.done()

    def request_close(self):
        if self.busy:
            self.status.set_text("Wait for the current question operation")
        else:
            self.close(self)

    def start(self):
        self._launch(self._load, [0], None)

    async def shutdown(self):
        if self.busy:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def _launch(self, operation, *args):
        if self.busy:
            self.status.set_text("A question operation is in progress")
            return
        self.task = asyncio.create_task(self._run(operation, *args))

    async def _run(self, operation, *args):
        try:
            await operation(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(str(exc))

    def _show_menu(self, entries):
        self.reviewing = False
        self.menu.actions = [action for _, action in entries]
        self.menu.model.replace_all([{"id": i, "label": label} for i, (label, _) in enumerate(entries)])
        self.menu.move_cursor_edge(False)
        self.body.set_visibility(Visibility.HIDDEN)
        self.editor.set_visibility(Visibility.HIDDEN)
        self.root.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1),
                              Length.cells(1), Length.cells(1), Length.cells(0)])
        self.hint.set_text("↑↓ Choose · Enter opens · F8 returns to chat")
        self._focus(self.menu)

    async def _load(self, starts, through, message=None):
        page = await asyncio.to_thread(self.store.page, after=starts[-1], through=through, limit=_PAGE_SIZE)
        self.page, self.starts = page, starts
        self._render_page(message)

    def _render_page(self, message=None):
        foreground = self.page["foreground"]
        offers = ([foreground] if foreground else []) + self.page["questions"]
        self.title.set_text(f"Background questions · Page {len(self.starts)}")
        entries = [(f"{item['title']} · {item['question_id'][:12]}", partial(self._launch, self._select, item))
                   for item in offers]
        if len(self.starts) > 1:
            entries.append(("Previous page", partial(self._launch, self._load, self.starts[:-1], self.page["through"])))
        if (after := self.page["next_after"]) is not None:
            entries.append(("Next page", partial(self._launch, self._load, [*self.starts, after], self.page["through"])))
        entries.extend([("Refresh questions", self.start), ("Return to chat", self.request_close)])
        self._show_menu(entries)
        self.status.set_text(message or ("" if offers else "No open background questions on this page"))

    async def _select(self, offer):
        record = await asyncio.to_thread(self.store.read, offer["turn_id"], offer["question_id"])
        if record["at"] != offer["at"] or record["state"] not in ("open", "pending"):
            await self._load([0], None, "The question changed. Review the current offers.")
            return
        if self.form is None or self.form.request != record:
            self.form = QuestionFormDraft(record)
            self.editor.set_text("")
        self._show_form()

    def _show_form(self):
        self.reviewing = True
        request = self.form.request
        deadline = request.get("answer_deadline_ms", request["deadline_ms"])
        local_time = datetime.fromtimestamp(deadline / 1000).strftime("%H:%M:%S")
        self.title.set_text(f"Review question · {self.form.token} · until {local_time}")
        self.menu.actions = [self._render_page]
        self.menu.model.replace_all([{"id": 0, "label": "Back to questions"}])
        self.menu.move_cursor_edge(False)
        self.body.set_visibility(Visibility.VISIBLE)
        self.editor.set_visibility(Visibility.VISIBLE)
        self.root.set_tracks([Length.cells(1), Length.cells(1), Length.fill(), Length.cells(1),
                              Length.cells(1), Length.cells(1), Length.cells(3)])
        self.hint.set_text("/questions returns to list · F8 returns to chat")
        self.status.set_text("")
        self._describe_form()
        self._focus(self.editor)

    def _describe_form(self):
        message = self.form.describe()
        if self.form.request["stage"] == "background":
            message += f"\n/withdraw {self.form.token} closes this window"
        self.body.set_text(message)
        self.body.scroll_to_line(0)

    def _submit(self, text, done):
        if self.busy or not self.reviewing:
            done(False, "Wait for the current question operation")
            return
        if text.strip() == "/questions":
            done(True, "")
            self._render_page()
            return
        self._launch(self._apply, text, done)

    async def _apply(self, text, done):
        question = self.form.request
        try:
            withdraw = text.split() == ["/withdraw", self.form.token] and question["stage"] == "background"
            answer = None if withdraw else self.form.apply(text)
            if answer is None and not withdraw:
                self._describe_form()
                self.status.set_text("Draft answer saved")
                done(True, "")
                return
            command = contract_digest({"question": question["question_id"], "at": question["at"],
                                       "answer": answer, "withdraw": withdraw})[:32]
            if withdraw:
                receipt = await asyncio.to_thread(self.store.withdraw, question, command)
            else:
                receipt = await asyncio.to_thread(self.store.answer, question, command, answer)
        except JournalConflict as exc:
            current = await asyncio.to_thread(self.store.read, question["turn_id"], question["question_id"])
            done(False, str(exc))
            if current["state"] not in ("open", "pending") or current["at"] != question["at"]:
                self.form = None
                await self._load([0], None, f"Question window changed · {current['state']}")
            else:
                self.status.set_text(str(exc))
            return
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(str(exc))
            done(False, str(exc))
            return
        self.form = None
        done(True, "")
        if receipt["state"] in ("queued", "admitted"):
            message = "Background answer queued. Return to chat to continue."
            self.accepted(message)
        elif receipt["state"] == "withdrawn":
            message = "Question withdrawn"
        else:
            message = "Answer recorded for the original turn"
        try:
            await self._load([0], None, message)
        except (OSError, ValueError, sqlite3.Error):
            self._render_page(message)
