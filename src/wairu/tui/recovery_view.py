"""Inspect and act on one reviewed recorded turn in the owner terminal."""

from __future__ import annotations

import asyncio
import sqlite3
from functools import partial

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.turn_recovery import format_turn_recovery, resend_cursor
from wairu.tui.trace_browser import TraceEntryList


class RecoveryView(Stack):
    def __init__(self, recovery, snapshot, review, *, can_change, resume, close):
        self.recovery, self.can_change, self.resume, self.close = recovery, can_change, resume, close
        self.snapshot, self.review = snapshot, review
        self.operation = None
        self.confirming = False
        self.actions = {}
        self.title = Label("Turn recovery")
        self.selection = TraceEntryList(self._choose, identifier="recovery-actions")
        self.details = TextView(WidgetConfig("recovery-details", focusable=True, tab_index=2))
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.details, self.hint, id="recovery-view")
        self.show_summary()

    def _show(self, title, details, choices, *, confirming=False):
        self.confirming = confirming
        self.title.set_text(title)
        self.details.set_text(plain_output(details))
        self.details.scroll_to_line(0)
        self.actions = {index: action for index, (_, action) in enumerate(choices)}
        self.selection.model.replace_all([{"id": i, "label": label} for i, (label, _) in enumerate(choices)])
        self.selection.move_cursor_edge(False)
        self.set_tracks([Length.cells(1), Length.cells(len(choices)), Length.fill(), Length.cells(1)])
        self.hint.set_text("Enter selects · Tab to details · Esc goes back")
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.selection, "recovery")

    def show_summary(self):
        snapshot, review = self.snapshot, self.review
        choices = []
        if snapshot is None:
            details = "No pending recorded turn in this conversation."
        else:
            details = format_turn_recovery(snapshot, surface="picker")
            if not snapshot["coordinator_active"] and self.can_change():
                requirement = snapshot.get("credential_required")
                if requirement:
                    provider = plain_output(requirement["provider"])
                    choices.append((f"Set key for {provider}", partial(self._start, self._configure_provider, review, change=True)))
                if resend_cursor(snapshot):
                    choices.append(("Review provider resend", self._review_resend))
                if snapshot["phase"] not in {"archive_pending", "context_stopped", "closed", "archived"}:
                    choices.append(("Resume saved turn", partial(self._start, self._resume, review, change=True)))
                choices.append(("Review archive", partial(self._start, self._review_archive, review, change=True)))
        choices.extend((("Refresh recovery", partial(self._start, self._refresh)), ("Return to chat", self.close)))
        self._show("Turn recovery", details, choices)

    def _choose(self, key):
        if self._busy():
            return
        if action := self.actions.get(key):
            action()

    def _busy(self):
        return self.operation is not None and not self.operation.done()

    def back(self):
        if self._busy():
            return
        if self.confirming:
            self.show_summary()
        else:
            self.close()

    def _start(self, action, *args, change=False):
        if self._busy():
            return
        if change and not self.can_change():
            self.hint.set_text("Wait for the active turn to stop, then refresh recovery.")
            return
        self.hint.set_text("Working…")
        self.operation = asyncio.create_task(self._run(action, *args))

    async def _run(self, action, *args):
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))

    async def _refresh(self):
        self.snapshot, self.review = await self.recovery.inspect()
        self.show_summary()

    def _review_resend(self):
        review = self.review
        details = format_turn_recovery(self.snapshot, surface="picker")
        details += "\n\nThe earlier request may have incurred charges. Authorization records one resend for this request."
        self._show("Review provider resend", details, [
            ("Back to recovery", self.show_summary),
            ("Authorize one resend", partial(self._start, self._authorize, review, change=True)),
        ], confirming=True)

    async def _authorize(self, review):
        message = await self.recovery.authorize(review)
        await self._refresh()
        self.hint.set_text(plain_output(message))

    async def _resume(self, review):
        if message := await self.resume(review):
            self.hint.set_text(plain_output(message))

    async def _configure_provider(self, review):
        message = await self.recovery.configure_provider(review)
        await self._refresh()
        self.hint.set_text(plain_output(message))

    async def _review_archive(self, review):
        details, archive = await self.recovery.inspect_archive(review)
        choices = [("Back to recovery", self.show_summary)]
        if archive is not None:
            choices.append(("Archive and continue from saved prefix", partial(self._start, self._archive, archive, change=True)))
        self._show("Review archive", details, choices, confirming=True)

    async def _archive(self, review):
        detail = await self.recovery.archive(review)
        self.snapshot, self.review = await self.recovery.inspect()
        self.show_summary()
        self.details.set_text(plain_output(detail))

    async def shutdown(self):
        if self._busy():
            await asyncio.gather(self.operation, return_exceptions=True)
