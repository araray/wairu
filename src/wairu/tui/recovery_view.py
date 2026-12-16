"""Inspect and act on one reviewed recorded turn in the owner terminal."""

from __future__ import annotations

import asyncio
import sqlite3
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextInput, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.provider_replay import parse_retry_read_timeout
from wairu.sessions.shell_recovery import UNVERIFIED_SHELL_REASON
from wairu.sessions.turn_recovery import (
    format_turn_recovery,
    observation_kind,
    recovery_credential_target,
    recovery_resume_label,
    resend_cursor,
    retry_timeout_cursor,
)
from wairu.tui.trace_browser import TraceEntryList


class _RecoveryInput(TextInput):
    def __init__(self):
        super().__init__(WidgetConfig("recovery-result-path", tab_index=3))
        self.set_max_length(4096)
        self.set_placeholder("Path to observed result JSON")
        self.on_submit = None

    def submit(self):
        return self.on_submit(self.value) if self.on_submit else False


class RecoveryView(Stack):
    def __init__(self, recovery, snapshot, review, *, can_change, resume, close, restore_draft=None):
        self.recovery, self.can_change, self.resume, self.close = recovery, can_change, resume, close
        self.restore_draft = restore_draft
        self.snapshot, self.review = snapshot, review
        self.operation = None
        self.confirming = False
        self.actions = {}
        self.title = Label("Turn recovery")
        self.selection = TraceEntryList(self._choose, identifier="recovery-actions")
        self.details = TextView(WidgetConfig("recovery-details", focusable=True, tab_index=2))
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.input_field = _RecoveryInput()
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.details, self.input_field, self.hint, id="recovery-view")
        self.show_summary()

    def _show(self, title, details, choices, *, confirming=False, submit_input=None,
              placeholder="Path to observed result JSON"):
        self.confirming = confirming
        self.title.set_text(title)
        self.details.set_text(plain_output(details))
        self.details.scroll_to_line(0)
        self.actions = {index: action for index, (_, action) in enumerate(choices)}
        self.selection.model.replace_all([{"id": i, "label": label} for i, (label, _) in enumerate(choices)])
        self.selection.move_cursor_edge(False)
        self.input_field.on_submit = submit_input
        self.input_field.set_placeholder(placeholder)
        self.input_field.set_value("")
        self.input_field.set_visibility(Visibility.VISIBLE if submit_input else Visibility.HIDDEN)
        self.set_tracks([Length.cells(1), Length.cells(min(len(choices), 8)), Length.fill(),
                         Length.cells(int(submit_input is not None)), Length.cells(1)])
        self.hint.set_text("Enter previews · Esc goes back" if submit_input else
                           "Enter selects · Tab to details · Esc goes back")
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.input_field if submit_input else self.selection, "recovery")

    def show_summary(self):
        snapshot, review = self.snapshot, self.review
        choices = []
        if snapshot is None:
            details = "No pending recorded turn in this conversation."
        else:
            details = format_turn_recovery(snapshot, surface="picker")
            if not snapshot["coordinator_active"] and self.can_change():
                if target := recovery_credential_target(snapshot):
                    provider, _, replacing = target
                    verb = "Replace" if replacing else "Set"
                    choices.append((f"{verb} key for {plain_output(provider)}",
                                    partial(self._start, self._configure_provider, review, change=True)))
                if resend_cursor(snapshot):
                    choices.append(("Review provider resend", self._review_resend))
                if retry_timeout_cursor(snapshot):
                    choices.append(("Extend HTTP read timeout", self._choose_read_timeout))
                if snapshot["phase"] == "effects":
                    for effect in snapshot["effects"]:
                        if kind := observation_kind(effect):
                            sequence, tool = effect["sequence"], plain_output(effect["tool"])
                            choices.append((f"Supply result · #{sequence} · {tool}", partial(self._choose_result_path, kind, effect)))
                            if kind == "shell":
                                choices.append((f"Record unknown shell outcome · #{sequence}",
                                                partial(self._start, self._record_result, kind, review, sequence,
                                                        {"unknown": UNVERIFIED_SHELL_REASON}, change=True)))
                if label := recovery_resume_label(snapshot):
                    choices.append((label, partial(self._start, self._resume, review, change=True)))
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
            ("Authorize resend and resume", partial(self._start, self._resume, review, True, change=True)),
        ], confirming=True)

    def _choose_read_timeout(self):
        details = format_turn_recovery(self.snapshot, surface="picker")
        self._show(
            "Extend HTTP read timeout", details, [], confirming=True,
            submit_input=partial(self._preview_read_timeout, self.review, details),
            placeholder="Read timeout in seconds",
        )

    def _preview_read_timeout(self, review, details, value):
        try:
            seconds = parse_retry_read_timeout(value)
        except ValueError as exc:
            self.hint.set_text(str(exc))
            return False
        self._show(
            "Review provider resend",
            f"{details}\n\nThe earlier request may have incurred charges. "
            "The timeout applies to one resend. Choose Resume saved turn after authorization.",
            [("Back to recovery", self.show_summary),
             (f"Authorize resend with {seconds}s read timeout",
              partial(self._start, self._authorize, review, seconds, change=True))],
            confirming=True,
        )
        return True

    async def _authorize(self, review, http_read_timeout=None):
        message = await self.recovery.authorize(review, http_read_timeout=http_read_timeout)
        await self._refresh()
        self.hint.set_text(plain_output(message))

    async def _resume(self, review, authorize_resend=False):
        if message := await self.resume(review, authorize_resend=authorize_resend):
            self.hint.set_text(plain_output(message))

    async def _configure_provider(self, review):
        message = await self.recovery.configure_provider(review)
        await self._refresh()
        self.hint.set_text(plain_output(message))

    def _choose_result_path(self, kind, effect):
        label = f"{effect['tool']} · effect #{effect['sequence']} · step {effect['step'] + 1}"
        self._choose_observation_path(kind, self.review, effect["sequence"], label)

    def _choose_observation_path(self, kind, review, effect, label):
        self._show(
            f"Open observed {kind} result",
            f"{label}\nEnter the path to a UTF-8 JSON file with the outcome you verified.",
            [], confirming=True, submit_input=partial(self._open_result, kind, review, effect, label),
        )

    def _open_result(self, kind, review, effect, label, path):
        if not path:
            self.hint.set_text("Enter a path to the result JSON.")
            return False
        self._start(self._preview_result, kind, review, effect, label, path, change=True)
        return True

    async def _preview_result(self, kind, review, effect, label, path):
        target, observation = await self.recovery.preview_observation(kind, review, effect, path)
        await self._show_result_preview(kind, review, effect, label, target, observation)

    async def _show_result_preview(self, kind, review, effect, label, target, observation):
        from wairu.sessions.tool_observation import format_observation_preview

        payload = await asyncio.to_thread(format_observation_preview, observation)
        payload = f"{target}\n\n{payload}" if target else payload
        self._show(
            f"Review observed {kind} result",
            f"{label}\nReviewed through #{review.cursor}\n\n{payload}\n\n"
            "Record your observation, then resume separately when ready.",
            [
                ("Back to recovery", self.show_summary),
                ("Record observation", partial(self._start, self._record_result, kind, review, effect, observation, change=True)),
            ],
            confirming=True,
        )

    async def _record_result(self, kind, review, effect, observation):
        message = await self.recovery.record_observation(kind, review, effect, observation)
        await self._refresh()
        self.hint.set_text(plain_output(message))

    async def _review_archive(self, review):
        details, archive = await self.recovery.inspect_archive(review)
        choices = [("Back to recovery", self.show_summary)]
        if archive is not None:
            choices.append(("Archive and continue from saved prefix", partial(self._start, self._archive, archive, change=True)))
            if self.restore_draft and (draft := await self.recovery.archive_draft(archive)) is not None:
                choices.append(("Archive and choose another model", partial(self._start, self.restore_draft, archive, change=True)))
                contents = f"prompt and {len(draft.images)} image(s)" if draft.images else "text"
                details += f"\n\nThis option restores the original {contents}. Enter sends the draft after you choose a route."
        self._show("Review archive", details, choices, confirming=True)

    async def preview_route_change(self):
        details, archive, draft = await self.recovery.inspect_route_change(self.snapshot, self.review)
        contents = f"prompt and {len(draft.images)} image(s)" if draft.images else "prompt text"
        self._show(
            "Review model change",
            f"{details}\n\nThe original {contents} will open in the draft. Press Enter in chat when ready to send.",
            [
                ("Back to recovery", self.show_summary),
                ("Archive and choose another model", partial(self._start, self.restore_draft, archive, change=True)),
            ],
            confirming=True,
        )

    async def _archive(self, review):
        detail = await self.recovery.archive(review)
        self.snapshot, self.review = await self.recovery.inspect()
        self.show_summary()
        self.details.set_text(plain_output(detail))

    async def shutdown(self):
        if self._busy():
            await asyncio.gather(self.operation, return_exceptions=True)


class DarwinRecoveryView(RecoveryView):
    def __init__(self, recovery, snapshot, *, can_change, resume, close):
        super().__init__(recovery, snapshot, None, can_change=can_change, resume=resume, close=close)

    def show_summary(self):
        from wairu.repl.recovery import DARWIN_RECOVERY_CONFIRMATIONS

        snapshot = self.snapshot
        choices = []
        if snapshot is not None and self.can_change():
            if effect := snapshot.shell_effect:
                label = f"run_command · invocation {effect[:12]}"
                choices.extend([
                    ("Supply observed shell result",
                     partial(self._choose_observation_path, "shell", snapshot.review, effect, label)),
                    ("Record unknown shell outcome", partial(self._choose_unknown_shell, snapshot.review, effect, label)),
                ])
            for key, label in snapshot.actions:
                action = partial(self._start, self._apply_darwin, snapshot.review, key, change=True)
                if key in DARWIN_RECOVERY_CONFIRMATIONS:
                    action = partial(self._confirm_darwin, key, action)
                choices.append((label, action))
        choices.extend((("Refresh recovery", partial(self._start, self._refresh)), ("Return to chat", self.close)))
        self._show("Darwin turn recovery", snapshot.details if snapshot else "No recorded Darwin turn.",
                   choices)

    def _choose_unknown_shell(self, review, effect, label):
        self._show(
            "Record unknown shell outcome",
            f"{label}\nEnter a reason why the shell exit could not be verified.",
            [], confirming=True, submit_input=partial(self._open_unknown_shell, review, effect, label),
            placeholder="Reason the exit is unknown",
        )

    def _open_unknown_shell(self, review, effect, label, reason):
        if not reason.strip():
            self.hint.set_text("Enter a reason the exit is unknown.")
            return False
        self._start(self._preview_unknown_shell, review, effect, label, reason, change=True)
        return True

    async def _preview_unknown_shell(self, review, effect, label, reason):
        target, observation = await self.recovery.preview_unknown_darwin_shell(review, effect, reason)
        await self._show_result_preview("shell", review, effect, label, target, observation)

    def _confirm_darwin(self, key, action):
        from wairu.repl.recovery import DARWIN_RECOVERY_CONFIRMATIONS

        title, label = {
            "resend": ("Review provider resend", "Authorize resend and resume"),
            "abandon": ("Review abandoning the turn", "Abandon this turn"),
            "skip_hook": ("Review skipping the post-tool hook", "Skip post-tool hook"),
        }[key]
        self._show(title, f"{self.snapshot.details}\n\n{DARWIN_RECOVERY_CONFIRMATIONS[key]}", [
            ("Back to recovery", self.show_summary), (label, action),
        ], confirming=True)

    async def _apply_darwin(self, review, action):
        if action in ("resume", "resend"):
            await self.resume(review, action)
        else:
            message = await self.recovery.apply_darwin(review, action)
            if action == "read_answer":
                self._show("Saved Darwin answer", message, [("Back to recovery", self.show_summary)], confirming=True)
            else:
                await self._refresh()
                self.hint.set_text(plain_output(message))

    async def _refresh(self):
        self.snapshot = await self.recovery.inspect_darwin()
        self.show_summary()
