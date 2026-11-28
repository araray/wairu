"""Browse recorded shell checks and their receipt-bound output."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.host.artifact_access import visible_artifact_text
from wairu.sessions.live_process_usage import format_live_process_activity
from wairu.sessions.process_usage import format_resource_usage
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.tui.trace_browser import TraceEntryList


class LiveShellOutputView(Stack):
    def __init__(self, capture, stream, close):
        self.capture, self.stream, self.close = capture, stream, close
        self.title = Label("")
        self.body = TextView(WidgetConfig("live-shell-body", focusable=True),
                             TextBuffer(TextBufferConfig(max_lines=8192, max_line_bytes=32 * 1024)))
        self.body.set_wrap(TextWrap.CHAR)
        self.body.set_selectable(True)
        self.resources = Label("")
        self.hint = Label("")
        super().__init__(self.title, self.body, self.resources, self.hint, id="live-shell-output")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1)])
        self.watch = self.router = self.handler = self.shown = None

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self.watch = asyncio.create_task(self._follow())

    def on_unmount(self):
        if self.watch is not None:
            self.watch.cancel()
        if self.handler is not None:
            self.router.remove_handler(self.handler)
        super().on_unmount()

    async def shutdown(self):
        if self.watch is not None:
            self.watch.cancel()
            await asyncio.gather(self.watch, return_exceptions=True)

    def _key(self, context):
        key = context.event.payload.get("key")
        if key == "Esc":
            asyncio.get_running_loop().call_soon(self.close)
        elif key in {"Left", "Right"}:
            self.stream = "stdout" if key == "Left" else "stderr"
            self._refresh()
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _refresh(self):
        self._refresh_resources()
        data, omitted = self.capture.snapshot(self.stream)
        key = (self.stream, data, omitted, self.capture.finished)
        if key == self.shown:
            return
        self.shown = key
        title = (f"Live shell {self.stream} · turn {self.capture.turn_id[:8]} · step {self.capture.step + 1} "
                 f"· effect #{self.capture.effect_sequence}")
        if omitted:
            title += f" · {omitted:,} earlier bytes omitted"
        self.title.set_text(title)
        text = visible_artifact_text(redact_known_secrets(data.decode("utf-8", errors="replace")))
        if not data:
            text = f"No {self.stream} received yet."
        self.body.set_text(text)
        self.body.scroll_to_line(max(0, text.count("\n") - 1))
        stage = "Preview ended · /tools checks for the recorded result" if self.capture.finished else "Command running"
        self.hint.set_text(f"{stage} · ← stdout · → stderr · Esc chat")

    def _refresh_resources(self):
        if usage := self.capture.resource_usage:
            self.resources.set_text(format_resource_usage(usage))
        elif not self.capture.finished and (sample := self.capture.process_sample):
            self.resources.set_text(format_live_process_activity(sample))
        else:
            self.set_track(2, Length.cells(0))
            return
        self.set_track(2, Length.cells(1))

    async def _follow(self):
        while True:
            self._refresh()
            if self.capture.finished:
                return
            await asyncio.sleep(0.2)


class ShellCheckBrowser(Stack):
    def __init__(self, snapshot, open_output, close):
        self.snapshot, self.open_output, self.close = snapshot, open_output, close
        self.rows = {row["number"]: row for row in snapshot["checks"]}
        self.current = None
        self.lookup = None
        self.router = self.handler = None
        self.title = Label("")
        self.selection = TraceEntryList(self._activate, identifier="shell-check-list")
        self.detail = TextView(WidgetConfig("shell-check-detail", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.CHAR)
        self.detail.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.detail, self.hint, id="shell-check-browser")
        self._show_list()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.lookup is not None:
            self.lookup.cancel()
        if self.handler is not None:
            self.router.remove_handler(self.handler)
        super().on_unmount()

    def _key(self, context):
        if context.event.payload.get("key") in {"Esc", "Escape"}:
            if self.lookup is not None:
                self.lookup.cancel()
            callback = self._show_list if self.current is not None else self.close
            asyncio.get_running_loop().call_soon(callback)
            context.mark_handled()
            context.prevent_default()
            context.stop_propagation()

    def _set(self, title, entries, body, hint):
        self.title.set_text(title)
        self.selection.model.replace_all(entries)
        self.selection.move_cursor_edge(False)
        self.detail.set_text(visible_artifact_text(redact_known_secrets(body)))
        self.detail.scroll_to_line(0)
        self.hint.set_text(hint)
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(entries))), Length.fill(), Length.cells(1)])
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.selection, "inspect-shell-check")

    def _show_list(self):
        selected = self.current["number"] if self.current is not None else None
        self.current = None
        entries = [{"id": number, "label": visible_artifact_text(redact_known_secrets(row["label"]))}
                   for number, row in self.rows.items()]
        entries.append({"id": "close", "label": "Return to chat"})
        note = "Choose a check to inspect its result." if self.rows else "No shell commands in this turn."
        if self.snapshot["earlier"]:
            note += f"\nEarlier results · /tools checks {self.snapshot['turn_id']} NUMBER"
        self._set(f"Shell checks · {self.snapshot['turn_id']}", entries, note, "↑↓ Select · Enter Inspect · Esc Chat")
        if selected is not None:
            self.selection.move_cursor(list(self.rows).index(selected))

    def _activate(self, key):
        if self.lookup is not None:
            return
        if key == "close":
            asyncio.get_running_loop().call_soon(self.close)
        elif key == "back":
            self._show_list()
        elif key == "output":
            self.lookup = asyncio.create_task(self._load_output(self.current["output"]))
        else:
            self.current = row = self.rows[key]
            entries = [{"id": "output", "label": "Open verified stdout or stderr"}] if row["output"] else []
            entries.append({"id": "back", "label": "Return to shell checks"})
            self._set(f"Shell check {key}", entries, row["detail"], "Tab Scroll result · Enter Select · Esc Checks")

    async def _load_output(self, receipts):
        try:
            await self.open_output(self, receipts)
        except (OSError, ValueError) as exc:
            self.hint.set_text(visible_artifact_text(redact_known_secrets(str(exc))))
        finally:
            self.lookup = None
