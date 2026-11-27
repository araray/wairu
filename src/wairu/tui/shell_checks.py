"""Browse recorded shell checks and their receipt-bound output."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.artifact_access import visible_artifact_text
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.tui.trace_browser import TraceEntryList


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
