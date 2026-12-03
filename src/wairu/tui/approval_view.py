"""Inspect one pending tool proposal in the terminal."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output


class ApprovalView(Stack):
    def __init__(self, title, details, close, *, decide=None, remember=None):
        self.details = TextView(WidgetConfig("approval-details", focusable=True))
        self.details.set_text(plain_output(details))
        self.details.set_wrap(TextWrap.CHAR)
        self.details.set_selectable(True)
        keys = "Alt+A allow · Alt+D deny" if decide else "Read-only"
        hint = ("Alt+A allow · Alt+M allow + remember (1h) · Alt+D deny · Esc returns"
                if remember else f"{keys} · Page Up/Down scroll · Esc returns")
        self.hint = Label(hint)
        super().__init__(Label(plain_output(title)), self.details, self.hint, id="approval-review")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.close = close
        self.decide = decide
        self.remember = remember
        self.task = None
        self._router = None
        self._handler = None

    def on_mount(self):
        super().on_mount()
        self._router = self.tree.router
        self._handler = self._router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self._handler is not None:
            self._router.remove_handler(self._handler)
            self._handler = None
        self._router = None
        super().on_unmount()

    def back(self):
        if self.task is None:
            self.close(self)

    def _key(self, context):
        payload = context.event.payload
        key = payload.get("key", "")
        decision = ((key in ("Alt+A", "Alt+D") and self.decide is not None)
                    or (key == "Alt+M" and self.remember is not None))
        if key not in ("Esc", "Escape") and not decision:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if self.task is not None or payload.get("repeat"):
            return
        if decision:
            self.hint.set_text("Recording decision…")
            action = self.remember if key == "Alt+M" else lambda: self.decide(key == "Alt+A")
            self.task = asyncio.create_task(self._apply(action))
        else:
            asyncio.get_running_loop().call_soon(self.back)

    async def _apply(self, action):
        try:
            await action()
        except (OSError, ValueError) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.close(self)
        finally:
            self.task = None
