"""Live response dialog shared by the owner and companion swarm rosters."""

import asyncio
import sqlite3

from avui.widget import WidgetConfig
from avui.widgets import Dialog, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.swarm_live import TERMINAL_LIVE_STATES

_LABELS = {
    "waiting": "Waiting for the next streamed response…",
    "buffered": "This worker uses buffered responses. Open its result when it finishes.",
    "generation_changed": "The worker moved to another generation. Reopen the live view to follow it.",
    "interrupted": "The coordinator is no longer running. Inspect the worker’s recovery state.",
    "ended": "Worker preview ended. The roster shows the saved state.",
}


class WorkerLiveDialog(Dialog):
    def __init__(self, read):
        super().__init__(WidgetConfig("swarm-live"))
        self.read = read
        self.task = None
        self.set_auto_open(False)
        self.set_dismiss_policy("dismiss")
        self.set_actions([{"label": "Back", "role": "default"}])
        self.set_close_callback(self.stop)
        self.preview = TextView(WidgetConfig("swarm-live-text", focusable=True))
        self.preview.set_wrap(TextWrap.WORD)
        self.preview.set_selectable(True)
        self.set_body_widget(self.preview)

    def show_worker(self, batch, member, generation):
        if self.is_open:
            return True
        title = f"Worker {member} · live response"
        self.set_title(title)
        self.set_body("Live response and tool progress. Use the arrow keys to scroll.")
        self.preview.set_text(_LABELS["waiting"])
        if not self.open():
            return False
        if self.preview.tree is not None:
            self.preview.tree.focus_manager.request_focus(self.preview, "swarm-live")
        self.task = asyncio.create_task(self._follow(batch, member, generation))
        return True

    def stop(self, *_):
        if self.task is not None:
            self.task.cancel()
            self.task = None

    def on_unmount(self):
        self.stop()
        super().on_unmount()

    async def _follow(self, batch, member, generation):
        previous = None
        while True:
            try:
                report = await self.read(batch, member, generation)
                state = report["state"]
                if (report.get("batch_id") != batch or report.get("member") != member or
                        (state != "generation_changed" and report.get("generation") != generation)):
                    raise ValueError("Live response identity changed")
                if state == "streaming":
                    text = plain_output(report["text"]).rstrip("\r\n") or _LABELS["waiting"]
                    if report["offset"]:
                        text = "Earlier live text omitted\n\n" + text
                else:
                    text = _LABELS[state]
                    activity = report.get("activity") if state == "waiting" else None
                    if activity and activity["phase"] == "tools":
                        text = (f"{activity['settled']}/{activity['calls']} tool calls settled"
                                f" · {activity['started']} started")
                    elif activity and activity["phase"] == "model_request":
                        text = "Model request admitted · waiting for visible response…"
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                state, text = "unavailable", "Live preview unavailable. Retrying while this view is open."
            if text != previous:
                self.preview.set_text(text)
                if state == "streaming":
                    self.preview.scroll_to_line(text.count("\n"))
                previous = text
            if state in TERMINAL_LIVE_STATES:
                return
            await asyncio.sleep(0.5)
