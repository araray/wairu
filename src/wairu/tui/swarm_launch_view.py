"""Compose exact background reviewer assignments in the owner terminal."""

import asyncio
import re
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, Stack

from wairu.host.job_access import plain_output


def _assignments(draft):
    text = draft.replace("\r\n", "\n")
    return tuple(task for part in re.split(r"\n[ \t]*\n", text) if (task := part.strip()))


class SwarmLaunchView(Stack):
    def __init__(self, launch, close):
        self.launch, self.close = launch, close
        self.task = None
        self._router = self._keys = self._observer = None
        self.editor = AgentComposer(
            WidgetConfig("review-assignments", focusable=True, tab_index=1),
            AgentComposerConfig(persist_history=False),
        )
        self.editor.set_submission_handler(self._submit)
        self.count = Label("0 assignments")
        self.status = Label("Ctrl+J newline · Enter launches · Esc cancels")
        routes = launch.flags.model or [launch.default_route or "Choose one with /model"]
        selection = f"Worker preset {launch.flags.preset}" if launch.flags.preset else "Models · " + ", ".join(routes)
        if launch.flags.role:
            selection += f" · Role {launch.flags.role}"
        budget = f"Workspace budget {launch.budget}" if launch.budget else "No workspace budget selected"
        super().__init__(
            Label("Launch review swarm"), Label(plain_output(selection)), Label(plain_output(budget)),
            Label("Separate at least two distinct reviewer assignments with a blank line."),
            self.count, self.editor, self.status, id="swarm-launch",
        )
        self.set_tracks([*([Length.cells(1)] * 5), Length.fill(), Length.cells(1)])

    def on_mount(self):
        super().on_mount()
        self._router = self.tree.router
        self._keys = self._router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self._observer = self.editor.buffer.add_observer(self._changed)

    def on_unmount(self):
        if self._keys is not None:
            self._router.remove_handler(self._keys)
            self._keys = self._router = None
        if self._observer is not None:
            self.editor.buffer.remove_observer(self._observer)
            self._observer = None
        super().on_unmount()

    def _changed(self, _change):
        count = len(_assignments(self.editor.value))
        self.count.set_text(f"{count} {'assignment' if count == 1 else 'assignments'}")

    def _key(self, context):
        if context.event.payload.get("key") not in ("Esc", "Escape"):
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if self.task is not None:
            self.status.set_text("Queueing review swarm…")
        else:
            asyncio.get_running_loop().call_soon(self.close, self)

    def _reject(self, done, message):
        self.status.set_text(message)
        done(False, message)

    def _submit(self, draft, done):
        tasks = _assignments(draft)
        if self.task is not None:
            self._reject(done, "Queueing review swarm…")
        elif self.editor.paste_region and self.editor.paste_region.transport_truncated:
            self._reject(done, "The terminal truncated the paste. Use a smaller draft or --manifest.")
        elif len(tasks) < 2:
            self._reject(done, "Enter at least two assignments separated by a blank line.")
        else:
            self.status.set_text("Queueing review swarm…")
            self.task = asyncio.create_task(self._queue(tasks, done))

    async def _queue(self, tasks, done):
        try:
            report = await asyncio.to_thread(self.launch.queue, tasks)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._reject(done, plain_output(str(exc)))
        else:
            done(True, "")
            self.close(self, report)
        finally:
            self.task = None

    async def shutdown(self):
        if self.task is not None:
            await self.task
