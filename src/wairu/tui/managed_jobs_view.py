"""Inspect managed jobs using the same AVUI widgets as the owning chat."""

import asyncio

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    Label,
    ListSelectionMode,
    ListView,
    Stack,
    TextView,
    TextWrap,
)

from wairu.host.job_access import job_state
from wairu.sessions.process_jobs import JobError
from wairu.tui.job_output import open_job_output


class _JobList(ListView):
    def __init__(self, activate):
        super().__init__(WidgetConfig("docker-job-list", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate

    def activate_cursor(self):
        return self.cursor_key is not None and self.activate(self.cursor_key)


class ManagedJobsView(Stack):
    def __init__(self, access, page, close):
        self.access = access
        self.pages = [page]
        self.index = 0
        self.close = close
        self.task = self.output = self.handle = self.selected_artifact = None
        self.router = self.key_handler = None
        self.job_details = ""
        self.heading = Label("Docker jobs")
        self.list = _JobList(self._activate)
        self.details = TextView(WidgetConfig("docker-job-details", focusable=True, tab_index=2))
        self.details.set_selectable(True)
        self.details.set_wrap(TextWrap.WORD)
        self.hint = Label("")
        self.destination = AgentComposer(
            WidgetConfig("docker-artifact-destination", focusable=True, tab_index=3),
            AgentComposerConfig(persist_history=False),
        )
        self.destination.set_submission_handler(self._save)
        self.panel = Stack(self.heading, self.details, self.list, self.hint, self.destination)
        super().__init__(self.panel, id="docker-job-browser")
        self.set_tracks([Length.fill()])
        self.rows = {}
        self._browse()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.router = self.key_handler = None
        if self.task is not None and not self.task.done():
            self.task.cancel()
        super().on_unmount()

    async def shutdown(self):
        if self.output is not None:
            await self.output.shutdown()
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def _key(self, context):
        if self.output is not None or context.event.payload.get("key") != "Esc":
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if self.task is not None and not self.task.done():
            return
        if self.selected_artifact is not None:
            self._destination(None)
            self.hint.set_text("Enter opens · Esc returns to Docker jobs")
        elif self.handle is not None:
            self._browse()
        else:
            asyncio.get_running_loop().call_soon(self.close)

    def _focus_list(self):
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.list, "docker-jobs")

    def _destination(self, artifact):
        self.selected_artifact = artifact
        self.destination.set_visibility(Visibility.HIDDEN if artifact is None else Visibility.VISIBLE)
        self.panel.set_tracks([Length.cells(1), Length.cells(7 if self.handle else 0), Length.fill(),
                               Length.cells(1), Length.cells(3 if artifact else 0)])
        if artifact is None:
            self.details.set_text(self.job_details)
            self._focus_list()
        else:
            self.destination.set_text("")
            self.details.set_text(f"{self.job_details}\nArtifact SHA-256 · {artifact.sha256}")
            self.hint.set_text(f"Save {artifact.path} to a new local path · Enter saves · Esc cancels")
            self.tree.focus_manager.request_focus(self.destination, "docker-artifact-destination")

    def _set_rows(self, entries):
        self.rows = {index: (action, value) for index, (_, action, value) in enumerate(entries)}
        self.list.model.replace_all([{"id": index, "label": label} for index, (label, _, _) in enumerate(entries)])
        self.list.move_cursor_edge(False)

    def _browse(self):
        self.handle = None
        self._destination(None)
        page = self.pages[self.index]
        self.heading.set_text(f"Docker jobs · page {self.index + 1}")
        self.details.set_visibility(Visibility.HIDDEN)
        entries = [(f"{row.backend_state} · {row.handle.operation_key}", "inspect", row.handle) for row in page.operations]
        if page.next_before is not None:
            entries.append(("Older jobs", "older", page.next_before))
        if self.index:
            entries.append(("Newer jobs", "newer", None))
        entries.append(("Refresh jobs", "refresh", None))
        self._set_rows(entries)
        self.hint.set_text("Enter opens · Esc returns to chat" if page.operations else "No Docker jobs in this conversation · Esc returns to chat")

    def _start(self, action, *args):
        if self.task is not None and not self.task.done():
            return False
        self.task = asyncio.create_task(self._run(action, *args))
        return True

    async def _run(self, action, *args):
        try:
            await action(*args)
        except (JobError, OSError, ValueError) as exc:
            self.hint.set_text(str(exc))

    def _activate(self, key):
        action, value = self.rows[key]
        if self.task is not None and not self.task.done():
            return False
        if action == "artifact":
            if value.state == "ready":
                self._destination(value)
            else:
                self.hint.set_text(f"{value.path} · {value.state.replace('_', ' ')}")
            return True
        if action == "newer" or (action == "older" and self.index + 1 < len(self.pages)):
            self.index += -1 if action == "newer" else 1
            self._browse()
            return True
        if action in {"older", "refresh"}:
            return self._start(self._load_page, value)
        if action == "inspect":
            return self._start(self._inspect, value)
        if action == "stop":
            return self._start(self._stop)
        return self._start(self._follow, value)

    async def _load_page(self, before):
        page = await self.access.list(before)
        if before is None:
            self.pages, self.index = [page], 0
        else:
            self.pages.append(page)
            self.index += 1
        self._browse()

    async def _inspect(self, handle):
        status, artifacts, environment = await self.access.inspect(handle)
        self.handle = handle
        self.heading.set_text(f"Docker job · {job_state({'state': status.state, 'returncode': status.returncode})}")
        lines = [handle.operation_key, f"Generation · {handle.generation}", f"Image · {environment.image_id}"]
        if ssh := getattr(environment, "ssh", None):
            lines.append(f"SSH · {ssh.user}@{ssh.host} port {ssh.port}")
        if status.workspace is not None:
            lines.extend((f"Git · {status.workspace.revision or 'archive'}", f"Archive SHA-256 · {status.workspace.sha256}"))
        if status.detail:
            lines.append(status.detail)
        self.job_details = "\n".join(lines)
        self._destination(None)
        self.details.scroll_to_line(0)
        self.details.set_visibility(Visibility.VISIBLE)
        actions = [("Follow stdout", "follow", "stdout"), ("Follow stderr", "follow", "stderr")]
        for receipt in artifacts:
            label = f"{receipt.byte_count:,} bytes · save" if receipt.state == "ready" else receipt.state.replace("_", " ")
            actions.append((f"{receipt.path} · {label}", "artifact", receipt))
        actions.append(("Refresh job", "inspect", handle))
        if status.state == "running":
            actions.append(("Stop this Docker job", "stop", None))
        self._set_rows(actions)
        self.hint.set_text("Enter opens · Esc returns to Docker jobs")

    async def _stop(self):
        result = await self.access.stop(self.handle)
        await self._inspect(self.handle)
        self.hint.set_text(f"Docker stop · {result}")

    async def _follow(self, stream):
        view = await open_job_output(self.access, [self.handle, stream], lambda: self._start(self._close_output))
        self.tree.mount(self, view)
        self.output = view
        self.set_tracks([Length.cells(0), Length.fill()])
        self.tree.focus_manager.request_focus(view.body, "docker-output")
        self.panel.set_visibility(Visibility.HIDDEN)

    async def _close_output(self):
        output = self.output
        await output.shutdown()
        self.panel.set_visibility(Visibility.VISIBLE)
        self._focus_list()
        self.tree.unmount(output.identifier)
        self.output = None
        self.set_tracks([Length.fill()])

    def _save(self, draft, done):
        if not draft.strip() or "\n" in draft:
            message = "Enter one local destination path"
            self.hint.set_text(message)
            done(False, message)
        elif not self._start(self._export, draft, done):
            done(False, "Export in progress")

    async def _export(self, path, done):
        try:
            destination = await self.access.export(self.handle, self.selected_artifact, path)
        except (OSError, ValueError) as exc:
            self.hint.set_text(str(exc))
            done(False, str(exc))
            return
        done(True, "")
        self._destination(None)
        self.hint.set_text(f"Saved {destination}")
