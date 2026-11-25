"""Compose exact background reviewer assignments in the owner terminal."""

import asyncio
import re
import sqlite3
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, Stack

from wairu.host.job_access import plain_output
from wairu.tui.trace_browser import TraceEntryList


def _assignments(draft):
    text = draft.replace("\r\n", "\n")
    return tuple(task for part in re.split(r"\n[ \t]*\n", text) if (task := part.strip()))


class SwarmLaunchView(Stack):
    def __init__(self, launch, close):
        self.launch, self.close = launch, close
        self.task = None
        self.model_picker = self._picker_cleanup = None
        self.worker_tasks = ()
        self.role_target = None
        self.role_choices = []
        self.model_overrides = {}
        self.role_overrides = {}
        self._router = self._keys = self._observer = None
        self.editor = AgentComposer(
            WidgetConfig("review-assignments", focusable=True, tab_index=1),
            AgentComposerConfig(persist_history=False),
        )
        self.editor.set_submission_handler(self._submit)
        self.count = Label("0 assignments")
        self.status = Label(self._editor_hint())
        routes = launch.flags.model or [launch.default_route or "Choose with F2"]
        selection = f"Worker preset {launch.flags.preset}" if launch.flags.preset else "Models · " + ", ".join(routes)
        if launch.flags.role:
            selection += f" · Role {launch.flags.role}"
        budget = f"Workspace budget {launch.budget}" if launch.budget else "No workspace budget selected"
        self.compose = Stack(
            Label("Launch review swarm"), Label(plain_output(selection)), Label(plain_output(budget)),
            Label("Separate at least two distinct reviewer assignments with a blank line."),
            self.count, self.editor, self.status, id="review-composer",
        )
        self.compose.set_tracks([*([Length.cells(1)] * 5), Length.fill(), Length.cells(1)])
        self.roster_title = Label("")
        self.roster_hint = Label("")
        self.roster = TraceEntryList(self._choose_worker, identifier="review-workers")
        self.options = Stack(self.roster_title, self.roster, self.roster_hint, id="review-worker-options")
        self.options.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.options.set_visibility(Visibility.HIDDEN)
        super().__init__(self.compose, self.options, id="swarm-launch")
        self.set_tracks([Length.fill(), Length.cells(0)])

    def _editor_hint(self):
        workers = " · F2 worker models & roles" if not self.launch.flags.preset else ""
        return f"Ctrl+J newline · Enter launches{workers} · Esc cancels"

    def _show_page(self, page, focus):
        children = [self.compose, self.options]
        if self.model_picker is not None:
            children.append(self.model_picker.root)
        for child in children:
            child.set_visibility(Visibility.VISIBLE if child is page else Visibility.HIDDEN)
        self.set_tracks([Length.fill() if child is page else Length.cells(0) for child in children])
        self.tree.focus_manager.request_focus(focus, "swarm-launch")

    def _open_workers(self):
        from wairu.plugins.swarm import MAX_MEMBERS

        tasks = _assignments(self.editor.value)
        if not 2 <= len(tasks) <= MAX_MEMBERS or len(tasks) != len(set(tasks)):
            self.status.set_text(f"Enter 2 to {MAX_MEMBERS} distinct assignments before choosing workers.")
            return
        try:
            self.launch.models_for(len(tasks))
        except ValueError as exc:
            self.status.set_text(str(exc))
        else:
            self.worker_tasks = tasks
            self._show_workers()

    def _selected_models(self, tasks):
        defaults = self.launch.models_for(len(tasks))
        return [self.model_overrides.get(task, default) for task, default in zip(tasks, defaults, strict=True)]

    def _show_workers(self, selected=0):
        self.role_target = None
        self.roster_title.set_text("Review swarm workers")
        self.roster_hint.set_text("Enter model · F3 role · Delete resets selection · Esc assignments")
        routes = self._selected_models(self.worker_tasks)
        rows = []
        for index, (task, route) in enumerate(zip(self.worker_tasks, routes, strict=True)):
            role = self.role_overrides.get(task, self.launch.flags.role)
            summary = " ".join(task.split())[:90]
            label = f"{index + 1} · {route or 'Choose model'} · {role.split('@', 1)[0] if role else 'No role'} · {summary}"
            rows.append({"id": index, "label": plain_output(label)})
        self.roster.clear_filter()
        self.roster.model.replace_all(rows)
        self.roster.move_cursor_edge(False)
        if selected:
            self.roster.move_cursor(selected)
        self._show_page(self.options, self.roster)

    def _choose_worker(self, index):
        if self.role_target is not None:
            self._set_role(index)
        elif self._picker_cleanup is None or self._picker_cleanup.done():
            self._open_model_picker(index)

    def _open_model_picker(self, index):
        from wairu.tui.route_picker import RoutePicker

        picker = RoutePicker(self.launch.session, partial(self._close_model_picker, index), assignment=True)
        self.tree.mount(self, picker.root)
        self.model_picker = picker
        self._show_page(picker.root, picker.list)

    def _close_model_picker(self, index, route=None):
        picker, self.model_picker = self.model_picker, None
        if picker is None or self.tree is None:
            return
        self.tree.unmount(picker.root.identifier)
        self._picker_cleanup = asyncio.create_task(picker.shutdown())
        if route is not None:
            self.model_overrides[self.worker_tasks[index]] = f"{route.provider}:{route.model}"
        self._show_workers(index)

    def _open_roles(self, index):
        from wairu.sessions.swarm_roles import worker_catalog

        runtime = getattr(self.launch.session, "_grimoire_runtime", None)
        try:
            roles = worker_catalog(runtime)
        except ValueError as exc:
            self.roster_hint.set_text(plain_output(str(exc)))
            return
        self.role_target = index
        self.role_choices = [("Use launch role", None), ("No role", None)]
        self.role_choices.extend((role["id"], role["id"]) for role in roles)
        self.roster_title.set_text(f"Choose role for worker {index + 1}")
        self.roster_hint.set_text("Enter selects role · Esc worker list")
        self.roster.clear_filter()
        self.roster.model.replace_all([
            {"id": row, "label": plain_output(label)} for row, (label, _) in enumerate(self.role_choices)
        ])
        self.roster.move_cursor_edge(False)

    def _set_role(self, index):
        from wairu.sessions.swarm_roles import bind_worker

        worker = self.role_target
        task = self.worker_tasks[worker]
        _, role = self.role_choices[index]
        if index == 0:
            self.role_overrides.pop(task, None)
        elif role is None:
            self.role_overrides[task] = None
        else:
            try:
                bound = bind_worker(getattr(self.launch.session, "_grimoire_runtime", None), role)
            except ValueError as exc:
                self.roster_hint.set_text(plain_output(str(exc)))
                return
            self.role_overrides[task] = f"{bound.descriptor.id}@{bound.sha256}"
        self._show_workers(worker)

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
        tasks = _assignments(self.editor.value)
        count = len(tasks)
        selected = sum(task in self.model_overrides or task in self.role_overrides for task in tasks)
        choices = f" · {selected} with worker choices" if selected else ""
        self.count.set_text(f"{count} {'assignment' if count == 1 else 'assignments'}{choices}")

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in ("Esc", "Escape"):
            if self.model_picker is not None:
                action = partial(self.model_picker.close, None)
            elif self.role_target is not None:
                action = partial(self._show_workers, self.role_target)
            elif self.worker_tasks:
                action = self._return_to_editor
            elif self.task is not None:
                action = partial(self.status.set_text, "Queueing review swarm…")
            else:
                action = partial(self.close, self)
        elif key == "F2" and not self.launch.flags.preset and not self.worker_tasks and self.task is None:
            action = self._open_workers
        elif (self.worker_tasks and self.model_picker is None and self.role_target is None
              and isinstance(index := self.roster.cursor_key, int)):
            if key == "F3":
                action = partial(self._open_roles, index)
            elif key == "Delete":
                action = partial(self._reset_worker, index)
            else:
                return
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        asyncio.get_running_loop().call_soon(action)

    def _reset_worker(self, index):
        task = self.worker_tasks[index]
        self.model_overrides.pop(task, None)
        self.role_overrides.pop(task, None)
        self._show_workers(index)

    def _return_to_editor(self):
        self.worker_tasks = ()
        self._changed(None)
        self.status.set_text(self._editor_hint())
        self._show_page(self.compose, self.editor)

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
            options = {}
            if any(task in self.model_overrides for task in tasks):
                models = self._selected_models(tasks)
                if not all(models):
                    raise ValueError("Choose a model for each worker with F2.")
                options["member_models"] = models
            if any(task in self.role_overrides for task in tasks):
                options["member_roles"] = [self.role_overrides.get(task, self.launch.flags.role) for task in tasks]
            report = await asyncio.to_thread(self.launch.queue, tasks, **options)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._reject(done, plain_output(str(exc)))
        else:
            done(True, "")
            self.close(self, report)
        finally:
            self.task = None

    async def shutdown(self):
        if self.model_picker is not None:
            await self.model_picker.shutdown()
        if self._picker_cleanup is not None:
            await self._picker_cleanup
        if self.task is not None:
            await self.task
