"""Compose exact background reviewer assignments in the owner terminal."""

import asyncio
import re
import sqlite3
from functools import partial
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.exceptions import ConfigurationError
from wairu.host.job_access import plain_output
from wairu.repl.startup_route import StartupRoute
from wairu.repl.swarm_launch import ReviewedCheck
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.swarm_assignments import display_assignment_text
from wairu.sessions.swarm_submissions import check_inline_template, comparison_routes, required_edit_path_options
from wairu.tui.trace_browser import TraceEntryList


def _assignments(draft):
    text = draft.replace("\r\n", "\n")
    return tuple(task for part in re.split(r"\n[ \t]*\n", text) if (task := part.strip()))


def _check_outcome(evidence):
    if evidence.get("state") == "timed_out":
        seconds = evidence.get("timeout_seconds")
        return f"timed out after {seconds}s" if seconds is not None else "timed out"
    if evidence.get("state") == "inconsistent":
        return "test output conflicts with exit 0"
    return f"exit {evidence['exit_code']}"


class SwarmLaunchView(Stack):
    def __init__(self, launch, close):
        self.launch, self.close = launch, close
        self.task = None
        self.model_picker = self._picker_cleanup = None
        self.patch_preview = None
        self.worker_tasks = ()
        self.choice_worker = None
        self.choice_values = []
        self.preset_choices = None
        self.budget_choices = None
        self.index_choices = None
        self.saved_reviewers = None
        self.saved_rows = []
        self.saved_index = None
        self.saved_cursors = (None,)
        self.saved_more = None
        self.saved_selected_reviewers = {}
        self.failed_checks = ()
        self.failed_check_index = None
        self.selected_failure = None
        self.recheck_after_edit = False
        self.model_overrides = {}
        self.saved_model_routes: dict[str | None, StartupRoute] = {}
        self.role_overrides = {}
        self.profile_overrides = {}
        self.worktree_overrides = {}
        self.route_reviews: dict[str | None, CodingPool | dict[str, str]] = {}
        self.assignment_divider = None
        self.choosing_worktree = False
        self.creating_worktree = False
        self._router = self._keys = self._observer = None
        self.editor = AgentComposer(
            WidgetConfig("review-assignments", focusable=True, tab_index=1),
            AgentComposerConfig(persist_history=False),
        )
        self.editor.set_submission_handler(self._submit)
        changes = self.launch.change_assignments
        reused = self.launch.reused
        if changes:
            self.editor.set_text("\n\n".join(changes))
        elif launch.flags.template is not None and launch.flags.item:
            self._seed_items(launch.flags.item, "=== next item ===")
        elif reused is not None:
            self._seed_items(reused.prompts, "=== next assignment ===")
            if not launch.reviewed_preset:
                if not launch.flags.model:
                    self.model_overrides.update((task, route) for task, route in zip(reused.prompts, reused.routes, strict=True)
                                                if route is not None)
                    self.route_reviews.update(
                        (task, bindings) for task, bindings in zip(reused.prompts, reused.destinations, strict=True) if bindings
                    )
                if launch.flags.role is None:
                    self.role_overrides.update((task, role) for task, role in zip(reused.prompts, reused.roles, strict=True)
                                               if role is not None)
        self.count = Label("")
        self._changed(None)
        self.status = Label(self._editor_hint())
        self.selection = Label(self._selection_text())
        self.index_label = Label("")
        self.budget_label, self.guidance = Label(""), Label("")
        self._update_sources()
        self.compose = Stack(
            Label("Launch review swarm"), self.selection, self.budget_label, self.index_label, self.guidance,
            self.count, self.editor, self.status, id="review-composer",
        )
        self.compose.set_tracks([*([Length.cells(1)] * 6), Length.fill(), Length.cells(1)])
        self.roster_title = Label("")
        self.roster_hint = Label("")
        self.roster = TraceEntryList(self._choose_worker, identifier="review-workers")
        self.options = Stack(self.roster_title, self.roster, self.roster_hint, id="review-worker-options")
        self.options.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.options.set_visibility(Visibility.HIDDEN)
        self.follow_editor = AgentComposer(
            WidgetConfig("review-follow-up", focusable=True, tab_index=1),
            AgentComposerConfig(persist_history=False),
        )
        self.follow_editor.set_submission_handler(self._submit_follow)
        self.follow_source, self.follow_status = Label(""), Label("")
        self.follow_check_policy = Label("")
        self.follow_summary = TextView(WidgetConfig("review-prior-finding", focusable=True, tab_index=2))
        self.follow_summary.set_wrap(TextWrap.WORD)
        self.follow_summary.set_selectable(True)
        self.follow_panel = Stack(
            self.follow_source, self.follow_summary, self.follow_check_policy, self.follow_editor, self.follow_status,
            id="review-follow-editor",
        )
        self.follow_panel.set_tracks([Length.cells(1), Length.cells(6), Length.cells(0), Length.fill(), Length.cells(1)])
        self.follow_panel.set_visibility(Visibility.HIDDEN)
        self.worktree_editor = AgentComposer(
            WidgetConfig("review-worktree-input", focusable=True, tab_index=1),
            AgentComposerConfig(persist_history=False),
        )
        self.worktree_editor.set_submission_handler(self._submit_worktree)
        self.worktree_title, self.worktree_status = Label(""), Label("")
        self.worktree_panel = Stack(
            self.worktree_title,
            Label("DIRECTORY OWNED_PATH [OWNED_PATH ...] [--target BRANCH]"),
            Label("Example: ../writer src/parser.py · target defaults to the current branch"),
            self.worktree_editor, self.worktree_status, id="review-worktree-create",
        )
        self.worktree_panel.set_tracks([Length.cells(1), Length.cells(1), Length.cells(1), Length.fill(), Length.cells(1)])
        self.worktree_panel.set_visibility(Visibility.HIDDEN)
        super().__init__(self.compose, self.options, self.follow_panel, self.worktree_panel, id="swarm-launch")
        self.set_tracks([Length.fill(), *([Length.cells(0)] * 3)])

    def _seed_items(self, items, divider):
        lines = {line for item in items for line in item.splitlines()}
        while divider in lines:
            divider += "="
        self.assignment_divider = f"\n{divider}\n"
        text = self.assignment_divider.join(items)
        self.editor.set_text(text)
        if self.editor.value != text:
            raise ValueError("The assignments exceed the terminal draft limits. Use a manifest.")

    def _editor_hint(self):
        budget = "" if self.launch.continued or self.launch.flags.stream else " · F7 budget"
        if self.launch.flags.compare_models:
            return f"Enter launches · F3 add model · F2 review models{budget} · Esc cancels"
        workers = "F2 profiles · F5 reload" if self.launch.reviewed_preset else "F2 workers · F3 shared route"
        saved = " · F4 saved" if self._can_choose_saved_reviewers() else ""
        presets = "" if self.launch.flags.require_edit_path else " · F6 presets"
        return f"Enter launches · {workers}{saved}{presets}{budget} · Esc cancels"

    def _can_choose_saved_reviewers(self):
        flags = self.launch.flags
        return not (self.launch.change_assignments or self.launch.reused is not None or flags.compare_models
                    or flags.stream or flags.required_ranges or flags.require_edit_path)

    def _can_toggle_streaming(self):
        return self.launch.flags.stream or not (
            self.launch.budget or self.launch.continued or self.launch.flags.worktree or self.worktree_overrides
            or self.launch.flags.require_edit_path
        )

    def _toggle_streaming(self):
        self.launch.flags.stream = not self.launch.flags.stream
        self._update_sources()
        self.status.set_text(self._editor_hint())

    def _update_sources(self):
        budget = self.launch.budget
        transport = ""
        if self._can_toggle_streaming():
            transport = (" · Native streaming · F9 buffers" if self.launch.flags.stream
                         else " · Buffered replies · F9 streams")
        label = f"Workspace budget {budget}" if budget else "No workspace budget selected"
        self.budget_label.set_text(plain_output(label + transport))
        count = len(self.launch.continued)
        if count:
            index = self.launch.inherited_code_index
            label = f"Index {index} · inherited" if index else "Saved reviewers have no index grant"
        else:
            index = self.launch.flags.code_index
            label = f"Index {index} · F11 changes" if index else "F11 chooses a keyword index"
        self.index_label.set_text(plain_output(label))
        if self.launch.change_assignments:
            if self.launch.flags.together:
                self.guidance.set_text("Captured complete Git change · F2 then F8 to inspect the patch")
                return
            retain = "Keep one file" if self.launch.flags.compare_models else "Remove rows to skip files"
            self.guidance.set_text(f"Captured Git changes · {retain} · F2 then F8 to inspect a patch")
            return
        if self.launch.flags.compare_models:
            self.guidance.set_text("One assignment for all selected models · Ctrl+J for newlines")
            return
        if self.launch.flags.template is not None:
            separator = self.assignment_divider.strip() if self.assignment_divider else "a blank line"
            self.guidance.set_text(f"Worker template · Separate items with {separator} · F2 then F8 previews")
            return
        if self.assignment_divider is not None:
            source = self.launch.reused.batch[:8]
            self.guidance.set_text(f"From swarm {source} · Separate assignments with {self.assignment_divider.strip()}")
            return
        checked = f" · {len(self.launch.reviewed_checks)} with checks" if self.launch.reviewed_checks else ""
        self.guidance.set_text(f"Continuing {count} saved{checked} · original budget · Ctrl+J for newlines." if count else
                               "Separate assignments with a blank line · Ctrl+J for newlines.")

    def _selection_text(self):
        if preset := self.launch.reviewed_preset:
            selection = f"Worker preset {preset['name']} · default {preset['default']} · {preset['sha256'][:12]}"
        elif self.launch.reused is not None and (self.model_overrides or self.role_overrides):
            selection = "Saved worker choices · F2 reviews routes and roles"
        else:
            default = "Add with F3" if self.launch.flags.compare_models else self.launch.default_route or "Choose with F2"
            routes = self.launch.flags.model or [default]
            selection = "Models · " + ", ".join(routes)
            if self.launch.flags.role:
                selection += f" · Role {self.launch.flags.role}"
        return plain_output(selection)

    def _draft_assignments(self, draft):
        if self.assignment_divider is not None:
            return tuple(task for task in draft.split(self.assignment_divider) if task.strip())
        if self.launch.flags.compare_models and not self.launch.change_assignments:
            return (text,) if (text := draft.replace("\r\n", "\n").strip()) else ()
        return _assignments(draft)

    def _show_page(self, page, focus):
        children = [self.compose, self.options, self.follow_panel, self.worktree_panel]
        if self.model_picker is not None:
            children.append(self.model_picker.root)
        if self.patch_preview is not None:
            children.append(self.patch_preview)
        for child in children:
            child.set_visibility(Visibility.VISIBLE if child is page else Visibility.HIDDEN)
        self.set_tracks([Length.fill() if child is page else Length.cells(0) for child in children])
        self.tree.focus_manager.request_focus(focus, "swarm-launch")

    def _open_workers(self):
        from wairu.plugins.swarm import MAX_MEMBERS, expand_swarm_prompts

        tasks = self._draft_assignments(self.editor.value)
        if self.launch.change_assignments and any(task not in self.launch.change_assignments for task in tasks):
            self.status.set_text("Keep or remove captured Git assignments. Use --review to change their focus.")
            return
        if self.launch.flags.compare_models:
            if len(tasks) != 1 or not self.launch.flags.model:
                self.status.set_text("Enter one assignment and choose models with F3.")
                return
            self.worker_tasks = tasks * len(self.launch.flags.model)
            self._show_workers()
            return
        maximum = MAX_MEMBERS - len(self.launch.continued)
        if not 1 <= len(tasks) <= maximum or len(tasks) != len(set(tasks)):
            self.status.set_text(f"Enter 1 to {maximum} distinct fresh assignments before choosing workers.")
            return
        try:
            if (template := self.launch.flags.template) is not None:
                check_inline_template(template, tasks)
                expand_swarm_prompts("Operator review", template, list(tasks), minimum=1)
            if self.launch.reviewed_preset is None:
                self.launch.models_for(len(tasks))
        except ValueError as exc:
            self.status.set_text(str(exc))
        else:
            self.worker_tasks = tasks
            self._show_workers()

    def _selected_models(self, tasks):
        defaults = self.launch.models_for(len(tasks))
        return [self.model_overrides.get(task, default) for task, default in zip(tasks, defaults, strict=True)]

    def _selected_profiles(self, tasks):
        default = self.launch.reviewed_preset["default"]
        return [self.profile_overrides.get(task, default) for task in tasks]

    @staticmethod
    def _profile_label(profile):
        role = profile["role"]
        return f"{profile['name']} · {profile['route']} · {role.split('@', 1)[0] if role else 'No role'}"

    def _worker_labels(self):
        if self.launch.flags.compare_models:
            return self.launch.flags.model
        if preset := self.launch.reviewed_preset:
            profiles = {worker["name"]: worker for worker in preset["workers"]}
            return [self._profile_label(profiles[name]) for name in self._selected_profiles(self.worker_tasks)]
        labels = []
        for task, route in zip(self.worker_tasks, self._selected_models(self.worker_tasks), strict=True):
            role = self.role_overrides.get(task, self.launch.flags.role)
            if checkout := self.worktree_overrides.get(task):
                detail = f"Writer · {Path(checkout['path']).name}"
                if assigned_role := self.role_overrides.get(task):
                    detail += f" · {assigned_role.partition('@')[0]}"
            else:
                detail = role.split("@", 1)[0] if role else "Read-only"
            labels.append(f"{route or 'Choose model'} · {detail}")
        return labels

    def _show_workers(self, selected=0):
        self.choice_worker = None
        self.choosing_worktree = False
        action = "Enter profile" if self.launch.reviewed_preset else "Enter model · F3 role"
        if self.launch.flags.compare_models:
            action = "Enter replaces model · Delete removes"
        if self.launch.change_assignments:
            action += " · F8 patch"
        elif not (self.launch.reviewed_preset or self.launch.flags.compare_models or self.launch.flags.stream
                  or self.launch.flags.required_ranges):
            action += " · F4 worktree"
        if self.launch.flags.template is not None:
            action += " · F8 expanded assignment"
        elif self.launch.flags.required_ranges and not self.launch.change_assignments:
            action += " · F8 required evidence"
        elif self.launch.flags.require_edit_path:
            action += " · F8 required edits"
        if not self.launch.flags.compare_models:
            action += " · Delete resets selection"
        hint = f"{action} · Esc assignments"
        labels = [f"{index} · {worker} · {' '.join(task.split())[:90]}"
                  for index, (task, worker) in enumerate(zip(self.worker_tasks, self._worker_labels(), strict=True), 1)]
        self._show_options("Review swarm workers", hint, labels, selected)
        self._show_page(self.options, self.roster)

    def _open_assignment_preview(self, index):
        item = self.worker_tasks[index]
        if self.launch.change_assignments:
            prompt = self.launch.change_assignments[item]
            title, identifier = "Captured Git assignment", "swarm-git-patch"
        else:
            from wairu.plugins.swarm import ITEM

            prompt = (self.launch.flags.template or ITEM).replace(ITEM, item)
            title, identifier = "Expanded worker assignment", "swarm-expanded-assignment"
        evidence = []
        if ranges := self.launch.flags.required_ranges:
            committed = "side" in ranges[0]
            evidence.append("Required committed reads" if committed else "Required workspace reads")
            for row in ranges:
                side = f"{row['side']}:" if committed else ""
                evidence.append(f"{side}{row['path']}:{row['start']}-{row['end']}")
        if contract := self.launch.finding_contract:
            evidence.extend(("", "Required findings"))
            evidence.extend(f"{check['id']} · {check['question']}" for check in contract["checks"])
        if options := self.launch.flags.require_edit_path:
            try:
                paths = required_edit_path_options(len(self.worker_tasks), options).get(str(index + 1))
            except ValueError as exc:
                self.roster_hint.set_text(str(exc))
                return
            if paths:
                evidence.extend(("Required file edits", *paths))
        prompt = display_assignment_text("\n".join([*evidence, "", prompt]) if evidence else prompt)
        patch = TextView(WidgetConfig(f"{identifier}-text", focusable=True),
                         TextBuffer(TextBufferConfig(max_lines=prompt.count("\n") + 1, max_line_bytes=len(prompt.encode()))))
        patch.set_wrap(TextWrap.CHAR)
        patch.set_selectable(True)
        patch.set_text(prompt)
        panel = Stack(Label(title), patch, Label("↑↓ Scroll · Esc workers"), id=identifier)
        panel.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self.tree.mount(self, panel)
        self.patch_preview = panel
        self._show_page(panel, patch)

    def _close_patch(self):
        panel, self.patch_preview = self.patch_preview, None
        if panel is not None and self.tree is not None:
            self.tree.unmount(panel.identifier)
            self._show_workers(self.roster.cursor_key or 0)

    def _show_options(self, title, hint, labels, selected=0):
        self.roster_title.set_text(title)
        self.roster_hint.set_text(hint)
        self.roster.clear_filter()
        self.roster.model.replace_all([{"id": index, "label": plain_output(label)}
                                      for index, label in enumerate(labels)])
        self.roster.move_cursor_edge(False)
        if selected:
            self.roster.move_cursor(selected)

    def _choose_worker(self, index):
        if self.task is not None:
            return
        if self.failed_checks:
            self.selected_failure = self.failed_checks[index]
            self.recheck_after_edit = "failure" in self.selected_failure[0]
            self._open_follow_editor(self.failed_check_index)
        elif self.preset_choices is not None:
            self._select_preset(index)
        elif self.budget_choices is not None:
            self.launch.choose_budget(self.budget_choices[index])
            self._return_to_editor()
        elif self.index_choices is not None:
            self.index_choices[index]()
        elif self.saved_reviewers is not None:
            key = self.saved_rows[index]
            if key == "older":
                self._open_saved_reviewers((*self.saved_cursors, self.saved_more))
            elif key == "newer":
                self._open_saved_reviewers(self.saved_cursors[:-1])
            elif check := self.launch.reviewed_checks.get(key):
                self.selected_failure = check.seal, check.evidence
                self.recheck_after_edit = check.recheck
                self._open_follow_editor(index)
            elif (reviewer := self._saved_reviewer(key)) and reviewer.needs_verification:
                self._open_failed_checks(index)
            else:
                self._open_follow_editor(index)
        elif self.choice_worker is not None:
            self._apply_worker_choice(index)
        elif self.launch.reviewed_preset is not None:
            self._open_profiles(index)
        else:
            self._open_model_picker(index)

    def _open_presets(self):
        self.status.set_text("Loading worker presets…")
        self.task = asyncio.create_task(self._read_presets())

    async def _read_presets(self):
        try:
            self.preset_choices = await asyncio.to_thread(self.launch.browse_presets)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            labels = ["Custom worker settings"]
            selected = 0
            current = self.launch.reviewed_preset
            for index, (name, preset, problem) in enumerate(self.preset_choices, 1):
                if current and current["name"] == name:
                    selected = index
                if problem:
                    labels.append(f"{name} · unavailable")
                else:
                    worker = next(row for row in preset["workers"] if row["name"] == preset["default"])
                    labels.append(f"{name} · {len(preset['workers'])} profiles · default {self._profile_label(worker)}")
            self._show_options("Choose a worker preset", "Enter selects · Esc assignments", labels, selected)
            self._show_page(self.options, self.roster)
        finally:
            self.task = None

    def _select_preset(self, index):
        if index == 0:
            preset = None
        else:
            _, preset, problem = self.preset_choices[index - 1]
            if problem:
                self.roster_hint.set_text(plain_output(problem))
                return
        current = self.launch.reviewed_preset
        if preset is None or current is None or current["name"] != preset["name"]:
            self.profile_overrides.clear()
        else:
            names = {worker["name"] for worker in preset["workers"]}
            self.profile_overrides = {task: name for task, name in self.profile_overrides.items() if name in names}
        self.launch.choose_preset(preset)
        self.selection.set_text(self._selection_text())
        self._return_to_editor()

    def _open_saved_reviewers(self, cursors=(None,)):
        hint = self.status if self.saved_reviewers is None else self.roster_hint
        hint.set_text("Loading saved reviewers…")
        self.task = asyncio.create_task(self._read_saved_reviewers(cursors, hint))

    async def _read_saved_reviewers(self, cursors, hint):
        try:
            page = await asyncio.to_thread(self.launch.saved_reviewers, before=cursors[-1])
        except (OSError, ValueError, sqlite3.Error) as exc:
            hint.set_text(plain_output(str(exc)))
        else:
            self.saved_reviewers = {row.pin["agent_id"]: row for row in page["reviewers"]}
            self.saved_cursors, self.saved_more = cursors, page["next_before"]
            self._show_saved_reviewers()
        finally:
            self.task = None

    def _saved_reviewer(self, worker):
        return (self.saved_reviewers or {}).get(worker) or self.saved_selected_reviewers.get(worker)

    def start_follow_up(self, reviewer):
        worker = reviewer.pin["agent_id"]
        self.saved_rows = [worker]
        self.saved_selected_reviewers[worker] = reviewer
        self._open_follow_editor(0)

    def start_verification_follow_up(self, reviewer, choices):
        worker = reviewer.pin["agent_id"]
        self.saved_rows = [worker]
        self.saved_selected_reviewers[worker] = reviewer
        self.failed_checks = choices
        self.failed_check_index = 0
        self._show_failed_checks()

    def _open_failed_checks(self, index):
        worker = self.saved_rows[index]
        reviewer = self._saved_reviewer(worker)
        if reviewer is None or reviewer.writer_result is None:
            self.roster_hint.set_text("Choose a saved writer to review failed checks.")
            return
        self.roster_hint.set_text("Loading failed checks…")
        self.task = asyncio.create_task(self._read_failed_checks(reviewer, index))

    async def _read_failed_checks(self, reviewer, index):
        try:
            self.failed_checks = await asyncio.to_thread(self.launch.failed_checks, reviewer)
            self.failed_check_index = index
            self._show_failed_checks()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.roster_hint.set_text(plain_output(str(exc)))
        finally:
            self.task = None

    def _show_failed_checks(self):
        self.saved_index = None
        self.selected_failure = None
        self.recheck_after_edit = False
        draft = "failure" in self.failed_checks[0][0]
        title = "Failed check for the settled draft" if draft else "Failed checks for the committed writer result"
        back = "result" if self.saved_reviewers is None else "saved workers"
        self._show_options(title, f"Enter previews check · Esc {back}",
                           [f"{data['check']} · {_check_outcome(data)} · receipt {data.get('edit_receipt', data.get('seq'))}"
                            for _, data in self.failed_checks])
        self._show_page(self.options, self.roster)

    def _show_saved_reviewers(self, selected=0, *, worker=None):
        self.saved_index = None
        self.failed_checks = ()
        self.failed_check_index = self.selected_failure = None
        continued = self.launch.continued
        self.saved_rows = list(dict.fromkeys((*continued, *self.saved_reviewers)))
        if worker in self.saved_rows:
            selected = self.saved_rows.index(worker)
        labels = []
        for worker in self.saved_rows:
            reviewer = self._saved_reviewer(worker)
            if reviewer is None:
                labels.append(f"Selected · {worker} · source on another page or unavailable")
                continue
            pin = reviewer.pin
            position = pin["source_id"]
            status = "Selected · " if worker in continued else ""
            if check := self.launch.reviewed_checks.get(worker):
                status += check.evidence["check"] + (" + recheck · " if check.recheck else " · ")
            elif reviewer.needs_verification:
                status += "Failed draft · "
            elif reviewer.writer_result is not None:
                status += "Writer · "
            item = " ".join(reviewer.item.split())[:100]
            labels.append(f"{status}{item} · {reviewer.route} · {position[:8]}/{position.split('/')[-1]} g{pin['generation']}")
        if len(self.saved_cursors) > 1:
            self.saved_rows.append("newer")
            labels.append("Newer reviews")
        if self.saved_more is not None:
            self.saved_rows.append("older")
            labels.append("Older reviews")
        title = f"Saved reviewers · page {len(self.saved_cursors)}" if labels else "No saved reviewers in this conversation"
        index = min(selected, max(0, len(labels) - 1))
        self._show_options(title, "Enter follow-up · F5 failed checks · Delete removes · Esc assignments", labels, index)
        self._show_page(self.options, self.roster)

    def _open_follow_editor(self, index):
        worker = self.saved_rows[index]
        reviewer = self._saved_reviewer(worker)
        if reviewer is None:
            self.roster_hint.set_text("Open the source page to edit · Delete removes this selection")
            return
        self.saved_index = index
        self.follow_panel.set_tracks([
            Length.cells(1), Length.cells(6), Length.cells(int(self.selected_failure is not None)),
            Length.fill(), Length.cells(1),
        ])
        if self.selected_failure is not None:
            _, evidence = self.selected_failure
            head = evidence.get("draft_commit") or evidence["head"]
            self.follow_source.set_text(f"Repair {evidence['check']} · {_check_outcome(evidence)} · {head[:12]}")
            output = [f"{name.upper()}" + (" · tail" if evidence.get(f"{name}_truncated") else "") + f"\n{evidence[name]}"
                      for name in ("stderr", "stdout") if name in evidence]
            self.follow_summary.set_text(plain_output("\n\n".join(output) or "The check produced no diagnostic output."))
            verb = "sends" if self.saved_reviewers is None else "adds"
            back = "checks" if self.failed_checks else "saved workers"
            self.follow_status.set_text(f"Enter {verb} check and instruction · Tab scrolls output · Esc {back}")
            self._update_recheck_label()
        else:
            self.follow_source.set_text(plain_output(f"Follow up · {' '.join(reviewer.item.split())[:90]}"))
            self.follow_summary.set_text(plain_output(reviewer.summary or "No summary was recorded."))
            back = "Esc result" if self.saved_reviewers is None else "Esc reviewers"
            self.follow_status.set_text(f"Enter adds to batch · Tab scrolls finding · {back}")
        self.follow_summary.scroll_to_line(0)
        self.follow_editor.set_text(self.launch.continued.get(worker, ""))
        self._show_page(self.follow_panel, self.follow_editor)

    def _update_recheck_label(self):
        if "failure" in self.selected_failure[0]:
            self.follow_check_policy.set_text("Recheck required · Runs the selected check after edits under your account")
            return
        self.follow_check_policy.set_text(
            "Recheck on · Runs selected check after edits under your account · F4 turns off"
            if self.recheck_after_edit else "Recheck off · F4 enables the selected local check after edits"
        )

    def _submit_follow(self, draft, done):
        if self.task is not None:
            done(False, "Wait for the current draft action.")
            return
        if self.follow_editor.paste_region and self.follow_editor.paste_region.transport_truncated:
            done(False, "The terminal truncated the follow-up. Use a smaller draft.")
            return
        worker = self.saved_rows[self.saved_index]
        reviewer = self._saved_reviewer(worker)
        self.task = asyncio.create_task(self._save_follow(reviewer, draft.strip(), done))

    async def _save_follow(self, reviewer, instruction, done):
        receipt = None
        try:
            if self.selected_failure is not None and self.saved_reviewers is None:
                receipt = await asyncio.to_thread(self.launch.submit_verified_follow_up, reviewer,
                                                  self.selected_failure[0], instruction, recheck=self.recheck_after_edit)
            else:
                check = ReviewedCheck(*self.selected_failure, self.recheck_after_edit) if self.selected_failure else None
                await asyncio.to_thread(self.launch.select_reviewer, reviewer, instruction, check=check)
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = plain_output(str(exc))
            self.follow_status.set_text(message)
            done(False, message)
        else:
            if receipt is not None:
                done(True, "")
                self.close(self, receipt)
                return
            self.saved_selected_reviewers[reviewer.pin["agent_id"]] = reviewer
            done(True, "")
            self._update_sources()
            if self.saved_reviewers is None:
                self._return_to_editor()
            else:
                self._show_saved_reviewers(worker=reviewer.pin["agent_id"])
        finally:
            self.task = None

    def _remove_follow(self, index):
        worker = self.saved_rows[index]
        if worker in self.launch.continued:
            self.launch.remove_reviewer(worker)
            self.saved_selected_reviewers.pop(worker, None)
            self._update_sources()
            self._show_saved_reviewers(index)

    def _open_budgets(self):
        self.status.set_text("Loading workspace budgets…")
        self.task = asyncio.create_task(self._read_budgets())

    async def _read_budgets(self):
        from wairu.sessions.spending import format_budget_choice

        try:
            budgets = await asyncio.to_thread(self.launch.available_budgets)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            self.budget_choices = [None, *(row["budget_id"] for row in budgets)]
            inherited = self.launch.inherited_budget or "no budget"
            labels = [f"Use conversation default · {inherited}", *(format_budget_choice(row) for row in budgets)]
            current = self.launch.flags.budget
            selected = self.budget_choices.index(current) if current in self.budget_choices else 0
            hint = "Enter selects · Esc assignments" if budgets else "Create a budget with wairu budget create · Esc assignments"
            self._show_options("Choose a workspace budget", hint, labels, selected)
            self._show_page(self.options, self.roster)
        finally:
            self.task = None

    def _open_indexes(self, before=None):
        self.status.set_text("Loading retained keyword indexes…")
        self.task = asyncio.create_task(self._read_indexes(before))

    async def _read_indexes(self, before):
        rows, older = [], None
        hint = "Enter pins the generation · Esc assignments"
        try:
            page = await asyncio.to_thread(self.launch.available_indexes, before=before)
            rows, older = page["generations"], page["next_before"]
        except (ConfigurationError, OSError, ValueError, sqlite3.Error) as exc:
            hint = plain_output(str(exc))
        else:
            if not rows and before is None and older is None:
                hint = "Build an index with wairu index build --keyword-only"
        finally:
            self.task = None
        choices = [("No index", partial(self._select_index, None))]
        selected = 0
        for row in rows:
            reference = f"{row['collection']}@{row['generation']}"
            state = "active" if row["active"] else "retained"
            label = f"{row['collection']}@{row['generation'][:12]} · {state} · {row['source_root']}"
            if self.launch.flags.code_index == reference or (
                row["active"] and self.launch.flags.code_index == row["collection"]
            ):
                selected = len(choices)
            choices.append((label, partial(self._select_index, reference)))
        if older is not None:
            choices.append(("Older generations", partial(self._open_indexes, older)))
        if before is not None:
            choices.append(("Newest generations", self._open_indexes))
        self.index_choices = [action for _, action in choices]
        self._show_options("Choose a keyword index for this swarm", hint, [label for label, _ in choices], selected)
        self._show_page(self.options, self.roster)

    def _select_index(self, reference):
        try:
            self.launch.choose_index(reference)
        except ValueError as exc:
            self.roster_hint.set_text(plain_output(str(exc)))
            return
        self._update_sources()
        self._return_to_editor()

    def _open_model_picker(self, index=None):
        from wairu.tui.route_picker import RoutePicker

        if self._picker_cleanup is not None and not self._picker_cleanup.done():
            return
        picker = RoutePicker(self.launch.session, partial(self._close_model_picker, index), assignment=True,
                             load_pools=None if self.launch.flags.compare_models else self.launch.pool_names,
                             preview_pool=self.launch.preview_pool)
        self.tree.mount(self, picker.root)
        self.model_picker = picker
        self._show_page(picker.root, picker.list)

    def _close_model_picker(self, index, route=None):
        picker, self.model_picker = self.model_picker, None
        if picker is None or self.tree is None:
            return
        self.tree.unmount(picker.root.identifier)
        self._picker_cleanup = asyncio.create_task(picker.shutdown())
        problem = None
        if route is not None:
            from wairu.sessions.swarm_routes import worker_grant

            saved = route if isinstance(route, StartupRoute) else None
            choice = saved.choice if saved is not None else route
            pool = choice if isinstance(choice, CodingPool) else None
            if pool is not None:
                spec = pool.grant
            else:
                spec = (choice if isinstance(choice, str) else
                        worker_grant(choice.provider, choice.model, choice.effort).replace("/", ":", 1))
            if self.launch.flags.compare_models:
                try:
                    self._set_comparison_model(index, spec, saved)
                except ValueError as exc:
                    problem = str(exc)
            else:
                task = None if index is None else self.worker_tasks[index]
                if saved is not None:
                    self.saved_model_routes[task] = saved
                else:
                    self.saved_model_routes.pop(task, None)
                if pool is not None:
                    self.route_reviews[task] = pool
                else:
                    self.route_reviews.pop(task, None)
                if index is None:
                    self.launch.flags.model = [spec]
                    self.selection.set_text(self._selection_text())
                else:
                    self.model_overrides[task] = spec
        if index is None:
            self._return_to_editor()
        else:
            self._show_workers(index)
        if problem:
            (self.status if index is None else self.roster_hint).set_text(problem)

    def _set_comparison_model(self, index, spec, saved):
        models = list(self.launch.flags.model or ())
        if index is None:
            models.append(spec)
        else:
            models[index] = spec
        comparison_routes(models, minimum=1)
        if index is not None:
            self.saved_model_routes.pop(self.launch.flags.model[index], None)
        if saved is not None:
            self.saved_model_routes[spec] = saved
        self.launch.flags.model = models
        self.selection.set_text(self._selection_text())

    def _open_roles(self, index):
        from wairu.sessions.swarm_roles import WORKTREE_ROLE, worker_catalog

        runtime = getattr(self.launch.session, "_grimoire_runtime", None)
        writing = self.worker_tasks[index] in self.worktree_overrides
        try:
            roles = [row for row in worker_catalog(runtime) if (row["output"] == WORKTREE_ROLE) == writing]
        except ValueError as exc:
            self.roster_hint.set_text(plain_output(str(exc)))
            return
        self.choice_worker = index
        defaults = ["Standard writer"] if writing else ["Use launch role", "No role"]
        self.choice_values = [None] * len(defaults) + [role["id"] for role in roles]
        labels = [plain_output(f"Persona · {role['name']} · revision {role['persona_revision']}")
                  if "persona_revision" in role else role["id"] for role in roles]
        self._show_options(f"Choose role for worker {index + 1}", "Enter selects role · Esc worker list",
                           [*defaults, *labels])

    def _open_profiles(self, index):
        profiles = self.launch.reviewed_preset["workers"]
        self.choice_worker = index
        self.choice_values = [profile["name"] for profile in profiles]
        self._show_options(f"Choose profile for worker {index + 1}", "Enter selects profile · Esc worker list",
                           [self._profile_label(profile) for profile in profiles])

    def _open_worktrees(self, index):
        self.roster_hint.set_text("Finding managed worktrees…")
        self.task = asyncio.create_task(self._read_worktrees(index))

    async def _read_worktrees(self, index):
        try:
            rows = await asyncio.to_thread(self.launch.available_worktrees)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.roster_hint.set_text(plain_output(str(exc)))
        else:
            task = self.worker_tasks[index]
            used = {checkout["assignment"] for other in self.worker_tasks if other != task
                    if (checkout := self.worktree_overrides.get(other))}
            choices = [row for row in rows if row["assignment"] not in used]
            self.choice_worker, self.choosing_worktree = index, True
            self.choice_values = [None, *choices]
            current = (self.worktree_overrides.get(task) or {}).get("assignment")
            selected = next((i for i, row in enumerate(choices, 1) if row["assignment"] == current), 0)
            labels = ["Read-only", *(
                f"{Path(row['path']).name} · {row['assignment'][:8]} · {', '.join(row['owned_paths'])} · {row['path']}"
                for row in choices
            )]
            labels.append("Create checkout…")
            hint = "Enter selects or creates checkout · Esc worker list"
            self._show_options(f"Choose worktree for worker {index + 1}", hint, labels, selected)
            self._show_page(self.options, self.roster)
        finally:
            self.task = None

    def _apply_worker_choice(self, index):
        worker = self.choice_worker
        task = self.worker_tasks[worker]
        if self.choosing_worktree:
            if index == len(self.choice_values):
                self._open_worktree_editor(worker)
                return
            self._choose_worktree(task, self.choice_values[index])
        elif self.launch.reviewed_preset is not None:
            self.profile_overrides[task] = self.choice_values[index]
        elif not self._set_role(task, index):
            return
        self._show_workers(worker)

    def _choose_worktree(self, task, checkout):
        if bool(checkout) != (task in self.worktree_overrides):
            self.role_overrides.pop(task, None)
        if checkout is None:
            self.worktree_overrides.pop(task, None)
        else:
            self.worktree_overrides[task] = checkout

    def _open_worktree_editor(self, worker):
        self.creating_worktree = True
        self.worktree_title.set_text(f"Create checkout for worker {worker + 1}")
        self.worktree_status.set_text("Enter creates and selects checkout · Esc cancels")
        self.worktree_editor.set_text("")
        self._show_page(self.worktree_panel, self.worktree_editor)

    def _close_worktree_editor(self):
        self.creating_worktree = False
        self._show_page(self.options, self.roster)

    def _submit_worktree(self, draft, done):
        if self.task is not None:
            done(False, "Wait for the checkout to be created.")
            return
        if self.worktree_editor.paste_region and self.worktree_editor.paste_region.transport_truncated:
            done(False, "The terminal truncated the input. Enter a shorter path list.")
            return
        self.worktree_status.set_text("Creating checkout…")
        self.task = asyncio.create_task(self._create_worktree(self.choice_worker, draft, done))

    async def _create_worktree(self, worker, draft, done):
        try:
            checkout = await asyncio.to_thread(self.launch.create_worktree, draft)
        except (OSError, ValueError, sqlite3.Error) as exc:
            error = plain_output(str(exc))
            self.worktree_status.set_text(error)
            done(False, error)
        else:
            self._choose_worktree(self.worker_tasks[worker], checkout)
            self.creating_worktree = False
            done(True, "")
            self._show_workers(worker)
        finally:
            self.task = None

    def _set_role(self, task, index):
        from wairu.sessions.coordination_roles import pinned_role_selector
        from wairu.sessions.swarm_roles import bind_worker

        role = self.choice_values[index]
        if index == 0:
            self.role_overrides.pop(task, None)
        elif role is None:
            self.role_overrides[task] = None
        else:
            try:
                bound = bind_worker(getattr(self.launch.session, "_grimoire_runtime", None), role)
            except ValueError as exc:
                self.roster_hint.set_text(plain_output(str(exc)))
                return False
            self.role_overrides[task] = pinned_role_selector(bound)
        return True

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
        tasks = self._draft_assignments(self.editor.value)
        count = len(tasks)
        overrides = ((self.profile_overrides,) if self.launch.reviewed_preset else
                     (self.model_overrides, self.role_overrides, self.worktree_overrides))
        selected = sum(any(task in choices for choices in overrides) for task in tasks)
        choices = f" · {selected} with worker choices" if selected else ""
        self.count.set_text(f"{count} {'assignment' if count == 1 else 'assignments'}{choices}")

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in ("Esc", "Escape"):
            if self.patch_preview is not None:
                action = self._close_patch
            elif self.model_picker is not None:
                self.model_picker.cancel()
                action = None
            elif self.task is not None:
                action = None
            elif self.creating_worktree:
                action = self._close_worktree_editor
            elif self.preset_choices is not None or self.budget_choices is not None or self.index_choices is not None:
                action = self._return_to_editor
            elif self.failed_checks:
                if self.selected_failure is not None:
                    action = self._show_failed_checks
                elif self.saved_reviewers is not None:
                    action = partial(self._show_saved_reviewers, self.failed_check_index)
                else:
                    action = partial(self.close, self)
            elif self.saved_index is not None:
                action = (partial(self.close, self) if self.saved_reviewers is None
                          else partial(self._show_saved_reviewers, self.saved_index))
            elif self.saved_reviewers is not None:
                action = self._return_to_editor
            elif self.choice_worker is not None:
                action = partial(self._show_workers, self.choice_worker)
            elif self.worker_tasks:
                action = self._return_to_editor
            else:
                action = partial(self.close, self)
        elif (self.patch_preview is not None or self.model_picker is not None or self.preset_choices is not None
              or self.budget_choices is not None or self.index_choices is not None):
            return
        elif self.saved_index is not None:
            if (key != "F4" or self.selected_failure is None or "failure" in self.selected_failure[0]
                    or self.task is not None):
                return
            self.recheck_after_edit = not self.recheck_after_edit
            action = self._update_recheck_label
        elif self.failed_checks:
            return
        elif self.saved_reviewers is not None:
            if self.task is not None or not isinstance(index := self.roster.cursor_key, int):
                return
            if key == "Delete":
                action = partial(self._remove_follow, index)
            elif key == "F5":
                action = partial(self._open_failed_checks, index)
            else:
                return
        elif key == "F2" and not self.worker_tasks and self.task is None:
            action = self._open_workers
        elif key == "F3" and not self.worker_tasks and self.launch.reviewed_preset is None and self.task is None:
            action = self._open_model_picker
        elif key == "F4" and not self.worker_tasks and self.task is None and self._can_choose_saved_reviewers():
            action = self._open_saved_reviewers
        elif key == "F5" and self.launch.reviewed_preset and not self.worker_tasks and self.task is None:
            action = self._reload_preset
        elif (key == "F6" and not self.worker_tasks and self.task is None
              and not (self.launch.flags.compare_models or self.launch.flags.require_edit_path)):
            action = self._open_presets
        elif (key == "F7" and not self.worker_tasks and self.task is None
              and not (self.launch.continued or self.launch.flags.stream)):
            action = self._open_budgets
        elif key == "F9" and not self.worker_tasks and self.task is None and self._can_toggle_streaming():
            action = self._toggle_streaming
        elif key == "F11" and not self.worker_tasks and not self.launch.continued and self.task is None:
            action = self._open_indexes
        elif (self.worker_tasks and self.task is None and self.model_picker is None and self.choice_worker is None
              and isinstance(index := self.roster.cursor_key, int)):
            if key == "F3" and self.launch.reviewed_preset is None and not self.launch.flags.compare_models:
                action = partial(self._open_roles, index)
            elif (key == "F4" and self.launch.reviewed_preset is None and not self.launch.change_assignments
                  and not (self.launch.flags.compare_models or self.launch.flags.stream or self.launch.flags.required_ranges)):
                action = partial(self._open_worktrees, index)
            elif key == "F8" and (self.launch.change_assignments or self.launch.flags.template is not None
                                  or self.launch.flags.required_ranges or self.launch.flags.require_edit_path):
                action = partial(self._open_assignment_preview, index)
            elif key == "Delete":
                action = partial(self._reset_worker, index)
            else:
                return
        elif key == "Enter" and self.launch.continued and self.task is None and not _assignments(self.editor.value):
            action = partial(self._submit, "", lambda *_: None)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if action is not None:
            asyncio.get_running_loop().call_soon(action)

    def _reset_worker(self, index):
        if self.launch.flags.compare_models:
            model = self.launch.flags.model.pop(index)
            self.saved_model_routes.pop(model, None)
            self.selection.set_text(self._selection_text())
            self.worker_tasks = self.worker_tasks[:-1]
            if self.worker_tasks:
                self._show_workers(min(index, len(self.worker_tasks) - 1))
            else:
                self._return_to_editor()
            return
        task = self.worker_tasks[index]
        self.model_overrides.pop(task, None)
        self.route_reviews.pop(task, None)
        self.saved_model_routes.pop(task, None)
        self.role_overrides.pop(task, None)
        self.profile_overrides.pop(task, None)
        self.worktree_overrides.pop(task, None)
        self._show_workers(index)

    def _reload_preset(self):
        self.status.set_text("Reloading worker preset…")
        self.task = asyncio.create_task(self._read_preset())

    async def _read_preset(self):
        try:
            await asyncio.to_thread(self.launch.review_preset)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(plain_output(str(exc)))
        else:
            names = {profile["name"] for profile in self.launch.reviewed_preset["workers"]}
            missing = set(self.profile_overrides.values()) - names
            self.profile_overrides = {task: name for task, name in self.profile_overrides.items() if name in names}
            self.selection.set_text(self._selection_text())
            self._changed(None)
            change = "Unavailable choices use the preset default" if missing else "Preset reloaded"
            self.status.set_text(f"{change} · F2 reviews worker profiles")
        finally:
            self.task = None

    def _return_to_editor(self):
        self.worker_tasks = ()
        self.preset_choices = None
        self.budget_choices = None
        self.index_choices = None
        self.saved_reviewers = self.saved_index = None
        self._changed(None)
        self._update_sources()
        self.status.set_text(self._editor_hint())
        self._show_page(self.compose, self.editor)

    def _reject(self, done, message):
        self.status.set_text(message)
        done(False, message)

    def _submit(self, draft, done):
        tasks = self._draft_assignments(draft)
        if self.task is not None:
            self._reject(done, "Wait for the current draft action.")
        elif self.editor.paste_region and self.editor.paste_region.transport_truncated:
            self._reject(done, "The terminal truncated the paste. Use a smaller draft or --manifest.")
        elif not tasks and self.launch.flags.template is not None:
            self._reject(done, "Enter at least one item for the template.")
        elif not tasks and not self.launch.continued:
            self._reject(done, "Enter a fresh assignment.")
        else:
            self.status.set_text("Queueing review swarm…")
            self.task = asyncio.create_task(self._queue(tasks, done))

    async def _queue(self, tasks, done):
        try:
            options = {}
            if self.launch.reviewed_preset:
                if any(task in self.profile_overrides for task in tasks):
                    options["member_workers"] = self._selected_profiles(tasks)
            else:
                scopes = self._saved_route_scopes(tasks)
                if scopes:
                    options["route_scopes"] = scopes
                has_overrides = any(task in self.model_overrides for task in tasks)
                has_reviewed_routes = bool(self.route_reviews) and not self.launch.flags.compare_models
                models = self._selected_models(tasks) if has_overrides or has_reviewed_routes else []
                if has_overrides:
                    if not all(models):
                        raise ValueError("Choose a model for each worker with F2.")
                    options["member_models"] = models
                if has_reviewed_routes:
                    expected, pool_reviews = {}, {}
                    for task, route in zip(tasks, models, strict=True):
                        key = task if task in self.model_overrides else None
                        review = self.route_reviews.get(key)
                        if isinstance(review, CodingPool):
                            digest = review.review_digest
                            if pool_reviews.setdefault(route, digest) != digest:
                                raise ValueError("Workers reviewed different pool offers. Preview their pool again with F2.")
                            review = review.destination_bindings()
                        if review and expected.setdefault(route, review) != review:
                            raise ValueError("Workers reviewed different destinations. Choose their routes again with F2.")
                    if expected:
                        options["expected_destinations"] = expected
                    if pool_reviews:
                        options["expected_pool_reviews"] = pool_reviews
                worktrees = [self.worktree_overrides.get(task) for task in tasks]
                if any(worktrees):
                    options["reviewed_worktrees"] = worktrees
                if any(worktrees) or any(task in self.role_overrides for task in tasks):
                    options["member_roles"] = [self.role_overrides.get(task, None if checkout else self.launch.flags.role)
                                               for task, checkout in zip(tasks, worktrees, strict=True)]
            receipt = await asyncio.to_thread(self.launch.submit, tasks, **options)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._reject(done, plain_output(str(exc)))
        else:
            done(True, "")
            self.close(self, receipt)
        finally:
            self.task = None

    def _saved_route_scopes(self, tasks):
        scopes = {}
        keys = (self.launch.flags.model or ()) if self.launch.flags.compare_models else (
            task if task in self.model_overrides else None for task in tasks
        )
        for key in keys:
            if route := self.saved_model_routes.get(key):
                name = route.choice.provider
                if scopes.setdefault(name, route.scope) != route.scope:
                    raise ValueError(f"Workers use different saved configurations for {name}. Choose their routes again.")
        return scopes

    async def shutdown(self):
        if self.model_picker is not None:
            await self.model_picker.shutdown()
        if self._picker_cleanup is not None:
            await self._picker_cleanup
        if self.task is not None:
            await self.task
