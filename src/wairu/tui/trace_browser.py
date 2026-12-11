"""Keyboard navigation and private notes for saved and live trace snapshots."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer, AgentComposerConfig, Label, ListSelectionMode, ListView, Stack, TextBuffer, TextView, TextWrap,
)

from wairu.host.job_access import plain_output
from wairu.sessions.journal import default_journal
from wairu.sessions.trace import TracePrefix
from wairu.sessions.trace_accounting import format_accounting
from wairu.sessions.trace_adoption import format_reply_adoption
from wairu.sessions.trace_ancestry import ACTIVE_BINDINGS, LOCAL_BINDINGS, format_ancestry, inspect_ancestry
from wairu.sessions.trace_context import compare_contexts, context_progression, format_context_diff, format_context_progression
from wairu.sessions.trace_council_inputs import (
    format_council_inputs,
    inspect_council_inputs,
    inspect_local_council_inputs,
)
from wairu.sessions.trace_darwin import format_darwin_timeline
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_find import format_trace_query
from wairu.sessions.trace_follow import TraceFollower, TraceSourceChanged, open_capture
from wairu.sessions.trace_http import format_http, inspect_http
from wairu.sessions.trace_links import describe_effect_link, format_effect_link, inspect_effect_link
from wairu.sessions.trace_notes import add_trace_note, format_note_checkpoint, inspect_note_checkpoint, list_trace_notes
from wairu.sessions.trace_prompts import format_retained_prompt, inspect_retained_prompt
from wairu.sessions.trace_timing import TraceTiming, format_trace_timing
from wairu.sessions.trace_tool_calls import describe_tool_call, tool_call_timings
from wairu.sessions.trace_tools import format_attempt_tools

_PAGE_SIZE = 256
_CONTEXT_WINDOW = 32


def read_browser_snapshot(path: Path, *, binding=None) -> tuple[dict, tuple[int, str]]:
    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the trace path") from exc
    timing = TraceTiming()
    prefix = TracePrefix()
    with open_capture(path, binding=binding) as (stream, info):
        snapshot = read_trace_report(stream, include_context=True, on_record=timing.observe,
                                     extent=info.st_size, prefix=prefix, local_replies=True)
    return timing.augment(snapshot), prefix.checkpoint()


class TraceEntryList(ListView):
    def __init__(self, activate, pin=None, *, identifier="trace-entries"):
        super().__init__(WidgetConfig(identifier, tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate
        self.pin = pin

    def activate_cursor(self):
        if self.cursor_key is None:
            return False
        self.activate(self.cursor_key)
        return True

    def toggle_selection(self):
        if self.pin is None:
            return False
        self.pin(self.cursor_key)
        return True

    def type_ahead(self, text):
        if text == " ":
            return self.toggle_selection()
        return super().type_ahead(text)


class _TraceNotes(Stack):
    def __init__(self, path, workspace, selector, heading, evidence, checkpoint, close):
        self.path, self.workspace, self.selector, self.close = path, workspace, selector, close
        self.evidence, self.checkpoint = evidence, checkpoint
        self.task = self.handler = self.router = None
        self.editing = None
        self.row_count = 0
        self.title = Label(f"Private notes · {heading}")
        self.selection = TraceEntryList(self._select, identifier="trace-note-list")
        self.detail = TextView(WidgetConfig("trace-note-checkpoint", focusable=True, tab_index=2), TextBuffer())
        self.detail.set_wrap(TextWrap.WORD)
        self.detail.set_selectable(True)
        self.editor = AgentComposer(WidgetConfig("trace-note-claim", focusable=True, tab_index=3),
                                    AgentComposerConfig(persist_history=False))
        self.editor.set_submission_handler(self._submit)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.detail, self.editor, self.hint, id="trace-notes")
        self._layout()

    def _layout(self):
        self.editor.set_visibility(Visibility.VISIBLE if self.editing else Visibility.HIDDEN)
        self.selection.set_visibility(Visibility.HIDDEN if self.editing else Visibility.VISIBLE)
        self.detail.set_visibility(Visibility.HIDDEN if self.editing else Visibility.VISIBLE)
        tracks = [Length.cells(0), Length.cells(0), Length.fill()] if self.editing else [
            Length.cells(min(7, self.row_count)), Length.fill(), Length.cells(0),
        ]
        self.set_tracks([Length.cells(1), *tracks, Length.cells(1)])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self.task = asyncio.create_task(self._load())

    def on_unmount(self):
        if self.handler is not None:
            self.router.remove_handler(self.handler)
        if self.task is not None:
            self.task.cancel()
        super().on_unmount()

    def _key(self, context):
        if context.event.payload.get("key") not in ("Esc", "Escape"):
            return
        if self.editing and not self.editor.submission_pending:
            self._show_list()
        elif not self.editing:
            asyncio.get_running_loop().call_soon(self.close, self)
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _show_list(self):
        self.editing = None
        self._layout()
        self.hint.set_text("Enter opens a checkpoint or starts a note · Esc trace")
        self.tree.focus_manager.request_focus(self.selection, "trace-notes")

    async def _load(self, saved=None):
        try:
            report = await asyncio.to_thread(list_trace_notes, self.path, self.selector, workspace=self.workspace)
            rows = [
                {"id": "observation", "label": "New observation"},
                {"id": "hypothesis", "label": "New hypothesis"},
            ]
            rows.extend({"id": note["id"], "label": plain_output(
                f"{note['kind'].capitalize()} · {note['claim'].splitlines()[0][:120]}",
            )} for note in report["notes"])
            self.row_count = len(rows)
            self.selection.model.replace_all(rows)
            self.selection.move_cursor_edge(False)
            self._show_list()
            if saved is not None:
                self.selection.move_cursor(next((i for i, row in enumerate(rows) if row["id"] == saved), 0))
                await self._inspect(saved)
            else:
                count = report["unmatched"]
                self.detail.set_text(f"Notes with unverifiable evidence · {count}" if count else "Choose a note or add one.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.task = None

    def _select(self, key):
        if self.task is not None:
            return
        if key in ("observation", "hypothesis"):
            self.editing = key
            self.editor.set_text("")
            self._layout()
            self.hint.set_text(f"New {key} · Enter saves privately · Esc notes")
            self.tree.focus_manager.request_focus(self.editor, "trace-note-claim")
        else:
            self.task = asyncio.create_task(self._inspect(key))

    async def _inspect(self, key):
        try:
            report = await asyncio.to_thread(inspect_note_checkpoint, self.path, key, workspace=self.workspace)
            self.detail.set_text(plain_output(format_note_checkpoint(report)))
            self.detail.scroll_to_line(0)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.task = None

    def _submit(self, claim, done):
        self.task = asyncio.create_task(self._save(claim, done))

    async def _save(self, claim, done):
        try:
            saved = await asyncio.to_thread(
                add_trace_note, self.path, self.selector, claim, hypothesis=self.editing == "hypothesis",
                evidence=self.evidence, workspace=self.workspace, checkpoint=self.checkpoint,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = plain_output(str(exc))
            self.hint.set_text(message)
            done(False, message)
            self.task = None
        else:
            done(True, "")
            await self._load(saved["id"])


class TraceBrowser(Stack):
    def __init__(self, report, workspace, close, *, follow_state=None, attempt=None, close_label="Return to chat",
                 path=None, checkpoint=None, matching_exchanges=()):
        self._load_report(report)
        self.workspace = workspace
        self.close = close
        self.close_label = close_label
        self.follow_state = follow_state
        self.path, self.checkpoint = path, checkpoint
        self.notes = self.notes_return = None
        position = self.row_positions[list(self.attempt_indices)[attempt - 1]] if attempt else 0
        self.matched_exchanges = {self.row_keys[position]: tuple(matching_exchanges)} if matching_exchanges else {}
        self.page_start = position // _PAGE_SIZE * _PAGE_SIZE
        self.base: str | None = None
        self.detail_attempt: tuple[str, str | None] | None = None
        self.detail_tool: str | None = None
        self.detail_overview: str | None = None
        self.prompt_selection: tuple[str, int] | None = None
        self.prompt_expiry: asyncio.TimerHandle | None = None
        self.follow_task: asyncio.Task | None = None
        self.lookup: asyncio.Task | None = None
        self.router = None
        self.key_handler: int | None = None
        self.instructions = Label("")
        self.selection = TraceEntryList(self.activate, self.pin)
        self.details = TextView(WidgetConfig("trace-detail", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.title = Label(self._title())
        self.page_rows = []
        self.view = Stack(self.title, self.selection, self.instructions, self.details)
        super().__init__(self.view, id="trace-browser")
        self.set_tracks([Length.fill()])
        self._populate(reset=True)
        self._instructions()
        if attempt is None:
            self._initial_detail()
        else:
            self.selection.move_cursor(position - self.page_start + bool(self.page_start))
            self.activate(self.row_keys[position])

    def _load_report(self, report):
        self.report = report
        self.portable = report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
        self.attempts = report["attempts"] if self.portable else report.get("provider_attempts", ())
        self.attempt_indices = {
            f"attempt:{index + 1 if self.portable else item['provider_attempt']}": index
            for index, item in enumerate(self.attempts)
        }
        self.effects = {f"effect:{link['journal_seq']}": link for link in report.get("effect_links", ())}
        self.tool_calls = {} if self.portable else {f"call:{item['call']}": item for item in report.get("tool_calls", ())}
        overview = ["darwin"] if "darwin_timeline" in report else []
        accounting = ["accounting"] if report.get("accounting") else []
        context = ["context"] if report.get("earlier_reply_adoptions") else []
        self.row_keys = [*overview, *self.attempt_indices, *context, *accounting, *self.effects, *self.tool_calls]
        self.row_positions = {key: index for index, key in enumerate(self.row_keys)}

    def _initial_detail(self):
        if "darwin_timeline" in self.report:
            self.detail_overview = "darwin"
            self._show_overview()
        elif self.attempts:
            self.detail_attempt = (next(iter(self.attempt_indices)), None)
            self._show_attempt()
        elif self.report.get("earlier_reply_adoptions"):
            self.detail_overview = "context"
            self._show_overview()
        elif self.report.get("accounting"):
            self.detail_overview = "accounting"
            self._show_overview()
        elif self.effects:
            self._set_detail("Select a tool effect or approval decision to look up its local receipt.")
        elif self.tool_calls:
            self.detail_tool = next(iter(self.tool_calls))
            self._show_tool_call()
        elif self.follow_state in ("following", "catching up", "waiting for header", "writer status unknown"):
            self._set_detail("Waiting for recorded attempts or tool results.")
        else:
            self._set_detail("The capture has no selectable provider attempts or effect links.")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.follow_task is not None:
            self.follow_task.cancel()
        if self.lookup is not None:
            self.lookup.cancel()
        self._dismiss_prompt()
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = None
            self.router = None
        super().on_unmount()

    def follow(self, follower: TraceFollower):
        self.follow_task = asyncio.create_task(self._follow(follower))

    async def _follow(self, follower):
        while True:
            await asyncio.sleep(0.05 if self.follow_state == "catching up" else 0.25)
            try:
                update = await asyncio.to_thread(follower.poll, include_timing=self.detail_overview == "timing")
            except TraceSourceChanged:
                self._dismiss_prompt()
                self._set_follow_state("source changed")
                return
            except OSError:
                self._dismiss_prompt()
                self._set_follow_state("source unavailable")
                return
            except ValueError:
                self._dismiss_prompt()
                self._set_follow_state("invalid source")
                return
            if update.report is not None:
                had_rows = bool(self.row_keys)
                self._load_report(update.report)
                self.checkpoint = update.checkpoint
                self._populate(reset=not had_rows)
                self._instructions()
                if self.detail_overview:
                    self._show_overview(reset_scroll=False)
                elif not had_rows and self.row_keys:
                    self._initial_detail()
                elif self.detail_attempt:
                    self._show_attempt(reset_scroll=False)
                elif self.detail_tool:
                    self._show_tool_call(reset_scroll=False)
            self._set_follow_state(update.state)
            if update.terminal:
                return

    def _set_follow_state(self, state):
        changed = self.follow_state != state
        self.follow_state = state
        self.title.set_text(self._title())
        if changed and self.detail_overview == "context":
            self._show_overview(reset_scroll=False)
        elif not self.row_keys and not self.detail_overview:
            self._initial_detail()

    def _key(self, context):
        payload = context.event.payload
        if self.notes is not None or not isinstance(payload, dict):
            return
        if payload.get("key") == "Esc":
            if self.prompt_selection:
                self.activate(self.prompt_selection[0])
            else:
                self.close()
            context.mark_handled()
        elif (payload.get("key") == "F9" and self._has_prompt()
              and (key := self.selection.cursor_key) in self.attempt_indices):
            self._select_prompt(key)
            context.mark_handled()
            context.prevent_default()
        elif (payload.get("key") == "F7" and self.path is not None and self.checkpoint is not None
              and not self.portable and (key := self.selection.cursor_key) in self.attempt_indices):
            base = self.detail_attempt[1] if self.detail_attempt and self.detail_attempt[0] == key else None
            asyncio.get_running_loop().call_soon(self._open_notes, key, base, self.checkpoint)
            context.mark_handled()
            context.prevent_default()
        elif (payload.get("key") == "F5" and not self.portable
              or payload.get("key") == "F6" and self._has_timing()):
            if self.lookup is not None:
                self.lookup.cancel()
                self.lookup = None
            self._dismiss_prompt()
            self.detail_attempt = self.detail_tool = None
            self.detail_overview = "context" if payload["key"] == "F5" else "timing"
            self._show_overview()
            context.mark_handled()
            context.prevent_default()
        elif (payload.get("key") == "F4" and "council_id" in self.report
              and (index := self.attempt_indices.get(self.selection.cursor_key)) is not None):
            if self.lookup is not None:
                self.lookup.cancel()
            self._dismiss_prompt()
            self.detail_attempt = None
            self.detail_tool = None
            self.detail_overview = None
            self._set_detail("Looking up local council sources…")
            self.lookup = asyncio.create_task(self._open_local_sources(self.report, str(index + 1)))
            context.mark_handled()
            context.prevent_default()

    def _open_notes(self, key, base, checkpoint):
        if self.tree is None or self.notes is not None or key not in self.attempt_indices:
            return
        if self.prompt_selection:
            self.activate(key)
        index = self.attempt_indices[key]
        evidence = (base.removeprefix("attempt:"),) if base else ()
        heading = f"Attempt {index + 1}"
        if base:
            heading += f" · Citing attempt {self.attempt_indices[base] + 1}"
        self.notes_return = self.tree.focused_widget
        self.notes = _TraceNotes(self.path, self.workspace, key.removeprefix("attempt:"), heading,
                                 evidence, checkpoint, self._close_notes)
        self.tree.mount(self, self.notes)
        self.view.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self.tree.focus_manager.request_focus(self.notes.selection, "trace-notes")

    def _close_notes(self, notes):
        if self.notes is not notes or self.tree is None:
            return
        self.tree.unmount(notes.identifier)
        self.notes = None
        self.view.set_visibility(Visibility.VISIBLE)
        self.set_tracks([Length.fill()])
        self.tree.focus_manager.request_focus(self.notes_return or self.selection, "return-to-trace")
        self.notes_return = None

    def _title(self):
        state = "closed" if self.report["closed"] else "open or interrupted"
        if self.portable:
            title, capture = "Shareable trace", self.report["capture"]
            gaps = capture["missing_file_events"]
            missing = capture["missing_provider_observations"]
        else:
            title, gaps = "Saved trace", self.report["missing_events"]
            missing = self.report.get("provider_capture", {}).get("missing_observations")
            if self.follow_state is not None:
                title, state = "Live trace", self.follow_state
        coverage = "provider observations unavailable" if missing is None else f"{missing} missing provider observations"
        return f"{title} · {state} · {gaps} missing file events · {coverage}"

    def _route(self, index):
        item = self.attempts[index]
        route = f"Attempt {index + 1} · route {item['route_ordinal']}"
        if self.portable:
            return f"{route} · request {item['request']}"
        instance = item["configured_instance"] or item["provider"] or "unknown provider"
        identity = f"{instance}/{item['model']}" if item["model"] else instance
        return f"{route} · {identity}"

    def _populate(self, *, reset=False):
        cursor = None if reset else self.selection.cursor_key
        if cursor in self.row_positions:
            self.page_start = self.row_positions[cursor] // _PAGE_SIZE * _PAGE_SIZE
        rows = []
        if self.page_start:
            rows.append({"id": "previous", "label": "Previous entries"})
        end = min(self.page_start + _PAGE_SIZE, len(self.row_keys))
        for key in self.row_keys[self.page_start:end]:
            if key == "darwin":
                label = "Darwin iterations"
            elif key == "accounting":
                label = f"OpenRouter accounting · {sum(row['lookups'] for row in self.report['accounting'])} lookups"
            elif key == "context":
                label = "Saved replies from earlier requests"
            elif key in self.attempt_indices:
                index = self.attempt_indices[key]
                attempt = self.attempts[index]
                outcome = "settled" if attempt.get("reply_adoption") else attempt["outcome"]
                label = f"{self._route(index)} · {outcome}"
            elif key in self.effects:
                label = describe_effect_link(self.effects[key])
            else:
                label = describe_tool_call(self.tool_calls[key])
            rows.append({"id": key, "label": label})
        if end < len(self.row_keys):
            rows.append({"id": "next", "label": "Next entries"})
        rows.append({"id": "close", "label": self.close_label})
        if rows != self.page_rows:
            self.selection.model.replace_all(rows)
            self.page_rows = rows
            self.view.set_tracks([Length.cells(1), Length.cells(min(5, len(rows))), Length.cells(1), Length.fill()])
        if reset:
            self.selection.move_cursor_edge(False)
            if self.page_start:
                self.selection.move_cursor(1)
        elif cursor in self.row_positions and cursor != self.selection.cursor_key:
            row = self.row_positions[cursor] - self.page_start + bool(self.page_start)
            self.selection.move_cursor(row - self.selection.cursor_row)

    def _instructions(self):
        if self.base is None:
            prompt = "↑↓ Choose · Enter inspect · Space pin base · Tab read · Esc close"
        else:
            number = self.attempt_indices[self.base] + 1
            prompt = f"Base attempt {number} · Enter compare · Space clear/change · Tab read · Esc close"
        if "council_id" in self.report:
            prompt += " · F4 local sources"
        if self._has_timing():
            prompt = "F6 timing · " + prompt
        if not self.portable:
            prompt = "F5 context · " + prompt
        if self.path is not None and not self.portable and self.attempts:
            prompt = "F7 notes · " + prompt
        if self._has_prompt():
            action = "F9 next request · Esc attempt" if self.prompt_selection else "F9 request text"
            prompt = f"{action} · {prompt}"
        self.instructions.set_text(prompt)

    def _has_timing(self):
        return not self.portable and (self.follow_state is not None or "timing" in self.report or "timing_error" in self.report)

    def _has_prompt(self):
        return self.path is not None and not self.portable and bool(self.report.get("http_bodies"))

    def _select_prompt(self, key):
        attempt = self.attempts[self.attempt_indices[key]]
        buffered = [row["exchange"] for row in reversed(attempt.get("http", {}).get("exchanges", ()))
                    if row["request"]["state"] == "buffered"]
        requests = list(dict.fromkeys([*self.matched_exchanges.get(key, ()), *buffered])) or [1]
        exchange = requests[0]
        if self.prompt_selection and self.prompt_selection[0] == key and self.prompt_selection[1] in requests:
            exchange = requests[(requests.index(self.prompt_selection[1]) + 1) % len(requests)]
        if self.lookup is not None:
            self.lookup.cancel()
        self._dismiss_prompt()
        self.detail_attempt = self.detail_tool = self.detail_overview = None
        self.prompt_selection = key, exchange
        self._instructions()
        self._set_detail("Reading the retained request…")
        self.lookup = asyncio.create_task(self._read_prompt(attempt["provider_attempt"], exchange, self.report["run"]))

    async def _read_prompt(self, attempt, exchange, run):
        try:
            report = await asyncio.to_thread(
                inspect_retained_prompt, self.path.expanduser(), attempt, exchange, expected_run=run,
            )
            self._set_detail(format_retained_prompt(report))
            if report["state"] == "readable":
                self._check_prompt_expiry(report["expires_at"])
        except (OSError, ValueError, RuntimeError) as exc:
            self._set_detail(plain_output(str(exc)))
        finally:
            if self.lookup is asyncio.current_task():
                self.lookup = None

    def _check_prompt_expiry(self, expires_at):
        remaining = expires_at - time.time()
        if remaining <= 0:
            self.prompt_expiry = None
            self._set_detail("Private request text expired.")
        else:
            self.prompt_expiry = asyncio.get_running_loop().call_later(min(remaining, 1), self._check_prompt_expiry, expires_at)

    def _dismiss_prompt(self):
        if self.prompt_expiry is not None:
            self.prompt_expiry.cancel()
            self.prompt_expiry = None
        if self.prompt_selection is not None:
            self.prompt_selection = None
            if self.lookup is not None:
                self.lookup.cancel()
                self.lookup = None
            self._set_detail("")
            self._instructions()

    def _show_overview(self, *, reset_scroll=True):
        if self.detail_overview == "darwin":
            text = format_darwin_timeline(self.report["darwin_timeline"])
        elif self.detail_overview == "accounting":
            text = format_accounting(self.report["accounting"])
        elif self.detail_overview == "context":
            context = context_progression(self.report, last=_CONTEXT_WINDOW)
            context["attempts"].reverse()
            text = format_context_progression(context, capture_state=self.follow_state)
        elif timing := self.report.get("timing"):
            text = format_trace_timing(timing)
        else:
            text = self.report.get("timing_error") or "Waiting for trace timing…"
        self._set_detail(text, reset_scroll=reset_scroll)

    def _set_detail(self, text, *, reset_scroll=True):
        line = 0 if reset_scroll else self.details.scroll_line
        if text != self.details.export_text:
            self.details.set_text(text)
            self.details.scroll_to_line(line)
        elif reset_scroll:
            self.details.scroll_to_line(0)

    def _show_attempt(self, *, reset_scroll=True):
        key, base = self.detail_attempt
        index = self.attempt_indices[key]
        text = self._attempt_detail(index) if base is None else self._compare(self.attempt_indices[base], index)
        self._set_detail(text, reset_scroll=reset_scroll)

    def _show_tool_call(self, *, reset_scroll=True):
        call = self.tool_calls.get(self.detail_tool)
        if call is None:
            self._set_detail("This call is outside the recent window. Open it with /trace explain FILE CALL.")
            return
        lines = [describe_tool_call(call), *tool_call_timings(call)]
        if len(lines) == 1:
            lines.append("No complete timing interval observed.")
        self._set_detail("\n".join(lines), reset_scroll=reset_scroll)

    def _attempt_detail(self, index):
        item = self.attempts[index]
        status = f" · HTTP {item['status_code']}" if item.get("status_code") else ""
        sections = [f"{self._route(index)}\nOutcome · {item['outcome']}{status}"]
        if exchanges := self.matched_exchanges.get(self.row_keys[index]):
            sections.append("Matching HTTP exchanges · " + ", ".join(map(str, exchanges)))
        if not self.portable and (duration := item.get("duration_ns")) is not None:
            sections.append(f"Elapsed · {duration / 1_000_000:,.1f} ms")
        if self.portable:
            request, response = (item["directions"][key]["completeness"] for key in ("request", "response"))
            sections.append(f"Semantic evidence · request {request} · response {response}")
            return "\n\n".join(sections)
        if seat := item.get("participant"):
            seat_label = f"seat {item['seat']}" if seat == "seat" else seat
            sections.append(f"Round {item['round']} · {seat_label} · model call {item['attempt']}")
        else:
            sections.append(f"Model call {item['attempt']}")
        if context := item.get("context"):
            sections.append(f"Prepared context · {context['messages']['observed']} messages · "
                            f"{context['tools']['observed']} tool declarations")
        if item.get("context_manifest"):
            sections.append(format_attempt_tools(item))
        usage = [f"{item[key]} {label}" for key, label in (
            ("prompt_tokens", "input tokens"), ("cached_prompt_tokens", "cached input tokens"),
            ("completion_tokens", "output tokens"),
        ) if key in item]
        if adoption := item.get("reply_adoption"):
            sections.append(format_reply_adoption(adoption))
        elif usage:
            sections.append("Reported usage · " + " · ".join(usage))
        selector = str(index + 1)
        if "http" in item:
            sections.append(format_http(inspect_http(self.report, selector)))
        if item.get("council_inputs_available"):
            sections.append(format_council_inputs(inspect_council_inputs(self.report, selector)))
        manifest = item.get("context_manifest") or {}
        if ({"history_bindings", ACTIVE_BINDINGS, LOCAL_BINDINGS} & self.report.keys()
                or {"history_handoff", "active_history_handoff"} & manifest.keys()
                or item.get("required_context_source") in ("history_handoff", "active_history_handoff")):
            ancestry = inspect_ancestry(self.report, selector)
            if ancestry["state"] != "no_handoff_evidence" or "active_history" in ancestry:
                sections.append(format_ancestry(ancestry))
        return "\n\n".join(sections)

    def pin(self, key):
        if key in self.attempt_indices:
            self.base = None if key == self.base else key
            self._instructions()

    def activate(self, key):
        self._dismiss_prompt()
        if self.lookup is not None:
            self.lookup.cancel()
            self.lookup = None
        if key == "close":
            self.close()
        elif key in ("next", "previous"):
            self.page_start += _PAGE_SIZE if key == "next" else -_PAGE_SIZE
            self._populate(reset=True)
        elif key in {"darwin", "accounting", "context"}:
            self.detail_overview = key
            self.detail_tool = self.detail_attempt = None
            self._show_overview()
        elif key in self.attempt_indices:
            self.detail_overview = None
            self.detail_tool = None
            self.detail_attempt = (key, self.base if self.base != key else None)
            self._show_attempt()
        elif key in self.effects:
            self.detail_overview = None
            self.detail_attempt = None
            self.detail_tool = None
            link = self.effects[key]
            self._set_detail(f"Looking up effect receipt #{link['journal_seq']}…")
            self.lookup = asyncio.create_task(self._open_effect(link))
        elif key in self.tool_calls:
            self.detail_overview = None
            self.detail_attempt = None
            self.detail_tool = key
            self._show_tool_call()

    def _compare(self, base, index):
        routes = f"Before · {self._route(base)}\nAfter · {self._route(index)}"
        if self.portable:
            comparison = "Prepared context is unavailable in shareable traces."
        else:
            try:
                comparison = format_context_diff(compare_contexts(self.report, str(base + 1), str(index + 1)))
            except ValueError as exc:
                comparison = str(exc)
        return f"{routes}\n\n{comparison}"

    async def _open_effect(self, link):
        if "worker" in self.report:
            self._set_detail("Use /swarm timeline BATCH --capture FILE for worker effect receipts.")
            return
        try:
            detail = await asyncio.to_thread(
                inspect_effect_link, default_journal(), self.workspace, self.report["turn_id"], link
            )
        except (OSError, ValueError):
            self._set_detail(f"Effect receipt #{link['journal_seq']} unavailable in the local journal for this workspace.")
        else:
            self._set_detail(format_effect_link(detail))

    async def _open_local_sources(self, snapshot, attempt):
        try:
            report = await asyncio.to_thread(inspect_local_council_inputs, snapshot, attempt, workspace=self.workspace)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._set_detail(str(exc))
        else:
            self._set_detail(format_council_inputs(report))


class TraceSearchView(Stack):
    def __init__(self, search, workspace, close):
        self.search, self.workspace, self.close = search, workspace, close
        self.browser = None
        self.router = None
        self.key_handler = None
        self.selection = TraceEntryList(self._select, identifier="trace-search-results")
        title, _, coverage = format_trace_query(search.report, include_matches=False).partition("\n")
        details = TextView(WidgetConfig("trace-search-coverage", focusable=True, tab_index=2), TextBuffer())
        details.set_wrap(TextWrap.WORD)
        details.set_selectable(True)
        details.set_text(plain_output(coverage))
        entries = []
        for index, row in enumerate(search.report["matches"]):
            fields = row["fields"]
            model = fields["model"]["value"] or "Unknown model"
            instance = fields["instance"]["value"]
            route = f"{instance}:{model}" if instance else model
            status = fields["http-status"]["value"]
            duration = fields["duration-ms"]["value"]
            label = [f"Capture {row['capture']} / Attempt {row['attempt']}"]
            if exchanges := row.get("matching_exchanges"):
                label.append("Exchanges " + ", ".join(map(str, exchanges)))
            label.extend([fields["outcome"]["value"], route])
            if status is not None:
                label.append(f"HTTP {status}")
            if duration is not None:
                label.append(f"{duration:,} ms")
            entries.append({"id": index, "label": plain_output(" · ".join(label))})
        entries.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(entries)
        self.selection.move_cursor_edge(False)
        hint = Label("↑↓ Choose · Enter inspect · Tab read coverage · Esc close")
        self.results = Stack(Label(title), self.selection, hint, details, id="trace-search-page")
        self.results.set_tracks([Length.cells(1), Length.cells(min(7, len(entries))), Length.cells(1), Length.fill()])
        super().__init__(self.results, id="trace-search")
        self.set_tracks([Length.fill()])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = self.router = None
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if self.browser is None and isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _select(self, index):
        if index == "close":
            self.close()
            return
        row = self.search.report["matches"][index]
        snapshot = self.search.snapshots[row["capture"]]
        path, checkpoint = self.search.sources.get(row["capture"], (None, None))
        self.browser = TraceBrowser(snapshot, self.workspace, self._return,
                                    attempt=row["attempt"], close_label="Return to search results",
                                    path=path, checkpoint=checkpoint, matching_exchanges=row.get("matching_exchanges", ()))
        self.tree.mount(self, self.browser)
        self.results.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(0), Length.fill()])
        self.tree.focus_manager.request_focus(self.browser.selection, "trace-search")

    def _return(self):
        asyncio.get_running_loop().call_soon(self._show_results)

    def _show_results(self):
        if self.browser is None or self.tree is None:
            return
        self.tree.unmount(self.browser.identifier)
        self.browser = None
        self.results.set_visibility(Visibility.VISIBLE)
        self.set_tracks([Length.fill()])
        self.tree.focus_manager.request_focus(self.selection, "trace-search")
