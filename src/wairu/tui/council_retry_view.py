"""Prepare one owner-reviewed retry for an interrupted council."""

import shlex
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextInput, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.tui.trace_browser import TraceEntryList


class _ReadTimeout(TextInput):
    def __init__(self, prepare):
        super().__init__(WidgetConfig("council-retry-read-timeout", tab_index=2))
        self.prepare = prepare
        self.set_placeholder("Read timeout in seconds")
        self.set_max_length(32)

    def submit(self):
        return self.prepare(self.value)


class CouncilRetryView(Stack):
    def __init__(self, report: dict, close):
        self.close = close
        self.selection = TraceEntryList(self._select, identifier="council-retry-requests")
        self.actions = {}
        self.timeout_command = None
        cursor = report["through_seq"]
        council = report["council_id"]
        starts = {event["seq"]: event["body"] for event in report["events"]
                  if event["kind"] in {"seat.started", "facilitator.started"}}

        rows = []

        def offer(request, through_seq, *, authorized=False, timeout=None):
            if request.get("openai_response_accepted"):
                return
            root_sequence = request["started_seq"]
            participant = plain_output(request["seat"] or "facilitator")
            route = plain_output(starts.get(root_sequence, {}).get("requested") or "")
            verb = "Continue authorized retry for" if authorized else "Retry"
            phase = request.get("phase") or {}
            if phase.get("retryable"):
                sequence = phase["started_seq"]
                name = plain_output(phase["name"])
                attempt = phase.get("phase_attempt", 1) + 1
                label = f"{verb} {participant} · {name} · phase request #{sequence} · attempt {attempt}"
            else:
                sequence = root_sequence
                scope = "whole seat" if phase else "request"
                label = f"{verb} {participant} · {scope} #{sequence} · attempt {request['attempt'] + 1}"
            if route:
                label += f" · {route}"
            args = [
                "/council", "resume", council, "--retry-unknown-at", str(through_seq), "--retry-request", str(sequence),
            ]
            if timeout is not None:
                args.extend(("--retry-read-timeout", str(timeout)))
                label += f" · read timeout {timeout}s"
            self.actions[sequence] = partial(self.close, shlex.join(args))
            rows.append({"id": sequence, "label": label})
            if not authorized and not phase and request.get("read_timeout_override") is True:
                key = f"timeout:{sequence}"
                label = f"Extend HTTP read timeout for {participant} · request #{sequence}"
                self.actions[key] = partial(self._edit_timeout, args, label)
                rows.append({"id": key, "label": label})

        if retry := report.get("authorized_retry"):
            offer(retry["request"], retry["through_seq"], authorized=True, timeout=retry.get("http_read_timeout"))
        for request in report["unconfirmed"]:
            offer(request, cursor)
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)

        self.details = TextView(WidgetConfig("council-retry-details"))
        self.details.set_wrap(TextWrap.WORD)
        boundary = f"Council {council} · journal #{cursor}"
        if active := report.get("active"):
            boundary += f" · round {active['round']} · brief {active['brief_revision']}"
        self.summary = (
            f"{boundary}\n"
            "An interrupted request may already have incurred a charge. A retry can incur another charge."
        )
        self.timeout = _ReadTimeout(self._prepare_timeout)
        self.hint = Label("")
        super().__init__(Label("Council request recovery"), self.details, self.selection, self.timeout,
                         self.hint, id="council-retry-view")
        self._show_requests()

    def _select(self, key):
        if action := self.actions.get(key):
            action()

    def _show_requests(self):
        self.timeout_command = None
        self.timeout.set_visibility(Visibility.HIDDEN)
        self.selection.set_visibility(Visibility.VISIBLE)
        self.details.set_text(self.summary)
        self.hint.set_text("Enter selects · Esc returns to chat")
        self.set_tracks([Length.cells(1), Length.cells(3), Length.fill(), Length.cells(0), Length.cells(1)])
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.selection, "council-retry")

    def _edit_timeout(self, args, label):
        self.timeout_command = args
        self.selection.set_visibility(Visibility.HIDDEN)
        self.timeout.set_visibility(Visibility.VISIBLE)
        self.timeout.set_value("")
        self.details.set_text(f"{self.summary}\n\n{label}\nThe original seat deadline still applies.")
        self.hint.set_text("Enter prepares the retry · Esc returns to requests")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1), Length.cells(1)])
        self.tree.focus_manager.request_focus(self.timeout, "council-retry-timeout")

    def _prepare_timeout(self, value):
        if self.timeout_command is None:
            return False
        seconds = value.strip()
        if (not seconds.isascii() or not seconds.isdecimal() or len(seconds) > 10
                or not 0 < int(seconds) <= 2**31 - 1):
            self.hint.set_text("Enter a positive whole number of seconds up to 2147483647")
            return False
        self.close(shlex.join([*self.timeout_command, "--retry-read-timeout", str(int(seconds))]))
        return True

    def back(self):
        if self.timeout_command is not None:
            self._show_requests()
        else:
            self.close(None)
