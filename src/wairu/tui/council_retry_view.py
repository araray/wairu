"""Prepare one owner-reviewed retry for an interrupted council."""

import shlex

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.tui.trace_browser import TraceEntryList


class CouncilRetryView(Stack):
    def __init__(self, report: dict, close):
        self.close = close
        self.selection = TraceEntryList(self._select, identifier="council-retry-requests")
        self.commands = {}
        cursor = report["through_seq"]
        council = report["council_id"]
        starts = {event["seq"]: event["body"] for event in report["events"]
                  if event["kind"] in {"seat.started", "facilitator.started"}}

        rows = []

        def offer(request, through_seq, *, authorized=False):
            sequence = request["started_seq"]
            participant = plain_output(request["seat"] or "facilitator")
            route = plain_output(starts.get(sequence, {}).get("requested") or "")
            verb = "Continue authorized retry for" if authorized else "Retry"
            label = f"{verb} {participant} · request #{sequence} · attempt {request['attempt'] + 1}"
            if route:
                label += f" · {route}"
            self.commands[sequence] = shlex.join([
                "/council", "resume", council, "--retry-unknown-at", str(through_seq), "--retry-request", str(sequence),
            ])
            rows.append({"id": sequence, "label": label})

        if retry := report.get("authorized_retry"):
            offer(retry["request"], retry["through_seq"], authorized=True)
        for request in report["unconfirmed"]:
            offer(request, cursor)
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)

        details = TextView(WidgetConfig("council-retry-details"))
        details.set_wrap(TextWrap.WORD)
        boundary = f"Council {council} · journal #{cursor}"
        if active := report.get("active"):
            boundary += f" · round {active['round']} · brief {active['brief_revision']}"
        details.set_text(
            f"{boundary}\n"
            "An interrupted request may already have incurred a charge. A retry can incur another charge."
        )
        super().__init__(Label("Council request recovery"), details, self.selection,
                         Label("Enter prepares the selected retry · Esc returns to chat"), id="council-retry-view")
        self.set_tracks([Length.cells(1), Length.cells(3), Length.fill(), Length.cells(1)])

    def _select(self, key):
        if command := self.commands.get(key):
            self.close(command)

    def back(self):
        self.close(None)
