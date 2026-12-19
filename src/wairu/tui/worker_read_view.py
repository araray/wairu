"""Read-only AVUI view of one worker's delivered file evidence."""

from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.text import text_width
from avui.widget import WidgetConfig
from avui.widgets import (
    Dialog,
    ListSelectionMode,
    ListView,
    Stack,
    TextBuffer,
    TextBufferConfig,
    TextView,
    TextWrap,
)

from wairu.sessions.swarm_reads import read_confirmation_label, safe_worker_read_text


def format_worker_read(report):
    receipt = report["receipt"]
    lines = [
        f"Read #{receipt['sequence']} · worker {receipt['member']} · generation {receipt['generation']}",
        f"{receipt['source']} · lines {receipt['first']} to {receipt['last']}",
    ]
    if source := receipt.get("committed_source"):
        lines.extend((f"Git {source['side']} commit {source['commit']}", f"Git blob {source['blob']}"))
    lines.append(f"Delivery · {read_confirmation_label(receipt)}")
    if confirmation := receipt["confirmation"]:
        lines.append(f"Model · {confirmation.get('configured_instance') or confirmation.get('provider')}/{confirmation.get('model')}")
    if excerpt := report.get("excerpt"):
        lines.append(f"Council grant · lines {excerpt[0]} to {excerpt[1]}")
    if report["lines"] is not None:
        label = "Verified from the sealed passage" if report["status"] == "verified_sealed_passage" else "Verified native read"
        lines.extend(("", label, "", *report["lines"]))
    elif report["status"] == "unconfirmed":
        lines.extend(("", "Delivery was not confirmed."))
    else:
        lines.extend(("", "Historical display rows are unavailable for this receipt."))
    lines.extend(("", f"Read ID {receipt['id']}", f"File revision {receipt['revision']}"))
    return safe_worker_read_text("\n".join(lines))


class _ReadList(ListView):
    def __init__(self, select):
        super().__init__(WidgetConfig("worker-read-list", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.select_read = select

    def activate_cursor(self):
        return self.cursor_key is not None and self.select_read(self.cursor_key)


def _read_list_label(row):
    parts = [f"#{row['sequence']}"]
    if source := row.get("committed_source"):
        parts.append(f"{source['side']} {source['commit'][:12]}")
    return safe_worker_read_text(" · ".join([*parts, row["source"], row["delivery"]]))


class WorkerReadDialog(Dialog):
    def __init__(self, select=None, move=None, stage=None):
        super().__init__(WidgetConfig("worker-file-evidence"))
        self.set_auto_open(False)
        self.set_dismiss_policy("dismiss")
        self.set_close_callback(self._closed)
        self.move = move
        self.stage = stage
        self.handlers = {}
        self.list = _ReadList(select) if select else None
        self.text = TextView(WidgetConfig("worker-read-body", focusable=True, tab_index=2),
                             TextBuffer(TextBufferConfig(max_lines=8192, max_line_bytes=65536)))
        self.text.set_wrap(TextWrap.CHAR)
        self.text.set_selectable(True)
        self.panel = Stack(*([self.list, self.text] if self.list is not None else [self.text]))
        self.set_body_widget(self.panel)

    def _configure_actions(self, entries=()):
        self.handlers = {index: handler for index, (_, handler) in enumerate(entries, 1)}
        self.set_actions([{"label": "Close", "role": "default"}] + [{"label": label} for label, _ in entries])

    def _closed(self, result):
        if result.reason == "action" and (handler := self.handlers.get(result.action_index)):
            handler()

    def display_page(self, page, before):
        actions = []
        if (older := page["next_before"]) is not None:
            actions.append(("Older", partial(self.move, older)))
        if before is not None:
            actions.append(("Latest", partial(self.move, None)))
        self._configure_actions(actions)
        self.set_title(f"Worker {page['member']} · file reads")
        rows = page["reads"]
        labels = [{"id": row["id"], "label": _read_list_label(row)} for row in rows]
        empty = "No file reads recorded for this worker"
        self.set_body(max((item["label"] for item in labels), key=text_width, default=empty))
        self.list.model.replace_all(labels)
        self.text.set_text("" if rows else empty)
        self.list.set_visibility(Visibility.VISIBLE if rows else Visibility.HIDDEN)
        self.text.set_visibility(Visibility.HIDDEN if rows else Visibility.VISIBLE)
        self.panel.set_tracks([Length.fill(), Length.cells(0)] if rows else [Length.cells(0), Length.fill()])
        self.list.move_cursor_edge(False)
        self.open()
        if rows and self.list.tree is not None:
            self.list.tree.focus_manager.request_focus(self.list, "worker-reads")

    def display_read(self, report, *, before=None):
        actions = [("Reads", partial(self.move, before))] if self.move else []
        title = "Worker file read"
        if report.get("results_audience") == "owner":
            title += " · Owner only"
        elif self.stage is not None and report["status"] == "verified" and report["lines"]:
            actions.append(("Quote", partial(self._stage_read, report)))
            title += " · Quote adds to draft"
        self._configure_actions(actions)
        self.set_title(title)
        content = format_worker_read(report)
        self.set_body(max(content.splitlines(), key=text_width))
        if self.list is not None:
            self.list.set_visibility(Visibility.HIDDEN)
            self.panel.set_tracks([Length.cells(0), Length.fill()])
        self.text.set_visibility(Visibility.VISIBLE)
        self.text.set_text(content)
        self.text.scroll_to_line(0)
        self.open()
        if self.text.tree is not None:
            self.text.tree.focus_manager.request_focus(self.text, "worker-read")

    def _stage_read(self, report):
        if problem := self.stage(report):
            self.set_title(problem)
            self.open()
            if self.text.tree is not None:
                self.text.tree.focus_manager.request_focus(self.text, "worker-read")

    def display_error(self, message):
        self._configure_actions()
        self.set_title("Worker read unavailable")
        self.set_body(message)
        self.text.set_text(message)
        self.text.set_visibility(Visibility.VISIBLE)
        self.open()
