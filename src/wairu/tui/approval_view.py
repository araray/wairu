"""Inspect one pending tool proposal in the terminal."""

import asyncio
from os import sep
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextView, TextWrap

from wairu.host.job_access import plain_output


def _shorten_diff_paths(model, workspace):
    if workspace is None:
        return
    root = str(Path(workspace)).lstrip("/").rstrip("/\\")
    if not root:
        return
    for hunk in model.hunks:
        hunk.old_path = hunk.old_path.removeprefix(f"a/{root}{sep}")
        hunk.new_path = hunk.new_path.removeprefix(f"b/{root}{sep}")


def _diff_view(diff, workspace):
    if not isinstance(diff, str):
        return None
    # AVUI skips preambles before the first hunk. Keep the raw review when
    # that preamble carries operations such as an empty-file change or a move.
    if not diff.removeprefix("new file\n").startswith("--- "):
        return None
    try:
        from avui.widgets import AgentDiffModel, AgentDiffView
    except ImportError:
        return None

    model = AgentDiffModel()
    try:
        model.load_unified(plain_output(diff), "approval-review", "pending-approval")
    except ValueError:
        return None
    if not model.retained_hunks or model.truncated or any(
        sum(line.old_line is not None for line in hunk.lines) != hunk.old_count
        or sum(line.new_line is not None for line in hunk.lines) != hunk.new_count
        for hunk in model.hunks
    ):
        return None
    _shorten_diff_paths(model, workspace)
    view = AgentDiffView(WidgetConfig("approval-diff"), model)
    view.inline_view.set_wrap(TextWrap.CHAR)
    return view


class ApprovalView(Stack):
    def __init__(self, title, details, close, *, diff=None, workspace=None, decide=None, remember=None):
        self.details = TextView(WidgetConfig("approval-details", focusable=True))
        self.details.set_text(plain_output(details))
        self.details.set_wrap(TextWrap.CHAR)
        self.details.set_selectable(True)
        self.diff_view = _diff_view(diff, workspace)
        self.showing_diff = self.diff_view is not None
        keys = "Alt+A allow · Alt+D deny" if decide else "Read-only"
        self.hint = Label(f"{keys} · Alt+M allow + remember (1h)" if remember else keys)
        self.navigation = Label("PgUp/PgDn scroll · Esc back")
        body = [self.diff_view, self.details] if self.diff_view else [self.details]
        super().__init__(Label(plain_output(title)), *body, self.hint, self.navigation, id="approval-review")
        self._display()
        self.close = close
        self.decide = decide
        self.remember = remember
        self.task = None
        self._router = None
        self._handler = None

    @property
    def review_focus(self):
        return self.diff_view if self.showing_diff else self.details

    def _display(self):
        tracks = [Length.fill()]
        if self.diff_view is not None:
            self.diff_view.set_visibility(Visibility.VISIBLE if self.showing_diff else Visibility.HIDDEN)
            self.details.set_visibility(Visibility.HIDDEN if self.showing_diff else Visibility.VISIBLE)
            tracks = [Length.fill() if self.showing_diff else Length.cells(0),
                      Length.cells(0) if self.showing_diff else Length.fill()]
            self.navigation.set_text("Tab details · ←/→ hunks · PgUp/PgDn scroll · Esc back" if self.showing_diff
                                     else "Tab diff · PgUp/PgDn scroll · Esc back")
        self.set_tracks([Length.cells(1), *tracks, Length.cells(1), Length.cells(1)])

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
        toggle = self.diff_view is not None and key in ("Tab", "Shift+Tab")
        navigate = self.showing_diff and key in ("Left", "Right", "Up", "Down", "PageUp", "PageDown")
        decision = ((key in ("Alt+A", "Alt+D") and self.decide is not None)
                    or (key == "Alt+M" and self.remember is not None))
        if key not in ("Esc", "Escape") and not (decision or toggle or navigate):
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if self.task is not None or (payload.get("repeat") and not navigate):
            return
        if toggle:
            self.showing_diff = not self.showing_diff
            self._display()
            self.tree.focus_manager.request_focus(self.review_focus, "toggle-approval-details")
        elif navigate:
            if key in ("Left", "Right"):
                (self.diff_view.previous_hunk if key == "Left" else self.diff_view.next_hunk)()
            elif key in ("PageUp", "PageDown"):
                self.diff_view.scroll_pages(-1 if key == "PageUp" else 1)
            else:
                self.diff_view.scroll_rows(-1 if key == "Up" else 1)
        elif decision:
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
