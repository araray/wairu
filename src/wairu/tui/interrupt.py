"""Keyboard interrupt and confirmation shared by the AVUI terminals."""

from time import monotonic

from avui.commands import KeyBinding, KeymapLayer
from avui.core import Point, Rect
from avui.input import make_chord
from avui.layout import Length
from avui.render import ColorKind
from avui.widget import WidgetConfig
from avui.widgets import Dialog, Stack


class InterruptSurface(Stack):
    def __init__(self, content, *, interrupt, notice, quit_terminal, review_approval=None):
        self._interrupt = interrupt
        self._notice = notice
        self._quit_terminal = quit_terminal
        self._review_approval = review_approval
        self._last_interrupt = None
        self._bindings = []
        self.confirmation = Dialog(WidgetConfig("terminal-quit-confirmation"))
        self.confirmation.set_auto_open(False)
        self.confirmation.set_dismiss_policy("dismiss")
        self.confirmation.set_title("Quit Wairu?")
        self.confirmation.set_body("Close this terminal session?")
        self.confirmation.set_actions([
            {"label": "Stay", "role": "cancel"},
            {"label": "Quit", "variant": "primary"},
        ])
        self.confirmation.set_close_callback(self._closed_confirmation)
        super().__init__(content, self.confirmation, id="terminal-interrupt-surface")
        self.set_tracks([Length.fill(), Length.cells(0)])

    def on_mount(self):
        super().on_mount()
        if self.tree is not None and self.tree.router is not None:
            keymap = self.tree.router.keymap
            shortcuts = [("C", "ctrl", self._interrupt_key), ("\\", "ctrl", self._quit_key)]
            if self._review_approval is not None:
                shortcuts.append(("R", "alt", self._approval_key))
            for key, modifier, action in shortcuts:
                binding = keymap.add_binding_tracked(KeyBinding(
                    KeymapLayer.APPLICATION, make_chord(key, (modifier,)), action=action, provenance="wairu",
                ))
                if binding is not None:
                    self._bindings.append(binding)

    def on_unmount(self):
        for binding in self._bindings:
            self.tree.router.keymap.remove_binding(binding)
        self._bindings.clear()
        super().on_unmount()

    def on_paint(self, painter):
        style = self.resolved_style()
        if style.bg is not None and style.bg.kind is not ColorKind.DEFAULT:
            painter.fill(Rect(Point(), self.content_rect.size), style)

    def _interrupt_key(self, context):
        if getattr(context.focused, "has_selection", False):
            return False
        if self.confirmation.is_open:
            return True
        now = monotonic()
        if self._last_interrupt is not None and now - self._last_interrupt <= 1:
            return self._quit_key(context)
        self._last_interrupt = now
        if not self._interrupt():
            self._notice("Nothing to interrupt. Press Ctrl+C again within one second to confirm quitting.")
        return True

    def _quit_key(self, _context):
        self._last_interrupt = None
        self.confirmation.open()
        return True

    def _approval_key(self, context):
        return not self.confirmation.is_open and self._review_approval(context.focused)

    def _closed_confirmation(self, result):
        if result.action_index == 1:
            self._quit_terminal()
