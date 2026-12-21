"""Live selection of the built-in AVUI palettes."""

import asyncio
from dataclasses import dataclass

from avui import LifecycleError
from avui.layout import Length
from avui.render import Attr, Color
from avui.style import ClassRule, ColorRef, StylePatch, Theme, compile_theme
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack

from wairu.repl.appearance import (
    NEXT_THEMES,
    THEME_NAMES,
    parse_theme_command,
    profile_motion,
    profile_theme,
    save_theme,
)
from wairu.tui.views.design import VIEWS


@dataclass(frozen=True)
class Palette:
    text: str
    background: str
    accent: str
    secondary: str
    error: str


_PALETTES = {
    "dark": Palette("e5ecf2", "141c24", "8cd1ee", "acbdcd", "ffaaaa"),
    "light": Palette("1c2a38", "f3f6f9", "005d78", "425b6b", "981f27"),
    "high-contrast": Palette("ffffff", "000000", "57ffff", "ffec72", "ff9b9b"),
}
_LABELS = {
    "terminal": "Terminal defaults",
    "dark": "Dark",
    "light": "Light",
    "high-contrast": "High contrast",
}


def _color(value):
    return ColorRef(color=Color.rgb(*bytes.fromhex(value)))


def _palette_theme(app, name):
    if name == "terminal":
        return app.registries.default_theme
    palette = VIEWS.get(name) or _PALETTES[name]
    emphasis = StylePatch(fg=_color(palette.accent), attrs=Attr.BOLD)
    detail = StylePatch(fg=_color(palette.secondary))
    error = StylePatch(fg=_color(palette.error), attrs=Attr.BOLD)
    parts = (
        ("role-user", emphasis),
        ("role-tool", detail),
        ("role-system", detail),
        ("status-streaming", emphasis),
        ("status-failed", error),
    )
    rules = []
    if name in VIEWS:
        alternate = StylePatch(fg=_color(palette.alternate), attrs=Attr.BOLD)
        inset = StylePatch(bg=_color(palette.inset))
        cursor = StylePatch(
            fg=_color(palette.background), bg=_color(palette.accent), attrs=Attr.BOLD
        )
        rules.extend(
            (
                ClassRule("agent-composer", inset),
                ClassRule("next-input", inset),
                ClassRule("listbox", parts=(("cursor", cursor), ("match", alternate))),
                ClassRule("next-progress", parts=(
                    ("accent", emphasis), ("error", error), ("done", alternate), ("muted", detail),
                )),
                ClassRule("next-hints", alternate),
                ClassRule("next-activity", emphasis),
            )
        )
        parts += (("role-assistant", alternate), ("status-interrupted-gap", error))
    rules.append(ClassRule("agent-transcript", parts=parts))
    theme = Theme(
        name=f"wairu-{name}",
        version="1",
        defaults=StylePatch(fg=_color(palette.text), bg=_color(palette.background)),
        class_rules=rules,
    )
    result = compile_theme(theme)
    if result.theme is None:
        raise ValueError("The installed AVUI cannot compile this palette")
    return result.theme


class ThemeController:
    def __init__(self, app, config_path, *, next_profile=False):
        self.app, self.config_path = app, config_path
        self.current = "terminal"
        self._compiled = {}
        self.next_profile = next_profile
        self.names = NEXT_THEMES if next_profile else THEME_NAMES
        self.motion = next_profile and profile_motion(config_path)
        self.on_preview = None
        preferred = profile_theme(config_path, next_profile=next_profile)
        if preferred != "terminal" and self.available:
            self.preview(preferred)
            self.current = preferred

    @property
    def available(self):
        return callable(getattr(self.app, "set_theme", None))

    def _compiled_theme(self, name):
        if not self.available:
            raise ValueError("The installed AVUI lacks live theme support")
        if name not in self._compiled:
            self._compiled[name] = _palette_theme(self.app, name)
        return self._compiled[name]

    def preview(self, name):
        self.app.set_theme(self._compiled_theme(name))
        if self.on_preview is not None:
            self.on_preview(name, self.motion)

    def cycle(self):
        """Change only the presentation, including in nested views with held input."""
        names = tuple(VIEWS)
        index = names.index(self.current) + 1 if self.current in names else 0
        target = names[index % len(names)]
        self.preview(target)
        self.current = target

    async def select(self, name, *, persist=False):
        motion = self.next_profile and name in ("motion on", "motion off")
        target = self.current if motion else name
        self._compiled_theme(target)  # Check compatibility before a durable write.
        saved = None
        if persist:
            saved = await asyncio.to_thread(
                save_theme, self.config_path, name, next_profile=self.next_profile
            )
        if motion:
            self.motion = name == "motion on"
        self.preview(target)
        self.current = target
        return f"Theme {name}" + (f" · saved to {saved}" if saved else " · this terminal")

    def report(self, *, listing=False):
        if listing:
            return "Themes · " + " · ".join(
                name + (" (current)" if name == self.current else "") for name in self.names
            )
        preferred = profile_theme(self.config_path, next_profile=self.next_profile)
        summary = f"Theme {self.current} · profile {preferred}"
        if self.next_profile:
            summary += " · motion " + ("on" if self.motion else "off")
        return summary

    async def command(self, arguments, open_picker):
        action, persist = parse_theme_command(arguments, next_profile=self.next_profile)
        if action == "pick":
            if not self.available:
                raise ValueError("The installed AVUI lacks live theme support")
            open_picker()
            return None
        if action in {"list", "status"}:
            return self.report(listing=action == "list")
        return await self.select(action, persist=persist)


class ThemePicker(Stack):
    def __init__(self, controller, close):
        self.controller, self.close = controller, close
        self.choices = ListView(WidgetConfig("theme-choices", tab_index=1))
        self.choices.set_selection_mode(ListSelectionMode.NONE)
        self.choices.model.replace_all(
            [
                {"id": name, "label": VIEWS[name].label if name in VIEWS else _LABELS[name]}
                for name in controller.names
            ]
        )
        self.choices.move_cursor_edge(False)
        self.choices.move_cursor(controller.names.index(controller.current))
        self.hint = Label("↑/↓ preview · Enter use · S save · Esc restore")
        self.handlers = ()
        self.router = None
        self.pending = None
        super().__init__(Label("Terminal theme"), self.choices, self.hint, id="theme-picker")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(
            self.router.add_handler(self, name, self._key, capture=True)
            for name in ("input.key.pressed", "input.text")
        )

    def on_unmount(self):
        for handler in self.handlers:
            self.router.remove_handler(handler)
        self.handlers = ()
        self.router = None
        super().on_unmount()

    def restore(self):
        if self.pending is None:
            self.controller.preview(self.controller.current)
            self.close(self, None)

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key", "")
        if key not in {"Up", "Down", "Home", "End", "Enter", "s", "S", "Escape", "Esc"}:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if self.pending is not None:
            return
        if key in {"Escape", "Esc"}:
            asyncio.get_running_loop().call_soon(self.restore)
        elif key in {"Enter", "s", "S"}:
            self.pending = asyncio.create_task(self._select(persist=key != "Enter"))
        else:
            if key in {"Home", "End"}:
                self.choices.move_cursor_edge(key == "End")
            else:
                self.choices.move_cursor(-1 if key == "Up" else 1)
            self.controller.preview(self.controller.names[self.choices.cursor_row])

    async def _select(self, *, persist):
        try:
            text = await self.controller.select(
                self.controller.names[self.choices.cursor_row], persist=persist
            )
        except (OSError, ValueError, LifecycleError) as exc:
            if self.mounted:
                self.hint.set_text(str(exc))
        else:
            if self.mounted:
                self.close(self, text)
        finally:
            self.pending = None
