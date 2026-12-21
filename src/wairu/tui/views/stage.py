"""Responsive, non-interactive AVUI chrome around a single persistent workspace."""

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby

from avui.core import Point, Rect, Size
from avui.layout import EllipsisPlacement
from avui.render import Attr, Color, Style
from avui.widget import InvalidationClass, Widget
from avui.widgets import PREFERRED_NOTIFICATION_WIDTH, Stack
from avui.widgets.text import display_width, ellipsize

from . import artwork
from .design import SCREENS, VIEWS


@dataclass(frozen=True)
class Layout:
    workspace: Rect
    heading: Rect = field(default_factory=Rect)
    art: Rect = field(default_factory=Rect)
    welcome: Rect = field(default_factory=Rect)


def _rect(x, y, w, h):
    return Rect(Point(x, y), Size(w, h))


def arrange(frame, name, screen):
    """Allocate only surplus space. Never shrink a small inspector for artwork."""
    view = VIEWS.get(name)
    w, h = frame.size.width, frame.size.height
    if view is None or w < 64 or h < 22:
        return Layout(frame)
    x, y = frame.origin.x, frame.origin.y
    heading = _rect(x, y, w, 1)
    y += 1
    h -= 1
    art = welcome = Rect()
    opening = screen == SCREENS["home"]
    if view.dock == "top" and w >= 100 and h >= 28:
        full = view.banner_rows
        rows = min(h - 24, full if opening or screen == SCREENS["theme-picker"] else min(full, 7))
        art = _rect(x, y, w, rows)
        h -= rows
        y += rows
    elif view.dock != "top" and w >= 116 and h >= 26:
        side = 36
        w -= side
        art = _rect(x if view.dock == "left" else x + w, y, side, h)
        if view.dock == "left":
            x += side
    if opening:
        # Empty transcript only. The welcome is removed on the first block.
        rows = 9 if h >= 24 else 6
        welcome = _rect(x, y, w, rows)
        h -= rows
        y += rows
    return Layout(_rect(x, y, w, h), heading, art, welcome)


@lru_cache(maxsize=1024)
def _style(fg, bg, bold=False):
    return Style(
        Color.rgb(*bytes.fromhex(fg)),
        Color.rgb(*bytes.fromhex(bg)),
        Attr.BOLD if bold else Attr.NONE,
    )


def _text(painter, rect, x, y, text, fg, bg, bold=False, *, width=None):
    cells = rect.size.width - x
    if width is not None:
        cells = min(cells, width)
    if not (0 <= y < rect.size.height and x >= 0 and cells > 0):
        return
    value = ellipsize(text, cells, EllipsisPlacement.END)
    painter.write_text(Point(rect.origin.x + x, rect.origin.y + y), value, _style(fg, bg, bold))


@lru_cache(maxsize=96)
def _pixels(name, pose):
    view = VIEWS[name]
    assert view.illustration is not None
    return view.illustration(pose * view.tick_ms / view.period_ms)


def _picture(painter, area, pic, background, *, x=0, y=0, width=None, height=None):
    """A pair of vertical pixels shares one upper-half-block cell. Batch equal runs."""
    width = width or pic.w
    height = height or (pic.h + 1) // 2
    # Resize only the landscape. The fixed strip is vertically centered and
    # cropped, so every stroke survives even in the four-row chat banner.
    fixed = min(pic.fixed_left, width)
    columns = range(fixed, width)
    source = [fixed + (i - fixed) * (pic.w - fixed) // (width - fixed) for i in columns]

    def scanline(y):
        row = pic.arr[y * pic.h // (height * 2)]
        free = [row[i] for i in source]
        if not fixed:
            return free
        native_y = y + (pic.h - height * 2) // 2
        left = pic.arr[native_y][:fixed] if 0 <= native_y < pic.h else [None] * fixed
        return left + free

    for j in range(height):
        pairs = (
            (fg or background, bg or background)
            for fg, bg in zip(scanline(2 * j), scanline(2 * j + 1), strict=True)
        )
        column = area.origin.x + x
        for (fg, bg), run in groupby(pairs):
            count = sum(1 for _ in run)
            if fg != background or bg != background:
                painter.write_text(
                    Point(column, area.origin.y + y + j),
                    (" " if fg == bg else "▀") * count,
                    _style(fg, bg),
                )
            column += count


class Scene(Widget):
    """All timers belong to the mounted AVUI widget scope."""

    def __init__(self, snapshot):
        super().__init__(id="next-scene")
        self.snapshot = snapshot
        self.name = "terminal"
        self.motion = False
        self._paused = False
        self._start = 0
        self.timer = 0
        self.pose = 0

    def configure(self, name, motion):
        if (name, motion) != (self.name, self.motion):
            self._stop()
            self.name, self.motion = name, motion
            self.pose = 0

    def _stop(self):
        if self.timer:
            self.tree.scheduler.cancel(self.timer)
            self.timer = 0

    def _sync(self):
        scheduler = self.tree.scheduler if self.mounted else None
        if (
            not scheduler
            or self._paused
            or not self.motion
            or scheduler.reduced_motion
            or self.name not in VIEWS
            or not self.content_rect.size.width
        ):
            self._stop()
            self.pose = 0
        elif not self.timer:
            self._start = scheduler.now_ms
            self.timer = scheduler.call_every(
                VIEWS[self.name].tick_ms, self._tick, self.widget_scope
            )

    def _tick(self):
        if not self.timer:
            return
        view = VIEWS[self.name]
        elapsed = (self.tree.scheduler.now_ms - self._start) % view.period_ms
        pose = elapsed // view.tick_ms
        if pose != self.pose:
            self.pose = pose
            self.mark_content_paint_invalidated()

    def on_arrange(self, context, content):
        self._sync()

    def on_suspend(self):
        self._paused = True
        self._stop()

    def on_resume(self):
        self._paused = False
        self._sync()

    def on_reduced_motion_changed(self, enabled):
        self._sync()
        self.mark_content_paint_invalidated()

    def on_unmount(self):
        self._stop()

    def on_paint(self, painter):
        area = self.content_rect
        w, h = area.size.width, area.size.height
        if not w or not h or self.name not in VIEWS:
            return
        view = VIEWS[self.name]
        if view.dock == "top":
            bg = view.sky or view.background
            painter.fill(area, _style(view.text, bg))
            width = min(120, w)
            _picture(
                painter,
                area,
                _pixels(self.name, self.pose),
                bg,
                x=(w - width) // 2,
                width=width,
                height=h,
            )
            return
        bg = view.inset
        painter.fill(area, _style(view.text, bg))
        facts = self.snapshot()
        pattern = facts.screen.pattern
        if view.illustration is not None:
            _picture(
                painter, area, _pixels(self.name, self.pose), bg, x=2, y=1, width=32, height=14
            )
            _text(painter, area, 2, 16, view.caption, view.alternate, bg, True, width=32)
        else:
            # The field guide is ornamental. A roster replaces it with actual
            # member numbers and states, including the current cursor page.
            roster = facts.members
            section = "SWARM" if roster else "FIELD GUIDE"
            title = f"{self.name.upper()}    /    {section}"
            _text(painter, area, 2, 1, title, view.alternate, bg, True)
            for slot in range(len(roster) if roster else 4):
                member = roster[slot] if roster else None
                index = ((member.number - 1) if member else (pattern.bird + slot)) % len(
                    artwork.birds
                )
                x, y = 1 + 17 * (slot % 2), 3 + 8 * (slot // 2)
                focus = member.focused if member else slot == 0
                hop = int(focus and self.pose in (24, 25, 28))
                _picture(painter, area, artwork.bird(index), bg, x=x, y=y - hop)
                if member:
                    prefix = ">" if member.focused else " "
                    _text(
                        painter,
                        area,
                        x,
                        y + 6,
                        f"{prefix}{member.number} {member.state}",
                        artwork.inks[index],
                        bg,
                        True,
                        width=16,
                    )
                else:
                    _text(
                        painter,
                        area,
                        x + 2,
                        y + 6,
                        artwork.birds[index],
                        artwork.inks[index],
                        bg,
                        True,
                    )
        if h >= 31 and facts.detail:
            _text(painter, area, 2, h - 9, facts.detail, view.alternate, bg, True, width=32)
        _text(painter, area, 2, h - 7, "─" * 32, view.secondary, bg)
        _text(painter, area, 2, h - 6, facts.screen.title.upper(), view.accent, bg, True)
        _text(painter, area, 2, h - 4, pattern.name, view.text, bg, True)
        _text(painter, area, 2, h - 3, pattern.cue, view.secondary, bg)


class Stage(Stack):
    """Arrange the same focus subtree on every theme change and terminal resize."""

    def __init__(self, workspace, controller, snapshot):
        self.workspace = workspace
        self.snapshot = snapshot
        self.scene = Scene(snapshot)
        super().__init__(self.scene, workspace, id="next-stage")
        self.layout = Layout(Rect())
        self._last_context = None
        controller.on_preview = self.present
        self.present(controller.current, controller.motion)

    def refresh_context(self):
        # A ListView cursor change can invalidate just its own rows. The
        # heading, progress cells and margin share that selection, even
        # when animation is disabled.
        facts = self.snapshot()
        if facts != self._last_context:
            self._last_context = facts
            self.mark_invalidated(InvalidationClass.PAINT)

    def present(self, name, motion):
        self.scene.configure(name, motion)
        self.mark_invalidated(InvalidationClass.ARRANGE)

    def on_arrange(self, context, content):
        screen = self.snapshot().screen
        self.layout = arrange(content, self.scene.name, screen)
        self.scene.layout_node().arrange(context, self.layout.art)
        self.workspace.layout_node().arrange(context, self.layout.workspace)

    def on_paint(self, painter):
        rect = self.layout.heading
        w = rect.size.width
        if not w or self.scene.name not in VIEWS:
            return
        view = VIEWS[self.scene.name]
        facts = self.snapshot()
        painter.fill(rect, _style(view.text, view.inset))
        # AVUI overlays anchor at the top right. Leave their whole width
        # free, even when a second notice is waiting behind the first.
        if facts.notices:
            w -= PREFERRED_NOTIFICATION_WIDTH
            if w < 46:
                _text(
                    painter,
                    rect,
                    0,
                    0,
                    f" {self.scene.name.upper()} / {facts.screen.title} ",
                    view.background,
                    view.accent,
                    True,
                    width=w,
                )
                return
        title = f" WAIRU NEXT   /   {self.scene.name.upper()} "
        _text(painter, rect, 0, 0, title, view.background, view.accent, True)
        x = len(title) + 2
        state = "" if facts.notices else (facts.state or "Alt+V views")
        _text(
            painter,
            rect,
            x,
            0,
            facts.screen.title,
            view.text,
            view.inset,
            True,
            width=w - x - len(state) - 3,
        )
        x += display_width(facts.screen.title) + 3
        right = w - len(state) - 2
        if state:
            _text(painter, rect, right, 0, state, view.alternate, view.inset, True)
        if facts.detail and right > x + len(facts.detail) + 10:
            right -= len(facts.detail) + 4
            _text(painter, rect, right, 0, facts.detail, view.accent, view.inset)
        if right > x + 8:
            _text(painter, rect, x, 0, facts.route, view.secondary, view.inset, width=right - x - 2)
        if self.layout.welcome.size.height and facts.screen == SCREENS["home"]:
            self._welcome(painter, view)

    def _welcome(self, painter, view):
        area = self.layout.welcome
        wide = area.size.height >= 9
        left = max(2, (area.size.width - 80) // 2)
        bg = view.background
        _text(painter, area, left, 1, "Where do you want to start?", view.text, bg, True)
        rows = (
            ("/sessions", "Resume a conversation", "F6", "Choose a model"),
            ("/swarm", "Coordinate workers", "F3", "Build a council"),
            ("Alt+U", "Inspect usage", "Alt+K", "Browse commands"),
        )
        for i, (a, b, c, d) in enumerate(rows):
            row = 3 + i * (2 if wide else 1)
            half = area.size.width // 2
            _text(painter, area, left, row, a, view.accent, bg, True)
            _text(painter, area, left + 11, row, b, view.text, bg, width=half - left - 12)
            _text(painter, area, half, row, c, view.alternate, bg, True)
            _text(painter, area, half + 7, row, d, view.text, bg)
