"""NEXT appearance changes must preserve the same active operation and its owner."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend, HeadlessConfig
from avui.core import Point, Rect, Size
from avui.runtime import EventEmitter, VirtualClock

from tests.fixtures.interaction import wait_for
from tests.unit.test_avui_app import ReviewSession
from wairu.repl.appearance import NEXT_VIEWS, profile_motion, profile_theme
from wairu.tui.avui_app import WairuAvui
from wairu.tui.council_history import CouncilHistory
from wairu.tui.swarm_picker import SwarmPicker
from wairu.tui.views import artwork
from wairu.tui.views.design import SCREENS, VIEWS
from wairu.tui.views.stage import arrange


def test_catalogue_and_geometry():
    assert tuple(VIEWS) == NEXT_VIEWS
    assert len({screen.pattern for screen in SCREENS.values()}) == 16
    for name in VIEWS:
        for screen in SCREENS.values():
            for width, height in [(1, 1), (63, 24), (80, 24), (116, 27), (120, 36), (160, 48)]:
                frame = Rect(Point(7, 4), Size(width, height))
                plan = arrange(frame, name, screen)
                if width < 64:
                    assert plan.workspace == frame
                regions = [plan.workspace, plan.heading, plan.art, plan.welcome]
                assert sum(r.size.width * r.size.height for r in regions) == width * height
                for i, rect in enumerate(regions):
                    if not rect.size.width:
                        continue
                    assert frame.contains_point(rect.origin)
                    assert rect.right <= frame.right and rect.bottom <= frame.bottom
                    for other in regions[:i]:
                        assert (rect.right <= other.origin.x or other.right <= rect.origin.x
                                or rect.bottom <= other.origin.y or other.bottom <= rect.origin.y)


def test_optic_rotates_behind_tower_and_catches_water():
    back, front = artwork.farol(.25), artwork.farol(.75)
    assert back.arr[23:] == artwork.lamp_image().arr[23:]
    assert front.arr[23:] != back.arr[23:]
    assert artwork.farol(0).arr != artwork.farol(.5).arr
    assert artwork.minuano(0).arr != artwork.minuano(.25).arr
    assert artwork.cais(0).arr != artwork.cais(.5).arr
    assert len({str(artwork.bird(i).arr) for i in range(8)}) == 8


class Session(ReviewSession):
    next_profile = True
    provider = "sul"
    model = "coder"

    def __init__(self, path):
        self.config_path = path

    def get_transcript(self):
        return []


def terminal(path):
    backend = HeadlessBackend(HeadlessConfig(Size(120, 36)))
    host = WairuAvui(Session(path), backend)
    emitter = EventEmitter(lambda: 1, VirtualClock(), "appearance")

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key}))

    return host, backend, press


async def test_alt_v_cycles_inside_real_inspectors_without_moving_selection(tmp_path):
    host, backend, press = terminal(tmp_path / "prefs.toml")
    task = asyncio.create_task(host.run(draft="Review the crossing"))
    actions = []
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        swarm = SwarmPicker([
            SimpleNamespace(label=name, detail="Read-only work", problem=None)
            for name in ("Arara", "Tucano", "Caturrita")
        ], (), actions.append)
        council = CouncilHistory(
            {"decisions": [{"id": str(i), "state": "sealed", "question_preview": title}
                           for i, title in enumerate(("Verify scope", "Review timing"))], "next_before": None},
            scope="current session", read_page=None, read_memo=None, compare=None,
            add_to_draft=None, close=None,
        )
        for panel, title in ((swarm, "Swarm workers"), (council, "Council history")):
            host._mount_view(panel, panel.selection)
            panel.selection.move_cursor(1)
            await wait_for(lambda: title in backend.plain_text())
            for name in ("farol", "revoada", "cais", "minuano"):
                press("Alt+V")
                await wait_for(lambda: name.upper() in backend.plain_text())
                assert host.surface.tree.focused_widget is panel.selection
                assert panel.selection.cursor_row == 1
                assert host.composer.value == "Review the crossing"
                assert host.theme.current == name
            host._unmount_view(panel)
        assert actions == []
        assert not host.session.config_path.exists()
    finally:
        host.app.stop(reason="test complete")
        await task
    assert not host.stage.scene.timer


async def test_preview_motion_resize_and_an_unanswered_request(tmp_path):
    profile = tmp_path / "prefs.toml"
    host, backend, press = terminal(profile)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Where do you want" in backend.plain_text())
        scene = host.stage.scene
        await wait_for(lambda: scene.pose != 0)
        scene.tree.scheduler.set_reduced_motion(True)
        await wait_for(lambda: not scene.timer)
        scene.tree.scheduler.set_reduced_motion(False)
        await wait_for(lambda: scene.timer)
        await host.theme.select("motion off", persist=True)
        await wait_for(lambda: not scene.timer)
        assert not profile_motion(profile)
        host.composer.set_text("source.py")
        assert host.composer.submit()
        await wait_for(lambda: "Alt+R review" in backend.plain_text())
        pending = host.pending
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text("/theme")
        assert host.composer.submit()
        await wait_for(lambda: "Terminal theme" in backend.plain_text())
        press("Down")
        await wait_for(lambda: "FAROL" in backend.plain_text())
        assert host.theme.current == "minuano"
        press("Esc")
        await wait_for(lambda: host.theme_picker is None and "MINUANO" in backend.plain_text())
        assert profile_theme(profile, next_profile=True) == "minuano"
        host.composer.set_text("unsent text")
        host._open_approval_view(pending)
        await wait_for(lambda: "Review approval" in backend.plain_text())
        focus = host.surface.tree.focused_widget
        for size, name in zip((Size(80, 24), Size(58, 20), Size(120, 36)), ("farol", "revoada", "cais")):
            backend.resize(size)
            await wait_for(lambda: host.stage.content_rect.size == size and "source.py" in backend.plain_text())
            press("Alt+V")
            await wait_for(lambda: host.stage.scene.name == name)
            assert host.pending is pending and not pending.done()
            assert host.surface.tree.focused_widget is focus
            assert host.composer.value == "unsent text"
        assert not scene.timer
        pending.set_result(False)
        await wait_for(lambda: "Denied." in backend.plain_text())
        assert "Approved." not in backend.plain_text()
    finally:
        host.app.stop(reason="test complete")
        await run

