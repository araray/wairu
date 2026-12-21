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
                        assert (
                            rect.right <= other.origin.x
                            or other.right <= rect.origin.x
                            or rect.bottom <= other.origin.y
                            or other.bottom <= rect.origin.y
                        )


def test_new_banner_uses_registered_geometry_and_timing(monkeypatch):
    from dataclasses import replace

    from wairu.tui.views.stage import _pixels

    source = VIEWS["minuano"]
    with pytest.raises(ValueError):
        replace(source, tick_ms=0)
    with pytest.raises(ValueError):
        replace(source, illustration=None)
    with pytest.raises(ValueError):
        replace(source, banner_rows=13)

    def draw(phase):
        assert phase == 0.25
        return artwork.Pixel(120, 12)

    custom = replace(source, banner_rows=6, period_ms=12000, tick_ms=300, illustration=draw)
    monkeypatch.setitem(VIEWS, "serra", custom)
    try:
        assert _pixels("serra", 10).h == 12
        for screen in SCREENS.values():
            frame = Rect(Point(), Size(120, 36))
            assert arrange(frame, "serra", screen).art.size.height == 6
    finally:
        _pixels.cache_clear()


def test_optic_rotates_behind_tower_and_catches_water():
    back, front = artwork.farol(0.25), artwork.farol(0.75)
    assert back.arr[23:] == artwork.lamp_image().arr[23:]
    assert front.arr[23:] != back.arr[23:]
    assert artwork.farol(0).arr != artwork.farol(0.5).arr
    assert artwork.minuano(0).arr != artwork.minuano(0.25).arr
    assert artwork.cais(0).arr != artwork.cais(0.5).arr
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


async def test_new_margin_uses_registered_artwork_and_caption(tmp_path, monkeypatch):
    from dataclasses import replace

    from wairu.tui.views.stage import _pixels

    poses = []

    def draw(phase):
        poses.append(phase)
        return artwork.Pixel(32, 27)

    monkeypatch.setitem(VIEWS, "porto", replace(VIEWS["farol"], illustration=draw, caption="Porto"))
    host, backend, _ = terminal(tmp_path / "prefs.toml")
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        host.stage.present("porto", False)
        await wait_for(lambda: "Porto" in backend.plain_text() and "PORTO" in backend.plain_text())
        assert poses == [0.0]
        assert not host.stage.scene.timer
    finally:
        host.app.stop(reason="test complete")
        await run
        _pixels.cache_clear()


async def test_alt_v_cycles_inside_real_inspectors_without_moving_selection(tmp_path):
    host, backend, press = terminal(tmp_path / "prefs.toml")
    task = asyncio.create_task(host.run(draft="Review the crossing"))
    actions = []
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        swarm = SwarmPicker(
            [
                SimpleNamespace(label=name, detail="Read-only work", problem=None)
                for name in ("Arara", "Tucano", "Caturrita")
            ],
            (),
            actions.append,
        )
        council = CouncilHistory(
            {
                "decisions": [
                    {"id": str(i), "state": "sealed", "question_preview": title}
                    for i, title in enumerate(("Verify scope", "Review timing"))
                ],
                "next_before": None,
            },
            scope="current session",
            read_page=None,
            read_memo=None,
            compare=None,
            add_to_draft=None,
            close=None,
        )
        for panel, title in ((swarm, "Swarm workers"), (council, "Council history")):
            host._mount_view(panel, panel.selection)
            panel.selection.move_cursor(1)
            await wait_for(lambda title=title: title in backend.plain_text())
            for name in ("farol", "revoada", "cais", "minuano"):
                press("Alt+V")
                await wait_for(lambda name=name: name.upper() in backend.plain_text())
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
        for size, name in zip(
            (Size(80, 24), Size(58, 20), Size(120, 36)), ("farol", "revoada", "cais"), strict=True
        ):
            backend.resize(size)
            await wait_for(
                lambda size=size: (
                    host.stage.content_rect.size == size and "source.py" in backend.plain_text()
                )
            )
            press("Alt+V")
            await wait_for(lambda name=name: host.stage.scene.name == name)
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


def sample_roster():
    members = (
        ("Read the public timetable", "completed"),
        ("Check the midnight boundary", "started"),
        ("Review regression cases", "queued"),
        ("Verify the displayed duration", "queued"),
        ("Check the return trip", "queued"),
    )
    nodes = [
        {
            "id": "ferry",
            "parent": None,
            "label": "Crossing review",
            "state": "open",
            "detail": "Local work",
        }
    ]
    for i, (label, state) in enumerate(members, start=1):
        nodes.append(
            {
                "id": f"ferry/{i}",
                "label": f"{i} · {label}",
                "state": state,
                "parent": "ferry",
                "detail": f"Member {i} · generation 2\n{label}",
            }
        )
    nodes.append(
        {
            "id": "ferry/1/log",
            "label": "Generation 1",
            "state": "completed",
            "parent": "ferry/1",
            "detail": "Previous work",
        }
    )
    return {
        "batch_id": "ferry",
        "generation": 2,
        "nodes": nodes,
        "eligible": {},
        "retryable": {},
        "retry_notice": None,
        "through_seq": 9,
    }


async def test_revoada_pages_live_members_and_omits_historical_nodes(tmp_path):
    from wairu.sessions.journal import SessionJournal
    from wairu.tui.swarm_inspector import SwarmInspector

    host, backend, press = terminal(tmp_path / "prefs.toml")
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        await host.theme.select("revoada")
        roster = SwarmInspector(
            SessionJournal(tmp_path), "workspace", "ferry", close=lambda _: None, progress=True
        )
        host._mount_view(roster.surface, roster.graph.tree_view)
        host.swarm_roster = roster
        roster._show_view(sample_roster())
        await wait_for(lambda: "Generation 2 · 5 members" in backend.plain_text())
        await wait_for(lambda: "1/5 settled" in backend.plain_text())
        assert "1 working" in backend.plain_text() and "3 queued" in backend.plain_text()
        roster.graph.tree_view.move_cursor_edge(False)
        roster.graph.tree_view.move_cursor(2)
        await wait_for(
            lambda: (
                "▸ 2 · Check the midnight" in backend.plain_text()
                and ">2 started" in backend.plain_text()
            )
        )
        await host.theme.select("motion off")
        press("Alt+P")
        await wait_for(lambda: roster.progress_grid.mode == 1)
        roster.graph.tree_view.move_cursor_edge(True)
        await wait_for(lambda: ">5 queued" in backend.plain_text())
        await wait_for(lambda: "▸ 5 · Check the return trip" in backend.plain_text())
        assert host.stage.snapshot().members[0].number == 5
        roster.read_error = True
        await wait_for(lambda: "Live progress unavailable" in backend.plain_text())
        assert host.stage.snapshot().members == ()
        assert host.stage.snapshot().detail == "Roster unavailable"
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_poll_desk_stages_only_the_reviewed_electorate(tmp_path, monkeypatch):
    import shlex

    from wairu.cli.commands import council
    from wairu.tui import council_desk as desk

    parent = "a" * 32
    calls = []

    def records(workspace, identifier, tab):
        assert identifier == parent
        return (
            [desk.Entry("Tide readers   ·   revision 3", "Recorded seats", group="tides")]
            if tab == "workgroups"
            else []
        )

    async def preview(**opts):
        assert opts["preview_only"] is True
        calls.append(opts)
        return {
            "poll": {
                "sha256": "f" * 64,
                "parent": parent,
                "seal": 19,
                "name": opts["name"],
                "workgroup": {"name": "tides", "revision": 3},
                "budget": None,
                "voters": [{"name": seat, "target": "sul:coder"} for seat in ("pilot", "reader")],
            },
            "question": opts["question"],
            "options": opts["option"],
            "source_grants": {},
            "council_id": "b" * 32,
        }

    monkeypatch.setattr(desk, "read_entries", records)
    monkeypatch.setattr(council, "poll_options", preview)
    host, backend, press = terminal(tmp_path / "prefs.toml")
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        host.composer.set_text(f"/council polls {parent}")
        assert host.composer.submit()
        await wait_for(lambda: host.council_desk is not None)
        view = host.council_desk
        await wait_for(lambda: view.task is None and "No polls" in backend.plain_text())
        press("2")
        await wait_for(lambda: view.task is None and "Recorded seats" in backend.plain_text())
        press("n")
        await wait_for(lambda: view.mode == "edit")
        assert host.surface.tree.focused_widget is view.fields[0]
        press("Enter")
        await wait_for(lambda: "2 to 12" in backend.plain_text())
        assert not calls and not view.command
        press("Tab")
        await wait_for(lambda: host.surface.tree.focused_widget is view.fields[1])
        press("F2")
        await wait_for(lambda: view.reuse)
        assert host.surface.tree.focused_widget is view.fields[1]
        for field, value in zip(
            view.fields, ("late", "What's next?", "Start today | Wait for dawn", ""), strict=True
        ):
            field.set_value(value)
        press("Enter")
        await wait_for(lambda: view.mode == "preview" and "revision 3" in backend.plain_text())
        assert calls[0]["workgroup"] == "tides" and calls[0]["reuse_evidence"]
        assert host.stage.snapshot().screen == SCREENS["council-preview"]
        press("Alt+V")
        await wait_for(lambda: "FAROL" in backend.plain_text())
        press("Esc")
        await wait_for(lambda: view.mode == "edit")
        assert view.fields[1].value == "What's next?" and view.command is None
        press("Enter")
        await wait_for(lambda: view.mode == "preview" and view.task is None)
        host.composer.set_text("other draft")
        press("s")
        await wait_for(lambda: "Draft preserved" in backend.plain_text())
        assert host.composer.value == "other draft"
        host.composer.set_text("")
        press("s")
        await wait_for(lambda: host.council_desk is None)
        tokens = shlex.split(host.composer.value)
        assert tokens == [
            "/council",
            "poll",
            parent,
            "late",
            "--question=What's next?",
            "--option=Start today",
            "--option=Wait for dawn",
            "--workgroup=tides",
            "--reuse-evidence",
            "--expect-plan",
            "f" * 64,
        ]
        verb, ctx = council._council_context(tokens[1:])
        with ctx:
            assert verb == "poll" and ctx.params["expected_plan"] == "f" * 64
            assert list(ctx.params["option"]) == ["Start today", "Wait for dawn"]
        assert host.surface.tree.focused_widget is host.composer
        assert len(calls) == 2
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_council_memo_restores_focus_after_inspecting_records(tmp_path, monkeypatch):
    from wairu.cli.commands import council
    from wairu.tui import council_desk

    parent = "c" * 32
    calls = []

    async def report(session, args):
        calls.append(args)
        return "No charges recorded."

    monkeypatch.setattr(council, "council_command", report)
    monkeypatch.setitem(council_desk.READERS, "polls", lambda *args: [])
    monkeypatch.setattr(council_desk, "default_journal", lambda: None)
    host, backend, press = terminal(tmp_path / "prefs.toml")
    run = asyncio.create_task(host.run(draft="keep this unsent"))
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        history = CouncilHistory(
            {"decisions": [], "next_before": None},
            scope="workspace",
            read_page=None,
            read_memo=None,
            compare=None,
            add_to_draft=None,
            close=None,
            open_followups=host._open_council_followups,
        )
        host._mount_view(history, history.selection)
        host.council_history = history
        memo = {"source": {"id": parent}, "rounds": []}
        history._show_memo(memo, parent)
        history.selection.move_cursor(1)
        assert history.selection.cursor_key == "followups"
        await wait_for(lambda: "Polls · workgroups" in backend.plain_text())
        press("Enter")
        await wait_for(lambda: "No polls recorded" in backend.plain_text())
        press("4")
        await wait_for(lambda: "Decision or pending" in backend.plain_text())
        desk = host.council_desk
        assert desk.choices.type_ahead("spend")
        await wait_for(lambda: backend.plain_text().count("Spend and token coverage") == 2)
        press("Enter")
        await wait_for(lambda: "No charges recorded" in backend.plain_text())
        assert calls == [f"usage {parent}"]
        press("Esc")
        await wait_for(lambda: desk.mode == "browse")
        assert desk.choices.cursor_key == 3
        press("Esc")
        await wait_for(lambda: host.council_desk is None)
        assert host.surface.tree.focused_widget is history.selection
        assert history.memo is memo and history.selection.cursor_key == "followups"
        assert host.composer.value == "keep this unsent"
    finally:
        host.app.stop(reason="test complete")
        await run


def test_ballot_overview_keeps_zero_votes_and_does_not_infer_a_winner():
    from wairu.tui.council_desk import ballot_overview

    report = {
        "options": [{"label": "Depart"}, {"label": "Wait"}],
        "question": "Sail now?",
        "votes": [0, 0],
        "round": 2,
        "seal_seq": 34,
    }
    empty = ballot_overview(report)
    assert "0 votes counted" in empty and "■" not in empty
    assert "Depart" in empty and "Wait" in empty
    report["votes"] = [1, 1]
    tied = ballot_overview(report)
    assert tied.count("■■■■■■■■········") == 2
    assert "recommend" not in tied.lower()
    with pytest.raises(ValueError):
        ballot_overview({**report, "votes": [2]})


@pytest.mark.parametrize(
    "columns, lines, screen",
    [
        (100, 29, "chat"),
        (113, 30, "chat"),
        (119, 31, "chat"),
        (123, 42, "chat"),
        (123, 42, "home"),
        (160, 33, "home"),
    ],
)
def test_minuano_wordmark_keeps_every_half_cell(columns, lines, screen):
    """A chat reserves seven rows at 123 x 42. Never sample out the A crossbar."""
    from wairu.tui.views.stage import _picture, _style

    rect = arrange(Rect(Point(), Size(columns, lines)), "minuano", SCREENS[screen]).art
    width = min(120, columns)
    left = (columns - width) // 2
    sky = VIEWS["minuano"].sky
    off = _style(sky, sky).fg
    expected = [
        "0".join(row)
        for row in zip(*(artwork.LETTERS[ch].split("/") for ch in "WAIRU"), strict=True)
    ]

    def capture(point, text, style):
        x = point.x - left
        y = (point.y - rect.origin.y) * 2
        assert 0 <= x and x + len(text) <= width
        assert 0 <= y < len(mask) - 1
        for j, color in enumerate((style.fg, style.bg)):
            if color != off:
                mask[y + j][x : x + len(text)] = "1" * len(text)

    for phase in (0, 0.73):
        mask = [list("0" * width) for _ in range(rect.size.height * 2)]
        _picture(
            SimpleNamespace(write_text=capture),
            rect,
            artwork.minuano(phase),
            sky,
            x=left,
            width=width,
            height=rect.size.height,
        )
        word = ["".join(row[4:42]) for row in mask]
        assert [row for row in word if "1" in row] == expected
