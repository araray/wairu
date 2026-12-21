"""Exercise the actual AVUI tree, including focus changes and held drafts."""

import asyncio
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("avui")

from avui.runtime import EventEmitter, VirtualClock

from tests.fixtures.interaction import wait_for
from tests.unit.test_next_views import terminal
from wairu.repl.commands import CommandSpec, REPLCommandHandler


@asynccontextmanager
async def opened(tmp_path):
    host, backend, press = terminal(tmp_path / "profile.toml")
    session = host.session
    session._command_handler = REPLCommandHandler(session)
    emitter = EventEmitter(lambda: 1, VirtualClock(), "panel")

    def type_text(text):
        backend.push_event(emitter.emit("input.text", {"text": text}))

    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "MINUANO" in backend.plain_text())
        yield host, backend, press, type_text
    finally:
        host.app.stop(reason="done")
        await run


async def test_command_search_and_stage(tmp_path):
    async with opened(tmp_path) as (host, backend, press, type_text):
        host.composer.set_text("/co")
        host.composer.move_document_edge(True)
        press("Alt+K")
        await wait_for(lambda: "COMMAND HELP" in backend.plain_text())
        panel = host.next_panel
        assert panel.query.value == "co"
        type_text("uncil")
        await wait_for(lambda: panel.query.value == "council")
        assert panel.selected.key == "council"
        press("Alt+V")
        await wait_for(lambda: "FAROL" in backend.plain_text())
        assert panel is host.next_panel
        press("Enter")
        await wait_for(
            lambda: host.next_panel is None and "COMMAND HELP" not in backend.plain_text()
        )
        assert host.composer.value == "/council "
        assert host.surface.tree.focused_widget is host.composer
        assert host.turn is None


async def test_plugin_alias_and_draft_guard(tmp_path):
    async with opened(tmp_path) as (host, backend, press, type_text):
        registry = host.session._command_handler.registry
        spec = CommandSpec(
            "garden",
            lambda _: pytest.fail("ran command"),
            aliases=("horta",),
            source="demo",
            help="Grow herbs\nSecond line",
            options=("rosemary",),
        )
        registry.register(spec)
        host.composer.set_text("preserve me")
        cursor = host.composer.cursor
        press("Alt+K")
        await wait_for(lambda: "COMMAND HELP" in backend.plain_text())
        type_text("horta rose")
        await wait_for(lambda: "Second line" in backend.plain_text())
        press("Enter")
        press("Esc")
        await wait_for(
            lambda: host.next_panel is None and "COMMAND HELP" not in backend.plain_text()
        )
        assert (host.composer.value, host.composer.cursor) == ("preserve me", cursor)
        host.composer.set_text("")
        press("Alt+K")
        await wait_for(lambda: "COMMAND HELP" in backend.plain_text())
        type_text("horta")
        await wait_for(lambda: "Second line" in backend.plain_text())
        registry._lookup.pop("garden")
        press("Enter")
        await wait_for(lambda: "Commands changed" in backend.plain_text())
        assert not host.composer.value


async def add_turn(journal, workspace, count, *, parent="owner", source="provider-reported"):
    from wairu.sessions.coding_receipts import CodingReceipts

    turn = CodingReceipts(journal, str(workspace), parent=parent)
    await turn.open_interactive(
        llmcore_session_id=parent, display_prompt="private-prompt", provider="sul", model="coder"
    )
    await turn.add("attempt.started", "0", step=0)
    await turn.add(
        "attempt.settled",
        "0",
        step=0,
        text="private-response",
        calls=[],
        model_usage={
            "version": 1,
            "source": source,
            "fields": {
                "provider": "sul",
                "configured_instance": "review",
                "model": "coder",
                "prompt_tokens": count,
                "completion_tokens": count // 4,
                "reported_cost_usd": count * 0.000001,
            },
        },
    )
    await turn.add("turn.closed", "", response="private-response")
    return turn.id


async def test_activity_uses_real_history_and_compares_across_pages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.usage import UsageRoute, UsageTally

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.tui.views.activity.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    async with journal.retain_wal():
        left = await add_turn(journal, tmp_path, 20)
        monkeypatch.setattr("wairu.tui.views.activity.HISTORY_LIMIT", 2)
        right = await add_turn(journal, tmp_path, 400)
        await add_turn(journal, tmp_path, 999, parent="other")
        await add_turn(journal, tmp_path, 800, source="locally estimated")
    async with opened(tmp_path) as (host, backend, press, type_text):
        host.session.get_session_info = lambda: {"session_id": "owner"}
        tally = UsageTally()
        tally.record_call(1600, 200, cost_usd=0.032, route=UsageRoute("sul", "coder"))
        host.session._tool_dispatcher = SimpleNamespace(usage_tally=tally)
        host.composer.set_text("keep this draft")
        press("Alt+U")
        await wait_for(lambda: "1,600 / 200 tokens" in backend.plain_text())
        panel = host.next_panel
        assert "ROUTE TOKENS" in backend.plain_text()
        tally.record_call(800, 60, complete=False, route=UsageRoute("sul", "coder"))
        type_text("r")
        await wait_for(lambda: "2,400 / 260 tokens" in backend.plain_text())
        assert "Partial coverage" in backend.plain_text()
        type_text("5")
        await wait_for(
            lambda: "PAGE 1" in backend.plain_text() and "incomplete" in backend.plain_text()
        )
        assert len(panel.rows) == 2
        assert panel.rows[1].key == right and "500 tokens" in panel.rows[1].summary
        assert "private-" not in backend.plain_text()
        type_text("n")
        await wait_for(lambda: "PAGE 2" in backend.plain_text())
        assert panel.selected.key == left
        type_text("a")
        await wait_for(lambda: panel.left == left)
        type_text("p")
        await wait_for(lambda: "PAGE 1" in backend.plain_text())
        press("Down")
        await wait_for(lambda: panel.selected.key == right)
        type_text("c")
        await wait_for(lambda: "COMPARE / SNAPSHOT" in backend.plain_text())
        assert any(row.summary == "20 (1/1) → 400 (1/1) · +380" for row in panel.rows)
        for theme in ("farol", "revoada", "cais"):
            press("Alt+V")
            await wait_for(lambda theme=theme: theme.upper() in backend.plain_text())
            assert host.next_panel is panel and panel.drill == ("compare", left, right)
        press("Esc")
        await wait_for(lambda: "PAGE 1" in backend.plain_text() and panel.selected.key == right)
        press("Enter")
        await wait_for(lambda: "TURN / SNAPSHOT" in backend.plain_text())
        assert any(row.title == "Recorded turn" for row in panel.rows)
        press("Esc")
        await wait_for(lambda: "PAGE 1" in backend.plain_text())
        host.session.get_session_info = lambda: {"session_id": "other"}
        type_text("r")
        await wait_for(lambda: "workspace changed" in backend.plain_text())
        assert not panel.rows and not panel.cards
        press("Esc")
        await wait_for(lambda: host.next_panel is None)
        assert host.composer.value == "keep this draft"


async def test_workspace_queue_preserves_the_selected_receipt_and_pending_decision(tmp_path, monkeypatch):
    from avui.core import Size

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter, SessionJournal

    monkeypatch.chdir(tmp_path)
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.tui.views.activity.default_journal", lambda: journal)

    async def lite_turn(directory=workspace):
        turn = CodingReceipts(journal, directory)
        await turn.add("turn.opened", "", version=2, prompt="Private Lite prompt", binding="profile")
        return turn

    async with journal.retain_wal():
        await lite_turn(str(tmp_path / "other"))
        lite = await lite_turn()
        darwin = DarwinRecording(JournalWriter(journal, workspace, "", DARWIN_RECORDING))
        route = FlyDarwinRoute("fixture", "reviewer", "0" * 64)
        await darwin.open({"prompt": "Private Darwin prompt"}, route, None)
        await darwin.model_attempts().begin("fixture", route.model, instance="fixture", phase="think")
    async with opened(tmp_path) as (host, backend, press, type_text):
        host.session.get_session_info = lambda: {"session_id": "owner"}
        host.composer.set_text("source.py")
        assert host.composer.submit()
        await wait_for(lambda: "Alt+R review" in backend.plain_text())
        pending, owner = host.pending, host.turn
        host.composer.set_text("keep the draft")
        press("Alt+U")
        await wait_for(lambda: "RUN / SNAPSHOT" in backend.plain_text())
        type_text("9")
        panel = host.next_panel
        await wait_for(lambda: panel.task is None and panel.queue)
        await wait_for(lambda: "Provider reply unconfirmed" in backend.plain_text())
        assert panel.selected.key == darwin.writer.id
        assert {row.key for row in panel.rows} == {lite.id, darwin.writer.id}
        assert panel.screen_id == "activity-queue"
        assert "Private" not in backend.plain_text()
        assert f"wairu turn recovery {darwin.writer.id}" in panel.selected.detail

        await lite.add("attempt.started", "0", step=0)
        await lite.add("attempt.settled", "0", step=0, text="Private answer", calls=[])
        await lite.add("turn.closed", "", response="Private answer")
        new_turn = await lite_turn()
        type_text("r")
        await wait_for(lambda: any(row.key == lite.id and "Turn complete" in row.summary for row in panel.rows))
        assert panel.selected.key == darwin.writer.id
        assert [row.key for row in panel.rows] == [new_turn.id, darwin.writer.id, lite.id]
        press("Enter")
        await wait_for(lambda: host.surface.tree.focused_widget is panel.body)
        backend.resize(Size(80, 24))
        for view in ("farol", "revoada", "cais"):
            press("Alt+V")
            await wait_for(lambda view=view: host.theme.current == view)
            assert host.next_panel is panel and panel.selected.key == darwin.writer.id
            assert host.surface.tree.focused_widget is panel.body
        assert host.pending is pending and not pending.done()
        press("Esc")
        await wait_for(lambda: host.next_panel is None)
        assert host.turn is owner and host.composer.value == "keep the draft"
        assert host.surface.tree.focused_widget is host.composer
        pending.set_result(False)
        await owner


async def test_stale_refresh_never_replaces_new_page_or_resolves_approval(tmp_path, monkeypatch):
    started = asyncio.Event()
    late = asyncio.Event()

    async def read(token, args):
        if args == "run":
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # A delayed implementation may have already prepared its result.
                await late.wait()
                return [("Expired", "old snapshot")]
        assert token == "status" and not args
        return [("Engine", "Lite"), ("Model route", "sul:coder")]

    async with opened(tmp_path) as (host, backend, press, type_text):
        host.session.get_session_info = lambda: {"session_id": "owner"}
        monkeypatch.setattr(host, "_statistics_rows", read)
        host.composer.set_text("source.py")
        assert host.composer.submit()
        await wait_for(lambda: "Alt+R review" in backend.plain_text())
        pending, turn = host.pending, host.turn
        host.composer.set_text("unfinished decision")
        press("Alt+U")
        await wait_for(started.is_set)
        task = host.next_panel.task
        type_text("3")
        await wait_for(lambda: "STATUS / SNAPSHOT" in backend.plain_text())
        late.set()
        await task
        assert host.next_panel.rows[0].title == "Engine"
        press("Alt+V")
        await wait_for(lambda: "FAROL" in backend.plain_text())
        press("Esc")
        await wait_for(lambda: host.next_panel is None)
        assert host.pending is pending and not pending.done()
        assert host.turn is turn and not turn.done()
        assert host.composer.value == "unfinished decision"
        pending.set_result(False)
        await turn


async def test_empty_results_never_stage_an_old_match(tmp_path):
    async with opened(tmp_path) as (host, backend, press, type_text):
        press("Alt+K")
        await wait_for(lambda: "COMMAND HELP" in backend.plain_text())
        type_text("zz-no-such-command")
        await wait_for(lambda: "No matching commands" in backend.plain_text())
        press("Enter")
        press("Tab")
        await wait_for(lambda: host.surface.tree.focused_widget is host.next_panel.body)
        assert not host.composer.value and host.next_panel.selected is None
        press("Tab")
        await wait_for(lambda: host.surface.tree.focused_widget is host.next_panel.query)
