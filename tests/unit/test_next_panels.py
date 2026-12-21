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
