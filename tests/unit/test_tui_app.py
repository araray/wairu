"""Hermetic pilot tests for the full-screen Textual TUI (F2 "Full").

Driven via Textual's ``App.run_test()`` / ``Pilot`` — no real terminal and no
LLM: the cognitive cycle is stubbed so the tests exercise the wiring between
:class:`~wairu.repl.session.REPLSession` and the Textual widgets (streaming,
slash-command routing, the plan panel and the status line).

The whole module is skipped when the optional ``textual`` package is absent
(the minimal-deps CI leg); graceful-degradation without textual is covered
separately in ``test_tui_degrade.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("textual")

from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession
from wairu.tui.textual_app import ApprovalModal, WairuTuiApp

pytestmark = pytest.mark.asyncio


def _make_session(*, response="assistant reply", stream=None, registry=None):
    """Build an un-initialized session with a stubbed cognitive cycle.

    Args:
        response: Text returned by the (mocked) cognitive cycle.
        stream: Optional list of ``("token", str)`` / ``("tool", name, status)``
            events emitted (through the real session callbacks, hence the
            bridge) before the response is returned.
        registry: Optional plugin-registry double for the plan panel.
    """
    session = REPLSession(
        session_id="tui-test",
        provider="deepseek",
        model="deepseek-chat",
        enable_tui=True,
    )
    session._llmcore = MagicMock()  # makes darwin_available True for /engine
    session._plugin_registry = registry
    session._command_handler = REPLCommandHandler(session)

    if stream is None:
        session._run_cognitive_cycle = AsyncMock(return_value=response)
    else:

        async def _cycle(user_message, route=None):
            for event in stream:
                if event[0] == "token":
                    session._on_stream_token(event[1])
                elif event[0] == "tool":
                    session._on_tool_activity(event[1], {"path": "x"}, event[2])
            return response

        session._run_cognitive_cycle = _cycle  # type: ignore[assignment]
    return session


def _todo_registry(todos):
    plugin = MagicMock()
    plugin.todo_read = AsyncMock(return_value={"count": len(todos), "todos": todos})
    registry = MagicMock()
    registry.is_enabled.return_value = True
    registry.get.return_value = plugin
    return registry


async def _submit(app, pilot, text):
    """Type ``text`` into the prompt, submit, and wait for the turn worker."""
    from textual.widgets import Input

    inp = app.query_one("#prompt", Input)
    inp.value = text
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()


class TestMountAndStatus:
    async def test_app_mounts_core_widgets(self):
        app = WairuTuiApp(_make_session())
        async with app.run_test() as pilot:
            await pilot.pause()
            from textual.containers import VerticalScroll
            from textual.widgets import Input, Static

            assert app.query_one("#conversation", VerticalScroll) is not None
            assert app.query_one("#prompt", Input) is not None
            assert app.query_one("#plan", Static) is not None
            assert app.query_one("#status", Static) is not None

    async def test_status_line_shows_engine_and_model(self):
        app = WairuTuiApp(_make_session())
        async with app.run_test() as pilot:
            await pilot.pause()
            assert "engine: lite" in app._status_plain
            assert "deepseek" in app._status_plain
            assert "deepseek-chat" in app._status_plain


class TestChatTurn:
    async def test_user_and_assistant_render_in_log(self):
        app = WairuTuiApp(_make_session(response="here is the answer"))
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "hello there")
            joined = "\n".join(app._log_lines)
            assert "You: hello there" in joined
            assert "here is the answer" in joined

    async def test_streamed_tokens_and_tool_line_render(self):
        session = _make_session(
            response="world",
            stream=[
                ("token", "streamed "),
                ("token", "hello "),
                ("tool", "read_file", "start"),
                ("token", "world"),
            ],
        )
        app = WairuTuiApp(session)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "go")
            joined = "\n".join(app._log_lines)
            assert "You: go" in joined
            assert "streamed hello" in joined
            assert app._log_lines.count("world") == 1
            # The tool call produced a ⚒ activity line.
            assert "read_file" in joined
            assert any("read_file" in line for line in app._log_lines)

    async def test_buffered_final_reply_follows_an_earlier_streamed_proposal(self):
        session = _make_session(
            response="Verified outcome.",
            stream=[("token", "A proposed read."), ("tool", "read_file", "start")],
        )
        app = WairuTuiApp(session)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "go")
            assert app._log_lines.index("A proposed read.") < app._log_lines.index("Verified outcome.")


class TestSlashCommands:
    async def test_help_is_routed_and_rendered(self):
        app = WairuTuiApp(_make_session())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "/help")
            joined = "\n".join(app._log_lines)
            assert "You: /help" in joined
            assert "REPL Commands" in joined

    async def test_engine_command_switches_and_updates_status(self):
        session = _make_session()
        app = WairuTuiApp(session)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert "engine: lite" in app._status_plain
            await _submit(app, pilot, "/engine darwin")
            assert session.active_engine == "darwin"
            assert "engine: darwin" in app._status_plain

    async def test_quit_command_exits_app(self):
        session = _make_session()
        app = WairuTuiApp(session)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "/quit")
            await pilot.pause()
            # /quit routed through the handler (its "Goodbye!" was captured).
            assert any("Goodbye" in line for line in app._log_lines)
        # The bridge is detached and the borrowed rich consoles restored once
        # the app has fully unmounted.
        assert session._ui is None


class TestPlanPanel:
    async def test_plan_panel_reflects_todos(self):
        registry = _todo_registry(
            [
                {"id": "1", "content": "write the parser", "status": "in_progress"},
                {"id": "2", "content": "add tests", "status": "pending"},
            ]
        )
        app = WairuTuiApp(_make_session(registry=registry))
        async with app.run_test() as pilot:
            await pilot.pause()
            await _submit(app, pilot, "do the work")
            assert "write the parser" in app._plan_plain
            assert "add tests" in app._plan_plain


class TestLaunchWiring:
    async def test_run_interactive_launches_textual_app(self, monkeypatch):
        """With textual present, ``--tui`` dispatches to the Textual app."""
        from wairu.cli.commands import run as run_mod
        from wairu.tui import textual_app as app_mod

        fake_session = MagicMock()
        fake_session.initialize = AsyncMock()
        fake_session.run = AsyncMock()
        fake_session.cleanup = AsyncMock()
        monkeypatch.setattr(run_mod, "REPLSession", lambda **kwargs: fake_session)

        launched = AsyncMock()
        monkeypatch.setattr(app_mod, "run_textual_app", launched)

        await run_mod._run_interactive(
            config=None,
            provider="deepseek",
            model="deepseek-chat",
            session_id=None,
            enable_tui=True,
            early_config={},
            launch_textual=True,
        )

        launched.assert_awaited_once_with(fake_session)
        fake_session.run.assert_not_awaited()  # standard REPL not used
        fake_session.cleanup.assert_awaited_once()


class TestApproval:
    async def test_approval_modal_returns_choice(self):
        app = WairuTuiApp(_make_session())
        tool_def = SimpleNamespace(name="write_file", risk_level="high")
        async with app.run_test() as pilot:
            await pilot.pause()

            async def _drive():
                return await app.request_approval(tool_def, {"path": "a.txt"})

            worker = app.run_worker(_drive(), exclusive=False)
            await pilot.pause()
            assert isinstance(app.screen, ApprovalModal)
            await pilot.press("y")
            await app.workers.wait_for_complete()
            assert worker.result is True
