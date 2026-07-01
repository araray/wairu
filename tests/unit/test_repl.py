# tests/unit/test_repl.py
"""
Unit tests for Wairu REPL module.

Tests the REPL session, command handling, and interaction flow.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession


class TestREPLSession:
    """Test REPL session functionality."""

    @pytest.fixture
    def session(self, tmp_path):
        """Create a test REPL session."""
        return REPLSession(
            config_path=None,
            provider="mock",
            model="mock-model",
            session_id="test-session",
            enable_tui=False,
        )

    def test_session_creation(self, session):
        """Test session is created with correct parameters."""
        assert session.session_id == "test-session"
        assert session.provider == "mock"
        assert session.model == "mock-model"
        assert session.enable_tui is False
        assert session._initialized is False

    def test_session_info(self, session):
        """Test session info retrieval."""
        info = session.get_session_info()
        assert info["session_id"] == "test-session"
        assert info["turn_count"] == 0
        assert info["tokens_used"] == 0

    @pytest.mark.asyncio
    async def test_session_initialize(self, session, tmp_path):
        """Test session initialization."""
        # Patch the data directory
        session._data_dir = tmp_path
        session._session_dir = tmp_path / "sessions"
        session._history_file = tmp_path / "history"

        await session.initialize()

        assert session._initialized is True
        assert session._session_dir.exists()

    @pytest.mark.asyncio
    async def test_session_cleanup(self, session, tmp_path):
        """Test session cleanup."""
        session._data_dir = tmp_path
        session._session_dir = tmp_path / "sessions"
        session._session_dir.mkdir(parents=True)
        session._history_file = tmp_path / "history"
        session._initialized = True

        await session.cleanup()

        assert session._running is False
        assert session._initialized is False

    @pytest.mark.asyncio
    async def test_run_cognitive_cycle_uses_tool_dispatcher(self, session):
        """When a ToolDispatcher is present, chat routes through it."""
        from wairu.sessions.tool_dispatch import ToolTurnResult

        session._tool_dispatcher = MagicMock()
        session._tool_dispatcher.run_turn = AsyncMock(
            return_value=ToolTurnResult(response_text="tool-driven answer")
        )
        session._plugin_registry = None  # system prompt falls back to base

        out = await session._run_cognitive_cycle("list the files here")

        session._tool_dispatcher.run_turn.assert_awaited_once()
        assert out == "tool-driven answer"

    @pytest.mark.asyncio
    async def test_repl_approve_tool_yes_no(self, session):
        """Interactive approval returns True on y/yes, False otherwise."""
        tool = MagicMock()
        tool.name = "run_command"
        tool.risk_level = "high"
        session._prompt_session = MagicMock()

        session._prompt_session.prompt_async = AsyncMock(return_value="y")
        assert await session._repl_approve_tool(tool, {"command": "ls"}) is True

        session._prompt_session.prompt_async = AsyncMock(return_value="no")
        assert await session._repl_approve_tool(tool, {"command": "ls"}) is False

    def test_build_repl_system_prompt_includes_tools(self, session):
        """The REPL system prompt lists available tools when a registry exists."""
        registry = MagicMock()
        tool = MagicMock()
        tool.name = "list_dir"
        tool.description = "List a directory"
        tool.parameters = {"path": {"type": "string"}}
        tool.risk_level = "low"
        registry.get_all_tools.return_value = [tool]
        session._plugin_registry = registry

        prompt = session._build_repl_system_prompt()
        assert "Available Tools" in prompt
        assert "list_dir" in prompt

    @pytest.mark.asyncio
    async def test_process_input_command(self, session):
        """Test command input is routed to command handler."""
        session._initialized = True
        session._command_handler = MagicMock()
        session._command_handler.handle = AsyncMock(return_value=True)

        await session.process_input("/help")

        session._command_handler.handle.assert_called_once_with("/help")

    @pytest.mark.asyncio
    async def test_process_input_chat(self, session):
        """Test chat input triggers cognitive cycle."""
        session._initialized = True
        session._command_handler = MagicMock()
        session._chat = AsyncMock()

        await session.process_input("Hello, how are you?")

        session._chat.assert_called_once_with("Hello, how are you?")


class TestREPLCommandHandler:
    """Test REPL command handler."""

    @pytest.fixture
    def handler(self):
        """Create a test command handler."""
        mock_session = MagicMock()
        mock_session.session_id = "test-session"
        mock_session._goal_manager = None
        mock_session.get_session_info.return_value = {
            "session_id": "test-session",
            "turn_count": 5,
            "tokens_used": 1000,
            "provider": "mock",
            "model": "mock-model",
        }
        mock_session.get_history_path.return_value = Path("/tmp/history")
        mock_session._data_dir = Path("/tmp")
        mock_session._session_dir = Path("/tmp/sessions")
        mock_session._save_session = AsyncMock()
        return REPLCommandHandler(mock_session)

    @pytest.mark.asyncio
    async def test_help_command(self, handler):
        """Test /help command."""
        result = await handler.handle("/help")
        assert result is True  # Continue REPL

    @pytest.mark.asyncio
    async def test_quit_command(self, handler):
        """Test /quit command."""
        result = await handler.handle("/quit")
        assert result is False  # Exit REPL

    @pytest.mark.asyncio
    async def test_exit_command(self, handler):
        """Test /exit command (alias for quit)."""
        result = await handler.handle("/exit")
        assert result is False

    @pytest.mark.asyncio
    async def test_status_command(self, handler):
        """Test /status command."""
        result = await handler.handle("/status")
        assert result is True

    @pytest.mark.asyncio
    async def test_clear_command(self, handler):
        """Test /clear command."""
        result = await handler.handle("/clear")
        assert result is True

    @pytest.mark.asyncio
    async def test_session_command(self, handler):
        """Test /session command."""
        result = await handler.handle("/session")
        assert result is True

    @pytest.mark.asyncio
    async def test_save_command(self, handler):
        """Test /save command."""
        result = await handler.handle("/save")
        assert result is True
        handler.session._save_session.assert_called_once()

    @pytest.mark.asyncio
    async def test_model_command_show(self, handler):
        """Test /model command without argument."""
        result = await handler.handle("/model")
        assert result is True

    @pytest.mark.asyncio
    async def test_model_command_set(self, handler):
        """Test /model command with argument."""
        result = await handler.handle("/model new-model")
        assert result is True
        assert handler.session.model == "new-model"

    @pytest.mark.asyncio
    async def test_unknown_command(self, handler, capsys):
        """Test unknown command handling."""
        result = await handler.handle("/unknown")
        assert result is True  # Continue REPL

    @pytest.mark.asyncio
    async def test_goal_command_no_manager(self, handler):
        """Test /goal command without goal manager."""
        result = await handler.handle("/goal")
        assert result is True

    @pytest.mark.asyncio
    async def test_goal_set_command(self, handler):
        """Test /goal set command."""
        mock_manager = MagicMock()
        mock_manager.set_primary_goal = AsyncMock()
        handler.session._goal_manager = mock_manager

        result = await handler.handle("/goal set Test goal")
        assert result is True
        mock_manager.set_primary_goal.assert_called_once_with("Test goal")


class TestREPLCommandParsing:
    """Test command parsing edge cases."""

    @pytest.fixture
    def handler(self):
        """Create a test command handler."""
        mock_session = MagicMock()
        mock_session.session_id = "test"
        mock_session.get_session_info.return_value = {
            "session_id": "test",
            "turn_count": 0,
            "tokens_used": 0,
            "provider": "mock",
            "model": "mock",
        }
        return REPLCommandHandler(mock_session)

    @pytest.mark.asyncio
    async def test_command_case_insensitive(self, handler):
        """Test commands are case-insensitive."""
        # Should work with any case
        result = await handler.handle("/HELP")
        assert result is True

        result = await handler.handle("/Help")
        assert result is True

    @pytest.mark.asyncio
    async def test_command_with_extra_spaces(self, handler):
        """Test commands handle extra spaces."""
        result = await handler.handle("/help   ")
        assert result is True

    @pytest.mark.asyncio
    async def test_empty_command(self, handler):
        """Test empty command after slash."""
        result = await handler.handle("/")
        assert result is True  # Should handle gracefully


class TestSessionPersistence:
    """Test session save/restore functionality."""

    @pytest.fixture
    def session(self, tmp_path):
        """Create a test session with temp paths."""
        s = REPLSession(session_id="persist-test")
        s._data_dir = tmp_path
        s._session_dir = tmp_path / "sessions"
        s._session_dir.mkdir(parents=True)
        s._history_file = tmp_path / "history"
        return s

    @pytest.mark.asyncio
    async def test_save_session(self, session):
        """Test session state is saved to file."""
        session._turn_count = 10
        session._tokens_used = 5000

        await session._save_session()

        session_file = session._session_dir / f"{session.session_id}.json"
        assert session_file.exists()

        import json

        with open(session_file) as f:
            data = json.load(f)

        assert data["session_id"] == session.session_id
        assert data["turn_count"] == 10
        assert data["tokens_used"] == 5000

    @pytest.mark.asyncio
    async def test_restore_session(self, session):
        """Test session state is restored from file."""
        import json

        # Create a session file
        session_file = session._session_dir / f"{session.session_id}.json"
        with open(session_file, "w") as f:
            json.dump(
                {
                    "session_id": session.session_id,
                    "turn_count": 25,
                    "tokens_used": 10000,
                },
                f,
            )

        await session._restore_session()

        assert session._turn_count == 25
        assert session._tokens_used == 10000
