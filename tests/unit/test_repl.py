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


class TestCommandRegistry:
    """F2: decorator-based command registry migration."""

    @pytest.fixture
    def handler(self):
        mock_session = MagicMock()
        mock_session.session_id = "test-session"
        mock_session._goal_manager = None
        return REPLCommandHandler(mock_session)

    def test_all_builtin_commands_and_aliases_resolvable(self, handler):
        """Every pre-refactor command name and alias resolves to a spec."""
        expected = {
            "help": "help",
            "h": "help",
            "?": "help",
            "quit": "quit",
            "exit": "quit",
            "q": "quit",
            "goal": "goal",
            "g": "goal",
            "status": "status",
            "s": "status",
            "clear": "clear",
            "cls": "clear",
            "history": "history",
            "session": "session",
            "save": "save",
            "model": "model",
        }
        for token, canonical in expected.items():
            spec = handler.registry.resolve(token)
            assert spec is not None, f"/{token} did not resolve"
            assert spec.name == canonical

    def test_registry_preserves_definition_order(self, handler):
        """/help lists commands in their historical order."""
        names = [spec.name for spec in handler.registry.specs()]
        prefix = ["help", "quit", "goal", "status", "clear", "history", "session", "save", "model"]
        assert names[: len(prefix)] == prefix

    def test_collision_first_registration_wins(self, handler):
        """Registering a colliding name is refused with the original intact."""
        from wairu.repl.commands import CommandSpec

        original = handler.registry.resolve("help")
        clash = CommandSpec(name="help", handler=lambda args: None, source="test")
        assert handler.registry.register(clash) is False
        assert handler.registry.resolve("help") is original

    def test_alias_collision_refused_entirely(self, handler):
        """A spec whose alias collides is not registered under any name."""
        from wairu.repl.commands import CommandSpec

        clash = CommandSpec(name="fresh", handler=lambda args: None, aliases=("q",))
        assert handler.registry.register(clash) is False
        assert handler.registry.resolve("fresh") is None

    def test_help_lists_registered_commands(self, handler):
        """The generated help text covers every registered command."""
        text = handler._format_help()
        for spec in handler.registry.specs():
            assert f"/{spec.name}" in text

    @pytest.mark.asyncio
    async def test_plugin_commands_consumed(self, handler):
        """register_plugin_commands wires plugin dict entries into the registry."""
        from wairu.repl.commands import CommandSpec

        calls = {}

        async def ping(args):
            calls["ping"] = args

        def pong(session, args):  # sync, (session, args) shape
            calls["pong"] = (session, args)
            return False  # exits the REPL

        plugin = MagicMock()
        plugin.name = "demo"
        plugin.get_commands = AsyncMock(
            return_value={
                "ping": ping,
                "pong": CommandSpec(name="pong", handler=pong, aliases=("pg",), help="Pong!"),
                "help": ping,  # collides with builtin — must be skipped
            }
        )
        registry = MagicMock()
        registry.get_enabled.return_value = [plugin]

        added = await handler.register_plugin_commands(registry)

        assert added == 2
        assert await handler.handle("/ping hello") is True
        assert calls["ping"] == "hello"
        # alias resolves; two-parameter handler receives (session, args);
        # explicit False return exits the REPL
        assert await handler.handle("/pg now") is False
        assert calls["pong"] == (handler.session, "now")
        # builtin /help still resolves to the builtin handler
        assert handler.registry.resolve("help").source == "builtin"

    @pytest.mark.asyncio
    async def test_plugin_get_commands_failure_is_nonfatal(self, handler):
        plugin = MagicMock()
        plugin.name = "broken"
        plugin.get_commands = AsyncMock(side_effect=RuntimeError("boom"))
        registry = MagicMock()
        registry.get_enabled.return_value = [plugin]

        assert await handler.register_plugin_commands(registry) == 0


class TestResumeCommand:
    """F2: /resume lists llmcore sessions and re-attaches in place."""

    @staticmethod
    def _chat_session(session_id, *, model=None, messages=None, updated_at=None):
        from types import SimpleNamespace

        return SimpleNamespace(
            id=session_id,
            messages=messages or [],
            metadata={"model": model} if model else {},
            updated_at=updated_at,
        )

    @classmethod
    def _make_repl(cls, tmp_path, make_mock_llmcore):
        from datetime import datetime, timezone
        from types import SimpleNamespace

        s = REPLSession(session_id="live", enable_tui=False)
        s._data_dir = tmp_path
        s._session_dir = tmp_path / "sessions"
        s._session_dir.mkdir(parents=True, exist_ok=True)
        s._history_file = tmp_path / "history"

        old_messages = [
            SimpleNamespace(role="user", content="old question", timestamp=None),
            SimpleNamespace(role="assistant", content="old answer", timestamp=None),
        ]
        sessions = [
            cls._chat_session(
                "old-one",
                model="gpt-x",
                messages=old_messages,
                updated_at=datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc),
            ),
            cls._chat_session(
                "old-two",
                model="claude-y",
                updated_at=datetime(2026, 7, 3, 9, 30, tzinfo=timezone.utc),
            ),
        ]
        s._llmcore = make_mock_llmcore(sessions=sessions)
        s._tool_dispatcher = MagicMock()
        return s

    @pytest.mark.asyncio
    async def test_resume_lists_sessions_newest_first(
        self, tmp_path, make_mock_llmcore, capsys
    ):
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume") is True

        out = capsys.readouterr().out
        assert "Recent Sessions" in out
        assert "old-one" in out
        assert "old-two" in out
        assert "gpt-x" in out
        # newest (old-two, 2026-07-03) sorts above old-one (2026-07-01)
        assert out.index("old-two") < out.index("old-one")

    @pytest.mark.asyncio
    async def test_resume_by_index_reattaches(self, tmp_path, make_mock_llmcore, capsys):
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        await handler.handle("/resume")
        # index 2 = old-one (second-newest), which holds a transcript
        assert await handler.handle("/resume 2") is True

        assert s.llmcore_session_id == "old-one"
        s._tool_dispatcher.attach_session.assert_called_once_with("old-one")
        transcript = s.get_transcript()
        assert [t["content"] for t in transcript] == ["old question", "old answer"]
        # the new attachment is persisted for the next run
        import json

        saved = json.loads((s._session_dir / "live.json").read_text())
        assert saved["llmcore_session_id"] == "old-one"
        assert "old-one" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_resume_by_id_without_prior_listing(self, tmp_path, make_mock_llmcore):
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume old-two") is True

        assert s.llmcore_session_id == "old-two"
        s._tool_dispatcher.attach_session.assert_called_once_with("old-two")

    @pytest.mark.asyncio
    async def test_resume_by_index_without_prior_listing(self, tmp_path, make_mock_llmcore):
        """An index argument fetches the listing on demand."""
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume 1") is True  # newest = old-two

        assert s.llmcore_session_id == "old-two"

    @pytest.mark.asyncio
    async def test_resume_unknown_id_is_rejected(self, tmp_path, make_mock_llmcore, capsys):
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume nope") is True

        assert s.llmcore_session_id == "live"  # unchanged
        s._tool_dispatcher.attach_session.assert_not_called()
        assert "not found" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_resume_out_of_range_index_is_rejected(
        self, tmp_path, make_mock_llmcore, capsys
    ):
        s = self._make_repl(tmp_path, make_mock_llmcore)
        handler = REPLCommandHandler(s)

        await handler.handle("/resume")
        assert await handler.handle("/resume 99") is True

        assert s.llmcore_session_id == "live"
        assert "No session at index 99" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_resume_without_llmcore(self, tmp_path, capsys):
        s = REPLSession(session_id="x", enable_tui=False)
        s._llmcore = None
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume") is True
        assert "llmcore not available" in capsys.readouterr().out


class TestToolsCommand:
    """F2: /tools lists the dispatcher's aggregated tool bus."""

    @staticmethod
    def _tool(name, *, risk="low", approval=False, description="does things"):
        t = MagicMock()
        t.name = name
        t.risk_level = risk
        t.requires_approval = approval
        t.description = description
        return t

    @pytest.mark.asyncio
    async def test_tools_lists_risk_and_approval_markers(self, capsys):
        source = MagicMock()
        source.name = "mcp:files"
        dispatcher = MagicMock()
        dispatcher.list_tool_entries.return_value = [
            (self._tool("read_file"), None),
            (self._tool("run_command", risk="high", approval=True), source),
        ]
        session = MagicMock()
        session._tool_dispatcher = dispatcher
        handler = REPLCommandHandler(session)

        assert await handler.handle("/tools") is True

        out = capsys.readouterr().out
        assert "read_file" in out
        assert "run_command" in out
        assert "high" in out
        assert "ask" in out  # approval marker
        assert "mcp:files" in out  # source label
        assert "plugins" in out  # direct-list label

    @pytest.mark.asyncio
    async def test_tools_without_dispatcher(self, capsys):
        session = MagicMock()
        session._tool_dispatcher = None
        handler = REPLCommandHandler(session)

        assert await handler.handle("/tools") is True
        assert "not available" in capsys.readouterr().out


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

        # Test-only assertion IO; blocking a test's event loop is fine.
        with open(session_file) as f:  # noqa: ASYNC230
            data = json.load(f)

        assert data["session_id"] == session.session_id
        assert data["turn_count"] == 10
        assert data["tokens_used"] == 5000

    @pytest.mark.asyncio
    async def test_restore_session(self, session):
        """Test session state is restored from file."""
        import json

        # Create a session file (test fixture setup; blocking IO is fine).
        session_file = session._session_dir / f"{session.session_id}.json"
        with open(session_file, "w") as f:  # noqa: ASYNC230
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

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", ["[]", '"x"', "42"])
    async def test_restore_session_non_dict_json_starts_fresh(self, session, payload):
        """Corrupt/truncated saves parsing to a non-dict must not crash startup."""
        session_file = session._session_dir / f"{session.session_id}.json"
        session_file.write_text(payload)

        await session._restore_session()  # must not raise

        assert session._turn_count == 0
        assert session._tokens_used == 0


class TestLLMCoreTranscripts:
    """PR-2: the llmcore session is the source of truth for REPL transcripts."""

    @staticmethod
    def _make_session(tmp_path, session_id="rt-test", **kwargs):
        s = REPLSession(session_id=session_id, enable_tui=False, **kwargs)
        s._data_dir = tmp_path
        s._session_dir = tmp_path / "sessions"
        s._session_dir.mkdir(parents=True, exist_ok=True)
        s._history_file = tmp_path / "history"
        return s

    @staticmethod
    def _write_session_file(session, payload: dict) -> None:
        import json

        path = session._session_dir / f"{session.session_id}.json"
        path.write_text(json.dumps(payload))

    @staticmethod
    def _read_session_file(session) -> dict:
        import json

        path = session._session_dir / f"{session.session_id}.json"
        return json.loads(path.read_text())

    @staticmethod
    def _mock_llmcore_with_history():
        """Mock LLMCore whose get_session returns a stored transcript."""
        from types import SimpleNamespace

        messages = [
            SimpleNamespace(role="system", content="be helpful", timestamp=None),
            SimpleNamespace(role="user", content="hello there", timestamp=None),
            SimpleNamespace(role="assistant", content="hi! how can I help?", timestamp=None),
            SimpleNamespace(role="tool", content='{"result": "ok"}', timestamp=None),
            SimpleNamespace(role="user", content="list files", timestamp=None),
            SimpleNamespace(role="assistant", content="a.py and b.py", timestamp=None),
        ]
        chat_session = SimpleNamespace(id="rt-test", messages=messages)
        llmcore = MagicMock()
        llmcore.get_session = AsyncMock(return_value=chat_session)
        return llmcore

    @pytest.mark.asyncio
    async def test_save_resume_round_trip(self, tmp_path):
        """Save records the llmcore session id; resume rebuilds the transcript."""
        # First run: save the session file.
        s1 = self._make_session(tmp_path)
        s1._turn_count = 2
        s1._tokens_used = 42
        await s1._save_session()

        data = self._read_session_file(s1)
        assert data["llmcore_session_id"] == "rt-test"
        assert data["started_at"]
        assert data["turn_count"] == 2

        # Second run: resume against a mock llmcore holding the transcript.
        s2 = self._make_session(tmp_path)
        s2._llmcore = self._mock_llmcore_with_history()
        assert await s2._session_exists("rt-test") is True

        await s2._restore_session()

        s2._llmcore.get_session.assert_awaited_once_with("rt-test")
        assert s2.llmcore_session_id == "rt-test"
        transcript = s2.get_transcript()
        # system/tool plumbing is excluded from the visible transcript
        assert [t["role"] for t in transcript] == ["user", "assistant", "user", "assistant"]
        assert transcript[0]["content"] == "hello there"
        assert transcript[-1]["content"] == "a.py and b.py"
        assert s2._turn_count == 2
        assert s2._tokens_used == 42

    @pytest.mark.asyncio
    async def test_resume_attaches_to_recorded_llmcore_id(self, tmp_path):
        """Resume attaches to the persisted llmcore session id, not a new one."""
        s = self._make_session(tmp_path, session_id="wid")
        self._write_session_file(
            s,
            {
                "session_id": "wid",
                "llmcore_session_id": "other-llm-id",
                "turn_count": 1,
                "tokens_used": 10,
            },
        )
        s._llmcore = self._mock_llmcore_with_history()

        await s._restore_session()

        assert s.llmcore_session_id == "other-llm-id"
        s._llmcore.get_session.assert_awaited_once_with("other-llm-id")

    @pytest.mark.asyncio
    async def test_old_format_file_tolerated(self, tmp_path):
        """Old-format files (no llmcore_session_id) load without crashing."""
        s = self._make_session(tmp_path, session_id="old-fmt")
        self._write_session_file(
            s, {"session_id": "old-fmt", "turn_count": 25, "tokens_used": 10000}
        )

        # llmcore has no stored session for this id — get_session raises.
        s._llmcore = MagicMock()
        s._llmcore.get_session = AsyncMock(side_effect=Exception("session not found"))

        await s._restore_session()

        assert s._turn_count == 25
        assert s._tokens_used == 10000
        assert s.llmcore_session_id == s.session_id
        assert s.get_transcript() == []

    @pytest.mark.asyncio
    async def test_restore_without_llmcore(self, tmp_path):
        """Restore still works when llmcore is unavailable (behaves as before)."""
        s = self._make_session(tmp_path, session_id="no-llm")
        self._write_session_file(s, {"session_id": "no-llm", "turn_count": 3, "tokens_used": 7})
        s._llmcore = None

        await s._restore_session()

        assert s._turn_count == 3
        assert s.get_transcript() == []

    @pytest.mark.asyncio
    async def test_chat_records_transcript_turns(self, tmp_path):
        """Live turns are appended to the transcript as they happen."""
        s = self._make_session(tmp_path)
        s._run_cognitive_cycle = AsyncMock(return_value="the answer")

        await s._chat("what is up?")

        transcript = s.get_transcript()
        assert transcript[0]["role"] == "user"
        assert transcript[0]["content"] == "what is up?"
        assert transcript[1]["role"] == "assistant"
        assert transcript[1]["content"] == "the answer"

    @pytest.mark.asyncio
    async def test_plain_chat_uses_llmcore_session_id(self, tmp_path):
        """The plain-chat fallback sends the llmcore session id, not the wairu id."""
        s = self._make_session(tmp_path, session_id="wid")
        s.llmcore_session_id = "llm-xyz"
        s._tool_dispatcher = None
        s._llmcore = MagicMock()
        s._llmcore.chat = AsyncMock(return_value="ok")

        out = await s._run_cognitive_cycle("hello")

        assert out == "ok"
        assert s._llmcore.chat.call_args.kwargs["session_id"] == "llm-xyz"

    @pytest.mark.asyncio
    async def test_history_command_shows_restored_turns(self, tmp_path, capsys):
        """/history renders the transcript restored from llmcore."""
        s = self._make_session(tmp_path)
        s._llmcore = self._mock_llmcore_with_history()
        self._write_session_file(s, {"session_id": "rt-test", "llmcore_session_id": "rt-test"})
        await s._restore_session()

        handler = REPLCommandHandler(s)
        result = await handler.handle("/history")

        assert result is True
        out = capsys.readouterr().out
        assert "Conversation History" in out
        assert "hello there" in out
        assert "a.py and b.py" in out
