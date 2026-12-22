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

    def test_recorded_binding_allows_sqlite_tuning_without_relaxing_store_identity(self, session):
        from wairu.sessions.coding_receipts import RECORDED_PROJECT_BINDING, RECORDED_SQLITE_CONNECTION_BINDING

        store = {"type": "sqlite", "path": "sessions.db"}
        session._config = {"storage": {
            "session": store, "sqlite": {"journal_mode": "preserve", "busy_timeout_ms": 5000},
        }}
        policy = RECORDED_SQLITE_CONNECTION_BINDING
        current = session._recorded_binding(policy)
        legacy = session._recorded_binding(RECORDED_PROJECT_BINDING)
        assert session._matches_recorded_binding(legacy, RECORDED_PROJECT_BINDING)

        session._config["storage"]["sqlite"] = {"journal_mode": "wal", "busy_timeout_ms": 15000}
        assert session._matches_recorded_binding(current, policy)
        assert not session._matches_recorded_binding(legacy, RECORDED_PROJECT_BINDING)
        session._config["storage"]["sqlite"]["future_option"] = True
        assert not session._matches_recorded_binding(current, policy)
        session._config["storage"].pop("sqlite")
        assert session._matches_recorded_binding(current, policy)
        session._config["storage"]["session"] = {**store, "path": "different.db"}
        assert not session._matches_recorded_binding(current, policy)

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
    async def test_configured_llm_error_is_surfaced_not_stubbed(self, session):
        """Regression: a configured-but-failing LLM must show the real error,
        never the dev echo. A 401/unknown-model/network failure used to be
        swallowed and replaced with 'I received your message: ...'."""
        from llmcore.exceptions import ProviderError

        session._plugin_registry = None
        session._tool_dispatcher = MagicMock()
        session._tool_dispatcher.run_turn = AsyncMock(
            side_effect=ProviderError("openai", "private response payload", status_code=401)
        )
        session._llmcore = MagicMock()
        session._llmcore.chat = AsyncMock()

        out = await session._run_cognitive_cycle("write a powershell script")

        assert "401" in out and "failed" in out.lower()
        assert "/login" in out and "private response payload" not in out
        assert "I received your message" not in out
        session._llmcore.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_llm_configured_says_so(self, session):
        """With neither dispatcher nor llmcore, the reply states no model is
        configured — not a fake assistant response."""
        session._plugin_registry = None
        session._tool_dispatcher = None
        session._llmcore = None

        out = await session._run_cognitive_cycle("hello there")

        assert "no language model is configured" in out.lower()
        assert "I received your message" not in out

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


class TestREPLConfigResolution:
    """The REPL resolves config exactly like fly: defaults + (--config OR
    the user config file created by `wairu init`)."""

    def test_no_cli_config_falls_back_to_user_config(self, tmp_path, monkeypatch):
        user_cfg = tmp_path / "config.toml"
        user_cfg.write_text('[wairu.hooks]\npre_tool = "exit 1"\n', encoding="utf-8")
        monkeypatch.setattr("wairu.config.get_user_config_path", lambda: user_cfg)

        session = REPLSession(config_path=None, enable_tui=False)
        config = session._read_effective_config().values

        # The user config's hooks section is honored without --config …
        assert config["wairu"]["hooks"]["pre_tool"] == "exit 1"
        # … layered on top of the packaged defaults.
        assert config["wairu"]["memory"]["long_term"] is False

    def test_explicit_cli_config_replaces_user_config(self, tmp_path, monkeypatch):
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text('[wairu.hooks]\npre_tool = "exit 1"\n', encoding="utf-8")
        cli_cfg = tmp_path / "cli.toml"
        cli_cfg.write_text("[wairu.budget]\nwarn_usd = 5.0\n", encoding="utf-8")
        monkeypatch.setattr("wairu.config.get_user_config_path", lambda: user_cfg)

        session = REPLSession(config_path=cli_cfg, enable_tui=False)
        config = session._read_effective_config().values

        assert config["wairu"]["budget"]["warn_usd"] == 5.0
        # An explicit --config replaces (not layers over) the user config.
        assert "pre_tool" not in config["wairu"]["hooks"]

    def test_missing_files_degrade_to_packaged_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "wairu.config.get_user_config_path", lambda: tmp_path / "nope.toml"
        )
        session = REPLSession(config_path=None, enable_tui=False)
        config = session._read_effective_config().values
        assert config["wairu"]["default_provider"] == ""
        assert config["llmcore"]["default_provider"] == "ollama"


class TestREPLCommandHandler:
    """Test REPL command handler."""

    @pytest.fixture
    def handler(self):
        """Create a test command handler."""
        mock_session = MagicMock()
        mock_session.session_id = "test-session"
        mock_session._goal_manager = None
        mock_session.conversation_goal_command = AsyncMock(return_value="No conversation goal.")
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
    async def test_schedule_command_uses_the_workspace_registry(self, handler, tmp_path, monkeypatch, capsys):
        from wairu.sessions.journal import SessionJournal
        from wairu.sessions.schedule_rules import ScheduleRule
        from wairu.sessions.workflow_schedules import WorkflowSchedules
        from wairu.sessions.workflows import Workflows

        monkeypatch.chdir(tmp_path)
        journal = SessionJournal(tmp_path / "journal")
        monkeypatch.setattr("wairu.repl.schedule_commands.default_journal", lambda: journal)
        schedules = WorkflowSchedules(Workflows(journal, tmp_path))
        enrolled = schedules.create({"sha256": "a" * 64, "ritual": "fixture/owner"}, ScheduleRule(anchor_utc=10), 60)
        schedule = enrolled["id"]
        assert await handler.handle("/schedule list workflow")
        assert "fixture/owner" in capsys.readouterr().out
        assert await handler.handle(f"/schedule edit workflow {schedule} 1 --at 2050-01-01T00:00:00Z")
        view = schedules.show(schedule)
        assert view["revision"] == 2 and view["next_occurrences"] == ["2050-01-01T00:00:00Z"]
        assert "Command receipt" in capsys.readouterr().out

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
        result = await handler.handle("/model show")
        assert result is True

    @pytest.mark.asyncio
    async def test_model_command_set(self, handler, monkeypatch):
        """Typed model selection goes through the same validated route API."""
        from wairu.repl import route_picker

        parse = MagicMock(return_value=("openrouter", "group/model"))
        apply = AsyncMock(return_value=route_picker.RouteChoice("openrouter", "group/model", "high"))
        monkeypatch.setattr(route_picker, "parse_model_reference", parse)
        monkeypatch.setattr(route_picker, "apply_route", apply)
        result = await handler.handle("/model openrouter:group/model --effort high")
        assert result is True
        parse.assert_called_once_with(handler.session, "openrouter:group/model")
        apply.assert_awaited_once_with(handler.session, provider="openrouter", model="group/model", effort="high")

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
        """The core command registration order stays stable."""
        names = [spec.name for spec in handler.registry.specs()]
        prefix = ["help", "quit", "goal", "status", "clear", "history", "session", "save", "model"]
        assert [name for name in names if name in prefix] == prefix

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

    async def test_recorded_resume_uses_the_workspace_parent_and_keeps_staged_images(
        self, tmp_path, monkeypatch, capsys,
    ):
        from tests.unit.test_session_history import add_turn
        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_history import SessionSelection

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        workspace = str(tmp_path.resolve())
        journal = default_journal()
        turn = add_turn(journal, "pending-parent", "Earlier input", workspace=workspace)
        add_turn(journal, "foreign-parent", "Foreign input", workspace=f"{workspace}/other")
        s = REPLSession(session_id="current", enable_tui=False, record_turns=True)
        s._llmcore = MagicMock(list_sessions=AsyncMock(), get_session=AsyncMock())
        handler = REPLCommandHandler(s)

        assert await handler.handle("/resume") is True
        output = capsys.readouterr().out
        assert "pending-parent" in output and "foreign-parent" not in output
        s._llmcore.list_sessions.assert_not_awaited()
        assert await handler.handle("/resume foreign-parent") is True
        assert "Unknown recorded session in this workspace" in capsys.readouterr().out
        s._llmcore.get_session.assert_not_awaited()

        s._pending_attachments.append({"media_type": "image/png"})
        assert await handler.handle("/resume pending-parent") is True
        assert "Clear staged images" in capsys.readouterr().out
        assert s.session_selection is None
        assert await handler.handle("/image clear") is True
        assert await handler.handle("/resume pending-parent") is False
        assert s.session_selection == SessionSelection("pending-parent", turn, engine="lite")
        assert s.llmcore_session_id == s.session_id == "current"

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
    """/tools describes the cached dispatcher catalog and active persona."""

    @pytest.mark.asyncio
    async def test_tools_lists_risk_and_approval_markers(self, capsys):
        from wairu.plugins.base import ToolDefinition
        from wairu.sessions.tool_dispatch import ToolDispatcher

        session = MagicMock()
        session._llmcore = None
        session._tool_dispatcher = ToolDispatcher(None, "sid", tools=[
            ToolDefinition("read_file", "Read files", {}, AsyncMock()),
            ToolDefinition("run_command", "Run a command", {}, AsyncMock(), requires_approval=True, risk_level="high"),
        ], tool_allow={"read_file"})
        handler = REPLCommandHandler(session)
        assert await handler.handle("/tools") is True
        out = capsys.readouterr().out
        assert "read_file" in out
        assert "run_command" not in out and "1 persona-blocked tools" in out
        assert await handler.handle("/tools explain run_command") is True
        out = capsys.readouterr().out
        assert "run_command" in out and "high" in out and "ask" in out
        assert "persona blocked" in out and "plugins" in out

    @pytest.mark.asyncio
    async def test_tools_without_dispatcher(self, capsys):
        session = MagicMock()
        session._tool_dispatcher = None
        handler = REPLCommandHandler(session)

        assert await handler.handle("/tools") is True
        assert "not available" in capsys.readouterr().out


class TestTodoPanel:
    """F2: compact plan panel rendered after turns when todos exist."""

    def test_create_todo_panel_renders_checklist(self):
        from rich.console import Console

        from wairu.tui.components import create_todo_panel

        panel = create_todo_panel(
            [
                {"id": "1", "content": "write tests", "status": "completed"},
                {"id": "2", "content": "fix the bug", "status": "in_progress"},
                {"id": "3", "content": "ship it", "status": "pending"},
                {"id": "4", "content": "old idea", "status": "cancelled"},
            ]
        )
        console = Console(record=True, width=60)
        console.print(panel)
        out = console.export_text()
        assert "write tests" in out
        assert "fix the bug" in out
        assert "☑" in out  # completed
        assert "▸" in out  # in_progress
        assert "☐" in out  # pending
        assert "✗" in out  # cancelled
        assert "1/4 done" in out

    @staticmethod
    def _session_with_todos(todos):
        s = REPLSession(session_id="todo-test", enable_tui=True)
        plugin = MagicMock()
        plugin.todo_read = AsyncMock(return_value={"count": len(todos), "todos": todos})
        registry = MagicMock()
        registry.is_enabled.return_value = True
        registry.get.return_value = plugin
        s._plugin_registry = registry
        s._run_cognitive_cycle = AsyncMock(return_value="done")
        return s, plugin

    @pytest.mark.asyncio
    async def test_panel_shown_after_turn_with_items(self, capsys):
        s, _ = self._session_with_todos(
            [{"id": "1", "content": "step one", "status": "in_progress"}]
        )
        await s._chat("hi")
        out = capsys.readouterr().out
        assert "Plan" in out
        assert "step one" in out

    @pytest.mark.asyncio
    async def test_no_panel_when_list_empty(self, capsys):
        s, _ = self._session_with_todos([])
        await s._chat("hi")
        assert "Plan" not in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_no_panel_when_plugin_disabled(self, capsys):
        s, plugin = self._session_with_todos(
            [{"id": "1", "content": "hidden", "status": "pending"}]
        )
        s._plugin_registry.is_enabled.return_value = False
        await s._chat("hi")
        plugin.todo_read.assert_not_awaited()
        assert "hidden" not in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_panel_failure_is_nonfatal(self, capsys):
        s, plugin = self._session_with_todos([])
        plugin.todo_read = AsyncMock(side_effect=RuntimeError("boom"))
        await s._chat("hi")  # must not raise
        assert "done" in capsys.readouterr().out  # the answer still rendered


class TestCostCommand:
    """F2/F12: /cost shows wairu counters + best-effort llmcore stats."""

    @staticmethod
    def _handler(llmcore):
        session = MagicMock()
        session.llmcore_session_id = "llm-1"
        session._llmcore = llmcore
        session.get_session_info.return_value = {
            "session_id": "s",
            "turn_count": 2,
            "tokens_used": 4321,
            "provider": "mock",
            "model": "mock-model",
        }
        return REPLCommandHandler(session)

    @pytest.mark.asyncio
    async def test_cost_with_llmcore_stats_and_estimate(self, capsys):
        from types import SimpleNamespace

        llm = MagicMock()
        llm.get_session_token_stats = AsyncMock(
            return_value=SimpleNamespace(
                total_prompt_tokens=1200,
                total_completion_tokens=300,
                total_tokens=1500,
                interaction_count=3,
                total_cached_tokens=0,
            )
        )
        llm.estimate_session_cost = AsyncMock(
            return_value=SimpleNamespace(
                pricing_source="model_card", total_cost=0.1234, currency="USD"
            )
        )
        handler = self._handler(llm)

        assert await handler.handle("/cost") is True

        out = capsys.readouterr().out
        assert "4,321" in out  # wairu counter
        assert "1,500" in out  # llmcore total
        assert "0.1234" in out
        llm.get_session_token_stats.assert_awaited_once_with("llm-1")
        llm.estimate_session_cost.assert_awaited_once_with("llm-1")

    @pytest.mark.asyncio
    async def test_cost_hides_estimate_when_pricing_unavailable(self, capsys):
        from types import SimpleNamespace

        llm = MagicMock()
        llm.get_session_token_stats = AsyncMock(
            return_value=SimpleNamespace(
                total_prompt_tokens=10,
                total_completion_tokens=5,
                total_tokens=15,
                interaction_count=1,
                total_cached_tokens=0,
            )
        )
        llm.estimate_session_cost = AsyncMock(
            return_value=SimpleNamespace(pricing_source="unavailable", total_cost=0.0)
        )
        handler = self._handler(llm)

        assert await handler.handle("/cost") is True
        out = capsys.readouterr().out
        assert "Estimated cost" not in out
        assert "15" in out

    @pytest.mark.asyncio
    async def test_cost_degrades_without_llmcore_stats_api(self, capsys, make_mock_llmcore):
        # conftest MockLLMCore has neither stats nor estimate methods.
        handler = self._handler(make_mock_llmcore())

        assert await handler.handle("/cost") is True
        out = capsys.readouterr().out
        assert "4,321" in out
        assert "stats unavailable" in out

    @pytest.mark.asyncio
    async def test_cost_swallows_stats_errors(self, capsys):
        llm = MagicMock()
        llm.get_session_token_stats = AsyncMock(side_effect=RuntimeError("no session"))
        llm.estimate_session_cost = AsyncMock(side_effect=RuntimeError("no session"))
        handler = self._handler(llm)

        assert await handler.handle("/cost") is True
        assert "4,321" in capsys.readouterr().out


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

    @pytest.mark.asyncio
    async def test_restore_uses_recorded_prompts_and_filters_only_complete_native_feedback(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from llmcore.models import Message

        from wairu.integrations.grimoire_runtime import bundled_runtime
        from wairu.sessions import session_history
        from wairu.sessions.coding_receipts import history_receipt
        from wairu.sessions.journal import contract_digest

        default = bundled_runtime().render("wairu/turn/continuation_direct_answer")

        def message(role, text, **fields):
            return Message(role=role, content=text, **fields)

        messages = [
            message("user", "A plain prompt"),
            message("assistant", "", tool_calls=[{"id": "inherited"}]),
            message("tool", "Raw result", tool_call_id="inherited"),
            message("user", default),
            message("assistant", "An imported answer"),
            message("user", "Accepted plan and private instructions before the actual request"),
            message("assistant", "Opening commentary", tool_calls=[{"id": "seen"}]),
            message("tool", "Another raw result", tool_call_id="seen"),
            message("user", "An older custom continuation"),
            message("assistant", "Raw accepted reply", id="confirmed"),
            message("tool", "An orphan result", tool_call_id="orphan"),
            message("user", default),
            message("assistant", "The literal user prompt was retained"),
        ]
        settings = {"type": "json", "path": str(tmp_path)}
        ranges = [{"start": 5, "end": 10, "asked_at": "2026-01-02T09:30:00Z", "answered_at": "2026-01-02T09:30:04Z",
                   "storage": contract_digest(settings), "assistant_id": "confirmed", "native_answer": "Raw accepted reply",
                   "digest": history_receipt(messages[:10], exclude_tokens=True)["digest"],
                   "prompt": "Actual operator request", "response": "Displayed answer", "background": False}]
        monkeypatch.setattr(session_history, "recorded_transcript_ranges", lambda *args: ranges)
        s = self._make_session(tmp_path)
        self._write_session_file(s, {"session_id": s.session_id, "llmcore_session_id": s.session_id, "turn_count": 7})
        s._llmcore = SimpleNamespace(get_session=AsyncMock(return_value=SimpleNamespace(messages=messages)),
                                     get_runtime_config=lambda section: settings)
        await s._restore_session()
        assert [turn["content"] for turn in s.get_transcript()] == [
            "A plain prompt", "An imported answer", "Actual operator request", "Displayed answer", default,
            "The literal user prompt was retained",
        ]
        assert s.get_transcript()[2]["timestamp"] == ranges[0]["asked_at"] and s._turn_count == 3
        s._run_cognitive_cycle = AsyncMock(return_value="One new reply")
        await s._chat("One new user turn")
        assert s._turn_count == 4 and s._turn_correlation_ids[4] == "repl-rt-test-t8"
        assert len(messages) == 13 and messages[3].content == default

        messages[5].content += " with an out-of-band change"
        await s._rebuild_transcript_from_llmcore()
        assert "Actual operator request" not in {turn["content"] for turn in s.get_transcript()}
        assert "An older custom continuation" in {turn["content"] for turn in s.get_transcript()}


class TestUsageFooterAndBudget:
    """F12: per-turn usage footer + [wairu.budget] one-shot warnings."""

    @staticmethod
    def _session_with_tally(tally):
        from types import SimpleNamespace

        s = REPLSession(session_id="usage-test", enable_tui=False)
        s._run_cognitive_cycle = AsyncMock(return_value="done")
        s._tool_dispatcher = SimpleNamespace(usage_tally=tally)
        return s

    @pytest.mark.asyncio
    async def test_footer_rendered_after_turn(self, capsys):
        from wairu.sessions.usage import UsageTally

        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(1200, 300)
        s = self._session_with_tally(tally)

        await s._chat("hi")

        out = capsys.readouterr().out
        assert "tokens: in 1,200 / out 300" in out
        assert "turn 1" in out
        assert "est $" not in out  # no pricing → no cost segment
        assert s._tokens_used == 1500

    @pytest.mark.asyncio
    async def test_footer_includes_cost_when_priced(self, capsys):
        from wairu.sessions.usage import UsageTally

        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(100, 10, cost_usd=0.0123)
        s = self._session_with_tally(tally)

        await s._chat("hi")

        assert "est $0.0123" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_no_footer_without_dispatcher_or_metered_usage(self, capsys):
        from wairu.sessions.usage import UsageTally

        s = self._session_with_tally(UsageTally())  # no metered calls
        await s._chat("hi")
        s._tool_dispatcher = None  # no dispatcher at all
        await s._chat("hi again")

        out = capsys.readouterr().out
        assert "tokens: in" not in out
        assert s._tokens_used == 0

    @pytest.mark.asyncio
    async def test_budget_warning_fires_once(self, capsys):
        from wairu.sessions.usage import BudgetWatcher, UsageTally

        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(90, 20)  # 110 tokens >= 100
        s = self._session_with_tally(tally)
        s._budget_watcher = BudgetWatcher(warn_tokens=100)

        await s._chat("first")
        first = capsys.readouterr().out
        await s._chat("second")
        second = capsys.readouterr().out

        assert "Budget warning" in first
        assert "warn_tokens=100" in first
        assert "Budget warning" not in second  # never repeats

    def test_build_budget_watcher_from_config(self):
        s = REPLSession(session_id="budget-cfg", enable_tui=False)
        s._config = {"wairu": {"budget": {"warn_tokens": 5000, "warn_usd": 2.5}}}
        watcher = s._build_budget_watcher()
        assert watcher is not None
        assert watcher.warn_tokens == 5000
        assert watcher.warn_usd == pytest.approx(2.5)

        s._config = {"wairu": {"budget": {"warn_tokens": 0, "warn_usd": 0.0}}}
        assert s._build_budget_watcher() is None
        s._config = {}
        assert s._build_budget_watcher() is None


class TestCostCommandTally:
    """F12: /cost renders the dispatcher's live UsageTally."""

    @staticmethod
    def _handler_with_tally(tally):
        from types import SimpleNamespace

        session = MagicMock()
        session.llmcore_session_id = "llm-1"
        session._llmcore = None
        session._tool_dispatcher = SimpleNamespace(usage_tally=tally)
        session.get_session_info.return_value = {
            "session_id": "s",
            "turn_count": 2,
            "tokens_used": 1500,
            "provider": "mock",
            "model": "mock-model",
        }
        return REPLCommandHandler(session)

    @pytest.mark.asyncio
    async def test_cost_shows_tally_and_last_turn(self, capsys):
        from wairu.sessions.usage import UsageTally

        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(1000, 200, cost_usd=0.01)
        tally.begin_turn()
        tally.record_call(500, 100, cost_usd=0.005)
        tally.record_unmetered()
        handler = self._handler_with_tally(tally)

        assert await handler.handle("/cost") is True
        out = capsys.readouterr().out
        assert "1,500" in out  # this-run input tokens
        assert "300" in out  # this-run output tokens
        assert "2 (+1 unmetered)" in out
        assert "$0.0150" in out  # session est. cost
        assert "in 500 / out 100" in out  # last turn slice
        assert "$0.0050" in out

    @pytest.mark.asyncio
    async def test_cost_omits_tally_rows_without_usage(self, capsys):
        from wairu.sessions.usage import UsageTally

        handler = self._handler_with_tally(UsageTally())

        assert await handler.handle("/cost") is True
        out = capsys.readouterr().out
        assert "This run" not in out
        assert "Last turn" not in out


class TestCleanAssistantText:
    """The REPL strips reasoning blocks + control tokens from displayed replies."""

    def test_strips_think_block(self):
        from wairu.repl.session import clean_assistant_text

        out = clean_assistant_text("<think>secret reasoning</think>The answer is 42.")
        assert out == "The answer is 42."
        assert "reasoning" not in out

    def test_strips_control_tokens(self):
        from wairu.repl.session import clean_assistant_text

        out = clean_assistant_text("The disk is full.\n\nGOAL_COMPLETE.")
        assert "GOAL_COMPLETE" not in out
        assert "The disk is full." in out

    def test_strips_needs_markers_keeps_question(self):
        from wairu.repl.session import clean_assistant_text

        out = clean_assistant_text("NEEDS_CLARIFICATION: which directory?")
        assert "NEEDS_CLARIFICATION" not in out
        assert "which directory?" in out

    def test_reasoning_or_token_only_returns_notice_not_internals(self):
        from wairu.repl.session import clean_assistant_text

        # A response that is ONLY a think block or a bare control token must
        # not surface the raw internals — a clear notice instead.
        out = clean_assistant_text("<think>only thoughts</think>")
        assert out and "<think>" not in out and "only thoughts" not in out
        out2 = clean_assistant_text("GOAL_COMPLETE")
        assert out2 and "GOAL_COMPLETE" not in out2

    def test_empty_passthrough(self):
        from wairu.repl.session import clean_assistant_text

        assert clean_assistant_text("") == ""
        assert clean_assistant_text(None) == ""
