# tests/integration/test_plugin_integration.py
"""
Integration tests for plugin system wiring into AutonomousSession.

Tests:
- PluginRegistry initialises during AutonomousSession.initialize()
- Plugin tools are included in system prompt
- Plugin lifecycle (session start/end) is called
- Session close shuts down plugins
- Graceful degradation if plugins fail
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture
def mock_manager(tmp_path):
    """Create a mock SessionManager with temp data dir."""
    from wairu.sessions.manager import SessionManager

    mgr = SessionManager(data_dir=tmp_path / "wairu_data")
    mgr.config_path = None
    return mgr


@pytest.fixture
async def session(mock_manager):
    """Create an AutonomousSession that skips LLMCore init."""
    from wairu.sessions.manager import AutonomousSession

    sess = AutonomousSession(
        session_id="test-001",
        goal="test goal",
        provider=None,
        model=None,
        max_iterations=3,
        max_cost_usd=1.0,
        deadline=None,
        manager=mock_manager,
    )
    return sess


# ======================================================================
# Tests
# ======================================================================


class TestPluginRegistryWiring:
    """Test that PluginRegistry is wired into AutonomousSession."""

    @pytest.mark.asyncio
    async def test_plugin_registry_initialised(self, session):
        """AutonomousSession.initialize() should create a PluginRegistry."""
        # Patch LLMCore.create to avoid real provider init
        with patch("wairu.sessions.manager.LLMCore", create=True) as mock_cls:
            mock_core = AsyncMock()
            mock_cls.create = AsyncMock(return_value=mock_core)

            # Also patch the import path for LLMCore
            with patch.dict("sys.modules", {}):
                await session._init_plugin_registry()

        assert session._plugin_registry is not None
        assert "shell" in session._plugin_registry

    @pytest.mark.asyncio
    async def test_plugin_tools_accessible(self, session):
        """get_plugin_tools() should return tools from enabled plugins."""
        await session._init_plugin_registry()

        tools = session.get_plugin_tools()
        assert len(tools) >= 3  # run_command, read_file, write_file
        tool_names = {t.name for t in tools}
        assert "run_command" in tool_names

    @pytest.mark.asyncio
    async def test_get_plugin_tools_without_registry(self, session):
        """get_plugin_tools() should return empty list if no registry."""
        assert session._plugin_registry is None
        assert session.get_plugin_tools() == []

    @pytest.mark.asyncio
    async def test_system_prompt_includes_tools(self, session):
        """_build_system_prompt() should include plugin tools."""
        await session._init_plugin_registry()

        prompt = await session._build_system_prompt()
        assert "Available Tools" in prompt
        assert "run_command" in prompt
        assert "read_file" in prompt
        assert "write_file" in prompt

    @pytest.mark.asyncio
    async def test_system_prompt_without_plugins(self, session):
        """_build_system_prompt() should work without plugins."""
        prompt = await session._build_system_prompt()
        assert "GOAL_COMPLETE" in prompt
        assert "Available Tools" not in prompt

    @pytest.mark.asyncio
    async def test_close_shuts_down_plugins(self, session):
        """close() should call PluginRegistry.shutdown()."""
        await session._init_plugin_registry()
        assert session._plugin_registry is not None

        await session.close()
        assert session._plugin_registry is None

    @pytest.mark.asyncio
    async def test_close_without_plugins(self, session):
        """close() should work even when no plugins are loaded."""
        await session.close()  # Should not raise

    @pytest.mark.asyncio
    async def test_plugin_init_failure_is_non_fatal(self, session):
        """If PluginRegistry fails to init, the session should still work."""
        with patch(
            "wairu.plugins.registry.PluginRegistry.discover_and_load",
            side_effect=RuntimeError("Plugin discovery failed"),
        ):
            await session._init_plugin_registry()

        # Plugin registry should be None (failed init is caught and cleared)
        assert session._plugin_registry is None

        # Session should still build a prompt
        prompt = await session._build_system_prompt()
        assert "GOAL_COMPLETE" in prompt


class TestPluginCLIRegistration:
    """Test that the plugin command is registered in main.py."""

    def test_plugin_command_registered(self):
        """The 'plugin' command should be registered in the Typer app."""
        from wairu.cli.main import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "plugin" in command_names


class TestPluginImports:
    """Test that public API imports work correctly."""

    def test_import_from_plugins_package(self):
        from wairu.plugins import (
            PluginBase,
            PluginMetadata,
            PluginRegistry,
            ToolDefinition,
            WairuPlugin,
            tool,
        )

        assert WairuPlugin is not None
        assert PluginBase is WairuPlugin
        assert tool is not None
        assert ToolDefinition is not None
        assert PluginRegistry is not None

    def test_import_builtin_plugins(self):
        from wairu.plugins.builtin import BUILTIN_PLUGINS, ShellPlugin

        assert ShellPlugin in BUILTIN_PLUGINS
        assert len(BUILTIN_PLUGINS) >= 1

    def test_import_shell_plugin_directly(self):
        from wairu.plugins.builtin.shell import ShellPlugin

        assert ShellPlugin.name == "shell"
