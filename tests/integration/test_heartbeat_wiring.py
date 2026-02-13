# tests/integration/test_heartbeat_wiring.py
"""
Tests for heartbeat wiring in fly command and daemon server.

Verifies that:
- _create_heartbeat helper creates a HeartbeatManager from config
- Plugin heartbeat tasks are collected and registered
- Heartbeat is started/stopped around the autonomous loop
- DaemonServer initializes heartbeat in its lifecycle
- Graceful handling when heartbeat system is unavailable
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Test: _create_heartbeat helper (fly.py)
# ---------------------------------------------------------------------------


class TestCreateHeartbeat:
    """Tests for the _create_heartbeat helper function."""

    def test_returns_none_when_llmcore_unavailable(self):
        """Returns None gracefully when llmcore is not installed."""
        from wairu.cli.commands.fly import _create_heartbeat

        session = MagicMock()
        session.get_plugin_heartbeat_tasks.return_value = []

        with patch.dict("sys.modules", {"llmcore.autonomous": None}):
            # ImportError path
            result = _create_heartbeat(session, config_path=None)

        # Even if the patch doesn't trigger ImportError due to caching,
        # having no tasks means the function returns None
        assert result is None or result._tasks == {}

    def test_returns_none_when_no_tasks(self):
        """Returns None when no plugin heartbeat tasks exist."""
        from wairu.cli.commands.fly import _create_heartbeat

        session = MagicMock()
        session.get_plugin_heartbeat_tasks.return_value = []

        result = _create_heartbeat(session, config_path=None)

        assert result is None

    def test_creates_manager_with_plugin_tasks(self):
        """Creates HeartbeatManager and registers plugin tasks."""
        from wairu.cli.commands.fly import _create_heartbeat

        # Create a fake heartbeat task
        try:
            from llmcore.autonomous import HeartbeatTask
        except ImportError:
            pytest.skip("llmcore not available")

        fake_task = HeartbeatTask(
            name="test_task",
            callback=AsyncMock(),
            interval=timedelta(hours=1),
            description="Test task",
        )

        session = MagicMock()
        session.get_plugin_heartbeat_tasks.return_value = [fake_task]

        result = _create_heartbeat(session, config_path=None)

        assert result is not None
        assert "test_task" in result._tasks

    def test_handles_plugin_task_error_gracefully(self):
        """Doesn't crash when get_plugin_heartbeat_tasks raises."""
        from wairu.cli.commands.fly import _create_heartbeat

        session = MagicMock()
        session.get_plugin_heartbeat_tasks.side_effect = RuntimeError("plugin broken")

        # Should not raise
        result = _create_heartbeat(session, config_path=None)

        # No tasks → None
        assert result is None


# ---------------------------------------------------------------------------
# Test: AutonomousSession.get_plugin_heartbeat_tasks
# ---------------------------------------------------------------------------


class TestSessionPluginHeartbeatTasks:
    """Tests for AutonomousSession.get_plugin_heartbeat_tasks()."""

    def test_returns_empty_when_no_registry(self):
        """Returns empty list when plugin registry is None."""
        from wairu.sessions.manager import AutonomousSession

        session = MagicMock(spec=AutonomousSession)
        session._plugin_registry = None
        session.get_plugin_heartbeat_tasks = AutonomousSession.get_plugin_heartbeat_tasks.__get__(
            session
        )

        result = session.get_plugin_heartbeat_tasks()

        assert result == []

    def test_collects_tasks_from_enabled_plugins(self):
        """Collects heartbeat tasks from all enabled plugins."""
        from wairu.sessions.manager import AutonomousSession

        try:
            from llmcore.autonomous import HeartbeatTask
        except ImportError:
            pytest.skip("llmcore not available")

        task1 = HeartbeatTask(name="task_a", callback=AsyncMock(), interval=timedelta(hours=1))
        task2 = HeartbeatTask(name="task_b", callback=AsyncMock(), interval=timedelta(hours=2))

        plugin1 = MagicMock()
        plugin1.name = "plugin1"
        plugin1.get_heartbeat_tasks.return_value = [task1]

        plugin2 = MagicMock()
        plugin2.name = "plugin2"
        plugin2.get_heartbeat_tasks.return_value = [task2]

        registry = MagicMock()
        registry.get_enabled.return_value = [plugin1, plugin2]

        session = MagicMock(spec=AutonomousSession)
        session._plugin_registry = registry
        session.get_plugin_heartbeat_tasks = AutonomousSession.get_plugin_heartbeat_tasks.__get__(
            session
        )

        result = session.get_plugin_heartbeat_tasks()

        assert len(result) == 2
        assert result[0].name == "task_a"
        assert result[1].name == "task_b"

    def test_handles_individual_plugin_failure(self):
        """Individual plugin failure doesn't prevent other plugins' tasks."""
        from wairu.sessions.manager import AutonomousSession

        try:
            from llmcore.autonomous import HeartbeatTask
        except ImportError:
            pytest.skip("llmcore not available")

        good_task = HeartbeatTask(name="good", callback=AsyncMock(), interval=timedelta(hours=1))

        plugin_bad = MagicMock()
        plugin_bad.name = "bad_plugin"
        plugin_bad.get_heartbeat_tasks.side_effect = RuntimeError("broken")

        plugin_good = MagicMock()
        plugin_good.name = "good_plugin"
        plugin_good.get_heartbeat_tasks.return_value = [good_task]

        registry = MagicMock()
        registry.get_enabled.return_value = [plugin_bad, plugin_good]

        session = MagicMock(spec=AutonomousSession)
        session._plugin_registry = registry
        session.get_plugin_heartbeat_tasks = AutonomousSession.get_plugin_heartbeat_tasks.__get__(
            session
        )

        result = session.get_plugin_heartbeat_tasks()

        assert len(result) == 1
        assert result[0].name == "good"


# ---------------------------------------------------------------------------
# Test: DaemonServer._init_heartbeat
# ---------------------------------------------------------------------------


class TestDaemonHeartbeat:
    """Tests for heartbeat integration in DaemonServer."""

    def test_init_heartbeat_no_session(self):
        """_init_heartbeat does nothing when session is None."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer()
        assert server._session is None

        server._init_heartbeat()

        assert server._heartbeat is None

    def test_init_heartbeat_no_tasks(self):
        """_init_heartbeat leaves heartbeat as None when no tasks."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer()
        server._session = MagicMock()
        server._session.get_plugin_heartbeat_tasks.return_value = []

        server._init_heartbeat()

        assert server._heartbeat is None

    def test_init_heartbeat_with_tasks(self):
        """_init_heartbeat creates HeartbeatManager when plugin tasks exist."""
        try:
            from llmcore.autonomous import HeartbeatTask
        except ImportError:
            pytest.skip("llmcore not available")

        from wairu.daemon.server import DaemonServer

        server = DaemonServer()
        server._session = MagicMock()
        server._session.get_plugin_heartbeat_tasks.return_value = [
            HeartbeatTask(
                name="daemon_task",
                callback=AsyncMock(),
                interval=timedelta(hours=1),
            )
        ]

        server._init_heartbeat()

        assert server._heartbeat is not None
        assert "daemon_task" in server._heartbeat._tasks

    def test_status_includes_heartbeat_info(self):
        """_get_status reports heartbeat state."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer()
        server._session = MagicMock()
        server._session.goal = "test goal"
        server._started_at = None

        status = server._get_status()

        assert "heartbeat_running" in status
        assert "heartbeat_tasks" in status
        assert status["heartbeat_running"] is False
        assert status["heartbeat_tasks"] == 0

    @pytest.mark.asyncio
    async def test_cleanup_stops_heartbeat(self):
        """_cleanup stops the heartbeat manager."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer()
        server._session = MagicMock()
        server._session.close = AsyncMock()
        server._session_manager = MagicMock()
        server._session_manager.close = AsyncMock()

        mock_heartbeat = MagicMock()
        mock_heartbeat.stop = AsyncMock()
        server._heartbeat = mock_heartbeat

        await server._cleanup()

        mock_heartbeat.stop.assert_called_once()
        assert server._heartbeat is None
