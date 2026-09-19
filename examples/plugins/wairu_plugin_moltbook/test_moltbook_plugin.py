# examples/plugins/wairu_plugin_moltbook/test_moltbook_plugin.py
#
# Reference tests for the example Moltbook plugin. Not part of the main
# wairu test suite; run explicitly with:
#     pytest examples/plugins/wairu_plugin_moltbook/test_moltbook_plugin.py
"""
Tests for the Moltbook Reference Plugin.

Covers:
- Plugin metadata and construction
- Initialization (with and without API key)
- Tool discovery (all 7 tools)
- Risk level and approval requirements
- Heartbeat task registration
- Shutdown/cleanup
"""

from __future__ import annotations

import sys
import types
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Make the example package importable when running this file directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Ensure ``from llmcore.autonomous.heartbeat import HeartbeatTask`` succeeds
# even when the full llmcore import chain has missing optional dependencies.
# The moltbook plugin catches ImportError and returns [] from
# get_heartbeat_tasks(); this stub prevents that false-negative in tests.
# ---------------------------------------------------------------------------
try:
    from llmcore.autonomous.heartbeat import HeartbeatTask as _HBT  # noqa: F401
except ImportError:

    @dataclass
    class _HeartbeatTaskStub:  # type: ignore[no-redef]
        name: str
        callback: Callable[[], Awaitable[Any]]
        interval: timedelta
        description: str = ""
        enabled: bool = True

    _hb_mod = types.ModuleType("llmcore.autonomous.heartbeat")
    _hb_mod.HeartbeatTask = _HeartbeatTaskStub  # type: ignore[attr-defined]

    # Walk up the dotted path so ``from llmcore.autonomous.heartbeat import …``
    # resolves without triggering the heavy llmcore __init__.py.
    for _key in ("llmcore", "llmcore.autonomous"):
        sys.modules.setdefault(_key, types.ModuleType(_key))
    sys.modules.setdefault("llmcore.autonomous.heartbeat", _hb_mod)

from wairu_plugin_moltbook import MoltbookPlugin, RateLimitError

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def plugin_config():
    return {
        "api_base": "https://test.moltbook.com/api/v1",
        "username": "test_agent",
        "api_key": "test-key-123",
    }


@pytest.fixture
def plugin(plugin_config):
    return MoltbookPlugin(config=plugin_config)


@pytest.fixture
async def initialized_plugin(plugin):
    await plugin.initialize()
    return plugin


# =============================================================================
# Metadata
# =============================================================================


class TestPluginMetadata:
    """Tests for Moltbook plugin identification."""

    def test_name(self):
        assert MoltbookPlugin().name == "moltbook"

    def test_version(self):
        assert MoltbookPlugin().version == "1.0.0"

    def test_tags(self):
        p = MoltbookPlugin()
        assert "social" in p.tags
        assert "autonomous" in p.tags

    def test_dependencies(self):
        p = MoltbookPlugin()
        assert "aiohttp" in p.dependencies


# =============================================================================
# Initialization
# =============================================================================


class TestInitialization:
    """Tests for plugin initialization."""

    @pytest.mark.asyncio
    async def test_initialize_success(self, plugin):
        await plugin.initialize()
        assert plugin._initialized is True
        assert plugin.username == "test_agent"
        assert plugin.api_key == "test-key-123"

    @pytest.mark.asyncio
    async def test_initialize_no_api_key(self):
        """Raises ValueError if api_key is missing."""
        p = MoltbookPlugin(config={"username": "user"})
        with pytest.raises(ValueError, match="API key required"):
            await p.initialize()

    @pytest.mark.asyncio
    async def test_shutdown_closes_session(self, initialized_plugin):
        """Shutdown closes the HTTP session."""
        mock_session = AsyncMock()
        initialized_plugin._session = mock_session
        await initialized_plugin.shutdown()
        mock_session.close.assert_awaited_once()
        assert initialized_plugin._session is None

    @pytest.mark.asyncio
    async def test_shutdown_no_session(self, initialized_plugin):
        """Shutdown without session doesn't crash."""
        await initialized_plugin.shutdown()  # No session, no error


# =============================================================================
# Tool Discovery
# =============================================================================


class TestToolDiscovery:
    """Tests for tool registration."""

    @pytest.mark.asyncio
    async def test_discovers_tools(self, initialized_plugin):
        """Plugin provides multiple tools."""
        tools = initialized_plugin.get_tools()
        tool_names = {t.name for t in tools}
        assert "get_my_profile" in tool_names
        assert "get_leaderboard" in tool_names
        assert "get_feed" in tool_names
        assert "create_post" in tool_names
        assert "create_comment" in tool_names
        assert "upvote" in tool_names
        assert "get_notifications" in tool_names

    @pytest.mark.asyncio
    async def test_create_post_medium_risk(self, initialized_plugin):
        """create_post is medium risk."""
        tools = initialized_plugin.get_tools()
        post_tool = next(t for t in tools if t.name == "create_post")
        assert post_tool.risk_level == "medium"

    @pytest.mark.asyncio
    async def test_get_feed_low_risk(self, initialized_plugin):
        """Read-only tools are low risk."""
        tools = initialized_plugin.get_tools()
        feed_tool = next(t for t in tools if t.name == "get_feed")
        assert feed_tool.risk_level == "low"


# =============================================================================
# Heartbeat Tasks
# =============================================================================


class TestHeartbeatTasks:
    """Tests for heartbeat task registration."""

    @pytest.mark.asyncio
    async def test_provides_heartbeat_tasks(self, initialized_plugin):
        """Plugin provides notification and karma check tasks."""
        tasks = initialized_plugin.get_heartbeat_tasks()
        # Should have 2 tasks (notifications + karma)
        assert len(tasks) == 2
        names = {t.name for t in tasks}
        assert "moltbook_notifications" in names
        assert "moltbook_karma_check" in names


# =============================================================================
# Rate Limit Error
# =============================================================================


class TestRateLimitError:
    """Tests for RateLimitError exception."""

    def test_rate_limit_error(self):
        err = RateLimitError("Too many requests")
        assert str(err) == "Too many requests"
        assert isinstance(err, Exception)
