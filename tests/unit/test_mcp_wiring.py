# tests/unit/test_mcp_wiring.py
"""
Session wiring tests for the F1 MCP bridge.

Verifies that MCP tool sources built from ``[wairu.mcp.servers.*]`` are
handed to the ToolDispatcher in both session flavours (autonomous manager
and REPL), that zero MCP config changes nothing, that a broken bridge or a
server that fails to start degrades with a warning instead of crashing, and
that sources are closed on session teardown.

No real MCP SDK is required: sources connect lazily, and the failing-server
test degrades identically whether the SDK is present (spawn failure) or not
(import failure).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wairu.plugins.mcp_bridge import MCPToolSource
from wairu.repl.session import REPLSession
from wairu.sessions.manager import AutonomousSession

MCP_CONFIG = """
[wairu.mcp.servers.demo]
command = "demo-mcp"
args = ["--flag"]
allow = ["echo"]

[wairu.mcp.servers.off]
command = "other-mcp"
enabled = false
"""


class MockSessionManager:
    """Minimal SessionManager stand-in exposing only ``config_path``."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path


class ClosableSource:
    """Fake tool source recording ``close()`` calls."""

    name = "fake"

    def __init__(self) -> None:
        self.closed = 0

    def get_tool_definitions(self) -> list[Any]:
        return []

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        raise LookupError(tool_name)

    async def close(self) -> None:
        self.closed += 1


def _make_session(tmp_path: Path, config_text: str | None) -> AutonomousSession:
    config_path: Path | None = None
    if config_text is not None:
        config_path = tmp_path / "config.toml"
        config_path.write_text(config_text)
    return AutonomousSession(
        session_id="mcp-wire-001",
        goal="test goal",
        provider="ollama",
        model="llama3.2",
        max_iterations=1,
        max_cost_usd=1.0,
        deadline=None,
        manager=MockSessionManager(config_path),
    )


class TestManagerWiring:
    """[wairu.mcp] → AutonomousSession ToolDispatcher sources."""

    def test_enabled_servers_become_dispatcher_sources(self, tmp_path):
        session = _make_session(tmp_path, MCP_CONFIG)
        session._llmcore = object()  # dispatcher only stores the reference
        session._init_tool_dispatcher()

        assert len(session._mcp_sources) == 1
        source = session._mcp_sources[0]
        assert isinstance(source, MCPToolSource)
        assert source.server.name == "demo"
        assert source.server.command == "demo-mcp"
        assert source.server.allow == ["echo"]
        # Lazy: nothing connected at session setup time.
        assert source.state == "new"
        # The dispatcher received the source on its bus.
        assert source in session._tool_dispatcher._sources

    def test_zero_mcp_config_is_a_no_op(self, tmp_path):
        session = _make_session(tmp_path, "[wairu]\ndefault_provider = 'ollama'\n")
        session._llmcore = object()
        session._init_tool_dispatcher()

        assert session._mcp_sources == []
        assert session._tool_dispatcher is not None
        assert session._tool_dispatcher._sources == []

    def test_all_hosts_replace_the_named_server_in_an_explicit_profile(self, tmp_path, monkeypatch):
        from wairu.plugins.mcp_bridge import load_mcp_config

        defaults = tmp_path / "defaults.toml"
        defaults.write_text(
            '[wairu.mcp.servers.demo]\ncommand = "default-bin"\nallow = ["default-tool"]\n'
        )
        user = tmp_path / "user.toml"
        user.write_text('[wairu.mcp.servers.home]\ncommand = "user-bin"\n')
        monkeypatch.setattr("wairu.config.get_default_config_path", lambda: defaults)
        monkeypatch.setattr("wairu.config.get_user_config_path", lambda: user)
        fly = _make_session(tmp_path, '[wairu.mcp.servers.demo]\ncommand = "explicit-bin"\n')
        explicit = fly._manager.config_path
        repl = REPLSession(config_path=explicit, enable_tui=False)

        assert load_mcp_config(explicit)["servers"] == {"demo": {"command": "explicit-bin"}}
        [repl_source] = repl._build_mcp_sources()
        [fly_source] = fly._build_mcp_sources()
        assert repl_source.server == fly_source.server
        assert repl_source.server.command == "explicit-bin"
        assert repl_source.server.allow == []
        assert repl_source.state == fly_source.state == "new"

    def test_broken_bridge_degrades_without_crash(self, tmp_path, monkeypatch, caplog):
        import wairu.plugins.mcp_bridge as bridge

        def boom(_section: Any) -> list[Any]:
            raise RuntimeError("bridge exploded")

        monkeypatch.setattr(bridge, "build_mcp_sources", boom)
        session = _make_session(tmp_path, MCP_CONFIG)
        session._llmcore = object()
        with caplog.at_level("WARNING", logger="wairu.sessions.manager"):
            session._init_tool_dispatcher()

        assert session._mcp_sources == []
        assert session._tool_dispatcher is not None
        assert any("MCP tool sources skipped" in r.message for r in caplog.records)

    async def test_close_disconnects_mcp_sources(self, tmp_path):
        session = _make_session(tmp_path, None)
        source = ClosableSource()
        session._mcp_sources = [source]

        await session.close()

        assert source.closed == 1
        assert session._mcp_sources == []


class TestReplWiring:
    """[wairu.mcp] → REPLSession ToolDispatcher sources."""

    def test_build_sources_from_explicit_config(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text(MCP_CONFIG)
        session = REPLSession(config_path=config_path, enable_tui=False)

        sources = session._build_mcp_sources()

        assert len(sources) == 1
        assert isinstance(sources[0], MCPToolSource)
        assert sources[0].server.name == "demo"
        assert sources[0].state == "new"
        assert session._mcp_sources == sources

    def test_zero_config_returns_empty(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text("[wairu]\n")
        session = REPLSession(config_path=config_path, enable_tui=False)

        assert session._build_mcp_sources() == []
        assert session._mcp_sources == []

    async def test_cleanup_closes_mcp_sources(self, tmp_path):
        session = REPLSession(enable_tui=False)
        session._data_dir = tmp_path
        session._session_dir = tmp_path / "sessions"
        session._session_dir.mkdir(parents=True)
        session._history_file = tmp_path / "history"
        source = ClosableSource()
        session._mcp_sources = [source]

        await session.cleanup()

        assert source.closed == 1
        assert session._mcp_sources == []


class TestDispatcherDegradation:
    """A server that fails to start must never break a dispatcher turn."""

    async def test_run_turn_with_failing_mcp_server(self, tmp_path):
        from wairu.plugins.mcp_bridge import MCPServerConfig
        from wairu.sessions.tool_dispatch import ToolDispatcher

        class FakeLLMCore:
            async def chat(self, message, session_id, system_message=None, provider_name=None,
                           model_name=None, enable_rag=False, save_session=True, tools=None):
                return "all good"

            def get_last_raw_response(self, session_id):
                return None

        # Nonexistent command: with the mcp SDK installed the spawn fails;
        # without it the lazy import fails. Both degrade to zero MCP tools.
        server = MCPServerConfig(name="ghost", command=str(tmp_path / "does-not-exist"))
        source = MCPToolSource(server, connect_timeout=5.0)
        dispatcher = ToolDispatcher(FakeLLMCore(), "sid", tools=[], sources=[source])

        result = await dispatcher.run_turn("hello", "SYS")

        assert result.response_text == "all good"
        assert result.tools_executed == []
        assert source.state == "failed"
        await source.close()


@pytest.fixture(autouse=True)
def _reset_sdk_warning(monkeypatch):
    """Keep the once-per-process SDK warning deterministic across tests."""
    import wairu.plugins.mcp_bridge as bridge

    monkeypatch.setattr(bridge, "_sdk_warning_emitted", False)
