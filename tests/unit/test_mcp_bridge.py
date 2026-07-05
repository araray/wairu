# tests/unit/test_mcp_bridge.py
"""
Unit tests for wairu.plugins.mcp_bridge (F1 MCP client MVP).

The real ``mcp`` SDK is NOT required: a fake SDK (modules ``mcp``,
``mcp.client``, ``mcp.client.stdio``) is injected into ``sys.modules`` so
the bridge's lazy import resolves against controllable doubles.  This keeps
the suite green on the minimal CI leg where the ``[mcp]`` extra is absent.

Covers:
- MCPServerConfig / load_mcp_server_configs: TOML section parsing
- mcp_tool_to_definition: schema passthrough, approval defaults, allowlist
  downgrade, name qualification
- call_result_to_value: text/structured/error result mapping
- MCPToolSource: lazy connect, execute round-trip, failed-server degrade,
  missing-SDK degrade, clean close
- build_mcp_sources: enabled/disabled filtering, zero-config no-op
"""

from __future__ import annotations

import asyncio
import sys
import time
import types
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wairu.plugins import mcp_bridge
from wairu.plugins.base import ToolDefinition
from wairu.plugins.mcp_bridge import (
    MCPServerConfig,
    MCPToolSource,
    build_mcp_sources,
    call_result_to_value,
    load_mcp_server_configs,
    mcp_tool_to_definition,
)

# =========================================================================
# Fake MCP SDK
# =========================================================================


class SDKRecorder:
    """Observable state shared between a test and its fake SDK."""

    def __init__(self) -> None:
        self.spawned: list[Any] = []
        self.initialized = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.tools: list[Any] = [
            SimpleNamespace(
                name="echo",
                description="Echo a message",
                inputSchema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            ),
            SimpleNamespace(
                name="wipe",
                description="Dangerous cleanup",
                inputSchema={"type": "object", "properties": {}},
            ),
        ]
        self.spawn_error: Exception | None = None
        self.hang_initialize = False
        self.call_result: Any = None
        self.session_closed = 0
        self.transport_closed = 0


@pytest.fixture()
def sdk(monkeypatch: pytest.MonkeyPatch) -> SDKRecorder:
    """Install a fake ``mcp`` SDK into sys.modules and return its recorder."""
    recorder = SDKRecorder()

    class FakeStdioServerParameters:
        def __init__(self, *, command: str, args: list[str] | None = None, env=None) -> None:
            self.command = command
            self.args = list(args or [])
            self.env = env

    @asynccontextmanager
    async def fake_stdio_client(server_params):
        recorder.spawned.append(server_params)
        if recorder.spawn_error is not None:
            raise recorder.spawn_error
        try:
            yield ("read-stream", "write-stream")
        finally:
            recorder.transport_closed += 1

    class FakeClientSession:
        def __init__(self, read_stream, write_stream) -> None:
            self._streams = (read_stream, write_stream)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            recorder.session_closed += 1
            return False

        async def initialize(self) -> None:
            if recorder.hang_initialize:
                # A server that spawned but never completes the handshake.
                await asyncio.Event().wait()
            recorder.initialized += 1

        async def list_tools(self):
            return SimpleNamespace(tools=list(recorder.tools))

        async def call_tool(self, name: str, arguments: dict[str, Any]):
            recorder.calls.append((name, arguments))
            if recorder.call_result is not None:
                return recorder.call_result
            return SimpleNamespace(
                content=[SimpleNamespace(text=f"echo: {arguments.get('text', '')}")],
                isError=False,
                structuredContent=None,
            )

    mcp_mod = types.ModuleType("mcp")
    mcp_mod.ClientSession = FakeClientSession
    mcp_mod.StdioServerParameters = FakeStdioServerParameters
    client_mod = types.ModuleType("mcp.client")
    stdio_mod = types.ModuleType("mcp.client.stdio")
    stdio_mod.stdio_client = fake_stdio_client
    stdio_mod.get_default_environment = lambda: {"PATH": "/usr/bin"}

    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.stdio", stdio_mod)
    monkeypatch.setattr(mcp_bridge, "_sdk_warning_emitted", False)
    return recorder


def _procs_with_marker(marker: str) -> list[int]:
    """PIDs of live processes whose cmdline contains ``marker`` (Linux)."""
    pids: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if marker.encode() in cmdline:
            pids.append(int(entry.name))
    return pids


def _wait_marker_gone(marker: str, timeout: float = 5.0) -> list[int]:
    """Poll until no process carries ``marker`` (grace for reaping)."""
    deadline = time.monotonic() + timeout
    while (pids := _procs_with_marker(marker)) and time.monotonic() < deadline:
        time.sleep(0.1)
    return pids


def _server(**overrides: Any) -> MCPServerConfig:
    base: dict[str, Any] = {
        "name": "demo",
        "command": "demo-mcp",
        "args": [],
        "env": {},
        "enabled": True,
        "allow": [],
    }
    base.update(overrides)
    return MCPServerConfig(**base)


# =========================================================================
# MCPServerConfig / load_mcp_server_configs
# =========================================================================


class TestMCPServerConfig:
    def test_full_section_parsed(self):
        cfg = MCPServerConfig.from_config(
            "semantiscan",
            {
                "command": "semantiscan-mcp",
                "args": ["--collection", "default"],
                "env": {"SCAN_HOME": "/data", "PORT": 8080},
                "enabled": False,
                "allow": ["search", 42],
            },
        )
        assert cfg is not None
        assert cfg.name == "semantiscan"
        assert cfg.command == "semantiscan-mcp"
        assert cfg.args == ["--collection", "default"]
        assert cfg.env == {"SCAN_HOME": "/data", "PORT": "8080"}
        assert cfg.enabled is False
        assert cfg.allow == ["search", "42"]

    def test_defaults(self):
        cfg = MCPServerConfig.from_config("s", {"command": "srv"})
        assert cfg is not None
        assert cfg.args == []
        assert cfg.env == {}
        assert cfg.enabled is True
        assert cfg.allow == []

    def test_missing_command_returns_none(self):
        assert MCPServerConfig.from_config("s", {}) is None
        assert MCPServerConfig.from_config("s", {"command": "   "}) is None
        assert MCPServerConfig.from_config("s", {"command": 42}) is None

    def test_non_dict_section_returns_none(self):
        assert MCPServerConfig.from_config("s", "not-a-table") is None

    def test_load_from_mcp_section(self):
        section = {
            "servers": {
                "a": {"command": "srv-a"},
                "broken": {},
                "b": {"command": "srv-b", "enabled": False},
            }
        }
        configs = load_mcp_server_configs(section)
        assert [c.name for c in configs] == ["a", "b"]

    def test_load_malformed_sections(self):
        assert load_mcp_server_configs(None) == []
        assert load_mcp_server_configs("nope") == []
        assert load_mcp_server_configs({}) == []
        assert load_mcp_server_configs({"servers": "nope"}) == []


# =========================================================================
# Schema mapping
# =========================================================================


class TestSchemaMapping:
    def test_parameters_passthrough_and_qualified_name(self):
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "q"}},
            "required": ["query"],
        }
        mcp_tool = SimpleNamespace(name="search", description="Search things", inputSchema=schema)

        async def handler(**kwargs):
            return kwargs

        td = mcp_tool_to_definition(_server(name="scan"), mcp_tool, handler)
        assert isinstance(td, ToolDefinition)
        assert td.name == "scan__search"
        assert td.description == "Search things"
        assert td.parameters == schema
        assert td.handler is handler
        assert td.execution_target == "mcp"
        assert td.tags == ["mcp", "scan"]
        assert td.idempotent is False

    def test_approval_default_is_high_risk(self):
        mcp_tool = SimpleNamespace(name="rm", description="d", inputSchema={})
        td = mcp_tool_to_definition(_server(), mcp_tool, lambda: None)
        assert td.requires_approval is True
        assert td.risk_level == "high"

    def test_allowlist_bare_name_downgrades(self):
        mcp_tool = SimpleNamespace(name="search", description="d", inputSchema={})
        td = mcp_tool_to_definition(_server(allow=["search"]), mcp_tool, lambda: None)
        assert td.requires_approval is False
        assert td.risk_level == "low"

    def test_allowlist_qualified_name_downgrades(self):
        mcp_tool = SimpleNamespace(name="search", description="d", inputSchema={})
        td = mcp_tool_to_definition(_server(allow=["demo__search"]), mcp_tool, lambda: None)
        assert td.requires_approval is False
        assert td.risk_level == "low"

    def test_allowlist_other_tool_stays_high(self):
        mcp_tool = SimpleNamespace(name="wipe", description="d", inputSchema={})
        td = mcp_tool_to_definition(_server(allow=["search"]), mcp_tool, lambda: None)
        assert td.requires_approval is True
        assert td.risk_level == "high"

    def test_non_dict_schema_falls_back_to_empty_object(self):
        mcp_tool = SimpleNamespace(name="t", description="d", inputSchema=None)
        td = mcp_tool_to_definition(_server(), mcp_tool, lambda: None)
        assert td.parameters == {"type": "object", "properties": {}}

    def test_missing_description_gets_fallback(self):
        mcp_tool = SimpleNamespace(name="t", description=None, inputSchema={})
        td = mcp_tool_to_definition(_server(), mcp_tool, lambda: None)
        assert "t" in td.description
        assert "demo" in td.description


# =========================================================================
# Result mapping
# =========================================================================


class TestCallResultMapping:
    def test_text_content_success(self):
        result = SimpleNamespace(
            content=[SimpleNamespace(text="hello"), SimpleNamespace(text="world")],
            isError=False,
            structuredContent=None,
        )
        assert call_result_to_value(result, "t") == {"text": "hello\nworld"}

    def test_error_result_maps_to_error_dict(self):
        result = SimpleNamespace(
            content=[SimpleNamespace(text="boom")],
            isError=True,
            structuredContent=None,
        )
        assert call_result_to_value(result, "t") == {"error": "boom"}

    def test_error_without_text_gets_default_message(self):
        result = SimpleNamespace(content=[], isError=True, structuredContent=None)
        value = call_result_to_value(result, "wipe")
        assert "error" in value
        assert "wipe" in value["error"]

    def test_structured_content_preferred(self):
        result = SimpleNamespace(
            content=[SimpleNamespace(text='{"n": 1}')],
            isError=False,
            structuredContent={"n": 1},
        )
        assert call_result_to_value(result, "t") == {"n": 1}

    def test_unsupported_content_noted(self):
        class ImageContent:
            pass

        result = SimpleNamespace(
            content=[SimpleNamespace(text="ok"), ImageContent()],
            isError=False,
            structuredContent=None,
        )
        value = call_result_to_value(result, "t")
        assert value["text"] == "ok"
        assert value["unsupported_content"] == ["ImageContent"]

    def test_empty_content(self):
        result = SimpleNamespace(content=None, isError=False, structuredContent=None)
        assert call_result_to_value(result, "t") == {"text": ""}


# =========================================================================
# MCPToolSource lifecycle (fake SDK)
# =========================================================================


class TestMCPToolSource:
    def test_construction_does_not_connect(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        assert sdk.spawned == []
        assert source.state == "new"

    async def test_lazy_connect_and_list(self, sdk: SDKRecorder):
        source = MCPToolSource(_server(allow=["echo"]))
        try:
            definitions = source.get_tool_definitions()
            assert source.state == "connected"
            assert sdk.initialized == 1
            names = {td.name for td in definitions}
            assert names == {"demo__echo", "demo__wipe"}
            by_name = {td.name: td for td in definitions}
            assert by_name["demo__echo"].requires_approval is False
            assert by_name["demo__echo"].risk_level == "low"
            assert by_name["demo__wipe"].requires_approval is True
            assert by_name["demo__wipe"].risk_level == "high"
            # Second listing reuses the connection.
            source.get_tool_definitions()
            assert len(sdk.spawned) == 1
        finally:
            await source.close()

    async def test_execute_round_trip(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        try:
            source.get_tool_definitions()
            value = await source.execute("demo__echo", {"text": "hi"})
            assert value == {"text": "echo: hi"}
            assert sdk.calls == [("echo", {"text": "hi"})]
        finally:
            await source.close()

    async def test_execute_connects_lazily(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        try:
            value = await source.execute("demo__echo", {"text": "x"})
            assert value == {"text": "echo: x"}
            assert source.state == "connected"
        finally:
            await source.close()

    async def test_execute_maps_mcp_error_to_error_dict(self, sdk: SDKRecorder):
        sdk.call_result = SimpleNamespace(
            content=[SimpleNamespace(text="tool blew up")],
            isError=True,
            structuredContent=None,
        )
        source = MCPToolSource(_server())
        try:
            value = await source.execute("demo__echo", {"text": "x"})
            assert value == {"error": "tool blew up"}
        finally:
            await source.close()

    async def test_execute_unknown_tool_raises_lookup_error(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        try:
            with pytest.raises(LookupError):
                await source.execute("demo__nope", {})
        finally:
            await source.close()

    async def test_failed_server_degrades_with_one_attempt(
        self, sdk: SDKRecorder, caplog: pytest.LogCaptureFixture
    ):
        sdk.spawn_error = OSError("no such file or directory: demo-mcp")
        source = MCPToolSource(_server())
        with caplog.at_level("WARNING", logger="wairu.plugins.mcp_bridge"):
            assert source.get_tool_definitions() == []
            assert source.get_tool_definitions() == []
        assert source.state == "failed"
        # Only one spawn attempt — no retry storm on every dispatch turn.
        assert len(sdk.spawned) == 1
        warnings = [r for r in caplog.records if "failed to start" in r.message]
        assert len(warnings) == 1
        with pytest.raises(LookupError):
            await source.execute("demo__echo", {})
        await source.close()

    async def test_hung_handshake_unwinds_transport_on_timeout(
        self, sdk: SDKRecorder, caplog: pytest.LogCaptureFixture
    ):
        """A connect timeout must cancel the stuck session task.

        The task is blocked inside ``initialize()`` — it never parks on the
        close event, so only cancellation unwinds the ``stdio_client`` scope
        (which is what terminates the server subprocess with the real SDK).
        """
        sdk.hang_initialize = True
        source = MCPToolSource(_server(), connect_timeout=0.3)
        with caplog.at_level("WARNING", logger="wairu.plugins.mcp_bridge"):
            assert source.get_tool_definitions() == []
        assert source.state == "failed"
        assert sdk.transport_closed == 1
        await source.close()
        assert sdk.transport_closed == 1  # no double teardown

    @pytest.mark.skipif(sys.platform != "linux", reason="scans /proc for the child")
    async def test_hung_real_server_subprocess_is_terminated(self):
        """A spawned-but-mute server child must not outlive the failed connect.

        Real ``mcp`` SDK, real subprocess: ``python -c 'sleep'`` spawns fine
        but never speaks MCP, so the lazy connect times out.  The teardown
        must terminate the child — pre-fix it leaked past ``close()`` and
        reparented to PID 1 when wairu exited.
        """
        pytest.importorskip("mcp")
        marker = f"wairu-mcp-leak-test-{uuid.uuid4().hex}"
        source = MCPToolSource(
            MCPServerConfig(
                name="hung",
                command=sys.executable,
                args=["-c", f"import time; time.sleep(600)  # {marker}"],
            ),
            connect_timeout=1.0,
        )
        try:
            assert await asyncio.to_thread(source.get_tool_definitions) == []
            assert source.state == "failed"
        finally:
            await source.close()
        assert await asyncio.to_thread(_wait_marker_gone, marker) == []

    async def test_missing_sdk_degrades_with_single_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        monkeypatch.setitem(sys.modules, "mcp", None)  # forces ImportError
        monkeypatch.setattr(mcp_bridge, "_sdk_warning_emitted", False)
        source_a = MCPToolSource(_server(name="a"))
        source_b = MCPToolSource(_server(name="b"))
        with caplog.at_level("WARNING", logger="wairu.plugins.mcp_bridge"):
            assert source_a.get_tool_definitions() == []
            assert source_b.get_tool_definitions() == []
        assert source_a.state == "failed"
        assert source_b.state == "failed"
        warnings = [r for r in caplog.records if "not installed" in r.message]
        assert len(warnings) == 1
        await source_a.close()
        await source_b.close()

    async def test_close_disconnects_cleanly(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        source.get_tool_definitions()
        await source.close()
        assert source.state == "closed"
        assert sdk.session_closed == 1
        assert sdk.transport_closed == 1
        # Closed source stays inert.
        assert source.get_tool_definitions() == []
        await source.close()  # idempotent

    async def test_close_before_connect_is_noop(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        await source.close()
        assert source.state == "closed"
        assert sdk.spawned == []

    async def test_env_merged_over_default_environment(self, sdk: SDKRecorder):
        source = MCPToolSource(_server(env={"FOO": "1"}))
        try:
            source.get_tool_definitions()
            params = sdk.spawned[0]
            assert params.env["FOO"] == "1"
            assert params.env["PATH"] == "/usr/bin"
        finally:
            await source.close()

    async def test_no_env_passes_none(self, sdk: SDKRecorder):
        source = MCPToolSource(_server())
        try:
            source.get_tool_definitions()
            assert sdk.spawned[0].env is None
        finally:
            await source.close()


# =========================================================================
# build_mcp_sources
# =========================================================================


class TestBuildMCPSources:
    def test_zero_config_returns_empty(self):
        assert build_mcp_sources({}) == []
        assert build_mcp_sources(None) == []
        assert build_mcp_sources({"servers": {}}) == []

    def test_disabled_server_skipped(self, sdk: SDKRecorder):
        section = {
            "servers": {
                "on": {"command": "srv"},
                "off": {"command": "srv", "enabled": False},
            }
        }
        sources = build_mcp_sources(section)
        assert [s.server.name for s in sources] == ["on"]
        # Construction must not connect anything.
        assert sdk.spawned == []

    def test_malformed_server_skipped(self):
        section = {"servers": {"bad": {}, "good": {"command": "srv"}}}
        sources = build_mcp_sources(section)
        assert [s.server.name for s in sources] == ["good"]
