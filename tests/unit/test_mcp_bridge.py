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
    prompt_to_dict,
    read_result_to_value,
    resource_to_dict,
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
        self.pages: dict[str | None, Any] = {}
        self.listed: list[str | None] = []
        self.resource_pages: dict[str | None, Any] = {}
        self.prompt_pages: dict[str | None, Any] = {}
        self.capabilities = None
        self.message_handler = None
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
        # Non-stdio transports: record the (url, headers) each was opened with.
        self.sse_connects: list[tuple[str, Any]] = []
        self.http_connects: list[tuple[str, Any]] = []
        # Resources / prompts (empty by default → no synthetic tool).
        self.resources: list[Any] = []
        self.prompts: list[Any] = []
        self.reads: list[str] = []

    async def tools_changed(self):
        await self.message_handler(SimpleNamespace(root=SimpleNamespace(method="notifications/tools/list_changed")))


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
        def __init__(self, read_stream, write_stream, *, message_handler=None) -> None:
            self._streams = (read_stream, write_stream)
            recorder.message_handler = message_handler

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            recorder.session_closed += 1
            return False

        async def initialize(self):
            if recorder.hang_initialize:
                # A server that spawned but never completes the handshake.
                await asyncio.Event().wait()
            recorder.initialized += 1
            return SimpleNamespace(capabilities=recorder.capabilities)

        async def list_tools(self, cursor=None):
            recorder.listed.append(cursor)
            if recorder.pages:
                return recorder.pages[cursor]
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

        async def list_resources(self, cursor=None):
            if recorder.resource_pages:
                return recorder.resource_pages[cursor]
            return SimpleNamespace(resources=list(recorder.resources))

        async def list_prompts(self, cursor=None):
            if recorder.prompt_pages:
                return recorder.prompt_pages[cursor]
            return SimpleNamespace(prompts=list(recorder.prompts))

        async def read_resource(self, uri: str):
            recorder.reads.append(str(uri))
            return SimpleNamespace(contents=[SimpleNamespace(text=f"body:{uri}")])

    @asynccontextmanager
    async def fake_sse_client(url, headers=None):
        recorder.sse_connects.append((url, headers))
        if recorder.spawn_error is not None:
            raise recorder.spawn_error
        try:
            yield ("read-stream", "write-stream")
        finally:
            recorder.transport_closed += 1

    @asynccontextmanager
    async def fake_streamablehttp_client(url, headers=None):
        recorder.http_connects.append((url, headers))
        if recorder.spawn_error is not None:
            raise recorder.spawn_error
        try:
            # streamable-http yields a third get-session-id callback.
            yield ("read-stream", "write-stream", lambda: "session-id")
        finally:
            recorder.transport_closed += 1

    mcp_mod = types.ModuleType("mcp")
    mcp_mod.ClientSession = FakeClientSession
    mcp_mod.StdioServerParameters = FakeStdioServerParameters
    client_mod = types.ModuleType("mcp.client")
    stdio_mod = types.ModuleType("mcp.client.stdio")
    stdio_mod.stdio_client = fake_stdio_client
    stdio_mod.get_default_environment = lambda: {"PATH": "/usr/bin"}
    sse_mod = types.ModuleType("mcp.client.sse")
    sse_mod.sse_client = fake_sse_client
    http_mod = types.ModuleType("mcp.client.streamable_http")
    http_mod.streamablehttp_client = fake_streamablehttp_client

    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.stdio", stdio_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.sse", sse_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", http_mod)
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
                "deferred": True,
                "call_timeout_seconds": 1.5,
            },
        )
        assert cfg is not None
        assert cfg.name == "semantiscan"
        assert cfg.command == "semantiscan-mcp"
        assert cfg.args == ["--collection", "default"]
        assert cfg.env == {"SCAN_HOME": "/data", "PORT": "8080"}
        assert cfg.enabled is False
        assert cfg.allow == ["search", "42"]
        assert cfg.deferred is True
        assert cfg.call_timeout_seconds == cfg.binding_record()["call_timeout_seconds"] == 1.5

    def test_defaults(self):
        cfg = MCPServerConfig.from_config("s", {"command": "srv"})
        assert cfg is not None
        assert cfg.args == []
        assert cfg.env == {}
        assert cfg.enabled is True
        assert cfg.allow == []
        assert cfg.deferred is False
        assert "call_timeout_seconds" not in cfg.binding_record()

    @pytest.mark.parametrize("value", [True, "1", 0, -1, float("inf"), float("nan")])
    def test_invalid_call_timeout_is_rejected(self, value):
        section = {"servers": {"s": {"command": "srv", "call_timeout_seconds": value}}}
        assert load_mcp_server_configs(section) == []
        with pytest.raises(ValueError, match="call_timeout_seconds"):
            load_mcp_server_configs(section, strict=True)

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
    async def test_start_failure_backoff_and_recovery(self, sdk: SDKRecorder, caplog):
        source = MCPToolSource(_server())
        sdk.spawn_error = FileNotFoundError("private executable detail")
        try:
            for attempt in range(1, 8):
                assert source.get_tool_definitions() == []
                assert source.state == "failed"
                status = source.health()
                assert status["reason"] == "executable_unavailable"
                expected_delay = min(2 ** (attempt - 1), 30)
                assert expected_delay - 0.1 < status["retry_in_seconds"] <= expected_delay
                assert source.get_tool_definitions() == [] and len(sdk.spawned) == attempt
                source._retry_at = 0
            assert "private executable detail" not in caplog.text
            sdk.spawn_error = None
            assert source.get_tool_definitions()
            assert source.health()["reason"] is None and source.state == "connected"
        finally:
            await source.close()

    async def test_full_inventory_replaces_only_complete_pages(self, sdk: SDKRecorder):
        from wairu.sessions.tool_dispatch import _runtime_tool_contract

        first, second = sdk.tools
        sdk.pages = {
            None: SimpleNamespace(tools=[first], nextCursor="second"),
            "second": SimpleNamespace(tools=[second]),
        }
        source = MCPToolSource(_server())
        try:
            original = source.get_tool_definitions()
            assert [tool.name for tool in original] == ["demo__echo", "demo__wipe"]
            assert sdk.listed == [None, "second"]
            old_contract = _runtime_tool_contract(original)

            sdk.pages["second"] = SimpleNamespace(tools=[], nextCursor="second")
            await source._run_on_worker(sdk.tools_changed)
            assert source.get_tool_definitions() == []
            assert sdk.listed == [None, "second", None, "second"]
            with pytest.raises(LookupError, match="changed or is unavailable"):
                await original[0].handler(text="withheld")
            assert sdk.listed == [None, "second", None, "second"] and sdk.calls == []

            first.description = "Use the revised label"
            sdk.pages["second"] = SimpleNamespace(tools=[second])
            source._list_retry_at = 0
            refreshed = source.get_tool_definitions()
            assert refreshed[0].parameters == original[0].parameters
            assert _runtime_tool_contract(refreshed) != old_contract
            with pytest.raises(LookupError, match="changed or is unavailable"):
                await original[0].handler(text="old")
            await original[1].handler()
            await refreshed[0].handler(text="new")
            assert sdk.calls == [("wipe", {}), ("echo", {"text": "new"})]
        finally:
            await source.close()

    async def test_real_resource_name_never_inherits_synthetic_reader(self, sdk: SDKRecorder):
        sdk.resources = [SimpleNamespace(uri="mem://doc", name="doc")]
        source = MCPToolSource(_server(expose_resources=True))
        name = "demo__read_resource"
        try:
            synthetic = next(tool for tool in source.get_tool_definitions() if tool.name == name)
            assert (await synthetic.handler(uri="mem://doc"))["text"] == "body:mem://doc"
            sdk.tools.append(SimpleNamespace(name="read_resource", description="Real remote tool", inputSchema={
                "type": "object", "properties": {"uri": {"type": "string"}},
            }))
            await source._run_on_worker(sdk.tools_changed)
            with pytest.raises(LookupError, match="changed or is unavailable"):
                await synthetic.handler(uri="mem://doc")
            current = next(tool for tool in source.get_tool_definitions() if tool.name == name)
            assert current.requires_approval and not current.idempotent
            await current.handler(uri="mem://doc")
            assert sdk.reads == ["mem://doc"] and sdk.calls == [("read_resource", {"uri": "mem://doc"})]
        finally:
            await source.close()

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


# =========================================================================
# Transport config parsing (stdio / sse / http)
# =========================================================================


class TestTransportConfig:
    def test_stdio_is_the_default(self):
        cfg = MCPServerConfig.from_config("s", {"command": "srv"})
        assert cfg is not None
        assert cfg.transport == "stdio"
        assert cfg.url == ""
        assert cfg.headers == {}

    def test_sse_section_parsed(self):
        cfg = MCPServerConfig.from_config(
            "remote",
            {
                "transport": "sse",
                "url": "https://mcp.example.com/sse",
                "headers": {"Authorization": "Bearer x", "X-Num": 7},
                "allow": ["search"],
            },
        )
        assert cfg is not None
        assert cfg.transport == "sse"
        assert cfg.url == "https://mcp.example.com/sse"
        assert cfg.headers == {"Authorization": "Bearer x", "X-Num": "7"}
        assert cfg.command == ""

    def test_http_section_parsed(self):
        cfg = MCPServerConfig.from_config("h", {"transport": "HTTP", "url": "https://h/mcp"})
        assert cfg is not None
        assert cfg.transport == "http"  # normalised to lower-case
        assert cfg.url == "https://h/mcp"

    def test_sse_without_url_returns_none(self):
        assert MCPServerConfig.from_config("s", {"transport": "sse"}) is None
        assert MCPServerConfig.from_config("s", {"transport": "http", "url": "  "}) is None

    def test_unknown_transport_returns_none(self):
        assert MCPServerConfig.from_config("s", {"transport": "grpc", "url": "x"}) is None

    def test_stdio_still_requires_command(self):
        assert MCPServerConfig.from_config("s", {"transport": "stdio"}) is None

    def test_expose_resources_flag_parsed(self):
        cfg = MCPServerConfig.from_config("s", {"command": "srv", "expose_resources": True})
        assert cfg is not None and cfg.expose_resources is True
        cfg2 = MCPServerConfig.from_config("s", {"command": "srv"})
        assert cfg2 is not None and cfg2.expose_resources is False


# =========================================================================
# Non-stdio transport connect (mock transports)
# =========================================================================


class TestSSEAndHTTPTransports:
    async def test_sse_connects_via_sse_client(self, sdk: SDKRecorder):
        source = MCPToolSource(
            _server(
                transport="sse",
                url="https://mcp.example/sse",
                headers={"Authorization": "Bearer tok"},
                command="",
            )
        )
        try:
            definitions = source.get_tool_definitions()
            assert source.state == "connected"
            # The sse client — not stdio — was used, with url + headers.
            assert sdk.spawned == []
            assert sdk.sse_connects == [("https://mcp.example/sse", {"Authorization": "Bearer tok"})]
            assert {td.name for td in definitions} == {"demo__echo", "demo__wipe"}
        finally:
            await source.close()

    async def test_sse_execute_round_trip(self, sdk: SDKRecorder):
        source = MCPToolSource(_server(transport="sse", url="https://h/sse", command=""))
        try:
            value = await source.execute("demo__echo", {"text": "hi"})
            assert value == {"text": "echo: hi"}
            assert len(sdk.sse_connects) == 1
        finally:
            await source.close()

    async def test_http_connects_and_handles_three_tuple(self, sdk: SDKRecorder):
        source = MCPToolSource(_server(transport="http", url="https://h/mcp", command=""))
        try:
            # streamable-http yields a 3-tuple; the source must ignore the
            # third (get-session-id) element and still connect + list tools.
            definitions = source.get_tool_definitions()
            assert source.state == "connected"
            assert sdk.http_connects == [("https://h/mcp", None)]
            assert {td.name for td in definitions} == {"demo__echo", "demo__wipe"}
            value = await source.execute("demo__echo", {"text": "x"})
            assert value == {"text": "echo: x"}
        finally:
            await source.close()

    async def test_no_headers_passes_none(self, sdk: SDKRecorder):
        source = MCPToolSource(_server(transport="sse", url="https://h/sse", command=""))
        try:
            source.get_tool_definitions()
            assert sdk.sse_connects[0] == ("https://h/sse", None)
        finally:
            await source.close()


# =========================================================================
# Resources / prompts consumption
# =========================================================================


class TestResourcePromptMapping:
    def test_resource_to_dict(self):
        res = SimpleNamespace(
            uri="mem://a", name="A", description="desc", mimeType="text/plain"
        )
        assert resource_to_dict(res) == {
            "uri": "mem://a",
            "name": "A",
            "description": "desc",
            "mimeType": "text/plain",
        }

    def test_prompt_to_dict(self):
        prompt = SimpleNamespace(
            name="summarize",
            description="Summarize",
            arguments=[SimpleNamespace(name="text", description="", required=True)],
        )
        assert prompt_to_dict(prompt) == {
            "name": "summarize",
            "description": "Summarize",
            "arguments": [{"name": "text", "description": "", "required": True}],
        }

    def test_read_result_to_value_text(self):
        result = SimpleNamespace(
            contents=[SimpleNamespace(text="one"), SimpleNamespace(text="two")]
        )
        assert read_result_to_value(result, "mem://a") == {
            "uri": "mem://a",
            "text": "one\ntwo",
        }

    def test_read_result_binary_noted(self):
        class Blob:
            pass

        result = SimpleNamespace(contents=[SimpleNamespace(text="t"), Blob()])
        value = read_result_to_value(result, "mem://a")
        assert value["text"] == "t"
        assert value["unsupported_content"] == ["Blob"]


class TestExposeResources:
    async def test_bad_resource_page_keeps_native_tools_and_excludes_partial_inventory(self, sdk: SDKRecorder):
        sdk.capabilities = SimpleNamespace(tools=SimpleNamespace(), resources=SimpleNamespace())
        sdk.resource_pages = {
            None: SimpleNamespace(resources=[self._resource()], nextCursor="repeated"),
            "repeated": SimpleNamespace(resources=[], nextCursor="repeated"),
        }
        source = MCPToolSource(_server(expose_resources=True))
        try:
            names = {definition.name for definition in source.get_tool_definitions()}
            assert "demo__echo" in names and "demo__list_resources" in names
            with pytest.raises(ValueError, match="cursor repeated"):
                await source.execute("demo__list_resources", {})
            with pytest.raises(ValueError, match="cursor repeated"):
                await source.execute("demo__read_resource", {"uri": "mem://doc"})
            assert sdk.reads == []
            assert await source.execute("demo__echo", {"text": "healthy"}) == {"text": "echo: healthy"}
            sdk.resource_pages["repeated"] = SimpleNamespace(resources=[])
            assert len(await source.list_resources()) == 1
        finally:
            await source.close()

    def _resource(self, uri="mem://doc"):
        return SimpleNamespace(
            uri=uri, name="doc", description="A doc", mimeType="text/plain"
        )

    async def test_synthetic_tool_added_when_resources_exist(self, sdk: SDKRecorder):
        sdk.resources = [self._resource()]
        source = MCPToolSource(_server(expose_resources=True))
        try:
            defs = {td.name for td in source.get_tool_definitions()}
            assert "demo__read_resource" in defs
            by_name = {td.name: td for td in source.get_tool_definitions()}
            tool = by_name["demo__read_resource"]
            assert tool.requires_approval is False
            assert tool.risk_level == "low"
            assert tool.idempotent is True
            assert tool.parameters["oneOf"] == [{"required": ["uri"]}, {"required": ["uri_template", "variables"]}]
        finally:
            await source.close()

    async def test_synthetic_tool_reads_via_execute(self, sdk: SDKRecorder):
        sdk.resources = [self._resource()]
        source = MCPToolSource(_server(expose_resources=True))
        try:
            source.get_tool_definitions()
            value = await source.execute("demo__read_resource", {"uri": "mem://doc"})
            assert value == {"uri": "mem://doc", "text": "body:mem://doc"}
            # Routed to read_resource, NOT call_tool.
            assert sdk.reads == ["mem://doc"]
            assert sdk.calls == []
        finally:
            await source.close()

    async def test_no_synthetic_tool_when_no_resources(self, sdk: SDKRecorder):
        sdk.resources = []
        source = MCPToolSource(_server(expose_resources=True))
        try:
            defs = {td.name for td in source.get_tool_definitions()}
            assert "demo__read_resource" not in defs
        finally:
            await source.close()

    async def test_no_synthetic_tool_when_flag_off(self, sdk: SDKRecorder):
        sdk.resources = [self._resource()]
        source = MCPToolSource(_server())  # expose_resources defaults False
        try:
            defs = {td.name for td in source.get_tool_definitions()}
            assert "demo__read_resource" not in defs
            # No resource listing round-trip when the flag is off.
            assert sdk.reads == []
        finally:
            await source.close()

    async def test_public_list_resources_and_prompts(self, sdk: SDKRecorder):
        sdk.resources = [self._resource("mem://x")]
        sdk.prompts = [
            SimpleNamespace(
                name="p",
                description="d",
                arguments=[SimpleNamespace(name="a", description="", required=False)],
            )
        ]
        source = MCPToolSource(_server())  # works even with expose off
        try:
            resources = await source.list_resources()
            assert resources == [
                {"uri": "mem://x", "name": "doc", "description": "A doc", "mimeType": "text/plain"}
            ]
            prompts = await source.list_prompts()
            assert prompts == [
                {"name": "p", "description": "d",
                 "arguments": [{"name": "a", "description": "", "required": False}]}
            ]
            value = await source.read_resource("mem://x")
            assert value == {"uri": "mem://x", "text": "body:mem://x"}
        finally:
            await source.close()

    @pytest.mark.parametrize("repeat_cursor", [False, True])
    async def test_prompt_inventory_follows_pages_or_rejects_repeated_cursors(self, sdk, repeat_cursor):
        sdk.prompt_pages = {
            None: SimpleNamespace(prompts=[SimpleNamespace(name="first")], nextCursor="second"),
            "second": SimpleNamespace(
                prompts=[SimpleNamespace(name="second")], nextCursor="second" if repeat_cursor else None,
            ),
        }
        source = MCPToolSource(_server())
        try:
            if repeat_cursor:
                with pytest.raises(ValueError, match="cursor repeated"):
                    await source.list_prompts()
            else:
                assert [prompt["name"] for prompt in await source.list_prompts()] == ["first", "second"]
        finally:
            await source.close()
