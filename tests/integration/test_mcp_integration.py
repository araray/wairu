# tests/integration/test_mcp_integration.py
"""
End-to-end MCP bridge smoke test (F1).

Launches the in-repo FastMCP echo server (tests/fixtures/mcp_echo_server.py)
as a real stdio subprocess via the official mcp SDK and drives its tools
through MCPToolSource and the ToolDispatcher — the same path a REPL/fly
session uses.

Skipped cleanly when the mcp SDK is not installed (minimal CI leg).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp", reason="mcp SDK not installed (install wairu[mcp])")

from wairu.plugins.mcp_bridge import MCPServerConfig, MCPToolSource
from wairu.sessions.tool_dispatch import ToolDispatcher

ECHO_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_echo_server.py"
RESOURCE_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_resource_server.py"


def _echo_server_config(**overrides: Any) -> MCPServerConfig:
    base: dict[str, Any] = {
        "name": "echo",
        "command": sys.executable,
        "args": [str(ECHO_SERVER)],
    }
    base.update(overrides)
    return MCPServerConfig(**base)


class ScriptedLLMCore:
    """LLMCore double: first turn calls a tool, second turn answers."""

    def __init__(self, tool_name: str, arguments: dict[str, Any]):
        self._raw_seq: list[Any] = [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": tool_name, "arguments": arguments}}
                    ],
                }
            },
            None,
        ]
        self.chat_calls: list[dict[str, Any]] = []

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        self.chat_calls.append({"message": message, "tools": tools})
        return "(calling tool)" if len(self.chat_calls) == 1 else "final answer"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


class TestMCPEndToEnd:
    async def test_dispatcher_executes_echo_tool_via_stdio(self):
        """Full path: config → source → dispatcher turn → MCP subprocess."""
        source = MCPToolSource(_echo_server_config(allow=["echo"]))
        llm = ScriptedLLMCore("echo__echo", {"text": "hello mcp"})
        dispatcher = ToolDispatcher(llm, "sid", tools=[], sources=[source])
        try:
            result = await dispatcher.run_turn("please echo", "SYS")

            assert result.response_text == "final answer"
            assert len(result.tools_executed) == 1
            executed = result.tools_executed[0]
            assert executed["tool_name"] == "echo__echo"
            assert executed["success"] is True
            assert "echo: hello mcp" in str(executed["result"])
            # The native tool schema reached the LLM on the first chat call.
            first_tools = llm.chat_calls[0]["tools"]
            assert first_tools is not None
            assert any(t.name == "echo__echo" for t in first_tools)
        finally:
            await source.close()
        assert source.state == "closed"

    async def test_approval_defaults_and_allowlist_against_real_server(self):
        source = MCPToolSource(_echo_server_config(allow=["echo"]))
        try:
            definitions = {td.name: td for td in source.get_tool_definitions()}
            assert set(definitions) == {"echo__echo", "echo__fail"}
            assert definitions["echo__echo"].requires_approval is False
            assert definitions["echo__echo"].risk_level == "low"
            assert definitions["echo__fail"].requires_approval is True
            assert definitions["echo__fail"].risk_level == "high"
            # Real FastMCP input schema passes through as an object schema.
            schema = definitions["echo__echo"].parameters
            assert schema.get("type") == "object"
            assert "text" in schema.get("properties", {})
        finally:
            await source.close()

    async def test_server_side_error_maps_to_error_dict(self):
        source = MCPToolSource(_echo_server_config())
        try:
            source.get_tool_definitions()
            value = await source.execute("echo__fail", {"text": "boom"})
            assert isinstance(value, dict)
            assert "error" in value
            assert "intentional failure: boom" in value["error"]
        finally:
            await source.close()

    async def test_multiple_calls_reuse_one_connection(self):
        source = MCPToolSource(_echo_server_config())
        try:
            first = await source.execute("echo__echo", {"text": "one"})
            second = await source.execute("echo__echo", {"text": "two"})
            assert "one" in str(first)
            assert "two" in str(second)
            assert source.state == "connected"
        finally:
            await source.close()


def _resource_server_config(**overrides: Any) -> MCPServerConfig:
    base: dict[str, Any] = {
        "name": "res",
        "command": sys.executable,
        "args": [str(RESOURCE_SERVER)],
    }
    base.update(overrides)
    return MCPServerConfig(**base)


class TestMCPResourcesPromptsEndToEnd:
    """Resources/prompts consumption against a real FastMCP server."""

    async def test_list_resources_and_prompts(self):
        source = MCPToolSource(_resource_server_config())
        try:
            resources = await source.list_resources()
            assert [r["uri"] for r in resources] == ["mem://doc.txt"]
            assert resources[0]["name"] == "doc"

            prompts = await source.list_prompts()
            assert [p["name"] for p in prompts] == ["summarize"]
            assert prompts[0]["arguments"][0]["name"] == "text"
        finally:
            await source.close()

    async def test_read_resource_returns_body(self):
        source = MCPToolSource(_resource_server_config())
        try:
            value = await source.read_resource("mem://doc.txt")
            assert value["uri"] == "mem://doc.txt"
            assert "the resource body" in value["text"]
        finally:
            await source.close()

    async def test_expose_resources_adds_synthetic_read_tool(self):
        source = MCPToolSource(_resource_server_config(expose_resources=True))
        try:
            names = {td.name for td in source.get_tool_definitions()}
            assert "res__read_resource" in names
            # Reading through the synthetic tool routes to read_resource.
            value = await source.execute("res__read_resource", {"uri": "mem://doc.txt"})
            assert "the resource body" in value["text"]
        finally:
            await source.close()

    async def test_no_synthetic_tool_without_flag(self):
        source = MCPToolSource(_resource_server_config())
        try:
            names = {td.name for td in source.get_tool_definitions()}
            assert "res__read_resource" not in names
            assert names == {"res__echo"}
        finally:
            await source.close()


class TestMCPServeRoundTrip:
    """`wairu mcp serve` exposes only genuinely read-only builtin tools; a
    client can list + call one over an in-process FastMCP session."""

    async def test_real_registry_exposes_read_only_only(self):
        from mcp.shared.memory import create_connected_server_and_client_session as connect

        from wairu.plugins.mcp_server import build_wairu_mcp_server
        from wairu.plugins.registry import PluginRegistry
        from wairu.plugins.sources import RegistryToolSource

        registry = PluginRegistry(auto_enable_builtin=True)
        await registry.discover_and_load()
        source = RegistryToolSource(registry)
        try:
            server, exposed, skipped = build_wairu_mcp_server(source)
            # A read-only builtin is exposed; mutating ones are withheld.
            assert "read_file" in exposed
            assert "write_file" not in exposed
            assert "run_command" not in exposed
            assert "write_file" in skipped
            # Security: low-risk BUT state-mutating builtins must not cross the
            # HITL-less MCP boundary by default (they carry no idempotent
            # marker), even though their risk_level is "low".
            for mutating in ("note_save", "note_delete", "todo_write"):
                assert mutating not in exposed
                assert mutating in skipped
            # Their read-only siblings remain exposed.
            assert "note_load" in exposed
            assert "todo_read" in exposed

            async with connect(server._mcp_server) as client:
                await client.initialize()
                listing = await client.list_tools()
                names = {t.name for t in listing.tools}
                assert "read_file" in names
                assert "write_file" not in names
                # Call a real low-risk tool end-to-end.
                result = await client.call_tool("list_dir", {"path": "."})
                assert result.isError is False
                assert result.content and result.content[0].text
        finally:
            await registry.shutdown()

    async def test_allow_exposes_a_mutating_tool(self):
        from wairu.plugins.mcp_server import build_wairu_mcp_server
        from wairu.plugins.registry import PluginRegistry
        from wairu.plugins.sources import RegistryToolSource

        registry = PluginRegistry(auto_enable_builtin=True)
        await registry.discover_and_load()
        source = RegistryToolSource(registry)
        try:
            _server, exposed, _skipped = build_wairu_mcp_server(source, allow={"write_file"})
            assert "write_file" in exposed
        finally:
            await registry.shutdown()
