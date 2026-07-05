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
