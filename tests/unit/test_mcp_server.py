# tests/unit/test_mcp_server.py
"""
Unit tests for wairu.plugins.mcp_server (F1 server mode).

Pure-logic tests (tool selection, parameter-spec extraction) need no MCP SDK.
The FastMCP build + in-memory client round-trip is skipped cleanly when the
``mcp`` SDK is not installed.

Covers:
- tool_is_exposable: only genuinely read-only tools (low risk + idempotent +
  no approval) are exposable by default; low-risk-but-mutating tools and
  higher-risk tools need allowlisting
- _parameter_specs: decorator param-map and full JSON-schema shapes
- build_wairu_mcp_server: exposes exactly the read-only set, --allow extends it
- an in-process FastMCP client lists + calls a wairu-exposed read-only tool
"""

from __future__ import annotations

from typing import Any

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.plugins.mcp_server import (
    _parameter_specs,
    build_wairu_mcp_server,
    tool_is_exposable,
)


def _td(
    name: str,
    risk: str,
    parameters: dict[str, Any] | None = None,
    *,
    idempotent: bool = True,
    requires_approval: bool = False,
) -> ToolDefinition:
    async def handler(**kwargs: Any) -> Any:
        return {"tool": name, "args": kwargs}

    return ToolDefinition(
        name=name,
        description=f"{name} tool",
        parameters=parameters if parameters is not None else {},
        handler=handler,
        risk_level=risk,
        idempotent=idempotent,
        requires_approval=requires_approval,
    )


class _FakeSource:
    """Minimal ToolSource exposing fixed tools and an execute recorder."""

    def __init__(self, tools: list[ToolDefinition]) -> None:
        self._tools = tools
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return list(self._tools)

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((tool_name, arguments))
        for td in self._tools:
            if td.name == tool_name:
                return await td.handler(**arguments)
        raise LookupError(tool_name)


# =========================================================================
# Exposure policy
# =========================================================================


class TestToolIsExposable:
    def test_read_only_low_risk_is_exposable_by_default(self):
        assert tool_is_exposable(_td("read", "low", idempotent=True), set()) is True

    def test_low_risk_but_mutating_is_withheld(self):
        # A low-risk yet state-mutating tool (no idempotent marker) — e.g.
        # note_save / note_delete / memory_store / todo_write — must NOT cross
        # the HITL-less MCP boundary by default.
        assert tool_is_exposable(_td("note_save", "low", idempotent=False), set()) is False

    def test_low_risk_requiring_approval_is_withheld(self):
        assert (
            tool_is_exposable(
                _td("gated", "low", idempotent=True, requires_approval=True), set()
            )
            is False
        )

    def test_medium_and_high_withheld_by_default(self):
        assert tool_is_exposable(_td("edit", "medium"), set()) is False
        assert tool_is_exposable(_td("rm", "high"), set()) is False

    def test_allowlisted_tool_is_exposable_despite_risk(self):
        assert tool_is_exposable(_td("rm", "high"), {"rm"}) is True
        assert tool_is_exposable(_td("edit", "medium"), {"edit"}) is True

    def test_low_risk_mutating_tool_can_be_allowlisted(self):
        assert (
            tool_is_exposable(_td("note_save", "low", idempotent=False), {"note_save"}) is True
        )

    def test_allowlist_is_by_exact_name(self):
        assert tool_is_exposable(_td("rm", "high"), {"other"}) is False


# =========================================================================
# Parameter spec extraction
# =========================================================================


class TestParameterSpecs:
    def test_decorator_param_map(self):
        params = {
            "path": {"type": "string", "required": True},
            "limit": {"type": "integer", "default": 10},
        }
        specs = {n: (t, req, default) for n, t, req, default in _parameter_specs(params)}
        assert specs["path"] == (str, True, None)
        assert specs["limit"] == (int, False, 10)

    def test_json_schema_object(self):
        params = {
            "type": "object",
            "properties": {"q": {"type": "string"}, "n": {"type": "integer", "default": 3}},
            "required": ["q"],
        }
        specs = {n: (t, req, default) for n, t, req, default in _parameter_specs(params)}
        assert specs["q"] == (str, True, None)
        assert specs["n"] == (int, False, 3)

    def test_non_dict_returns_empty(self):
        assert _parameter_specs(None) == []
        assert _parameter_specs("nope") == []


# =========================================================================
# Server build (requires the mcp SDK)
# =========================================================================


class TestBuildServer:
    def setup_method(self) -> None:
        pytest.importorskip("mcp", reason="mcp SDK not installed (install wairu[mcp])")

    def _mixed_source(self) -> _FakeSource:
        return _FakeSource(
            [
                _td("read_file", "low", {"path": {"type": "string", "required": True}}),
                _td("web_search", "low", {"q": {"type": "string", "required": True}}),
                # Low-risk but state-mutating (no idempotent marker) — must be
                # withheld just like the medium/high tools.
                _td(
                    "note_save",
                    "low",
                    {"key": {"type": "string", "required": True}},
                    idempotent=False,
                ),
                _td("write_file", "medium", {"path": {"type": "string", "required": True}}),
                _td("run_shell", "high", {"cmd": {"type": "string", "required": True}}),
            ]
        )

    def test_default_exposes_only_read_only(self):
        source = self._mixed_source()
        _server, exposed, skipped = build_wairu_mcp_server(source)
        assert exposed == ["read_file", "web_search"]
        assert skipped == ["note_save", "run_shell", "write_file"]

    def test_allow_extends_the_exposed_set(self):
        source = self._mixed_source()
        _server, exposed, skipped = build_wairu_mcp_server(source, allow={"write_file"})
        assert exposed == ["read_file", "web_search", "write_file"]
        assert skipped == ["note_save", "run_shell"]

    def test_allow_extends_to_low_risk_mutating_tool(self):
        source = self._mixed_source()
        _server, exposed, skipped = build_wairu_mcp_server(source, allow={"note_save"})
        assert exposed == ["note_save", "read_file", "web_search"]
        assert skipped == ["run_shell", "write_file"]

    def test_allow_unknown_tool_is_harmless(self):
        source = self._mixed_source()
        _server, exposed, _skipped = build_wairu_mcp_server(source, allow={"does_not_exist"})
        assert exposed == ["read_file", "web_search"]


# =========================================================================
# In-process client round-trip (requires the mcp SDK)
# =========================================================================


class TestRoundTrip:
    async def test_client_lists_and_calls_exposed_low_risk_tool(self):
        pytest.importorskip("mcp", reason="mcp SDK not installed (install wairu[mcp])")
        from mcp.shared.memory import create_connected_server_and_client_session as connect

        source = _FakeSource(
            [
                _td(
                    "read_file",
                    "low",
                    {
                        "path": {"type": "string", "required": True},
                        "limit": {"type": "integer", "default": 5},
                    },
                ),
                _td("write_file", "high", {"path": {"type": "string", "required": True}}),
            ]
        )
        server, exposed, skipped = build_wairu_mcp_server(source)
        assert exposed == ["read_file"]
        assert skipped == ["write_file"]

        async with connect(server._mcp_server) as client:
            await client.initialize()
            listing = await client.list_tools()
            names = {t.name for t in listing.tools}
            # Only the low-risk tool is visible to the external client.
            assert names == {"read_file"}
            schema = next(t.inputSchema for t in listing.tools if t.name == "read_file")
            assert schema["required"] == ["path"]
            assert schema["properties"]["limit"]["default"] == 5

            result = await client.call_tool("read_file", {"path": "/etc/hosts"})
            assert result.isError is False
            assert "read_file" in result.content[0].text
        # The call was routed through the source's execute path.
        assert source.calls == [("read_file", {"path": "/etc/hosts", "limit": 5})]
