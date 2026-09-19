# tests/unit/test_persona_tool_filtering.py
"""Persona tool-allowlist enforcement in the dispatcher (F7).

The allowlist is a SECURITY boundary: disallowed tools are hidden from the
advertised tool list AND blocked at execution (a hidden tool called anyway
returns a typed error and its handler never runs).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.sessions.tool_dispatch import TOOL_NOT_ALLOWED_ERROR, ToolDispatcher


class CapturingLLM:
    """Records the ``tools`` advertised on the first ``chat`` call."""

    def __init__(self) -> None:
        self.tools_seen: Any = "unset"

    async def chat(self, message: str = "", session_id: str = "", tools: Any = None, **kw: Any):
        if self.tools_seen == "unset":
            self.tools_seen = tools
        return "done"

    def get_last_raw_response(self, session_id: str = "") -> dict[str, Any]:
        # No tool calls → run_turn does a single chat and returns.
        return {"message": {"role": "assistant", "content": "done"}}

    def get_last_interaction_context_info(self, session_id: str = "") -> None:
        return None


def _tool(name: str, handler: Any) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"{name} tool",
        parameters={"x": {"type": "string", "required": True}},
        handler=handler,
    )


def _call(name: str, call_id: str = "c1", **args: Any) -> dict[str, Any]:
    return {"name": name, "id": call_id, "arguments": args}


class TestAdvertisementFiltering:
    @pytest.mark.asyncio
    async def test_disallowed_tools_are_not_advertised(self):
        llm = CapturingLLM()
        tools = [_tool("read_file", AsyncMock()), _tool("run_command", AsyncMock())]
        dispatcher = ToolDispatcher(llm, "sid", tools=tools, tool_allow=["read_file"])

        await dispatcher.run_turn("hi", "system")

        advertised = {getattr(t, "name", None) for t in (llm.tools_seen or [])}
        assert advertised == {"read_file"}

    @pytest.mark.asyncio
    async def test_no_allowlist_advertises_everything(self):
        llm = CapturingLLM()
        tools = [_tool("read_file", AsyncMock()), _tool("run_command", AsyncMock())]
        dispatcher = ToolDispatcher(llm, "sid", tools=tools)  # tool_allow=None

        await dispatcher.run_turn("hi", "system")

        advertised = {getattr(t, "name", None) for t in (llm.tools_seen or [])}
        assert advertised == {"read_file", "run_command"}


class TestExecutionBoundary:
    """The allowlist is enforced at DISPATCH, not merely advertisement."""

    @pytest.mark.asyncio
    async def test_hidden_tool_called_anyway_is_blocked(self):
        read_handler = AsyncMock(return_value="ok")
        run_handler = AsyncMock(return_value="DANGER")
        tools = [_tool("read_file", read_handler), _tool("run_command", run_handler)]
        dispatcher = ToolDispatcher(
            CapturingLLM(), "sid", tools=tools, tool_allow=["read_file"]
        )
        entries = dispatcher._aggregate_tools()

        tools_executed: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        results = await dispatcher._execute_tool_round(
            [_call("run_command", command="rm -rf /")],
            entries,
            tools_executed=tools_executed,
            pending_approvals=pending,
        )

        # Handler never ran; the call is blocked with the typed error.
        run_handler.assert_not_awaited()
        assert results[0]["success"] is False
        assert results[0]["error"] == TOOL_NOT_ALLOWED_ERROR.format(name="run_command")
        # Blocked calls are not counted as executed.
        assert tools_executed == []

    @pytest.mark.asyncio
    async def test_allowed_tool_executes(self):
        read_handler = AsyncMock(return_value="file body")
        tools = [_tool("read_file", read_handler)]
        dispatcher = ToolDispatcher(
            CapturingLLM(), "sid", tools=tools, tool_allow=["read_file"]
        )
        entries = dispatcher._aggregate_tools()

        results = await dispatcher._execute_tool_round(
            [_call("read_file", x="/etc/hostname")],
            entries,
            tools_executed=[],
            pending_approvals=[],
        )

        read_handler.assert_awaited_once()
        assert results[0]["success"] is True


class TestRuntimeToggle:
    @pytest.mark.asyncio
    async def test_set_allowlist_none_clears_restriction(self):
        run_handler = AsyncMock(return_value="ok")
        tools = [_tool("run_command", run_handler)]
        dispatcher = ToolDispatcher(
            CapturingLLM(), "sid", tools=tools, tool_allow=["read_file"]
        )
        entries = dispatcher._aggregate_tools()

        # Restricted → blocked.
        results = await dispatcher._execute_tool_round(
            [_call("run_command", x="1")], entries, tools_executed=[], pending_approvals=[]
        )
        assert results[0]["success"] is False
        run_handler.assert_not_awaited()

        # Cleared → allowed.
        dispatcher.set_tool_allowlist(None)
        assert dispatcher.tool_allowlist is None
        results = await dispatcher._execute_tool_round(
            [_call("run_command", x="1")], entries, tools_executed=[], pending_approvals=[]
        )
        assert results[0]["success"] is True
        run_handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_allowlist_denies_all(self):
        handler = AsyncMock()
        dispatcher = ToolDispatcher(
            CapturingLLM(), "sid", tools=[_tool("read_file", handler)], tool_allow=[]
        )
        assert dispatcher.tool_allowlist == set()
        entries = dispatcher._aggregate_tools()
        results = await dispatcher._execute_tool_round(
            [_call("read_file", x="1")], entries, tools_executed=[], pending_approvals=[]
        )
        assert results[0]["success"] is False
        handler.assert_not_awaited()
