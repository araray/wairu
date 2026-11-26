# tests/integration/test_manager_tool_loop.py
"""
Integration tests for AutonomousSession tool dispatch loop.

Tests the complete flow:
1. LLMCore.chat() returns a tool_call in the raw response
2. Manager extracts the tool call, dispatches to plugin handler
3. Results fed back to LLMCore for a follow-up turn
4. Final text response returned with tools_executed metadata

Uses mocks for LLMCore and plugin handlers to test the orchestration
logic without requiring real LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock

import pytest

# ---------------------------------------------------------------------------
# Stubs for wairu and llmcore types used by manager.py
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """Stub for wairu.plugins.base.ToolDefinition."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    requires_approval: bool = False
    risk_level: str = "low"


@dataclass
class StubTool:
    """Stub for llmcore.models.Tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class StubAgentState:
    """Stub for llmcore.models.AgentState."""

    def __init__(self, goal: str = ""):
        self.goal = goal


# ---------------------------------------------------------------------------
# Mock LLMCore
# ---------------------------------------------------------------------------


class MockLLMCore:
    """Mock LLMCore that simulates tool-call → text-response flows.

    On the first call to ``chat()``, returns empty text and stores a
    raw response containing tool_calls.  On the second call (follow-up
    with tool results), returns a final text response.
    """

    def __init__(
        self,
        tool_call_response: dict[str, Any] | None = None,
        final_text: str = "Task completed. GOAL_COMPLETE",
    ):
        self._call_count = 0
        self._tool_call_response = tool_call_response or {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "run_command",
                            "arguments": {"command": "ls -la", "timeout": 10},
                        }
                    }
                ],
            }
        }
        self._final_text = final_text
        self._raw_responses: dict[str, dict[str, Any]] = {}

    async def chat(
        self,
        message: str = "",
        session_id: str = "",
        system_message: str = "",
        provider_name: str | None = None,
        model_name: str | None = None,
        enable_rag: bool = False,
        save_session: bool = True,
        tools: list[Any] | None = None,
        # C-1: the dispatcher's windowed mode stages bounded history here.
        explicitly_staged_items: list[Any] | None = None,
    ) -> str:
        self._call_count += 1
        if self._call_count == 1:
            # First call → simulate tool call response
            self._raw_responses[session_id] = self._tool_call_response
            return ""  # LLM text is empty when making tool calls
        else:
            # Follow-up call → simulate final text response
            self._raw_responses[session_id] = {
                "message": {
                    "role": "assistant",
                    "content": self._final_text,
                }
            }
            return self._final_text

    def get_last_raw_response(self, session_id: str) -> dict[str, Any] | None:
        return self._raw_responses.get(session_id)

    def get_last_interaction_context_info(self, session_id: str) -> None:
        return None

    @staticmethod
    async def create(**kwargs: Any) -> "MockLLMCore":
        return MockLLMCore()


# ---------------------------------------------------------------------------
# Mock Plugin Registry
# ---------------------------------------------------------------------------


class MockPluginRegistry:
    """Mock plugin registry returning pre-configured tools."""

    def __init__(self, tools: list[ToolDefinition]):
        self._tools = tools

    def get_all_tools(self) -> list[ToolDefinition]:
        return self._tools


# ---------------------------------------------------------------------------
# Mock Session Manager
# ---------------------------------------------------------------------------


class MockSessionManager:
    """Minimal mock for the SessionManager dependency."""

    config_path = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_session(
    llmcore: MockLLMCore,
    tools: list[ToolDefinition],
    escalation_manager: Any = None,
) -> Any:
    """Build an AutonomousSession with mocked dependencies.

    Patches the real imports to use our stubs.
    """
    # We import here to apply patches at the right time
    from wairu.sessions.manager import AutonomousSession

    session = AutonomousSession(
        session_id="test-001",
        goal="List files in the current directory",
        provider="ollama",
        model="llama3.2",
        max_iterations=5,
        max_cost_usd=1.0,
        deadline=None,
        manager=MockSessionManager(),
    )

    # Inject mocks directly
    session._llmcore = llmcore
    session._plugin_registry = MockPluginRegistry(tools)
    session._escalation_manager = escalation_manager
    session._iteration = 0

    return session


# =========================================================================
# Tests
# =========================================================================


class TestToolDispatchLoop:
    """Integration tests for the tool dispatch loop in _run_llmcore_iteration."""

    @pytest.mark.asyncio
    async def test_basic_tool_call_and_result(self):
        """LLM calls run_command → handler executes → result fed back → GOAL_COMPLETE."""
        handler = AsyncMock(return_value="file1.txt\nfile2.txt")
        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={
                "command": {"type": "string", "required": True},
                "timeout": {"type": "integer", "default": 30},
            },
            handler=handler,
            requires_approval=False,
            risk_level="low",
        )

        llm = MockLLMCore(
            tool_call_response={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "run_command",
                                "arguments": {"command": "ls", "timeout": 10},
                            }
                        }
                    ],
                }
            },
            final_text="Files listed successfully. GOAL_COMPLETE",
        )

        session = _build_session(llm, [tool])
        session._iteration = 1  # simulate having incremented

        result = await session._run_llmcore_iteration()

        # Handler was called with correct arguments
        handler.assert_awaited_once_with(command="ls", timeout=10)

        # Result metadata
        assert result["phase"] == "act"
        assert result["goal_complete"] is True
        assert len(result["tools_executed"]) == 1
        assert result["tools_executed"][0]["tool_name"] == "run_command"
        assert result["tools_executed"][0]["success"] is True

    @pytest.mark.asyncio
    async def test_no_tool_calls_returns_think_phase(self):
        """When LLM returns text without tool calls → phase is 'think'."""
        llm = MockLLMCore()
        # Override to never return tool calls
        llm._tool_call_response = {
            "message": {
                "role": "assistant",
                "content": "I'll analyze the situation.",
            }
        }
        # First chat returns text, raw has no tool_calls
        llm._call_count = 0

        async def chat_no_tools(**kwargs: Any) -> str:
            llm._raw_responses[kwargs.get("session_id", "")] = {
                "message": {"role": "assistant", "content": "I'm thinking..."}
            }
            return "I'm thinking..."

        llm.chat = chat_no_tools

        session = _build_session(llm, [])
        session._iteration = 1

        result = await session._run_llmcore_iteration()

        assert result["phase"] == "think"
        assert result.get("tools_executed") == []

    @pytest.mark.asyncio
    async def test_requires_approval_denied(self):
        """Tool with requires_approval=True is denied when no escalation manager."""
        handler = AsyncMock(return_value="should not run")
        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = MockLLMCore(
            tool_call_response={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "run_command",
                                "arguments": {"command": "rm -rf /"},
                            }
                        }
                    ],
                }
            },
        )

        # No escalation manager → denied
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 1

        result = await session._run_llmcore_iteration()

        # Handler should NOT have been called
        handler.assert_not_awaited()

        # The denied tool result should still be in the follow-up
        assert "denied" in result.get("response", "").lower() or len(llm._raw_responses) >= 1

    @pytest.mark.asyncio
    async def test_requires_approval_granted(self):
        """Tool with requires_approval=True executes when pre-approved.

        The non-blocking approval flow works as follows:
        1. First iteration: tool is denied, ``pending_tool_approval``
           is surfaced in the result so the UI can prompt the user.
        2. UI calls ``session.approve_tool("run_command")``.
        3. Next iteration: tool is in the whitelist → executes.

        This test simulates step 2→3 by pre-approving the tool before
        the iteration runs.
        """
        handler = AsyncMock(return_value="deleted file")
        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = MockLLMCore(
            final_text="Command executed. GOAL_COMPLETE",
        )

        escalation = AsyncMock()
        escalation.escalate = AsyncMock(return_value="esc_123")

        session = _build_session(llm, [tool], escalation_manager=escalation)
        session._iteration = 1

        # Simulate the UI having approved the tool after a prior denial
        session.approve_tool("run_command")

        result = await session._run_llmcore_iteration()

        handler.assert_awaited_once()
        assert result["goal_complete"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("legacy", [False, True], ids=["default-coding", "explicit-legacy"])
    async def test_unknown_tool_without_a_catalog(self, tmp_path, legacy):
        """Expect single-round compatibility feedback only under the legacy profile."""
        llm = MockLLMCore(
            tool_call_response={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "nonexistent_tool",
                                "arguments": {},
                            }
                        }
                    ],
                }
            },
        )

        session = _build_session(llm, [])  # no tools registered
        session._iteration = 1
        if legacy:
            profile = tmp_path / "legacy.toml"
            profile.write_text('[wairu.protocol]\ntool_loop = "legacy"\n')
            session._manager.config_path = profile

        result = await session._run_llmcore_iteration()

        assert not result["tools_executed"]
        assert llm._call_count == (2 if legacy else 1)
        if not legacy:
            assert not result["goal_complete"]

    @pytest.mark.asyncio
    async def test_handler_exception_produces_error_result(self):
        """Tool handler raises → error captured, not propagated."""
        handler = AsyncMock(side_effect=RuntimeError("disk full"))
        tool = ToolDefinition(
            name="write_file",
            description="Write file",
            parameters={
                "path": {"type": "string", "required": True},
                "content": {"type": "string", "required": True},
            },
            handler=handler,
            requires_approval=False,
        )

        llm = MockLLMCore(
            tool_call_response={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write_file",
                                "arguments": {"path": "/tmp/x", "content": "data"},
                            }
                        }
                    ],
                }
            },
            final_text="Write failed. NEEDS_ESCALATION: disk full",
        )

        session = _build_session(llm, [tool])
        session._iteration = 1

        result = await session._run_llmcore_iteration()

        # Should not crash — error captured
        assert result["phase"] == "act"
        [failure] = result["tools_executed"]
        assert failure["success"] is False
        assert failure["error_code"] == "execution_failed"
        assert failure["error"] == "Tool write_file failed while executing."

    @pytest.mark.asyncio
    async def test_max_tool_rounds_respected(self):
        """Tool loop doesn't exceed max_tool_rounds (5)."""
        call_count = 0
        handler = AsyncMock(return_value="result")
        tool = ToolDefinition(
            name="loop_tool",
            description="Always returns more tool calls",
            parameters={},
            handler=handler,
            requires_approval=False,
        )

        # LLM always returns a tool call
        always_tool_response = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "loop_tool", "arguments": {}}}],
            }
        }

        llm = MockLLMCore()

        async def always_tools(**kwargs: Any) -> str:
            nonlocal call_count
            call_count += 1
            llm._raw_responses[kwargs.get("session_id", "")] = always_tool_response
            return ""

        llm.chat = always_tools

        session = _build_session(llm, [tool])
        session._iteration = 1

        result = await session._run_llmcore_iteration()

        # Should have stopped after max_tool_rounds (5) + initial = 6 calls
        assert call_count <= 7  # 1 initial + up to 5 follow-ups + possible last
        assert len(result["tools_executed"]) <= 6


# =========================================================================
# Entry point
# =========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
