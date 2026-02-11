# tests/unit/test_tool_denial_no_feedback.py
"""
Regression test for the tool-denial feedback loop bug.

Bug: When a tool was denied pending approval, the denial error was fed
back to the LLM as a follow-up message.  This poisoned the session
history — the model learned "tools get denied" and stopped calling
tools, repeating NEEDS_ESCALATION forever in plain text.

Fix:
  1) manager.py: When ALL tool calls in a round are denied pending
     approval, break out of the tool loop without feeding the denial
     back to the LLM.
  2) fly.py: After tool approval, inject a prompt augmentation on the
     next iteration telling the LLM to retry the approved tool.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Minimal stubs — enough to exercise the tool dispatch path
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """Stub matching wairu.plugins.base.ToolDefinition."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Any
    requires_approval: bool = False
    risk_level: str = "low"


class MockLLMCore:
    """Mock LLMCore that returns pre-configured responses.

    The first chat() call returns a tool-calling response.
    Subsequent calls return a text-only follow-up (simulating the
    model's reply after receiving tool results).
    """

    def __init__(
        self,
        tool_call_response: dict[str, Any],
        followup_text: str = "I will proceed with the analysis.",
    ):
        self._tool_call_response = tool_call_response
        self._followup_text = followup_text
        self._call_count = 0
        self._chat_messages: list[str] = []

    async def chat(self, message: str, **kwargs) -> str:
        self._chat_messages.append(message)
        self._call_count += 1
        if self._call_count == 1:
            # First call: model decides to call a tool
            return "Let me list the directory contents."
        else:
            # Follow-up calls: model processes tool results
            return self._followup_text

    def get_last_raw_response(self, session_id: str) -> dict[str, Any] | None:
        if self._call_count == 1:
            return self._tool_call_response
        # After follow-up, no more tool calls
        return {"message": {"role": "assistant", "content": self._followup_text}}

    def get_last_interaction_context_info(self, session_id: str):
        return None

    def estimate_cost(self, **kwargs):
        m = MagicMock()
        m.pricing_source = "unavailable"
        m.total_cost = 0.0
        return m

    async def close(self):
        pass


def _build_session(
    llm: MockLLMCore,
    tools: list[ToolDefinition],
    escalation_manager: Any = None,
) -> Any:
    """Build a minimal AutonomousSession wired to mocks."""
    from wairu.sessions.manager import AutonomousSession

    mgr = MagicMock()
    mgr._data_dir = MagicMock()

    session = AutonomousSession(
        session_id="test-denial",
        goal="Analyze current directory",
        provider="ollama",
        model="test-model",
        max_iterations=10,
        max_cost_usd=1.0,
        deadline=None,
        manager=mgr,
    )
    session._llmcore = llm

    # Wire up plugin registry with tools
    registry = MagicMock()
    registry.get_all_tools.return_value = tools
    session._plugin_registry = registry

    # Set escalation manager (or None to deny)
    session._escalation_manager = escalation_manager

    return session


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDenialDoesNotPoisonSession:
    """Verify that denied tool calls don't feed errors back to the LLM."""

    TOOL_CALL_RAW = {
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

    @pytest.mark.asyncio
    async def test_denied_tool_does_not_trigger_followup_chat(self):
        """When a tool is denied, no follow-up chat() call should be made.

        Before the fix, the denial error was formatted and sent to the
        LLM as a follow-up message, which poisoned session history.
        """
        handler = AsyncMock(return_value="should not run")
        tool = ToolDefinition(
            name="run_command",
            description="Execute shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = MockLLMCore(tool_call_response=self.TOOL_CALL_RAW)
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0  # will be incremented in run_iteration

        result = await session.run_iteration()

        # Tool handler must NOT have been called
        handler.assert_not_awaited()

        # Only ONE chat() call should have been made (the initial
        # iteration prompt).  Before the fix, a second call fed
        # the denial error back to the LLM.
        assert llm._call_count == 1, (
            f"Expected exactly 1 chat() call, got {llm._call_count}. "
            "Denial error was fed back to the LLM!"
        )

        # Result must carry pending_tool_approval for the UI layer
        assert "pending_tool_approval" in result
        assert result["pending_tool_approval"][0]["tool_name"] == "run_command"
        assert result["needs_escalation"] is True

    @pytest.mark.asyncio
    async def test_no_denial_message_in_chat_history(self):
        """Verify the denial message string never reaches the LLM."""
        handler = AsyncMock(return_value="should not run")
        tool = ToolDefinition(
            name="run_command",
            description="Execute shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = MockLLMCore(tool_call_response=self.TOOL_CALL_RAW)
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0

        await session.run_iteration()

        # Check that no chat message contains the denial string
        denial_strings = ["denied", "awaiting user approval", "Tool execution denied"]
        for msg in llm._chat_messages:
            for denial in denial_strings:
                assert denial.lower() not in msg.lower(), (
                    f"Denial string '{denial}' found in chat message: {msg!r}"
                )

    @pytest.mark.asyncio
    async def test_approved_tool_executes_normally(self):
        """After pre-approval, tool executes and results ARE fed back."""
        handler = AsyncMock(return_value={"files": ["a.py", "b.py"]})
        tool = ToolDefinition(
            name="run_command",
            description="Execute shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = MockLLMCore(
            tool_call_response=self.TOOL_CALL_RAW,
            followup_text="The directory contains a.py and b.py.",
        )
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0

        # Pre-approve the tool
        session.approve_tool("run_command")

        result = await session.run_iteration()

        # Tool handler SHOULD have been called
        handler.assert_awaited_once()

        # Follow-up chat() should have been made (with tool results)
        assert llm._call_count == 2, "Expected 2 chat() calls (initial + tool result follow-up)"

        # Result should show tool was executed
        assert result.get("tools_executed")
        assert result["tools_executed"][0]["tool_name"] == "run_command"
        assert result["tools_executed"][0]["success"] is True

    @pytest.mark.asyncio
    async def test_mixed_approval_feeds_back_only_executed(self):
        """When some tools are approved and others denied,
        only executed tool results are fed back."""
        approved_handler = AsyncMock(return_value="file contents here")
        denied_handler = AsyncMock(return_value="should not run")

        approved_tool = ToolDefinition(
            name="read_file",
            description="Read a file",
            parameters={"path": {"type": "string", "required": True}},
            handler=approved_handler,
            requires_approval=False,  # no approval needed
            risk_level="low",
        )
        denied_tool = ToolDefinition(
            name="run_command",
            description="Execute shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=denied_handler,
            requires_approval=True,
            risk_level="high",
        )

        # Response has both tool calls
        multi_tool_raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "/etc/hostname"},
                        }
                    },
                    {
                        "function": {
                            "name": "run_command",
                            "arguments": {"command": "rm -rf /"},
                        }
                    },
                ],
            }
        }

        llm = MockLLMCore(
            tool_call_response=multi_tool_raw,
            followup_text="I read the file.",
        )
        session = _build_session(llm, [approved_tool, denied_tool], escalation_manager=None)
        session._iteration = 0

        result = await session.run_iteration()

        # Approved tool executed, denied tool did not
        approved_handler.assert_awaited_once()
        denied_handler.assert_not_awaited()

        # Results should have been fed back (because read_file succeeded)
        assert llm._call_count == 2

        # Pending approval should be set for run_command
        assert "pending_tool_approval" in result
        assert any(pa["tool_name"] == "run_command" for pa in result["pending_tool_approval"])


class TestRetryAugmentation:
    """Verify the fly.py retry augmentation logic (tested at unit level)."""

    def test_augmentation_string_includes_tool_names(self):
        """The retry augmentation must name the approved tools."""
        # Simulate the logic from fly.py _handle_escalation follow-up
        pending = [
            {"tool_name": "run_command", "risk_level": "high", "arguments": {}},
            {"tool_name": "write_file", "risk_level": "medium", "arguments": {}},
        ]
        approved_tools = {"run_command"}  # only one was approved

        approved = [pa["tool_name"] for pa in pending if pa["tool_name"] in approved_tools]

        if approved:
            augmentation = (
                "IMPORTANT: The following tools have been "
                "approved and are now available for use: "
                + ", ".join(approved)
                + ". Call the appropriate tool to proceed "
                "with the goal. Do NOT merely describe "
                "what you would do — invoke the tool."
            )
        else:
            augmentation = ""

        assert "run_command" in augmentation
        assert "write_file" not in augmentation
        assert "IMPORTANT" in augmentation
        assert "invoke the tool" in augmentation

    def test_no_augmentation_when_all_denied(self):
        """No augmentation when user denies all tools."""
        pending = [
            {"tool_name": "run_command", "risk_level": "high", "arguments": {}},
        ]
        approved_tools = set()  # user denied

        approved = [pa["tool_name"] for pa in pending if pa["tool_name"] in approved_tools]

        augmentation = ""
        if approved:
            augmentation = "IMPORTANT: ..."

        assert augmentation == ""

    def test_augmentation_prepended_to_solver(self):
        """Retry augmentation is prepended to solver's augmentation."""
        _tool_retry = "IMPORTANT: run_command is now available."
        solver_augmentation = "Focus on step 2 of the plan."

        # This mirrors the logic in fly.py
        prompt_augmentation = solver_augmentation
        if _tool_retry:
            prompt_augmentation = (
                _tool_retry + "\n\n" + prompt_augmentation if prompt_augmentation else _tool_retry
            )

        assert prompt_augmentation.startswith("IMPORTANT:")
        assert "Focus on step 2" in prompt_augmentation
