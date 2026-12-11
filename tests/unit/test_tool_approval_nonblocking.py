# tests/unit/test_tool_approval_nonblocking.py
"""
Tests for the non-blocking tool approval flow in AutonomousSession.

Covers:
- _request_tool_approval returns immediately (no blocking wait)
- Pre-approved tools bypass escalation
- Denied tools surface as pending_tool_approval in iteration result
- approve_tool() whitelists tool for subsequent calls
- _handle_escalation in fly.py routes tool approvals correctly
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Minimal stubs to avoid importing full wairu/llmcore dep trees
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
class StubAgentState:
    goal: str = ""


class StubEscalationManager:
    """Minimal stub capturing escalate() calls without blocking."""

    def __init__(self):
        self.calls: list[dict] = []

    async def escalate(self, **kwargs):
        self.calls.append(kwargs)
        # Non-blocking: return immediately
        return None


# ---------------------------------------------------------------------------
# Tests: _request_tool_approval
# ---------------------------------------------------------------------------


class TestRequestToolApproval:
    """Tests for AutonomousSession._request_tool_approval."""

    def _make_session(self):
        """Build a minimal AutonomousSession with mocked deps."""
        # Import the real class
        from wairu.sessions.manager import AutonomousSession

        mgr_mock = MagicMock()
        session = AutonomousSession(
            session_id="test-123",
            goal="Test goal",
            provider="ollama",
            model="test-model",
            max_iterations=10,
            max_cost_usd=1.0,
            deadline=None,
            manager=mgr_mock,
        )
        # Inject stub escalation manager
        session._escalation_manager = StubEscalationManager()
        # Cache the enums to avoid imports at runtime
        session._escalation_level_action = MagicMock()
        session._escalation_reason_approval = MagicMock()
        return session

    @pytest.mark.asyncio
    async def test_unapproved_tool_returns_false_immediately(self):
        """Unapproved tools return False without blocking."""
        session = self._make_session()
        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={"command": {"type": "string"}},
            handler=AsyncMock(),
            requires_approval=True,
            risk_level="high",
        )
        # Should return immediately — NOT block for 300s
        result = await asyncio.wait_for(
            session._request_tool_approval(tool, {"command": "ls"}),
            timeout=2.0,
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_unapproved_tool_fires_nonblocking_escalation(self):
        """Unapproved tool fires escalation with wait_for_response=False."""
        session = self._make_session()
        esc_mgr = session._escalation_manager
        tool = ToolDefinition(
            name="delete_file",
            description="Delete a file",
            parameters={},
            handler=AsyncMock(),
            requires_approval=True,
            risk_level="high",
        )
        await session._request_tool_approval(tool, {"path": "/tmp/x"})

        assert len(esc_mgr.calls) == 1
        assert esc_mgr.calls[0]["wait_for_response"] is False

    @pytest.mark.asyncio
    async def test_preapproved_tool_returns_true(self):
        """Tools added via approve_tool() are approved immediately."""
        session = self._make_session()
        session.approve_tool("run_command")

        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={},
            handler=AsyncMock(),
            requires_approval=True,
            risk_level="high",
        )
        result = await session._request_tool_approval(tool, {"command": "ls"})
        assert result is True
        # No escalation fired for pre-approved tools
        assert len(session._escalation_manager.calls) == 0

    @pytest.mark.asyncio
    async def test_approve_tool_is_additive(self):
        """Multiple tools can be approved independently."""
        session = self._make_session()
        session.approve_tool("tool_a")
        session.approve_tool("tool_b")
        assert "tool_a" in session._approved_tools
        assert "tool_b" in session._approved_tools


# ---------------------------------------------------------------------------
# Tests: pending_tool_approval in iteration result
# ---------------------------------------------------------------------------


class TestPendingToolApprovalInResult:
    """Verify denied tools surface as pending_tool_approval in results."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hook_changes_arguments", [False, True])
    async def test_fly_invocation_approval_is_for_one_exact_retry(self, hook_changes_arguments):
        """The Lite dispatcher permits one exact retry and catches changed arguments."""
        from wairu.sessions.manager import AutonomousSession

        mgr_mock = MagicMock()
        session = AutonomousSession(
            session_id="test-456",
            goal="Test goal",
            provider="ollama",
            model="test-model",
            max_iterations=10,
            max_cost_usd=1.0,
            deadline=None,
            manager=mgr_mock,
        )
        session._escalation_manager = StubEscalationManager()
        session._escalation_level_action = MagicMock()
        session._escalation_reason_approval = MagicMock()

        # Mock LLMCore that returns a tool call requiring approval.
        # get_last_raw_response returns tool_calls on first call, then
        # a plain text response for subsequent rounds (after tool results
        # are fed back), so the tool loop doesn't re-trigger the same call.
        mock_llmcore = AsyncMock()
        mock_llmcore.chat = AsyncMock(return_value="I'll run the command")

        _raw_call_count = 0

        def _get_last_raw_response(session_id):
            nonlocal _raw_call_count
            _raw_call_count += 1
            if _raw_call_count == 1:
                return {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "run_command",
                                    "arguments": '{"command": "ls -R"}',
                                },
                            }
                        ],
                    }
                }
            # Subsequent rounds: no tool calls (LLM produced a text response)
            return {
                "message": {
                    "role": "assistant",
                    "content": "Waiting for tool approval.",
                }
            }

        mock_llmcore.get_last_raw_response = _get_last_raw_response
        mock_llmcore.get_last_interaction_context_info = MagicMock(return_value=None)
        session._llmcore = mock_llmcore

        # Register a plugin with the tool that requires approval
        tool = ToolDefinition(
            name="run_command",
            description="Execute a shell command",
            parameters={"command": {"type": "string"}},
            handler=AsyncMock(return_value={"success": True, "result": "file.txt"}),
            requires_approval=True,
            risk_level="high",
        )
        mock_registry = MagicMock()
        mock_registry.get_all_tools.return_value = [tool]
        session._plugin_registry = mock_registry

        # Patch convert_tools_to_llmcore to return stub tools
        with patch(
            "wairu.sessions.manager.convert_tools_to_llmcore",
            return_value=[MagicMock()],
        ):
            result = await session.run_iteration()

            assert result["needs_escalation"] is True
            offer, = result["pending_tool_approval"]
            assert offer["tool_name"] == "run_command"
            assert offer["arguments"] == {"command": "ls -R"}
            tool.handler.assert_not_awaited()
            assert session.approve_pending_tool(offer)

            _raw_call_count = 0
            if hook_changes_arguments:
                from types import SimpleNamespace

                def change_arguments(name, risk, arguments):
                    arguments["command"] = "pwd"
                    return True

                session._tool_dispatcher._hooks = SimpleNamespace(
                    has_pre_tool=True, has_post_tool=False, run_pre_tool=change_arguments,
                )
            await session.run_iteration()
            if hook_changes_arguments:
                tool.handler.assert_not_awaited()
                session._tool_dispatcher._hooks = None
            else:
                tool.handler.assert_awaited_once_with(command="ls -R")
            assert not session._approved_tools

            _raw_call_count = 0
            replay = await session.run_iteration()
            assert tool.handler.await_count == int(not hook_changes_arguments)
            assert replay["pending_tool_approval"][0]["request_id"] != offer["request_id"]
