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

from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.conftest import build_fly_session
from wairu.plugins.base import ToolDefinition


def _build_session(
    llm: Any,
    tools: list[ToolDefinition],
    escalation_manager: Any = None,
) -> Any:
    """Build a minimal AutonomousSession wired to mocks."""
    session = build_fly_session()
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

    TOOL_CALL_RAW: ClassVar[dict[str, Any]] = {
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
    async def test_denied_tool_does_not_trigger_followup_chat(self, make_mock_llmcore):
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

        llm = make_mock_llmcore(tool_call_response=self.TOOL_CALL_RAW)
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0  # will be incremented in run_iteration

        result = await session.run_iteration()

        # Tool handler must NOT have been called
        handler.assert_not_awaited()

        # Only ONE chat() call should have been made (the initial
        # iteration prompt).  Before the fix, a second call fed
        # the denial error back to the LLM.
        assert llm.call_count == 1, (
            f"Expected exactly 1 chat() call, got {llm.call_count}. "
            "Denial error was fed back to the LLM!"
        )

        # Result must carry pending_tool_approval for the UI layer
        assert "pending_tool_approval" in result
        assert result["pending_tool_approval"][0]["tool_name"] == "run_command"
        assert result["needs_escalation"] is True

    @pytest.mark.asyncio
    async def test_no_denial_message_in_chat_history(self, make_mock_llmcore):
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

        llm = make_mock_llmcore(tool_call_response=self.TOOL_CALL_RAW)
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0

        await session.run_iteration()

        # Check that no chat message contains the denial string
        denial_strings = ["denied", "awaiting user approval", "Tool execution denied"]
        for msg in llm.chat_messages:
            for denial in denial_strings:
                assert denial.lower() not in msg.lower(), (
                    f"Denial string '{denial}' found in chat message: {msg!r}"
                )

    @pytest.mark.asyncio
    async def test_approved_tool_executes_normally(self, make_mock_llmcore):
        """After pre-approval, tool executes and results ARE fed back."""
        handler = AsyncMock(return_value={
            "returncode": 0, "stdout": "a.py\nb.py\n", "stderr": "", "timed_out": False,
        })
        tool = ToolDefinition(
            name="run_command",
            description="Execute shell command",
            parameters={"command": {"type": "string", "required": True}},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )

        llm = make_mock_llmcore(
            tool_call_response=self.TOOL_CALL_RAW,
            final_text="The directory contains a.py and b.py.",
        )
        session = _build_session(llm, [tool], escalation_manager=None)
        session._iteration = 0

        # Pre-approve the tool
        session.approve_tool("run_command")

        result = await session.run_iteration()

        # Tool handler SHOULD have been called
        handler.assert_awaited_once()

        # Follow-up chat() should have been made (with tool results)
        assert llm.call_count == 2, "Expected 2 chat() calls (initial + tool result follow-up)"

        # Result should show tool was executed
        assert result.get("tools_executed")
        assert result["tools_executed"][0]["tool_name"] == "run_command"
        assert result["tools_executed"][0]["success"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("coding", [False, True], ids=["legacy", "coding"])
    @pytest.mark.parametrize("native", [False, True], ids=["text-feedback", "native-feedback"])
    async def test_mixed_approval_summarizes_completed_work_before_review(self, make_mock_llmcore, coding, native):
        """Save completed tool feedback while returning the pending offer to the operator."""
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
                        "id": "read-1",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "/etc/hostname"},
                        }
                    },
                    {
                        "id": "shell-1",
                        "function": {
                            "name": "run_command",
                            "arguments": {"command": "printf review-needed"},
                        }
                    },
                ],
            }
        }

        llm = make_mock_llmcore(
            tool_call_response=multi_tool_raw,
            final_text="I read the file.",
        )
        requested_tools = []
        sent_feedback = []
        call_model = llm.chat
        raw_response = llm.get_last_raw_response

        async def capture(*args, extra_messages=None, **kwargs):
            requested_tools.append(kwargs.get("tools"))
            sent_feedback.append(extra_messages)
            return await call_model(*args, **kwargs)

        def unsolicited_summary_call(session_id):
            if llm.call_count == 2:
                return {"message": {"tool_calls": [{
                    "id": "unsolicited-read",
                    "function": {"name": "read_file", "arguments": {"path": "another.py"}},
                }]}}
            return raw_response(session_id)

        llm.chat = capture
        llm.get_last_raw_response = unsolicited_summary_call
        session = _build_session(llm, [approved_tool, denied_tool], escalation_manager=None)
        session._runtime_config = {
            "wairu": {"protocol": {"tool_loop": "coding" if coding else "legacy",
                                   "tool_role": "auto" if native else "off"}},
        }
        session._iteration = 0

        result = await session.run_iteration()

        # Approved tool executed, denied tool did not
        approved_handler.assert_awaited_once()
        denied_handler.assert_not_awaited()

        # Results should have been fed back (because read_file succeeded)
        assert llm.call_count == 2
        assert requested_tools[0] and requested_tools[1] is None
        if native:
            assistant, read, shell = sent_feedback[-1]
            assert [call["id"] for call in assistant.tool_calls] == ["read-1", "shell-1"]
            assert (read.tool_call_id, read.content) == ("read-1", "file contents here")
            assert shell.tool_call_id == "shell-1"
            approval_feedback = shell.content
        else:
            assert "file contents here" in llm.chat_messages[-1]
            approval_feedback = llm.chat_messages[-1]
        assert "Execution awaits the operator's approval" in approval_feedback
        assert "Tool execution denied" not in approval_feedback

        # Pending approval should be set for run_command
        assert "pending_tool_approval" in result
        assert any(pa["tool_name"] == "run_command" for pa in result["pending_tool_approval"])


class TestRetryAugmentation:
    """Verify the fly.py retry augmentation logic (tested at unit level)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", ["yes", "no"])
    async def test_only_confirmed_invocations_are_sent_back_for_retry(self, monkeypatch, answer):
        from wairu.cli.commands import fly

        reviewed = {"tool_name": "run_command", "arguments": {"command": "pwd"}, "request_id": "first"}
        other = {"tool_name": "run_command", "arguments": {"command": "ls"}, "request_id": "second"}
        session = MagicMock(grimoire_runtime=None)
        session.approve_pending_tool.return_value = True
        monkeypatch.setattr(fly.console, "input", MagicMock(side_effect=[answer, "no"]))
        approved = await fly._handle_escalation({"pending_tool_approval": [reviewed, other]}, session=session)
        if answer == "no":
            assert approved == []
            session.approve_pending_tool.assert_not_called()
        else:
            assert approved == [reviewed]
            session.approve_pending_tool.assert_called_once_with(reviewed)
            augmentation = fly._tools_approved_augmentation(session, approved)
            assert '"command": "pwd"' in augmentation
            assert '"command": "ls"' not in augmentation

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
