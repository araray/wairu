# tests/unit/test_tool_dispatch.py
"""
Unit tests for wairu.sessions.tool_dispatch.

Covers:
- convert_tools_to_llmcore: ToolDefinition → llmcore.models.Tool
- extract_tool_calls: raw provider response → normalised call dicts
- find_tool_handler: name → ToolDefinition lookup
- execute_tool: async handler invocation with error handling
- format_tool_results_as_message: result dict → LLM follow-up string
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock

import pytest

# ---------------------------------------------------------------------------
# Minimal stubs — avoid importing the real wairu/llmcore packages so these
# tests run standalone without the full dependency tree.
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """Stub mirroring wairu.plugins.base.ToolDefinition."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    requires_approval: bool = False
    risk_level: str = "low"


@dataclass
class StubTool:
    """Stub mirroring llmcore.models.Tool for assertion."""

    name: str
    description: str
    parameters: dict[str, Any]


# Patch llmcore.models so the import inside tool_dispatch succeeds.
class _FakeModels:
    Tool = StubTool


sys.modules.setdefault("llmcore", type(sys)("llmcore"))
sys.modules.setdefault("llmcore.models", _FakeModels)

# Now safe to import
from wairu.sessions.tool_dispatch import (  # noqa: E402
    convert_tools_to_llmcore,
    execute_tool,
    extract_tool_calls,
    find_tool_handler,
    format_tool_results_as_message,
)

# =========================================================================
# Fixtures
# =========================================================================


def _make_tool(
    name: str = "test_tool",
    description: str = "A test tool",
    parameters: dict[str, Any] | None = None,
    handler: Callable[..., Any] | None = None,
    requires_approval: bool = False,
    risk_level: str = "low",
) -> ToolDefinition:
    """Helper to build a ToolDefinition with sensible defaults."""
    if parameters is None:
        parameters = {
            "arg1": {"type": "string", "required": True},
            "arg2": {"type": "integer", "default": 10},
        }
    if handler is None:
        handler = AsyncMock(return_value="ok")
    return ToolDefinition(
        name=name,
        description=description,
        parameters=parameters,
        handler=handler,
        requires_approval=requires_approval,
        risk_level=risk_level,
    )


# =========================================================================
# convert_tools_to_llmcore
# =========================================================================


class TestConvertToolsToLLMCore:
    """Tests for convert_tools_to_llmcore()."""

    def test_empty_list_returns_empty(self):
        assert convert_tools_to_llmcore([]) == []

    def test_single_tool_basic_conversion(self):
        td = _make_tool(
            name="run_command",
            description="Execute a shell command",
            parameters={
                "command": {"type": "string", "required": True},
                "timeout": {"type": "integer", "default": 30},
            },
        )
        result = convert_tools_to_llmcore([td])

        assert len(result) == 1
        tool = result[0]
        assert tool.name == "run_command"
        assert tool.description == "Execute a shell command"
        assert tool.parameters["type"] == "object"
        assert "command" in tool.parameters["properties"]
        assert tool.parameters["properties"]["command"]["type"] == "string"
        assert tool.parameters["required"] == ["command"]

    def test_no_required_params(self):
        td = _make_tool(
            parameters={
                "optional_a": {"type": "string", "default": "hello"},
                "optional_b": {"type": "integer", "default": 0},
            },
        )
        result = convert_tools_to_llmcore([td])
        assert "required" not in result[0].parameters

    def test_all_required_params(self):
        td = _make_tool(
            parameters={
                "a": {"type": "string", "required": True},
                "b": {"type": "integer", "required": True},
            },
        )
        result = convert_tools_to_llmcore([td])
        assert sorted(result[0].parameters["required"]) == ["a", "b"]

    def test_parameter_description_preserved(self):
        td = _make_tool(
            parameters={
                "path": {
                    "type": "string",
                    "required": True,
                    "description": "Path to the file",
                },
            },
        )
        result = convert_tools_to_llmcore([td])
        props = result[0].parameters["properties"]
        assert props["path"]["description"] == "Path to the file"

    def test_parameter_default_preserved(self):
        td = _make_tool(
            parameters={
                "timeout": {"type": "integer", "default": 30},
            },
        )
        result = convert_tools_to_llmcore([td])
        props = result[0].parameters["properties"]
        assert props["timeout"]["default"] == 30

    def test_parameter_json_schema_constraints_preserved(self):
        td = _make_tool(
            parameters={
                "path": {
                    "type": "string",
                    "required": True,
                    "pattern": "^/tmp/",
                    "description": "Allowed path",
                },
                "mode": {"type": "string", "enum": ["read", "write"], "default": "read"},
                "timeout": {"type": "integer", "minimum": 1, "maximum": 120},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        )

        result = convert_tools_to_llmcore([td])

        schema = result[0].parameters
        props = schema["properties"]
        assert schema["required"] == ["path"]
        assert props["path"]["pattern"] == "^/tmp/"
        assert "required" not in props["path"]
        assert props["mode"]["enum"] == ["read", "write"]
        assert props["mode"]["default"] == "read"
        assert props["timeout"]["minimum"] == 1
        assert props["timeout"]["maximum"] == 120
        assert props["tags"]["items"] == {"type": "string"}

    def test_full_json_schema_parameters_preserved(self):
        td = _make_tool(
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "command": {
                        "type": "string",
                        "required": True,
                        "pattern": "^[a-z]+",
                    },
                    "timeout": {"type": "integer", "minimum": 1},
                },
                "required": ["timeout"],
            },
        )

        result = convert_tools_to_llmcore([td])

        schema = result[0].parameters
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["timeout", "command"]
        assert schema["properties"]["command"]["pattern"] == "^[a-z]+"
        assert "required" not in schema["properties"]["command"]

    def test_multiple_tools(self):
        tools = [
            _make_tool(name="tool_a"),
            _make_tool(name="tool_b"),
            _make_tool(name="tool_c"),
        ]
        result = convert_tools_to_llmcore(tools)
        assert len(result) == 3
        names = [t.name for t in result]
        assert names == ["tool_a", "tool_b", "tool_c"]

    def test_missing_type_defaults_to_string(self):
        td = _make_tool(parameters={"x": {"required": True}})
        result = convert_tools_to_llmcore([td])
        assert result[0].parameters["properties"]["x"]["type"] == "string"

    def test_empty_parameters(self):
        td = _make_tool(parameters={})
        result = convert_tools_to_llmcore([td])
        assert result[0].parameters["properties"] == {}


# =========================================================================
# extract_tool_calls
# =========================================================================


class TestExtractToolCalls:
    """Tests for extract_tool_calls()."""

    def test_none_response_returns_empty(self):
        assert extract_tool_calls(None) == []

    def test_empty_dict_returns_empty(self):
        assert extract_tool_calls({}) == []

    def test_no_tool_calls_returns_empty(self):
        raw = {"message": {"role": "assistant", "content": "I'll list files."}}
        assert extract_tool_calls(raw) == []

    def test_empty_tool_calls_returns_empty(self):
        raw = {"message": {"role": "assistant", "content": "", "tool_calls": []}}
        assert extract_tool_calls(raw) == []

    def test_ollama_format(self):
        """Ollama returns tool_calls with function.name and function.arguments (dict)."""
        raw = {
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
        calls = extract_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "run_command"
        assert calls[0]["arguments"] == {"command": "ls -la", "timeout": 10}
        assert calls[0]["id"] == "call_0"

    def test_openai_format_with_id_and_json_string_args(self):
        """OpenAI returns tool_calls with id and arguments as JSON string."""
        raw = {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "/etc/hosts"}),
                        },
                    }
                ],
            }
        }
        calls = extract_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0]["id"] == "call_abc123"
        assert calls[0]["name"] == "read_file"
        assert calls[0]["arguments"] == {"path": "/etc/hosts"}

    def test_multiple_tool_calls(self):
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "a", "arguments": {"x": 1}}},
                    {"function": {"name": "b", "arguments": {"y": 2}}},
                ],
            }
        }
        calls = extract_tool_calls(raw)
        assert len(calls) == 2
        assert calls[0]["name"] == "a"
        assert calls[1]["name"] == "b"

    def test_malformed_json_string_arguments(self):
        """When arguments is an unparseable string, wrap in {"raw": ...}."""
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "test",
                            "arguments": "not valid json {{{",
                        }
                    }
                ],
            }
        }
        calls = extract_tool_calls(raw)
        assert calls[0]["arguments"] == {"raw": "not valid json {{{"}

    def test_tool_call_without_name_is_skipped(self):
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "", "arguments": {}}},
                    {"function": {"name": "valid", "arguments": {}}},
                ],
            }
        }
        calls = extract_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "valid"

    def test_non_dict_message_returns_empty(self):
        """Edge case: message is not a dict."""
        raw = {"message": "just a string"}
        assert extract_tool_calls(raw) == []

    def test_openai_choices_wrapper_format(self):
        """OpenAI responses may wrap tool_calls inside choices[0].message."""
        raw = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "run_command",
                                    "arguments": json.dumps({"command": "ls -R"}),
                                },
                            }
                        ]
                    }
                }
            ]
        }
        calls = extract_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "run_command"
        assert calls[0]["arguments"] == {"command": "ls -R"}
        assert calls[0]["id"] == "call_1"

    def test_choices_without_tool_calls_returns_empty(self):
        """Choices format with no tool_calls → empty list."""
        raw = {"choices": [{"message": {"role": "assistant", "content": "Hello."}}]}
        assert extract_tool_calls(raw) == []

    def test_flat_message_preferred_over_choices(self):
        """When both 'message' and 'choices' exist, flat message wins."""
        raw = {
            "message": {"tool_calls": [{"function": {"name": "flat_tool", "arguments": {}}}]},
            "choices": [
                {
                    "message": {
                        "tool_calls": [{"function": {"name": "choices_tool", "arguments": {}}}]
                    }
                }
            ],
        }
        calls = extract_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0]["name"] == "flat_tool"


# =========================================================================
# find_tool_handler
# =========================================================================


class TestFindToolHandler:
    """Tests for find_tool_handler()."""

    def test_finds_matching_tool(self):
        tools = [_make_tool(name="a"), _make_tool(name="b"), _make_tool(name="c")]
        result = find_tool_handler("b", tools)
        assert result is not None
        assert result.name == "b"

    def test_returns_none_for_unknown(self):
        tools = [_make_tool(name="a")]
        assert find_tool_handler("z", tools) is None

    def test_empty_list(self):
        assert find_tool_handler("anything", []) is None

    def test_first_match_wins(self):
        """If duplicates exist, first one is returned."""
        handler_a = AsyncMock()
        handler_b = AsyncMock()
        tools = [
            _make_tool(name="dup", handler=handler_a),
            _make_tool(name="dup", handler=handler_b),
        ]
        result = find_tool_handler("dup", tools)
        assert result is not None
        assert result.handler is handler_a


# =========================================================================
# execute_tool
# =========================================================================


class TestExecuteTool:
    """Tests for execute_tool()."""

    @pytest.mark.asyncio
    async def test_successful_execution(self):
        handler = AsyncMock(return_value={"files": ["a.py", "b.py"]})
        td = _make_tool(handler=handler)
        result = await execute_tool(td, {"arg1": "hello", "arg2": 5})

        assert result["success"] is True
        assert result["result"] == {"files": ["a.py", "b.py"]}
        handler.assert_awaited_once_with(arg1="hello", arg2=5)

    @pytest.mark.asyncio
    async def test_handler_returns_string(self):
        handler = AsyncMock(return_value="command output here")
        td = _make_tool(handler=handler)
        result = await execute_tool(td, {"arg1": "test"})

        assert result["success"] is True
        assert result["result"] == "command output here"

    @pytest.mark.asyncio
    async def test_type_error_on_wrong_arguments(self):
        """LLM provides wrong argument names → TypeError."""

        async def strict_handler(command: str, timeout: int = 30) -> str:  # noqa: ASYNC109
            return f"ran {command}"

        td = _make_tool(handler=strict_handler)
        result = await execute_tool(td, {"wrong_arg": "oops"})

        assert result["success"] is False
        assert "Invalid arguments" in result["error"]

    @pytest.mark.asyncio
    async def test_general_exception(self):
        handler = AsyncMock(side_effect=RuntimeError("disk full"))
        td = _make_tool(handler=handler)
        result = await execute_tool(td, {"arg1": "x"})

        assert result["success"] is False
        assert "disk full" in result["error"]

    @pytest.mark.asyncio
    async def test_empty_arguments(self):
        handler = AsyncMock(return_value="ok")
        td = _make_tool(parameters={}, handler=handler)
        result = await execute_tool(td, {})

        assert result["success"] is True
        handler.assert_awaited_once_with()


# =========================================================================
# format_tool_results_as_message
# =========================================================================


class TestFormatToolResultsAsMessage:
    """Tests for format_tool_results_as_message()."""

    def test_single_success(self):
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": True,
                "result": "total 4\n-rw-r--r-- 1 user user 100 Jan 1 file.txt",
            }
        ]
        msg = format_tool_results_as_message(results)
        assert "=== run_command executed successfully ===" in msg
        assert "file.txt" in msg
        assert "GOAL_COMPLETE" in msg  # continuation prompt

    def test_single_error(self):
        results = [
            {
                "tool_name": "write_file",
                "call_id": "call_1",
                "success": False,
                "result": None,
                "error": "Permission denied",
            }
        ]
        msg = format_tool_results_as_message(results)
        assert "=== write_file FAILED ===" in msg
        assert "Permission denied" in msg

    def test_mixed_results(self):
        results = [
            {"tool_name": "a", "success": True, "result": "ok"},
            {"tool_name": "b", "success": False, "error": "fail"},
        ]
        msg = format_tool_results_as_message(results)
        assert "=== a executed successfully ===" in msg
        assert "=== b FAILED ===" in msg

    def test_dict_result_is_json_serialized(self):
        results = [
            {
                "tool_name": "t",
                "success": True,
                "result": {"key": "value", "num": 42},
            }
        ]
        msg = format_tool_results_as_message(results)
        assert '"key": "value"' in msg

    def test_list_result_is_json_serialized(self):
        results = [
            {
                "tool_name": "t",
                "success": True,
                "result": ["a", "b", "c"],
            }
        ]
        msg = format_tool_results_as_message(results)
        assert '"a"' in msg
        assert '"b"' in msg
        assert '"c"' in msg

    def test_empty_results_still_has_continuation(self):
        msg = format_tool_results_as_message([])
        assert "GOAL_COMPLETE" in msg


# =========================================================================
# =========================================================================
# ToolDispatcher (chat → tool-call → execute → feed-back loop)
# =========================================================================

from wairu.sessions.tool_dispatch import ToolDispatcher, ToolTurnResult  # noqa: E402


def _tool_call_raw(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build an Ollama-style raw response carrying one tool call."""
    return {"message": {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


class FakeLLMCore:
    """Scripted LLMCore double for driving the dispatch loop deterministically.

    ``chat_texts`` are returned by successive ``chat()`` calls; ``raw_seq`` are
    returned by successive ``get_last_raw_response()`` calls (a dict with
    ``tool_calls`` triggers a tool round; ``None`` ends the loop).
    """

    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)
        self.chat_calls: list[dict[str, Any]] = []

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        self.chat_calls.append(
            {"message": message, "system_message": system_message, "tools": tools}
        )
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


class TestToolDispatcher:
    """Behavioural tests for the reusable ToolDispatcher."""

    async def test_no_tool_calls_returns_text(self):
        llm = FakeLLMCore(chat_texts=["hello there"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[])
        result = await d.run_turn("hi", "SYS")
        assert isinstance(result, ToolTurnResult)
        assert result.response_text == "hello there"
        assert result.tools_executed == []
        assert result.pending_approvals == []
        assert len(llm.chat_calls) == 1
        assert llm.chat_calls[0]["system_message"] == "SYS"

    async def test_single_tool_executed_and_fed_back(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool(name="list_dir", handler=handler)
        llm = FakeLLMCore(
            chat_texts=["(calling tool)", "final answer"],
            raw_seq=[_tool_call_raw("list_dir", {"path": "."}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        result = await d.run_turn("list files", "SYS")
        handler.assert_awaited_once_with(path=".")
        assert result.response_text == "final answer"
        assert len(result.tools_executed) == 1
        assert result.tools_executed[0]["tool_name"] == "list_dir"
        assert result.tools_executed[0]["success"] is True
        # first chat carries the tools; feed-back chat does not
        assert llm.chat_calls[0]["tools"] is not None
        assert llm.chat_calls[1]["tools"] is None

    async def test_approval_granted_executes(self):
        handler = AsyncMock(return_value="done")
        tool = _make_tool(name="run_command", handler=handler,
                          requires_approval=True, risk_level="high")
        approve = AsyncMock(return_value=True)
        llm = FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve)
        result = await d.run_turn("run ls", "SYS")
        approve.assert_awaited_once()
        handler.assert_awaited_once_with(command="ls")
        assert len(result.tools_executed) == 1
        assert result.pending_approvals == []

    async def test_approval_denied_defer_skips_feedback(self):
        handler = AsyncMock(return_value="done")
        tool = _make_tool(name="run_command", handler=handler,
                          requires_approval=True, risk_level="high")
        approve = AsyncMock(return_value=False)
        llm = FakeLLMCore(
            chat_texts=["awaiting approval"],
            raw_seq=[_tool_call_raw("run_command", {"command": "rm -rf /"})],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve,
                           defer_pending_approvals=True)
        result = await d.run_turn("nuke", "SYS")
        handler.assert_not_awaited()
        assert len(result.pending_approvals) == 1
        assert result.pending_approvals[0]["tool_name"] == "run_command"
        assert result.tools_executed == []
        # deferred: no feed-back chat, only the initial chat happened
        assert len(llm.chat_calls) == 1

    async def test_approval_denied_no_defer_feeds_back(self):
        tool = _make_tool(name="run_command", handler=AsyncMock(),
                          requires_approval=True, risk_level="high")
        approve = AsyncMock(return_value=False)
        llm = FakeLLMCore(
            chat_texts=["", "understood, denied"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve,
                           defer_pending_approvals=False)
        result = await d.run_turn("run ls", "SYS")
        assert len(result.pending_approvals) == 1
        # REPL semantics: denial IS fed back, so a second chat happened
        assert len(llm.chat_calls) == 2
        assert result.response_text == "understood, denied"

    async def test_unknown_tool_does_not_crash(self):
        llm = FakeLLMCore(
            chat_texts=["", "recovered"],
            raw_seq=[_tool_call_raw("nonexistent", {}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[_make_tool(name="known")])
        result = await d.run_turn("do it", "SYS")
        assert result.tools_executed == []
        assert result.response_text == "recovered"

    async def test_system_message_sent_only_once(self):
        tool = _make_tool(name="list_dir", handler=AsyncMock(return_value="x"))
        llm = FakeLLMCore(
            chat_texts=["", "a", "b"],
            raw_seq=[_tool_call_raw("list_dir", {"p": 1}), None, None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        await d.run_turn("turn one", "SYS")   # initial + feed-back chats
        await d.run_turn("turn two", "SYS")   # another turn, same dispatcher
        systems = [c["system_message"] for c in llm.chat_calls]
        assert systems[0] == "SYS"
        assert all(s is None for s in systems[1:])


# =========================================================================
# ToolDispatcher retry/backoff (R-1)
# =========================================================================

from wairu.sessions.resilience import RetryPolicy  # noqa: E402

# No real backoff sleeps in tests (delays collapse to 0.0).
_FAST_RETRY = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0)


class FlakyLLMCore(FakeLLMCore):
    """FakeLLMCore whose chat() raises scripted exceptions before succeeding."""

    def __init__(self, chat_texts, raw_seq, *, failures: list[Exception]):
        super().__init__(chat_texts, raw_seq)
        self._failures = list(failures)
        self.attempts = 0

    async def chat(self, *args, **kwargs):
        self.attempts += 1
        if self._failures:
            raise self._failures.pop(0)
        return await super().chat(*args, **kwargs)


class TestToolDispatcherRetry:
    """R-1: transient chat/tool failures are retried; fatal ones are not."""

    async def test_transient_chat_failures_retried_until_turn_completes(self):
        """chat() failing twice with a transient error → turn completes on attempt 3."""
        llm = FlakyLLMCore(
            chat_texts=["hello after retries"],
            raw_seq=[None],
            failures=[ConnectionError("blip 1"), asyncio.TimeoutError()],
        )
        d = ToolDispatcher(llm, "sid", tools=[], retry_policy=_FAST_RETRY)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "hello after retries"
        assert llm.attempts == 3
        # The system message survived the retries (P5 flag set only on success).
        assert llm.chat_calls[0]["system_message"] == "SYS"

    async def test_fatal_chat_error_propagates_without_retry(self):
        llm = FlakyLLMCore(
            chat_texts=[],
            raw_seq=[],
            failures=[ValueError("bad request"), ValueError("never seen")],
        )
        d = ToolDispatcher(llm, "sid", tools=[], retry_policy=_FAST_RETRY)
        with pytest.raises(ValueError, match="bad request"):
            await d.run_turn("hi", "SYS")
        assert llm.attempts == 1

    async def test_chat_max_attempts_exhausted_reraises(self):
        llm = FlakyLLMCore(
            chat_texts=["unreachable"],
            raw_seq=[None],
            failures=[ConnectionError(f"blip {i}") for i in range(10)],
        )
        d = ToolDispatcher(llm, "sid", tools=[], retry_policy=_FAST_RETRY)
        with pytest.raises(ConnectionError):
            await d.run_turn("hi", "SYS")
        assert llm.attempts == _FAST_RETRY.max_attempts

    async def test_transient_tool_exception_retried(self):
        """A tool RAISING a transient error is retried and then succeeds."""
        handler = AsyncMock(side_effect=[ConnectionError("net blip"), "listed"])
        tool = _make_tool(name="list_dir", handler=handler)
        llm = FakeLLMCore(
            chat_texts=["", "final answer"],
            raw_seq=[_tool_call_raw("list_dir", {"path": "."}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("list files", "SYS")
        assert handler.await_count == 2
        assert result.tools_executed[0]["success"] is True
        assert result.tools_executed[0]["result"] == "listed"

    async def test_fatal_tool_exception_not_retried(self):
        """Non-transient tool errors keep the existing error-dict semantics."""
        handler = AsyncMock(side_effect=RuntimeError("disk full"))
        tool = _make_tool(name="write_file", handler=handler)
        llm = FakeLLMCore(
            chat_texts=["", "recovered"],
            raw_seq=[_tool_call_raw("write_file", {"path": "/tmp/x"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("write it", "SYS")
        assert handler.await_count == 1
        assert result.tools_executed[0]["success"] is False
        assert "disk full" in result.tools_executed[0]["error"]

    async def test_tool_returning_error_dict_is_not_retried(self):
        """A tool RETURNING an {"error": ...} payload is a success — no retry."""
        handler = AsyncMock(return_value={"error": "not found"})
        tool = _make_tool(name="lookup", handler=handler)
        llm = FakeLLMCore(
            chat_texts=["", "handled"],
            raw_seq=[_tool_call_raw("lookup", {"key": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("look up x", "SYS")
        assert handler.await_count == 1
        assert result.tools_executed[0]["success"] is True
        assert result.tools_executed[0]["result"] == {"error": "not found"}


# =========================================================================
# Entry point
# =========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
