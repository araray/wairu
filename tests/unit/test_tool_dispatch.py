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
import threading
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
    idempotent: bool = False


@dataclass
class StubTool:
    """Stub mirroring llmcore.models.Tool for assertion."""

    name: str
    description: str
    parameters: dict[str, Any]


# Patch llmcore.models so the import inside tool_dispatch succeeds.
class _FakeModels:
    Tool = StubTool


@pytest.fixture(autouse=True)
def standalone_llmcore(monkeypatch):
    """Keep the protocol stub local to this module's tests."""
    if "llmcore" not in sys.modules:
        monkeypatch.setitem(sys.modules, "llmcore", type(sys)("llmcore"))
    if "llmcore.models" not in sys.modules:
        monkeypatch.setitem(sys.modules, "llmcore.models", _FakeModels)


# Now safe to import
from wairu.sessions.tool_dispatch import (  # noqa: E402
    convert_tools_to_llmcore,
    default_tool_results_continuation,
    execute_tool,
    extract_tool_calls,
    find_tool_handler,
    format_tool_results_as_message,
)

def test_historical_runtime_keeps_the_canonical_receipt_digest():
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.tool_dispatch import (
        CAT_ADVICE_VERSION,
        SOURCE_READ_ADVICE_VERSION,
        _match_coding_runtime,
    )

    runtime = {
        "native_feedback": False,
        "native_read_advice": SOURCE_READ_ADVICE_VERSION,
        "literal_edit_feedback": 1,
        "verifier_preflight": 1,
        "retain_tool_requests": True,
        "system": 'Check the "café" example.\nUse native reads.',
        "tools": [("read_file", {"type": "object", "properties": {"path": {"type": "string"}}}, "low", False)],
    }
    historical = {key: value for key, value in runtime.items() if key not in {"literal_edit_feedback", "verifier_preflight"}}
    historical.update(native_read_advice=CAT_ADVICE_VERSION, paired_flat_feedback=1)
    sealed = contract_digest(historical)
    assert _match_coding_runtime(runtime, sealed, budgeted=True) == (historical, sealed)

    earlier = contract_digest({key: value for key, value in historical.items() if key != "retain_tool_requests"})
    assert _match_coding_runtime(runtime, earlier, budgeted=False) == (historical, sealed)
    assert _match_coding_runtime(runtime, earlier, budgeted=True) is None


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
    idempotent: bool = False,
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
        idempotent=idempotent,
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
        # No provider id → a generated one (never empty).
        assert calls[0]["id"].startswith("call_")

    def test_generated_ids_unique_across_rounds(self):
        """Providers without ids (Ollama) must never produce colliding ids.

        On the R-2 native tool-role path the ids are persisted as
        tool_call_id pairs; llmcore's sanitize_tool_message_pairs drops any
        tool result whose id was already fulfilled earlier in the session,
        so a stable fallback like "call_0" would silently starve the model
        of every tool result after the first round.
        """
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "a", "arguments": {}}},
                    {"function": {"name": "b", "arguments": {}}},
                ],
            }
        }
        round1 = extract_tool_calls(raw)
        round2 = extract_tool_calls(raw)
        ids = [c["id"] for c in round1] + [c["id"] for c in round2]
        assert len(set(ids)) == 4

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

        called = False

        async def strict_handler(command: str, timeout: int = 30) -> str:  # noqa: ASYNC109
            nonlocal called
            called = True
            return f"ran {command}"

        td = _make_tool(handler=strict_handler)
        result = await execute_tool(td, {"wrong_arg": "oops"})

        assert result["success"] is False
        assert result["error_code"] == "invalid_args"
        assert "Missing required fields: command." in result["error"]
        assert "Accepted fields: command, timeout." in result["error"]
        assert "wrong_arg" not in result["error"] and "oops" not in result["error"]
        assert not called

    @pytest.mark.asyncio
    async def test_general_exception(self):
        handler = AsyncMock(side_effect=RuntimeError("disk full"))
        td = _make_tool(handler=handler)
        result = await execute_tool(td, {"arg1": "x"})

        assert result["success"] is False
        assert result["error_code"] == "execution_failed"
        assert "disk full" not in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("failure", "code"), [(TypeError("inner error"), "execution_failed"), (TimeoutError(), "timeout")])
    async def test_handler_exception_is_classified_after_invocation(self, failure, code):
        attempts = []

        async def handler(path):
            attempts.append(path)
            raise failure

        result = await execute_tool(_make_tool(handler=handler), {"path": "fixture"})
        assert result["success"] is False and result["error_code"] == code
        assert attempts == ["fixture"]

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
        msg = format_tool_results_as_message(
            results, continuation=default_tool_results_continuation()
        )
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

    def test_empty_results_with_threaded_continuation(self):
        msg = format_tool_results_as_message(
            [], continuation=default_tool_results_continuation()
        )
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

    @pytest.mark.parametrize("change", [
        {"permissions": ["network"]},
        {"execution_target": "remote"},
        {"requires_approval": False},
        {"risk_level": "high"},
        {"parameters": {"mode": {"type": "string"}}},
    ])
    async def test_recorded_approval_blocks_a_changed_native_policy(self, change, tmp_path):
        from types import SimpleNamespace

        from wairu.sessions.coding_receipts import UnsettledTurn
        from wairu.sessions.tool_outcomes import TOOL_POLICY_BINDING_POLICY

        handler = AsyncMock()
        tool = _make_tool(handler=handler, requires_approval=True)

        async def approve(definition, arguments):
            assert definition is tool and arguments == {}
            for name, value in change.items():
                setattr(definition, name, value)
            return True

        receipts = SimpleNamespace(
            opened={"host_tool_validation": TOOL_POLICY_BINDING_POLICY},
            workspace=str(tmp_path),
            approval=AsyncMock(),
            interactive=False,
            step_scoped=False,
            budget_id=None,
        )
        dispatcher = ToolDispatcher(None, "fixture", tools=[tool], approval_callback=approve)
        with pytest.raises(UnsettledTurn) as failure:
            await dispatcher._execute_tool_round(
                [{"name": tool.name, "id": "approved-call", "arguments": {}}],
                [(tool, None)],
                receipts=receipts,
                tools_executed=[],
                pending_approvals=[],
            )
        assert failure.value.state == "contract_changed"
        handler.assert_not_awaited()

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

    @pytest.mark.parametrize("forbidden", [False, True])
    async def test_coding_validates_boolean_json_subschemas_before_any_effect(self, forbidden):
        reader = AsyncMock(return_value="file evidence")
        approve = AsyncMock(return_value=True)
        inspect = AsyncMock(return_value="model evidence")
        schema = {
            "type": "object",
            "properties": {"value": True, "forbidden": False},
            "required": ["value"],
            "additionalProperties": False,
        }
        arguments = {"value": "text"} if forbidden else {"value": {"items": [7, None]}}
        proposed = {**arguments, "forbidden": "must be rejected"} if forbidden else arguments
        first = _tool_call_raw("read_evidence", {})["message"]["tool_calls"][0]
        second = _tool_call_raw("inspect_value", proposed)["message"]["tool_calls"][0]
        llm = FakeLLMCore(
            chat_texts=["", "The argument schema rejected the request." if forbidden else "Verified."],
            raw_seq=[{"message": {"tool_calls": [first, second]}}, None],
        )
        dispatcher = ToolDispatcher(
            llm, "sid", coding_loop=True, approval_callback=approve,
            tools=[
                _make_tool(name="read_evidence", handler=reader, parameters={}),
                _make_tool(name="inspect_value", handler=inspect, parameters=schema, requires_approval=True),
            ],
        )

        result = await dispatcher.run_turn("Inspect the evidence", "SYS")
        advertised = {tool.name: tool.parameters for tool in llm.chat_calls[0]["tools"]}
        assert advertised["inspect_value"] == schema
        if forbidden:
            assert result.response_text == "The argument schema rejected the request."
            correction = llm.chat_calls[1]
            assert "Tool round rejected: call 2" in correction["message"]
            assert "must be rejected" not in correction["message"]
            assert correction["tools"] == llm.chat_calls[0]["tools"]
            assert not result.tools_executed
            approve.assert_not_awaited()
            reader.assert_not_awaited()
            inspect.assert_not_awaited()
        else:
            assert result.response_text == "Verified."
            reader.assert_awaited_once_with()
            approve.assert_awaited_once()
            inspect.assert_awaited_once_with(**arguments)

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

    async def test_system_message_sent_property_tracks_p5_state(self):
        """Callers (F6 recall) read this to reroute per-turn prompt content."""
        llm = FakeLLMCore(chat_texts=["a"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[])
        assert d.system_message_sent is False
        await d.run_turn("turn one", "SYS")
        assert d.system_message_sent is True
        d.attach_session("other")  # /resume sends the prompt again
        assert d.system_message_sent is False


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

    async def test_transient_idempotent_tool_exception_retried(self):
        """An IDEMPOTENT tool RAISING a transient error is retried, then succeeds."""
        handler = AsyncMock(side_effect=[ConnectionError("net blip"), "listed"])
        tool = _make_tool(name="list_dir", handler=handler, idempotent=True)
        llm = FakeLLMCore(
            chat_texts=["", "final answer"],
            raw_seq=[_tool_call_raw("list_dir", {"path": "."}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("list files", "SYS")
        assert handler.await_count == 2
        assert result.tools_executed[0]["success"] is True
        assert result.tools_executed[0]["result"] == "listed"

    async def test_non_idempotent_tool_never_retried(self):
        """Side-effecting (default) tools run exactly once even on transient errors.

        A POST whose response timed out may already have been applied
        server-side; silently re-executing would duplicate the side effect.
        """
        handler = AsyncMock(side_effect=ConnectionError("timed out after side effect"))
        tool = _make_tool(name="create_post", handler=handler)  # idempotent=False
        llm = FakeLLMCore(
            chat_texts=["", "recovered"],
            raw_seq=[_tool_call_raw("create_post", {"title": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("post it", "SYS")
        assert handler.await_count == 1
        assert result.tools_executed[0]["success"] is False
        assert result.tools_executed[0]["error_code"] == "execution_failed"
        assert "timed out after side effect" not in result.tools_executed[0]["error"]

    async def test_approved_non_idempotent_tool_executes_once_per_approval(self):
        """One HITL approval authorizes exactly one handler execution."""
        handler = AsyncMock(side_effect=asyncio.TimeoutError())
        tool = _make_tool(
            name="create_post", handler=handler, requires_approval=True, risk_level="high"
        )
        approve = AsyncMock(return_value=True)
        llm = FakeLLMCore(
            chat_texts=["", "noted"],
            raw_seq=[_tool_call_raw("create_post", {"title": "x"}), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool], approval_callback=approve, retry_policy=_FAST_RETRY
        )
        result = await d.run_turn("post it", "SYS")
        approve.assert_awaited_once()
        assert handler.await_count == 1
        assert result.tools_executed[0]["success"] is False

    async def test_execute_tool_without_policy_does_not_retry(self):
        """execute_tool's default is a single attempt — retries are opt-in."""
        handler = AsyncMock(side_effect=ConnectionError("blip"))
        tool = _make_tool(name="t", handler=handler)
        result = await execute_tool(tool, {})
        assert handler.await_count == 1
        assert result["success"] is False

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
        assert result.tools_executed[0]["error_code"] == "execution_failed"
        assert "disk full" not in result.tools_executed[0]["error"]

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
# ToolSource support — the unified tool bus (PR-1)
# =========================================================================

import logging  # noqa: E402

from wairu.plugins.sources import RegistryToolSource, ToolSource  # noqa: E402
from wairu.sessions.tool_dispatch import execute_source_tool  # noqa: E402


class FakeToolSource:
    """Minimal ToolSource double: lists definitions, executes by name."""

    name = "fake-source"

    def __init__(self, tools: list[ToolDefinition]):
        self._tools = list(tools)
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return list(self._tools)

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.executed.append((tool_name, dict(arguments)))
        for td in self._tools:
            if td.name == tool_name:
                return await td.handler(**arguments)
        raise LookupError(f"Tool {tool_name!r} not found")


class TestToolSourceProtocol:
    """The ToolSource protocol is structural (duck-typed)."""

    def test_fake_source_satisfies_protocol(self):
        src = FakeToolSource([_make_tool()])
        assert isinstance(src, ToolSource)

    def test_registry_source_satisfies_protocol(self):
        class _FakeRegistry:
            def get_all_tools(self):
                return []

        assert isinstance(RegistryToolSource(_FakeRegistry()), ToolSource)


class TestRegistryToolSource:
    """RegistryToolSource adapts PluginRegistry.get_all_tools() unchanged."""

    def _registry(self, tools: list[ToolDefinition]) -> Any:
        class _FakeRegistry:
            def get_all_tools(self_inner):
                return list(tools)

        return _FakeRegistry()

    def test_get_tool_definitions_delegates_to_registry(self):
        tool = _make_tool(name="reg_tool")
        src = RegistryToolSource(self._registry([tool]))
        assert src.get_tool_definitions() == [tool]

    async def test_execute_awaits_matching_handler(self):
        handler = AsyncMock(return_value="reg result")
        tool = _make_tool(name="reg_tool", handler=handler)
        src = RegistryToolSource(self._registry([tool]))
        result = await src.execute("reg_tool", {"arg1": "v"})
        assert result == "reg result"
        handler.assert_awaited_once_with(arg1="v")

    async def test_execute_unknown_tool_raises_lookup_error(self):
        src = RegistryToolSource(self._registry([]))
        with pytest.raises(LookupError, match="nope"):
            await src.execute("nope", {})


class TestExecuteSourceTool:
    """execute_source_tool mirrors execute_tool's result-dict contract."""

    async def test_success_result_dict(self):
        src = FakeToolSource([_make_tool(name="t", handler=AsyncMock(return_value="out"))])
        result = await execute_source_tool(src, "t", {"arg1": "v"})
        assert result == {"success": True, "result": "out"}

    async def test_handler_exception_becomes_error_dict(self):
        src = FakeToolSource(
            [_make_tool(name="t", handler=AsyncMock(side_effect=RuntimeError("boom")))]
        )
        result = await execute_source_tool(src, "t", {}, retry_policy=_FAST_RETRY)
        assert result["success"] is False
        assert result["error"] == "Tool t failed while executing."
        assert result["error_code"] == "execution_failed"

    async def test_unknown_tool_becomes_error_dict(self):
        src = FakeToolSource([])
        result = await execute_source_tool(src, "ghost", {}, retry_policy=_FAST_RETRY)
        assert result["success"] is False
        assert "ghost" in result["error"]

    async def test_transient_source_failure_retried(self):
        handler = AsyncMock(side_effect=[ConnectionError("blip"), "recovered"])
        src = FakeToolSource([_make_tool(name="t", handler=handler)])
        result = await execute_source_tool(src, "t", {}, retry_policy=_FAST_RETRY)
        assert result == {"success": True, "result": "recovered"}
        assert handler.await_count == 2


class TestToolDispatcherSources:
    """ToolDispatcher aggregates ToolSources with the direct tool list."""

    async def test_source_tools_are_advertised_to_llm(self):
        src = FakeToolSource([_make_tool(name="src_tool")])
        llm = FakeLLMCore(chat_texts=["hi"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", sources=[src])
        await d.run_turn("hello", "SYS")
        sent = llm.chat_calls[0]["tools"]
        assert sent is not None
        assert [t.name for t in sent] == ["src_tool"]

    async def test_direct_and_source_tools_are_merged(self):
        src = FakeToolSource([_make_tool(name="from_source")])
        llm = FakeLLMCore(chat_texts=["hi"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[_make_tool(name="direct")], sources=[src])
        await d.run_turn("hello", "SYS")
        assert [t.name for t in llm.chat_calls[0]["tools"]] == ["direct", "from_source"]

    async def test_aggregation_runs_off_the_event_loop(self):
        """run_turn lists source tools off the loop thread.

        A source's first ``get_tool_definitions()`` may perform a blocking
        lazy connect (e.g. an MCP spawn + handshake, up to its connect
        timeout); running it on the loop would freeze the REPL and every
        concurrent task for the whole connect.
        """
        listing_threads: list[int] = []

        class RecordingSource(FakeToolSource):
            def get_tool_definitions(self) -> list[ToolDefinition]:
                listing_threads.append(threading.get_ident())
                return super().get_tool_definitions()

        src = RecordingSource([_make_tool(name="src_tool")])
        llm = FakeLLMCore(chat_texts=["hi"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", sources=[src])
        await d.run_turn("hello", "SYS")
        assert listing_threads
        assert threading.get_ident() not in listing_threads

    async def test_source_tool_executed_via_source(self):
        handler = AsyncMock(return_value={"stdout": "from bus"})
        src = FakeToolSource([_make_tool(name="bus_tool", handler=handler)])
        llm = FakeLLMCore(
            chat_texts=["", "final"],
            raw_seq=[_tool_call_raw("bus_tool", {"arg1": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", sources=[src])
        result = await d.run_turn("go", "SYS")
        # Execution went through source.execute, and the handler ran.
        assert src.executed == [("bus_tool", {"arg1": "x"})]
        handler.assert_awaited_once_with(arg1="x")
        assert result.tools_executed[0]["tool_name"] == "bus_tool"
        assert result.tools_executed[0]["success"] is True
        assert result.response_text == "final"

    async def test_approval_gated_source_tool_fires_callback_then_executes(self):
        """A source tool with requires_approval: listed, approved, executed."""
        handler = AsyncMock(return_value="sensitive done")
        gated = _make_tool(
            name="gated_tool", handler=handler, requires_approval=True, risk_level="high"
        )
        src = FakeToolSource([gated])
        approve = AsyncMock(return_value=True)
        llm = FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("gated_tool", {"arg1": "v"}), None],
        )
        d = ToolDispatcher(llm, "sid", sources=[src], approval_callback=approve)
        # Listed: the gated tool is advertised to the LLM.
        result = await d.run_turn("do the thing", "SYS")
        assert [t.name for t in llm.chat_calls[0]["tools"]] == ["gated_tool"]
        # Approval callback fired with the source's ToolDefinition.
        approve.assert_awaited_once()
        assert approve.await_args.args[0] is gated
        assert approve.await_args.args[1] == {"arg1": "v"}
        # Executed through the source after approval.
        assert src.executed == [("gated_tool", {"arg1": "v"})]
        handler.assert_awaited_once_with(arg1="v")
        assert result.tools_executed[0]["success"] is True
        assert result.pending_approvals == []

    async def test_approval_denied_source_tool_pends_without_executing(self):
        handler = AsyncMock()
        gated = _make_tool(
            name="gated_tool", handler=handler, requires_approval=True, risk_level="high"
        )
        src = FakeToolSource([gated])
        approve = AsyncMock(return_value=False)
        llm = FakeLLMCore(
            chat_texts=["awaiting"],
            raw_seq=[_tool_call_raw("gated_tool", {"arg1": "v"})],
        )
        d = ToolDispatcher(
            llm, "sid", sources=[src], approval_callback=approve, defer_pending_approvals=True
        )
        result = await d.run_turn("do the thing", "SYS")
        approve.assert_awaited_once()
        handler.assert_not_awaited()
        assert src.executed == []
        assert result.tools_executed == []
        assert len(result.pending_approvals) == 1
        assert result.pending_approvals[0]["tool_name"] == "gated_tool"
        assert result.pending_approvals[0]["risk_level"] == "high"

    async def test_name_collision_first_wins_and_warns_once(self, caplog):
        """Direct tool shadows a source tool of the same name; one warning."""
        direct_handler = AsyncMock(return_value="direct wins")
        source_handler = AsyncMock(return_value="source loses")
        src = FakeToolSource([_make_tool(name="dup", handler=source_handler)])
        llm = FakeLLMCore(
            chat_texts=["", "a", "", "b"],
            raw_seq=[
                _tool_call_raw("dup", {"arg1": "1"}),
                None,
                _tool_call_raw("dup", {"arg1": "2"}),
                None,
            ],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[_make_tool(name="dup", handler=direct_handler)], sources=[src]
        )
        with caplog.at_level(logging.WARNING, logger="wairu.sessions.tool_dispatch"):
            r1 = await d.run_turn("turn one", "SYS")
            r2 = await d.run_turn("turn two", "SYS")
        # First definition (direct list) wins; the source never executes.
        assert direct_handler.await_count == 2
        source_handler.assert_not_awaited()
        assert src.executed == []
        assert r1.tools_executed[0]["result"] == "direct wins"
        assert r2.tools_executed[0]["result"] == "direct wins"
        # The shadowed tool is advertised only once.
        assert [t.name for t in llm.chat_calls[0]["tools"]] == ["dup"]
        # Exactly one collision warning across both turns.
        collisions = [rec for rec in caplog.records if "collision" in rec.getMessage()]
        assert len(collisions) == 1

    async def test_collision_between_two_sources_first_source_wins(self):
        first_handler = AsyncMock(return_value="first")
        second_handler = AsyncMock(return_value="second")
        src_a = FakeToolSource([_make_tool(name="dup", handler=first_handler)])
        src_b = FakeToolSource([_make_tool(name="dup", handler=second_handler)])
        llm = FakeLLMCore(
            chat_texts=["", "done"],
            raw_seq=[_tool_call_raw("dup", {"arg1": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", sources=[src_a, src_b])
        result = await d.run_turn("go", "SYS")
        assert result.tools_executed[0]["result"] == "first"
        assert src_a.executed == [("dup", {"arg1": "x"})]
        assert src_b.executed == []

    async def test_failing_source_listing_is_skipped(self):
        class BrokenSource:
            name = "broken"

            def get_tool_definitions(self):
                raise RuntimeError("cannot list")

            async def execute(self, tool_name, arguments):  # pragma: no cover
                raise AssertionError("never called")

        good = FakeToolSource([_make_tool(name="good_tool")])
        llm = FakeLLMCore(chat_texts=["hi"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", sources=[BrokenSource(), good])
        await d.run_turn("hello", "SYS")
        assert [t.name for t in llm.chat_calls[0]["tools"]] == ["good_tool"]

    async def test_add_source_takes_effect_next_turn(self):
        llm = FakeLLMCore(chat_texts=["a", "b"], raw_seq=[None, None])
        d = ToolDispatcher(llm, "sid")
        await d.run_turn("one", "SYS")
        assert llm.chat_calls[0]["tools"] is None
        d.add_source(FakeToolSource([_make_tool(name="late_tool")]))
        await d.run_turn("two", "SYS")
        assert [t.name for t in llm.chat_calls[1]["tools"]] == ["late_tool"]


# =========================================================================
# attach_session + list_tool_entries (F2 /resume + /tools)
# =========================================================================


class TestAttachSession:
    async def test_attach_session_swaps_id_and_resends_system_message(self):
        llm = FakeLLMCore(chat_texts=["a", "b"], raw_seq=[None, None])
        d = ToolDispatcher(llm, "sid", tools=[])
        await d.run_turn("one", "SYS")
        d.attach_session("other")
        assert d.session_id == "other"
        await d.run_turn("two", "SYS2")
        # P5 flag reset: the new session gets its system prompt.
        assert llm.chat_calls[0]["system_message"] == "SYS"
        assert llm.chat_calls[1]["system_message"] == "SYS2"


class TestListToolEntries:
    async def test_list_tool_entries_matches_dispatch_aggregation(self):
        direct = _make_tool(name="direct_tool")
        sourced = _make_tool(name="sourced_tool")
        source = FakeToolSource([sourced])
        d = ToolDispatcher(FakeLLMCore([], []), "sid", tools=[direct], sources=[source])
        entries = d.list_tool_entries()
        assert [(td.name, src) for td, src in entries] == [
            ("direct_tool", None),
            ("sourced_tool", source),
        ]


# =========================================================================
# Streaming tokens + tool-activity callbacks (F2)
# =========================================================================


class StreamingFakeLLMCore(FakeLLMCore):
    """FakeLLMCore that honours ``chat(stream=True)`` with chunked deltas."""

    CHUNK = 4

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None,
                   stream=False, explicitly_staged_items=None):
        self.chat_calls.append(
            {"message": message, "system_message": system_message,
             "tools": tools, "stream": stream}
        )
        text = self._chat_texts.pop(0) if self._chat_texts else "done"
        if not stream:
            return text

        async def _gen():
            for i in range(0, len(text), self.CHUNK):
                yield text[i : i + self.CHUNK]

        return _gen()


class IgnoresStreamLLMCore:
    """Backend that silently ignores ``stream=True`` (returns a full string)."""

    def __init__(self):
        self.chat_count = 0

    async def chat(self, message="", session_id="", **kwargs):
        self.chat_count += 1
        return "full text"

    def get_last_raw_response(self, session_id=""):
        return None


class TestDispatcherStreaming:
    """F2: on_token plumbing through ToolDispatcher._chat."""

    async def test_no_tools_chat_streams_tokens(self):
        """With no tool schemas, the chat streams and deltas hit on_token."""
        tokens: list[str] = []
        # Poisoned raw response: if run_turn consulted get_last_raw_response
        # after a streamed chat, it would see this stale tool call.
        llm = StreamingFakeLLMCore(
            chat_texts=["hello streaming world"],
            raw_seq=[_tool_call_raw("stale_tool", {})],
        )
        d = ToolDispatcher(llm, "sid", tools=[], on_token=tokens.append)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "hello streaming world"
        assert "".join(tokens) == "hello streaming world"
        assert len(tokens) > 1  # actually chunked
        assert llm.chat_calls[0]["stream"] is True
        # The stale raw tool call was NOT re-inspected/executed.
        assert result.tools_executed == []
        assert len(llm.chat_calls) == 1

    async def test_recorded_text_needs_a_saved_completion_even_after_all_tokens_arrive(self):
        from wairu.sessions.coding_receipts import UnsettledTurn

        async def prose():
            yield "Complete visible answer."

        class UnsealedStream:
            chat = AsyncMock(return_value=prose())
            get_saved_chat_completion = AsyncMock(return_value=None)

        tokens = []
        dispatcher = ToolDispatcher(UnsealedStream(), "sid", tools=[], on_token=tokens.append)
        with pytest.raises(UnsettledTurn, match="no verified completed reply") as stopped:
            await dispatcher._send_chat_request(
                {"tools": None, "session_input_pin": "input", "completion_key": "reply"},
                recorded_transport="text",
            )

        assert stopped.value.state == "provider_outcome_unknown"
        assert tokens == ["Complete visible answer."]
        UnsealedStream.chat.assert_awaited_once()
        UnsealedStream.get_saved_chat_completion.assert_awaited_once_with("input", "reply")

    async def test_tool_turn_streams_only_the_feedback_chat(self):
        """The tool-carrying chat stays non-streaming; the follow-up streams."""
        tokens: list[str] = []
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool(name="list_dir", handler=handler)
        llm = StreamingFakeLLMCore(
            chat_texts=["", "final streamed answer"],
            raw_seq=[
                _tool_call_raw("list_dir", {"path": "."}),
                _tool_call_raw("list_dir", {"path": "POISON"}),  # must not be re-read
            ],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], on_token=tokens.append)
        result = await d.run_turn("list files", "SYS")
        handler.assert_awaited_once_with(path=".")
        assert result.response_text == "final streamed answer"
        assert "".join(tokens) == "final streamed answer"
        assert llm.chat_calls[0]["stream"] is False  # tools attached
        assert llm.chat_calls[1]["stream"] is True   # feedback chat, tools=None
        assert len(result.tools_executed) == 1

    async def test_async_on_token_callback_awaited(self):
        tokens: list[str] = []

        async def on_token(delta: str) -> None:
            tokens.append(delta)

        llm = StreamingFakeLLMCore(chat_texts=["async ok"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], on_token=on_token)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "async ok"
        assert "".join(tokens) == "async ok"

    async def test_backend_without_stream_kwarg_falls_back(self):
        """A legacy signature selects buffered chat before dispatch."""
        tokens: list[str] = []
        # FakeLLMCore.chat has no stream parameter → TypeError on first try.
        llm = FakeLLMCore(chat_texts=["plain one", "plain two"], raw_seq=[None, None])
        d = ToolDispatcher(llm, "sid", tools=[], on_token=tokens.append)
        r1 = await d.run_turn("hi", "SYS")
        r2 = await d.run_turn("again", "SYS")
        assert r1.response_text == "plain one"
        assert r2.response_text == "plain two"
        assert tokens == []  # nothing ever streamed
        assert len(llm.chat_calls) == 2  # failed stream attempts never bound

    async def test_stream_error_does_not_resend_or_disable_the_next_route(self):
        calls = []
        tokens = []

        class Backend(StreamingFakeLLMCore):
            async def chat(self, *, provider_name=None, stream=False, **kwargs):
                calls.append((provider_name, stream))
                if provider_name == "broken":
                    raise TypeError("could not decode the rate limit header after dispatch")
                return await super().chat(provider_name=provider_name, stream=stream, **kwargs)

        dispatcher = ToolDispatcher(Backend(["streamed on the new route"], [None]), "sid", on_token=tokens.append)
        with pytest.raises(TypeError, match="after dispatch"):
            await dispatcher.run_turn("hi", "SYS", provider="broken")
        assert calls == [("broken", True)] and not tokens
        result = await dispatcher.run_turn("hi again", "SYS", provider="healthy")
        assert calls == [("broken", True), ("healthy", True)]
        assert "".join(tokens) == result.response_text == "streamed on the new route"

    async def test_backend_ignoring_stream_treated_as_non_streamed(self):
        tokens: list[str] = []
        llm = IgnoresStreamLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[], on_token=tokens.append)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "full text"
        assert tokens == []
        assert llm.chat_count == 1

    @pytest.mark.parametrize("disabled_by_profile", [False, True])
    async def test_text_chat_buffers_without_streaming_preferences(self, disabled_by_profile):
        tokens = []
        llm = StreamingFakeLLMCore(chat_texts=["plain"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], stream_text=not disabled_by_profile,
                           on_token=tokens.append if disabled_by_profile else None)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "plain"
        assert llm.chat_calls[0]["stream"] is False
        assert tokens == []

    async def test_on_token_exception_does_not_kill_turn(self):
        def bad_callback(delta: str) -> None:
            raise RuntimeError("UI exploded")

        llm = StreamingFakeLLMCore(chat_texts=["still fine"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], on_token=bad_callback)
        result = await d.run_turn("hi", "SYS")
        assert result.response_text == "still fine"

    # NOTE: the windowed-mode streaming test lives in test_context_window.py —
    # windowed chats need the real llmcore package, which this file stubs out.


class TestDispatcherToolActivity:
    """F2: on_tool_activity emits start/success/error/denied events."""

    async def test_start_and_success_events(self):
        events: list[tuple[str, str]] = []
        tool = _make_tool(name="list_dir", handler=AsyncMock(return_value="x"))
        llm = FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("list_dir", {"path": "."}), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool],
            on_tool_activity=lambda name, args, status: events.append((name, status)),
        )
        await d.run_turn("go", "SYS")
        assert events == [("list_dir", "start"), ("list_dir", "success")]

    async def test_error_event_on_handler_failure(self):
        events: list[tuple[str, str]] = []
        tool = _make_tool(name="boom", handler=AsyncMock(side_effect=RuntimeError("no")))
        llm = FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("boom", {}), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool],
            on_tool_activity=lambda name, args, status: events.append((name, status)),
        )
        await d.run_turn("go", "SYS")
        assert events == [("boom", "start"), ("boom", "error")]

    async def test_denied_event(self):
        events: list[tuple[str, str]] = []
        tool = _make_tool(name="danger", handler=AsyncMock(), requires_approval=True)
        llm = FakeLLMCore(
            chat_texts=["waiting"],
            raw_seq=[_tool_call_raw("danger", {"x": 1})],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool],
            approval_callback=AsyncMock(return_value=False),
            on_tool_activity=lambda name, args, status: events.append((name, status)),
        )
        await d.run_turn("go", "SYS")
        assert events == [("danger", "denied")]

    async def test_activity_callback_exception_swallowed(self):
        tool = _make_tool(name="list_dir", handler=AsyncMock(return_value="x"))
        llm = FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("list_dir", {}), None],
        )

        def bad(name, args, status):
            raise RuntimeError("UI exploded")

        d = ToolDispatcher(llm, "sid", tools=[tool], on_tool_activity=bad)
        result = await d.run_turn("go", "SYS")
        assert result.response_text == "ok"
        assert result.tools_executed[0]["success"] is True


class _AttachLLMCore:
    """LLMCore double whose ``chat`` explicitly declares ``extra_messages``.

    Records every call's ``message``/``extra_messages`` so tests can assert
    that image attachments flow through as an inline_images user message.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        message,
        session_id,
        system_message=None,
        provider_name=None,
        model_name=None,
        enable_rag=False,
        save_session=True,
        tools=None,
        extra_messages=None,
    ):
        self.calls.append({"message": message, "extra_messages": extra_messages})
        return "final answer"

    def get_last_raw_response(self, session_id):
        return None


class TestAttachments:
    """F12: image attachments thread through run_turn as extra_messages.

    The positive path — asserting the inline_images payload actually reaches
    the backend — lives in test_tool_role_protocol.py, which uses the real
    llmcore ``Message`` model (this module stubs it out to run standalone).
    These cover the mechanics that do not depend on that model.
    """

    async def test_no_attachment_sends_no_extra_messages(self):
        llm = _AttachLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[])
        await d.run_turn("hello", "SYS")
        assert llm.calls[0]["extra_messages"] is None

    async def test_empty_attachment_list_is_noop(self):
        llm = _AttachLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[])
        await d.run_turn("hello", "SYS", attachments=[])
        assert llm.calls[0]["extra_messages"] is None

    async def test_attachment_dropped_when_backend_lacks_extra_messages(self):
        # FakeLLMCore.chat has no extra_messages param → attachments dropped,
        # the turn still completes normally (no crash).
        llm = FakeLLMCore(chat_texts=["only answer"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[])
        img = {"data": "QUJD", "media_type": "image/png"}
        result = await d.run_turn("look", "SYS", attachments=[img])
        assert result.response_text == "only answer"

    async def test_attachment_without_data_or_url_ignored(self):
        llm = _AttachLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[])
        await d.run_turn("hello", "SYS", attachments=[{"media_type": "image/png"}])
        assert llm.calls[0]["extra_messages"] is None


# =========================================================================
# Entry point
# =========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
