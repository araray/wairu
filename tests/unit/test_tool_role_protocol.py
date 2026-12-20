# tests/unit/test_tool_role_protocol.py
"""
Unit tests for the R-2 native tool-role feedback protocol in ToolDispatcher.

Covers:
- tool_role_mode_from_config: [wairu.protocol] tool_role parsing
- feature detection: llmcore backends advertising the extra_messages chat
  surface use the native path; legacy backends (no explicit kwarg, plain
  mocks) keep the byte-identical user-role text path
- the feedback turn: assistant message carrying the round's tool_calls plus
  role="tool" results paired by tool_call_id
- tool_role="off" forcing the legacy path even on a capable backend
- composition with the R-1 retry wrapper, C-1 sliding window (tool output
  counts toward the window), and F2 streaming
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock
import pytest


def _ensure_real_llmcore() -> None:
    """Undo test_tool_dispatch.py's minimal llmcore fake if it won the race.

    That module installs a stub ``llmcore.models`` (Tool only) via
    ``sys.modules.setdefault`` when the real package was not imported yet.
    These tests need the real ``Message``/``Role`` models.
    """
    models = sys.modules.get("llmcore.models")
    if models is not None and not hasattr(models, "Message"):
        sys.modules.pop("llmcore.models", None)
        llmcore_mod = sys.modules.get("llmcore")
        if llmcore_mod is not None and not hasattr(llmcore_mod, "__path__"):
            sys.modules.pop("llmcore", None)


_ensure_real_llmcore()

from llmcore.models import Message, Role  # noqa: E402

from wairu.sessions.context_window import ContextWindowPolicy  # noqa: E402
from wairu.sessions.resilience import RetryPolicy  # noqa: E402
from wairu.sessions.tool_dispatch import (  # noqa: E402
    ToolDispatcher,
    default_tool_results_continuation,
    format_tool_result_content,
    format_tool_results_as_message,
    tool_role_mode_from_config,
)
from wairu.sessions.tool_outcomes import RESEARCH_EVIDENCE_FEEDBACK  # noqa: E402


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


def _make_tool(name: str, handler: Callable[..., Any]) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"{name} tool",
        parameters={"path": {"type": "string"}},
        handler=handler,
    )


def _openai_raw(*calls: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    """Build an OpenAI-style raw response carrying (id, name, arguments) calls."""
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": call_id,
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for call_id, name, args in calls
                    ]
                }
            }
        ]
    }


#: Sentinel distinguishing "kwarg not passed" from an explicit None.
_NOT_PASSED = object()


class ToolRoleLLMCore:
    """Scripted double advertising the R-2 chat surface (extra_messages)."""

    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)
        self.chat_calls: list[dict[str, Any]] = []

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        enable_rag: bool = False,
        save_session: bool = True,
        tools: list[Any] | None = None,
        explicitly_staged_items: list[Any] | None = None,
        extra_messages: Any = _NOT_PASSED,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        self.chat_calls.append(
            {
                "message": message,
                "session_id": session_id,
                "system_message": system_message,
                "save_session": save_session,
                "tools": tools,
                "explicitly_staged_items": explicitly_staged_items,
                "extra_messages": extra_messages,
                "stream": stream,
            }
        )
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id: str) -> Any:
        return self._raw_seq.pop(0) if self._raw_seq else None


class LegacyLLMCore:
    """Pre-R-2 double: chat declares NO extra_messages (catch-all kwargs only)."""

    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)
        self.chat_calls: list[dict[str, Any]] = []

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        enable_rag: bool = False,
        save_session: bool = True,
        tools: list[Any] | None = None,
        **provider_kwargs: Any,
    ) -> Any:
        self.chat_calls.append(
            {
                "message": message,
                "system_message": system_message,
                "tools": tools,
                "provider_kwargs": dict(provider_kwargs),
            }
        )
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id: str) -> Any:
        return self._raw_seq.pop(0) if self._raw_seq else None


# =========================================================================
# [wairu.protocol] tool_role parsing
# =========================================================================


class TestToolRoleModeFromConfig:
    def test_missing_section_defaults_to_auto(self):
        assert tool_role_mode_from_config({}) == "auto"

    def test_non_dict_section_defaults_to_auto(self):
        assert tool_role_mode_from_config(None) == "auto"
        assert tool_role_mode_from_config("off") == "auto"

    def test_off_recognized(self):
        assert tool_role_mode_from_config({"tool_role": "off"}) == "off"

    def test_off_case_and_whitespace_insensitive(self):
        assert tool_role_mode_from_config({"tool_role": " OFF "}) == "off"

    def test_unknown_value_falls_back_to_auto(self):
        assert tool_role_mode_from_config({"tool_role": "always"}) == "auto"


# =========================================================================
# Feature detection
# =========================================================================


class TestToolRoleDetection:
    async def test_new_api_backend_detected(self):
        llm = ToolRoleLLMCore(chat_texts=[], raw_seq=[])
        d = ToolDispatcher(llm, "sid", tools=[])
        assert d.supports_native_tool_feedback() is True

    async def test_legacy_backend_not_detected(self):
        """A **kwargs catch-all does NOT count as extra_messages support."""
        llm = LegacyLLMCore(chat_texts=[], raw_seq=[])
        d = ToolDispatcher(llm, "sid", tools=[])
        assert d.supports_native_tool_feedback() is False

    async def test_uninspectable_mock_not_detected(self):
        """AsyncMock backends (signature ``*args, **kwargs``) stay legacy."""
        d = ToolDispatcher(AsyncMock(), "sid", tools=[])
        assert d.supports_native_tool_feedback() is False

    async def test_off_mode_short_circuits_even_on_capable_backend(self):
        llm = ToolRoleLLMCore(chat_texts=[], raw_seq=[])
        d = ToolDispatcher(llm, "sid", tools=[], tool_role="off")
        assert d.supports_native_tool_feedback() is False

    async def test_chat_with_usage_without_extra_messages_disables(self):
        """A hybrid backend (usage entry predating R-2) stays legacy."""
        llm = ToolRoleLLMCore(chat_texts=[], raw_seq=[])

        async def chat_with_usage(message, **kwargs):  # no extra_messages
            return "text", None

        llm.chat_with_usage = chat_with_usage
        d = ToolDispatcher(llm, "sid", tools=[])
        assert d.supports_native_tool_feedback() is False


# =========================================================================
# The feedback turn (native path)
# =========================================================================


class TestToolRoleFeedback:
    async def test_feedback_carries_paired_tool_role_messages(self):
        handler = AsyncMock(return_value={"stdout": "listed", "returncode": 0})
        tool = _make_tool("list_dir", handler)
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tool)", "final answer"],
            raw_seq=[_openai_raw(("call_abc", "list_dir", {"path": "."})), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        result = await d.run_turn("list files", "SYS")

        assert result.response_text == "final answer"
        # First chat (tool-carrying) never sends extra_messages.
        assert llm.chat_calls[0]["extra_messages"] is _NOT_PASSED

        feedback = llm.chat_calls[1]
        assert feedback["message"] == default_tool_results_continuation()
        assert feedback["tools"] is None
        extra = feedback["extra_messages"]
        assert isinstance(extra, list) and len(extra) == 2
        assistant, tool_msg = extra
        assert isinstance(assistant, Message) and isinstance(tool_msg, Message)

        assert str(assistant.role) == "assistant"
        assert assistant.tool_calls == [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "list_dir", "arguments": json.dumps({"path": "."})},
            }
        ]
        assert str(tool_msg.role) == "tool"
        assert tool_msg.tool_call_id == "call_abc"
        assert "listed" in tool_msg.content

    @pytest.mark.parametrize(
        ("tool_name", "evidence"),
        [
            ("web_fetch", {"snapshot_id": "a" * 64, "extraction_id": "b" * 64}),
            ("research_read", {"next_start": 42, "citation": {"quote_sha256": "c" * 64}}),
        ],
    )
    async def test_host_research_feedback_preserves_evidence(self, tool_name, evidence):
        payload = {
            "content": "Evidence with café",
            "feedback_format": RESEARCH_EVIDENCE_FEEDBACK,
            "untrusted_content": True,
            **evidence,
        }
        tool = _make_tool(tool_name, AsyncMock(return_value=payload))
        llm = ToolRoleLLMCore(
            chat_texts=["", "final answer"],
            raw_seq=[_openai_raw(("call_evidence", tool_name, {"path": "source"})), None],
        )
        dispatcher = ToolDispatcher(llm, "sid", tools=[tool])
        await dispatcher.run_turn("read the source", "SYS")

        tool_message = llm.chat_calls[1]["extra_messages"][1]
        assert tool_message.tool_call_id == "call_evidence"
        assert json.loads(tool_message.content) == payload
        receipt = {"tool_name": tool_name, "call_id": "call_evidence", "success": True, "result": payload}
        assert tool_message.content in format_tool_results_as_message([receipt])
        old_payload = {key: value for key, value in payload.items() if key != "feedback_format"}
        assert format_tool_result_content({**receipt, "result": old_payload}) == "--- content ---\nEvidence with café"

    async def test_multi_tool_round_pairs_ids_in_order(self):
        ok = AsyncMock(return_value="fine")
        boom = AsyncMock(side_effect=RuntimeError("kaput"))
        tools = [_make_tool("alpha", ok), _make_tool("beta", boom)]
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tools)", "final"],
            raw_seq=[
                _openai_raw(("call_1", "alpha", {"path": "a"}), ("call_2", "beta", {"path": "b"})),
                None,
            ],
        )
        d = ToolDispatcher(llm, "sid", tools=tools)
        await d.run_turn("go", "SYS")

        extra = llm.chat_calls[1]["extra_messages"]
        assistant = extra[0]
        assert [tc["id"] for tc in assistant.tool_calls] == ["call_1", "call_2"]
        assert [m.tool_call_id for m in extra[1:]] == ["call_1", "call_2"]
        assert extra[1].content == "fine"
        # The failed tool's result is an error content, still id-paired.
        assert extra[2].content == "Error: [execution_failed] Tool beta failed while executing."

    async def test_unknown_tool_result_is_paired_too(self):
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tool)", "final"],
            raw_seq=[_openai_raw(("call_x", "ghost", {})), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[], defer_pending_approvals=False)
        await d.run_turn("go", "SYS")
        extra = llm.chat_calls[1]["extra_messages"]
        assert extra[1].tool_call_id == "call_x"
        assert extra[1].content == "Error: [unknown_tool] Unknown tool: ghost"

    async def test_format_tool_result_content_matches_legacy_rendering(self):
        tr = {
            "tool_name": "run_command",
            "call_id": "c1",
            "success": True,
            "result": {"stdout": "out\n", "stderr": "", "returncode": 0},
        }
        content = format_tool_result_content(tr)
        # Same body the legacy flattened block carries between its markers.
        assert content in format_tool_results_as_message([tr])


# =========================================================================
# Legacy fallback ("off" guard + incapable backends)
# =========================================================================


class TestToolRoleLegacyFallback:
    async def test_off_forces_legacy_on_capable_backend(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tool)", "final"],
            raw_seq=[_openai_raw(("call_abc", "list_dir", {"path": "."})), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], tool_role="off")
        await d.run_turn("list files", "SYS")

        feedback = llm.chat_calls[1]
        assert feedback["extra_messages"] is _NOT_PASSED
        expected = format_tool_results_as_message(
            [
                {
                    "tool_name": "list_dir",
                    "call_id": "call_abc",
                    "success": True,
                    "result": {"stdout": "listed"},
                }
            ],
            continuation=default_tool_results_continuation(),
        )
        assert feedback["message"] == expected

    async def test_legacy_backend_feedback_is_byte_identical(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = LegacyLLMCore(
            chat_texts=["(calling tool)", "final"],
            raw_seq=[_openai_raw(("call_abc", "list_dir", {"path": "."})), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        result = await d.run_turn("list files", "SYS")

        assert result.response_text == "final"
        feedback = llm.chat_calls[1]
        expected = format_tool_results_as_message(
            [
                {
                    "tool_name": "list_dir",
                    "call_id": "call_abc",
                    "success": True,
                    "result": {"stdout": "listed"},
                }
            ],
            continuation=default_tool_results_continuation(),
        )
        assert feedback["message"] == expected
        # The unsupported kwarg never reaches a legacy backend.
        for call in llm.chat_calls:
            assert "extra_messages" not in call["provider_kwargs"]


# =========================================================================
# Composition: retry (R-1), sliding window (C-1), streaming (F2)
# =========================================================================

_FAST_RETRY = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0)


class FlakyToolRoleLLMCore(ToolRoleLLMCore):
    """R-2-capable double whose feedback chat fails transiently at first.

    NOTE: the override must keep ``extra_messages`` in its own signature —
    detection inspects the bound ``chat`` and a bare ``**kwargs`` catch-all
    deliberately does not count as support.
    """

    def __init__(self, chat_texts, raw_seq, *, feedback_failures: int):
        super().__init__(chat_texts, raw_seq)
        self._feedback_failures = feedback_failures
        self.feedback_attempts = 0

    async def chat(self, message, *, extra_messages: Any = _NOT_PASSED, **kwargs):
        if extra_messages not in (None, _NOT_PASSED):
            self.feedback_attempts += 1
            if self._feedback_failures > 0:
                self._feedback_failures -= 1
                raise ConnectionError("transient blip")
        return await super().chat(message, extra_messages=extra_messages, **kwargs)


class TestToolRoleRetry:
    async def test_feedback_chat_retried_with_extra_messages(self):
        handler = AsyncMock(return_value="done")
        tool = _make_tool("list_dir", handler)
        llm = FlakyToolRoleLLMCore(
            chat_texts=["(calling tool)", "final"],
            raw_seq=[_openai_raw(("call_1", "list_dir", {"path": "."})), None],
            feedback_failures=2,
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], retry_policy=_FAST_RETRY)
        result = await d.run_turn("go", "SYS")

        assert result.response_text == "final"
        assert llm.feedback_attempts == 3  # two transient failures + success
        # The tool ran exactly once — only the chat was retried.
        assert handler.await_count == 1
        extra = llm.chat_calls[-1]["extra_messages"]
        assert extra[1].tool_call_id == "call_1"


class TestToolRoleWindowed:
    async def test_windowed_feedback_uses_tool_role_and_suffixed_session(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        policy = ContextWindowPolicy(
            max_history_turns=10, max_history_tokens=8000, max_context_tokens=16000
        )
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tool)", "final", "second answer"],
            raw_seq=[_openai_raw(("call_1", "list_dir", {"path": "."})), None, None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], context_window=policy)
        await d.run_turn("list files", "SYS")

        feedback = llm.chat_calls[1]
        assert feedback["save_session"] is False
        assert feedback["session_id"] != "sid" and feedback["session_id"].startswith("sid-w")
        assert feedback["extra_messages"][1].tool_call_id == "call_1"

        # The NEXT turn's window replays the tool output as flattened text —
        # tool messages count in the window, and no orphan tool-role
        # messages are ever staged.
        await d.run_turn("continue", "SYS")
        staged = llm.chat_calls[2]["explicitly_staged_items"]
        staged_texts = [m.content for m in staged]
        flattened = format_tool_results_as_message(
            [
                {
                    "tool_name": "list_dir",
                    "call_id": "call_1",
                    "success": True,
                    "result": {"stdout": "listed"},
                }
            ],
            continuation=default_tool_results_continuation(),
        )
        assert flattened in staged_texts
        assert all(str(m.role) != "tool" for m in staged)

    async def test_extra_message_tokens_shrink_the_window(self):
        """Tool-role feedback content is budgeted like any other prompt text."""
        from llmcore.models import Role

        policy = ContextWindowPolicy(
            max_history_turns=10, max_history_tokens=8000, max_context_tokens=600
        )
        history = [("user", "x " * 200), ("assistant", "y " * 200), ("user", "z " * 200)]

        async def windowed_call(extra: list[Any] | None) -> int:
            llm = ToolRoleLLMCore(chat_texts=["ok"], raw_seq=[None])
            d = ToolDispatcher(llm, "sid", tools=[], context_window=policy)
            d._history = list(history)
            await d._chat(
                "msg", "SYS", tools=None, extra_messages=extra, window_record_text="flat"
            )
            staged = llm.chat_calls[0]["explicitly_staged_items"] or []
            return len(staged)

        without_extras = await windowed_call(None)
        with_fat_extras = await windowed_call(
            [Message(role=Role.TOOL, content="tool output " * 300, tool_call_id="c1")]
        )
        assert with_fat_extras < without_extras


class StreamingToolRoleLLMCore(ToolRoleLLMCore):
    """R-2-capable double that streams when asked (tools=None calls)."""

    async def chat(
        self,
        message,
        *,
        extra_messages: Any = _NOT_PASSED,
        stream: bool = False,
        **kwargs,
    ):
        response = await super().chat(
            message, extra_messages=extra_messages, stream=stream, **kwargs
        )
        if stream:

            async def _gen():
                for token in ("str", "eam", "ed"):
                    yield token

            return _gen()
        return response


class TestToolRoleStreaming:
    async def test_feedback_turn_streams_with_extra_messages(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = StreamingToolRoleLLMCore(
            chat_texts=["(calling tool)", "ignored"],
            raw_seq=[_openai_raw(("call_1", "list_dir", {"path": "."})), None],
        )
        seen: list[str] = []
        d = ToolDispatcher(llm, "sid", tools=[tool], on_token=seen.append)
        result = await d.run_turn("go", "SYS")

        assert result.response_text == "streamed"
        assert seen == ["str", "eam", "ed"]
        feedback = llm.chat_calls[1]
        assert feedback["stream"] is True
        assert feedback["extra_messages"][1].tool_call_id == "call_1"


class TestImageAttachments:
    """F12: image attachments ride the first chat as an inline_images message."""

    async def test_attachment_flows_as_inline_images(self):
        llm = ToolRoleLLMCore(chat_texts=["final answer"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[])
        img = {"data": "QUJD", "media_type": "image/png"}

        result = await d.run_turn("what is this?", "SYS", attachments=[img])

        assert result.response_text == "final answer"
        assert len(llm.chat_calls) == 1
        extra = llm.chat_calls[0]["extra_messages"]
        assert extra is not None and len(extra) == 1
        # A USER message with empty text carrying the image via inline_images.
        assert extra[0].role == Role.USER
        assert extra[0].content == ""
        assert extra[0].metadata["inline_images"] == [img]

    async def test_attachment_composes_with_tool_round(self):
        handler = AsyncMock(return_value={"stdout": "ok"})
        tool = _make_tool("list_dir", handler)
        llm = ToolRoleLLMCore(
            chat_texts=["(calling tool)", "done"],
            raw_seq=[_openai_raw(("call_1", "list_dir", {"path": "."})), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        img = {"data": "QUJD", "media_type": "image/png"}

        result = await d.run_turn("look and list", "SYS", attachments=[img])

        assert result.response_text == "done"
        # The image rides ONLY the first chat; the tool-feedback chat carries
        # the tool-role messages, not the image.
        first = llm.chat_calls[0]["extra_messages"]
        assert first[0].metadata["inline_images"] == [img]
        feedback = llm.chat_calls[1]["extra_messages"]
        assert all("inline_images" not in (m.metadata or {}) for m in feedback)

    async def test_legacy_backend_drops_attachment(self):
        llm = LegacyLLMCore(chat_texts=["answer"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[])
        img = {"data": "QUJD", "media_type": "image/png"}

        result = await d.run_turn("look", "SYS", attachments=[img])

        assert result.response_text == "answer"
        # LegacyLLMCore.chat has no extra_messages kwarg → attachment dropped.
        assert "extra_messages" not in llm.chat_calls[0]


# =========================================================================
# W2 — ONE resolved continuation threads BOTH feedback paths (risk #4)
# =========================================================================


class TestContinuationThreadsBothPaths:
    """The dispatcher resolves its continuation ONCE at construction and the
    legacy text path must carry the SAME instruction as the native path —
    the historical bug was an unconditional fly-flavored constant appended
    by the formatter, overriding the caller's continuation whenever
    tool_role was "off" or the backend was legacy."""

    @staticmethod
    def _one_call_llm(cls):
        return cls(
            chat_texts=["(calling tool)", "final"],
            raw_seq=[_openai_raw(("call_1", "list_dir", {"path": "."})), None],
        )

    async def test_off_legacy_path_uses_caller_continuation(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = self._one_call_llm(ToolRoleLLMCore)
        d = ToolDispatcher(
            llm,
            "sid",
            tools=[tool],
            tool_role="off",
            continuation_instruction="CUSTOM CONTINUATION",
        )
        await d.run_turn("list files", "SYS")

        feedback = llm.chat_calls[1]["message"]
        assert feedback.endswith("CUSTOM CONTINUATION")
        # The old constant's text must NOT ride along anymore.
        assert "Analyze the tool output above" not in feedback

    async def test_off_legacy_path_default_is_the_pack_fly_continuation(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = self._one_call_llm(ToolRoleLLMCore)
        d = ToolDispatcher(llm, "sid", tools=[tool], tool_role="off")
        await d.run_turn("list files", "SYS")

        feedback = llm.chat_calls[1]["message"]
        assert feedback.endswith(default_tool_results_continuation())

    async def test_legacy_backend_uses_caller_continuation(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)
        llm = self._one_call_llm(LegacyLLMCore)
        d = ToolDispatcher(
            llm,
            "sid",
            tools=[tool],
            continuation_instruction="DIRECT ANSWER PLEASE",
        )
        await d.run_turn("list files", "SYS")

        feedback = llm.chat_calls[1]["message"]
        assert feedback.endswith("DIRECT ANSWER PLEASE")
        assert "GOAL_COMPLETE" not in feedback

    async def test_native_and_legacy_paths_carry_identical_instruction(self):
        handler = AsyncMock(return_value={"stdout": "listed"})
        tool = _make_tool("list_dir", handler)

        native_llm = self._one_call_llm(ToolRoleLLMCore)
        native = ToolDispatcher(
            native_llm, "sid", tools=[tool], continuation_instruction="SAME TEXT"
        )
        await native.run_turn("list files", "SYS")
        native_instruction = native_llm.chat_calls[1]["message"]

        legacy_llm = self._one_call_llm(LegacyLLMCore)
        legacy = ToolDispatcher(
            legacy_llm, "sid", tools=[tool], continuation_instruction="SAME TEXT"
        )
        await legacy.run_turn("list files", "SYS")
        legacy_feedback = legacy_llm.chat_calls[1]["message"]

        assert native_instruction == "SAME TEXT"
        assert legacy_feedback.endswith("SAME TEXT")


@pytest.mark.parametrize("tool_role", ["auto", "off"])
@pytest.mark.parametrize("limit", [1, 8])
async def test_coding_round_limit_ends_with_tools_disabled(tool_role, limit):
    handler = AsyncMock(return_value="done")
    tool = _make_tool("read", handler)
    llm = ToolRoleLLMCore(
        chat_texts=[""] * limit + ["bounded answer"],
        raw_seq=[_openai_raw((f"id-{index}", "read", {})) for index in range(limit)],
    )
    dispatcher = ToolDispatcher(
        llm, "sid", tools=[tool], coding_loop=True, tool_role=tool_role, tool_limit_synthesis=True,
    )
    result = await dispatcher.run_turn("inspect", "SYS", max_tool_rounds=limit)
    assert [bool(call["tools"]) for call in llm.chat_calls] == [True] * limit + [False]
    assert handler.await_count == limit
    assert result.response_text == "bounded answer"
    assert result.tool_round_limit_reached == limit
    assert "This turn reached its tool round limit." in llm.chat_calls[-1]["message"]


@pytest.mark.parametrize("failure", [None, TypeError, TimeoutError])
async def test_dispatch_logs_exclude_tool_payloads_and_exception_text(caplog, failure):
    marker = "private-sentinel-426"
    handler = AsyncMock(return_value=marker, side_effect=failure(marker) if failure else None)
    tool = _make_tool("read", handler)
    llm = ToolRoleLLMCore(
        chat_texts=["", "end"], raw_seq=[_openai_raw(("id", "read", {"text": marker}))],
    )
    caplog.set_level("INFO", logger="wairu.sessions.tool_dispatch")
    await ToolDispatcher(llm, "sid", tools=[tool]).run_turn("inspect", "SYS")
    handler.assert_awaited_once()
    assert "Executing tool read" in caplog.text
    assert marker not in caplog.text


@pytest.mark.parametrize("invalid", ["[1]", "{bad", '{"x":1,"x":2}'])
async def test_invalid_coding_batch_runs_no_handlers(invalid):
    handler = AsyncMock()
    raw = _openai_raw(("first", "read", {}), ("second", "read", {}))
    raw["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"] = invalid
    llm = ToolRoleLLMCore([""], [raw])
    result = await ToolDispatcher(llm, "sid", tools=[_make_tool("read", handler)],
                                  coding_loop=True).run_turn("inspect", "system")
    assert "round rejected" in result.response_text
    assert result.tool_stop == "invalid_tool_proposal"
    handler.assert_not_awaited()


@pytest.mark.parametrize("case", ["false-group", "wrong-role", "wrong-type", "missing-id", "zero-id", "missing-arguments", "deep-json"])
async def test_invalid_host_envelope_never_admits_a_partial_tool_group(case):
    handler = AsyncMock()
    tool = _make_tool("read", handler)
    tool.requires_approval = True
    approve = AsyncMock(return_value=True)
    raw = _openai_raw(("first", "read", {}), ("second", "read", {}))
    message = raw["choices"][0]["message"]
    second = message["tool_calls"][1]
    if case == "false-group":
        message["tool_calls"] = {}
    elif case == "wrong-role":
        message["role"] = "tool"
    elif case == "wrong-type":
        second["type"] = "custom"
    elif case == "missing-id":
        del second["id"]
    elif case == "zero-id":
        second["id"] = 0
    elif case == "missing-arguments":
        del second["function"]["arguments"]
    else:
        second["function"]["arguments"] = '[' * 2000 + ']' * 2000
    llm = LegacyLLMCore(["No actions yet.", "Still no actions."], [raw, raw])
    dispatcher = ToolDispatcher(llm, "sid", tools=[tool], coding_loop=True, approval_callback=approve)
    result = await dispatcher.run_turn("Inspect the tool response.", "SYS")
    assert result.tool_stop == "invalid_tool_proposal" and result.response_text.startswith("Tool round rejected:")
    assert len(llm.chat_calls) == 2 and result.tools_executed == []
    assert "rejected before any call was executed" in llm.chat_calls[1]["message"]
    handler.assert_not_awaited()
    approve.assert_not_awaited()


async def test_strict_coding_keeps_idless_flat_calls_supported():
    handler = AsyncMock(return_value="complete")
    raw = {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": {}}}]}}
    llm = LegacyLLMCore(["", "Read complete."], [raw])
    dispatcher = ToolDispatcher(llm, "sid", tools=[_make_tool("read", handler)], coding_loop=True)
    result = await dispatcher.run_turn("Read the fixture.", "SYS")
    handler.assert_awaited_once()
    assert result.tool_stop is None and result.tools_executed[0]["call_id"].startswith("call_")


async def test_signature_mismatch_is_reported_before_approval():
    attempts = []

    async def handler(target):
        attempts.append(target)

    tool = _make_tool("inspect", handler)
    tool.requires_approval = True
    approval = AsyncMock(return_value=True)
    llm = ToolRoleLLMCore(["", "Need different arguments."], [_openai_raw(("wrong", "inspect", {"path": "a"}))])
    result = await ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approval).run_turn("Inspect a.", "SYS")
    feedback = llm.chat_calls[1]["extra_messages"][1]
    assert feedback.tool_call_id == "wrong" and "Invalid arguments for inspect" in feedback.content
    assert not attempts and not result.tools_executed and not result.pending_approvals
    approval.assert_not_awaited()


async def test_exclusive_tool_rejects_every_call_before_approval():
    handler = AsyncMock()
    exclusive = _make_tool("batch", handler)
    exclusive.exclusive = True
    approve = AsyncMock(return_value=True)
    llm = ToolRoleLLMCore([""], [_openai_raw(("1", "read", {}), ("2", "batch", {}))])
    host = ToolDispatcher(llm, "sid", tools=[_make_tool("read", handler), exclusive],
                          approval_callback=approve)
    result = await host.run_turn("inspect", "system")
    assert "exclusive tool" in result.response_text
    handler.assert_not_awaited()
    approve.assert_not_awaited()


async def test_replayed_id_across_coding_steps_cannot_repeat_effect():
    handler = AsyncMock(return_value="ok")
    raw = _openai_raw(("id", "read", {}))
    llm = ToolRoleLLMCore(["", ""], [raw, raw])
    host = ToolDispatcher(llm, "sid", tools=[_make_tool("read", handler)], coding_loop=True)
    result = await host.run_turn("inspect", "system")
    assert "duplicate tool call ID" in result.response_text
    handler.assert_awaited_once()


@pytest.mark.parametrize("stale", ["session", "arguments", "missing group", "same assistant", "duplicate in group"])
async def test_native_call_ownership_is_checked_before_effects(stale):
    from types import SimpleNamespace

    raw = _openai_raw(("id", "read", {"path": "requested"}))
    group = raw["choices"][0]["message"]["tool_calls"]
    if stale == "duplicate in group":
        group.append(group[0])
    stored_group = group
    if stale == "arguments":
        stored_group = _openai_raw(("id", "read", {"path": "changed"}))["choices"][0]["message"]["tool_calls"]
    if stale == "missing group":
        stored_group = []
    message = Message(role=Role.ASSISTANT, content="", id="saved", tool_calls=stored_group)
    llm = ToolRoleLLMCore(["", ""], [raw, raw])

    async def chat_with_usage(*, extra_messages=None, retain_tool_requests=False, **kwargs):
        assert retain_tool_requests
        return "", SimpleNamespace(assistant_message_id="other" if stale == "session" else "saved")

    llm.chat_with_usage = chat_with_usage
    llm.get_session = AsyncMock(return_value=SimpleNamespace(messages=[message]))
    handler = AsyncMock(return_value="read")
    host = ToolDispatcher(llm, "sid", tools=[_make_tool("read", handler)], coding_loop=True)
    host._retains_tool_requests = lambda: True
    result = await host.run_turn("read", "system")
    assert "round rejected" in result.response_text
    assert handler.await_count == int(stale == "same assistant")

@pytest.mark.parametrize("bad_args", [
    {"change": {}},
    {"change": {"lines": [True]}},
    {"change": {"lines": [1]}, "surprise": 1},
])
async def test_schema_failure_in_second_call_prevents_first_effect(bad_args):
    handler = AsyncMock(return_value="touched")
    read = _make_tool("read", handler)
    edit = _make_tool("edit", handler)
    edit.parameters = {
        "type": "object", "required": ["change"], "additionalProperties": False,
        "properties": {"change": {"$ref": "#/$defs/edit"}},
        "$defs": {"edit": {"type": "object", "required": ["lines"],
                           "properties": {"lines": {"type": "array", "items": {"type": "integer"}}}}},
    }
    llm = ToolRoleLLMCore([""], [_openai_raw(("first", "read", {}), ("second", "edit", bad_args))])
    host = ToolDispatcher(llm, "sid", tools=[read, edit], coding_loop=True)
    turn = await host.run_turn("two steps", "system")
    assert "call 2 violates its argument schema" in turn.response_text
    handler.assert_not_awaited()


async def test_annotated_edit_schema_accepts_nested_edits_and_rejects_text():
    from jsonschema import Draft202012Validator

    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.tool_dispatch import convert_tools_to_llmcore

    plugin = FilesPlugin()
    await plugin.initialize()
    (schema,) = [t.parameters for t in convert_tools_to_llmcore(plugin.get_tools()) if t.name == "edit_file"]
    check = Draft202012Validator(schema)
    assert check.is_valid({"path": "sample", "edits": [{"old": "a", "new": "b"}]})
    assert not check.is_valid({"path": "sample", "edits": "a -> b"})
    assert not check.is_valid({"path": "sample", "edits": [], "unknown": 3})


async def test_native_edit_declaration_names_item_fields_and_keeps_deletion_arguments():
    from jsonschema import Draft202012Validator

    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.tool_dispatch import _coding_builtin_defaults, tool_argument_schema
    from wairu.sessions.tool_outcomes import (
        BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY, HOST_TOOL_VALIDATION_POLICY, NAMED_EDIT_FIELDS_POLICY,
    )

    plugin = FilesPlugin()
    await plugin.initialize()
    definition = next(tool for tool in plugin.get_tools() if tool.name == "edit_file")
    original = _coding_builtin_defaults(definition, None, BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY)
    current = _coding_builtin_defaults(definition, None, NAMED_EDIT_FIELDS_POLICY)
    legacy_items = tool_argument_schema(original)["properties"]["edits"]["items"]
    current_schema = tool_argument_schema(current)
    items = current_schema["properties"]["edits"]["items"]
    assert "properties" not in legacy_items
    assert set(items["properties"]) == {"old", "new"} and items["required"] == ["old"]
    check = Draft202012Validator(current_schema)
    assert check.is_valid({"path": "sample", "edits": [{"old": "a"}]})
    assert check.is_valid({"path": "sample", "edits": [{"old": "a", "new": "", "note": "reason"}]})
    assert not check.is_valid({"path": "sample", "edits": [{"new": "b"}]})
    assert not check.is_valid({"edits": [{"path": "sample", "edits": [{"old": "a", "new": "b"}]}]})
    assert _coding_builtin_defaults(definition, object(), NAMED_EDIT_FIELDS_POLICY) is definition

    explicit = _coding_builtin_defaults(definition, None, HOST_TOOL_VALIDATION_POLICY)
    schema = tool_argument_schema(explicit)
    assert schema["properties"]["edits"]["items"]["required"] == ["old", "new"]
    check = Draft202012Validator(schema)
    assert not check.is_valid({"path": "sample", "edits": [{"old": "a"}]})
    assert not check.is_valid({"path": "sample", "edits": [{"old": "a", "new_string": "b"}]})
    assert check.is_valid({"path": "sample", "edits": [{"old": "a", "new": ""}]})


async def test_workspace_shell_guidance_is_pinned_to_local_builtin_declarations():
    from dataclasses import replace

    from wairu.plugins.builtin.shell import ShellPlugin
    from wairu.sessions.tool_dispatch import _coding_builtin_defaults
    from wairu.sessions.tool_outcomes import SHELL_WORKSPACE_PATH_POLICY, WORKSPACE_PATH_FIELDS_POLICY

    plugin = ShellPlugin()
    await plugin.initialize()
    definition = next(tool for tool in plugin.get_tools() if tool.name == "run_command")
    remote = replace(definition, execution_target="remote")
    external = replace(definition, handler=AsyncMock())
    assert _coding_builtin_defaults(definition, None, WORKSPACE_PATH_FIELDS_POLICY) is definition
    assert _coding_builtin_defaults(remote, None, SHELL_WORKSPACE_PATH_POLICY) is remote
    assert _coding_builtin_defaults(external, object(), SHELL_WORKSPACE_PATH_POLICY) is external
    assert _coding_builtin_defaults(external, None, SHELL_WORKSPACE_PATH_POLICY) is external
    current = _coding_builtin_defaults(definition, None, SHELL_WORKSPACE_PATH_POLICY)
    assert current.parameters == definition.parameters and current.requires_approval is True
    assert "starts inside the active workspace" in current.description


async def test_unresolved_schema_ref_stops_group_before_effects():
    handler = AsyncMock()
    tool = _make_tool("edit", handler)
    tool.parameters = {"type": "object", "properties": {"x": {"$ref": "urn:wairu:test:missing"}}}
    llm = ToolRoleLLMCore([""], [_openai_raw(("id", "edit", {"x": 1}))])
    result = await ToolDispatcher(llm, "sid", tools=[tool], coding_loop=True).run_turn("edit", "sys")
    assert "invalid schema" in result.response_text
    handler.assert_not_awaited()


@pytest.mark.parametrize("failure", ["exception", "missing_receipt", None])
async def test_protected_feedback_uses_one_buffered_call_even_with_a_token_callback(failure):
    sent = []

    class Backend:
        async def chat(self, **kwargs):
            pytest.fail("Protected feedback must not fall back to a second call")

        async def chat_with_usage(self, **kwargs):
            sent.append(kwargs)
            if failure == "exception":
                raise TypeError("fixture failed after dispatch")
            if failure == "missing_receipt":
                return "ambiguous reply"
            return "verified", None

    dispatcher = ToolDispatcher(Backend(), "session", on_token=lambda _: None, continuation_instruction="")
    request = dispatcher._chat(
        "continue", "system", tools=None, required_tool_result_ids=("receipt",),
    )
    if failure == "exception":
        with pytest.raises(TypeError, match="after dispatch"):
            await request
    elif failure == "missing_receipt":
        with pytest.raises(ValueError, match="no completion receipt"):
            await request
    else:
        assert await request == "verified"
    [call] = sent
    assert call["required_tool_result_ids"] == ("receipt",) and "stream" not in call


def test_tool_proposal_repair_allowance_checks_identity_and_normalizes_array_positions():
    pytest.importorskip("llmcore.context.tool_feedback")
    from wairu.sessions.tool_outcomes import HOST_TOOL_VALIDATION_POLICY, allow_tool_proposal_repair

    def rejection(field, *, tool="read_file_ranges", position=0, call=1, repair=True):
        return {"reason": "rejected", "repair": repair, "issue": {
            "code": "argument_schema", "call": call, "tool": tool,
            "violations": [{"path": ["ranges", position, field], "rule": "minimum", "bound": 1}],
        }}

    def allowed(history, step, current):
        return allow_tool_proposal_repair(HOST_TOOL_VALIDATION_POLICY, history, step, current)

    initial = rejection("offset")
    assert allowed({0: initial}, 1, rejection("limit"))
    assert not allowed({0: initial}, 1, rejection("offset", position=1))
    assert not allowed({0: initial}, 1, rejection("limit", call=2))
    assert not allowed({0: initial}, 1, rejection("limit", tool="different_tool"))
    assert not allowed({0: initial}, 1, {"reason": "malformed", "repair": False})
    assert not allowed({0: initial, 1: rejection("limit")}, 2, rejection("max_chars"))
    assert allowed({0: initial, 1: rejection("limit")}, 3, initial)
    assert not allowed({0: initial, 1: rejection("limit"), 3: initial}, 5, initial)
    assert not allow_tool_proposal_repair(7, {0: initial}, 2, rejection("limit"))
