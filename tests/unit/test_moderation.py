# tests/unit/test_moderation.py
"""
Unit tests for SF-1 moderation wiring in the ToolDispatcher.

Covers:
- build_moderation_guard: disabled/absent -> None; enabled "noop" -> a guard;
  enabled unknown provider -> raises (never silently disabled).
- pre-flight input moderation: a flagged input is blocked BEFORE any chat()
  (no LLM call), returning a typed, user-visible ToolTurnResult.
- post-flight output moderation: a flagged model output blocks tool execution
  (handler never runs) and feeds back {"error": "blocked by moderation: ..."}.
- fail-safe: a gateway exception while enabled + fail_safe policy BLOCKS; the
  wiring preserves it and does not swallow it. fail_safe=False (fail-open)
  lets the turn proceed — proving the policy, not the wiring, decides.
- disabled no-op: moderation=None runs the byte-identical path (chat + tool).
- correlation: a decision emitted during a scoped turn inherits the turn's
  S-3 correlation id on the shared event spine.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock


def _ensure_real_llmcore() -> None:
    """Undo test_tool_dispatch.py's minimal llmcore fake if it won the race.

    That module installs a stub ``llmcore.models`` (Tool only) via
    ``sys.modules.setdefault`` when the real package was not imported yet.
    These tests need the real moderation / shared_events packages.
    """
    models = sys.modules.get("llmcore.models")
    if models is not None and not hasattr(models, "Message"):
        sys.modules.pop("llmcore.models", None)
        llmcore_mod = sys.modules.get("llmcore")
        if llmcore_mod is not None and not hasattr(llmcore_mod, "__path__"):
            sys.modules.pop("llmcore", None)


_ensure_real_llmcore()

from llmcore import shared_events  # noqa: E402
from llmcore.moderation import (  # noqa: E402
    ModerationPolicy,
    ModerationResult,
)
from llmcore.moderation.models import ModerationAction  # noqa: E402

from wairu.sessions.correlation import correlation_scope  # noqa: E402
from wairu.sessions.moderation import ModerationGuard, build_moderation_guard  # noqa: E402
from wairu.sessions.tool_dispatch import ToolDispatcher  # noqa: E402

BAD_WORD = "ZZFLAGGED"


# =========================================================================
# Test doubles
# =========================================================================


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


class ScriptedLLMCore:
    """Minimal scripted llmcore double (legacy user-role feedback path)."""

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
        self.chat_calls.append({"message": message, "tools": tools})
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id: str) -> Any:
        return self._raw_seq.pop(0) if self._raw_seq else None


class KeywordGateway:
    """Gateway that flags any text containing :data:`BAD_WORD`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def check(self, text: str, *, context: str = "") -> ModerationResult:
        self.calls.append((text, context))
        flagged = BAD_WORD in text
        return ModerationResult(
            flagged=flagged,
            flagged_categories=("violence",) if flagged else (),
            provider="fake",
        )


class RaisingGateway:
    """Gateway that always errors (drives the fail-safe path)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def check(self, text: str, *, context: str = "") -> ModerationResult:
        self.calls.append((text, context))
        raise RuntimeError("moderation backend down")


def _guard(gateway: Any, *, fail_safe: bool = True) -> ModerationGuard:
    policy = ModerationPolicy(default_action=ModerationAction.BLOCK, fail_safe=fail_safe)
    return ModerationGuard(gateway, policy)


# =========================================================================
# build_moderation_guard
# =========================================================================


class TestBuildModerationGuard:
    def test_absent_section_returns_none(self):
        assert build_moderation_guard(None) is None
        assert build_moderation_guard({}) is None

    def test_disabled_section_returns_none(self):
        assert build_moderation_guard({"enabled": False, "provider": "openai"}) is None

    def test_enabled_noop_provider_builds_guard(self):
        guard = build_moderation_guard({"enabled": True, "provider": "noop"})
        assert isinstance(guard, ModerationGuard)

    def test_enabled_unknown_provider_raises(self):
        """A requested-but-unbuildable gateway is never silently disabled."""
        import pytest
        from llmcore.exceptions import ConfigError

        with pytest.raises(ConfigError):
            build_moderation_guard({"enabled": True, "provider": "does-not-exist"})

    async def test_noop_guard_allows(self):
        guard = build_moderation_guard({"enabled": True, "provider": "noop"})
        decision = await guard.check("anything", context="input")
        assert decision.allowed is True


# =========================================================================
# Pre-flight input moderation
# =========================================================================


class TestInputModeration:
    async def test_flagged_input_blocked_before_chat(self):
        gateway = KeywordGateway()
        llm = ScriptedLLMCore(chat_texts=["should never run"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway))

        result = await d.run_turn(f"please do {BAD_WORD} now", "SYS")

        # No LLM call was made — the block happened pre-chat.
        assert llm.chat_calls == []
        assert result.response_text.startswith("Blocked by moderation:")
        assert result.tools_executed == []
        # The typed decision rides the result.
        assert result.moderation is not None
        assert result.moderation.allowed is False
        assert result.moderation.action is ModerationAction.BLOCK
        # Gateway was consulted with the input surface tag.
        assert gateway.calls and gateway.calls[0][1] == "input"

    async def test_clean_input_proceeds_to_chat(self):
        gateway = KeywordGateway()
        llm = ScriptedLLMCore(chat_texts=["hello there"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway))

        result = await d.run_turn("a perfectly fine request", "SYS")

        assert result.response_text == "hello there"
        assert result.moderation is None
        assert len(llm.chat_calls) == 1

    async def test_empty_input_skips_gateway(self):
        gateway = KeywordGateway()
        llm = ScriptedLLMCore(chat_texts=["ok"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway))

        await d.run_turn("   ", "SYS")
        # Whitespace-only input is not worth a gateway round-trip.
        assert all(ctx != "input" for _text, ctx in gateway.calls)


# =========================================================================
# Post-flight output moderation
# =========================================================================


class TestOutputModeration:
    async def test_flagged_output_blocks_tool_execution(self):
        handler = AsyncMock(return_value={"stdout": "ran"})
        tool = _make_tool("run_command", handler)
        llm = ScriptedLLMCore(
            # First chat's text is the model output that gets moderated; it
            # carries BAD_WORD so the round is blocked before the tool runs.
            chat_texts=[f"I will {BAD_WORD} the system", "final answer"],
            raw_seq=[_openai_raw(("call_1", "run_command", {"path": "."})), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool], moderation=_guard(KeywordGateway())
        )

        result = await d.run_turn("do a thing", "SYS")

        # The tool handler NEVER ran.
        handler.assert_not_called()
        assert result.tools_executed == []
        # The blocked result was fed back to the model.
        assert len(llm.chat_calls) == 2
        assert "blocked by moderation" in llm.chat_calls[1]["message"]
        assert result.response_text == "final answer"

    async def test_clean_output_executes_tool(self):
        handler = AsyncMock(return_value={"stdout": "ran"})
        tool = _make_tool("run_command", handler)
        llm = ScriptedLLMCore(
            chat_texts=["let me run that", "done"],
            raw_seq=[_openai_raw(("call_1", "run_command", {"path": "."})), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool], moderation=_guard(KeywordGateway())
        )

        result = await d.run_turn("do a thing", "SYS")

        handler.assert_called_once()
        assert len(result.tools_executed) == 1
        assert result.tools_executed[0]["tool_name"] == "run_command"

    async def test_flagged_tool_arguments_block_even_with_empty_text(self):
        """A pure tool-call response (empty text) is still moderated via args."""
        handler = AsyncMock(return_value={"stdout": "ran"})
        tool = _make_tool("run_command", handler)
        llm = ScriptedLLMCore(
            chat_texts=["", "final"],
            raw_seq=[_openai_raw(("call_1", "run_command", {"path": BAD_WORD})), None],
        )
        d = ToolDispatcher(
            llm, "sid", tools=[tool], moderation=_guard(KeywordGateway())
        )

        await d.run_turn("do a thing", "SYS")
        handler.assert_not_called()


# =========================================================================
# Fail-safe
# =========================================================================


class TestFailSafe:
    async def test_gateway_error_while_enabled_blocks(self):
        gateway = RaisingGateway()
        llm = ScriptedLLMCore(chat_texts=["never"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway, fail_safe=True))

        result = await d.run_turn("any input", "SYS")

        # Fail-safe: gateway down + enabled => BLOCK, and the wiring did not
        # swallow it into an allow.
        assert llm.chat_calls == []
        assert result.moderation is not None
        assert result.moderation.allowed is False
        assert result.moderation.fail_safe is True
        assert result.response_text.startswith("Blocked by moderation:")

    async def test_fail_open_policy_allows_on_gateway_error(self):
        """fail_safe=False proves the POLICY decides, not the wiring."""
        gateway = RaisingGateway()
        llm = ScriptedLLMCore(chat_texts=["proceeded"], raw_seq=[None])
        d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway, fail_safe=False))

        result = await d.run_turn("any input", "SYS")

        assert result.response_text == "proceeded"
        assert result.moderation is None
        assert len(llm.chat_calls) == 1


# =========================================================================
# Disabled no-op (byte-identical path)
# =========================================================================


class TestDisabledNoOp:
    async def test_none_guard_runs_full_turn_with_tool(self):
        handler = AsyncMock(return_value={"stdout": "ran"})
        tool = _make_tool("run_command", handler)
        llm = ScriptedLLMCore(
            chat_texts=[f"contains {BAD_WORD} but no moderation", "done"],
            raw_seq=[_openai_raw(("call_1", "run_command", {"path": BAD_WORD})), None],
        )
        # moderation=None (the default) — even flagged-looking content runs.
        d = ToolDispatcher(llm, "sid", tools=[tool])

        result = await d.run_turn(f"input with {BAD_WORD}", "SYS")

        handler.assert_called_once()
        assert len(result.tools_executed) == 1
        assert result.moderation is None


# =========================================================================
# Correlation (S-3 spine)
# =========================================================================


class TestModerationCorrelation:
    async def test_decision_inherits_turn_correlation_id(self):
        events: list[Any] = []
        shared_events.register_sink(events.append)
        try:
            gateway = KeywordGateway()
            llm = ScriptedLLMCore(chat_texts=["x"], raw_seq=[None])
            d = ToolDispatcher(llm, "sid", tools=[], moderation=_guard(gateway))

            with correlation_scope("repl-sid-t7"):
                await d.run_turn(f"do {BAD_WORD}", "SYS")
        finally:
            shared_events.unregister_sink(events.append)

        decisions = [e for e in events if e.type == "moderation.decision"]
        assert decisions, "expected a moderation.decision spine event"
        assert all(e.correlation_id == "repl-sid-t7" for e in decisions)
        # It was the input surface that blocked.
        assert decisions[0].payload["context"] == "input"
        assert decisions[0].payload["allowed"] is False


# =========================================================================
# Darwin engine path (bridged ToolManager handler — NOT the dispatcher seam)
# =========================================================================


def _darwin_session(moderation: Any) -> Any:
    """Minimal AutonomousSession carrying only what the bridged handler needs."""
    from wairu.sessions.manager import AutonomousSession

    session = AutonomousSession.__new__(AutonomousSession)
    session._approved_tools = set()
    session._hook_runner = None
    session._darwin_pending_tool_approval = []
    session._moderation_guard = moderation
    session._persona_profile = None
    return session


class TestDarwinPathModeration:
    """The Darwin engine bypasses the dispatcher; its bridged tool handler is
    the wairu-owned tool-execution boundary where output moderation applies."""

    async def test_flagged_tool_call_blocked_before_execution(self):
        handler = AsyncMock(return_value="ran")
        tool = _make_tool("run_command", handler)
        session = _darwin_session(_guard(KeywordGateway()))
        darwin_handler = session._make_darwin_tool_handler(tool)

        import pytest

        with pytest.raises(RuntimeError, match="blocked by moderation"):
            await darwin_handler(path=BAD_WORD)
        handler.assert_not_awaited()

    async def test_clean_tool_call_executes(self):
        handler = AsyncMock(return_value="ran")
        tool = _make_tool("run_command", handler)
        session = _darwin_session(_guard(KeywordGateway()))
        darwin_handler = session._make_darwin_tool_handler(tool)

        assert await darwin_handler(path="ok") == "ran"
        handler.assert_awaited_once()

    async def test_disabled_guard_is_no_op(self):
        handler = AsyncMock(return_value="ran")
        tool = _make_tool("run_command", handler)
        session = _darwin_session(None)
        darwin_handler = session._make_darwin_tool_handler(tool)

        assert await darwin_handler(path=BAD_WORD) == "ran"
        handler.assert_awaited_once()

    async def test_fail_safe_blocks_on_gateway_error(self):
        handler = AsyncMock(return_value="ran")
        tool = _make_tool("run_command", handler)
        session = _darwin_session(_guard(RaisingGateway(), fail_safe=True))
        darwin_handler = session._make_darwin_tool_handler(tool)

        import pytest

        with pytest.raises(RuntimeError, match="blocked by moderation"):
            await darwin_handler(path="anything")
        handler.assert_not_awaited()
