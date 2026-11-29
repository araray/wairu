# tests/unit/test_usage_tally.py
"""
F12 cost/usage slice — dispatcher usage accounting.

Covers:
- UsageTally accumulation (session + per-turn slices, cost, unmetered)
- format_usage_footer rendering
- BudgetWatcher / build_budget_watcher (fire-once semantics, 0=off)
- ToolDispatcher tally accumulation with MockLLMCore doubles that do and
  do not expose llmcore's chat_with_usage, including cost estimation via
  estimate_cost and the streamed-response introspection fallback.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from wairu.sessions.usage import (
    BudgetWatcher,
    UsageTally,
    WorkerSpendLimit,
    WorkerSpendStopped,
    build_budget_watcher,
    format_usage_footer,
)

def test_worker_spend_combines_one_preferred_amount_per_request():
    spend = WorkerSpendLimit(0.005)
    spend.record(0.002, 0.009)
    spend.record(0, 1)
    spend.require_next_request()
    spend.record(None, 0.003)
    with pytest.raises(WorkerSpendStopped, match="worker_cost_limit"):
        spend.require_next_request()


def test_worker_spend_refuses_the_next_request_if_the_amount_is_unknown():
    spend = WorkerSpendLimit(0.005)
    spend.record(float("nan"), None)
    with pytest.raises(WorkerSpendStopped, match="worker_cost_unavailable"):
        spend.require_next_request()

# =========================================================================
# UsageTally
# =========================================================================


class TestUsageTally:
    def test_starts_empty(self):
        tally = UsageTally()
        assert tally.total_tokens == 0
        assert tally.calls == 0
        assert tally.unmetered_calls == 0
        assert not tally.cost_available
        assert format_usage_footer(tally, 1) is None

    def test_record_call_accumulates_session_and_turn(self):
        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(100, 20)
        tally.record_call(50, 10, cost_usd=0.01)
        assert tally.input_tokens == 150
        assert tally.output_tokens == 30
        assert tally.total_tokens == 180
        assert tally.calls == 2
        assert tally.turn_calls == 2
        assert tally.turn_total_tokens == 180
        assert tally.cost_usd == pytest.approx(0.01)
        assert tally.priced_calls == 1
        assert tally.cost_available

    def test_begin_turn_resets_turn_slice_only(self):
        tally = UsageTally()
        tally.begin_turn()
        tally.record_call(100, 20, cost_usd=0.02)
        tally.begin_turn()
        assert tally.turns == 2
        assert tally.turn_calls == 0
        assert tally.turn_total_tokens == 0
        assert tally.turn_cost_usd == 0.0
        assert not tally.turn_cost_available
        # Session totals survive the turn boundary.
        assert tally.calls == 1
        assert tally.total_tokens == 120
        assert tally.cost_usd == pytest.approx(0.02)

    def test_unmetered_calls_counted_separately(self):
        tally = UsageTally()
        tally.begin_turn()
        tally.record_unmetered()
        assert tally.calls == 0
        assert tally.unmetered_calls == 1
        assert tally.turn_unmetered_calls == 1
        assert tally.total_tokens == 0

    def test_negative_counts_clamped(self):
        tally = UsageTally()
        tally.record_call(-5, -1)
        assert tally.input_tokens == 0
        assert tally.output_tokens == 0
        assert tally.calls == 1


# =========================================================================
# format_usage_footer
# =========================================================================


class TestFormatUsageFooter:
    def test_footer_without_cost(self):
        tally = UsageTally()
        tally.record_call(1234, 56)
        assert format_usage_footer(tally, 3) == "tokens: in 1,234 / out 56 · turn 3"

    def test_footer_with_cost(self):
        tally = UsageTally()
        tally.record_call(1000, 100, cost_usd=0.0123)
        footer = format_usage_footer(tally, 1)
        assert footer == "tokens: in 1,000 / out 100 · turn 1 · est $0.0123"

    def test_footer_suppressed_when_only_unmetered(self):
        tally = UsageTally()
        tally.record_unmetered()
        assert format_usage_footer(tally, 1) is None


# =========================================================================
# BudgetWatcher / build_budget_watcher
# =========================================================================


class TestBudgetWatcher:
    def test_token_warning_fires_once(self):
        watcher = BudgetWatcher(warn_tokens=100)
        tally = UsageTally()
        tally.record_call(40, 10)
        assert watcher.check(tally) == []
        tally.record_call(60, 10)  # total 120 >= 100
        warnings = watcher.check(tally)
        assert len(warnings) == 1
        assert "warn_tokens=100" in warnings[0]
        # Crossed further — but never warns again.
        tally.record_call(1000, 1000)
        assert watcher.check(tally) == []

    def test_usd_warning_fires_once_and_needs_pricing(self):
        watcher = BudgetWatcher(warn_usd=0.05)
        tally = UsageTally()
        tally.record_call(10, 10)  # unpriced — cost not computable
        assert watcher.check(tally) == []
        tally.record_call(10, 10, cost_usd=0.06)
        warnings = watcher.check(tally)
        assert len(warnings) == 1
        assert "$0.0600" in warnings[0]
        assert watcher.check(tally) == []

    def test_both_thresholds_can_fire_independently(self):
        watcher = BudgetWatcher(warn_tokens=10, warn_usd=0.01)
        tally = UsageTally()
        tally.record_call(20, 5, cost_usd=0.5)
        warnings = watcher.check(tally)
        assert len(warnings) == 2

    def test_build_returns_none_when_disabled(self):
        assert build_budget_watcher({}) is None
        assert build_budget_watcher({"warn_tokens": 0, "warn_usd": 0.0}) is None
        assert build_budget_watcher(None) is None
        assert build_budget_watcher({"warn_tokens": -5}) is None
        assert build_budget_watcher({"warn_tokens": "junk"}) is None

    def test_build_parses_thresholds(self):
        watcher = build_budget_watcher({"warn_tokens": 5000, "warn_usd": 1.5})
        assert watcher is not None
        assert watcher.warn_tokens == 5000
        assert watcher.warn_usd == pytest.approx(1.5)


# =========================================================================
# ToolDispatcher accumulation
# =========================================================================


class _ToolDef:
    """Minimal ToolDefinition stand-in for dispatcher tests."""

    def __init__(self, name: str = "run_command"):
        self.name = name
        self.description = "Run a command"
        self.parameters = {"command": {"type": "string"}}
        self.handler = AsyncMock(return_value={"stdout": "ok", "returncode": 0})
        self.requires_approval = False
        self.risk_level = "low"
        self.idempotent = False


def _usage(prompt: int, completion: int, provider: str = "mock", model: str = "m1") -> Any:
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        provider=provider,
        model=model,
    )


def _make_dispatcher(llm: Any):
    from wairu.sessions.tool_dispatch import ToolDispatcher

    return ToolDispatcher(llm, "usage-test", tools=[_ToolDef()])


class TestDispatcherUsageAccumulation:
    def test_media_provider_receipt_keeps_identity_without_inventing_units(self, make_mock_llmcore):
        from wairu.sessions.provider_tool_usage import read_tool_usage
        from wairu.sessions.tool_routes import (
            ToolRoute,
            capture_provider_tool_usage,
            provider_tool_scope,
            record_media_provider_call,
        )

        dispatcher = _make_dispatcher(make_mock_llmcore())
        with (
            provider_tool_scope(ToolRoute("office", "chat-model"), observe_usage=lambda tool, usage: (
                dispatcher._record_usage(usage, provider_tool=tool)
            )),
            capture_provider_tool_usage("generate_speech") as calls,
        ):
            record_media_provider_call("generate_speech", "fixture", SimpleNamespace(model="speech-model", data=b"audio"))
        body = {"result": {"tool_name": "generate_speech"}, "executed": True, "pending": None,
                "provider_tool_usage": {"version": 1, "calls": calls}}
        assert read_tool_usage(body) == ("generate_speech", [{
            "provider": "fixture", "configured_instance": "office", "model": "speech-model",
        }])
        assert dispatcher.usage_tally.unmetered_calls == 1
        with pytest.raises(ValueError, match="Invalid recorded provider tool usage"):
            read_tool_usage({**body, "executed": False})

    def test_provider_tool_usage_preserves_parent_message_and_route(self, make_mock_llmcore):
        dispatcher = _make_dispatcher(make_mock_llmcore())
        main = _usage(100, 20, provider="primary", model="parent-model")
        main.assistant_message_id = "parent-message"
        dispatcher._record_usage(main)
        auxiliary = _usage(40, 10, provider="secondary", model="search-model")
        auxiliary.assistant_message_id = "isolated-message"
        auxiliary.reported_cost_usd = 0.003
        dispatcher._record_usage(auxiliary, provider_tool="web_search")

        assert dispatcher._assistant_message_id == "parent-message"
        assert dispatcher.last_service == {"provider": "primary", "model": "parent-model"}
        assert dispatcher.usage_tally.total_tokens == 170
        assert dispatcher.usage_tally.provider_tools == {"web_search": 1}
        assert dispatcher.usage_tally.fee_calls == 1 and dispatcher.usage_tally.reported_fees_usd == 0.003

    @pytest.mark.asyncio
    async def test_without_usage_support_calls_are_unmetered(self, make_mock_llmcore):
        """conftest MockLLMCore has no chat_with_usage → plain chat path."""
        llm = make_mock_llmcore()
        dispatcher = _make_dispatcher(llm)

        result = await dispatcher.run_turn("do it", "system prompt")

        assert "GOAL_COMPLETE" in result.response_text
        assert len(result.tools_executed) == 1
        tally = dispatcher.usage_tally
        # Two chat() calls (tool call + feedback), neither metered.
        assert llm.call_count == 2
        assert tally.calls == 0
        assert tally.unmetered_calls == 2
        assert tally.turns == 1
        assert format_usage_footer(tally, 1) is None

    @pytest.mark.asyncio
    async def test_with_usage_support_tokens_accumulate(self, make_mock_llmcore):
        """A chat_with_usage-capable backend meters every non-streamed call."""

        class UsageMock(make_mock_llmcore):
            def __init__(self):
                super().__init__()
                self.usage_calls: list[dict[str, Any]] = []

            async def chat_with_usage(
                self, message: str = "", session_id: str = "", **kwargs: Any
            ) -> tuple[str, Any]:
                self.usage_calls.append(kwargs)
                text = await self.chat(message=message, session_id=session_id, **kwargs)
                return text, _usage(100, 20)

        llm = UsageMock()
        dispatcher = _make_dispatcher(llm)

        result = await dispatcher.run_turn("do it", "system prompt")

        assert "GOAL_COMPLETE" in result.response_text
        assert len(result.tools_executed) == 1
        # Both rounds went through chat_with_usage — tools composed fine.
        assert len(llm.usage_calls) == 2
        assert llm.usage_calls[0].get("tools")  # first call carried schemas
        tally = dispatcher.usage_tally
        assert tally.calls == 2
        assert tally.unmetered_calls == 0
        assert tally.input_tokens == 200
        assert tally.output_tokens == 40
        # MockLLMCore.estimate_cost reports pricing unavailable → unpriced.
        assert not tally.cost_available

    @pytest.mark.asyncio
    async def test_cost_accumulates_with_model_card_pricing(self, make_mock_llmcore):
        class PricedUsageMock(make_mock_llmcore):
            async def chat_with_usage(
                self, message: str = "", session_id: str = "", **kwargs: Any
            ) -> tuple[str, Any]:
                text = await self.chat(message=message, session_id=session_id, **kwargs)
                return text, _usage(1000, 100)

            def estimate_cost(self, **kwargs: Any) -> Any:
                assert kwargs["provider_name"] == "mock"
                assert kwargs["model_name"] == "m1"
                return SimpleNamespace(pricing_source="model_card", total_cost=0.01, currency="USD")

        dispatcher = _make_dispatcher(PricedUsageMock())
        await dispatcher.run_turn("do it", "system prompt")

        tally = dispatcher.usage_tally
        assert tally.calls == 2
        assert tally.cost_available
        assert tally.cost_usd == pytest.approx(0.02)
        assert tally.turn_cost_usd == pytest.approx(0.02)
        footer = format_usage_footer(tally, 1)
        assert footer == "tokens: in 2,000 / out 200 · turn 1 · est $0.0200"

    @pytest.mark.asyncio
    async def test_usage_shape_mismatch_degrades_to_plain_chat(self, make_mock_llmcore):
        """A backend whose chat_with_usage rejects kwargs falls back cleanly."""

        class BrokenUsageMock(make_mock_llmcore):
            async def chat_with_usage(self, message: str) -> tuple[str, Any]:
                raise AssertionError("binding should fail before the body runs")

        llm = BrokenUsageMock()
        dispatcher = _make_dispatcher(llm)

        result = await dispatcher.run_turn("do it", "system prompt")

        assert "GOAL_COMPLETE" in result.response_text
        assert llm.call_count == 2  # plain chat() served both rounds
        tally = dispatcher.usage_tally
        assert tally.calls == 0
        assert tally.unmetered_calls == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["envelope", "exception"])
    async def test_bad_usage_response_does_not_repeat_the_call(self, make_mock_llmcore, failure):
        """The usage method may already have dispatched a provider request."""

        class WeirdUsageMock(make_mock_llmcore):
            async def chat_with_usage(
                self, message: str = "", session_id: str = "", **kwargs: Any
            ) -> Any:
                await self.chat(message=message, session_id=session_id, **kwargs)
                if failure == "exception":
                    raise TypeError("invalid usage after dispatch")
                return object()

        llm = WeirdUsageMock()
        dispatcher = _make_dispatcher(llm)

        kind, message = (TypeError, "after dispatch") if failure == "exception" else (ValueError, "no usage result envelope")
        with pytest.raises(kind, match=message):
            await dispatcher.run_turn("do it", "system prompt")
        assert llm.call_count == 1

    @pytest.mark.asyncio
    async def test_streamed_response_usage_from_introspection_cache(self):
        """Streamed chats record usage via get_last_interaction_context_info."""

        async def _stream():
            for chunk in ("Hello", " world"):
                yield chunk

        class StreamingLLM:
            def __init__(self):
                self.details: Any = None

            async def chat(self, message: str = "", session_id: str = "", **kwargs: Any):
                if kwargs.get("stream"):
                    self.details = SimpleNamespace(
                        prompt_tokens=42,
                        completion_tokens=7,
                        provider="mock",
                        model="m1",
                    )
                    return _stream()
                return "plain"

            def get_last_raw_response(self, session_id: str = "") -> Any:
                return {"message": {"role": "assistant", "content": "Hello world"}}

            def get_last_interaction_context_info(self, session_id: str = "") -> Any:
                return self.details

        from wairu.sessions.tool_dispatch import ToolDispatcher

        dispatcher = ToolDispatcher(
            StreamingLLM(), "usage-stream", tools=None, on_token=lambda _t: None
        )
        result = await dispatcher.run_turn("hi", "system prompt")

        assert result.response_text == "Hello world"
        tally = dispatcher.usage_tally
        assert tally.calls == 1
        assert tally.input_tokens == 42
        assert tally.output_tokens == 7


# =========================================================================
# fly completion summary + AutonomousSession surface
# =========================================================================


class TestFlyUsageSurface:
    def test_display_completion_shows_tokens_row(self, capsys):
        from datetime import datetime, timezone

        from wairu.cli.commands.fly import _display_completion

        tally = UsageTally()
        tally.record_call(12345, 678)
        _display_completion(
            3,
            0.0,
            datetime.now(timezone.utc),
            usage=tally,
        )
        out = capsys.readouterr().out
        assert "Tokens (in/out)" in out
        assert "12,345 / 678" in out

    def test_display_completion_omits_tokens_without_usage(self, capsys):
        from datetime import datetime, timezone

        from wairu.cli.commands.fly import _display_completion

        _display_completion(3, 0.0, datetime.now(timezone.utc), usage=None)
        assert "Tokens (in/out)" not in capsys.readouterr().out
        # An unmetered-only tally is also omitted.
        _display_completion(3, 0.0, datetime.now(timezone.utc), usage=UsageTally())
        assert "Tokens (in/out)" not in capsys.readouterr().out

    @staticmethod
    def _autonomous_session():
        from unittest.mock import MagicMock

        from wairu.sessions.manager import AutonomousSession

        return AutonomousSession(
            session_id="usage-fly",
            goal="test goal",
            provider="mock",
            model="m1",
            max_iterations=1,
            max_cost_usd=1.0,
            deadline=None,
            manager=MagicMock(),
        )

    def test_get_usage_tally_reads_dispatcher(self):
        session = self._autonomous_session()
        assert session.get_usage_tally() is None  # no dispatcher wired

        tally = UsageTally()
        session._tool_dispatcher = SimpleNamespace(usage_tally=tally)
        assert session.get_usage_tally() is tally

        session._tool_dispatcher = SimpleNamespace(usage_tally=object())
        assert session.get_usage_tally() is None  # type-checked

    def test_log_budget_warnings_fires_once(self, caplog):
        import logging

        session = self._autonomous_session()
        tally = UsageTally()
        tally.record_call(150, 10)
        session._tool_dispatcher = SimpleNamespace(usage_tally=tally)
        session._budget_watcher = BudgetWatcher(warn_tokens=100)

        with caplog.at_level(logging.WARNING, logger="wairu.sessions.manager"):
            session._log_budget_warnings()
            session._log_budget_warnings()  # second check must not repeat

        warnings = [r for r in caplog.records if "Budget warning" in r.message]
        assert len(warnings) == 1
        assert "warn_tokens=100" in warnings[0].message

    def test_log_budget_warnings_noop_without_watcher(self, caplog):
        import logging

        session = self._autonomous_session()
        session._tool_dispatcher = SimpleNamespace(usage_tally=UsageTally())

        with caplog.at_level(logging.WARNING, logger="wairu.sessions.manager"):
            session._log_budget_warnings()

        assert not [r for r in caplog.records if "Budget warning" in r.message]
