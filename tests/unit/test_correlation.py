# tests/unit/test_correlation.py
"""
S-3: correlation ids end-to-end — wairu wiring tests.

Covers:
- correlation_scope: activates/restores the llmcore shared_events
  correlation id; degrades to a pure no-op without the spine.
- REPL turns: events emitted during a mocked turn carry the turn's
  correlation id (repl-<session>-t<n>).
- Fly iterations: events emitted during a mocked run_iteration carry the
  iteration's correlation id (fly-<session>-i<n>) and the result dict
  records it.
- No-llmcore-support path: everything still works as a no-op.
- Cost attribution: record_attribution / cost_summary_by_correlation
  round-trips through llmcore's in-memory CostTracker; the dispatcher
  attributes metered calls; fly and /cost surface the totals.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from wairu.sessions import correlation
from wairu.sessions.correlation import correlation_scope

shared_events = pytest.importorskip("llmcore.shared_events")


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def spine_events():
    """Register a fake sink on the shared event spine; yields captured events."""
    events: list[Any] = []
    sink = events.append
    shared_events.register_sink(sink)
    try:
        yield events
    finally:
        shared_events.unregister_sink(sink)


@dataclass
class ToolDefinition:
    """Stub matching wairu.plugins.base.ToolDefinition."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Any
    requires_approval: bool = False
    risk_level: str = "low"


def _emitting(llm: Any) -> Any:
    """Wrap ``llm.chat`` so every call emits one spine event."""
    orig_chat = llm.chat

    async def chat(*args: Any, **kwargs: Any) -> Any:
        shared_events.emit(shared_events.new_event("llmcore", "test.chat", {}))
        return await orig_chat(*args, **kwargs)

    llm.chat = chat
    return llm


def _build_fly_session(llm: Any) -> Any:
    """Build a minimal AutonomousSession wired to a mock llmcore."""
    from wairu.sessions.manager import AutonomousSession

    mgr = MagicMock()
    mgr._data_dir = MagicMock()

    session = AutonomousSession(
        session_id="corr-test",
        goal="Correlate all the things",
        provider="ollama",
        model="test-model",
        max_iterations=5,
        max_cost_usd=1.0,
        deadline=None,
        manager=mgr,
    )
    session._llmcore = llm
    registry = MagicMock()
    registry.get_all_tools.return_value = []
    session._plugin_registry = registry
    session._escalation_manager = None
    return session


def _build_repl_session() -> Any:
    """Build a minimal REPLSession (no initialize()) on the plain-chat path."""
    from wairu.repl.session import REPLSession

    return REPLSession(session_id="corr-repl", enable_tui=False)


class _EmittingChatBackend:
    """Plain-chat llmcore double: every chat() emits one spine event."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, message: str = "", session_id: str = "", **kwargs: Any) -> str:
        self.calls += 1
        shared_events.emit(shared_events.new_event("llmcore", "test.chat", {}))
        return "hello back"


# ---------------------------------------------------------------------------
# correlation_scope unit behavior
# ---------------------------------------------------------------------------


class TestCorrelationScope:
    def test_scope_activates_and_restores_spine_id(self):
        assert shared_events.get_correlation_id() is None
        with correlation_scope("corr-outer") as cid:
            assert cid == "corr-outer"
            assert shared_events.get_correlation_id() == "corr-outer"
            with correlation_scope("corr-inner"):
                assert shared_events.get_correlation_id() == "corr-inner"
            assert shared_events.get_correlation_id() == "corr-outer"
        assert shared_events.get_correlation_id() is None

    def test_scope_generates_id_when_none_given(self):
        with correlation_scope() as cid:
            assert cid.startswith("wairu-")
            assert shared_events.get_correlation_id() == cid

    def test_scope_restores_on_exception(self):
        with pytest.raises(RuntimeError):
            with correlation_scope("corr-boom"):
                raise RuntimeError("boom")
        assert shared_events.get_correlation_id() is None

    def test_new_correlation_id_prefix(self):
        assert correlation.new_correlation_id("fly").startswith("fly-")

    def test_current_correlation_id_reads_ambient(self):
        assert correlation.current_correlation_id() is None
        with correlation_scope("corr-here"):
            assert correlation.current_correlation_id() == "corr-here"

    def test_scope_is_noop_without_spine(self, monkeypatch):
        """Older llmcore (no shared_events) → scope degrades to a no-op."""
        monkeypatch.setattr(correlation, "_spine", None)
        with correlation_scope("corr-nolib") as cid:
            assert cid == "corr-nolib"
            # Nothing was activated anywhere.
            assert shared_events.get_correlation_id() is None
            assert correlation.current_correlation_id() is None


# ---------------------------------------------------------------------------
# REPL turn correlation
# ---------------------------------------------------------------------------


class TestReplTurnCorrelation:
    @pytest.mark.asyncio
    async def test_turn_events_carry_turn_correlation_id(self, spine_events):
        session = _build_repl_session()
        backend = _EmittingChatBackend()
        session._llmcore = backend

        await session._chat("hello")

        assert backend.calls == 1
        emitted = [e for e in spine_events if e.type == "test.chat"]
        assert len(emitted) == 1
        assert emitted[0].correlation_id == "repl-corr-repl-t1"
        assert session._turn_correlation_ids == {1: "repl-corr-repl-t1"}

    @pytest.mark.asyncio
    async def test_each_turn_gets_its_own_id(self, spine_events):
        session = _build_repl_session()
        session._llmcore = _EmittingChatBackend()

        await session._chat("one")
        await session._chat("two")

        ids = [e.correlation_id for e in spine_events if e.type == "test.chat"]
        assert ids == ["repl-corr-repl-t1", "repl-corr-repl-t2"]

    @pytest.mark.asyncio
    async def test_turn_without_spine_is_noop(self, monkeypatch, spine_events):
        """No-llmcore-support path: the turn still completes, nothing breaks."""
        monkeypatch.setattr(correlation, "_spine", None)
        session = _build_repl_session()
        backend = _EmittingChatBackend()
        session._llmcore = backend

        await session._chat("hello")

        assert backend.calls == 1
        # The scope never touched the real spine, so the event carries no id.
        emitted = [e for e in spine_events if e.type == "test.chat"]
        assert emitted[0].correlation_id is None
        # The turn id is still tracked wairu-side.
        assert session._turn_correlation_ids == {1: "repl-corr-repl-t1"}


# ---------------------------------------------------------------------------
# Fly iteration correlation
# ---------------------------------------------------------------------------


class TestFlyIterationCorrelation:
    @pytest.mark.asyncio
    async def test_iteration_events_carry_iteration_correlation_id(
        self, spine_events, make_mock_llmcore
    ):
        llm = _emitting(make_mock_llmcore(final_text="done. GOAL_COMPLETE"))
        session = _build_fly_session(llm)

        result = await session.run_iteration()

        assert result["correlation_id"] == "fly-corr-test-i1"
        emitted = [e for e in spine_events if e.type == "test.chat"]
        assert emitted, "mocked chat should have emitted at least one event"
        assert {e.correlation_id for e in emitted} == {"fly-corr-test-i1"}

    @pytest.mark.asyncio
    async def test_each_iteration_gets_its_own_id(self, spine_events, make_mock_llmcore):
        llm = _emitting(make_mock_llmcore(final_text="working..."))
        session = _build_fly_session(llm)

        first = await session.run_iteration()
        second = await session.run_iteration()

        assert first["correlation_id"] == "fly-corr-test-i1"
        assert second["correlation_id"] == "fly-corr-test-i2"
        ids = [e.correlation_id for e in spine_events if e.type == "test.chat"]
        assert ids[0] == "fly-corr-test-i1"
        assert ids[-1] == "fly-corr-test-i2"

    @pytest.mark.asyncio
    async def test_tool_execution_shares_the_iteration_id(
        self, spine_events, make_mock_llmcore
    ):
        """Events emitted from INSIDE a tool handler carry the iteration id."""
        seen: list[str | None] = []

        async def handler(**kwargs: Any) -> dict[str, Any]:
            seen.append(shared_events.get_correlation_id())
            return {"ok": True}

        tool = ToolDefinition(
            name="probe",
            description="Records the ambient correlation id",
            parameters={},
            handler=handler,
        )
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "probe", "arguments": {}}}],
            }
        }
        llm = make_mock_llmcore(tool_call_response=raw, final_text="done. GOAL_COMPLETE")
        session = _build_fly_session(llm)
        session._plugin_registry.get_all_tools.return_value = [tool]

        await session.run_iteration()

        assert seen == ["fly-corr-test-i1"]

    @pytest.mark.asyncio
    async def test_stub_iteration_without_spine_is_noop(self, monkeypatch):
        """No llmcore at all: run_iteration still works, id still recorded."""
        monkeypatch.setattr(correlation, "_spine", None)
        session = _build_fly_session(None)
        session._llmcore = None

        result = await session.run_iteration()

        assert result["phase"] == "error"
        assert result["correlation_id"] == "fly-corr-test-i1"


# ---------------------------------------------------------------------------
# Cost attribution (S-3 part 2)
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_tracker(monkeypatch):
    """Reset the module-level attribution tracker to a fresh in-memory one."""
    monkeypatch.setattr(correlation, "_tracker", correlation._TRACKER_UNSET)


class TestCostAttribution:
    def test_roundtrip_by_correlation_id(self, fresh_tracker):
        with correlation_scope("corr-a"):
            correlation.record_attribution(
                provider="openai",
                model="gpt-4o",
                input_tokens=1000,
                output_tokens=500,
                session_id="s1",
            )
        with correlation_scope("corr-b"):
            correlation.record_attribution(
                provider="openai",
                model="gpt-4o",
                input_tokens=200,
                output_tokens=100,
            )

        summary = correlation.cost_summary_by_correlation()
        assert summary["corr-a"]["call_count"] == 1
        assert summary["corr-a"]["total_tokens"] == 1500
        assert summary["corr-a"]["total_cost_usd"] > 0
        assert summary["corr-b"]["total_tokens"] == 300

    def test_noop_without_active_correlation_id(self, fresh_tracker):
        correlation.record_attribution(
            provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5
        )
        assert correlation.cost_summary_by_correlation() == {}

    def test_noop_without_s3_capable_llmcore(self, monkeypatch):
        """Older llmcore (no summary_by_correlation) → everything no-ops."""
        monkeypatch.setattr(correlation, "_tracker", None)
        with correlation_scope("corr-x"):
            correlation.record_attribution(
                provider="p", model="m", input_tokens=1, output_tokens=1
            )
        assert correlation.cost_summary_by_correlation() == {}

    def test_dispatcher_metered_call_is_attributed(self, fresh_tracker, make_mock_llmcore):
        """ToolDispatcher._record_usage feeds the correlation tracker."""
        from wairu.sessions.tool_dispatch import ToolDispatcher

        dispatcher = ToolDispatcher(
            make_mock_llmcore(), "sess-1", provider="openai", model="gpt-4o"
        )
        usage = SimpleNamespace(
            prompt_tokens=100, completion_tokens=50, provider="openai", model="gpt-4o"
        )
        with correlation_scope("corr-disp"):
            dispatcher._record_usage(usage)

        summary = correlation.cost_summary_by_correlation()
        assert summary["corr-disp"]["call_count"] == 1
        assert summary["corr-disp"]["total_tokens"] == 150

    def test_dispatcher_unmetered_call_is_not_attributed(
        self, fresh_tracker, make_mock_llmcore
    ):
        from wairu.sessions.tool_dispatch import ToolDispatcher

        dispatcher = ToolDispatcher(make_mock_llmcore(), "sess-1")
        with correlation_scope("corr-disp"):
            dispatcher._record_usage(SimpleNamespace(prompt_tokens=None, completion_tokens=None))

        assert correlation.cost_summary_by_correlation() == {}


class TestFlyAttributionSurfacing:
    def test_iteration_lines_join_results_to_summary(self, fresh_tracker):
        from wairu.cli.commands.fly import _iteration_attribution_lines

        with correlation_scope("fly-s-i1"):
            correlation.record_attribution(
                provider="openai", model="gpt-4o", input_tokens=1000, output_tokens=500
            )

        lines = _iteration_attribution_lines(
            [
                {"iteration": 1, "correlation_id": "fly-s-i1"},
                {"iteration": 2, "correlation_id": "fly-s-i2"},  # no data → no line
                {"iteration": 3},  # no id → no line
            ]
        )
        assert len(lines) == 1
        assert lines[0].startswith("Iteration 1: 1 call(s)")
        assert "1,500 tokens" in lines[0]

    def test_iteration_lines_empty_without_tracker(self, monkeypatch):
        from wairu.cli.commands.fly import _iteration_attribution_lines

        monkeypatch.setattr(correlation, "_tracker", None)
        assert _iteration_attribution_lines([{"iteration": 1, "correlation_id": "x"}]) == []

    def test_display_completion_shows_lines_only_when_present(self, capsys):
        from datetime import datetime, timezone

        from wairu.cli.commands.fly import _display_completion

        _display_completion(
            1,
            0.01,
            datetime.now(timezone.utc),
            attribution_lines=["Iteration 1: 2 call(s) · 1,500 tokens · $0.0100"],
        )
        out = capsys.readouterr().out
        assert "Per-iteration cost" in out
        assert "Iteration 1: 2 call(s)" in out

        _display_completion(1, 0.01, datetime.now(timezone.utc), attribution_lines=[])
        assert "Per-iteration cost" not in capsys.readouterr().out


class TestCostCommandAttributionLine:
    @staticmethod
    def _handler(session_extra: dict[str, Any]) -> Any:
        from wairu.repl.commands import REPLCommandHandler

        session = MagicMock()
        session.get_session_info.return_value = {
            "session_id": "s",
            "turn_count": 2,
            "tokens_used": 0,
            "provider": "mock",
            "model": "mock-model",
        }
        session._llmcore = None
        for key, value in session_extra.items():
            setattr(session, key, value)
        return REPLCommandHandler(session)

    @pytest.mark.asyncio
    async def test_cost_shows_attributed_turn_line(self, fresh_tracker, capsys):
        with correlation_scope("repl-s-t2"):
            correlation.record_attribution(
                provider="openai", model="gpt-4o", input_tokens=100, output_tokens=50
            )
        handler = self._handler({"_turn_correlation_ids": {1: "repl-s-t1", 2: "repl-s-t2"}})

        assert await handler.handle("/cost") is True
        out = capsys.readouterr().out
        assert "Turn 2 — attributed" in out
        assert "150 tokens" in out

    @pytest.mark.asyncio
    async def test_cost_omits_line_without_attribution_data(self, fresh_tracker, capsys):
        handler = self._handler({"_turn_correlation_ids": {1: "repl-s-t1"}})

        assert await handler.handle("/cost") is True
        assert "attributed" not in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_cost_tolerates_mock_session_without_turn_ids(self, fresh_tracker, capsys):
        """MagicMock _turn_correlation_ids (not a dict) degrades to no row."""
        handler = self._handler({})

        assert await handler.handle("/cost") is True
        assert "attributed" not in capsys.readouterr().out
