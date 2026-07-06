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
"""

from __future__ import annotations

from dataclasses import dataclass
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

        assert result["phase"] == "stub"
        assert result["correlation_id"] == "fly-corr-test-i1"
