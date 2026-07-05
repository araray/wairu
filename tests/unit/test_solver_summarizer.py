# tests/unit/test_solver_summarizer.py
"""
Tests for the DDS-03 objective-aware summarizer (C-2).

Covers:
    - DefaultObjectiveAwareSummarizer: llmcore-backed compression, the
      objective-aware abstractive path, and the truncation fallback when
      llmcore is unavailable or compression fails.
    - SummarizePolicy.from_config parsing.
    - Observation/objective helpers (observation_text_from_result,
      derive_objective_from_goal, estimate_tokens).
    - Proactive/Hybrid solver wiring: crossing the SummarizePolicy budget
      inserts exactly one summarize step; the step executes via the
      summarizer on the next before_iteration and the summary lands in
      solver state + prompt augmentation.
"""

from __future__ import annotations

import logging

import pytest

# =========================================================================
# DefaultObjectiveAwareSummarizer
# =========================================================================

_LONG_TEXT = "\n".join(
    f"Observation line {i}: the quick brown fox jumps over the lazy dog "
    f"while reading file /tmp/data_{i}.txt with checksum {i * 7919}."
    for i in range(200)
)


class _FakeLLMSummarizer:
    """Fake llmcore-protocol LLM summarizer recording its calls."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def summarize(self, text, max_tokens, objective=None):
        self.calls.append(
            {"text": text, "max_tokens": max_tokens, "objective": objective}
        )
        return "FAKE LLM SUMMARY"


class TestDefaultObjectiveAwareSummarizer:
    @pytest.mark.asyncio
    async def test_empty_text_returns_empty(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        summarizer = DefaultObjectiveAwareSummarizer()
        assert await summarizer.summarize("") == ""

    @pytest.mark.asyncio
    async def test_extractive_compression_reduces_text(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        summarizer = DefaultObjectiveAwareSummarizer()
        summary = await summarizer.summarize(
            _LONG_TEXT,
            strategy="extractive",
            max_tokens=100,
        )
        assert summary
        assert len(summary) < len(_LONG_TEXT)

    @pytest.mark.asyncio
    async def test_abstractive_without_provider_degrades_gracefully(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        # No llm_summarizer — llmcore's abstractive path falls back to
        # extractive internally; the call must still succeed.
        summarizer = DefaultObjectiveAwareSummarizer()
        summary = await summarizer.summarize(
            _LONG_TEXT,
            objective={"purpose": "test", "max_tokens": 100},
            strategy="abstractive",
            max_tokens=100,
        )
        assert summary
        assert len(summary) < len(_LONG_TEXT)

    @pytest.mark.asyncio
    async def test_abstractive_uses_llm_summarizer_with_objective(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        fake = _FakeLLMSummarizer()
        summarizer = DefaultObjectiveAwareSummarizer(llm_summarizer=fake)
        summary = await summarizer.summarize(
            _LONG_TEXT,
            objective={"purpose": "enable next step", "max_tokens": 100},
            strategy="abstractive",
            max_tokens=100,
        )
        assert "FAKE LLM SUMMARY" in summary
        assert len(fake.calls) == 1
        objective = fake.calls[0]["objective"]
        assert objective is not None
        assert objective.purpose == "enable next step"

    @pytest.mark.asyncio
    async def test_unknown_strategy_coerced_to_extractive(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        summarizer = DefaultObjectiveAwareSummarizer()
        summary = await summarizer.summarize(
            _LONG_TEXT,
            strategy="bogus-strategy",
            max_tokens=100,
        )
        assert summary
        assert len(summary) < len(_LONG_TEXT)

    @pytest.mark.asyncio
    async def test_fallback_truncation_when_llmcore_missing(self, monkeypatch, caplog):
        from wairu.solvers import summarizer as summarizer_mod

        monkeypatch.setattr(summarizer_mod, "_load_llmcore_compression", lambda: None)
        summarizer = summarizer_mod.DefaultObjectiveAwareSummarizer()

        with caplog.at_level(logging.WARNING, logger="wairu.solvers.summarizer"):
            summary = await summarizer.summarize(_LONG_TEXT, max_tokens=100)

        assert len(summary) < len(_LONG_TEXT)
        assert "truncated" in summary
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

        # Second call degrades silently (warn once per instance).
        with caplog.at_level(logging.WARNING, logger="wairu.solvers.summarizer"):
            await summarizer.summarize(_LONG_TEXT, max_tokens=100)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_fallback_truncation_when_compression_raises(self, monkeypatch):
        from wairu.solvers import summarizer as summarizer_mod

        class _BrokenCompressor:
            def __init__(self, **kwargs):
                raise RuntimeError("boom")

        class _FakeObjective:
            @classmethod
            def from_value(cls, value):
                return value

        monkeypatch.setattr(
            summarizer_mod,
            "_load_llmcore_compression",
            lambda: (_BrokenCompressor, _FakeObjective),
        )
        summarizer = summarizer_mod.DefaultObjectiveAwareSummarizer()
        summary = await summarizer.summarize(_LONG_TEXT, max_tokens=100)
        assert len(summary) < len(_LONG_TEXT)
        assert "truncated" in summary

    @pytest.mark.asyncio
    async def test_short_text_within_budget_returned_verbatim(self):
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        summarizer = DefaultObjectiveAwareSummarizer()
        text = "A short observation."
        assert await summarizer.summarize(text, max_tokens=2_000) == text


# =========================================================================
# SummarizePolicy.from_config
# =========================================================================


class TestSummarizePolicyFromConfig:
    def test_non_dict_yields_disabled_defaults(self):
        from wairu.solvers.base import SummarizePolicy

        policy = SummarizePolicy.from_config(None)
        assert policy == SummarizePolicy()
        assert policy.enabled is False

    def test_parses_all_keys(self):
        from wairu.solvers.base import SummarizePolicy

        policy = SummarizePolicy.from_config(
            {
                "enabled": True,
                "threshold_tokens": 10_000,
                "summary_max_tokens": 1_000,
                "strategy": "extractive",
            }
        )
        assert policy.enabled is True
        assert policy.threshold_tokens == 10_000
        assert policy.summary_max_tokens == 1_000
        assert policy.strategy == "extractive"

    def test_malformed_values_fall_back_to_defaults(self):
        from wairu.solvers.base import SummarizePolicy

        defaults = SummarizePolicy()
        policy = SummarizePolicy.from_config(
            {
                "enabled": True,
                "threshold_tokens": "not-a-number",
                "summary_max_tokens": -5,
            }
        )
        assert policy.enabled is True
        assert policy.threshold_tokens == defaults.threshold_tokens
        assert policy.summary_max_tokens == defaults.summary_max_tokens


# =========================================================================
# Helpers
# =========================================================================


class TestObservationHelpers:
    def test_observation_text_from_result(self):
        from wairu.solvers.summarizer import observation_text_from_result

        result = {
            "response": "final answer text",
            "tools_executed": [
                {"tool_name": "run_command", "success": True, "result": "stdout blob"},
                {"tool_name": "read_file", "success": False, "result": None, "error": "ENOENT"},
                "not-a-dict",
            ],
        }
        text = observation_text_from_result(result)
        assert "[run_command]\nstdout blob" in text
        assert "[read_file] error: ENOENT" in text
        assert "final answer text" in text

    def test_observation_text_empty_result(self):
        from wairu.solvers.summarizer import observation_text_from_result

        assert observation_text_from_result({}) == ""

    def test_estimate_tokens(self):
        from wairu.solvers.summarizer import estimate_tokens

        assert estimate_tokens("") == 0
        assert estimate_tokens("word " * 100) > 0

    def test_derive_objective_from_goal(self):
        from wairu.solvers.base import PlanStep, SolverState, SummarizePolicy
        from wairu.solvers.summarizer import derive_objective_from_goal

        state = SolverState(goal="fix the failing tests")
        step = PlanStep(index=1, description="Analyze findings")
        policy = SummarizePolicy(enabled=True, summary_max_tokens=1_234)

        objective = derive_objective_from_goal(state, step, policy)

        assert objective["purpose"] == "enable next step: Analyze findings"
        assert objective["max_tokens"] == 1_234
        assert objective["target_audience"] == "plan_step_2"
        assert any("fix the failing tests" in item for item in objective["preserve"])


# =========================================================================
# Solver wiring (proactive + hybrid)
# =========================================================================


class _FakeSolverSummarizer:
    """Fake ObjectiveAwareSummarizer recording calls."""

    def __init__(self, summary: str = "FAKE OBJECTIVE SUMMARY", fail: bool = False) -> None:
        self.summary = summary
        self.fail = fail
        self.calls: list[dict] = []

    async def summarize(self, text, *, objective=None, strategy="abstractive", max_tokens=2_000):
        self.calls.append(
            {
                "text": text,
                "objective": objective,
                "strategy": strategy,
                "max_tokens": max_tokens,
            }
        )
        if self.fail:
            raise RuntimeError("summarizer exploded")
        return self.summary


_SUMMARIZE_CONFIG = {
    "summarize": {
        "enabled": True,
        "threshold_tokens": 100,
        "summary_max_tokens": 50,
    }
}


def _big_action_result(chars: int = 4_000) -> dict:
    """Iteration result whose tool observation crosses a 100-token budget."""
    return {
        "iteration": 1,
        "phase": "act",
        "response": "read the file",
        "tools_executed": [
            {"tool_name": "read_file", "success": True, "result": "line of output\n" * (chars // 15)}
        ],
    }


class TestProactiveSummarizeWiring:
    """DDS-03 wiring: insertion in after_iteration, execution in before_iteration."""

    @pytest.fixture
    def fake_summarizer(self):
        return _FakeSolverSummarizer()

    @pytest.fixture
    def solver(self, fake_summarizer):
        from wairu.solvers.proactive import ProactiveSolver

        return ProactiveSolver(config=dict(_SUMMARIZE_CONFIG), summarizer=fake_summarizer)

    @pytest.mark.asyncio
    async def test_budget_crossing_inserts_exactly_one_summarize_step(self, solver):
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )

        decision = await solver.after_iteration(state, 1, _big_action_result())

        assert decision.metadata.get("summarize_step_inserted") is True
        kinds = [step.kind for step in state.plan]
        assert kinds == ["generic", "summarize", "generic"]
        assert state.plan[0].status == "done"
        assert state.plan[1].status == "active"
        assert state.plan[2].status == "pending"
        assert state.extra["last_observation"]

        # Dedup: a second oversized observation while a summarize step is
        # already active/pending must not insert another one.
        assert solver._maybe_queue_summarize(state, _big_action_result()) is False
        assert [step.kind for step in state.plan] == ["generic", "summarize", "generic"]

    @pytest.mark.asyncio
    async def test_below_threshold_does_not_insert(self, solver):
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read file", "Analyze"]}
        )
        small_result = {
            "iteration": 1,
            "phase": "act",
            "response": "ok",
            "tools_executed": [{"tool_name": "read_file", "success": True, "result": "tiny"}],
        }

        decision = await solver.after_iteration(state, 1, small_result)

        assert decision.metadata.get("summarize_step_inserted") is None
        assert all(step.kind == "generic" for step in state.plan)

    @pytest.mark.asyncio
    async def test_disabled_by_default(self, fake_summarizer):
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver(summarizer=fake_summarizer)
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )

        await solver.after_iteration(state, 1, _big_action_result())

        assert all(step.kind == "generic" for step in state.plan)
        assert fake_summarizer.calls == []

    @pytest.mark.asyncio
    async def test_summarize_step_executes_and_feeds_state(self, solver, fake_summarizer):
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )
        await solver.after_iteration(state, 1, _big_action_result())
        assert state.plan[1].kind == "summarize"

        decision = await solver.before_iteration(state, 2)

        # The fake summarizer ran once with the goal-derived objective.
        assert len(fake_summarizer.calls) == 1
        call = fake_summarizer.calls[0]
        assert "line of output" in call["text"]
        assert call["max_tokens"] == 50
        assert any("inspect the repo" in item for item in call["objective"]["preserve"])

        # Outcome landed in solver state + step trace.
        summarize_step = state.plan[1]
        assert summarize_step.status == "done"
        assert summarize_step.output["status"] == "ok"
        assert summarize_step.result_summary.startswith("FAKE OBJECTIVE SUMMARY")
        assert state.extra["last_observation"] == "FAKE OBJECTIVE SUMMARY"
        assert state.extra["last_observation_summary"] == "FAKE OBJECTIVE SUMMARY"

        # The next work step is active and the summary rides the prompt.
        assert state.active_step is not None
        assert state.active_step.description == "Analyze findings"
        assert "FAKE OBJECTIVE SUMMARY" in decision.prompt_augmentation
        assert "Analyze findings" in decision.prompt_augmentation

    @pytest.mark.asyncio
    async def test_summarizer_failure_skips_step_and_continues(self):
        from wairu.solvers.proactive import ProactiveSolver

        failing = _FakeSolverSummarizer(fail=True)
        solver = ProactiveSolver(config=dict(_SUMMARIZE_CONFIG), summarizer=failing)
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )
        await solver.after_iteration(state, 1, _big_action_result())

        decision = await solver.before_iteration(state, 2)

        summarize_step = state.plan[1]
        assert summarize_step.status == "skipped"
        assert summarize_step.output["status"] == "error"
        assert state.active_step is not None
        assert state.active_step.description == "Analyze findings"
        assert "FAKE OBJECTIVE SUMMARY" not in decision.prompt_augmentation

    @pytest.mark.asyncio
    async def test_summarize_step_without_source_is_skipped(self, solver):
        from wairu.solvers.base import SummarizePolicy

        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )
        state.advance_step("read complete")
        state.maybe_insert_summarize_step(
            observation_tokens=50_000,
            policy=SummarizePolicy(enabled=True, threshold_tokens=100),
        )
        # No state.extra["last_observation"] was stored.

        decision = await solver.before_iteration(state, 2)

        assert state.plan[1].status == "skipped"
        assert state.active_step is not None
        assert state.active_step.description == "Analyze findings"
        assert decision.action.value == "continue"

    @pytest.mark.asyncio
    async def test_default_summarizer_created_lazily(self):
        from wairu.solvers.proactive import ProactiveSolver
        from wairu.solvers.summarizer import DefaultObjectiveAwareSummarizer

        solver = ProactiveSolver(config=dict(_SUMMARIZE_CONFIG))
        assert isinstance(solver._get_summarizer(), DefaultObjectiveAwareSummarizer)


class TestHybridSummarizeWiring:
    """The hybrid solver delegates DDS-03 to its proactive leg."""

    @pytest.mark.asyncio
    async def test_hybrid_inserts_and_executes_summarize_step(self):
        from wairu.solvers.hybrid import HybridSolver

        fake = _FakeSolverSummarizer()
        solver = HybridSolver(config=dict(_SUMMARIZE_CONFIG), summarizer=fake)
        state = await solver.prepare(
            "inspect the repo", context={"plan": ["Read big file", "Analyze findings"]}
        )

        decision = await solver.after_iteration(state, 1, _big_action_result())
        assert decision.metadata.get("summarize_step_inserted") is True
        assert [step.kind for step in state.plan] == ["generic", "summarize", "generic"]

        decision = await solver.before_iteration(state, 2)
        assert len(fake.calls) == 1
        assert state.plan[1].status == "done"
        assert "FAKE OBJECTIVE SUMMARY" in decision.prompt_augmentation
        assert state.extra["last_observation_summary"] == "FAKE OBJECTIVE SUMMARY"
