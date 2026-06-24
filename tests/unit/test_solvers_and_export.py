# tests/unit/test_solvers_and_export.py
"""
Tests for Wairu Solver Strategies and Session Export.

Covers:
    - SolverState / PlanStep data structures
    - ReactiveSolver lifecycle and decision-making
    - ProactiveSolver plan management and replanning
    - HybridSolver mode switching
    - create_solver factory
    - SessionExporter (Markdown, JSON, Text)
    - IterationRecord / SessionTranscript
    - create_transcript_from_session helper
"""

import json
from dataclasses import asdict
from unittest.mock import MagicMock, patch

import pytest

# =========================================================================
# Solver Base Tests
# =========================================================================


class TestSolverState:
    """Test SolverState data structure and plan helpers."""

    def test_initial_state(self):
        from wairu.solvers.base import SolverAction, SolverState

        state = SolverState(goal="test goal")
        assert state.goal == "test goal"
        assert state.plan == []
        assert state.current_step_index == -1
        assert state.iteration_count == 0
        assert state.failure_count == 0
        assert state.total_failures == 0
        assert state.last_action == SolverAction.CONTINUE
        assert state.active_step is None
        assert state.plan_progress == 0.0
        assert state.remaining_steps == []

    def test_set_plan(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["Step A", "Step B", "Step C"])

        assert len(state.plan) == 3
        assert state.plan[0].description == "Step A"
        assert state.plan[0].status == "active"
        assert state.plan[1].status == "pending"
        assert state.plan[2].status == "pending"
        assert state.current_step_index == 0
        assert state.active_step is not None
        assert state.active_step.description == "Step A"
        assert all(step.planned_input is None for step in state.plan)
        assert all(step.resolved_context is None for step in state.plan)
        assert all(step.output is None for step in state.plan)
        assert all(step.kind == "generic" for step in state.plan)

    def test_set_plan_typed(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan_typed(
            [
                {
                    "description": "Read config",
                    "kind": "summarize",
                    "planned_input": {
                        "tool_name": "read_file",
                        "path": "~/.wairu/config.toml",
                    },
                },
                {"description": "Parse TOML"},
            ]
        )

        assert len(state.plan) == 2
        assert state.plan[0].status == "active"
        assert state.plan[0].planned_input == {
            "tool_name": "read_file",
            "path": "~/.wairu/config.toml",
        }
        assert state.plan[0].kind == "summarize"
        assert state.plan[1].kind == "generic"
        assert state.plan[1].planned_input is None
        assert state.current_step_index == 0

    def test_record_step_execution(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["A"])

        state.record_step_execution(
            resolved_context={"path": "/home/araray/.wairu/config.toml"},
            output={"status": "ok", "bytes_read": 1523},
        )

        assert state.plan[0].resolved_context == {"path": "/home/araray/.wairu/config.toml"}
        assert state.plan[0].output == {"status": "ok", "bytes_read": 1523}

    def test_record_step_execution_without_active_step_is_noop(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")

        state.record_step_execution(
            resolved_context={"path": "/tmp/x"},
            output={"status": "ok"},
        )

        assert state.plan == []

    def test_advance_step(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["A", "B", "C"])

        # Advance from A to B
        next_step = state.advance_step("A completed")
        assert next_step is not None
        assert next_step.description == "B"
        assert state.plan[0].status == "done"
        assert state.plan[0].result_summary == "A completed"
        assert state.plan[1].status == "active"

        # Advance from B to C
        next_step = state.advance_step("B done")
        assert next_step is not None
        assert next_step.description == "C"

        # Advance from C — no more steps
        next_step = state.advance_step("C done")
        assert next_step is None
        assert state.current_step_index == -1

    def test_plan_progress(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["A", "B", "C", "D"])

        assert state.plan_progress == 0.0

        state.advance_step("done")
        assert state.plan_progress == pytest.approx(0.25)

        state.advance_step("done")
        assert state.plan_progress == pytest.approx(0.5)

    def test_fail_step(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["A", "B"])

        state.fail_step("error occurred")
        assert state.plan[0].status == "failed"
        assert state.plan[0].result_summary == "error occurred"

    def test_remaining_steps(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["A", "B", "C"])

        assert len(state.remaining_steps) == 3  # active + 2 pending

        state.advance_step()
        assert len(state.remaining_steps) == 2

    def test_empty_plan_progress(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        assert state.plan_progress == 0.0


class TestPlanStep:
    """Test PlanStep data structure."""

    def test_creation(self):
        from wairu.solvers.base import PlanStep

        step = PlanStep(index=0, description="Do something")
        assert step.index == 0
        assert step.description == "Do something"
        assert step.status == "pending"
        assert step.result_summary == ""
        assert step.planned_input is None
        assert step.resolved_context is None
        assert step.output is None
        assert step.kind == "generic"

    def test_trace_fields_are_json_serializable(self):
        from wairu.solvers.base import PlanStep

        step = PlanStep(
            index=0,
            description="Read config",
            planned_input={"tool_name": "read_file", "path": "~/.wairu/config.toml"},
            resolved_context={"path": "/home/araray/.wairu/config.toml"},
            output={"status": "ok", "bytes_read": 1523},
        )

        payload = json.loads(json.dumps(asdict(step)))

        assert payload["planned_input"] == {
            "tool_name": "read_file",
            "path": "~/.wairu/config.toml",
        }
        assert payload["resolved_context"] == {"path": "/home/araray/.wairu/config.toml"}
        assert payload["output"] == {"status": "ok", "bytes_read": 1523}


class TestSummarizePlanSteps:
    """Test objective-aware summarize step helpers."""

    def test_make_summarize_step(self):
        from wairu.solvers.base import make_summarize_step

        step = make_summarize_step(
            index=1,
            source_ref="@last_observation",
            summary_objective={"purpose": "enable next step", "max_tokens": 500},
            strategy="extractive",
            next_step_index=2,
        )

        assert step.index == 1
        assert step.kind == "summarize"
        assert step.status == "pending"
        assert step.planned_input == {
            "source_ref": "@last_observation",
            "summary_objective": {"purpose": "enable next step", "max_tokens": 500},
            "summarizer_strategy": "extractive",
            "next_step_index": 2,
        }

    def test_maybe_insert_summarize_step_disabled_by_default(self):
        from wairu.solvers.base import SolverState

        state = SolverState(goal="test")
        state.set_plan(["Read large file", "Analyze findings"])

        inserted = state.maybe_insert_summarize_step(observation_tokens=50_000)

        assert inserted is False
        assert [step.kind for step in state.plan] == ["generic", "generic"]
        assert state.current_step_index == 0

    def test_maybe_insert_summarize_step_before_active_next_step(self):
        from wairu.solvers.base import SolverState, SummarizePolicy

        state = SolverState(goal="test")
        state.set_plan(["Read large file", "Analyze findings"])
        state.advance_step("read complete")

        inserted = state.maybe_insert_summarize_step(
            observation_tokens=50_000,
            policy=SummarizePolicy(
                enabled=True,
                threshold_tokens=40_000,
                summary_max_tokens=4_000,
            ),
        )

        assert inserted is True
        assert [step.index for step in state.plan] == [0, 1, 2]
        assert state.plan[1].kind == "summarize"
        assert state.plan[1].status == "active"
        assert state.current_step_index == 1
        assert state.plan[2].description == "Analyze findings"
        assert state.plan[2].status == "pending"
        assert state.plan[1].planned_input == {
            "source_ref": "@last_observation",
            "summary_objective": {
                "purpose": "enable next step: Analyze findings",
                "target_audience": "plan_step_2",
                "max_tokens": 4_000,
            },
            "summarizer_strategy": "abstractive",
            "next_step_index": 2,
        }

    def test_maybe_insert_summarize_step_avoids_duplicate_active_summary(self):
        from wairu.solvers.base import SolverState, SummarizePolicy

        policy = SummarizePolicy(enabled=True, threshold_tokens=40_000)
        state = SolverState(goal="test")
        state.set_plan(["Read large file", "Analyze findings"])
        state.advance_step("read complete")

        assert state.maybe_insert_summarize_step(50_000, policy) is True
        assert state.maybe_insert_summarize_step(50_000, policy) is False
        assert [step.kind for step in state.plan] == ["generic", "summarize", "generic"]


class TestSolverDecision:
    """Test SolverDecision data structure."""

    def test_defaults(self):
        from wairu.solvers.base import SolverAction, SolverDecision

        d = SolverDecision()
        assert d.action == SolverAction.CONTINUE
        assert d.prompt_augmentation == ""
        assert d.reason == ""
        assert d.confidence == 1.0
        assert d.metadata == {}

    def test_custom(self):
        from wairu.solvers.base import SolverAction, SolverDecision

        d = SolverDecision(
            action=SolverAction.REPLAN,
            reason="plan stale",
            confidence=0.6,
        )
        assert d.action == SolverAction.REPLAN
        assert d.reason == "plan stale"


# =========================================================================
# ReactiveSolver Tests
# =========================================================================


class TestReactiveSolver:
    """Test ReactiveSolver strategy."""

    @pytest.fixture
    def solver(self):
        from wairu.solvers.reactive import ReactiveSolver

        return ReactiveSolver()

    async def test_prepare(self, solver):
        state = await solver.prepare("Fix tests")
        assert state.goal == "Fix tests"
        assert state.plan == []  # Reactive has no plan
        assert solver.state is not None

    async def test_mode(self, solver):
        from wairu.solvers.base import SolverMode

        assert solver.mode == SolverMode.REACTIVE

    async def test_before_iteration_clean(self, solver):
        state = await solver.prepare("test")
        decision = await solver.before_iteration(state, iteration=1)
        assert decision.action.value == "continue"
        assert decision.prompt_augmentation == ""

    async def test_before_iteration_with_failures(self, solver):
        state = await solver.prepare("test")
        state.failure_count = 2
        decision = await solver.before_iteration(state, iteration=3)
        assert "2 consecutive" in decision.prompt_augmentation

    async def test_after_iteration_normal(self, solver):
        state = await solver.prepare("test")
        result = {"iteration": 1, "phase": "think", "response": "working on it"}

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"
        assert state.failure_count == 0

    async def test_after_iteration_goal_complete(self, solver):
        state = await solver.prepare("test")
        result = {"iteration": 1, "goal_complete": True, "response": "done"}

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "complete"

    async def test_after_iteration_completion_keyword(self, solver):
        state = await solver.prepare("test")
        result = {"iteration": 1, "response": "GOAL_COMPLETE the work is done", "phase": "think"}

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "complete"
        assert "Parsed GOAL_COMPLETE" in decision.reason

    async def test_after_iteration_ignores_completion_signal_inside_think(self, solver):
        state = await solver.prepare("test")
        result = {
            "iteration": 1,
            "response": (
                "<think>I should say GOAL_COMPLETE when done, but I am not done.</think>\n"
                "Still inspecting files."
            ),
            "phase": "think",
        }

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"

    async def test_after_iteration_escalation_flag(self, solver):
        state = await solver.prepare("test")
        result = {
            "iteration": 1,
            "needs_escalation": True,
            "escalation_message": "need help",
            "response": "stuck",
        }

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "escalate"

    async def test_after_iteration_escalation_keyword(self, solver):
        state = await solver.prepare("test")
        result = {"iteration": 1, "response": "I NEEDS_ESCALATION: for this", "phase": "think"}

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "escalate"
        assert decision.reason == "for this"

    async def test_after_iteration_ignores_escalation_signal_inside_think(self, solver):
        state = await solver.prepare("test")
        result = {
            "iteration": 1,
            "response": (
                "<think>If blocked, I should say NEEDS_ESCALATION.</think>\n"
                "Trying the next command."
            ),
            "phase": "think",
        }

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"

    async def test_after_iteration_marker_substrings_do_not_trigger(self, solver):
        state = await solver.prepare("test")
        result = {
            "iteration": 1,
            "response": "This is NOT_GOAL_COMPLETE and NEEDS_ESCALATION_PENDING",
            "phase": "think",
        }

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"

    async def test_after_iteration_error_tracking(self, solver):
        state = await solver.prepare("test")

        # First error
        result = {"iteration": 1, "phase": "error", "response": None}
        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"
        assert state.failure_count == 1

        # Second error
        decision = await solver.after_iteration(state, 2, result)
        assert state.failure_count == 2

    async def test_after_iteration_consecutive_failures_escalate(self, solver):
        state = await solver.prepare("test")
        result = {"iteration": 1, "phase": "error", "response": None}

        for i in range(1, 4):
            decision = await solver.after_iteration(state, i, result)

        # 3rd failure triggers escalation (default threshold)
        assert decision.action.value == "escalate"

    async def test_after_iteration_failure_reset_on_success(self, solver):
        state = await solver.prepare("test")

        # Two failures
        for i in range(1, 3):
            await solver.after_iteration(state, i, {"phase": "error", "response": None})
        assert state.failure_count == 2

        # Success resets counter
        await solver.after_iteration(state, 3, {"phase": "think", "response": "ok"})
        assert state.failure_count == 0

    async def test_custom_failure_threshold(self):
        from wairu.solvers.reactive import ReactiveSolver

        solver = ReactiveSolver(config={"max_consecutive_failures": 1})
        state = await solver.prepare("test")

        result = {"phase": "error", "response": None}
        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "escalate"

    async def test_history_tracking(self, solver):
        state = await solver.prepare("test")

        await solver.after_iteration(state, 1, {"phase": "think", "response": "ok"})
        await solver.after_iteration(state, 2, {"phase": "think", "response": "ok2"})

        assert len(state.history) == 2
        assert state.history[0][0] == 1
        assert state.history[1][0] == 2

    async def test_get_status(self, solver):
        status = solver.get_status()
        assert status["mode"] == "reactive"
        assert status["initialized"] is False

        await solver.prepare("test goal")
        status = solver.get_status()
        assert status["initialized"] is True
        assert status["goal"] == "test goal"


# =========================================================================
# ProactiveSolver Tests
# =========================================================================


class TestProactiveSolver:
    """Test ProactiveSolver strategy."""

    @pytest.fixture
    def solver(self):
        from wairu.solvers.proactive import ProactiveSolver

        return ProactiveSolver()

    async def test_prepare_default_plan(self, solver):
        state = await solver.prepare("Build feature")
        assert state.goal == "Build feature"
        assert len(state.plan) == 7  # Default plan has 7 action-oriented steps
        assert state.plan[0].status == "active"

    async def test_prepare_with_context_plan(self, solver):
        context = {"plan": ["Step X", "Step Y"]}
        state = await solver.prepare("test", context=context)
        assert len(state.plan) == 2
        assert state.plan[0].description == "Step X"

    async def test_prepare_with_typed_context_plan(self, solver):
        context = {
            "plan": [
                {
                    "description": "Read config",
                    "planned_input": {"tool_name": "read_file", "path": "~/.wairu/config.toml"},
                },
                "Summarize findings",
            ]
        }

        state = await solver.prepare("test", context=context)

        assert state.plan[0].description == "Read config"
        assert state.plan[0].planned_input == {
            "tool_name": "read_file",
            "path": "~/.wairu/config.toml",
        }
        assert state.plan[1].description == "Summarize findings"
        assert state.plan[1].planned_input is None

    async def test_prepare_with_config_plan(self):
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver(config={"default_plan": ["Custom 1", "Custom 2"]})
        state = await solver.prepare("test")
        assert len(state.plan) == 2
        assert state.plan[0].description == "Custom 1"

    async def test_mode(self, solver):
        from wairu.solvers.base import SolverMode

        assert solver.mode == SolverMode.PROACTIVE

    async def test_before_iteration_shows_step(self, solver):
        state = await solver.prepare("test")
        decision = await solver.before_iteration(state, 1)
        assert "Current step" in decision.prompt_augmentation
        assert "1/" in decision.prompt_augmentation

    async def test_before_iteration_all_done(self, solver):
        state = await solver.prepare("test", context={"plan": ["A"]})
        state.advance_step("done")  # Complete the only step
        decision = await solver.before_iteration(state, 2)
        assert "GOAL_COMPLETE" in decision.prompt_augmentation

    async def test_after_iteration_advances_plan(self, solver):
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        # Tool execution is required to advance plan steps
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "Step A done",
            "tools_executed": [{"tool_name": "run_command"}],
        }

        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"
        assert state.plan[0].status == "done"
        assert state.plan[0].resolved_context == {
            "iteration": 1,
            "phase": "act",
            "step_index": 0,
            "result_keys": ["iteration", "phase", "response", "tools_executed"],
            "tools_executed_count": 1,
        }
        assert state.plan[0].output == {
            "phase": "act",
            "goal_complete": False,
            "needs_escalation": False,
            "has_response": True,
            "tools_executed_count": 1,
            "response_preview": "Step A done",
        }
        assert state.plan[1].status == "active"

    async def test_after_iteration_plan_exhausted_enters_verification(self, solver):
        """Plan exhaustion triggers verification, not immediate completion."""
        state = await solver.prepare("test", context={"plan": ["A"]})
        # Must use tool execution to actually exhaust the plan step
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "done",
            "tools_executed": [{"tool_name": "run_command"}],
        }

        decision = await solver.after_iteration(state, 1, result)
        # Should enter verification mode, not complete
        assert decision.action.value == "continue"
        assert "verification" in decision.reason.lower()
        assert "GOAL_COMPLETE" in decision.prompt_augmentation

    async def test_verification_rounds_then_completes(self, solver):
        """After max verification rounds, solver accepts completion."""
        state = await solver.prepare("test", context={"plan": ["A"]})
        # Exhaust the plan with tool execution
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "step done",
            "tools_executed": [{"tool_name": "run_command"}],
        }
        d1 = await solver.after_iteration(state, 1, result)
        assert d1.action.value == "continue"  # verification round 1

        # Second iteration without GOAL_COMPLETE
        result2 = {"iteration": 2, "phase": "think", "response": "still working"}
        d2 = await solver.after_iteration(state, 2, result2)
        assert d2.action.value == "continue"  # verification round 2

        # Third iteration — max_verification_rounds (2) exhausted
        result3 = {"iteration": 3, "phase": "think", "response": "no goal complete signal"}
        d3 = await solver.after_iteration(state, 3, result3)
        assert d3.action.value == "complete"  # finally completes

    async def test_goal_complete_during_verification_accepted(self, solver):
        """GOAL_COMPLETE during verification rounds is accepted normally."""
        state = await solver.prepare("test", context={"plan": ["A"]})
        # Exhaust the plan with tool execution
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "step done",
            "tools_executed": [{"tool_name": "run_command"}],
        }
        d1 = await solver.after_iteration(state, 1, result)
        assert d1.action.value == "continue"  # verification round

        # Model says GOAL_COMPLETE during verification
        result2 = {
            "iteration": 2,
            "phase": "think",
            "response": "Here is the answer. GOAL_COMPLETE",
            "goal_complete": True,
        }
        d2 = await solver.after_iteration(state, 2, result2)
        assert d2.action.value == "complete"

    async def test_after_iteration_errors_trigger_replan(self, solver):
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        error_result = {"iteration": 1, "phase": "error", "response": None}

        # First error — continue
        d = await solver.after_iteration(state, 1, error_result)
        assert d.action.value == "continue"

        # Second error — replan (threshold = 2)
        d = await solver.after_iteration(state, 2, error_result)
        assert d.action.value == "replan"

    async def test_on_replan_generates_new_plan(self, solver):
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        state.plan[0].status = "done"
        state.plan[1].status = "failed"

        new_steps = await solver.on_replan(state, reason="step B failed")
        assert len(new_steps) > 0
        assert state.plan[0].status == "active"  # New plan has active first step

    async def test_max_replans_escalates(self, solver):
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver(config={"max_consecutive_failures": 1, "max_replans": 1})
        state = await solver.prepare("test", context={"plan": ["A"]})
        error_result = {"phase": "error", "response": None}

        # First error → replan
        d = await solver.after_iteration(state, 1, error_result)
        assert d.action.value == "replan"

        # Do the replan
        await solver.on_replan(state, "failed")

        # Next error → escalate (max_replans exhausted)
        d = await solver.after_iteration(state, 2, error_result)
        assert d.action.value == "escalate"

    async def test_get_status_includes_plan(self, solver):
        await solver.prepare("test", context={"plan": ["A", "B"]})
        status = solver.get_status()
        assert "plan_detail" in status
        assert len(status["plan_detail"]) == 2
        assert status["replan_count"] == 0

    async def test_goal_complete_overridden_at_low_plan_progress(self, solver):
        """goal_complete at 0% plan progress is overridden to continue."""
        state = await solver.prepare("test")  # Default 4-step plan
        result = {"iteration": 1, "goal_complete": True, "response": "done"}
        decision = await solver.after_iteration(state, 1, result)
        # 0% < 25% threshold → override
        assert decision.action.value == "continue"
        assert "Premature" in decision.reason
        # Current step should have been advanced
        assert state.plan[0].status == "done"
        assert state.plan[1].status == "active"
        # Corrective augmentation should warn the model
        assert "GOAL_COMPLETE" in decision.prompt_augmentation
        assert "plan" in decision.prompt_augmentation.lower()

    async def test_goal_complete_accepted_at_sufficient_progress(self, solver):
        """goal_complete is accepted when plan progress meets threshold."""
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        # Advance step A → done (50% > 25% threshold)
        state.advance_step("A done")
        result = {"iteration": 2, "goal_complete": True, "response": "all done"}
        decision = await solver.after_iteration(state, 2, result)
        assert decision.action.value == "complete"

    async def test_goal_complete_accepted_with_custom_threshold(self):
        """Custom min_plan_progress_for_complete is respected."""
        from wairu.solvers.proactive import ProactiveSolver

        # Set threshold to 0 — always trust model
        solver = ProactiveSolver(config={"min_plan_progress_for_complete": 0.0})
        state = await solver.prepare("test")
        result = {"iteration": 1, "goal_complete": True, "response": "done"}
        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "complete"

    async def test_goal_complete_override_advances_step(self, solver):
        """When goal_complete is overridden, current step is still marked done."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C", "D"]})
        assert state.plan_progress == 0.0
        result = {"iteration": 1, "goal_complete": True, "response": "Step A result"}
        decision = await solver.after_iteration(state, 1, result)
        assert decision.action.value == "continue"
        assert state.plan[0].status == "done"
        assert state.plan[0].result_summary == "Step A result"
        assert state.plan_progress == pytest.approx(0.25)

    async def test_goal_complete_accepted_marks_step_done(self, solver):
        """When goal_complete is accepted, active step is marked done."""
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        state.advance_step("A done")  # 50% progress
        result = {"iteration": 2, "goal_complete": True, "response": "B done too"}
        decision = await solver.after_iteration(state, 2, result)
        assert decision.action.value == "complete"
        # Step B should be marked done
        assert state.plan[1].status == "done"

    # ── Think-stall detection tests ──────────────────────────────

    async def test_think_stall_counter_increments(self, solver):
        """Consecutive think-only iterations increment stall counter."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C", "D", "E"]})
        result = {"iteration": 1, "phase": "think", "response": "analyzing"}
        await solver.after_iteration(state, 1, result)
        assert state.extra.get("think_stall_count", 0) == 1

        result2 = {"iteration": 2, "phase": "think", "response": "still analyzing"}
        await solver.after_iteration(state, 2, result2)
        assert state.extra.get("think_stall_count", 0) == 2

    async def test_think_stall_resets_on_tool_use(self, solver):
        """Tool execution (phase=act) resets think-stall counter."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C", "D", "E"]})
        # Two think-only iterations
        for i in range(1, 3):
            await solver.after_iteration(state, i, {"phase": "think", "response": f"think {i}"})
        assert state.extra.get("think_stall_count", 0) == 2

        # Tool execution resets counter
        await solver.after_iteration(
            state, 3, {"phase": "act", "response": "ran tool", "tools_executed": ["run_command"]}
        )
        assert state.extra.get("think_stall_count", 0) == 0

    async def test_think_stall_triggers_replan(self):
        """After max_think_stalls consecutive think-only iterations, replan is triggered."""
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver(config={"max_think_stalls": 2})
        state = await solver.prepare("test", context={"plan": ["A", "B", "C", "D"]})

        # Two think-only iterations → hits threshold
        await solver.after_iteration(state, 1, {"phase": "think", "response": "t1"})
        d = await solver.after_iteration(state, 2, {"phase": "think", "response": "t2"})
        assert d.action.value == "replan"
        assert "think-stall" in d.reason.lower() or "think" in d.reason.lower()
        assert state.extra.get("think_stall_count", 0) == 0  # reset after replan

    async def test_think_stall_escalates_after_max_replans(self):
        """When replans are exhausted, think-stall triggers escalation."""
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver(config={"max_think_stalls": 2, "max_replans": 1})
        state = await solver.prepare("test", context={"plan": ["A", "B", "C", "D"]})

        # First round: 2 stalls → replan
        await solver.after_iteration(state, 1, {"phase": "think", "response": "t1"})
        d = await solver.after_iteration(state, 2, {"phase": "think", "response": "t2"})
        assert d.action.value == "replan"
        await solver.on_replan(state, "stalled")

        # Second round: 2 more stalls → escalate (max_replans=1 exhausted)
        await solver.after_iteration(state, 3, {"phase": "think", "response": "t3"})
        d = await solver.after_iteration(state, 4, {"phase": "think", "response": "t4"})
        assert d.action.value == "escalate"

    async def test_think_stall_not_counted_during_verification(self, solver):
        """Verification rounds are legitimately think-only and don't trigger stalls."""
        state = await solver.prepare("test", context={"plan": ["A"]})

        # Exhaust the plan with tool execution (iteration 1 advances past only step)
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "step done",
            "tools_executed": [{"tool_name": "run_command"}],
        }
        d1 = await solver.after_iteration(state, 1, result)
        assert d1.action.value == "continue"
        assert "verification" in d1.reason.lower()
        # Stall counter should be reset when entering verification
        assert state.extra.get("think_stall_count", 0) == 0

        # Second verification round — still think-only, should NOT count as stall
        result2 = {"iteration": 2, "phase": "think", "response": "still working"}
        d2 = await solver.after_iteration(state, 2, result2)
        assert d2.action.value == "continue"
        assert state.extra.get("think_stall_count", 0) == 0

        # Third iteration — verification exhausted → completes normally
        result3 = {"iteration": 3, "phase": "think", "response": "no goal complete"}
        d3 = await solver.after_iteration(state, 3, result3)
        assert d3.action.value == "complete"

    async def test_think_stall_corrective_prompt_in_before_iteration(self, solver):
        """before_iteration injects a warning when think_stall_count > 0."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C"]})
        state.extra["think_stall_count"] = 2
        decision = await solver.before_iteration(state, 3)
        assert "without executing any tools" in decision.prompt_augmentation
        assert "MUST call a tool" in decision.prompt_augmentation

    async def test_think_only_does_not_advance_plan(self, solver):
        """Think-only iterations stay on the same plan step (no silent plan exhaustion)."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C"]})
        result = {"iteration": 1, "phase": "think", "response": "analysis done"}
        decision = await solver.after_iteration(state, 1, result)

        # Plan should NOT advance — step A remains active
        assert state.plan[0].status == "active"
        assert state.plan[1].status == "pending"
        # Stall counter IS tracking
        assert state.extra.get("think_stall_count", 0) == 1
        # Decision should tell the model to use tools
        assert decision.action.value == "continue"
        assert "did NOT execute" in decision.prompt_augmentation

    async def test_tool_execution_advances_plan(self, solver):
        """Tool-execution iterations advance the plan step normally."""
        state = await solver.prepare("test", context={"plan": ["A", "B", "C"]})
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "ran command",
            "tools_executed": [{"tool_name": "run_command"}],
        }
        await solver.after_iteration(state, 1, result)

        # Plan SHOULD advance — step A done, step B active
        assert state.plan[0].status == "done"
        assert state.plan[1].status == "active"
        assert state.extra.get("think_stall_count", 0) == 0


# =========================================================================
# HybridSolver Tests
# =========================================================================


class TestHybridSolver:
    """Test HybridSolver strategy."""

    @pytest.fixture
    def solver(self):
        from wairu.solvers.hybrid import HybridSolver

        return HybridSolver()

    async def test_prepare_starts_proactive(self, solver):
        from wairu.solvers.base import SolverMode

        state = await solver.prepare("test goal")
        assert solver.active_mode == SolverMode.PROACTIVE
        assert len(state.plan) > 0

    async def test_mode(self, solver):
        from wairu.solvers.base import SolverMode

        assert solver.mode == SolverMode.HYBRID

    async def test_normal_flow_stays_proactive(self, solver):
        from wairu.solvers.base import SolverMode

        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "done A",
            "tools_executed": [{"tool_name": "run_command"}],
        }

        d = await solver.after_iteration(state, 1, result)
        assert d.action.value in ("continue", "complete")
        assert solver.active_mode == SolverMode.PROACTIVE

    async def test_switches_to_reactive_on_repeated_replans(self, solver):
        from wairu.solvers.base import SolverMode
        from wairu.solvers.hybrid import HybridSolver

        solver = HybridSolver(
            config={
                "max_consecutive_failures": 1,
                "max_replans": 1,
                "max_replans_before_reactive": 1,
            }
        )
        state = await solver.prepare("test", context={"plan": ["A"]})
        error_result = {"phase": "error", "response": None}

        # First error → proactive tries to replan
        d = await solver.after_iteration(state, 1, error_result)
        # Proactive replan triggered; do the replan
        if d.action.value == "replan":
            await solver.on_replan(state, "failed")

        # Next error → exceeds replan budget → switches to reactive
        d = await solver.after_iteration(state, 2, error_result)
        assert solver.active_mode == SolverMode.REACTIVE

    async def test_reactive_continues_after_switch(self, solver):
        from wairu.solvers.base import SolverMode
        from wairu.solvers.hybrid import HybridSolver

        solver = HybridSolver(
            config={
                "max_consecutive_failures": 1,
                "max_replans_before_reactive": 0,  # Switch immediately on replan
            }
        )
        state = await solver.prepare("test", context={"plan": ["A"]})

        # Error → proactive replan → but budget is 0 → switch to reactive
        error_result = {"phase": "error", "response": None}
        d = await solver.after_iteration(state, 1, error_result)
        assert solver.active_mode == SolverMode.REACTIVE

        # Now in reactive mode, success should work normally
        success_result = {"phase": "think", "response": "got it"}
        d = await solver.after_iteration(state, 2, success_result)
        assert d.action.value == "continue"

    async def test_before_iteration_delegates(self, solver):
        state = await solver.prepare("test")
        d = await solver.before_iteration(state, 1)
        assert "active_mode" in d.metadata
        assert d.metadata["active_mode"] == "proactive"

    async def test_get_status(self, solver):
        await solver.prepare("test")
        status = solver.get_status()
        assert status["active_mode"] == "proactive"
        assert status["switch_iteration"] is None
        assert "proactive_replans" in status

    async def test_goal_complete_works(self, solver):
        """goal_complete is accepted when plan is sufficiently progressed."""
        state = await solver.prepare("test", context={"plan": ["A", "B"]})
        # Advance step A → done, step B → active (50% progress)
        state.advance_step("A done")
        result = {"iteration": 2, "goal_complete": True, "response": "done"}
        d = await solver.after_iteration(state, 2, result)
        assert d.action.value == "complete"

    async def test_goal_complete_overridden_at_low_progress(self, solver):
        """goal_complete is overridden when plan progress is below threshold."""
        state = await solver.prepare("test")  # Default 4-step plan, 0% progress
        result = {"iteration": 1, "goal_complete": True, "response": "done"}
        d = await solver.after_iteration(state, 1, result)
        # Should NOT complete — plan is at 0%
        assert d.action.value == "continue"
        assert "Premature" in d.reason or "override" in d.reason.lower()


# =========================================================================
# Factory Tests
# =========================================================================


class TestCreateSolver:
    """Test the create_solver factory function."""

    def test_create_reactive(self):
        from wairu.solvers import SolverMode, create_solver
        from wairu.solvers.reactive import ReactiveSolver

        solver = create_solver(SolverMode.REACTIVE)
        assert isinstance(solver, ReactiveSolver)

    def test_create_proactive(self):
        from wairu.solvers import SolverMode, create_solver
        from wairu.solvers.proactive import ProactiveSolver

        solver = create_solver(SolverMode.PROACTIVE)
        assert isinstance(solver, ProactiveSolver)

    def test_create_hybrid(self):
        from wairu.solvers import SolverMode, create_solver
        from wairu.solvers.hybrid import HybridSolver

        solver = create_solver(SolverMode.HYBRID)
        assert isinstance(solver, HybridSolver)

    def test_create_from_string(self):
        from wairu.solvers import create_solver
        from wairu.solvers.reactive import ReactiveSolver

        solver = create_solver("reactive")
        assert isinstance(solver, ReactiveSolver)

    def test_create_with_config(self):
        from wairu.solvers import create_solver

        solver = create_solver("reactive", config={"max_consecutive_failures": 5})
        assert solver._config["max_consecutive_failures"] == 5

    def test_create_invalid_mode(self):
        from wairu.solvers import create_solver

        with pytest.raises(ValueError, match="Unknown solver mode"):
            create_solver("invalid_mode")

    def test_default_is_hybrid(self):
        from wairu.solvers import create_solver
        from wairu.solvers.hybrid import HybridSolver

        solver = create_solver()
        assert isinstance(solver, HybridSolver)


# =========================================================================
# Session Export Tests
# =========================================================================


class TestIterationRecord:
    """Test IterationRecord data structure."""

    def test_from_result(self):
        from wairu.sessions.export import IterationRecord

        result = {
            "iteration": 3,
            "phase": "think",
            "response": "Working on it",
            "cost": 0.005,
            "tokens": 150,
            "goal_complete": False,
        }
        record = IterationRecord.from_result(result)
        assert record.iteration == 3
        assert record.phase == "think"
        assert record.response == "Working on it"
        assert record.cost == 0.005
        assert record.tokens == 150
        assert record.timestamp is not None

    def test_from_result_with_overrides(self):
        from wairu.sessions.export import IterationRecord

        result = {"iteration": 1, "phase": "error"}
        record = IterationRecord.from_result(result, solver_action="replan")
        assert record.solver_action == "replan"

    def test_from_result_captures_tools_executed(self):
        from wairu.sessions.export import IterationRecord

        tools = [
            {
                "tool_name": "run_command",
                "call_id": "call_1",
                "success": True,
                "result": "file1.py\nfile2.py\n",
            },
        ]
        result = {
            "iteration": 1,
            "phase": "act",
            "response": "Listed files.",
            "tools_executed": tools,
        }
        record = IterationRecord.from_result(result)
        assert len(record.tools_executed) == 1
        assert record.tools_executed[0]["tool_name"] == "run_command"
        assert record.tools_executed[0]["result"] == "file1.py\nfile2.py\n"

    def test_from_result_tools_executed_defaults_empty(self):
        from wairu.sessions.export import IterationRecord

        result = {"iteration": 1, "phase": "think"}
        record = IterationRecord.from_result(result)
        assert record.tools_executed == []


class TestSessionTranscript:
    """Test SessionTranscript data structure."""

    def test_add_iteration(self):
        from wairu.sessions.export import IterationRecord, SessionTranscript

        t = SessionTranscript(session_id="test-123", goal="Fix tests")
        t.add_iteration(IterationRecord(iteration=1, cost=0.01, tokens=100))
        t.add_iteration(IterationRecord(iteration=2, cost=0.02, tokens=200))

        assert len(t.iterations) == 2
        assert t.total_cost == pytest.approx(0.03)
        assert t.total_tokens == 300


class TestSessionExporter:
    """Test SessionExporter format rendering."""

    @pytest.fixture
    def transcript(self):
        from wairu.sessions.export import IterationRecord, SessionTranscript

        t = SessionTranscript(
            session_id="abc-123",
            goal="Fix all failing tests",
            provider="anthropic",
            model="claude-sonnet",
            max_iterations=10,
            max_cost_usd=5.0,
            started_at="2026-02-08T10:00:00Z",
            ended_at="2026-02-08T10:15:00Z",
            final_status="completed",
            solver_mode="hybrid",
        )
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="think",
                response="Analyzing the codebase for failures...",
                cost=0.005,
                tokens=150,
            )
        )
        t.add_iteration(
            IterationRecord(
                iteration=2,
                phase="think",
                response="GOAL_COMPLETE: All tests pass now.",
                cost=0.008,
                tokens=200,
                goal_complete=True,
            )
        )
        return t

    def test_export_markdown(self, transcript):
        from wairu.sessions.export import ExportFormat, SessionExporter

        exporter = SessionExporter()
        md = exporter.export_transcript(transcript, ExportFormat.MARKDOWN)

        assert "# Session: abc-123" in md
        assert "Fix all failing tests" in md
        assert "anthropic" in md
        assert "Iteration 1" in md
        assert "Iteration 2" in md
        assert "GOAL_COMPLETE" in md

    def test_export_json(self, transcript):
        from wairu.sessions.export import ExportFormat, SessionExporter

        exporter = SessionExporter()
        json_str = exporter.export_transcript(transcript, ExportFormat.JSON)

        data = json.loads(json_str)
        assert data["session_id"] == "abc-123"
        assert data["goal"] == "Fix all failing tests"
        assert len(data["iterations"]) == 2
        assert data["federated_events"] == []

    def test_export_json_includes_federated_events(self, transcript):
        from wairu.sessions.export import ExportFormat, SessionExporter

        transcript.federated_events = [
            {
                "event_type": "session.iteration_completed",
                "source_system": "wairu",
            }
        ]
        exporter = SessionExporter()
        json_str = exporter.export_transcript(transcript, ExportFormat.JSON)

        data = json.loads(json_str)
        assert data["federated_events"][0]["event_type"] == "session.iteration_completed"
        assert data["federated_events"][0]["source_system"] == "wairu"

    def test_export_text(self, transcript):
        from wairu.sessions.export import ExportFormat, SessionExporter

        exporter = SessionExporter()
        text = exporter.export_transcript(transcript, ExportFormat.TEXT)

        assert "Session: abc-123" in text
        assert "Fix all failing tests" in text
        assert "Iteration 1" in text
        assert "GOAL COMPLETE" in text

    def test_export_to_file_markdown(self, transcript, tmp_path):
        from wairu.sessions.export import SessionExporter

        exporter = SessionExporter()
        path = tmp_path / "session.md"
        result = exporter.export_to_file(transcript, path)

        assert result == path
        assert path.exists()
        content = path.read_text()
        assert "# Session: abc-123" in content

    def test_export_to_file_json(self, transcript, tmp_path):
        from wairu.sessions.export import SessionExporter

        exporter = SessionExporter()
        path = tmp_path / "session.json"
        exporter.export_to_file(transcript, path)

        data = json.loads(path.read_text())
        assert data["session_id"] == "abc-123"

    def test_export_to_file_text(self, transcript, tmp_path):
        from wairu.sessions.export import SessionExporter

        exporter = SessionExporter()
        path = tmp_path / "session.txt"
        exporter.export_to_file(transcript, path)

        content = path.read_text()
        assert "Session: abc-123" in content

    def test_export_to_file_auto_detect_format(self, transcript, tmp_path):
        from wairu.sessions.export import SessionExporter

        exporter = SessionExporter()

        # .md → markdown
        md_path = tmp_path / "test.md"
        exporter.export_to_file(transcript, md_path)
        assert "# Session" in md_path.read_text()

        # .json → json
        json_path = tmp_path / "test.json"
        exporter.export_to_file(transcript, json_path)
        data = json.loads(json_path.read_text())
        assert "session_id" in data

    def test_export_invalid_format(self, transcript):
        from wairu.sessions.export import SessionExporter

        exporter = SessionExporter()
        with pytest.raises(ValueError, match="Unsupported"):
            exporter.export_transcript(transcript, "xml")

    def test_markdown_with_escalation(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )

        t = SessionTranscript(session_id="esc-test", goal="test")
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="think",
                response="stuck",
                needs_escalation=True,
                escalation_message="Need database credentials",
            )
        )
        exporter = SessionExporter()
        md = exporter.export_transcript(t, ExportFormat.MARKDOWN)
        assert "Escalation" in md
        assert "database credentials" in md

    def test_markdown_with_solver_status(self, transcript):
        from wairu.sessions.export import ExportFormat, SessionExporter

        transcript.solver_status = {"mode": "hybrid", "plan_progress": 0.75}
        exporter = SessionExporter()
        md = exporter.export_transcript(transcript, ExportFormat.MARKDOWN)
        assert "Solver Status" in md
        assert "plan_progress" in md

    def test_empty_transcript(self):
        from wairu.sessions.export import ExportFormat, SessionExporter, SessionTranscript

        t = SessionTranscript(session_id="empty", goal="nothing")
        exporter = SessionExporter()

        md = exporter.export_transcript(t, ExportFormat.MARKDOWN)
        assert "# Session: empty" in md

        json_str = exporter.export_transcript(t, ExportFormat.JSON)
        data = json.loads(json_str)
        assert data["iterations"] == []

    def test_markdown_includes_tool_output(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )

        t = SessionTranscript(session_id="tool-test", goal="List files")
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="act",
                response="I ran ls.",
                tools_executed=[
                    {
                        "tool_name": "run_command",
                        "success": True,
                        "result": "file1.py\nfile2.py\n",
                    },
                ],
            )
        )
        exporter = SessionExporter()
        md = exporter.export_transcript(t, ExportFormat.MARKDOWN)

        assert "Tool: `run_command`" in md
        assert "file1.py" in md
        assert "file2.py" in md

    def test_markdown_includes_tool_error(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )

        t = SessionTranscript(session_id="err-test", goal="test")
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="act",
                response="Tool failed.",
                tools_executed=[
                    {
                        "tool_name": "run_command",
                        "success": False,
                        "result": None,
                        "error": "Permission denied",
                    },
                ],
            )
        )
        exporter = SessionExporter()
        md = exporter.export_transcript(t, ExportFormat.MARKDOWN)

        assert "✗ Tool: `run_command`" in md
        assert "Permission denied" in md

    def test_text_includes_tool_output(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )

        t = SessionTranscript(session_id="txt-tool", goal="test")
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="act",
                response="Ran command.",
                tools_executed=[
                    {
                        "tool_name": "run_command",
                        "success": True,
                        "result": "total 8\ndrwxr-xr-x 2 user user 4096",
                    },
                ],
            )
        )
        exporter = SessionExporter()
        text = exporter.export_transcript(t, ExportFormat.TEXT)

        assert "[OK] run_command" in text
        assert "total 8" in text

    def test_json_includes_tools_executed(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )

        t = SessionTranscript(session_id="json-tool", goal="test")
        t.add_iteration(
            IterationRecord(
                iteration=1,
                phase="act",
                tools_executed=[
                    {"tool_name": "run_command", "success": True, "result": "ok"},
                ],
            )
        )
        exporter = SessionExporter()
        json_str = exporter.export_transcript(t, ExportFormat.JSON)
        data = json.loads(json_str)

        assert len(data["iterations"][0]["tools_executed"]) == 1
        assert data["iterations"][0]["tools_executed"][0]["tool_name"] == "run_command"


class TestCreateTranscriptFromSession:
    """Test the create_transcript_from_session helper."""

    def test_extracts_session_attributes(self):
        from wairu.sessions.export import create_transcript_from_session

        session = MagicMock()
        session.session_id = "test-sess"
        session.goal = "Test goal"
        session.provider = "openai"
        session.model = "gpt-4"
        session.max_iterations = 20
        session.max_cost_usd = 10.0

        transcript = create_transcript_from_session(session)
        assert transcript.session_id == "test-sess"
        assert transcript.goal == "Test goal"
        assert transcript.provider == "openai"
        assert transcript.model == "gpt-4"
        assert transcript.max_iterations == 20

    def test_with_iterations(self):
        from wairu.sessions.export import create_transcript_from_session

        session = MagicMock()
        session.session_id = "test"
        session.goal = "test"
        session.provider = None
        session.model = None
        session.max_iterations = 5
        session.max_cost_usd = 1.0

        iterations = [
            {"iteration": 1, "phase": "think", "response": "working", "cost": 0.01, "tokens": 50},
            {"iteration": 2, "phase": "think", "response": "done", "cost": 0.02, "tokens": 80},
        ]

        transcript = create_transcript_from_session(session, iterations=iterations)
        assert len(transcript.iterations) == 2
        assert transcript.total_cost == pytest.approx(0.03)
        assert transcript.total_tokens == 130

    def test_with_iterations_estimates_missing_tokens_with_session_model(self):
        from wairu.sessions.export import create_transcript_from_session

        session = MagicMock()
        session.session_id = "test"
        session.goal = "test"
        session.provider = "openai"
        session.model = "gpt-4o"
        session.max_iterations = 5
        session.max_cost_usd = 1.0

        iterations = [
            {"iteration": 1, "phase": "think", "response": "working", "cost": 0.01},
        ]

        with patch("wairu.sessions.export.count_tokens", return_value=9) as mock_count:
            transcript = create_transcript_from_session(session, iterations=iterations)

        assert transcript.iterations[0].tokens == 9
        assert transcript.total_tokens == 9
        mock_count.assert_called_once_with("working", model="gpt-4o")

    def test_with_iterations_populates_federated_events(self):
        from wairu.sessions.export import create_transcript_from_session

        session = MagicMock()
        session.session_id = "test"
        session.goal = "test"
        session.provider = None
        session.model = None
        session.max_iterations = 5
        session.max_cost_usd = 1.0

        iterations = [
            {
                "iteration": 1,
                "phase": "think",
                "response": "working",
                "cost": 0.01,
                "tokens": 50,
                "execution_id": "exec-1",
                "correlation_id": "corr-1",
                "darwin_observability_events": [
                    {
                        "event_id": "darwin-1",
                        "event_type": "context_failure",
                        "category": "rag",
                        "severity": "warning",
                        "iteration": 1,
                        "phase": "retrieve",
                        "data": {"error_type": "retrieval_empty"},
                    }
                ],
            }
        ]

        transcript = create_transcript_from_session(session, iterations=iterations)

        assert len(transcript.federated_events) == 2
        session_event, darwin_event = transcript.federated_events
        assert session_event["source_system"] == "wairu"
        assert session_event["event_type"] == "session.iteration_completed"
        assert session_event["session_id"] == "test"
        assert session_event["execution_id"] == "exec-1"
        assert session_event["correlation_id"] == "corr-1"
        assert session_event["payload"]["tokens"] == 50
        assert darwin_event["event_type"] == "context_failure"
        assert darwin_event["payload"]["error_type"] == "retrieval_empty"

    def test_handles_missing_attributes(self):
        from wairu.sessions.export import create_transcript_from_session

        session = MagicMock(spec=[])  # No attributes

        transcript = create_transcript_from_session(session)
        assert transcript.session_id == "unknown"
        assert transcript.goal == ""


# =========================================================================
# Integration: Solver + Export
# =========================================================================


class TestSolverExportIntegration:
    """Test using solver decisions to enrich export records."""

    async def test_solver_decisions_in_export(self):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
        )
        from wairu.solvers import create_solver

        solver = create_solver("reactive")
        state = await solver.prepare("Fix tests")

        t = SessionTranscript(session_id="int-test", goal="Fix tests", solver_mode="reactive")

        # Simulate iteration
        result = {
            "iteration": 1,
            "phase": "think",
            "response": "analyzing",
            "cost": 0.01,
            "tokens": 50,
        }
        decision = await solver.after_iteration(state, 1, result)

        record = IterationRecord.from_result(
            result,
            solver_action=decision.action.value,
            solver_reason=decision.reason,
        )
        t.add_iteration(record)

        # Export and verify solver info is present
        exporter = SessionExporter()
        md = exporter.export_transcript(t, ExportFormat.MARKDOWN)
        assert "continue" in md
        assert "Solver" in md


__all__ = [
    "TestCreateSolver",
    "TestCreateTranscriptFromSession",
    "TestHybridSolver",
    "TestIterationRecord",
    "TestPlanStep",
    "TestProactiveSolver",
    "TestReactiveSolver",
    "TestSessionExporter",
    "TestSessionTranscript",
    "TestSolverDecision",
    "TestSolverExportIntegration",
    "TestSolverState",
]
