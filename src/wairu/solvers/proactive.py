# src/wairu/solvers/proactive.py
"""
Proactive Solver Strategy

Generates an upfront plan (via LLM or heuristic) and tracks execution
step-by-step.  Each iteration is mapped to a plan step.  When steps
fail or the plan becomes stale, the solver triggers replanning.

Best for:
    - Well-defined tasks with clear structure.
    - Long-running sessions (> 10 iterations).
    - Tasks where upfront decomposition improves quality.

Configuration keys:
    - ``max_consecutive_failures`` (int, default 2): Replan after N
      consecutive step failures.
    - ``max_replans`` (int, default 3): Maximum replanning attempts
      before escalation.
    - ``default_plan`` (list[str]): Fallback plan when LLM planning
      is unavailable.
    - ``completion_keywords`` (list[str]): Response keywords signalling
      goal completion.
    - ``min_plan_progress_for_complete`` (float, default 0.25): Minimum
      plan progress fraction (0.0–1.0) before the solver trusts a
      ``goal_complete`` signal from the model.  Below this threshold,
      the solver overrides the signal, marks the step done, and
      continues with corrective prompt augmentation.
"""

from __future__ import annotations

import logging
from typing import Any

from wairu.solvers.base import (
    SolverAction,
    SolverDecision,
    SolverMode,
    SolverState,
    SolverStrategy,
)

logger = logging.getLogger(__name__)

_DEFAULT_PLAN = [
    "Analyze the goal and identify key requirements",
    "Break down into actionable sub-tasks",
    "Execute each sub-task, verifying results",
    "Synthesize results and verify goal completion",
]


class ProactiveSolver(SolverStrategy):
    """Proactive solver — plan-first execution with step tracking.

    Generates a plan during ``prepare()``, then maps each iteration
    to the current plan step.  Tracks step completion and triggers
    replanning when consecutive failures exceed the threshold.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._replan_count = 0

    @property
    def mode(self) -> SolverMode:
        return SolverMode.PROACTIVE

    async def prepare(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
    ) -> SolverState:
        """Initialize state with an upfront plan.

        If ``context`` contains a ``plan`` key (list of strings), uses
        that.  Otherwise falls back to ``default_plan`` from config or
        the built-in default plan.

        Args:
            goal: The primary goal string.
            context: Optional context dict.  May include ``plan`` key.

        Returns:
            Initialized SolverState with plan.
        """
        self._state = SolverState(goal=goal)
        self._replan_count = 0

        # Use plan from context, config, or default
        plan_descriptions: list[str] = []
        if context and "plan" in context:
            plan_descriptions = list(context["plan"])
        elif "default_plan" in self._config:
            plan_descriptions = list(self._config["default_plan"])
        else:
            plan_descriptions = list(_DEFAULT_PLAN)

        self._state.set_plan(plan_descriptions)
        logger.debug(
            "ProactiveSolver prepared with %d-step plan for goal: %s",
            len(plan_descriptions),
            goal[:60],
        )
        return self._state

    async def before_iteration(
        self,
        state: SolverState,
        iteration: int,
    ) -> SolverDecision:
        """Pre-iteration: inject current plan step into the prompt.

        Provides the active plan step description and overall plan
        context as prompt augmentation.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.

        Returns:
            SolverDecision with plan-aware prompt augmentation.
        """
        parts: list[str] = []

        # Show overall plan progress
        if state.plan:
            progress_pct = state.plan_progress * 100
            parts.append(
                f"Plan progress: {progress_pct:.0f}% ({len(state.remaining_steps)} steps remaining)"
            )

        # Show current step
        active = state.active_step
        if active is not None:
            parts.append(
                f"Current step ({active.index + 1}/{len(state.plan)}): {active.description}"
            )
            parts.append("Focus on completing this specific step.")
        else:
            # No active step — plan might be complete
            parts.append(
                "All plan steps are complete. "
                "Verify overall goal completion and report GOAL_COMPLETE if done."
            )

        # Failure context
        if state.failure_count > 0:
            parts.append(f"Warning: {state.failure_count} consecutive failure(s) on this step.")

        return SolverDecision(
            action=SolverAction.CONTINUE,
            prompt_augmentation="\n".join(parts),
            reason=f"Proactive: executing step {state.current_step_index + 1}",
        )

    async def after_iteration(
        self,
        state: SolverState,
        iteration: int,
        result: dict[str, Any],
    ) -> SolverDecision:
        """Post-iteration: assess step completion and manage plan.

        Logic:
            1. If goal_complete — mark COMPLETE.
            2. If error — increment failure counter, replan if threshold hit.
            3. If success — advance to next step.
            4. If plan exhausted — mark COMPLETE.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.
            result: Iteration result dict.

        Returns:
            SolverDecision.
        """
        state.iteration_count = iteration
        phase = result.get("phase", "")
        response_text = result.get("response") or ""
        max_failures = self._config.get("max_consecutive_failures", 2)
        max_replans = self._config.get("max_replans", 3)
        min_progress = self._config.get("min_plan_progress_for_complete", 0.25)

        # 1. Explicit completion — validate against plan progress
        if result.get("goal_complete", False):
            progress = state.plan_progress

            if state.plan and progress < min_progress:
                # The model claims completion but the plan barely started.
                # Override: mark current step done, inject corrective
                # augmentation, and continue.  Small/weak models
                # frequently short-circuit with premature GOAL_COMPLETE.
                logger.warning(
                    "ProactiveSolver: model claimed GOAL_COMPLETE at %.0f%% "
                    "plan progress (threshold: %.0f%%) — overriding to continue",
                    progress * 100,
                    min_progress * 100,
                )
                state.failure_count = 0
                summary = response_text[:200] if response_text else "completed"
                next_step = state.advance_step(result_summary=summary)

                corrective = (
                    "IMPORTANT: Your previous response indicated GOAL_COMPLETE, "
                    "but the plan is only {progress:.0f}% done. "
                    "Do NOT declare GOAL_COMPLETE until all plan steps are "
                    "finished and verified.\n".format(progress=progress * 100)
                )
                if next_step:
                    corrective += (
                        f"Next step ({next_step.index + 1}/{len(state.plan)}): "
                        f"{next_step.description}\n"
                        "Focus on completing this step now."
                    )
                else:
                    # Plan was very short and we just advanced past it.
                    # Allow completion after all.
                    decision = SolverDecision(
                        action=SolverAction.COMPLETE,
                        reason="Goal marked complete — plan exhausted after override",
                        confidence=0.8,
                    )
                    state.last_action = decision.action
                    state.history.append((iteration, decision))
                    return decision

                decision = SolverDecision(
                    action=SolverAction.CONTINUE,
                    reason=(
                        f"Premature GOAL_COMPLETE overridden at {progress * 100:.0f}% plan progress"
                    ),
                    confidence=0.7,
                    prompt_augmentation=corrective,
                )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

            # Plan progress is sufficient — accept the completion.
            # Mark the current step done so plan_progress reflects reality.
            if state.active_step is not None:
                state.advance_step(
                    result_summary=response_text[:200] if response_text else "completed",
                )

            decision = SolverDecision(
                action=SolverAction.COMPLETE,
                reason="Goal marked complete",
                confidence=0.9,
            )
            state.failure_count = 0
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 2. Escalation requested
        if result.get("needs_escalation", False):
            decision = SolverDecision(
                action=SolverAction.ESCALATE,
                reason=result.get("escalation_message", "Escalation requested"),
                confidence=0.9,
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 3. Error — track failures, possibly replan
        if phase == "error" or result.get("response") is None:
            state.failure_count += 1
            state.total_failures += 1

            if state.failure_count >= max_failures:
                if self._replan_count >= max_replans:
                    # Too many replans — escalate
                    decision = SolverDecision(
                        action=SolverAction.ESCALATE,
                        reason=(
                            f"Max replans ({max_replans}) exhausted after "
                            f"{state.total_failures} total failures"
                        ),
                        confidence=0.85,
                    )
                else:
                    # Trigger replan
                    state.fail_step(reason=result.get("escalation_message", "iteration error"))
                    decision = SolverDecision(
                        action=SolverAction.REPLAN,
                        reason=(
                            f"{state.failure_count} consecutive failures on step — "
                            "triggering replan"
                        ),
                        confidence=0.7,
                    )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

            decision = SolverDecision(
                action=SolverAction.CONTINUE,
                reason=f"Step error (failure streak: {state.failure_count})",
                confidence=0.6,
                prompt_augmentation=(
                    f"Previous attempt failed. Retry the current step with a different approach."
                ),
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 4. Success — advance plan step
        state.failure_count = 0
        summary = response_text[:200] if response_text else "completed"
        next_step = state.advance_step(result_summary=summary)

        if next_step is None:
            # Plan exhausted — but the model hasn't said GOAL_COMPLETE.
            # Give it a verification iteration to produce a real answer
            # or explicitly signal completion.  This prevents premature
            # completion when generic plan steps get exhausted by
            # exploratory iterations that don't address the goal.
            verification_round = state.extra.get("plan_verification_round", 0)
            max_verification = self._config.get("max_verification_rounds", 2)

            if verification_round < max_verification:
                state.extra["plan_verification_round"] = verification_round + 1
                logger.info(
                    "ProactiveSolver: plan exhausted without GOAL_COMPLETE — "
                    "verification round %d/%d",
                    verification_round + 1,
                    max_verification,
                )
                decision = SolverDecision(
                    action=SolverAction.CONTINUE,
                    reason=(
                        f"Plan steps exhausted — verification round "
                        f"{verification_round + 1}/{max_verification}"
                    ),
                    confidence=0.7,
                    prompt_augmentation=(
                        "IMPORTANT: All plan steps have been executed, but the "
                        "goal has NOT been verified as complete.\n"
                        "You MUST now provide a concrete answer or result for "
                        "the original goal. If you have the answer, present it "
                        "clearly and say GOAL_COMPLETE. If you cannot fulfill "
                        "the goal with available tools, explain what you tried, "
                        "why it failed, and say GOAL_COMPLETE with your best "
                        "available answer."
                    ),
                )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

            # Max verification rounds exhausted — accept completion
            decision = SolverDecision(
                action=SolverAction.COMPLETE,
                reason="All plan steps completed (verification exhausted)",
                confidence=0.85,
                prompt_augmentation=(
                    "All planned steps are complete. Verify the overall goal is achieved."
                ),
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        decision = SolverDecision(
            action=SolverAction.CONTINUE,
            reason=f"Step completed, advancing to: {next_step.description[:60]}",
            confidence=0.75,
        )
        state.last_action = decision.action
        state.history.append((iteration, decision))
        return decision

    async def on_replan(
        self,
        state: SolverState,
        reason: str = "",
    ) -> list[str]:
        """Generate a new plan after failures.

        Preserves completed steps and generates new steps for the
        remaining work.  In the absence of an LLM, falls back to
        a generic retry plan.

        Args:
            state: Current solver state.
            reason: Why replanning was triggered.

        Returns:
            List of new plan step descriptions.
        """
        self._replan_count += 1
        state.failure_count = 0

        # Collect completed step descriptions for context
        completed = [s.description for s in state.plan if s.status == "done"]
        remaining_original = [
            s.description for s in state.plan if s.status in ("pending", "failed")
        ]

        # Build a new plan that accounts for completed work
        new_steps: list[str] = []
        if remaining_original:
            for desc in remaining_original:
                new_steps.append(f"Retry: {desc}")
        else:
            new_steps = [
                "Re-analyze the goal with fresh perspective",
                "Identify what's blocking progress",
                "Attempt the goal with an alternative approach",
                "Verify results and report completion",
            ]

        state.set_plan(new_steps)
        logger.info(
            "ProactiveSolver replanned (attempt %d): %d steps, reason: %s",
            self._replan_count,
            len(new_steps),
            reason[:80],
        )
        return new_steps

    def get_status(self) -> dict[str, Any]:
        """Extended status with replan count."""
        status = super().get_status()
        status["replan_count"] = self._replan_count
        if self._state and self._state.plan:
            status["plan_detail"] = [
                {
                    "index": s.index,
                    "description": s.description,
                    "status": s.status,
                }
                for s in self._state.plan
            ]
        return status


__all__ = ["ProactiveSolver"]
