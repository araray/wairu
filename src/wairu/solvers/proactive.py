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
      plan progress fraction (0.0-1.0) before the solver trusts a
      ``goal_complete`` signal from the model.  Below this threshold,
      the solver overrides the signal, marks the step done, and
      continues with corrective prompt augmentation.
    - ``max_think_stalls`` (int, default 3): Maximum consecutive
      think-only (no tool execution) iterations on the same step
      before injecting corrective prompts and replanning.
    - ``summarize`` (dict): DDS-03 summarize-step policy
      (``[wairu.solver.summarize]``): ``enabled``, ``threshold_tokens``,
      ``summary_max_tokens``, ``strategy``.  Disabled by default.  When
      an iteration's observation crosses the token budget, an
      objective-aware summarize step is inserted before the next work
      step and executed inline by the solver (see
      :mod:`wairu.solvers.summarizer` for the DDS-03 standing decision).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from wairu.solvers.base import (
    PlanStep,
    SolverAction,
    SolverDecision,
    SolverMode,
    SolverState,
    SolverStrategy,
    SummarizePolicy,
)
from wairu.solvers.summarizer import (
    DefaultObjectiveAwareSummarizer,
    ObjectiveAwareSummarizer,
    derive_objective_from_goal,
    estimate_tokens,
    observation_text_from_result,
)

logger = logging.getLogger(__name__)

# The default plan is deliberately action-oriented: each step
# demands concrete tool use so that think-only iterations cannot
# silently satisfy the step description.  Seven steps provide
# enough runway to avoid premature "verification exhausted" on
# complex goals.
_DEFAULT_PLAN = [
    "Analyze the goal and identify key requirements",
    "Break down into actionable sub-tasks",
    "Execute the primary action using tools (run_command, read_file, etc.)",
    "Process results and determine if follow-up actions are needed",
    "Execute any follow-up actions using tools",
    "Synthesize all results into a clear, concrete answer",
    "Verify the answer addresses the original goal and report GOAL_COMPLETE",
]


class ProactiveSolver(SolverStrategy):
    """Proactive solver — plan-first execution with step tracking.

    Generates a plan during ``prepare()``, then maps each iteration
    to the current plan step.  Tracks step completion and triggers
    replanning when consecutive failures exceed the threshold.

    Think-stall detection:
        When the model produces non-error text responses but does NOT
        execute any tools (``phase="think"``), the solver does NOT
        advance the plan step.  Instead it tracks consecutive think-
        only iterations on the same step.  After ``max_think_stalls``
        consecutive stalls, the solver injects a strong corrective
        prompt urging the model to use tools, and triggers a replan
        if the model persists.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        summarizer: ObjectiveAwareSummarizer | None = None,
        grimoire_runtime: Any | None = None,
    ) -> None:
        super().__init__(config)
        self._replan_count = 0
        self._summarize_policy = SummarizePolicy.from_config(self._config.get("summarize"))
        self._summarizer = summarizer
        # W2: corrective augmentations render from the wairu-core pack.  The
        # fly command injects the session runtime (so a user overlay
        # applies); direct construction falls back to the bundled-only
        # runtime lazily in _render_spell.
        self._grimoire_runtime = grimoire_runtime

    def _render_spell(self, spell_id: str, **variables: Any) -> str:
        """Render a solver spell via the injected runtime (bundled fallback)."""
        runtime = self._grimoire_runtime
        if runtime is None:
            from wairu.integrations.grimoire_runtime import bundled_runtime

            runtime = self._grimoire_runtime = bundled_runtime()
        from wairu.sessions import signals

        return runtime.render(
            spell_id,
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
            **variables,
        )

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

        # Use plan from context, config, or default.
        plan_steps: list[Any] = []
        if context and "plan" in context:
            plan_steps = list(context["plan"])
        elif "default_plan" in self._config:
            plan_steps = list(self._config["default_plan"])
        else:
            plan_steps = list(_DEFAULT_PLAN)

        if _has_typed_plan_steps(plan_steps):
            self._state.set_plan_typed(_coerce_plan_steps(plan_steps))
        else:
            self._state.set_plan([str(step) for step in plan_steps])
        logger.debug(
            "ProactiveSolver prepared with %d-step plan for goal: %s",
            len(plan_steps),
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

        # DDS-03: execute an active summarize step inline (no LLM
        # iteration is consumed).  The summary is fed into this
        # iteration's prompt and the next work step becomes active.
        active = state.active_step
        if active is not None and active.kind == "summarize":
            summary_augmentation = await self._execute_summarize_step(state, active)
            if summary_augmentation:
                parts.append(summary_augmentation)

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

        # Think-stall context: if the model has been thinking without
        # acting, escalate the urgency of tool-use prompting.
        think_stalls = state.extra.get("think_stall_count", 0)
        if think_stalls > 0:
            parts.append(
                f"WARNING: You have spent {think_stalls} iteration(s) on this "
                f"step without executing any tools. You MUST call a tool "
                f"(run_command, read_file, etc.) to make progress. "
                f"Do NOT describe what you would do — invoke the tool now."
            )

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
            1. If goal_complete — mark COMPLETE (with progress check).
            2. If escalation — pass through.
            3. If error — increment failure counter, replan if threshold hit.
            4. Non-error: track think-only stalls; replan/escalate if stuck.
            5. Advance plan step (always, for non-error iterations).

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
        max_think_stalls = self._config.get("max_think_stalls", 3)

        state.record_step_execution(
            resolved_context=_trace_resolved_context(state, iteration, result),
            output=_trace_output(result),
        )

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
                state.extra["think_stall_count"] = 0  # reset on signal
                summary = response_text[:200] if response_text else "completed"
                next_step = state.advance_step(result_summary=summary)

                if next_step:
                    # W2: the corrective comes from the pack; the next-step
                    # focus block is computed exactly as the historical
                    # conditional appended it.
                    next_step_block = (
                        f"Next step ({next_step.index + 1}/{len(state.plan)}): "
                        f"{next_step.description}\n"
                        "Focus on completing this step now."
                    )
                    corrective = self._render_spell(
                        "wairu/solvers/premature_complete",
                        progress_pct=f"{progress * 100:.0f}",
                        next_step_block=next_step_block,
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
            state.extra["think_stall_count"] = 0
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
            state.extra["think_stall_count"] = 0  # error != stall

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
                    "Previous attempt failed. Retry the current step with a different approach."
                ),
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # ── From here: non-error, non-escalation, non-complete ───
        # Track whether this iteration involved actual tool execution.
        # Think-only iterations still advance the plan (some steps are
        # pure analysis), but consecutive think-only iterations
        # indicate the model is describing tool calls in text instead
        # of executing them — a common DeepSeek/weaker-model failure
        # mode that burns through plans without real progress.

        tools_executed = result.get("tools_executed") or []
        is_action = phase == "act" or bool(tools_executed)

        if is_action:
            state.extra["think_stall_count"] = 0
        elif state.extra.get("plan_verification_round", 0) > 0:
            # In verification mode — think-only is expected, don't
            # count as a stall.
            pass
        else:
            think_stalls = state.extra.get("think_stall_count", 0) + 1
            state.extra["think_stall_count"] = think_stalls
            logger.info(
                "ProactiveSolver: think-only iteration %d "
                "(stall %d/%d) — plan still advances but model "
                "has not executed tools",
                iteration,
                think_stalls,
                max_think_stalls,
            )

            if think_stalls >= max_think_stalls:
                # Model stuck in think-mode for too many consecutive
                # iterations.  Trigger replan/escalate BEFORE advancing
                # to prevent the plan from being silently exhausted by
                # text-only iterations.
                state.extra["think_stall_count"] = 0

                if self._replan_count >= max_replans:
                    decision = SolverDecision(
                        action=SolverAction.ESCALATE,
                        reason=(
                            f"Model stuck in think-mode for {think_stalls} "
                            f"consecutive iterations without executing tools. "
                            f"Max replans exhausted."
                        ),
                        confidence=0.8,
                    )
                else:
                    decision = SolverDecision(
                        action=SolverAction.REPLAN,
                        reason=(
                            f"Think-stall: {think_stalls} consecutive "
                            f"iterations without tool execution"
                        ),
                        confidence=0.6,
                        prompt_augmentation=(
                            "CRITICAL: You have spent multiple iterations "
                            "describing what you would do instead of actually "
                            "doing it. You MUST use native tool calls (e.g. "
                            "run_command) to execute actions. Do NOT write "
                            "tool calls in code blocks — invoke them directly."
                        ),
                    )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

        # ── 4. Conditionally advance plan step ────────────────
        # Only advance when tools were executed (is_action=True).
        # Think-only iterations stay on the current step and
        # accumulate stalls — preventing the plan from being
        # silently burned through by text-only iterations that
        # describe tool calls instead of executing them.
        state.failure_count = 0

        if not is_action:
            # Think-only: do NOT advance the plan step.
            # The think-stall counter (handled above) will trigger
            # replan/escalation if this persists.
            next_step = state.active_step  # stay on same step

            if next_step is not None:
                decision = SolverDecision(
                    action=SolverAction.CONTINUE,
                    reason=f"Think-only iteration — staying on step: {next_step.description[:60]}",
                    confidence=0.7,
                    prompt_augmentation=(
                        "You described what you would do but did NOT execute "
                        "any tools. The plan step has NOT advanced. You MUST "
                        "invoke a tool (e.g. run_command, read_file) to make "
                        "progress on this step."
                    ),
                )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

            # Fall through: active_step is None means plan is empty
            # or fully done — handle below in the plan-exhausted logic.
            next_step = None

        else:
            # Tool execution occurred — advance the plan step.
            summary = response_text[:200] if response_text else "completed"
            next_step = state.advance_step(result_summary=summary)

            # DDS-03: when this iteration's observation crosses the
            # summarize budget, insert an objective-aware summarize step
            # before the next work step.  It executes inline on the next
            # before_iteration() call.
            if next_step is not None and self._maybe_queue_summarize(state, result):
                decision = SolverDecision(
                    action=SolverAction.CONTINUE,
                    reason=(
                        "Step completed — observation exceeds summarize "
                        f"budget; summarize step queued before: {next_step.description[:60]}"
                    ),
                    confidence=0.75,
                    metadata={"summarize_step_inserted": True},
                )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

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
                # Verification rounds are legitimately think-only (model
                # synthesizes results, not executing new tools), so reset
                # the think-stall counter to prevent false positives.
                state.extra["think_stall_count"] = 0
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
                    # W2: verification push from the pack (token-bearing).
                    prompt_augmentation=self._render_spell(
                        "wairu/solvers/plan_exhausted"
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

        # Build corrective augmentation if model hasn't used tools recently
        think_stalls = state.extra.get("think_stall_count", 0)
        augmentation = ""
        if think_stalls > 0:
            augmentation = (
                "NOTE: You have not executed any tools for "
                f"{think_stalls} iteration(s). If you need to read files, "
                "run commands, or perform actions, you MUST invoke tool "
                "functions directly — do NOT write them in code blocks."
            )

        decision = SolverDecision(
            action=SolverAction.CONTINUE,
            reason=f"Step completed, advancing to: {next_step.description[:60]}",
            confidence=0.75,
            prompt_augmentation=augmentation if augmentation else "",
        )
        state.last_action = decision.action
        state.history.append((iteration, decision))
        return decision

    # ------------------------------------------------------------------
    # DDS-03 summarize-step insertion + execution (C-2)
    # ------------------------------------------------------------------

    def _get_summarizer(self) -> ObjectiveAwareSummarizer:
        """Return the configured summarizer, creating the default lazily."""
        if self._summarizer is None:
            self._summarizer = DefaultObjectiveAwareSummarizer()
        return self._summarizer

    def _maybe_queue_summarize(self, state: SolverState, result: dict[str, Any]) -> bool:
        """Insert a summarize step when the observation crosses the budget.

        Stores the observation text in ``state.extra["last_observation"]``
        (the ``@last_observation`` source the summarize step references)
        only when a step is actually inserted.
        """
        if not self._summarize_policy.enabled:
            return False

        text = observation_text_from_result(result)
        if not text:
            return False

        tokens = estimate_tokens(text)
        inserted = state.maybe_insert_summarize_step(
            observation_tokens=tokens,
            policy=self._summarize_policy,
            derive_objective=lambda st, next_step: derive_objective_from_goal(
                st, next_step, self._summarize_policy
            ),
        )
        if inserted:
            state.extra["last_observation"] = text
            state.extra["last_observation_tokens"] = tokens
            logger.info(
                "DDS-03: summarize step inserted at index %d "
                "(observation ~%d tokens > %d threshold)",
                state.current_step_index,
                tokens,
                self._summarize_policy.threshold_tokens,
            )
        return inserted

    async def _execute_summarize_step(self, state: SolverState, step: PlanStep) -> str:
        """Execute an active summarize plan step via the summarizer.

        The summary replaces the raw observation in ``state.extra`` and is
        recorded on the step's trace fields.  Failure or a missing source
        marks the step ``skipped`` — the loop never deadlocks on DDS-03.

        Returns:
            Prompt augmentation carrying the summary ("" when skipped).
        """
        planned = step.planned_input or {}
        source_ref = str(planned.get("source_ref", "@last_observation"))
        text = ""
        if source_ref == "@last_observation":
            text = state.extra.get("last_observation") or ""

        objective = planned.get("summary_objective")
        if not isinstance(objective, dict):
            objective = None
        strategy = str(planned.get("summarizer_strategy", self._summarize_policy.strategy))
        max_tokens = self._summarize_policy.summary_max_tokens
        if objective:
            try:
                max_tokens = int(objective.get("max_tokens") or max_tokens)
            except (TypeError, ValueError):
                pass

        if not text:
            logger.warning(
                "Summarize step %d has no source observation (%s) — skipping",
                step.index,
                source_ref,
            )
            step.output = {"status": "skipped", "reason": "no source observation"}
            self._finish_summarize_step(state, step, status="skipped")
            return ""

        try:
            summary = await self._get_summarizer().summarize(
                text,
                objective=objective,
                strategy=strategy,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            logger.warning("Summarize step %d failed: %s — skipping", step.index, exc)
            step.output = {"status": "error", "error": str(exc)[:200]}
            self._finish_summarize_step(state, step, status="skipped")
            state.extra.pop("last_observation", None)
            return ""

        summary_tokens = estimate_tokens(summary)
        step.output = {
            "status": "ok",
            "strategy": strategy,
            "original_tokens": state.extra.get("last_observation_tokens"),
            "summary_tokens": summary_tokens,
        }
        step.result_summary = summary[:200]

        # Feed the summary back into solver state: the compact form
        # replaces the raw observation (so later threshold checks see the
        # reduced size) and stays inspectable for export/status views.
        state.extra["last_observation"] = summary
        state.extra["last_observation_tokens"] = summary_tokens
        state.extra["last_observation_summary"] = summary
        self._finish_summarize_step(state, step, status="done")

        return (
            "Objective-aware summary of the previous observation "
            "(prepared for the next plan step):\n" + summary
        )

    def _finish_summarize_step(
        self,
        state: SolverState,
        step: PlanStep,
        *,
        status: str,
    ) -> None:
        """Close out a summarize step and activate the next pending step."""
        now = datetime.now(timezone.utc)
        step.status = status
        step.completed_at = now
        for candidate in state.plan:
            if candidate.status == "pending":
                candidate.status = "active"
                candidate.started_at = now
                state.current_step_index = candidate.index
                return
        state.current_step_index = -1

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
        state.extra["think_stall_count"] = 0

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


def _has_typed_plan_steps(plan_steps: list[Any]) -> bool:
    """Return True when at least one plan step carries structured data."""
    return any(isinstance(step, dict) for step in plan_steps)


def _coerce_plan_steps(plan_steps: list[Any]) -> list[dict[str, Any]]:
    """Normalize mixed string/dict plan steps for ``set_plan_typed``."""
    normalized: list[dict[str, Any]] = []
    for step in plan_steps:
        if isinstance(step, dict):
            if "description" not in step:
                raise ValueError("Typed plan step requires a 'description' field")
            normalized.append(dict(step))
        else:
            normalized.append({"description": str(step)})
    return normalized


def _trace_resolved_context(
    state: SolverState,
    iteration: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Build bounded context metadata for the active step trace."""
    tools_executed = result.get("tools_executed") or []
    return {
        "iteration": iteration,
        "phase": result.get("phase", ""),
        "step_index": state.active_step.index if state.active_step else None,
        "result_keys": sorted(str(key) for key in result),
        "tools_executed_count": len(tools_executed) if isinstance(tools_executed, list) else 0,
    }


def _trace_output(result: dict[str, Any]) -> dict[str, Any]:
    """Build bounded output metadata for the active step trace."""
    response = result.get("response")
    tools_executed = result.get("tools_executed") or []
    output: dict[str, Any] = {
        "phase": result.get("phase", ""),
        "goal_complete": bool(result.get("goal_complete", False)),
        "needs_escalation": bool(result.get("needs_escalation", False)),
        "has_response": response is not None,
        "tools_executed_count": len(tools_executed) if isinstance(tools_executed, list) else 0,
    }
    if isinstance(response, str) and response:
        output["response_preview"] = response[:200]
    if "error" in result:
        output["error"] = str(result["error"])[:200]
    return output
