# src/wairu/solvers/reactive.py
"""
Reactive Solver Strategy

The simplest solver: no upfront planning.  Each iteration is evaluated
independently based on the result.  The solver tracks progress heuristics
(consecutive failures, completion signals) and makes continue/escalate/
complete decisions.

Best for:
    - Exploratory tasks with unclear structure.
    - Short-running sessions (< 10 iterations).
    - Tasks where planning overhead isn't justified.

Configuration keys:
    - ``max_consecutive_failures`` (int, default 3): Escalate after N
      consecutive failed iterations.
    - ``completion_keywords`` (list[str]): Response substrings that
      signal goal completion (case-insensitive).
    - ``escalation_keywords`` (list[str]): Response substrings that
      signal escalation needed.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from wairu.sessions.signals import parse_control_signal, strip_think_blocks
from wairu.solvers.base import (
    SolverAction,
    SolverDecision,
    SolverMode,
    SolverState,
    SolverStrategy,
)

logger = logging.getLogger(__name__)

# Default keywords that signal completion or escalation
_DEFAULT_COMPLETION_KEYWORDS = ["goal_complete", "goal complete", "task complete"]
_DEFAULT_ESCALATION_KEYWORDS = ["needs_escalation", "needs escalation", "human input required"]


class ReactiveSolver(SolverStrategy):
    """Reactive solver — no plan, per-iteration assessment.

    Evaluates each iteration result independently, tracking failure
    streaks and scanning for completion/escalation keywords in the
    LLM response text.
    """

    @property
    def mode(self) -> SolverMode:
        return SolverMode.REACTIVE

    async def prepare(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
    ) -> SolverState:
        """Initialize state.  Reactive solver has no plan.

        Args:
            goal: The primary goal string.
            context: Optional context dict (unused by reactive).

        Returns:
            Initialized SolverState with empty plan.
        """
        self._state = SolverState(goal=goal)
        logger.debug("ReactiveSolver prepared for goal: %s", goal[:60])
        return self._state

    async def before_iteration(
        self,
        state: SolverState,
        iteration: int,
    ) -> SolverDecision:
        """Pre-iteration: provide minimal context prompt augmentation.

        For reactive, this just reminds the LLM of iteration count and
        any recent failure context.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.

        Returns:
            SolverDecision with optional prompt augmentation.
        """
        parts: list[str] = []

        if state.failure_count > 0:
            parts.append(
                f"Note: {state.failure_count} consecutive iteration(s) had errors. "
                "Try a different approach."
            )

        if state.iteration_count > 0 and state.history:
            last_decision = state.history[-1][1]
            if last_decision.reason:
                parts.append(f"Previous assessment: {last_decision.reason}")

        return SolverDecision(
            action=SolverAction.CONTINUE,
            prompt_augmentation="\n".join(parts) if parts else "",
            reason="Reactive: proceeding to next iteration",
        )

    async def after_iteration(
        self,
        state: SolverState,
        iteration: int,
        result: dict[str, Any],
    ) -> SolverDecision:
        """Post-iteration: evaluate the result and decide next action.

        Checks for:
            1. Explicit goal_complete flag in result.
            2. Completion/escalation keywords in response text.
            3. Consecutive failure threshold.
            4. Error phase results.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.
            result: Iteration result dict.

        Returns:
            SolverDecision with the recommended next action.
        """
        state.iteration_count = iteration
        response = result.get("response")
        control_signal = parse_control_signal(response)
        response_text = control_signal.signal_text
        phase = result.get("phase", "")
        max_failures = self._config.get("max_consecutive_failures", 3)
        completion_kw = self._config.get("completion_keywords", _DEFAULT_COMPLETION_KEYWORDS)
        escalation_kw = self._config.get("escalation_keywords", _DEFAULT_ESCALATION_KEYWORDS)

        # 1. Explicit completion flag
        if result.get("goal_complete", False):
            decision = SolverDecision(
                action=SolverAction.COMPLETE,
                reason="Goal marked complete by iteration result",
                confidence=0.9,
            )
            state.failure_count = 0
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 2. Parsed completion signal in visible response text
        if control_signal.goal_complete:
            decision = SolverDecision(
                action=SolverAction.COMPLETE,
                reason="Parsed GOAL_COMPLETE control signal",
                confidence=0.8,
            )
            state.failure_count = 0
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 3. Configured legacy completion markers, boundary-aware and
        # applied only to visible text after stripping <think> blocks.
        matched_completion = _match_configured_keyword(response_text, completion_kw)
        if matched_completion:
            decision = SolverDecision(
                action=SolverAction.COMPLETE,
                reason=f"Completion keyword detected: '{matched_completion}'",
                confidence=0.8,
            )
            state.failure_count = 0
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 4. Escalation check
        if result.get("needs_escalation", False):
            decision = SolverDecision(
                action=SolverAction.ESCALATE,
                reason=result.get("escalation_message", "Escalation requested"),
                confidence=0.9,
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        if control_signal.needs_escalation:
            decision = SolverDecision(
                action=SolverAction.ESCALATE,
                reason=control_signal.escalation_message or "Parsed NEEDS_ESCALATION control signal",
                confidence=0.7,
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        matched_escalation = _match_configured_keyword(response_text, escalation_kw)
        if matched_escalation:
            decision = SolverDecision(
                action=SolverAction.ESCALATE,
                reason=f"Escalation keyword detected: '{matched_escalation}'",
                confidence=0.7,
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 5. Error phase — increment failure counter
        if phase == "error" or result.get("response") is None:
            state.failure_count += 1
            state.total_failures += 1

            if state.failure_count >= max_failures:
                decision = SolverDecision(
                    action=SolverAction.ESCALATE,
                    reason=(
                        f"{state.failure_count} consecutive failures — escalating for human review"
                    ),
                    confidence=0.85,
                )
                state.last_action = decision.action
                state.history.append((iteration, decision))
                return decision

            decision = SolverDecision(
                action=SolverAction.CONTINUE,
                reason=f"Error in iteration (failure streak: {state.failure_count})",
                confidence=0.6,
                prompt_augmentation=(
                    f"The previous iteration failed. This is failure "
                    f"{state.failure_count} of {max_failures} before escalation."
                ),
            )
            state.last_action = decision.action
            state.history.append((iteration, decision))
            return decision

        # 5. Normal continuation
        state.failure_count = 0
        decision = SolverDecision(
            action=SolverAction.CONTINUE,
            reason="Iteration completed normally, continuing",
            confidence=0.7,
        )
        state.last_action = decision.action
        state.history.append((iteration, decision))
        return decision


def _match_configured_keyword(text: str | None, keywords: list[str]) -> str | None:
    """Return the first configured keyword matched as a visible token/phrase."""
    visible_text = strip_think_blocks(text)
    if not visible_text:
        return None
    for keyword in keywords:
        marker = str(keyword).strip()
        if not marker:
            continue
        pattern = re.compile(
            rf"(?<![A-Z0-9_]){re.escape(marker)}(?![A-Z0-9_])",
            re.IGNORECASE,
        )
        if pattern.search(visible_text):
            return marker
    return None


__all__ = ["ReactiveSolver"]
