# src/wairu/solvers/hybrid.py
"""
Hybrid Solver Strategy

Combines proactive planning with reactive fallback.  Starts in proactive
mode with an upfront plan.  If the plan fails repeatedly (replan threshold
exceeded), degrades gracefully to reactive mode for the remainder of the
session.

This is the default solver strategy per the spec configuration.

Best for:
    - Most autonomous sessions (general-purpose default).
    - Tasks where planning helps but adaptability is needed.
    - Long sessions that may encounter unexpected obstacles.

Configuration keys:
    - ``max_replans_before_reactive`` (int, default 2): Switch to reactive
      mode after this many failed replans.
    - Plus all config keys from ReactiveSolver and ProactiveSolver.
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
from wairu.solvers.proactive import ProactiveSolver
from wairu.solvers.reactive import ReactiveSolver

logger = logging.getLogger(__name__)


class HybridSolver(SolverStrategy):
    """Hybrid solver — proactive with reactive fallback.

    Delegates to ``ProactiveSolver`` initially.  When the proactive
    solver's replan count exceeds the threshold, switches to
    ``ReactiveSolver`` for the remainder of the session.

    The switch is one-way: once in reactive mode, the solver stays
    reactive.  This prevents oscillation between modes.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        summarizer: Any | None = None,
        grimoire_runtime: Any | None = None,
    ) -> None:
        super().__init__(config)
        # The proactive delegate owns the DDS-03 summarize-step wiring
        # (insertion + inline execution); pass the summarizer through.
        # W2: the Grimoire runtime (corrective-augmentation spells) rides
        # along to the proactive delegate.
        self._proactive = ProactiveSolver(
            config, summarizer=summarizer, grimoire_runtime=grimoire_runtime
        )
        self._reactive = ReactiveSolver(config)
        self._is_reactive = False
        self._switch_iteration: int | None = None

    @property
    def mode(self) -> SolverMode:
        return SolverMode.HYBRID

    @property
    def active_mode(self) -> SolverMode:
        """The currently active sub-mode (proactive or reactive)."""
        return SolverMode.REACTIVE if self._is_reactive else SolverMode.PROACTIVE

    @property
    def _delegate(self) -> SolverStrategy:
        """Return the currently active delegate solver."""
        return self._reactive if self._is_reactive else self._proactive

    async def prepare(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
    ) -> SolverState:
        """Initialize both sub-solvers, start in proactive mode.

        Args:
            goal: The primary goal string.
            context: Optional context dict.

        Returns:
            Initialized SolverState from the proactive solver.
        """
        self._is_reactive = False
        self._switch_iteration = None

        # Prepare both solvers — proactive is primary
        proactive_state = await self._proactive.prepare(goal, context)
        await self._reactive.prepare(goal, context)

        self._state = proactive_state
        logger.debug("HybridSolver prepared in proactive mode for goal: %s", goal[:60])
        return self._state

    async def before_iteration(
        self,
        state: SolverState,
        iteration: int,
    ) -> SolverDecision:
        """Delegate to active sub-solver's before_iteration.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.

        Returns:
            SolverDecision from the active delegate.
        """
        # Keep reactive solver's state in sync
        if self._is_reactive and self._reactive.state is not None:
            self._reactive.state.iteration_count = state.iteration_count
            self._reactive.state.failure_count = state.failure_count
            self._reactive.state.total_failures = state.total_failures

        decision = await self._delegate.before_iteration(state, iteration)

        # Tag the decision with the active mode
        decision.metadata["active_mode"] = self.active_mode.value
        return decision

    async def after_iteration(
        self,
        state: SolverState,
        iteration: int,
        result: dict[str, Any],
    ) -> SolverDecision:
        """Evaluate iteration and potentially switch modes.

        When the proactive delegate returns REPLAN:
            - If under replan threshold: allow it and proceed.
            - If at/over threshold: switch to reactive mode.

        When the proactive delegate returns ESCALATE due to exhausted
        replans: switch to reactive instead of escalating immediately.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.
            result: Iteration result dict.

        Returns:
            SolverDecision.
        """
        max_replans = self._config.get("max_replans_before_reactive", 2)

        decision = await self._delegate.after_iteration(state, iteration, result)

        # Check if we should switch from proactive to reactive
        if not self._is_reactive:
            should_switch = False

            if decision.action == SolverAction.REPLAN:
                # Check if proactive has exceeded its replan budget
                if self._proactive._replan_count >= max_replans:
                    should_switch = True
                    logger.info(
                        "HybridSolver: proactive replan limit (%d) reached, "
                        "switching to reactive at iteration %d",
                        max_replans,
                        iteration,
                    )
                else:
                    # Allow the replan to proceed
                    return decision

            elif decision.action == SolverAction.ESCALATE:
                # Proactive wants to escalate — try reactive first
                if "replan" in decision.reason.lower() or "failure" in decision.reason.lower():
                    should_switch = True
                    logger.info(
                        "HybridSolver: proactive escalation intercepted, "
                        "switching to reactive at iteration %d",
                        iteration,
                    )

            if should_switch:
                self._switch_to_reactive(state, iteration)

                # Re-evaluate with reactive solver
                decision = await self._reactive.after_iteration(state, iteration, result)
                decision.metadata["mode_switched"] = True
                decision.metadata["switch_reason"] = (
                    f"Proactive failed after {self._proactive._replan_count} replans"
                )

        # Update history in our state
        state.last_action = decision.action
        decision.metadata["active_mode"] = self.active_mode.value
        return decision

    async def on_replan(
        self,
        state: SolverState,
        reason: str = "",
    ) -> list[str]:
        """Delegate replanning to the active sub-solver.

        Only the proactive solver actually replans.  The reactive solver
        returns an empty list.

        Args:
            state: Current solver state.
            reason: Why replanning was triggered.

        Returns:
            List of new plan step descriptions.
        """
        return await self._delegate.on_replan(state, reason)

    def _switch_to_reactive(self, state: SolverState, iteration: int) -> None:
        """Switch from proactive to reactive mode.

        Transfers relevant state and marks the switch point.

        Args:
            state: Current solver state to update.
            iteration: Iteration where the switch occurred.
        """
        self._is_reactive = True
        self._switch_iteration = iteration

        # Transfer state to reactive solver
        if self._reactive.state is not None:
            self._reactive.state.iteration_count = state.iteration_count
            self._reactive.state.failure_count = 0  # Reset failures for fresh start
            self._reactive.state.total_failures = state.total_failures

        state.failure_count = 0  # Reset on mode switch

    def get_status(self) -> dict[str, Any]:
        """Extended status with hybrid-specific info."""
        status = super().get_status()
        status["active_mode"] = self.active_mode.value
        status["switch_iteration"] = self._switch_iteration
        status["proactive_replans"] = self._proactive._replan_count

        # Include proactive plan detail if still in proactive mode
        if not self._is_reactive and self._state and self._state.plan:
            status["plan_detail"] = [
                {
                    "index": s.index,
                    "description": s.description,
                    "status": s.status,
                }
                for s in self._state.plan
            ]

        return status


__all__ = ["HybridSolver"]
