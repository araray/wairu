# src/wairu/solvers/base.py
"""
Solver Strategy Base Classes

Provides the abstract base class and supporting data structures for
solver strategies.  A solver influences the autonomous iteration loop
by providing prompt augmentation, plan management, and per-iteration
decision-making.

The solver does NOT replace ``AutonomousSession`` — it provides advisory
hooks that the session can call at key points in its lifecycle.

Design goals:
    - Backward-compatible: sessions work fine without a solver.
    - Minimal coupling: solver reads iteration results, returns decisions.
    - Strategy pattern: swap reactive/proactive/hybrid at runtime via config.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SolverAction(str, Enum):
    """Decision returned by a solver after each iteration."""

    CONTINUE = "continue"
    """Proceed to next iteration normally."""

    REPLAN = "replan"
    """Current plan is stale or failed — regenerate plan before next iteration."""

    ESCALATE = "escalate"
    """Human intervention needed — escalate to user."""

    COMPLETE = "complete"
    """Goal is achieved — stop the loop."""

    ABORT = "abort"
    """Unrecoverable failure — stop the loop with error."""


class SolverMode(str, Enum):
    """Available solver strategies."""

    REACTIVE = "reactive"
    PROACTIVE = "proactive"
    HYBRID = "hybrid"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SolverDecision:
    """Result of a solver evaluating an iteration outcome.

    Attributes:
        action: What the loop should do next.
        prompt_augmentation: Extra text to prepend/append to the next
            iteration's prompt.  Empty string if none.
        reason: Human-readable explanation of the decision.
        confidence: Solver's confidence in the decision (0.0-1.0).
        metadata: Arbitrary solver-specific data.
    """

    action: SolverAction = SolverAction.CONTINUE
    prompt_augmentation: str = ""
    reason: str = ""
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanStep:
    """A single step in a solver's plan.

    Attributes:
        index: 0-based step index.
        description: Human-readable step description.
        status: Current status (pending, active, done, failed, skipped).
        result_summary: Brief summary of iteration result that addressed this step.
        started_at: When execution of this step began.
        completed_at: When execution of this step finished.
        planned_input: Structured input specified by the plan before
            dependency or environment resolution.
        resolved_context: Actual execution context after any resolution.
        output: Structured result summary for post-hoc trace debugging.
        kind: Machine-readable step kind. ``"generic"`` preserves existing
            behavior; ``"summarize"`` marks an objective-aware summary step.
    """

    index: int
    description: str
    status: str = "pending"
    result_summary: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    planned_input: Optional[dict[str, Any]] = None
    resolved_context: Optional[dict[str, Any]] = None
    output: Optional[dict[str, Any]] = None
    kind: str = "generic"


@dataclass
class SummarizePolicy:
    """User-configurable policy for proactive summarize-step insertion."""

    enabled: bool = False
    threshold_tokens: int = 40_000
    summary_max_tokens: int = 4_000
    strategy: str = "abstractive"

    @classmethod
    def from_config(cls, section: Any) -> "SummarizePolicy":
        """Build a policy from a ``[wairu.solver.summarize]`` config section.

        Missing or malformed keys fall back to the dataclass defaults;
        a non-dict ``section`` yields the (disabled) default policy.
        """
        if not isinstance(section, dict):
            return cls()
        defaults = cls()
        return cls(
            enabled=bool(section.get("enabled", defaults.enabled)),
            threshold_tokens=_coerce_positive_int(
                section.get("threshold_tokens"), defaults.threshold_tokens
            ),
            summary_max_tokens=_coerce_positive_int(
                section.get("summary_max_tokens"), defaults.summary_max_tokens
            ),
            strategy=str(section.get("strategy", defaults.strategy)),
        )


@dataclass
class SolverState:
    """Mutable state maintained by a solver across iterations.

    Attributes:
        goal: The original goal string.
        plan: Ordered list of plan steps (may be empty for reactive).
        current_step_index: Index of the active plan step (-1 if no plan).
        iteration_count: Number of iterations completed.
        failure_count: Number of consecutive failures.
        total_failures: Cumulative failure count.
        last_action: Most recent SolverAction taken.
        history: List of (iteration_num, SolverDecision) pairs.
        created_at: When the solver state was initialized.
        extra: Solver-specific additional state.
    """

    goal: str
    plan: list[PlanStep] = field(default_factory=list)
    current_step_index: int = -1
    iteration_count: int = 0
    failure_count: int = 0
    total_failures: int = 0
    last_action: SolverAction = SolverAction.CONTINUE
    history: list[tuple[int, SolverDecision]] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Plan helpers
    # ------------------------------------------------------------------

    @property
    def active_step(self) -> Optional[PlanStep]:
        """Return the currently active plan step, or None."""
        if 0 <= self.current_step_index < len(self.plan):
            return self.plan[self.current_step_index]
        return None

    @property
    def plan_progress(self) -> float:
        """Fraction of plan steps completed (0.0-1.0)."""
        if not self.plan:
            return 0.0
        done = sum(1 for s in self.plan if s.status == "done")
        return done / len(self.plan)

    @property
    def remaining_steps(self) -> list[PlanStep]:
        """Plan steps not yet completed."""
        return [s for s in self.plan if s.status in ("pending", "active")]

    def advance_step(self, result_summary: str = "") -> Optional[PlanStep]:
        """Mark current step done and advance to the next pending step.

        Args:
            result_summary: Brief summary of the iteration result.

        Returns:
            The newly active PlanStep, or None if plan is finished.
        """
        now = datetime.now(timezone.utc)

        # Mark current step done
        if self.active_step is not None:
            self.active_step.status = "done"
            self.active_step.result_summary = result_summary
            self.active_step.completed_at = now

        # Find next pending step
        for step in self.plan:
            if step.status == "pending":
                step.status = "active"
                step.started_at = now
                self.current_step_index = step.index
                return step

        self.current_step_index = -1
        return None

    def fail_step(self, reason: str = "") -> None:
        """Mark the current step as failed."""
        if self.active_step is not None:
            self.active_step.status = "failed"
            self.active_step.result_summary = reason
            self.active_step.completed_at = datetime.now(timezone.utc)

    def set_plan(self, descriptions: list[str]) -> None:
        """Replace the plan with a new list of step descriptions.

        Args:
            descriptions: Ordered list of step descriptions.
        """
        self.plan = [PlanStep(index=i, description=desc) for i, desc in enumerate(descriptions)]
        self.current_step_index = -1

        # Activate the first step
        if self.plan:
            self.plan[0].status = "active"
            self.plan[0].started_at = datetime.now(timezone.utc)
            self.current_step_index = 0

    def set_plan_typed(self, steps: list[dict[str, Any]]) -> None:
        """Replace the plan with structured step specifications.

        Each step mapping must contain ``description`` and may include
        ``planned_input``, ``resolved_context``, or ``output``.  This is
        additive to :meth:`set_plan`; existing callers that only have step
        descriptions should keep using the string-based method.
        """
        self.plan = [
            PlanStep(
                index=i,
                description=str(step["description"]),
                kind=str(step.get("kind", "generic")),
                planned_input=_optional_dict(step.get("planned_input")),
                resolved_context=_optional_dict(step.get("resolved_context")),
                output=_optional_dict(step.get("output")),
            )
            for i, step in enumerate(steps)
        ]
        self.current_step_index = -1

        if self.plan:
            self.plan[0].status = "active"
            self.plan[0].started_at = datetime.now(timezone.utc)
            self.current_step_index = 0

    def record_step_execution(
        self,
        resolved_context: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
    ) -> None:
        """Attach execution trace data to the active plan step.

        Values should be summary-level metadata, not raw file contents,
        full prompts, secrets, or large tool outputs.
        """
        step = self.active_step
        if step is None:
            return
        if resolved_context is not None:
            step.resolved_context = resolved_context
        if output is not None:
            step.output = output

    def maybe_insert_summarize_step(
        self,
        observation_tokens: int,
        policy: SummarizePolicy | None = None,
        derive_objective: Callable[["SolverState", PlanStep], Any] | None = None,
    ) -> bool:
        """Insert an objective-aware summarize step before the next work step."""
        policy = policy or SummarizePolicy()
        if not policy.enabled or observation_tokens <= policy.threshold_tokens:
            return False

        insertion_index, next_step = self._next_summarizable_step()
        if insertion_index is None or next_step is None:
            return False

        source_ref = "@last_observation"
        if _has_existing_summarize_step(self.plan, source_ref):
            return False

        target_step_index = insertion_index + 1
        objective = (
            derive_objective(self, next_step)
            if derive_objective is not None
            else {
                "purpose": f"enable next step: {next_step.description}",
                "target_audience": f"plan_step_{target_step_index}",
                "max_tokens": policy.summary_max_tokens,
            }
        )
        summarize_step = make_summarize_step(
            index=insertion_index,
            source_ref=source_ref,
            summary_objective=objective,
            strategy=policy.strategy,
            next_step_index=target_step_index,
            description=f"[auto] Summarize observation for: {next_step.description[:80]}",
        )

        for step in self.plan:
            if step.status == "active":
                step.status = "pending"
                step.started_at = None

        self.plan.insert(insertion_index, summarize_step)
        self._renumber_plan()
        summarize_step.status = "active"
        summarize_step.started_at = datetime.now(timezone.utc)
        self.current_step_index = summarize_step.index
        return True

    def _next_summarizable_step(self) -> tuple[int | None, PlanStep | None]:
        """Return the first active/pending non-summarize step."""
        for index, step in enumerate(self.plan):
            if step.kind != "summarize" and step.status in {"active", "pending"}:
                return index, step
        return None, None

    def _renumber_plan(self) -> None:
        """Ensure plan step indices match list order."""
        for index, step in enumerate(self.plan):
            step.index = index


def _optional_dict(value: Any) -> dict[str, Any] | None:
    """Return a shallow dict copy for mapping-like trace values."""
    return dict(value) if isinstance(value, dict) else None


def _coerce_positive_int(value: Any, default: int) -> int:
    """Coerce a config value to a positive int, falling back to ``default``."""
    if value is None or isinstance(value, bool):
        return default
    try:
        coerced = int(value)
    except (TypeError, ValueError):
        return default
    return coerced if coerced > 0 else default


def make_summarize_step(
    *,
    index: int,
    source_ref: str,
    summary_objective: Any,
    strategy: str = "abstractive",
    next_step_index: int | None = None,
    description: str | None = None,
) -> PlanStep:
    """Create a conventional objective-aware summarize plan step."""
    objective = _objective_to_dict(summary_objective)
    purpose = str(objective.get("purpose") or "the next step")
    max_tokens = objective.get("max_tokens", 2_000)
    planned_input: dict[str, Any] = {
        "source_ref": source_ref,
        "summary_objective": objective,
        "summarizer_strategy": strategy,
    }
    if next_step_index is not None:
        planned_input["next_step_index"] = next_step_index

    return PlanStep(
        index=index,
        kind="summarize",
        description=description
        or f"Summarize {source_ref} for {purpose} (max {max_tokens} tokens)",
        planned_input=planned_input,
    )


def _objective_to_dict(value: Any) -> dict[str, Any]:
    """Normalize summary objective shapes without importing llmcore."""
    if value is None:
        return {"purpose": "prepare context for the next step", "max_tokens": 2_000}
    if isinstance(value, dict):
        objective = dict(value)
    elif is_dataclass(value) and not isinstance(value, type):
        objective = asdict(value)
    else:
        objective = {"purpose": str(value)}

    objective.setdefault("purpose", "prepare context for the next step")
    objective.setdefault("max_tokens", 2_000)
    return objective


def _has_existing_summarize_step(
    plan: list[PlanStep],
    source_ref: str,
) -> bool:
    """Avoid inserting duplicate summarize steps for the same observation/target."""
    for step in plan:
        planned_input = step.planned_input or {}
        if (
            step.kind == "summarize"
            and planned_input.get("source_ref") == source_ref
            and step.status in {"active", "pending"}
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class SolverStrategy(ABC):
    """Abstract base for solver strategies.

    A solver is instantiated once per autonomous session and called at
    key lifecycle points.  It maintains a ``SolverState`` and returns
    ``SolverDecision`` objects that the iteration loop acts upon.

    Subclasses must implement:
        - ``prepare()`` — initialize state for a new goal.
        - ``before_iteration()`` — pre-iteration hook (prompt augmentation).
        - ``after_iteration()`` — post-iteration evaluation.

    Optional overrides:
        - ``on_replan()`` — called when ``REPLAN`` is requested.
        - ``get_status()`` — return a serializable status dict.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize the solver with optional configuration.

        Args:
            config: Solver-specific configuration dict.  Keys depend on
                the concrete strategy.
        """
        self._config = config or {}
        self._state: Optional[SolverState] = None

    @property
    def state(self) -> Optional[SolverState]:
        """Current solver state, or None if not yet prepared."""
        return self._state

    @property
    def mode(self) -> SolverMode:
        """The solver mode this strategy implements."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    @abstractmethod
    async def prepare(self, goal: str, context: dict[str, Any] | None = None) -> SolverState:
        """Initialize solver state for a new goal.

        Called once at the start of an autonomous session.

        Args:
            goal: The primary goal string.
            context: Optional context dict (e.g. from ContextSynthesizer).

        Returns:
            Initialized SolverState.
        """

    @abstractmethod
    async def before_iteration(
        self,
        state: SolverState,
        iteration: int,
    ) -> SolverDecision:
        """Pre-iteration hook.

        Called before each iteration.  The returned decision's
        ``prompt_augmentation`` is prepended to the iteration prompt.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.

        Returns:
            SolverDecision with optional prompt augmentation.
        """

    @abstractmethod
    async def after_iteration(
        self,
        state: SolverState,
        iteration: int,
        result: dict[str, Any],
    ) -> SolverDecision:
        """Post-iteration evaluation.

        Called after each iteration with the result dict.  The returned
        decision tells the loop what to do next.

        Args:
            state: Current solver state.
            iteration: 1-based iteration number.
            result: Iteration result dict from AutonomousSession.run_iteration().

        Returns:
            SolverDecision indicating next action.
        """

    async def on_replan(
        self,
        state: SolverState,
        reason: str = "",
    ) -> list[str]:
        """Generate a new plan.

        Called when ``after_iteration()`` returns ``REPLAN``.  The default
        implementation returns an empty list (no plan).

        Args:
            state: Current solver state.
            reason: Why replanning was triggered.

        Returns:
            List of plan step descriptions.
        """
        return []

    def get_status(self) -> dict[str, Any]:
        """Return a serializable status dict for monitoring.

        Returns:
            Status dict with solver mode, state, and plan info.
        """
        if self._state is None:
            return {"mode": self.mode.value, "initialized": False}

        return {
            "mode": self.mode.value,
            "initialized": True,
            "goal": self._state.goal,
            "iteration_count": self._state.iteration_count,
            "failure_count": self._state.failure_count,
            "total_failures": self._state.total_failures,
            "last_action": self._state.last_action.value,
            "plan_steps": len(self._state.plan),
            "plan_progress": self._state.plan_progress,
            "current_step": (
                self._state.active_step.description if self._state.active_step else None
            ),
        }


__all__ = [
    "PlanStep",
    "SolverAction",
    "SolverDecision",
    "SolverMode",
    "SolverState",
    "SolverStrategy",
    "SummarizePolicy",
    "make_summarize_step",
]
