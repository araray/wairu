# src/wairu/solvers/__init__.py
"""
Wairu Solver Strategies

Provides pluggable strategies that influence how the autonomous
iteration loop proceeds.  Three strategies are available:

- **reactive** — No upfront plan.  Each iteration evaluated independently.
- **proactive** — Generates a plan upfront and tracks step-by-step execution.
- **hybrid** — Starts proactive, degrades to reactive on repeated failures.

Usage::

    from wairu.solvers import create_solver, SolverMode

    solver = create_solver(SolverMode.HYBRID)
    state = await solver.prepare("Fix all failing tests")
    decision = await solver.before_iteration(state, iteration=1)
    # ... run iteration ...
    decision = await solver.after_iteration(state, iteration=1, result=result)
"""

from __future__ import annotations

from typing import Any

from wairu.solvers.base import (
    PlanStep,
    SolverAction,
    SolverDecision,
    SolverMode,
    SolverState,
    SolverStrategy,
    SummarizePolicy,
    make_summarize_step,
)
from wairu.solvers.hybrid import HybridSolver
from wairu.solvers.proactive import ProactiveSolver
from wairu.solvers.reactive import ReactiveSolver
from wairu.solvers.summarizer import (
    DefaultObjectiveAwareSummarizer,
    ObjectiveAwareSummarizer,
)

_REGISTRY: dict[SolverMode, type[SolverStrategy]] = {
    SolverMode.REACTIVE: ReactiveSolver,
    SolverMode.PROACTIVE: ProactiveSolver,
    SolverMode.HYBRID: HybridSolver,
}


def create_solver(
    mode: SolverMode | str = SolverMode.HYBRID,
    config: dict[str, Any] | None = None,
    grimoire_runtime: Any | None = None,
) -> SolverStrategy:
    """Factory function to create a solver by mode.

    Args:
        mode: Solver mode (string or enum).  Default: ``hybrid``.
        config: Optional configuration dict passed to the solver.
        grimoire_runtime: Optional shared Grimoire runtime (W2) — the
            proactive/hybrid solvers render their corrective augmentations
            from the wairu-core pack through it (a session runtime carries
            the user overlay; ``None`` falls back to the bundled pack).

    Returns:
        Configured SolverStrategy instance.

    Raises:
        ValueError: If the mode is unrecognized.
    """
    if isinstance(mode, str):
        try:
            mode = SolverMode(mode.lower())
        except ValueError:
            valid = ", ".join(m.value for m in SolverMode)
            raise ValueError(f"Unknown solver mode '{mode}'. Valid modes: {valid}") from None

    cls = _REGISTRY.get(mode)
    if cls is None:
        raise ValueError(f"No solver registered for mode '{mode.value}'")

    if mode in (SolverMode.PROACTIVE, SolverMode.HYBRID):
        return cls(config=config, grimoire_runtime=grimoire_runtime)
    return cls(config=config)


__all__ = [
    "DefaultObjectiveAwareSummarizer",
    "HybridSolver",
    "ObjectiveAwareSummarizer",
    "PlanStep",
    "ProactiveSolver",
    "ReactiveSolver",
    "SolverAction",
    "SolverDecision",
    "SolverMode",
    "SolverState",
    "SolverStrategy",
    "SummarizePolicy",
    "create_solver",
    "make_summarize_step",
]
