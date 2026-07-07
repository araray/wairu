# src/wairu/cli/commands/research.py
"""Wairu Research Command — deep-research autonomous mode.

A thin specialization of ``wairu fly`` tuned for open-ended research tasks.
It frames the user's topic as an autonomous research goal, raises the
iteration / cost ceilings, and (optionally) writes the final report to a file.

The heavy lifting (cognitive cycle, tool dispatch, solver, transcript export)
is exactly the same as ``wairu fly`` — research is just a preset of defaults
plus a research-oriented goal prefix.  This keeps a single execution path so
improvements to ``fly`` flow through automatically.

Usage::

    wairu research "Latest advances in RLHF"
    wairu research "Compare DPO vs PPO" --depth shallow --output report.md
    wairu research "Survey graph RAG approaches" --depth deep --max-cost 8
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from rich.console import Console

from wairu.cli.commands.fly import fly_command

logger = logging.getLogger(__name__)
console = Console()

# Depth presets — map a user-facing word to (iterations, max_cost_usd).
# These are starting ceilings; the agent still stops early on GOAL_COMPLETE.
_DEPTH_PRESETS: dict[str, tuple[int, float]] = {
    "shallow": (8, 2.0),
    "medium": (20, 6.0),
    "deep": (40, 15.0),
}

_RESEARCH_GOAL_TEMPLATE = (
    "Research the following topic and produce a structured report with "
    "citations and confidence levels. Use web_search to find sources, "
    "web_fetch to read them, and cross-reference multiple sources before "
    "stating a claim. Topic: {topic}\n\n"
    "Sources you discover are tracked and deduplicated automatically; call "
    "get_sources to review what has been gathered, and format_citations to "
    "produce the numbered reference list for the report.\n\n"
    "Before writing the final report, run a verification pass: call "
    "research_verify (optionally passing your key claims) to check each claim "
    "against the gathered sources. Revise or drop any claim it marks "
    "'unsupported' or 'uncertain', and cite the supporting source ids it "
    "returns.\n\n"
    "Your final response MUST be a markdown report with:\n"
    "- a concise summary (2-3 sentences)\n"
    "- key findings (bulleted, each citing a source by its [n] number)\n"
    "- areas of disagreement or uncertainty\n"
    "- open questions for further research\n"
    "- a '## References' section produced by format_citations\n"
    "Cite every claim. Prefer primary sources over secondary ones."
)


def research_command(
    topic: str,
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    engine: Optional[str] = None,
    depth: str = "medium",
    output: Optional[Path] = None,
    max_iterations: Optional[int] = None,
    max_cost: Optional[float] = None,
    max_hours: float = 2.0,
    early_config: Optional[dict[str, Any]] = None,
) -> None:
    """Run an autonomous research session.

    Args:
        topic: The research topic / question.
        config: Path to configuration file.
        provider: LLM provider override.
        model: Model override.
        engine: Execution engine override ("lite", "darwin", "auto").
        depth: Preset ceiling — "shallow", "medium", or "deep".
        output: Optional path to write the final report to.
        max_iterations: Override the depth preset's iteration ceiling.
        max_cost: Override the depth preset's cost ceiling (USD).
        max_hours: Maximum runtime in hours (default 2.0).
        early_config: Pre-loaded config dict.
    """
    depth_key = (depth or "medium").strip().lower()
    if depth_key not in _DEPTH_PRESETS:
        valid = ", ".join(_DEPTH_PRESETS)
        console.print(f"[red]Unknown depth '{depth}'. Valid: {valid}[/red]")
        raise SystemExit(2)

    preset_iterations, preset_cost = _DEPTH_PRESETS[depth_key]
    effective_iterations = max_iterations if max_iterations is not None else preset_iterations
    effective_cost = max_cost if max_cost is not None else preset_cost

    # Decompose the research goal into explicit sub-goals for medium/deep runs
    # (each sub-goal costs one LLM call up front). Shallow stays single-goal.
    auto_decompose = depth_key in ("medium", "deep")

    goal = _RESEARCH_GOAL_TEMPLATE.format(topic=topic.strip())

    console.print(f"[bold magenta]🔬 Research mode[/bold magenta] [dim]({depth_key})[/dim]")
    console.print(f"[dim]Topic: {topic}[/dim]")
    if output:
        console.print(f"[dim]Report will be exported to: {output}[/dim]")
    console.print()

    # Delegate to the same machinery as `fly`. The transcript auto-export
    # (governed by [wairu.transcript]) captures the full session; if the
    # user gave --output we additionally write the final agent response
    # (the report) to that path.
    fly_command(
        goal=goal,
        config=config,
        provider=provider,
        model=model,
        engine=engine,
        resume=False,
        warm_up=None,
        max_iterations=effective_iterations,
        max_hours=max_hours,
        max_cost=effective_cost,
        dry_run=False,
        early_config=early_config,
        final_output_path=output,
        auto_decompose=auto_decompose,
        research=True,
    )


__all__ = ["research_command"]
