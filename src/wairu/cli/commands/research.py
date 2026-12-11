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

import asyncio
import logging
from contextlib import ExitStack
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

def _render_research_goal(topic: str, early_config: Optional[dict[str, Any]]) -> str:
    """Render the ``research/goal`` spell for *topic* (W2).

    Built from the shared control plane composed per ``[wairu.grimoire]``
    (so a user overlay can override the research framing).  Fail-loud: a
    broken overlay aborts the command with a clear error instead of
    silently falling back to a hardcoded template (there is none left).
    """
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    wairu_section = (early_config or {}).get("wairu", {})
    grimoire_section = (
        wairu_section.get("grimoire", {}) if isinstance(wairu_section, dict) else {}
    )
    runtime = build_grimoire_runtime(
        grimoire_section if isinstance(grimoire_section, dict) else {}
    )
    return runtime.render("research/goal", topic=topic.strip())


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
    max_hours: float | None = None,
    early_config: Optional[dict[str, Any]] = None,
    evidence_output: Path | None = None,
    retain_artifacts: bool = False,
    resume: bool = False,
    skip_unknown_effect: str | None = None,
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
        evidence_output: New private file for captured imported-document passages.
        retain_artifacts: Retain the report and evidence under workspace artifact quota.
        resume: Continue a saved study or deliver its sealed report.
        skip_unknown_effect: Reviewed Darwin invocation to skip while continuing a study.
    """
    if resume:
        try:
            asyncio.run(_resume_research(
                topic=topic, config=config, provider=provider, model=model, engine=engine,
                output=output, evidence_output=evidence_output, retain=retain_artifacts,
                max_iterations=max_iterations, max_cost=max_cost, max_hours=max_hours,
                early_config=early_config, skip_unknown_effect=skip_unknown_effect,
            ))
        except Exception as exc:
            console.print(str(exc), markup=False)
            raise SystemExit(2) from exc
        return
    if skip_unknown_effect is not None:
        console.print("--skip-unknown-effect requires --resume.", markup=False)
        raise SystemExit(2)

    depth_key = (depth or "medium").strip().lower()
    if depth_key not in _DEPTH_PRESETS:
        valid = ", ".join(_DEPTH_PRESETS)
        console.print(f"[red]Unknown depth '{depth}'. Valid: {valid}[/red]")
        raise SystemExit(2)

    preset_iterations, preset_cost = _DEPTH_PRESETS[depth_key]
    effective_iterations = max_iterations if max_iterations is not None else preset_iterations
    effective_cost = max_cost if max_cost is not None else preset_cost

    if evidence_output is not None:
        evidence_output = evidence_output.expanduser()
        try:
            if output is not None and evidence_output.resolve() == output.expanduser().resolve():
                raise ValueError("Choose different files for the report and the evidence receipt.")
            if evidence_output.exists() or evidence_output.is_symlink():
                raise ValueError("Choose a new file for the evidence receipt, or resume its pending delivery.")
            evidence_output = evidence_output.parent.resolve(strict=True) / evidence_output.name
        except (OSError, RuntimeError, ValueError) as exc:
            console.print(str(exc), markup=False)
            raise SystemExit(2) from exc

    # Decompose the research goal into explicit sub-goals for medium/deep runs
    # (each sub-goal costs one LLM call up front). Shallow stays single-goal.
    auto_decompose = depth_key in ("medium", "deep")

    try:
        goal = _render_research_goal(topic, early_config)
    except Exception as e:
        console.print(f"[red]Grimoire control plane failed to start: {e}[/red]")
        raise SystemExit(2) from e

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
        max_hours=max_hours if max_hours is not None else 2.0,
        max_cost=effective_cost,
        dry_run=False,
        early_config=early_config,
        final_output_path=output,
        auto_decompose=auto_decompose,
        research=True,
        evidence_output=evidence_output,
        retain_artifacts=retain_artifacts,
        research_topic=topic,
    )


async def _resume_research(
    *, topic: str, config: Path | None, provider: str | None, model: str | None, engine: str | None,
    output: Path | None, evidence_output: Path | None, retain: bool,
    max_iterations: int | None, max_cost: float | None, max_hours: float | None,
    early_config: dict[str, Any] | None, skip_unknown_effect: str | None,
) -> None:
    from wairu.cli.commands.fly import _create_state_manager, _finish_research_delivery, _run_autonomous
    from wairu.sessions.research_delivery import RESEARCH_DELIVERY_PHASE, load_research_delivery
    from wairu.sessions.research_run import restore_research_plan

    with ExitStack() as leases:
        manager = _create_state_manager(config_path=config, leases=leases)
        if manager is None:
            raise ValueError("Research delivery needs its checkpoint store.")
        state = await manager.load()
        if not state.is_empty and state.extra.get("checkpoint_workspace") != str(Path.cwd().resolve()):
            raise ValueError("Resume this research in its original workspace.")
        if state.phase == RESEARCH_DELIVERY_PHASE:
            delivery = load_research_delivery(state, topic, output=output, evidence_output=evidence_output, retain=retain)
            if engine is not None and engine.strip().lower() not in ("auto", state.extra.get("execution_engine")):
                raise ValueError("Resume this research delivery with its original engine.")
            if skip_unknown_effect is not None:
                raise ValueError("No unresolved invocation matches --skip-unknown-effect.")
            await _finish_research_delivery(manager, delivery, config_path=config, resumed=True)
            return
        plan, report, evidence = restore_research_plan(
            state, topic, output=output, evidence_output=evidence_output, retain=retain,
        )
        await _run_autonomous(
            goal=plan["goal"], config=config,
            provider=provider if provider is not None else plan["provider"],
            model=model if model is not None else (None if provider is not None else plan["model"]),
            engine=engine, resume=True, warm_up=None, dry_run=False, early_config=early_config,
            max_iterations=max_iterations if max_iterations is not None else plan["max_iterations"],
            max_cost=max_cost if max_cost is not None else plan["max_cost"],
            max_hours=max_hours if max_hours is not None else plan["max_hours"],
            auto_decompose=plan["auto_decompose"], final_output_path=report, evidence_output=evidence,
            retain_artifacts=plan["retain_artifacts"], research=True, research_topic=topic,
            research_state_manager=manager, skip_unknown_effect=skip_unknown_effect,
        )


__all__ = ["research_command"]
