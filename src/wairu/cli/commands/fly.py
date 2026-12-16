# src/wairu/cli/commands/fly.py
"""
Wairu Fly Command - Autonomous Operation Mode

This command starts autonomous operation with a specified goal.
The agent will work toward the goal using Darwin's cognitive cycle,
making decisions and taking actions until completion or constraints are hit.

Usage:
    wairu fly "Your goal here" [OPTIONS]

Features:
- Goal-driven autonomous execution
- Resource constraints (time, cost, iterations)
- Progress visualization
- Escalation for human decisions
"""

import asyncio
import json
import logging
import os
import re
import signal
from collections.abc import Callable
from contextlib import ExitStack, aclosing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text

from wairu.config import fly_checkpoint_paths, read_fly_config
from wairu.config.resolver import ExplicitProfileError, require_explicit_profile
from wairu.exceptions import ConfigurationError, GrimoireStartupError
from wairu.sessions.checkpoint_metadata import build_checkpoint_extra
from wairu.sessions.darwin_attempts import ATTEMPT_CHECKPOINT_FAILED, FLY_ATTEMPTS, FlyDarwinAttempts
from wairu.sessions.darwin_effects import EFFECT_STOP_REASONS
from wairu.sessions.fly_checkpoint import (
    FLY_DARWIN_ROUTE, MAX_FLY_CHECKPOINT_BYTES, FlyDarwinRoute, FlyRouteError, fly_checkpoint_workspace, read_fly_checkpoint,
    select_fly_checkpoint,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.research_context import RESEARCH_CONTEXT_LIMIT, ResearchContextLimit
from wairu.sessions.research_delivery import RESEARCH_DELIVERY_PHASE
from wairu.tui.components import display_error

logger = logging.getLogger(__name__)
console = Console()
_GOAL_DIGEST = "checkpoint_goal_digest"
_GOAL_PREVIEW_CHARS = 200


class AutonomousStartupError(ValueError):
    """The selected runtime could not start the autonomous run."""

# ── Think-block stripping ─────────────────────────────────────
# Reasoning models (Qwen, DeepSeek-R1, etc.) wrap internal
# chain-of-thought in <think>…</think> tags.  This is useful for
# debugging but should not be shown in the user-facing Panel.
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _strip_think_blocks(text: str) -> str:
    """Remove ``<think>…</think>`` blocks from model output.

    Returns the remaining text stripped of leading/trailing whitespace.
    If the entire response is a think block, returns an empty string.
    """
    return _THINK_RE.sub("", text).strip()


def _tools_approved_augmentation(session: Any, approved: list[dict[str, Any]]) -> str:
    """Send the original tool arguments back for an exact retry."""
    runtime = getattr(session, "grimoire_runtime", None)
    if runtime is None:
        from wairu.integrations.grimoire_runtime import bundled_runtime

        runtime = bundled_runtime()
    calls = [{"name": offer["tool_name"], "arguments": offer["arguments"]} for offer in approved]
    return runtime.render("wairu/fly/retry_tools_approved", approved_tools=json.dumps(calls, ensure_ascii=False))


def fly_command(
    goal: str,
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    engine: Optional[str] = None,
    resume: bool = False,
    warm_up: Optional[bool] = None,
    max_iterations: int = 10,
    max_hours: float = 24.0,
    max_cost: float = 10.0,
    dry_run: bool = False,
    early_config: Optional[dict[str, Any]] = None,
    final_output_path: Optional[Path] = None,
    auto_decompose: bool = False,
    persona: Optional[str] = None,
    research: bool = False,
    evidence_output: Path | None = None,
    retain_artifacts: bool = False,
    research_topic: str | None = None,
    skip_unknown_effect: str | None = None,
) -> None:
    """
    Start autonomous operation with a goal.

    Args:
        goal: The goal to pursue
        config: Path to configuration file
        provider: LLM provider override
        model: Model override
        engine: Autonomous execution engine override ("lite", "darwin", or "auto")
        persona: Persona to activate (F7); overrides [wairu.persona] default
        resume: Restore previous autonomous state before running
        warm_up: Eagerly warm llmcore providers and embeddings before first use
        max_iterations: Maximum cognitive cycle iterations
        max_hours: Maximum runtime in hours
        max_cost: Maximum cost in USD
        dry_run: If True, plan only without executing
        early_config: Pre-loaded config dict (to avoid re-loading)
        final_output_path: Optional path to write the final agent response to
            (used by `wairu research --output`). When set, the last non-empty
            response text is written to this file after the session completes.
        auto_decompose: If True, decompose the goal into explicit sub-goals via
            the GoalManager (one LLM call per sub-goal). Used by `wairu research`
            for medium/deep depths.
        research: If True, activate the F9 research preset (structured research
            working memory + citation tools). Set by `wairu research`.
        retain_artifacts: Retain the research report and evidence receipt in the workspace catalog.
    """
    try:
        require_explicit_profile(config)
    except ExplicitProfileError as error:
        raise ConfigurationError(str(error)) from None
    console.print("\n[bold blue]🚀 Launching autonomous mode[/bold blue]")
    console.print(f"[dim]Goal: {goal}[/dim]")

    if dry_run:
        console.print("[yellow]DRY RUN - planning only, no execution[/yellow]")

    console.print()

    try:
        asyncio.run(
            _run_autonomous(
                goal=goal,
                config=config,
                provider=provider,
                model=model,
                engine=engine,
                resume=resume,
                warm_up=warm_up,
                max_iterations=max_iterations,
                max_hours=max_hours,
                max_cost=max_cost,
                dry_run=dry_run,
                early_config=early_config,
                final_output_path=final_output_path,
                auto_decompose=auto_decompose,
                persona=persona,
                research=research,
                evidence_output=evidence_output,
                retain_artifacts=retain_artifacts,
                research_topic=research_topic,
                **({"skip_unknown_effect": skip_unknown_effect} if skip_unknown_effect is not None else {}),
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Autonomous operation interrupted by user[/yellow]")
    except GrimoireStartupError:
        raise
    except (AutonomousStartupError, FlyRouteError, ResearchContextLimit) as exc:
        console.print(Text(str(exc), style="red"))
        raise SystemExit(2) from None
    except Exception as e:
        display_error(f"Autonomous operation failed: {e}")
        logger.exception("Fly command failed")
        raise


def _solver_setup_from_config(cfg: Any) -> tuple[str, dict[str, Any]]:
    """Extract the solver strategy and solver config from a loaded config.

    Only the DDS-03 ``[wairu.solver.summarize]`` policy (C-2) is passed
    through to :func:`~wairu.solvers.create_solver`.  The other
    ``[wairu.solver]`` keys are strategy-scoped tuning knobs — e.g.
    ``max_consecutive_failures`` is documented for the *reactive* solver —
    and forwarding the whole section would let the packaged default
    (``3``) silently override the proactive/hybrid code default (``2``),
    delaying replan/escalation by a full failed iteration on every stock
    install.

    Args:
        cfg: The merged config dict (``{"wairu": {"solver": {...}}}``).

    Returns:
        ``(strategy, solver_config)`` — strategy defaults to ``"hybrid"``;
        ``solver_config`` is ``{}`` or ``{"summarize": {...}}``.
    """
    strategy = "hybrid"
    solver_config: dict[str, Any] = {}
    section = cfg.get("wairu", {}).get("solver", {}) if isinstance(cfg, dict) else {}
    if isinstance(section, dict):
        strategy = section.get("default_strategy", "hybrid")
        summarize = section.get("summarize")
        if isinstance(summarize, dict):
            solver_config = {"summarize": summarize}
    return strategy, solver_config


def _apply_smart_router(
    goal: str,
    provider: Optional[str],
    model: Optional[str],
    cfg: Any,
) -> tuple[Optional[str], Optional[str], Optional[Any]]:
    """Resolve the F5 smart-router decision for a fly run (never raises).

    Classifies the goal with llmcore's heuristic GoalClassifier (no extra
    LLM call) and maps the suggested tier to ``[wairu.model_tiers]``.

    Precedence rules:

    * ``--model auto`` → routing is force-enabled for this run (the ``auto``
      sentinel is stripped so it is never used as a literal model name).
    * Any other explicit ``--provider``/``--model`` → routing never applies.
    * Otherwise the ``[wairu.router] enabled`` config gate decides
      (default: disabled).

    The classification is logged even when routing is not applied (debug
    level), so ``--debug`` shows what the router would have done.

    Args:
        goal: The fly goal text.
        provider: The CLI ``--provider`` value (or ``None``).
        model: The CLI ``--model`` value (or ``None``).
        cfg: The merged config dict.

    Returns:
        ``(provider, model, decision)`` — the effective provider/model to
        run with, and the :class:`~wairu.router.RouteDecision` when routing
        applied (``None`` otherwise).
    """
    try:
        from wairu.router import build_router, is_auto_model

        if is_auto_model(model):
            model = None
            enabled_override: Optional[bool] = True
        elif provider is not None or model is not None:
            # Never route over an explicitly pinned provider/model.
            enabled_override = False
        else:
            enabled_override = None  # [wairu.router] enabled decides

        router = build_router(cfg, enabled_override=enabled_override)
        if not router.available:
            logger.debug("Smart router: no [wairu.model_tiers] configured — not routing")
            return provider, model, None

        decision = router.route(goal)
        if decision is not None:
            logger.info(
                "fly goal classified: complexity=%s → tier=%s (%s/%s)",
                decision.complexity,
                decision.tier,
                decision.provider,
                decision.model,
            )
            return decision.provider, decision.model, decision

        # Not applied (disabled, or the tier is unconfigured / classification
        # failed) — still log the classification for visibility.
        classification = router.classify(goal)
        if classification is not None:
            complexity = getattr(classification, "complexity", None)
            tier = getattr(classification, "suggested_model_tier", None)
            logger.debug(
                "fly goal classified: complexity=%s suggested_tier=%s (routing %s)",
                getattr(complexity, "value", complexity),
                getattr(tier, "value", tier),
                "disabled" if not router.enabled else "not applied",
            )
    except Exception as e:
        logger.debug("Smart router skipped (non-fatal): %s", e)
    return provider, model, None


def _apply_persona_tier(
    persona: Optional[str],
    provider: Optional[str],
    model: Optional[str],
    cfg: Any,
    *,
    explicit_pin: bool,
) -> tuple[Optional[str], Optional[str]]:
    """Override ``(provider, model)`` with the persona's model tier (F7).

    A persona (``--persona`` or the ``[wairu.persona]`` default) that carries
    a ``tier`` forces that tier's ``[wairu.model_tiers]`` target — unless the
    user explicitly pinned ``--provider``/``--model`` (which always wins, the
    same rule as F5 routing).  Never raises: a missing persona, no tier, or an
    unconfigured tier target all leave the model unchanged.
    """
    try:
        from wairu.personas import default_persona_name, resolve_persona
        from wairu.router import load_tier_targets

        name = (persona or "").strip() or default_persona_name(cfg)
        if not name:
            return provider, model
        profile = resolve_persona(name, cfg)
    except Exception as e:
        logger.debug("Persona tier resolution skipped (non-fatal): %s", e)
        return provider, model

    if not profile.tier or explicit_pin:
        return provider, model
    target = load_tier_targets(cfg).get(profile.tier)
    if target is None:
        logger.debug(
            "Persona %r tier %r has no [wairu.model_tiers] target — not overriding",
            profile.name,
            profile.tier,
        )
        return provider, model
    console.print(
        f"[dim]persona {profile.name}: tier {profile.tier} → "
        f"{target.provider}/{target.model}[/dim]"
    )
    return target.provider, target.model


async def _run_autonomous(
    goal: str,
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    max_iterations: int,
    max_hours: float,
    max_cost: float,
    dry_run: bool,
    engine: Optional[str] = None,
    resume: bool = False,
    warm_up: Optional[bool] = None,
    early_config: Optional[dict[str, Any]] = None,
    final_output_path: Optional[Path] = None,
    auto_decompose: bool = False,
    persona: Optional[str] = None,
    research: bool = False,
    evidence_output: Path | None = None,
    retain_artifacts: bool = False,
    research_topic: str | None = None,
    skip_unknown_effect: str | None = None,
    research_state_manager: Any = None,
) -> None:
    """
    Run autonomous operation.

    This is the main async entry point for autonomous mode.
    """
    from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
    from wairu.sessions.darwin_stream import DarwinStop

    if skip_unknown_effect is not None and (not resume or dry_run):
        raise ValueError("--skip-unknown-effect requires an executing --resume run.")

    # Calculate deadline
    start_time = datetime.now(timezone.utc)
    deadline = start_time + timedelta(hours=max_hours)

    # Display constraints
    _display_constraints(max_iterations, max_hours, max_cost, deadline)

    session_manager = None
    session = None
    heartbeat = None
    goal_digest = contract_digest({"goal": goal})
    resume_state = None
    execution_engine = _resolve_execution_engine(engine, early_config, config)
    warm_up_enabled = _resolve_warm_up(warm_up, early_config, config)
    checkpoint = ExitStack()
    # Research output and artifact publication has a separate lifecycle.
    recover_completion = not (research or final_output_path or evidence_output or retain_artifacts)

    try:
        effects = None
        attempts = None
        expected_route = None
        recovery_context = ""
        previous_extra = {}
        state_mgr = research_state_manager
        if state_mgr is None:
            def preflight(snapshot: dict[str, Any]) -> None:
                if snapshot.get("session_id") or snapshot.get("iteration"):
                    _admit_fly_checkpoint(
                        snapshot.get("phase"), snapshot.get("extra", {}), snapshot.get("goal_snapshot"),
                        goal=goal, digest=goal_digest, resume=resume, dry_run=dry_run, research=research,
                    )
                elif resume:
                    raise ValueError("No Fly checkpoint is available for --resume.")

            state_mgr = _create_state_manager(
                config_path=config, goal_digest=goal_digest, leases=None if dry_run else checkpoint, preflight=preflight,
            )
        if state_mgr is not None:
            prev_state = state_mgr.state if research_state_manager is None else await state_mgr.load()
            if not prev_state.is_empty:
                previous_extra = prev_state.extra
                completion_ready = prev_state.phase == "completion_ready"
                if research_state_manager is not None:
                    _admit_fly_checkpoint(
                        prev_state.phase, previous_extra, prev_state.goal_snapshot,
                        goal=goal, digest=goal_digest, resume=resume, dry_run=dry_run, research=research,
                    )
                if resume:
                    resume_state = prev_state
                    saved_engine = previous_extra.get("execution_engine")
                    if saved_engine and saved_engine != "auto":
                        explicit_engine = (engine.strip().lower() or "lite") if engine else "auto"
                        if explicit_engine not in ("auto", saved_engine):
                            raise ValueError("Resume this Fly checkpoint with its original engine.")
                        execution_engine = saved_engine
                    if (expected_route := FlyDarwinRoute.from_extra(previous_extra)) is not None:
                        expected_route.assert_selection(provider, model, engine=execution_engine, research=research)
                    if completion_ready:
                        await _publish_saved_darwin_completion(
                            state_mgr, prev_state, goal, execution_engine, dry_run, skip_unknown_effect,
                        )
                        return
                elif not dry_run and completion_ready:
                    raise ValueError("Fly has a completed answer pending. Use --resume with the original goal.")
                elif not dry_run and isinstance(pending := previous_extra.get("darwin_effect"), dict) and (
                    pending.get("state") in ("started", "unknown")
                ):
                    raise ValueError(DarwinEffectCheckpoint.review_message(pending))
        if resume and resume_state is None:
            raise ValueError("No Fly checkpoint is available for --resume.")
        resume_session_id = (getattr(resume_state, "session_id", "") or None) if resume_state else None
        research_evidence = None
        if research or evidence_output is not None or retain_artifacts:
            from wairu.sessions.research_receipt import ResearchEvidence

            saved_evidence = previous_extra.get("research_evidence") if resume_state is not None else None
            research_evidence = (ResearchEvidence.from_snapshot(saved_evidence)
                                 if saved_evidence is not None else ResearchEvidence())
        if research and resume_state is not None:
            if resume_state.iteration >= max_iterations:
                console.print("[yellow]Iteration limit reached. Raise --max-iterations to continue.[/yellow]")
                return
            if resume_state.total_cost_usd >= max_cost:
                console.print("[yellow]Cost limit reached. Raise --max-cost to continue.[/yellow]")
                return
        if resume_state is not None and FLY_ATTEMPTS in previous_extra:
            if (execution_engine != "darwin" and not (execution_engine == "lite" and research)) or not resume_session_id:
                raise ValueError("Resume model usage with its original engine and session.")
            attempts = FlyDarwinAttempts(state_mgr, Path.cwd(), resume_session_id, previous_extra, engine=execution_engine)
            console.print(f"[dim]Restored {execution_engine.capitalize()} usage · {attempts.started} prior attempts · "
                          f"{attempts.unmetered} without usage[/dim]")
            if resume_state.total_cost_usd >= max_cost:
                console.print("[yellow]Cost limit reached[/yellow]")
                return
        if expected_route is not None:
            expected_route.preflight(config)
        if not dry_run and resume_state is not None and (
            previous_extra.get("darwin_effect") or previous_extra.get("darwin_effect_history")
            or previous_extra.get("darwin_recovered_effects")
        ):
            if execution_engine != "darwin" or not resume_session_id:
                raise ValueError("Resume a Darwin effect checkpoint with its original engine and session.")
            effects = DarwinEffectCheckpoint(state_mgr, Path.cwd(), resume_session_id)
            recovery_context = await effects.restore(previous_extra, skip_unknown_effect)
        elif skip_unknown_effect is not None:
            raise ValueError("No unresolved Darwin invocation matches --skip-unknown-effect.")
        if not resume and not dry_run and callable(getattr(type(state_mgr), "start_fresh", None)):
            state_mgr.start_fresh()

        # Route only goals that still need a runtime. Explicit pins beat the
        # persona tier, which in turn beats automatic goal classification.
        from wairu.router import is_auto_model

        cfg = early_config if early_config is not None else read_fly_config(config)
        if expected_route is not None:
            provider, model = expected_route.provider, expected_route.model
        else:
            explicit_pin = provider is not None or (model is not None and not is_auto_model(model))
            provider, model, route_decision = _apply_smart_router(goal, provider, model, cfg)
            if route_decision is not None:
                console.print(f"[dim]{route_decision.note}[/dim]")
            provider, model = _apply_persona_tier(persona, provider, model, cfg, explicit_pin=explicit_pin)

        research_brief = ""
        recovered_passages = []
        research_checkpoint_extra = None
        if research and not dry_run:
            if state_mgr is None:
                raise ValueError("Research needs its checkpoint store.")
            from wairu.sessions.research_run import research_plan

            resume_session_id = resume_session_id or uuid4().hex[:8]
            plan = research_plan(
                topic=research_topic if research_topic is not None else goal, goal=goal,
                provider=provider, model=model, auto_decompose=auto_decompose, max_iterations=max_iterations,
                max_cost=max_cost, max_hours=max_hours,
                output=final_output_path, evidence_output=evidence_output, retain_artifacts=retain_artifacts,
            )
            final_output_path = Path(plan["output"]) if plan["output"] is not None else None
            evidence_output = Path(plan["evidence_output"]) if plan["evidence_output"] is not None else None
            research_checkpoint_extra = {"research_run": plan, "research_last_delivery": False}
            if resume_state is not None:
                research_config = cfg.get("wairu", {}).get("research", {})
                max_passages = research_config.get("recovered_evidence_passages", 6)
                excerpt_chars = research_config.get("recovered_evidence_excerpt_chars", 600)
                if any(type(value) is not int or value < 0 for value in (max_passages, excerpt_chars)):
                    raise ValueError("Recovered evidence limits must be nonnegative integers.")
                from wairu.sessions.research_receipt import render_recovered_passages

                recovered_passages = research_evidence.resume_passages(
                    max_passages=max_passages, excerpt_chars=excerpt_chars,
                )
                research_brief = render_recovered_passages(recovered_passages)

        def require_darwin_admission(candidate):
            if state_mgr is None:
                raise ValueError("Darwin Fly needs its checkpoint store before executing tools.")
            if getattr(candidate, "_darwin_model_checkpoint_available", False) is not True:
                raise ValueError("Darwin Fly needs model attempt admission support from llmcore.")

        async def admit_runtime(candidate):
            if candidate.execution_engine == "darwin" and not (dry_run or research):
                require_darwin_admission(candidate)
                route = FlyDarwinRoute.from_session(candidate)
                if expected_route is not None:
                    if route != expected_route:
                        raise FlyRouteError("The saved Darwin Fly route could not be restored.")
                else:
                    await state_mgr.checkpoint(
                        session_id=candidate.session_id,
                        extra={"execution_engine": "darwin", FLY_DARWIN_ROUTE: route.to_dict()},
                    )
                candidate.provider, candidate.model = route.provider, route.model
            if research_checkpoint_extra is not None and resume_state is None:
                if candidate.execution_engine == "darwin":
                    require_darwin_admission(candidate)
                await state_mgr.checkpoint(
                    session_id=candidate.session_id, phase="research_started",
                    extra={**research_checkpoint_extra, "execution_engine": candidate.execution_engine},
                )

        from wairu.sessions.manager import SessionManager

        session_manager = SessionManager(config_path=config)
        session = await session_manager.create_autonomous_session(
            goal=goal,
            provider=provider,
            model=model,
            max_iterations=max_iterations,
            max_cost_usd=max_cost,
            deadline=deadline,
            execution_engine=execution_engine,
            session_id=resume_session_id,
            warm_up=warm_up_enabled,
            auto_decompose=auto_decompose,
            persona=persona,
            research=research,
            isolate_goals=True,
            before_work=admit_runtime if not dry_run and (not research or research_checkpoint_extra is not None) else None,
            **({"validate_config": expected_route.verify_config} if expected_route is not None else {}),
        )
        if isinstance(problem := getattr(session, "startup_error", None), str):
            raise AutonomousStartupError(problem)
        if research_evidence is not None:
            async def observe_evidence(kind, query, hits):
                research_evidence.observe(kind, query, hits)
                if state_mgr is not None and not dry_run:
                    snapshot = research_evidence.snapshot()
                    if snapshot != state_mgr.state.extra.get("research_evidence"):
                        await state_mgr.checkpoint(extra={"research_evidence": snapshot})

            session.set_research_evidence_observer(observe_evidence)
        if resume_state is not None:
            _restore_session_from_state(session, resume_state)
        if research and state_mgr is not None and not dry_run:
            async def checkpoint_corpus(manifest):
                await state_mgr.checkpoint(extra={"research_corpus": manifest})

            session.set_research_corpus_checkpoint(
                checkpoint_corpus, previous_extra.get("research_corpus") if resume_state is not None else None,
            )
        if (effects is not None or (attempts is not None and execution_engine == "darwin")) and session.execution_engine != "darwin":
            raise ValueError("Could not start the Darwin engine for this checkpoint.")
        if not dry_run and session.execution_engine == "darwin":
            require_darwin_admission(session)
            if effects is None:
                effects = DarwinEffectCheckpoint(state_mgr, Path.cwd(), session.session_id)
                await effects.initialize()
            session._darwin_effects = effects
            session._darwin_recovery_context = "\n\n".join(filter(None, (recovery_context, research_brief)))
            if attempts is None:
                attempts = FlyDarwinAttempts(state_mgr, Path.cwd(), session.session_id)
            session._darwin_attempts = attempts

        if resume_state is not None and research_checkpoint_extra is not None:
            await state_mgr.checkpoint(
                session_id=resume_session_id,
                extra={**research_checkpoint_extra, "execution_engine": session.execution_engine},
            )

        if dry_run:
            # In dry run mode, just show the plan
            await _show_plan(session, goal)
            return

        # Initialize heartbeat for periodic background tasks (plugin tasks, etc.)
        heartbeat = _create_heartbeat(session, config)
        if heartbeat is not None:
            await heartbeat.start()
            task_names = list(heartbeat._tasks.keys())
            if task_names:
                console.print(
                    f"[dim]Heartbeat started with {len(task_names)} task(s): "
                    f"{', '.join(task_names)}[/dim]"
                )

        # Set up signal handlers for graceful shutdown.
        # Save originals so we can restore after the loop — otherwise
        # Ctrl+C does nothing once the loop exits and the process hangs.
        shutdown_requested = False
        original_sigint = signal.getsignal(signal.SIGINT)
        original_sigterm = signal.getsignal(signal.SIGTERM)

        def handle_signal(signum: int, frame) -> None:
            nonlocal shutdown_requested
            if shutdown_requested:
                # Second Ctrl+C — force exit immediately
                console.print("\n[red]Forced shutdown.[/red]")
                signal.signal(signal.SIGINT, original_sigint)
                signal.signal(signal.SIGTERM, original_sigterm)
                raise KeyboardInterrupt
            shutdown_requested = True
            console.print(
                "\n[yellow]Shutdown requested, completing current iteration... (press Ctrl+C again to force)[/yellow]"
            )

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        # Initialize solver strategy. Darwin owns its own planning/cognition,
        # so do not wrap it with Wairu's solver post-hooks.
        solver = None
        solver_state = None
        use_wairu_solver = getattr(session, "execution_engine", "lite") != "darwin"
        if use_wairu_solver:
            try:
                from wairu.solvers import SolverAction, create_solver

                strategy = "hybrid"
                solver_config: dict[str, Any] = {}
                try:
                    cfg = early_config if early_config is not None else read_fly_config(config)
                    strategy, solver_config = _solver_setup_from_config(cfg)
                except Exception:
                    pass

                # Only the DDS-03 [wairu.solver.summarize] policy (C-2) is
                # forwarded — see _solver_setup_from_config for why the rest
                # of [wairu.solver] must not be.  The session's Grimoire
                # runtime rides along so solver correctives honor a user
                # overlay (W2).
                solver = create_solver(
                    strategy,
                    config=solver_config,
                    grimoire_runtime=getattr(session, "grimoire_runtime", None),
                )
                solver_state = await solver.prepare(goal)
                console.print(f"[dim]Solver strategy: {solver.mode.value}[/dim]")
            except Exception as e:
                logger.debug(f"Solver init skipped (non-fatal): {e}")
        else:
            console.print("[dim]Execution engine: darwin[/dim]")

        # Run the cognitive cycle
        iteration = int(getattr(resume_state, "iteration", 0) or 0) if resume_state else 0
        total_cost = (
            float(getattr(resume_state, "total_cost_usd", 0.0) or 0.0)
            if resume_state
            else 0.0
        )
        last_response = (previous_extra.get("research_last_response") or "") if research and resume else ""
        pricing_available = True  # assume true until proven otherwise
        iteration_results: list[dict] = []  # collected for transcript export
        # Augmentation injected after tool approval — tells the LLM to
        # retry the tool that was previously pending.  Consumed once.
        _tool_retry_augmentation = ""
        stop_reason: str | None = None

        if state_mgr is not None:
            await _checkpoint_autonomous_state(
                state_mgr,
                session=session,
                iteration=iteration,
                phase="resumed" if resume_state is not None else "initialized",
                goal=goal,
                solver=solver,
                result=None,
            )

        try:
            if research and auto_decompose and use_wairu_solver:
                from wairu.sessions.research_run import (
                    LITE_RESEARCH_PLAN, describe_lite_planning_context, read_lite_research_plan, seal_lite_research_plan,
                )

                if (plan := read_lite_research_plan(previous_extra, session.session_id)) is not None:
                    session.use_research_plan(plan["steps"])
                elif attempts is not None and attempts.started:
                    console.print("[yellow]Previous research planning attempt has no saved plan. Continuing the study.[/yellow]")
                elif iteration == 0 and max_iterations > 0:
                    attempts = FlyDarwinAttempts(state_mgr, Path.cwd(), session.session_id, engine="lite")
                    steps, planning_usage, skipped_context = await session.plan_lite_research(attempts)
                    if skipped_context is not None:
                        await state_mgr.checkpoint(extra={
                            LITE_RESEARCH_PLAN: seal_lite_research_plan(session.session_id, [], context=skipped_context),
                        })
                        console.print(f"Research planning skipped. {describe_lite_planning_context(skipped_context)}", markup=False)
                    session.use_research_plan(steps)
                    total_cost += planning_usage["budget_cost_usd"] or 0.0
                    if planning_usage["model_attempts"]:
                        pricing_available = planning_usage["budget_cost_usd"] is not None
            if _use_darwin_streaming(session):
                # F4: live streaming cognitive loop ([wairu.darwin]
                # streaming=true, the default for the opt-in darwin engine).
                console.print(
                    "[dim]Darwin streaming: live cognitive-phase updates enabled[/dim]"
                )
                outcome = await _run_darwin_streaming_loop(
                    session=session,
                    goal=goal,
                    max_iterations=max_iterations,
                    max_cost=max_cost,
                    deadline=deadline,
                    state_mgr=state_mgr,
                    solver=solver,
                    is_shutdown_requested=lambda: shutdown_requested,
                    original_sigint=original_sigint,
                    original_sigterm=original_sigterm,
                    handle_signal=handle_signal,
                    start_iteration=iteration,
                    start_cost=total_cost,
                    start_response=last_response,
                    recover_completion=recover_completion,
                )
                iteration = outcome["iteration"]
                total_cost = outcome["total_cost"]
                last_response = outcome["last_response"]
                pricing_available = outcome["pricing_available"]
                iteration_results = outcome["iteration_results"]
                stop_reason = outcome["stop_reason"]
            else:
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                    console=console,
                ) as progress:
                    task = progress.add_task(
                        f"[cyan]Working on: {goal[:50]}...",
                        total=max_iterations,
                    )

                    while iteration < max_iterations and not shutdown_requested:
                        # Check deadline
                        if datetime.now(timezone.utc) >= deadline:
                            stop_reason = "deadline"
                            console.print("[yellow]Deadline reached[/yellow]")
                            break

                        # Check cost
                        if total_cost >= max_cost:
                            stop_reason = "cost_limit"
                            console.print("[yellow]Cost limit reached[/yellow]")
                            break

                        if state_mgr is not None:
                            await _checkpoint_autonomous_state(
                                state_mgr,
                                session=session,
                                iteration=iteration,
                                phase="iteration_start",
                                goal=goal,
                                solver=solver,
                                result=None,
                            )

                        # --- Solver pre-iteration hook ---
                        prompt_augmentation = ""
                        if solver is not None and solver_state is not None:
                            try:
                                pre_decision = await solver.before_iteration(
                                    solver_state,
                                    iteration + 1,
                                )
                                prompt_augmentation = pre_decision.prompt_augmentation or ""
                                # Handle pre-iteration abort/complete signals
                                if pre_decision.action == SolverAction.COMPLETE:
                                    stop_reason = "goal_complete"
                                    console.print(
                                        f"\n[green]✓ Solver: goal complete — {pre_decision.reason}[/green]"
                                    )
                                    break
                                if pre_decision.action == SolverAction.ABORT:
                                    stop_reason = "solver_abort"
                                    console.print(
                                        f"\n[red]✗ Solver abort — {pre_decision.reason}[/red]"
                                    )
                                    break
                            except Exception as e:
                                logger.debug(f"Solver before_iteration failed (non-fatal): {e}")

                        # Prepend tool-retry augmentation if tools were just
                        # approved — ensures the LLM knows to re-call the tool.
                        if _tool_retry_augmentation:
                            prompt_augmentation = (
                                _tool_retry_augmentation + "\n\n" + prompt_augmentation
                                if prompt_augmentation
                                else _tool_retry_augmentation
                            )
                            _tool_retry_augmentation = ""

                        # Run one iteration
                        try:
                            result = await session.run_iteration(
                                prompt_augmentation=prompt_augmentation,
                                **({"recovered_passages": recovered_passages} if recovered_passages else {}),
                            )
                        except ResearchContextLimit as exc:
                            await state_mgr.checkpoint(
                                session_id=session.session_id, iteration=iteration, phase="stopped",
                                extra={"checkpoint_phase": "stopped", "stop_reason": RESEARCH_CONTEXT_LIMIT,
                                       RESEARCH_CONTEXT_LIMIT: exc.checkpoint()},
                            )
                            raise
                        recovered_passages = []
                        if context := result.get("research_iteration_context"):
                            if context["recovered_passages"] < context["available_passages"]:
                                progress.print(
                                    f"Recovered study context includes {context['recovered_passages']} of "
                                    f"{context['available_passages']} passages. The saved evidence is intact."
                                )

                        iteration += 1
                        total_cost += result.get("cost", 0.0)
                        if not result.get("pricing_available", True):
                            pricing_available = False
                        iteration_results.append(result)

                        # Display the LLM's response BEFORE the solver hook.
                        # The solver may return COMPLETE/ABORT which breaks
                        # out of the loop — if we display after the hook,
                        # the user never sees the response from the iteration
                        # that finished the goal.
                        response_text = result.get("response") or ""
                        display_text = _strip_think_blocks(response_text)
                        completion_ready = (
                            recover_completion and not use_wairu_solver and _darwin_completed(result)
                        )
                        if completion_ready:
                            await _checkpoint_darwin_completion(
                                state_mgr, session, iteration, goal, result,
                                display_text or last_response, pricing_available,
                            )
                        if display_text:
                            progress.print(
                                Panel(
                                    Text(display_text),
                                    title=f"[bold]Iteration {iteration}[/bold]",
                                    border_style="blue",
                                )
                            )
                            last_response = display_text

                        if completion_ready:
                            stop_reason = "goal_complete"
                            console.print("\n[green]✓ Goal completed![/green]")
                            break

                        # --- Solver post-iteration hook ---
                        if solver is not None and solver_state is not None:
                            try:
                                post_decision = await solver.after_iteration(
                                    solver_state,
                                    iteration,
                                    result,
                                )
                                solver_state.last_action = post_decision.action
                                solver_state.iteration_count = iteration

                                if post_decision.action == SolverAction.COMPLETE:
                                    progress.update(task, advance=1)
                                    result["goal_complete"] = True
                                    stop_reason = "goal_complete"
                                    console.print(f"\n[green]✓ Solver: {post_decision.reason}[/green]")
                                    break

                                # Solver did NOT accept completion — clear the
                                # flag so the fallback check below doesn't
                                # short-circuit the loop.
                                result["goal_complete"] = False

                                if post_decision.action == SolverAction.ABORT:
                                    progress.update(task, advance=1)
                                    stop_reason = "solver_abort"
                                    console.print(
                                        f"\n[red]✗ Solver abort: {post_decision.reason}[/red]"
                                    )
                                    break
                                elif post_decision.action == SolverAction.REPLAN:
                                    try:
                                        new_steps = await solver.on_replan(
                                            solver_state,
                                            post_decision.reason,
                                        )
                                        if new_steps:
                                            solver_state.set_plan(new_steps)
                                            progress.print(
                                                f"[dim]Solver replanned: {len(new_steps)} steps[/dim]"
                                            )
                                    except Exception as e:
                                        logger.debug(f"Solver replan failed: {e}")
                                elif post_decision.action == SolverAction.ESCALATE:
                                    result["needs_escalation"] = True
                                    result["escalation_message"] = (
                                        post_decision.reason or "Solver requests human input"
                                    )
                            except Exception as e:
                                logger.debug(f"Solver after_iteration failed (non-fatal): {e}")

                        # Update progress
                        progress.update(
                            task,
                            advance=1,
                            description=f"[cyan]Iteration {iteration}: {result.get('phase', 'processing')}",
                        )

                        # Display resource warning if any
                        resource_warning = result.get("resource_warning")
                        if resource_warning:
                            progress.print(f"[yellow]⚠ {resource_warning}[/yellow]")
                            # Apply actual backoff when throttling is active.
                            # Progressive delay: starts at 5s, scales with iteration,
                            # capped at 30s.  Prevents burning through token/cost
                            # budgets without meaningful progress.
                            if "Throttling" in resource_warning:
                                backoff_secs = min(30, 5 * (1 + iteration // 10))
                                progress.print(
                                    f"[dim]Backing off {backoff_secs}s due to resource pressure[/dim]"
                                )
                                await asyncio.sleep(backoff_secs)

                        # Checkpoint state for recovery
                        if state_mgr is not None:
                            await _checkpoint_autonomous_state(
                                state_mgr,
                                session=session,
                                iteration=iteration,
                                phase=result.get("phase", "unknown"),
                                goal=goal,
                                solver=solver,
                                result=result,
                                tokens_used=_checkpoint_tokens(result),
                                cost_usd=result.get("cost", 0.0),
                                error=result.get("phase") == "error",
                            )

                        termination = result.get("stop_reason")
                        if termination in EFFECT_STOP_REASONS or termination == ATTEMPT_CHECKPOINT_FAILED:
                            stop_reason = termination
                            break
                        if termination in ("deadline", "cost_limit"):
                            stop_reason = termination
                            console.print("[yellow]Deadline reached[/yellow]" if termination == "deadline"
                                          else "[yellow]Cost limit reached[/yellow]")
                            break

                        # Check if goal is complete
                        if result.get("goal_complete", False):
                            stop_reason = "goal_complete"
                            console.print("\n[green]✓ Goal completed![/green]")
                            break

                        # Check if escalation needed
                        if result.get("needs_escalation", False):
                            # Stop the Progress spinner before prompting — Rich's
                            # Live display fights with console.input() for terminal
                            # control, causing the input to hang.
                            progress.stop()
                            try:
                                approved = await _handle_escalation(
                                    result,
                                    original_sigint,
                                    original_sigterm,
                                    handle_signal,
                                    session=session,
                                )
                                if approved:
                                    _tool_retry_augmentation = _tools_approved_augmentation(
                                        session, approved,
                                    )
                                if state_mgr is not None:
                                    await _checkpoint_autonomous_state(
                                        state_mgr,
                                        session=session,
                                        iteration=iteration,
                                        phase="approval_resolved",
                                        goal=goal,
                                        solver=solver,
                                        result=result,
                                    )
                            finally:
                                progress.start()

                    if stop_reason is None:
                        if shutdown_requested:
                            stop_reason = "shutdown_requested"
                        elif iteration >= max_iterations:
                            stop_reason = "max_iterations"

                    if state_mgr is not None and stop_reason != "goal_complete":
                        await _checkpoint_autonomous_state(
                            state_mgr,
                            session=session,
                            iteration=iteration,
                            phase="stopped",
                            goal=goal,
                            solver=solver,
                            result=iteration_results[-1] if iteration_results else None,
                            stop_reason=stop_reason,
                        )
        finally:
            # Restore signal handlers so Ctrl+C works normally again
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

        delivery = None
        if research:
            if stop_reason in EFFECT_STOP_REASONS or stop_reason == ATTEMPT_CHECKPOINT_FAILED:
                raise ValueError("Research stopped with an unresolved effect or model checkpoint.")
            if state_mgr is None:
                raise ValueError("Research delivery needs its checkpoint store.")
            from wairu.sessions.research_delivery import seal_research_delivery

            evidence, receipt = (research_evidence.encode(session.session_id)
                                 if evidence_output is not None or retain_artifacts else (None, None))
            report = None
            if final_output_path is not None or retain_artifacts:
                report = _write_output(None, research=True, session=session, last_response=last_response,
                                       iteration_results=iteration_results, evidence_receipt=receipt)
            if report is None and final_output_path is not None and not retain_artifacts:
                report = _final_output_text(last_response, iteration_results).encode("utf-8")
            delivery = seal_research_delivery(
                topic=research_topic if research_topic is not None else goal,
                report_path=final_output_path, report=report, evidence_path=evidence_output, evidence=evidence,
                evidence_summary=receipt, retain=retain_artifacts, answer=last_response, stop_reason=stop_reason,
                workspace=str(Path.cwd().resolve()), session_id=session.session_id,
                corpus_retirement=session.research_corpus_retirement() if stop_reason == "goal_complete" else None,
            )
            saved_paths = state_mgr.state.extra["research_run"]
            if (delivery["report_path"], delivery["evidence_path"]) != (saved_paths["output"], saved_paths["evidence_output"]):
                raise ValueError("A research output path changed since the study started.")
            if str(state_mgr.path) in (delivery["report_path"], delivery["evidence_path"]):
                raise ValueError("Choose research outputs outside the checkpoint file.")
            await state_mgr.checkpoint(
                phase=RESEARCH_DELIVERY_PHASE, session_id=session.session_id, iteration=iteration,
                extra={"checkpoint_phase": RESEARCH_DELIVERY_PHASE, "research_delivery": delivery,
                       "stop_reason": stop_reason, "execution_engine": session.execution_engine},
            )

        # Display final status
        goal_status = session.get_goal_status() if session else None
        usage_tally = None
        if session is not None:
            try:
                usage_tally = session.get_usage_tally()
            except Exception:
                usage_tally = None
        _display_completion(
            iteration,
            total_cost,
            start_time,
            last_response=last_response,
            pricing_available=pricing_available,
            goal_status=goal_status,
            solver=solver,
            usage=usage_tally,
            # S-3: best-effort per-iteration cost attribution (empty unless
            # llmcore's CostTracker supports summary_by_correlation AND
            # attributed usage was recorded this run).
            attribution_lines=_iteration_attribution_lines(iteration_results),
        )

        # Export transcript
        await _export_transcript(
            session,
            iteration_results,
            solver,
            start_time,
        )

        if delivery is not None:
            await _finish_research_delivery(state_mgr, delivery, config_path=config, session=session)
            return

        if final_output_path is not None:
            _write_output(
                final_output_path,
                research=False,
                session=session,
                last_response=last_response,
                iteration_results=iteration_results,
            )
        if state_mgr is not None and stop_reason == "goal_complete":
            await state_mgr.reset()

    except DarwinStop as stop:
        raise ValueError(stop.detail or stop.reason) from None
    finally:
        # Cleanup: stop heartbeat, close autonomous session, then session manager
        if heartbeat is not None:
            try:
                await heartbeat.stop()
            except Exception:
                pass
        try:
            if session is not None:
                await session.close()
            if session_manager is not None:
                await session_manager.close()
        finally:
            checkpoint.close()


def _display_constraints(
    max_iterations: int,
    max_hours: float,
    max_cost: float,
    deadline: datetime,
) -> None:
    """Display operation constraints."""
    table = Table(title="Operation Constraints", box=None)
    table.add_column("Constraint", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Max iterations", str(max_iterations))
    table.add_row("Max runtime", f"{max_hours} hours")
    table.add_row("Max cost", f"${max_cost:.2f}")
    table.add_row("Deadline", deadline.strftime("%Y-%m-%d %H:%M:%S UTC"))

    console.print(table)
    console.print()


def _resolve_execution_engine(
    engine: Optional[str],
    early_config: Optional[dict[str, Any]],
    config_path: Optional[Path],
) -> str:
    """Resolve autonomous execution engine from CLI, loaded config, or file."""
    if engine:
        return engine

    cfg = early_config if early_config is not None else read_fly_config(config_path)
    wairu_cfg = cfg.get("wairu", {}) if isinstance(cfg, dict) else {}
    autonomous_cfg = wairu_cfg.get("autonomous", {}) if isinstance(wairu_cfg, dict) else {}
    return autonomous_cfg.get("execution_engine", "lite")


def _resolve_warm_up(
    warm_up: Optional[bool],
    early_config: Optional[dict[str, Any]],
    config_path: Optional[Path],
) -> bool:
    """Resolve autonomous warm-up from CLI, loaded config, or file."""
    if warm_up is not None:
        return bool(warm_up)

    cfg = early_config if early_config is not None else read_fly_config(config_path)
    wairu_cfg = cfg.get("wairu", {}) if isinstance(cfg, dict) else {}
    autonomous_cfg = wairu_cfg.get("autonomous", {}) if isinstance(wairu_cfg, dict) else {}
    return bool(autonomous_cfg.get("warm_up", False))


def _checkpoint_tokens(result: dict[str, Any]) -> int:
    """Return usage tokens, falling back to LLMCore response-token estimation."""
    for key in ("tokens_used", "tokens"):
        if key in result and result[key] is not None:
            value = _int_or_zero(result[key])
            if value > 0:
                return value
    response = result.get("response")
    if response:
        from llmcore.tokens import count_tokens

        return count_tokens(str(response), model=_string_or_none(result.get("model")))
    return 0


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _admit_fly_checkpoint(
    phase: Any, extra: dict[str, Any], goal_snapshot: Any, *, goal: str, digest: str,
    resume: bool, dry_run: bool, research: bool,
) -> None:
    if phase == RESEARCH_DELIVERY_PHASE and (resume or not dry_run):
        raise ValueError("A research delivery is pending. Run wairu research TOPIC --resume.")
    if "research_run" in extra and (
        (resume and not research) or (not resume and not dry_run and not extra.get("research_last_delivery"))
    ):
        raise ValueError("A research study is pending. Run wairu research TOPIC --resume.")
    if (resume or not dry_run) and (workspace := fly_checkpoint_workspace(extra)) is not None:
        if workspace != str(Path.cwd().resolve()):
            raise ValueError("Use this Fly checkpoint in its original workspace.")
    if not resume:
        return
    if _GOAL_DIGEST in extra:
        if extra[_GOAL_DIGEST] != digest:
            raise ValueError("Resume this Fly checkpoint with its original goal.")
        return

    # Older checkpoints only saved the display preview, and early Darwin
    # effect checkpoints could be written before that preview existed.
    if isinstance(goal_snapshot, dict):
        preview = goal_snapshot.get("description")
        if isinstance(preview, str) and preview and goal[:_GOAL_PREVIEW_CHARS] != preview:
            raise ValueError("Resume this Fly checkpoint with its original goal.")


async def _checkpoint_autonomous_state(
    state_mgr: Any,
    *,
    session: Any,
    iteration: int,
    phase: str,
    goal: str,
    solver: Optional[Any],
    result: Optional[dict[str, Any]] = None,
    tokens_used: int = 0,
    cost_usd: float = 0.0,
    error: bool = False,
    stop_reason: Optional[str] = None,
    completion: dict[str, Any] | None = None,
) -> None:
    """Persist one best-effort autonomous state checkpoint."""
    result_data = result or {}
    if result_data.get("stop_reason") == ATTEMPT_CHECKPOINT_FAILED:
        return
    try:
        if isinstance(usage := result_data.get("usage"), dict):
            tokens_used = max(0, tokens_used - usage.get("checkpointed_tokens", 0))
            cost_usd = max(0.0, cost_usd - usage.get("checkpointed_cost_usd", 0.0))
        extra = _checkpoint_extra(result_data, session)
        extra["checkpoint_phase"] = phase
        if stop_reason:
            extra["stop_reason"] = stop_reason
        if completion is not None:
            extra["darwin_completion"] = completion
        if getattr(session, "_research_flag", False) is True and (answer := result_data.get("response")):
            extra["research_last_response"] = _strip_think_blocks(answer)

        await state_mgr.checkpoint(
            session_id=getattr(session, "session_id", None),
            iteration=iteration,
            phase=phase,
            solver=solver.mode.value if solver else None,
            goal_snapshot={
                "description": goal[:_GOAL_PREVIEW_CHARS],
                "status": result_data.get("goal_status", "in_progress"),
            },
            extra=extra,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            error=error,
        )
    except Exception as exc:
        if completion is not None:
            raise ValueError("Could not save the completed Darwin answer.") from exc
        logger.debug("State checkpoint failed (non-fatal): %s", exc)


def _darwin_completed(result: dict[str, Any]) -> bool:
    return bool(result.get("goal_complete")) and result.get("stop_reason") not in (
        "deadline", "cost_limit", ATTEMPT_CHECKPOINT_FAILED, *EFFECT_STOP_REASONS,
    )


async def _checkpoint_darwin_completion(
    state_mgr: Any, session: Any, iteration: int, goal: str, result: dict[str, Any],
    answer: str, pricing_available: bool,
) -> None:
    await _checkpoint_autonomous_state(
        state_mgr, session=session, iteration=iteration, phase="completion_ready",
        goal=goal, solver=None, result=result, tokens_used=_checkpoint_tokens(result),
        cost_usd=result.get("cost", 0.0), stop_reason="goal_complete",
        completion={
            "goal_digest": contract_digest({"goal": goal}),
            "answer": answer,
            "pricing_available": pricing_available,
        },
    )


async def _publish_saved_darwin_completion(
    state_mgr: Any, state: Any, goal: str, engine: str, dry_run: bool, skip: str | None,
) -> None:
    if (engine != "darwin" or state.extra.get("execution_engine") != "darwin"
            or state.extra.get("checkpoint_workspace") != str(Path.cwd().resolve())
            or not state.session_id):
        raise ValueError("Resume the completed answer in its original workspace with Darwin.")
    saved = state.extra.get("darwin_completion")
    if not isinstance(saved, dict) or not isinstance(saved.get("answer"), str):
        raise ValueError("Invalid saved Darwin completion.")
    if saved.get("goal_digest") != contract_digest({"goal": goal}):
        raise ValueError("Resume the completed answer with its original goal.")
    if skip is not None:
        raise ValueError("No unresolved Darwin invocation matches --skip-unknown-effect.")
    if dry_run:
        console.print("A completed Darwin answer is ready. Resume without --dry-run to display it.")
        return
    console.print("[green]✓ Recovered the completed Darwin answer.[/green]")
    _display_completion(
        state.iteration, state.total_cost_usd, datetime.fromisoformat(state.started_at),
        last_response=saved["answer"], pricing_available=saved.get("pricing_available") is True,
    )
    await state_mgr.reset()


async def _finish_research_delivery(
    state_mgr: Any, delivery: dict, *, config_path: Path | None, session: Any = None, resumed: bool = False,
) -> None:
    from wairu.sessions.research_delivery import clear_research_delivery, publish_research_delivery

    await publish_research_delivery(delivery, workspace=str(Path.cwd().resolve()), session_id=state_mgr.state.session_id)
    if resumed:
        console.print("[green]✓ Recovered the saved research delivery.[/green]")
        if delivery["answer"]:
            console.print(Text(delivery["answer"]))
    if delivery["evidence_path"]:
        summary = delivery["evidence_summary"]
        console.print(
            f"Research evidence saved to {delivery['evidence_path']} ({summary['count']} passages, "
            f"{summary['omitted']} omitted).\nSHA-256 {summary['sha256']}", markup=False,
        )
    if delivery["report_path"]:
        console.print(f"Cited research report written to: {delivery['report_path']}", markup=False)
    if delivery["catalog"]:
        retained = delivery["catalog"]
        console.print(f"Retained research artifacts · {retained}\n"
                      f"wairu artifact list research {retained} --tui", markup=False)
    if delivery["stop_reason"] == "goal_complete":
        if (retirement := delivery.get("corpus_retirement")) is not None:
            from wairu.sessions.research_retirement import retire_research_corpus

            try:
                await retire_research_corpus(retirement, config_path=config_path, session_id=state_mgr.state.session_id)
            except Exception as exc:
                logger.debug("Research retirement failed (%s)", type(exc).__name__)
                console.print("[yellow]Research delivery is saved. Corpus cleanup is pending. "
                              "Check the original vector storage configuration and retry with --resume.[/yellow]")
                return
        elif session is not None:
            await session.finish_research_corpus()
    await clear_research_delivery(state_mgr, delivery)


def _checkpoint_extra(result: dict[str, Any], session: Any) -> dict[str, Any]:
    """Build JSON-safe extra checkpoint metadata for autonomous state."""
    return build_checkpoint_extra(result, session)


def _restore_session_from_state(session: Any, state: Any) -> None:
    """Restore Wairu and Darwin runtime fields from autonomous state."""
    from wairu.sessions.state_restore import restore_session_from_state

    restore_session_from_state(session, state)


async def _show_plan(session, goal: str) -> None:
    """Show the execution plan without running."""
    console.print("\n[bold]Execution Plan (DRY RUN)[/bold]\n")

    # Get plan from session
    plan = await session.get_plan()

    if plan:
        for i, step in enumerate(plan, 1):
            console.print(f"  {i}. {step.get('description', 'Unknown step')}")
    else:
        console.print("[dim]Plan would be generated dynamically during execution[/dim]")

    console.print("\n[dim]Use without --dry-run to execute[/dim]")


async def _handle_escalation(
    result: dict,
    original_sigint=None,
    original_sigterm=None,
    custom_handler=None,
    session: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Handle escalation requiring human input.

    When the escalation carries ``pending_tool_approval`` info (set by
    the non-blocking tool-approval flow in
    :class:`~wairu.sessions.manager.AutonomousSession`), the user is
    prompted per invocation and confirmed offers can be retried once.

    For non-tool escalations, displays the escalation message with
    context about what step is active, the iteration number, and
    what the solver is asking for.

    Temporarily restores the original SIGINT handler so that Ctrl+C
    raises KeyboardInterrupt and breaks out of the blocking input() call,
    rather than being swallowed by the custom graceful-shutdown handler.
    """
    pending = result.get("pending_tool_approval")
    is_tool_approval = bool(pending and session is not None)
    approved = []

    console.print("\n[yellow]⚠ Human input required[/yellow]")

    # Build an informative escalation message.  For non-tool cases,
    # augment the message with iteration/goal context so the user
    # can make an informed decision.
    escalation_msg = result.get("escalation_message", "Decision needed")
    if not is_tool_approval:
        iteration = result.get("iteration", "?")
        response_excerpt = (result.get("response") or "")[:300].strip()
        context_parts = [escalation_msg]
        if response_excerpt:
            context_parts.append(f"\nLast response excerpt:\n  {response_excerpt}")
        context_parts.append(f"\n[dim]Iteration: {iteration}[/dim]")
        escalation_msg = "\n".join(context_parts)

    console.print(
        Panel(
            Text(escalation_msg) if is_tool_approval else escalation_msg,
            title="Tool Approval" if is_tool_approval else "Escalation",
            border_style="yellow",
        )
    )

    # Temporarily restore default SIGINT so Ctrl+C raises KeyboardInterrupt
    # during the blocking console.input() call.
    if original_sigint is not None:
        signal.signal(signal.SIGINT, original_sigint)
    try:
        if is_tool_approval:
            for tool_info in pending:
                tool_name = tool_info.get("tool_name", "unknown")
                if not tool_info.get("request_id"):
                    console.print(tool_info.get("review_error", "This request needs a fresh review."), markup=False)
                    continue
                console.print(
                    json.dumps(tool_info.get("review_arguments", tool_info["arguments"]), ensure_ascii=False, indent=2),
                    markup=False, highlight=False,
                )
                # F3: mutating file tools carry a diff preview — show the
                # exact proposed change before asking.
                diff = tool_info.get("diff")
                if diff:
                    from wairu.tui.components import create_diff_panel

                    console.print(
                        create_diff_panel(
                            str(diff),
                            path=str(tool_info.get("diff_path", "")),
                            is_creation=bool(tool_info.get("diff_is_creation", False)),
                        )
                    )
                prompt_text = f"[bold]Approve this '{tool_name}' call once? (y/n):[/bold] "
                response = console.input(prompt_text)
                if response.strip().lower() in ("y", "yes"):
                    if session.approve_pending_tool(tool_info):
                        approved.append(tool_info)
                        console.print(f"[green]✓ Approved one '{tool_name}' retry[/green]")
                    else:
                        console.print("[yellow]This request needs a fresh review.[/yellow]")
                else:
                    console.print(f"[red]✗ Tool '{tool_name}' denied[/red]")
        else:
            response = console.input("[bold]Continue? (y/n):[/bold] ")
            if response.lower() not in ("y", "yes"):
                raise KeyboardInterrupt("User declined to continue")
    finally:
        # Re-install the custom handler for the next iteration
        if custom_handler is not None:
            signal.signal(signal.SIGINT, custom_handler)
    return approved


def _use_darwin_streaming(session: Any) -> bool:
    """Whether this session takes the F4 streaming Darwin path.

    Requires the darwin engine plus the real session gates.  The
    ``is True`` check is deliberate: test doubles / mocks without the
    actual ``[wairu.darwin] streaming`` gate must keep the bounded loop.
    """
    if getattr(session, "execution_engine", "lite") != "darwin":
        return False
    enabled = getattr(session, "darwin_streaming_enabled", None)
    stream = getattr(session, "run_darwin_streaming", None)
    if not callable(enabled) or not callable(stream):
        return False
    try:
        return enabled() is True
    except Exception:
        return False


def _render_darwin_stream_update(progress: Progress, result: dict[str, Any]) -> None:
    """Print one permanent live-activity line for a streaming update (F4)."""
    from wairu.tui.components import format_darwin_stream_line

    try:
        line = format_darwin_stream_line(result)
    except Exception as exc:
        logger.debug("Darwin stream line skipped: %s", exc)
        return
    if line:
        progress.print(line)


async def _run_darwin_streaming_loop(
    *,
    session: Any,
    goal: str,
    max_iterations: int,
    max_cost: float,
    deadline: datetime,
    state_mgr: Any,
    solver: Optional[Any],
    is_shutdown_requested: Any,
    original_sigint: Any,
    original_sigterm: Any,
    handle_signal: Any,
    start_iteration: int = 0,
    start_cost: float = 0.0,
    start_response: str = "",
    recover_completion: bool = False,
) -> dict[str, Any]:
    """Drive the goal via the F4 streaming Darwin path with live rendering.

    Runs the goal in stream *segments*: one ``session.run_darwin_streaming``
    call streams Darwin iterations live until the goal completes, an
    escalation is required (→ prompt, then a fresh segment continues the
    same agent state), an error stops it, or the iteration budget runs out.
    Wairu-side limits (deadline / cost / max_iterations / Ctrl+C) are
    enforced at update boundaries — llmcore has no mid-iteration hook.

    Returns:
        Outcome dict with ``iteration``, ``total_cost``, ``last_response``,
        ``pricing_available``, ``iteration_results``, ``stop_reason``.
    """
    iteration = start_iteration
    total_cost = start_cost
    last_response = start_response
    pricing_available = True
    iteration_results: list[dict] = []
    stop_reason: str | None = None
    prompt_augmentation = ""

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"[cyan]Working on: {goal[:50]}...",
            total=max_iterations,
            completed=iteration,
        )

        while iteration < max_iterations and not is_shutdown_requested():
            if datetime.now(timezone.utc) >= deadline:
                stop_reason = "deadline"
                console.print("[yellow]Deadline reached[/yellow]")
                break
            if total_cost >= max_cost:
                stop_reason = "cost_limit"
                console.print("[yellow]Cost limit reached[/yellow]")
                break

            if state_mgr is not None:
                await _checkpoint_autonomous_state(
                    state_mgr,
                    session=session,
                    iteration=iteration,
                    phase="iteration_start",
                    goal=goal,
                    solver=solver,
                    result=None,
                )

            segment_final: Optional[dict[str, Any]] = None
            stream = session.run_darwin_streaming(
                prompt_augmentation=prompt_augmentation,
                max_iterations=max_iterations - iteration,
            )
            # aclosing → breaking on a limit deterministically closes the
            # stream (and llmcore's generator underneath) instead of
            # leaving it to garbage collection.
            async with aclosing(stream):
                async for result in stream:
                    prompt_augmentation = ""
                    iteration += 1
                    total_cost += result.get("cost", 0.0)
                    if not result.get("pricing_available", True):
                        pricing_available = False
                    iteration_results.append(result)
                    segment_final = result

                    completion_ready = recover_completion and _darwin_completed(result)
                    if completion_ready:
                        response_text = _strip_think_blocks(result.get("response") or "")
                        await _checkpoint_darwin_completion(
                            state_mgr, session, iteration, goal, result,
                            response_text or last_response, pricing_available,
                        )
                    _render_darwin_stream_update(progress, result)
                    progress.update(
                        task,
                        advance=1,
                        description=(
                            f"[cyan]Iteration {iteration}: {result.get('phase', 'darwin')}"
                        ),
                    )
                    resource_warning = result.get("resource_warning")
                    if resource_warning:
                        progress.print(f"[yellow]⚠ {resource_warning}[/yellow]")

                    if completion_ready:
                        break

                    if state_mgr is not None:
                        await _checkpoint_autonomous_state(
                            state_mgr,
                            session=session,
                            iteration=iteration,
                            phase=result.get("phase", "darwin"),
                            goal=goal,
                            solver=solver,
                            result=result,
                            tokens_used=_checkpoint_tokens(result),
                            cost_usd=result.get("cost", 0.0),
                            error=result.get("phase") == "error",
                        )

                    # Wairu-side limits at the update boundary: breaking out
                    # closes the stream generator (and llmcore's underneath).
                    termination = result.get("stop_reason")
                    if termination == "deadline" or datetime.now(timezone.utc) >= deadline:
                        stop_reason = "deadline"
                        console.print("[yellow]Deadline reached[/yellow]")
                        break
                    if termination == "cost_limit" or total_cost >= max_cost:
                        stop_reason = "cost_limit"
                        console.print("[yellow]Cost limit reached[/yellow]")
                        break
                    if is_shutdown_requested():
                        break

            if stop_reason in ("deadline", "cost_limit"):
                break
            if segment_final is None:
                # Stream yielded nothing — never spin on an empty segment.
                stop_reason = "darwin_stream_empty"
                break

            response_text = _strip_think_blocks(segment_final.get("response") or "")
            if segment_final.get("is_final") and response_text:
                progress.print(
                    Panel(
                        Text(response_text),
                        title=f"[bold]Iteration {iteration}[/bold]",
                        border_style="blue",
                    )
                )
                last_response = response_text

            if segment_final.get("goal_complete", False):
                stop_reason = "goal_complete"
                console.print("\n[green]✓ Goal completed![/green]")
                break

            if segment_final.get("needs_escalation", False):
                progress.stop()
                try:
                    approved = await _handle_escalation(
                        segment_final,
                        original_sigint,
                        original_sigterm,
                        handle_signal,
                        session=session,
                    )
                    if approved:
                        prompt_augmentation = _tools_approved_augmentation(session, approved)
                    if state_mgr is not None:
                        await _checkpoint_autonomous_state(
                            state_mgr,
                            session=session,
                            iteration=iteration,
                            phase="approval_resolved",
                            goal=goal,
                            solver=solver,
                            result=segment_final,
                        )
                finally:
                    progress.start()
                continue

            segment_stop = segment_final.get("stop_reason")
            if segment_stop and segment_stop != "max_iterations":
                # llmcore stopped without escalation (circuit breaker,
                # UPDATE said stop, …) — record it rather than spinning.
                stop_reason = str(segment_stop)
                console.print(f"[yellow]Darwin stopped: {stop_reason}[/yellow]")
                break
            # Segment budget exhausted — the while-guard decides whether
            # a new segment starts.

    if stop_reason is None:
        if is_shutdown_requested():
            stop_reason = "shutdown_requested"
        elif iteration >= max_iterations:
            stop_reason = "max_iterations"

    if state_mgr is not None and stop_reason != "goal_complete":
        await _checkpoint_autonomous_state(
            state_mgr,
            session=session,
            iteration=iteration,
            phase="stopped",
            goal=goal,
            solver=solver,
            result=iteration_results[-1] if iteration_results else None,
            stop_reason=stop_reason,
        )

    return {
        "iteration": iteration,
        "total_cost": total_cost,
        "last_response": last_response,
        "pricing_available": pricing_available,
        "iteration_results": iteration_results,
        "stop_reason": stop_reason,
    }


def _iteration_attribution_lines(iteration_results: list[dict]) -> list[str]:
    """Best-effort per-iteration cost lines from S-3 correlation attribution.

    Joins each iteration's ``correlation_id`` (stamped by
    ``AutonomousSession.run_iteration``) against the correlation cost
    summary.  Empty when llmcore's ``CostTracker`` lacks
    ``summary_by_correlation`` or when no attributed usage was recorded —
    the completion summary then renders exactly as before.
    """
    try:
        from wairu.sessions.correlation import cost_summary_by_correlation

        summary = cost_summary_by_correlation()
    except Exception as exc:
        logger.debug("Correlation attribution unavailable: %s", exc)
        return []
    if not summary:
        return []

    lines: list[str] = []
    for result in iteration_results:
        if not isinstance(result, dict):
            continue
        correlation_id = result.get("correlation_id")
        stats = summary.get(correlation_id) if correlation_id else None
        if not stats:
            continue
        lines.append(
            f"Iteration {result.get('iteration', '?')}: "
            f"{stats.get('call_count', 0)} call(s) · "
            f"{stats.get('total_tokens') or 0:,} tokens · "
            f"${stats.get('total_cost_usd') or 0.0:.4f}"
        )
    return lines


def _display_completion(
    iterations: int,
    total_cost: float,
    start_time: datetime,
    *,
    last_response: str = "",
    pricing_available: bool = True,
    goal_status: Optional[dict[str, Any]] = None,
    solver: Optional[Any] = None,
    usage: Optional[Any] = None,
    attribution_lines: Optional[list[str]] = None,
) -> None:
    """Display completion summary.

    Args:
        iterations: Number of iterations completed.
        total_cost: Accumulated cost across iterations.
        start_time: When the operation started (UTC).
        last_response: The final LLM response text (for summary).
        pricing_available: Whether the model had pricing data.
        goal_status: Optional dict from AutonomousSession.get_goal_status().
        solver: Optional SolverStrategy instance.
        usage: Optional :class:`~wairu.sessions.usage.UsageTally` with the
            session's accumulated token usage (F12); anything else (or no
            metered calls) is ignored.
        attribution_lines: Optional S-3 per-iteration cost lines (see
            :func:`_iteration_attribution_lines`); empty/None adds nothing.
    """
    duration = datetime.now(timezone.utc) - start_time

    # Show the last LLM response as a final summary if available
    if last_response:
        console.print(
            Panel(
                Text(last_response.strip()),
                title="[bold]Final Response[/bold]",
                border_style="green",
            )
        )

    console.print("\n[bold]Operation Summary[/bold]")
    table = Table(box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Iterations", str(iterations))
    table.add_row("Duration", str(duration).split(".")[0])
    if pricing_available and total_cost > 0:
        table.add_row("Total cost", f"${total_cost:.4f}")
    else:
        table.add_row("Total cost", "N/A (local model)")

    # F12: accumulated dispatcher usage (only when metered calls exist).
    from wairu.sessions.usage import UsageTally

    if isinstance(usage, UsageTally) and usage.calls > 0:
        table.add_row(
            "Tokens (in/out)",
            f"{usage.input_tokens:,} / {usage.output_tokens:,}",
        )

    # Show autonomous infrastructure status if available
    if goal_status:
        infra_parts = []
        if goal_status.get("has_synthesizer"):
            infra_parts.append("ContextSynthesizer")
        if goal_status.get("has_resource_monitor"):
            infra_parts.append("ResourceMonitor")
        if goal_status.get("has_escalation_manager"):
            infra_parts.append("EscalationManager")
        if infra_parts:
            table.add_row("Infrastructure", ", ".join(infra_parts))

    # Show solver status
    if solver is not None:
        try:
            status = solver.get_status()
            mode = status.get("mode", "unknown")
            progress_pct = status.get("plan_progress", 0.0) * 100
            table.add_row("Solver", f"{mode} ({progress_pct:.0f}% plan progress)")
        except Exception:
            pass

    console.print(table)

    # S-3: per-iteration cost attribution — shown (and logged) only when
    # correlation-attributed usage exists for this run.
    if attribution_lines:
        console.print("\n[bold]Per-iteration cost (correlation attribution)[/bold]")
        for line in attribution_lines:
            logger.info(line)
            console.print(f"[dim]{line}[/dim]")


def _create_heartbeat(
    session: Any,
    config_path: Optional[Path],
) -> Any:
    """Create and configure a HeartbeatManager with plugin tasks.

    Attempts to load HeartbeatConfig from the llmcore config and create
    a HeartbeatManager via ``from_config()``.  Plugin heartbeat tasks
    from the session's plugin registry are registered automatically.

    Returns ``None`` if the heartbeat system is unavailable, disabled,
    or has no tasks to run.

    Args:
        session: The AutonomousSession (provides plugin heartbeat tasks).
        config_path: Optional path to TOML config file.

    Returns:
        Configured HeartbeatManager, or None.
    """
    try:
        from llmcore.autonomous import HeartbeatManager

        # Try to load config for heartbeat settings
        heartbeat_config = None
        try:
            from llmcore.config.autonomous_config import HeartbeatConfig

            cfg = read_fly_config(config_path)
            hb_section = cfg.get("autonomous", {}).get("heartbeat", {})
            if hb_section:
                heartbeat_config = HeartbeatConfig(**hb_section)
            else:
                heartbeat_config = HeartbeatConfig()
        except Exception:
            heartbeat_config = None

        # Check if heartbeat is enabled
        if heartbeat_config is not None and not getattr(heartbeat_config, "enabled", True):
            logger.debug("Heartbeat disabled in config")
            return None

        # Create manager
        if heartbeat_config is not None:
            manager = HeartbeatManager.from_config(heartbeat_config)
        else:
            manager = HeartbeatManager()

        # Collect heartbeat tasks from plugins
        try:
            plugin_tasks = session.get_plugin_heartbeat_tasks()
            for task in plugin_tasks:
                manager.register(task)
        except Exception as e:
            logger.debug("Plugin heartbeat task collection failed: %s", e)

        # Only return the manager if there are tasks to run
        if not manager._tasks:
            logger.debug("No heartbeat tasks registered, skipping heartbeat")
            return None

        return manager

    except ImportError:
        logger.debug("HeartbeatManager not available (llmcore.autonomous)")
        return None
    except Exception as e:
        logger.debug("Heartbeat creation failed (non-fatal): %s", e)
        return None


def _create_state_manager(
    config_path: Optional[Path] = None,
    *,
    goal_digest: str | None = None,
    leases: ExitStack | None = None,
    preflight: Callable[[dict[str, Any]], None] | None = None,
) -> Any:
    """Create a StateManager for checkpoint/recovery.

    Reads the state file path from ``[autonomous.state].path`` in
    the TOML config.  Falls back to
    a workspace-specific file under ``wairu/state/fly`` in the XDG data home.

    Returns ``None`` if the state module is unavailable.

    Args:
        config_path: Optional path to TOML config file.
        goal_digest: Full goal identity to pin on each Fly save.
        leases: Hold the writer locks for an executing run when supplied.
        preflight: Read and check the selected snapshot before loading llmcore.

    Returns:
        Configured StateManager, or None.
    """
    workspace_path = Path.cwd().resolve()
    workspace = str(workspace_path)
    primary, legacy = fly_checkpoint_paths(config_path, workspace_path)
    path = select_fly_checkpoint(primary, legacy, workspace, leases=leases)

    def read_snapshot() -> dict[str, Any]:
        try:
            return read_fly_checkpoint(path)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise ValueError(f"Could not read Fly checkpoint {path}: {exc}") from exc

    initial = None
    if preflight is not None:
        initial = read_snapshot()
        preflight(initial)
    try:
        from llmcore.autonomous.state import AutonomousState, StateManager
    except ImportError:
        logger.debug("StateManager not available (llmcore.autonomous.state)")
        return None
    from wairu.sessions.darwin_effects import save_fly_checkpoint

    replace_wait_ms = None
    if os.name == "nt":
        autonomous = read_fly_config(config_path).get("autonomous")
        state = autonomous.get("state") if isinstance(autonomous, dict) else None
        replace_wait_ms = state.get("replace_wait_ms", 500) if isinstance(state, dict) else 500
        if type(replace_wait_ms) is not int or not 0 <= replace_wait_ms < 2**31:
            raise ValueError("autonomous.state.replace_wait_ms must be an integer from 0 to 2147483647.")

    class FlyStateManager(StateManager):
        def __init__(self) -> None:
            super().__init__(state_path=path)
            if initial is not None:
                self._state = AutonomousState.from_dict(initial)

        def start_fresh(self) -> None:
            # Replace the old snapshot only once the new run checkpoints.
            self._state = AutonomousState()

        async def load(self) -> AutonomousState:
            self._state = AutonomousState.from_dict(read_snapshot())
            return self._state

        async def save(self) -> None:
            self.state.extra["checkpoint_workspace"] = workspace
            if goal_digest is not None and self.state.extra.setdefault(_GOAL_DIGEST, goal_digest) != goal_digest:
                raise ValueError("Resume this Fly checkpoint with its original goal.")
            snapshot = self.state.to_dict()
            if replace_wait_ms is None:
                save_fly_checkpoint(self.path, snapshot, max_bytes=MAX_FLY_CHECKPOINT_BYTES)
            else:
                from wairu.sessions.journal import drain_write

                _, cancelled = await drain_write(asyncio.to_thread(
                    save_fly_checkpoint, self.path, snapshot, max_bytes=MAX_FLY_CHECKPOINT_BYTES,
                    replace_wait_seconds=replace_wait_ms / 1_000,
                ))
                if cancelled:
                    raise cancelled

    return FlyStateManager()


def _write_output(
    output_path: Path | None,
    *,
    research: bool,
    session: Any,
    last_response: str,
    iteration_results: list[dict],
    evidence_receipt: dict | None = None,
) -> bytes | None:
    """Route ``--output`` to the cited research report or the plain response.

    Under the research preset (``research`` and a live session) a structured,
    cited markdown report is rendered from the accumulated research state;
    otherwise the raw final response is written unchanged (F9 keeps the
    non-research path identical to before).
    """
    if research and session is not None:
        return _write_research_report(output_path, session, last_response, iteration_results,
                                      evidence_receipt=evidence_receipt)
    if output_path is not None:
        _write_final_output(output_path, last_response, iteration_results)
    return None


def _research_topic_from_goal(goal: str) -> str:
    """Extract the user's topic from a research goal template (best-effort).

    The research preset frames the goal as ``… Topic: <topic>\\n\\n …``; recover
    just the topic for a clean report title. Returns ``""`` when no ``Topic:``
    marker is present (a non-research goal), so the caller can fall back.
    """
    marker = "Topic:"
    idx = goal.find(marker)
    if idx == -1:
        return ""
    tail = goal[idx + len(marker) :]
    return tail.split("\n\n", 1)[0].strip()


def _write_research_report(
    output_path: Path | None,
    session: Any,
    last_response: str,
    iteration_results: list[dict],
    *,
    evidence_receipt: dict | None = None,
) -> bytes | None:
    """Render the research report and export the same bytes when a path was supplied.

    Renders the accumulated research working memory — executive summary,
    findings, claim-verification table, numbered bibliography — via
    :func:`~wairu.sessions.research_state.render_research_report`. Falls back to
    the final response for the summary when the model kept no separate
    ``synthesis_draft``. Non-fatal.
    """
    from wairu.sessions.research_state import render_research_report

    try:
        state = dict(session.get_research_state() or {})
    except Exception as exc:
        logger.debug("Research-state snapshot unavailable: %s", exc)
        state = {}

    # Summary falls back to the final response / last iteration text.
    if not str(state.get("synthesis_draft") or "").strip():
        summary = last_response
        if not summary and iteration_results:
            summary = iteration_results[-1].get("response") or ""
        state["synthesis_draft"] = summary or ""

    topic = _research_topic_from_goal(str(state.get("goal") or ""))
    if topic:
        state["title"] = topic
    if evidence_receipt is not None:
        state["evidence_receipt"] = evidence_receipt

    accessed = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        report = render_research_report(state, accessed=accessed).encode("utf-8")
    except Exception as exc:
        logger.warning("Failed to render research report: %s", exc)
        if output_path is not None:
            _write_final_output(output_path, last_response, iteration_results)
        return None

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(report)
            console.print(f"[green]Cited research report written to: {output_path}[/green]")
        except Exception as exc:
            logger.warning("Failed to write research report to %s: %s", output_path, exc)
            console.print(f"[yellow]Could not write research report to {output_path}: {exc}[/yellow]")
    return report


def _write_final_output(
    output_path: Path,
    last_response: str,
    iteration_results: list[dict],
) -> None:
    """Write the final agent response to a dedicated output file.

    Used by ``wairu research --output``. Falls back to the last iteration's
    response text when ``last_response`` is empty (e.g. when the loop ended
    via escalation before a final answer). Non-fatal.
    """
    content = _final_output_text(last_response, iteration_results)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        console.print(f"[green]Report written to: {output_path}[/green]")
    except Exception as exc:
        logger.warning("Failed to write final output to %s: %s", output_path, exc)
        console.print(f"[yellow]Could not write report to {output_path}: {exc}[/yellow]")


def _final_output_text(last_response: str, iteration_results: list[dict]) -> str:
    content = last_response
    if not content and iteration_results:
        content = iteration_results[-1].get("response") or ""
    return content or "(No final response was produced.)"


async def _export_transcript(
    session: Any,
    iteration_results: list[dict],
    solver: Optional[Any],
    start_time: datetime,
) -> None:
    """Export session transcript to file.

    Creates a Markdown transcript in the wairu transcripts directory.
    Non-fatal — failures are logged but do not crash the session.

    Args:
        session: AutonomousSession instance.
        iteration_results: Collected iteration result dicts.
        solver: Optional SolverStrategy for status info.
        start_time: When the session started (UTC).
    """
    try:
        from wairu.sessions.export import (
            ExportFormat,
            SessionExporter,
            create_transcript_from_session,
        )

        transcript = create_transcript_from_session(session, iterations=iteration_results)
        transcript.started_at = start_time.isoformat()
        transcript.ended_at = datetime.now(timezone.utc).isoformat()

        # Determine final status
        if iteration_results:
            last = iteration_results[-1]
            if last.get("goal_complete"):
                transcript.final_status = "completed"
            elif last.get("needs_escalation"):
                transcript.final_status = "escalated"
            elif last.get("phase") == "error":
                transcript.final_status = "error"
            else:
                transcript.final_status = "stopped"
        else:
            transcript.final_status = "no_iterations"

        # Attach solver info if available
        if solver is not None:
            try:
                transcript.solver_mode = solver.mode.value
                transcript.solver_status = solver.get_status()
            except Exception:
                pass

        # Write to file
        transcripts_dir = Path.home() / ".local" / "share" / "wairu" / "transcripts"
        transcripts_dir.mkdir(parents=True, exist_ok=True)

        session_id = getattr(session, "session_id", "unknown")
        output_path = transcripts_dir / f"{session_id}.md"

        exporter = SessionExporter()
        exporter.export_to_file(transcript, output_path, ExportFormat.MARKDOWN)

        console.print(f"[dim]Transcript saved: {output_path}[/dim]")
    except Exception as e:
        logger.debug(f"Transcript export failed (non-fatal): {e}")


__all__ = ["fly_command"]
