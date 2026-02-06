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
import logging
import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from wairu.tui.components import display_error

logger = logging.getLogger(__name__)
console = Console()


def fly_command(
    goal: str,
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    max_iterations: int = 10,
    max_hours: float = 24.0,
    max_cost: float = 10.0,
    dry_run: bool = False,
    early_config: Optional[dict[str, Any]] = None,
) -> None:
    """
    Start autonomous operation with a goal.

    Args:
        goal: The goal to pursue
        config: Path to configuration file
        provider: LLM provider override
        model: Model override
        max_iterations: Maximum cognitive cycle iterations
        max_hours: Maximum runtime in hours
        max_cost: Maximum cost in USD
        dry_run: If True, plan only without executing
        early_config: Pre-loaded config dict (to avoid re-loading)
    """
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
                max_iterations=max_iterations,
                max_hours=max_hours,
                max_cost=max_cost,
                dry_run=dry_run,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Autonomous operation interrupted by user[/yellow]")
    except Exception as e:
        display_error(f"Autonomous operation failed: {e}")
        logger.exception("Fly command failed")
        raise


async def _run_autonomous(
    goal: str,
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    max_iterations: int,
    max_hours: float,
    max_cost: float,
    dry_run: bool,
) -> None:
    """
    Run autonomous operation.

    This is the main async entry point for autonomous mode.
    """
    from wairu.sessions.manager import SessionManager

    # Calculate deadline
    start_time = datetime.now(timezone.utc)
    deadline = start_time + timedelta(hours=max_hours)

    # Display constraints
    _display_constraints(max_iterations, max_hours, max_cost, deadline)

    # Initialize session manager
    session_manager = SessionManager(config_path=config)
    session = None

    try:
        # Create autonomous session
        session = await session_manager.create_autonomous_session(
            goal=goal,
            provider=provider,
            model=model,
            max_iterations=max_iterations,
            max_cost_usd=max_cost,
            deadline=deadline,
        )

        if dry_run:
            # In dry run mode, just show the plan
            await _show_plan(session, goal)
            return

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

        # Run the cognitive cycle
        iteration = 0
        total_cost = 0.0
        last_response = ""
        pricing_available = True  # assume true until proven otherwise

        try:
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
                        console.print("[yellow]Deadline reached[/yellow]")
                        break

                    # Check cost
                    if total_cost >= max_cost:
                        console.print("[yellow]Cost limit reached[/yellow]")
                        break

                    # Run one iteration
                    result = await session.run_iteration()

                    iteration += 1
                    total_cost += result.get("cost", 0.0)
                    if not result.get("pricing_available", True):
                        pricing_available = False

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

                    # Display the LLM's response if available.
                    # Use progress.print() so output is safely interleaved
                    # with the live progress display.  The previous
                    # stop() → console.print() → start() approach caused
                    # the Panel to be trampled by the next Progress redraw.
                    response_text = result.get("response", "")
                    if response_text:
                        progress.print(
                            Panel(
                                response_text.strip(),
                                title=f"[bold]Iteration {iteration}[/bold]",
                                border_style="blue",
                            )
                        )
                        last_response = response_text

                    # Check if goal is complete
                    if result.get("goal_complete", False):
                        console.print("\n[green]✓ Goal completed![/green]")
                        break

                    # Check if escalation needed
                    if result.get("needs_escalation", False):
                        # Stop the Progress spinner before prompting — Rich's
                        # Live display fights with console.input() for terminal
                        # control, causing the input to hang.
                        progress.stop()
                        try:
                            await _handle_escalation(
                                result,
                                original_sigint,
                                original_sigterm,
                                handle_signal,
                            )
                        finally:
                            progress.start()
        finally:
            # Restore signal handlers so Ctrl+C works normally again
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

        # Display final status
        goal_status = session.get_goal_status() if session else None
        _display_completion(
            iteration,
            total_cost,
            start_time,
            last_response=last_response,
            pricing_available=pricing_available,
            goal_status=goal_status,
        )

    finally:
        # Cleanup: close autonomous session first (shuts down LLMCore
        # connections), then the session manager
        if session is not None:
            await session.close()
        await session_manager.close()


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
) -> None:
    """Handle escalation requiring human input.

    Temporarily restores the original SIGINT handler so that Ctrl+C
    raises KeyboardInterrupt and breaks out of the blocking input() call,
    rather than being swallowed by the custom graceful-shutdown handler.
    """
    console.print("\n[yellow]⚠ Human input required[/yellow]")
    console.print(
        Panel(
            result.get("escalation_message", "Decision needed"),
            title="Escalation",
            border_style="yellow",
        )
    )

    # Temporarily restore default SIGINT so Ctrl+C raises KeyboardInterrupt
    # during the blocking console.input() call.
    if original_sigint is not None:
        signal.signal(signal.SIGINT, original_sigint)
    try:
        response = console.input("[bold]Continue? (y/n):[/bold] ")
    finally:
        # Re-install the custom handler for the next iteration
        if custom_handler is not None:
            signal.signal(signal.SIGINT, custom_handler)

    if response.lower() not in ("y", "yes"):
        raise KeyboardInterrupt("User declined to continue")


def _display_completion(
    iterations: int,
    total_cost: float,
    start_time: datetime,
    *,
    last_response: str = "",
    pricing_available: bool = True,
    goal_status: Optional[dict[str, Any]] = None,
) -> None:
    """Display completion summary.

    Args:
        iterations: Number of iterations completed.
        total_cost: Accumulated cost across iterations.
        start_time: When the operation started (UTC).
        last_response: The final LLM response text (for summary).
        pricing_available: Whether the model had pricing data.
        goal_status: Optional dict from AutonomousSession.get_goal_status().
    """
    duration = datetime.now(timezone.utc) - start_time

    # Show the last LLM response as a final summary if available
    if last_response:
        console.print(
            Panel(
                last_response.strip(),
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

    console.print(table)


__all__ = ["fly_command"]
