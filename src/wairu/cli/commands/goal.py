# src/wairu/cli/commands/goal.py
"""
Wairu Goal Command

Manage goals for autonomous operation:
- list: List active goals
- set: Set a new primary goal
- progress: Show goal progress
- clear: Clear all goals

Usage:
    wairu goal [ACTION] [GOAL_TEXT]
"""

import asyncio
import logging
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table

from wairu.exceptions import GoalError

logger = logging.getLogger(__name__)
console = Console()


def goal_command(
    action: str = "list",
    goal_text: Optional[str] = None,
    config: Optional[Path] = None,
) -> None:
    """
    Manage goals.

    Args:
        action: Action to perform (list, set, progress, clear)
        goal_text: Goal text (for 'set' action)
        config: Path to configuration file
    """
    action = action.lower()

    if action == "list":
        asyncio.run(_list_goals(config))
    elif action == "set":
        if not goal_text:
            console.print("[red]Error: Goal text required for 'set' action[/red]")
            console.print('[dim]Usage: wairu goal set "Your goal here"[/dim]')
            return
        asyncio.run(_set_goal(goal_text, config))
    elif action == "progress":
        asyncio.run(_show_progress(config))
    elif action == "clear":
        asyncio.run(_clear_goals(config))
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("[dim]Valid actions: list, set, progress, clear[/dim]")


async def _list_goals(config: Optional[Path]) -> None:
    """List active goals."""
    from wairu.sessions.manager import SessionManager

    session_manager = SessionManager(config_path=config)

    try:
        goals = await session_manager.get_active_goals()

        if not goals:
            console.print("\n[dim]No active goals[/dim]")
            console.print("[dim]Use 'wairu goal set \"Your goal\"' to create one[/dim]\n")
            return

        console.print("\n[bold]Active Goals[/bold]\n")

        table = Table(box=None)
        table.add_column("#", style="cyan", width=3)
        table.add_column("Goal", style="white")
        table.add_column("Progress", style="green", width=12)
        table.add_column("Status", style="yellow")

        for i, goal in enumerate(goals, 1):
            progress_str = f"{goal.get('progress', 0) * 100:.0f}%"
            status = goal.get("status", "active")
            description = goal.get("description", "Unknown")

            # Truncate long descriptions
            if len(description) > 50:
                description = description[:47] + "..."

            table.add_row(str(i), description, progress_str, status)

        console.print(table)
        console.print()

    finally:
        await session_manager.close()


async def _set_goal(goal_text: str, config: Optional[Path]) -> None:
    """Set a new primary goal."""
    from wairu.sessions.manager import SessionManager

    session_manager = SessionManager(config_path=config)

    try:
        goal_id = await session_manager.set_primary_goal(goal_text)

        console.print(f"\n[green]✓ Goal set:[/green] {goal_text}")
        console.print(f"[dim]Goal ID: {goal_id}[/dim]")
        console.print("\n[dim]Use 'wairu fly' to pursue this goal autonomously[/dim]\n")

    except Exception as e:
        console.print(f"[red]Failed to set goal:[/red] {e}")
        raise GoalError(f"Failed to set goal: {e}") from e
    finally:
        await session_manager.close()


async def _show_progress(config: Optional[Path]) -> None:
    """Show detailed goal progress."""
    from wairu.sessions.manager import SessionManager

    session_manager = SessionManager(config_path=config)

    try:
        goals = await session_manager.get_active_goals()

        if not goals:
            console.print("\n[dim]No active goals[/dim]\n")
            return

        console.print("\n[bold]Goal Progress[/bold]\n")

        for goal in goals:
            description = goal.get("description", "Unknown")
            progress = goal.get("progress", 0)
            sub_goals = goal.get("sub_goals", [])

            # Display main goal with progress bar
            console.print(f"[cyan]{description}[/cyan]")

            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=40),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                console=console,
            ) as progress_bar:
                task = progress_bar.add_task("Progress", total=100)
                progress_bar.update(task, completed=progress * 100)

            # Display sub-goals if any
            if sub_goals:
                console.print("[dim]Sub-goals:[/dim]")
                for sub in sub_goals:
                    status_icon = "✓" if sub.get("completed", False) else "○"
                    sub_desc = sub.get("description", "Unknown")
                    console.print(f"  {status_icon} {sub_desc}")

            console.print()

    finally:
        await session_manager.close()


async def _clear_goals(config: Optional[Path]) -> None:
    """Clear all goals."""
    from wairu.sessions.manager import SessionManager

    # Confirm before clearing
    confirm = console.input("[yellow]Clear all goals? (y/n):[/yellow] ")
    if confirm.lower() not in ("y", "yes"):
        console.print("[dim]Cancelled[/dim]")
        return

    session_manager = SessionManager(config_path=config)

    try:
        count = await session_manager.clear_all_goals()
        console.print(f"\n[green]✓ Cleared {count} goal(s)[/green]\n")

    finally:
        await session_manager.close()


__all__ = ["goal_command"]
