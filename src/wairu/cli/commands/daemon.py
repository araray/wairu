# src/wairu/cli/commands/daemon.py
"""
Wairu Daemon CLI Commands

Provides CLI commands for managing the wairu daemon:
    wairu daemon start   - Start the daemon with a goal
    wairu daemon stop    - Stop the running daemon
    wairu daemon status  - Show daemon status
    wairu daemon logs    - Show recent daemon logs
    wairu daemon systemd - Generate systemd unit file

Usage:
    wairu daemon start --goal "Fix all failing tests"
    wairu daemon status
    wairu daemon stop
    wairu daemon logs --lines 100
    wairu daemon systemd --goal "Monitor codebase" --output wairu.service
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

logger = logging.getLogger(__name__)
console = Console()

# Default paths (also configurable via [wairu.daemon] config)
DEFAULT_SOCKET_PATH = "/tmp/wairu.sock"
DEFAULT_PID_FILE = "/tmp/wairu.pid"


def daemon_command(
    action: str,
    goal: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    engine: str | None = None,
    warm_up: bool | None = None,
    max_iterations: int = 100,
    max_cost: float = 50.0,
    lines: int = 50,
    output: str | None = None,
    config: Path | None = None,
    early_config: dict[str, Any] | None = None,
) -> None:
    """Dispatch daemon subcommand.

    Args:
        action: Subcommand — start, stop, status, logs, systemd.
        goal: Goal text (required for start/systemd).
        provider: LLM provider override.
        model: Model override.
        engine: Autonomous execution engine override.
        warm_up: Eagerly warm llmcore providers and embeddings before first use.
        max_iterations: Max iterations for the session.
        max_cost: Max cost in USD.
        lines: Number of log lines to show.
        output: Output path for systemd unit file.
        config: Configuration file path.
        early_config: Pre-loaded config dict.
    """
    # Load daemon config from the wairu config
    daemon_cfg = (early_config or {}).get("wairu", {}).get("daemon", {})
    autonomous_cfg = (early_config or {}).get("wairu", {}).get("autonomous", {})
    socket_path = daemon_cfg.get("socket_path", DEFAULT_SOCKET_PATH)
    pid_file = daemon_cfg.get("pid_file", DEFAULT_PID_FILE)
    execution_engine = engine or autonomous_cfg.get("execution_engine", "lite")
    warm_up_enabled = bool(autonomous_cfg.get("warm_up", False) if warm_up is None else warm_up)

    if action == "start":
        if not goal:
            console.print("[red]Error:[/red] --goal is required for daemon start")
            console.print('[dim]Usage: wairu daemon start --goal "Your goal here"[/dim]')
            return
        _start_daemon(
            goal=goal,
            provider=provider,
            model=model,
            engine=execution_engine,
            max_iterations=max_iterations,
            max_cost=max_cost,
            socket_path=socket_path,
            pid_file=pid_file,
            config_path=config,
            warm_up=warm_up_enabled,
        )

    elif action == "stop":
        _stop_daemon(pid_file=pid_file, socket_path=socket_path)

    elif action == "status":
        asyncio.run(_show_status(socket_path=socket_path, pid_file=pid_file))

    elif action == "logs":
        asyncio.run(_show_logs(socket_path=socket_path, lines=lines))

    elif action == "systemd":
        if not goal:
            console.print("[red]Error:[/red] --goal is required for systemd generation")
            return
        _generate_systemd(
            goal=goal,
            provider=provider,
            model=model,
            max_iterations=max_iterations,
            max_cost=max_cost,
            output_path=output,
            config_path=str(config) if config else None,
            warm_up=warm_up_enabled,
        )

    else:
        console.print(f"[red]Unknown daemon action:[/red] {action}")
        console.print("[dim]Available: start, stop, status, logs, systemd[/dim]")


def _start_daemon(
    goal: str,
    provider: str | None,
    model: str | None,
    engine: str,
    max_iterations: int,
    max_cost: float,
    socket_path: str,
    pid_file: str,
    config_path: Path | None,
    warm_up: bool = False,
) -> None:
    """Start the daemon server."""
    from wairu.daemon.server import DaemonServer, is_daemon_running

    # Check if already running
    existing_pid = is_daemon_running(pid_file=pid_file, socket_path=socket_path)
    if existing_pid:
        console.print(f"[yellow]Daemon is already running[/yellow] (PID: {existing_pid})")
        console.print("[dim]Use 'wairu daemon stop' to stop it first[/dim]")
        return

    console.print("[bold blue]🚀 Starting daemon[/bold blue]")
    console.print(f"[dim]Goal: {goal}[/dim]")
    console.print(f"[dim]Socket: {socket_path}[/dim]")
    console.print(f"[dim]PID file: {pid_file}[/dim]")
    console.print()

    server = DaemonServer(
        socket_path=socket_path,
        pid_file=pid_file,
    )

    try:
        asyncio.run(
            server.start(
                goal=goal,
                provider=provider,
                model=model,
                execution_engine=engine,
                max_iterations=max_iterations,
                max_cost_usd=max_cost,
                config_path=config_path,
                warm_up=warm_up,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Daemon stopped by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Daemon failed:[/red] {e}")
        logger.exception("Daemon start failed")


def _stop_daemon(pid_file: str, socket_path: str) -> None:
    """Stop a running daemon."""
    from wairu.daemon.server import is_daemon_running, stop_daemon

    pid = is_daemon_running(pid_file=pid_file, socket_path=socket_path)
    if not pid:
        console.print("[yellow]No daemon is running[/yellow]")
        return

    console.print(f"[bold]Stopping daemon[/bold] (PID: {pid})")

    # Try graceful IPC stop first
    try:
        from wairu.daemon.client import DaemonClient

        client = DaemonClient(socket_path=socket_path, timeout=5.0)
        stopped = asyncio.run(client.stop())
        if stopped:
            console.print("[green]✓ Daemon stop requested via IPC[/green]")

            # Wait briefly for process to exit
            import time

            for _ in range(10):
                if not is_daemon_running(pid_file=pid_file, socket_path=socket_path):
                    console.print("[green]✓ Daemon stopped[/green]")
                    return
                time.sleep(0.5)

            console.print("[yellow]Daemon still running, sending SIGTERM[/yellow]")
    except Exception:
        pass

    # Fall back to SIGTERM
    if stop_daemon(pid_file=pid_file):
        console.print("[green]✓ SIGTERM sent[/green]")
    else:
        console.print("[red]Failed to stop daemon[/red]")


async def _show_status(socket_path: str, pid_file: str) -> None:
    """Display daemon status."""
    from wairu.daemon.server import is_daemon_running

    pid = is_daemon_running(pid_file=pid_file, socket_path=socket_path)

    if not pid:
        console.print("[yellow]No daemon is running[/yellow]")
        return

    # Try to get detailed status via IPC
    try:
        from wairu.daemon.client import DaemonClient

        client = DaemonClient(socket_path=socket_path, timeout=5.0)
        status = await client.status()

        table = Table(title="Daemon Status", box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("PID", str(status.get("pid", pid)))
        table.add_row("Status", "Running ✅" if status.get("running") else "Stopped ❌")

        if status.get("paused"):
            table.add_row("Paused", "Yes ⏸")

        table.add_row("Goal", str(status.get("goal", "N/A")))
        table.add_row("Iteration", str(status.get("iteration", 0)))

        cost = status.get("total_cost", 0.0)
        table.add_row("Total Cost", f"${cost:.4f}" if cost > 0 else "N/A (local model)")

        uptime = status.get("uptime_seconds")
        if uptime is not None:
            hours = int(uptime // 3600)
            minutes = int((uptime % 3600) // 60)
            seconds = int(uptime % 60)
            table.add_row("Uptime", f"{hours}h {minutes}m {seconds}s")

        table.add_row("Socket", str(status.get("socket", socket_path)))

        preview = status.get("last_response_preview", "")
        if preview:
            table.add_row("Last Response", preview[:100])

        console.print(table)

    except (ConnectionError, RuntimeError) as e:
        console.print(f"[yellow]Daemon is running (PID: {pid}) but IPC failed:[/yellow] {e}")


async def _show_logs(socket_path: str, lines: int) -> None:
    """Display recent daemon logs."""
    try:
        from wairu.daemon.client import DaemonClient

        client = DaemonClient(socket_path=socket_path, timeout=5.0)
        log_lines = await client.logs(lines=lines)

        if not log_lines:
            console.print("[dim]No logs available[/dim]")
            return

        console.print(f"[bold]Last {len(log_lines)} log lines:[/bold]\n")
        for line in log_lines:
            console.print(f"  {line}")

    except ConnectionError:
        console.print("[yellow]Cannot connect to daemon — is it running?[/yellow]")
    except RuntimeError as e:
        console.print(f"[red]Error:[/red] {e}")


def _generate_systemd(
    goal: str,
    provider: str | None,
    model: str | None,
    max_iterations: int,
    max_cost: float,
    output_path: str | None,
    config_path: str | None,
    warm_up: bool = False,
) -> None:
    """Generate a systemd unit file."""
    from wairu.daemon.systemd import generate_unit_file

    content = generate_unit_file(
        goal=goal,
        provider=provider,
        model=model,
        max_iterations=max_iterations,
        max_cost=max_cost,
        config_path=config_path,
        warm_up=warm_up,
    )

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        console.print(f"[green]✓ Unit file written to:[/green] {path}")
        console.print(f"\n[dim]Install with: sudo cp {path} /etc/systemd/system/[/dim]")
        console.print(
            "[dim]Then: sudo systemctl daemon-reload && sudo systemctl enable --now wairu[/dim]"
        )
    else:
        console.print(Panel(content, title="wairu.service", border_style="blue"))


__all__ = ["daemon_command"]
