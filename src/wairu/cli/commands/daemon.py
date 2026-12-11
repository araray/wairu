# src/wairu/cli/commands/daemon.py
"""
Wairu Daemon CLI Commands

Provides CLI commands for managing the wairu daemon:
    wairu daemon start   - Start the daemon with a goal or worktree queue
    wairu daemon stop    - Stop the running daemon
    wairu daemon pause   - Pause admission of new iterations and handoffs
    wairu daemon resume  - Resume admission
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

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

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
    worktree_handoffs: bool = False,
    workflow_schedules: bool = False,
    worker_trace_dir: Path | None = None,
    trace_http: bool = False,
    trace_context: bool = False,
    council_trace_dir: Path | None = None,
    trace_worker_http_bodies: int | None = None,
    trace_council_http_bodies: int | None = None,
    model_trace_dir: Path | None = None,
    trace_model_http_bodies: int | None = None,
) -> None:
    """Dispatch daemon subcommand.

    Args:
        action: Subcommand — start, stop, pause, resume, status, logs, systemd.
        goal: Goal text for the optional autonomous session.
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
        worktree_handoffs: Serve this repository's scheduled queue.
        workflow_schedules: Serve this workspace's typed workflow schedules.
    """
    # Load daemon config from the wairu config
    daemon_cfg = (early_config or {}).get("wairu", {}).get("daemon", {})
    autonomous_cfg = (early_config or {}).get("wairu", {}).get("autonomous", {})
    socket_path = daemon_cfg.get("socket_path", DEFAULT_SOCKET_PATH)
    pid_file = daemon_cfg.get("pid_file", DEFAULT_PID_FILE)
    execution_engine = engine or autonomous_cfg.get("execution_engine", "lite")
    warm_up_enabled = bool(autonomous_cfg.get("warm_up", False) if warm_up is None else warm_up)

    if worktree_handoffs and action != "start":
        raise typer.BadParameter("--worktree-handoffs applies to daemon start")
    if workflow_schedules and action != "start":
        raise typer.BadParameter("--workflow-schedules applies to daemon start")
    captures = {}
    if (worker_trace_dir is not None or council_trace_dir is not None or trace_http or trace_context
            or trace_worker_http_bodies is not None or trace_council_http_bodies is not None
            or model_trace_dir is not None or trace_model_http_bodies is not None):
        if action != "start" or not workflow_schedules:
            raise typer.BadParameter("Workflow tracing requires daemon start --workflow-schedules")
        from wairu.cli.commands.workflow import workflow_captures

        captures = workflow_captures(worker_trace_dir, council_trace_dir, trace_http, trace_context,
                                     trace_worker_http_bodies, trace_council_http_bodies=trace_council_http_bodies,
                                     model_dir=model_trace_dir, trace_model_http_bodies=trace_model_http_bodies)
    if action == "start":
        if not goal and not (worktree_handoffs or workflow_schedules):
            raise typer.BadParameter("Supply --goal, --worktree-handoffs or --workflow-schedules")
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
            worktree_handoffs=worktree_handoffs,
            handoff_poll_seconds=daemon_cfg.get("handoff_poll_seconds", 5),
            workflow_schedules=workflow_schedules,
            workflow_poll_seconds=daemon_cfg.get("workflow_poll_seconds", 5),
            **captures,
        )

    elif action == "stop":
        _stop_daemon(pid_file=pid_file, socket_path=socket_path)

    elif action in ("pause", "resume"):
        asyncio.run(_set_paused(socket_path, pause=action == "pause"))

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
        console.print("[dim]Available: start, stop, pause, resume, status, logs, systemd[/dim]")


def _start_daemon(
    goal: str | None,
    provider: str | None,
    model: str | None,
    engine: str,
    max_iterations: int,
    max_cost: float,
    socket_path: str,
    pid_file: str,
    config_path: Path | None,
    warm_up: bool = False,
    worktree_handoffs: bool = False,
    handoff_poll_seconds: int = 5,
    workflow_schedules: bool = False,
    workflow_poll_seconds: int = 5,
    worker_capture=None,
    council_capture=None,
    model_capture=None,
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
    if goal:
        console.print(f"[dim]Goal: {goal}[/dim]")
    console.print(f"[dim]Socket: {socket_path}[/dim]")
    console.print(f"[dim]PID file: {pid_file}[/dim]")
    console.print()

    server = DaemonServer(
        socket_path=socket_path,
        pid_file=pid_file,
    )

    try:
        handoff_worker = None
        worker_config = config_path.absolute() if config_path is not None else None
        if worktree_handoffs:
            from wairu.cli.commands.worktree_handoff import local_queue, review_handoff

            queue = local_queue()
            async def review(job, receipts):
                return await review_handoff(job, receipts, worker_config)

            handoff_worker = (queue, review)
            console.print(Text(f"Worktree handoffs: {queue.worktrees.origin}", style="dim"))
        workflow_worker = None
        if workflow_schedules:
            from wairu.cli.commands.workflow import local_schedules, step_scheduled_workflow

            schedules = local_schedules()

            async def run_workflow(run, cursor):
                return await step_scheduled_workflow(
                    schedules.workflows, run, cursor, worker_config,
                    worker_capture=worker_capture, council_capture=council_capture,
                    **({"model_capture": model_capture} if model_capture is not None else {}),
                )

            workflow_worker = (schedules, run_workflow)
            console.print(Text(f"Workflow schedules: {schedules.workspace}", style="dim"))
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
                handoff_worker=handoff_worker,
                handoff_poll_seconds=handoff_poll_seconds,
                workflow_worker=workflow_worker,
                workflow_poll_seconds=workflow_poll_seconds,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Daemon stopped by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Daemon failed:[/red] {e}")
        logger.exception("Daemon start failed")
        if worktree_handoffs or workflow_schedules:
            raise typer.Exit(1) from None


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


async def _set_paused(socket_path: str, *, pause: bool) -> None:
    from wairu.daemon.client import DaemonClient

    client = DaemonClient(socket_path=socket_path, timeout=5.0)
    try:
        accepted = await client.pause() if pause else await client.resume()
    except (ConnectionError, TimeoutError, RuntimeError) as exc:
        raise typer.BadParameter("Could not reach the daemon or apply the requested state") from exc
    if not accepted:
        raise typer.Exit(1)
    console.print("Daemon paused" if pause else "Daemon resumed")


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
        if handoffs := status.get("worktree_handoffs"):
            table.add_row("Worktree Handoffs", Text(handoffs["repository"]))
            table.add_row("Queue Poll", f"{handoffs['poll_seconds']}s")
            if last := handoffs.get("last"):
                table.add_row("Last Handoff", f"{last['state']} · {last['id']}")
        if workflows := status.get("workflow_schedules"):
            table.add_row("Workflow Schedules", Text(workflows["workspace"]))
            table.add_row("Workflow Poll", f"{workflows['poll_seconds']}s")
            if last := workflows.get("last"):
                table.add_row("Last Workflow", f"{last['state']} · {last['id']}")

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
