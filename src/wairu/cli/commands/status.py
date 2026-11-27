# src/wairu/cli/commands/status.py
"""
Wairu Status Command

Displays system status including:
- Configuration status
- Provider availability
- Storage backends
- Active sessions
- Resource usage

Usage:
    wairu status [OPTIONS]
"""

import json
import logging
import platform
import sqlite3
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

from wairu import __version__

logger = logging.getLogger(__name__)
console = Console()


def status_command(
    config: Optional[Path] = None,
    verbose: bool = False,
    *,
    providers_only: bool = False,
    provider: str | None = None,
    as_json: bool = False,
    workspace_only: bool = False,
) -> None:
    """Show local system status or inspect the provider inventory."""
    if workspace_only:
        if providers_only or provider is not None or verbose:
            raise ValueError("Use --workspace with optional --json.")
        _display_session_status(as_json=as_json)
        return
    from wairu.provider_status import provider_status

    view = provider_status(config, instance=provider)
    if as_json:
        print(json.dumps(view))
        return
    if providers_only or provider is not None:
        _display_provider_status(view)
        return

    console.print("\n[bold blue]Wairu System Status[/bold blue]\n")
    _display_basic_info()
    _display_config_status(config)
    _display_provider_status(view)
    _display_storage_status(verbose)
    _display_session_status()
    if verbose:
        _display_resource_status()


def _display_basic_info() -> None:
    """Display basic system information."""
    table = Table(title="System Information", box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Wairu version", __version__)
    table.add_row("Python version", platform.python_version())
    table.add_row("Platform", platform.platform())

    # Try to get llmcore version
    try:
        from llmcore import __version__ as llmcore_version

        table.add_row("llmcore version", llmcore_version)
    except ImportError:
        table.add_row("llmcore version", "[red]Not installed[/red]")

    console.print(table)
    console.print()


def _display_config_status(config_path: Optional[Path]) -> None:
    """Display configuration status."""
    table = Table(title="Configuration", box=None)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    # Config file
    if config_path:
        if config_path.exists():
            table.add_row("Config file", f"✓ {config_path}")
        else:
            table.add_row("Config file", f"[red]✗ Not found: {config_path}[/red]")
    else:
        # Check default locations
        default_paths = [
            Path.home() / ".config" / "wairu" / "config.toml",
            Path.home() / ".wairu" / "config.toml",
            Path("wairu.toml"),
        ]
        found = None
        for p in default_paths:
            if p.exists():
                found = p
                break

        if found:
            table.add_row("Config file", f"✓ {found} (default)")
        else:
            table.add_row("Config file", "[yellow]Using defaults[/yellow]")

    # Environment overrides
    import os

    wairu_env_vars = {k: v for k, v in os.environ.items() if k.startswith("WAIRU_")}
    if wairu_env_vars:
        table.add_row("Environment overrides", f"{len(wairu_env_vars)} variables")
    else:
        table.add_row("Environment overrides", "[dim]None[/dim]")

    console.print(table)
    console.print()


def _display_provider_status(view: dict) -> None:
    from rich.text import Text

    from wairu.provider_status import provider_status_rows

    table = Table(title="LLM Providers", box=None, show_header=False)
    table.add_column(style="cyan", no_wrap=True)
    table.add_column()
    for name, details in provider_status_rows(view):
        table.add_row(Text(name), Text(details))

    console.print(table)
    console.print()


def _display_storage_status(verbose: bool) -> None:
    """Display storage backend status."""
    import importlib.util

    # Relational storage
    table = Table(title="Session Storage", box=None)
    table.add_column("Backend", style="cyan")
    table.add_column("Status", style="green")

    # Check SQLite (always available)
    table.add_row("SQLite", "✓ Available (built-in)")

    # Check PostgreSQL
    if importlib.util.find_spec("psycopg") is not None:
        table.add_row("PostgreSQL", "✓ Available")
    else:
        table.add_row("PostgreSQL", "[dim]Not installed[/dim]")

    console.print(table)
    console.print()

    # Vector storage
    vector_table = Table(title="Vector Storage", box=None)
    vector_table.add_column("Backend", style="cyan")
    vector_table.add_column("Status", style="green")

    # Check ChromaDB
    if importlib.util.find_spec("chromadb") is not None:
        vector_table.add_row("ChromaDB", "✓ Available")
    else:
        vector_table.add_row("ChromaDB", "[dim]Not installed[/dim]")

    # Check pgvector (requires psycopg + pgvector extension)
    if (
        importlib.util.find_spec("pgvector") is not None
        and importlib.util.find_spec("psycopg") is not None
    ):
        vector_table.add_row("pgvector", "✓ Available")
    else:
        vector_table.add_row("pgvector", "[dim]Not installed[/dim]")

    console.print(vector_table)
    console.print()


def _display_session_status(*, as_json: bool = False) -> None:
    """Display the recorded conversations available to reopen in this checkout."""
    from rich.text import Text

    from wairu.sessions.journal import default_journal
    from wairu.sessions.session_history import workspace_conversation_rows, workspace_conversation_status

    try:
        report = workspace_conversation_status(default_journal(), str(Path.cwd().resolve()))
    except (OSError, ValueError, sqlite3.Error) as exc:
        if as_json:
            raise ValueError("Could not read the local conversation journal.") from exc
        console.print("Could not read the local conversation journal.", style="yellow")
        return
    if as_json:
        print(json.dumps(report))
        return
    table = Table(title="Workspace conversations", box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    for label, value in workspace_conversation_rows(report):
        table.add_row(Text(label), Text(value))
    console.print(table)
    console.print()


def _display_resource_status() -> None:
    """Display resource usage status."""
    try:
        import psutil

        table = Table(title="Resource Usage", box=None)
        table.add_column("Resource", style="cyan")
        table.add_column("Value", style="green")

        # CPU
        cpu_percent = psutil.cpu_percent(interval=0.1)
        table.add_row("CPU usage", f"{cpu_percent:.1f}%")

        # Memory
        memory = psutil.virtual_memory()
        table.add_row("Memory usage", f"{memory.percent:.1f}%")
        table.add_row("Memory available", f"{memory.available / (1024**3):.1f} GB")

        # Disk
        disk = psutil.disk_usage("/")
        table.add_row("Disk usage", f"{disk.percent:.1f}%")
        table.add_row("Disk free", f"{disk.free / (1024**3):.1f} GB")

        console.print(table)
        console.print()

    except ImportError:
        console.print("[dim]Install psutil for resource monitoring[/dim]\n")


__all__ = ["status_command"]
