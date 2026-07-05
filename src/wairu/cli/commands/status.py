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

import logging
import platform
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

from wairu import __version__

logger = logging.getLogger(__name__)
console = Console()


def _load_effective_config(config_path: Optional[Path]) -> dict:
    """Load effective configuration using the full resolution chain.

    Resolution order (later wins):
      1. Package default config
      2. User config
      3. CLI-specified config
    """
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found]
        except ImportError:
            return {}

    def _read(path: Optional[Path]) -> dict:
        if not path or not path.exists():
            return {}
        try:
            with open(path, "rb") as f:
                return tomllib.load(f)
        except Exception:
            return {}

    def _merge(base: dict, override: dict) -> dict:
        result = dict(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = _merge(result[key], value)
            else:
                result[key] = value
        return result

    try:
        from wairu.config import get_default_config_path, get_user_config_path

        effective = _read(get_default_config_path())
        effective = _merge(effective, _read(get_user_config_path()))
    except Exception:
        effective = {}

    if config_path:
        effective = _merge(effective, _read(config_path))

    return effective


def status_command(
    config: Optional[Path] = None,
    verbose: bool = False,
) -> None:
    """
    Show system status.

    Args:
        config: Path to configuration file
        verbose: Show detailed status
    """
    console.print("\n[bold blue]Wairu System Status[/bold blue]\n")

    # Load effective configuration for status display
    effective_config = _load_effective_config(config)

    # Basic info
    _display_basic_info()

    # Configuration status
    _display_config_status(config, effective_config)

    # Provider status
    _display_provider_status(verbose, effective_config)

    # Storage status
    _display_storage_status(verbose)

    # Session status
    _display_session_status(verbose)

    if verbose:
        # Resource status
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


def _display_config_status(config_path: Optional[Path], effective_config: dict) -> None:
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

    # Active provider/model from effective config
    wairu_cfg = effective_config.get("wairu", {})
    llmcore_cfg = effective_config.get("llmcore", {})

    active_provider = (
        wairu_cfg.get("default_provider")
        or llmcore_cfg.get("default_provider")
        or "[dim]not set[/dim]"
    )
    active_model = (
        wairu_cfg.get("default_model")
        or llmcore_cfg.get("default_model")
        or "[dim]provider default[/dim]"
    )

    table.add_row("Default provider", active_provider)
    table.add_row("Default model", active_model if active_model else "[dim]provider default[/dim]")

    # Environment overrides
    import os

    wairu_env_vars = {k: v for k, v in os.environ.items() if k.startswith("WAIRU_")}
    if wairu_env_vars:
        table.add_row("Environment overrides", f"{len(wairu_env_vars)} variables")
    else:
        table.add_row("Environment overrides", "[dim]None[/dim]")

    console.print(table)
    console.print()


def _display_provider_status(verbose: bool, effective_config: dict) -> None:
    """Display LLM provider status."""
    table = Table(title="LLM Providers", box=None)
    table.add_column("Provider", style="cyan")
    table.add_column("Status", style="green")
    if verbose:
        table.add_column("Details", style="dim")

    # Determine active provider from config
    wairu_cfg = effective_config.get("wairu", {})
    llmcore_cfg = effective_config.get("llmcore", {})
    active_provider = (
        wairu_cfg.get("default_provider") or llmcore_cfg.get("default_provider") or ""
    ).lower()

    providers = [
        ("Anthropic", "anthropic", "ANTHROPIC_API_KEY"),
        ("OpenAI", "openai", "OPENAI_API_KEY"),
        ("Google", "google", "GOOGLE_API_KEY"),
        ("Ollama", "ollama", None),  # Ollama doesn't require API key
    ]

    import os

    for display_name, provider_key, env_var in providers:
        is_active = provider_key == active_provider
        name_label = f"[bold]{display_name}[/bold] ★" if is_active else display_name

        if env_var:
            has_key = bool(os.environ.get(env_var))
            status = "✓ Configured" if has_key else "[dim]Not configured[/dim]"
            details = f"Key: {env_var[:20]}..." if has_key and verbose else ""
        else:
            # Check if Ollama is available
            status = _check_ollama_status()
            details = "Local" if verbose else ""

        if verbose:
            table.add_row(name_label, status, details)
        else:
            table.add_row(name_label, status)

    console.print(table)
    console.print()


def _check_ollama_status() -> str:
    """Check if Ollama is available."""
    try:
        import socket

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex(("localhost", 11434))
        sock.close()
        return "✓ Available" if result == 0 else "[dim]Not running[/dim]"
    except Exception:
        return "[dim]Unknown[/dim]"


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


def _display_session_status(verbose: bool) -> None:
    """Display active session status."""
    from pathlib import Path

    table = Table(title="Sessions", box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    # Check session directory
    session_dir = Path.home() / ".local" / "share" / "wairu" / "sessions"
    if session_dir.exists():
        sessions = list(session_dir.glob("*.json"))
        table.add_row("Session directory", str(session_dir))
        table.add_row("Saved sessions", str(len(sessions)))
    else:
        table.add_row("Session directory", "[dim]Not created yet[/dim]")
        table.add_row("Saved sessions", "0")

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
