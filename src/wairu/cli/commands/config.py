# src/wairu/cli/commands/config.py
"""
Wairu Config Command

Configuration management:
- show: Display current effective configuration with source annotations
- edit: Open user config file in $EDITOR
- validate: Check syntax and values of config files
- path: Print config file paths

Usage:
    wairu config [ACTION]
"""

import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from wairu.exceptions import ConfigurationError

logger = logging.getLogger(__name__)
console = Console()

# Known top-level sections and their expected types for basic validation.
# Maps dotted-key → expected Python type (or tuple of types).
_EXPECTED_TYPES: dict[str, type | tuple[type, ...]] = {
    "wairu.default_provider": str,
    "wairu.default_model": str,
    "wairu.tui_enabled": bool,
    "wairu.log_level": str,
    "wairu.data_dir": str,
    "wairu.interactive.show_banner": bool,
    "wairu.interactive.auto_save": bool,
    "wairu.interactive.max_history": int,
    "wairu.interactive.prompt_style": str,
    "wairu.autonomous.max_iterations": int,
    "wairu.autonomous.max_cost_usd": (int, float),
    "wairu.autonomous.max_hours": (int, float),
    "wairu.autonomous.confirm_destructive": bool,
    "wairu.autonomous.checkpoint_interval": int,
    "wairu.autonomous.escalation_mode": str,
    "llmcore.default_provider": str,
    "llmcore.default_model": str,
    "llmcore.timeout": int,
    "llmcore.max_retries": int,
    "llmcore.rag.enabled": bool,
    "llmcore.rag.retrieval_k": int,
    "llmcore.rag.similarity_threshold": (int, float),
    "llmcore.agents.enabled": bool,
    "llmcore.agents.sandbox_mode": str,
    "logging.level": str,
    "logging.file.enabled": bool,
    "telemetry.enabled": bool,
}

# Enum-like constraints for specific keys.
_ALLOWED_VALUES: dict[str, list[str]] = {
    "wairu.default_provider": [
        "anthropic",
        "openai",
        "google",
        "ollama",
        "mistral",
        "xai",
        "deepseek",
    ],
    "wairu.log_level": ["DEBUG", "INFO", "WARNING", "ERROR"],
    "wairu.interactive.prompt_style": ["simple", "full"],
    "wairu.autonomous.escalation_mode": ["prompt", "auto_skip", "auto_abort"],
    "llmcore.default_provider": [
        "anthropic",
        "openai",
        "google",
        "ollama",
        "mistral",
        "xai",
        "deepseek",
    ],
    "llmcore.storage.session.backend": ["sqlite", "postgresql"],
    "llmcore.storage.vector.backend": ["chromadb", "pgvector"],
    "llmcore.agents.sandbox_mode": ["none", "docker", "vm"],
    "logging.level": ["DEBUG", "INFO", "WARNING", "ERROR"],
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def config_command(
    action: str = "show",
    config: Optional[Path] = None,
) -> None:
    """
    Manage configuration.

    Args:
        action: Action to perform (show, edit, validate, path).
        config: Path to configuration file (CLI override).
    """
    action = action.lower()

    if action == "show":
        _show_config(config)
    elif action == "edit":
        _edit_config(config)
    elif action == "validate":
        _validate_config(config)
    elif action == "path":
        _show_paths(config)
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("[dim]Valid actions: show, edit, validate, path[/dim]")


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def _show_config(cli_config: Optional[Path]) -> None:
    """Display the effective configuration with source annotations."""
    from wairu.config import get_default_config_path, get_user_config_path

    default_path = get_default_config_path()
    user_path = get_user_config_path()
    explicit_path = cli_config

    # Load each layer
    default_cfg = _load_toml(default_path)
    user_cfg = _load_toml(user_path)
    explicit_cfg = _load_toml(explicit_path) if explicit_path else {}

    # Build effective config: default ← user ← explicit
    effective = _deep_merge(default_cfg, user_cfg)
    effective = _deep_merge(effective, explicit_cfg)

    # Source tracking
    sources: dict[str, str] = {}
    _tag_sources(default_cfg, "default", sources)
    _tag_sources(user_cfg, "user", sources)
    if explicit_cfg:
        _tag_sources(explicit_cfg, "cli", sources)

    console.print("\n[bold blue]Effective Configuration[/bold blue]\n")

    # Show which files are active
    file_table = Table(box=None, show_header=False, padding=(0, 2))
    file_table.add_column("Label", style="dim")
    file_table.add_column("Path")
    file_table.add_row(
        "Default:", str(default_path) if default_path.exists() else "[dim]not found[/dim]"
    )
    file_table.add_row("User:", str(user_path) if user_path.exists() else "[dim]not created[/dim]")
    if explicit_path:
        file_table.add_row(
            "CLI:", str(explicit_path) if explicit_path.exists() else "[red]not found[/red]"
        )
    console.print(file_table)
    console.print()

    # Render as a tree
    if not effective:
        console.print("[dim]No configuration found.[/dim]\n")
        return

    tree = Tree("[bold]config[/bold]")
    _build_tree(tree, effective, sources, prefix="")
    console.print(tree)
    console.print()


def _build_tree(
    node: Tree,
    data: dict[str, Any],
    sources: dict[str, str],
    prefix: str,
) -> None:
    """Recursively build a Rich Tree from nested config dict."""
    for key, value in sorted(data.items()):
        full_key = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            branch = node.add(f"[bold cyan]{key}[/bold cyan]")
            _build_tree(branch, value, sources, full_key)
        else:
            source = sources.get(full_key, "default")
            source_tag = _source_style(source)

            # Format the value
            if isinstance(value, str) and not value:
                val_str = '[dim]""[/dim]'
            elif isinstance(value, str):
                val_str = f'[green]"{value}"[/green]'
            elif isinstance(value, bool):
                val_str = f"[yellow]{str(value).lower()}[/yellow]"
            elif isinstance(value, (int, float)):
                val_str = f"[magenta]{value}[/magenta]"
            elif isinstance(value, list):
                val_str = f"[magenta]{value}[/magenta]"
            else:
                val_str = str(value)

            node.add(f"{key} = {val_str}  {source_tag}")


def _source_style(source: str) -> str:
    """Return a styled source badge."""
    if source == "user":
        return "[bold green](user)[/bold green]"
    elif source == "cli":
        return "[bold blue](cli)[/bold blue]"
    else:
        return "[dim](default)[/dim]"


# ---------------------------------------------------------------------------
# edit
# ---------------------------------------------------------------------------


def _edit_config(cli_config: Optional[Path]) -> None:
    """Open the user config file in $EDITOR."""
    from wairu.config import get_user_config_path

    config_path = cli_config or get_user_config_path()

    if not config_path.exists():
        console.print(f"[yellow]Config file does not exist:[/yellow] {config_path}")
        console.print("[dim]Run 'wairu init' to create it first.[/dim]")
        return

    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or _find_editor()
    if not editor:
        console.print("[red]No editor found.[/red]")
        console.print("[dim]Set the EDITOR environment variable, e.g.:[/dim]")
        console.print("[dim]  export EDITOR=nano[/dim]")
        return

    console.print(f"[dim]Opening {config_path} with {editor}...[/dim]")
    try:
        subprocess.run([editor, str(config_path)], check=True)
    except FileNotFoundError:
        console.print(f"[red]Editor not found:[/red] {editor}")
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Editor exited with error:[/red] {e.returncode}")


def _find_editor() -> Optional[str]:
    """Try to find a common editor on the system."""
    for candidate in ("nano", "vi", "vim", "nvim", "code", "emacs"):
        try:
            result = subprocess.run(
                ["which", candidate],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.returncode == 0:
                return candidate
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def _validate_config(cli_config: Optional[Path]) -> None:
    """Validate config file syntax and known value constraints."""
    from wairu.config import get_default_config_path, get_user_config_path

    paths_to_check: list[tuple[str, Path]] = []

    # Always validate default
    default_path = get_default_config_path()
    if default_path.exists():
        paths_to_check.append(("default", default_path))

    # User config
    user_path = get_user_config_path()
    if user_path.exists():
        paths_to_check.append(("user", user_path))

    # CLI override
    if cli_config and cli_config.exists():
        paths_to_check.append(("cli", cli_config))

    if not paths_to_check:
        console.print("[yellow]No config files found to validate.[/yellow]")
        console.print("[dim]Run 'wairu init' to create a config file.[/dim]")
        return

    console.print("\n[bold blue]Configuration Validation[/bold blue]\n")

    total_errors = 0
    total_warnings = 0

    for label, path in paths_to_check:
        errors: list[str] = []
        warnings: list[str] = []

        # Step 1: TOML syntax check
        try:
            data = _load_toml(path)
        except ConfigurationError as e:
            console.print(f"  [red]✗ {label}[/red] ({path})")
            console.print(f"    [red]Syntax error: {e}[/red]\n")
            total_errors += 1
            continue

        # Step 2: Type checks on known keys
        flat = _flatten(data)
        for dotted_key, value in flat.items():
            expected = _EXPECTED_TYPES.get(dotted_key)
            if expected is not None and not isinstance(value, expected):
                errors.append(
                    f"{dotted_key}: expected {_type_name(expected)}, "
                    f"got {type(value).__name__} ({value!r})"
                )

            allowed = _ALLOWED_VALUES.get(dotted_key)
            if allowed is not None and isinstance(value, str) and value:
                # Case-insensitive check for enum values
                if value.upper() not in [a.upper() for a in allowed]:
                    warnings.append(f"{dotted_key}: '{value}' not in recommended values {allowed}")

        # Step 3: Report
        status = "[green]✓[/green]" if not errors else "[red]✗[/red]"
        console.print(f"  {status} [bold]{label}[/bold] ({path})")

        for e in errors:
            console.print(f"    [red]ERROR:[/red] {e}")
        for w in warnings:
            console.print(f"    [yellow]WARN:[/yellow]  {w}")

        if not errors and not warnings:
            console.print("    [green]All checks passed[/green]")

        console.print()
        total_errors += len(errors)
        total_warnings += len(warnings)

    # Summary
    if total_errors == 0 and total_warnings == 0:
        console.print("[green]✓ All configuration files are valid.[/green]\n")
    elif total_errors == 0:
        console.print(f"[yellow]⚠ {total_warnings} warning(s), 0 errors.[/yellow]\n")
    else:
        console.print(f"[red]✗ {total_errors} error(s), {total_warnings} warning(s).[/red]\n")


# ---------------------------------------------------------------------------
# path
# ---------------------------------------------------------------------------


def _show_paths(cli_config: Optional[Path]) -> None:
    """Print config file paths and existence status."""
    from wairu.config import get_default_config_path, get_user_config_path

    default_path = get_default_config_path()
    user_path = get_user_config_path()

    console.print("\n[bold blue]Configuration Paths[/bold blue]\n")

    table = Table(box=None, show_header=True, padding=(0, 2))
    table.add_column("Source", style="bold")
    table.add_column("Path")
    table.add_column("Status")

    def _status(p: Path) -> str:
        return "[green]exists[/green]" if p.exists() else "[dim]not found[/dim]"

    table.add_row("Default", str(default_path), _status(default_path))
    table.add_row("User", str(user_path), _status(user_path))
    if cli_config:
        table.add_row("CLI", str(cli_config), _status(cli_config))

    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_toml(path: Optional[Path]) -> dict[str, Any]:
    """Load a TOML file, returning empty dict if missing/None."""
    if not path or not path.exists():
        return {}

    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found]
        except ImportError as e:
            raise ConfigurationError(
                "No TOML parser available (need Python 3.11+ or tomli)"
            ) from e

    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        raise ConfigurationError(f"Failed to parse {path}: {e}") from e


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base (override wins)."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _tag_sources(
    data: dict[str, Any],
    source: str,
    out: dict[str, str],
    prefix: str = "",
) -> None:
    """Flatten a config dict and record source for each leaf key."""
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            _tag_sources(value, source, out, full_key)
        else:
            out[full_key] = source


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into dotted keys."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_flatten(value, full_key))
        else:
            result[full_key] = value
    return result


def _type_name(t: type | tuple[type, ...]) -> str:
    """Human-readable type name."""
    if isinstance(t, tuple):
        return " | ".join(x.__name__ for x in t)
    return t.__name__


__all__ = ["config_command"]
