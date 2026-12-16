# src/wairu/cli/commands/config.py
"""
Wairu Config Command

Configuration management:
- show: Display current effective configuration with source annotations
- explain: Show the effective value and file contributions for a key
- snapshot: Print the safe effective-configuration snapshot as JSON
- edit: Open user config file in $EDITOR
- validate: Check syntax and values of config files
- path: Print config file paths

Usage:
    wairu config [ACTION]
"""

import json
import logging
import os
import re
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from wairu.config.resolver import (
    ConfigScope,
    EffectiveConfig,
    display_value,
    is_sensitive_key,
    parse_key,
    read_toml,
    resolve_config,
)
from wairu.exceptions import ConfigurationError

logger = logging.getLogger(__name__)
console = Console()

# Known top-level sections and their expected types for basic validation.
# Maps dotted-key → expected Python type (or tuple of types).
_EXPECTED_TYPES: dict[str, type | tuple[type, ...]] = {
    "wairu": dict,
    "wairu.default_provider": str,
    "wairu.default_model": str,
    "wairu.tui_enabled": bool,
    "wairu.log_level": str,
    "wairu.data_dir": str,
    "wairu.interactive.show_banner": bool,
    "wairu.project.workspace_settings": bool,
    "wairu.interactive.auto_save": bool,
    "wairu.interactive.max_history": int,
    "wairu.interactive.prompt_style": str,
    "wairu.autonomous.max_iterations": int,
    "wairu.autonomous.max_cost_usd": (int, float),
    "wairu.autonomous.max_hours": (int, float),
    "wairu.autonomous.confirm_destructive": bool,
    "wairu.autonomous.checkpoint_interval": int,
    "wairu.autonomous.escalation_mode": str,
    "llmcore": dict,
    "llmcore.default_provider": str,
    "llmcore.default_model": str,
    "llmcore.timeout": int,
    "llmcore.max_retries": int,
    "llmcore.rag.enabled": bool,
    "llmcore.rag.retrieval_k": int,
    "llmcore.rag.similarity_threshold": (int, float),
    "llmcore.agents.enabled": bool,
    "llmcore.agents.sandbox_mode": str,
    "logging": dict,
    "logging.level": str,
    "logging.components": dict,
    "logging.file.enabled": bool,
    "telemetry.enabled": bool,
}

# Enum-like constraints for specific keys.
_ALLOWED_VALUES: dict[str, list[str]] = {
    "wairu.log_level": ["DEBUG", "INFO", "WARNING", "ERROR"],
    "wairu.interactive.prompt_style": ["simple", "full"],
    "wairu.autonomous.escalation_mode": ["prompt", "auto_skip", "auto_abort"],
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
    *,
    key: str | None = None,
    scope: ConfigScope = "cli",
) -> int:
    """
    Manage configuration.

    Args:
        action: Action to perform (show, explain, edit, validate, path).
        config: Path to configuration file (CLI override).
    """
    action = action.lower()
    if key is not None and action not in ("explain", "snapshot"):
        raise ValueError("Only explain and snapshot take a configuration key")

    if action == "show":
        _show_config(config, scope)
    elif action == "explain":
        if key is None:
            raise ValueError("Supply a dotted key to explain")
        _explain_config(config, key, scope)
    elif action == "snapshot":
        _snapshot_config(config, key, scope)
    elif action == "edit":
        _edit_config(config)
    elif action == "validate":
        return _validate_config(config)
    elif action == "path":
        _show_paths(config)
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("[dim]Valid actions: show, explain, snapshot, edit, validate, path[/dim]")
    return 0


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def _show_config(cli_config: Optional[Path], scope: ConfigScope) -> None:
    """Display the effective configuration with source annotations."""
    snapshot = resolve_config(cli_config, scope=scope, track_provenance=True)
    effective = snapshot.values

    console.print("\n[bold blue]Effective Configuration[/bold blue]\n")

    files = Table(box=None, show_header=False, padding=(0, 2))
    for layer in snapshot.layers:
        files.add_row(layer.source.capitalize(), Text(str(layer.path)), layer.state)
    console.print(files)
    console.print()

    # Render as a tree
    if not effective:
        console.print("[dim]No configuration found.[/dim]\n")
        return

    tree = Tree("[bold]config[/bold]")
    _build_tree(tree, effective, snapshot)
    console.print(tree)
    _show_workspace_rejections(snapshot)
    console.print()


def _build_tree(node: Tree, data: dict[str, Any], snapshot: EffectiveConfig, prefix: tuple[str, ...] = ()) -> None:
    for key, value in sorted(data.items()):
        keys = (*prefix, key)
        if isinstance(value, dict) and not is_sensitive_key(keys):
            _build_tree(node.add(Text(key, style="bold cyan")), value, snapshot, keys)
        else:
            history = snapshot.history(keys)
            source = history[-1].source if history else "default"
            safe = display_value(value, keys)
            node.add(f"{escape(key)} = {escape(_format_value(safe))}  {_source_style(source)}")


def _format_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _explain_config(cli_config: Optional[Path], key: str, scope: ConfigScope) -> None:
    keys = parse_key(key)
    snapshot = resolve_config(cli_config, scope=scope, track_provenance=True)
    present, value = snapshot.lookup(keys)
    if not present:
        _show_workspace_rejections(snapshot, keys)
        raise ValueError(f"No effective value for {key!r} in {scope} scope")
    console.print(Text(f"{key} = {_format_value(display_value(value, keys))}"))
    table = Table(box=None)
    table.add_column("File layer")
    table.add_column("Contribution")
    history = {entry.source: entry.value for entry in snapshot.history(keys)}
    for layer in snapshot.layers:
        if layer.source in history:
            table.add_row(layer.source, Text(_format_value(history[layer.source])))
        elif layer.state != "loaded":
            table.add_row(layer.source, layer.state)
    if table.row_count:
        console.print(table)
    _show_workspace_rejections(snapshot, keys)


def _show_workspace_rejections(snapshot: EffectiveConfig, keys: tuple[str, ...] = ()) -> None:
    rejected = [
        entry for entry in snapshot.workspace_rejections
        if entry.keys[:len(keys)] == keys or keys[:len(entry.keys)] == entry.keys
    ]
    if not rejected:
        return
    table = Table(title="Rejected workspace settings", box=None)
    table.add_column("Key")
    table.add_column("Reason")
    for entry in rejected[:12]:
        label = ".".join(part[:64] if part.isidentifier() else json.dumps(part[:64]) for part in entry.keys)
        table.add_row(Text(label), entry.reason)
    if len(rejected) > 12:
        table.caption = f"Showing 12 of {len(rejected)}. Use config explain to inspect a key."
    console.print(table)


def _source_style(source: str) -> str:
    """Return a styled source badge."""
    if source == "user":
        return "[bold green](user)[/bold green]"
    elif source == "workspace":
        return "[cyan](workspace)[/cyan]"
    elif source == "cli":
        return "[bold blue](cli)[/bold blue]"
    else:
        return "[dim](default)[/dim]"


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------


def _snapshot_config(cli_config: Optional[Path], key: Optional[str], scope: ConfigScope) -> None:
    """Print only the safe JSON snapshot of the resolved file configuration."""
    from wairu.config.snapshot import snapshot_payload

    selector = parse_key(key) if key else ()
    snapshot = resolve_config(cli_config, scope=scope, track_provenance=True)
    payload = snapshot_payload(snapshot, selector, scope)
    print(json.dumps(payload, ensure_ascii=False))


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


def _validate_config(cli_config: Optional[Path]) -> int:
    """Validate config file syntax and known value constraints."""
    from wairu.config import get_default_config_path, get_user_config_path

    paths_to_check: list[tuple[str, Path]] = []

    # Always validate default
    default_path = get_default_config_path()
    if default_path.exists():
        paths_to_check.append(("default", default_path))

    llmcore_path = Path.home() / ".config" / "llmcore" / "config.toml"
    if llmcore_path.exists():
        paths_to_check.append(("llmcore user", llmcore_path))

    # User config
    user_path = get_user_config_path()
    if user_path.exists():
        paths_to_check.append(("user", user_path))

    # CLI override
    if cli_config is not None:
        if not cli_config.is_file():
            console.print(Text(f"Configuration file unavailable: {cli_config}", style="red"))
            return 1
        paths_to_check.append(("cli", cli_config))

    if not paths_to_check:
        console.print("[yellow]No config files found to validate.[/yellow]")
        console.print("[dim]Run 'wairu init' to create a config file.[/dim]")
        return 0

    console.print("\n[bold blue]Configuration Validation[/bold blue]\n")

    total_errors = 0
    total_warnings = 0
    readable = True

    for label, path in paths_to_check:
        display_path = escape(str(path))
        errors: list[str] = []
        warnings: list[str] = []

        # Step 1: TOML syntax check
        try:
            data = _load_toml(path)
        except ConfigurationError as e:
            console.print(f"  [red]✗ {label}[/red] ({display_path})")
            console.print(Text(f"    {e}\n", style="red"))
            readable = False
            total_errors += 1
            continue

        # Step 2: Type checks on known keys
        layer = EffectiveConfig(data, ())
        for dotted_key in sorted(_EXPECTED_TYPES.keys() | _ALLOWED_VALUES.keys()):
            present, value = layer.lookup(tuple(dotted_key.split(".")))
            if not present:
                continue
            expected = _EXPECTED_TYPES.get(dotted_key)
            if expected is not None and not isinstance(value, expected):
                errors.append(
                    f"{dotted_key}: expected {_type_name(expected)}, "
                    f"got {type(value).__name__}"
                )

            allowed = _ALLOWED_VALUES.get(dotted_key)
            if allowed is not None and isinstance(value, str) and value:
                # Case-insensitive check for enum values
                if value.upper() not in [a.upper() for a in allowed]:
                    warnings.append(f"{dotted_key}: choose one of {', '.join(allowed)}")

        # Step 3: Report
        status = "[green]✓[/green]" if not errors else "[red]✗[/red]"
        console.print(f"  {status} [bold]{label}[/bold] ({display_path})")

        for e in errors:
            console.print(f"    [red]ERROR:[/red] {e}")
        for w in warnings:
            console.print(f"    [yellow]WARN:[/yellow]  {w}")

        if not errors and not warnings:
            console.print("    [green]All checks passed[/green]")

        console.print()
        total_errors += len(errors)
        total_warnings += len(warnings)

    if readable:
        from wairu.credentials import configured_providers, provider_instance_name

        snapshot = resolve_config(cli_config)
        providers = configured_providers(SimpleNamespace(config_path=cli_config))
        for section in ("wairu", "llmcore"):
            _, provider = snapshot.lookup((section, "default_provider"))
            if isinstance(provider, str) and provider and provider_instance_name(provider) not in providers:
                console.print(Text(
                    f"    WARN: Unknown provider instance for {section}.default_provider.\n"
                    "    Check [providers.INSTANCE] and its adapter type.", style="yellow",
                ))
                total_warnings += 1

    # Summary
    if total_errors == 0 and total_warnings == 0:
        console.print("[green]✓ All configuration files are valid.[/green]\n")
    elif total_errors == 0:
        console.print(f"[yellow]⚠ {total_warnings} warning(s), 0 errors.[/yellow]\n")
    else:
        console.print(f"[red]✗ {total_errors} error(s), {total_warnings} warning(s).[/red]\n")
    return int(total_errors > 0)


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
        return read_toml(path)
    except tomllib.TOMLDecodeError as exc:
        location = re.search(r"\(at (?:line \d+, column \d+|end of document)\)$", str(exc))
        suffix = f" {location[0]}" if location else ""
        raise ConfigurationError(f"Syntax error{suffix}") from None
    except (OSError, UnicodeError) as exc:
        raise ConfigurationError(f"Could not read TOML ({type(exc).__name__})") from None


def _type_name(t: type | tuple[type, ...]) -> str:
    """Human-readable type name."""
    if isinstance(t, tuple):
        return " | ".join(x.__name__ for x in t)
    return t.__name__


__all__ = ["config_command"]
