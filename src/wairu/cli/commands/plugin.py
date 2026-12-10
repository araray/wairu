# src/wairu/cli/commands/plugin.py
"""
Wairu Plugin Command

Manage plugins for Wairu:
- list:    List all loaded plugins and their status
- info:    Show detailed information about a plugin
- enable:  Enable a disabled plugin
- disable: Disable an enabled plugin

Usage:
    wairu plugin [ACTION] [PLUGIN_NAME]
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)
console = Console()


def plugin_command(
    action: str = "list",
    plugin_name: Optional[str] = None,
    config: Optional[Path] = None,
) -> None:
    """Manage plugins.

    Args:
        action: Action to perform (list, info, enable, disable).
        plugin_name: Plugin name (for info/enable/disable actions).
        config: Path to configuration file.
    """
    action = action.lower()

    if action == "list":
        asyncio.run(_list_plugins(config))
    elif action == "info":
        if not plugin_name:
            console.print("[red]Error: Plugin name required for 'info' action[/red]")
            console.print("[dim]Usage: wairu plugin info <plugin_name>[/dim]")
            return
        asyncio.run(_plugin_info(plugin_name, config))
    elif action == "enable":
        if not plugin_name:
            console.print("[red]Error: Plugin name required for 'enable' action[/red]")
            console.print("[dim]Usage: wairu plugin enable <plugin_name>[/dim]")
            return
        asyncio.run(_enable_plugin(plugin_name, config))
    elif action == "disable":
        if not plugin_name:
            console.print("[red]Error: Plugin name required for 'disable' action[/red]")
            console.print("[dim]Usage: wairu plugin disable <plugin_name>[/dim]")
            return
        asyncio.run(_disable_plugin(plugin_name, config))
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("[dim]Available actions: list, info, enable, disable[/dim]")


# ------------------------------------------------------------------
# Async implementations
# ------------------------------------------------------------------


def _read_plugin_config(config: Optional[Path]) -> dict:
    """Read ``[wairu.plugins]`` from a TOML config file (best-effort, sync)."""
    if not config or not config.exists():
        return {}
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]

        with open(config, "rb") as f:
            data = tomllib.load(f)

        wairu_cfg = data.get("wairu", {})
        return wairu_cfg.get("plugins", {})
    except Exception:
        return {}


async def _get_registry(config: Optional[Path] = None):
    """Create and populate a PluginRegistry.

    Args:
        config: Path to TOML config file (for plugin-specific config).

    Returns:
        A loaded :class:`~wairu.plugins.registry.PluginRegistry`.
    """
    from wairu.plugins.registry import PluginRegistry

    # Optionally load plugin config from TOML (blocking IO off the loop).
    plugin_config: dict = await asyncio.to_thread(_read_plugin_config, config)

    registry = PluginRegistry(plugin_config=plugin_config)
    await registry.discover_and_load()
    return registry


async def _list_plugins(config: Optional[Path] = None) -> None:
    """List all loaded plugins with their status."""
    registry = await _get_registry(config)

    if not registry.get_all():
        console.print("[dim]No plugins loaded.[/dim]")
        return

    table = Table(title="Wairu Plugins")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Version", style="green")
    table.add_column("Status", no_wrap=True)
    table.add_column("Tools", justify="right")
    table.add_column("Description")

    for plugin in sorted(registry.get_all(), key=lambda p: p.name):
        enabled = registry.is_enabled(plugin.name)
        status = "[green]enabled[/green]" if enabled else "[dim]disabled[/dim]"
        tool_count = str(len(plugin.get_tools()))

        table.add_row(
            plugin.name,
            plugin.version,
            status,
            tool_count,
            plugin.description,
        )

    console.print(table)

    await registry.shutdown()


async def _plugin_info(name: str, config: Optional[Path] = None) -> None:
    """Show detailed information about a plugin."""
    registry = await _get_registry(config)
    plugin = registry.get(name)

    if plugin is None:
        console.print(f"[red]Plugin not found: {name}[/red]")
        available = [p.name for p in registry.get_all()]
        if available:
            console.print(f"[dim]Available plugins: {', '.join(sorted(available))}[/dim]")
        await registry.shutdown()
        return

    meta = plugin.get_metadata()
    enabled = registry.is_enabled(name)

    console.print(f"\n[bold cyan]{meta.name}[/bold cyan] v{meta.version}")
    console.print(f"  {meta.description}")
    if meta.author:
        console.print(f"  [dim]Author:[/dim] {meta.author}")
    if meta.homepage:
        console.print(f"  [dim]Homepage:[/dim] {meta.homepage}")
    if meta.tags:
        console.print(f"  [dim]Tags:[/dim] {', '.join(meta.tags)}")
    if meta.dependencies:
        console.print(f"  [dim]Dependencies:[/dim] {', '.join(meta.dependencies)}")
    console.print(
        f"  [dim]Status:[/dim] {'[green]enabled[/green]' if enabled else '[dim]disabled[/dim]'}"
    )

    # Show tools
    tools = plugin.get_tools()
    if tools:
        console.print(f"\n  [bold]Tools ({len(tools)}):[/bold]")
        for t in tools:
            approval = " [yellow]⚠ requires approval[/yellow]" if t.requires_approval else ""
            risk = f" [risk={t.risk_level}]" if t.risk_level != "low" else ""
            console.print(f"    [green]{t.name}[/green] — {t.description}{approval}{risk}")

            if t.parameters:
                for pname, pinfo in t.parameters.items():
                    ptype = pinfo.get("type", "string")
                    required = pinfo.get("required", False)
                    default = pinfo.get("default")
                    suffix = " [dim](required)[/dim]" if required else f" [dim]={default!r}[/dim]"
                    console.print(f"      {pname}: {ptype}{suffix}")

    await registry.shutdown()


async def _enable_plugin(name: str, config: Optional[Path] = None) -> None:
    """Enable a plugin."""
    registry = await _get_registry(config)

    if name not in registry:
        console.print(f"[red]Plugin not found: {name}[/red]")
        await registry.shutdown()
        return

    if registry.is_enabled(name):
        console.print(f"[yellow]Plugin '{name}' is already enabled[/yellow]")
    elif registry.enable(name):
        console.print(f"[green]✓ Plugin '{name}' enabled[/green]")
        console.print("[dim]Note: this change is for the current session only.[/dim]")
    else:
        console.print(f"[red]Plugin '{name}' is unavailable in this session.[/red]")

    await registry.shutdown()


async def _disable_plugin(name: str, config: Optional[Path] = None) -> None:
    """Disable a plugin."""
    registry = await _get_registry(config)

    if name not in registry:
        console.print(f"[red]Plugin not found: {name}[/red]")
        await registry.shutdown()
        return

    if not registry.is_enabled(name):
        console.print(f"[yellow]Plugin '{name}' is already disabled[/yellow]")
    else:
        registry.disable(name)
        console.print(f"[green]✓ Plugin '{name}' disabled[/green]")
        console.print("[dim]Note: this change is for the current session only.[/dim]")

    await registry.shutdown()


__all__ = ["plugin_command"]
