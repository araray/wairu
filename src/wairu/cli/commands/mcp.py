# src/wairu/cli/commands/mcp.py
"""
Wairu MCP Command (F1)

Manage MCP (Model Context Protocol) servers:
- list:    Show configured servers and their status
- add:     Add a server to the user config (~/.config/wairu/config.toml)
- remove:  Remove a server from the user config
- enable/disable: Set a declared server's enabled flag in the active profile
- test:    Connect to a server, list its tools, and disconnect

Usage:
    wairu mcp [list]
    wairu mcp add <name> <command> [args...] [--env K=V] [--allow tool]
    wairu mcp add <name> --transport sse|http --url <url> [--header K=V]
    wairu mcp remove <name>
    wairu mcp enable|disable <name>
    wairu mcp test <name>
    wairu mcp resources <name> [--read <uri>]
    wairu mcp prompts <name>
    wairu mcp serve [--allow tool[,tool]] [--sse|--http HOST:PORT]

Config writes are TEXT-LEVEL edits of the ``[wairu.mcp.servers.<name>]``
table: the rest of the user config file — including comments and layout —
is preserved verbatim.  (A tomllib+writer round-trip of the whole file
would drop comments, and no TOML writer is a declared wairu dependency.)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

logger = logging.getLogger(__name__)
console = Console()

# Server names become TOML bare keys and tool-name prefixes; keep them tame.
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")

# Header line of a server block in the user config (bare-key names only —
# exactly what `wairu mcp add` writes).
_SERVER_HEADER_RE = re.compile(r"^\s*\[wairu\.mcp\.servers\.(?P<name>[A-Za-z0-9_-]+)\]\s*(#.*)?$")


def mcp_command(
    action: str = "list",
    name: Optional[str] = None,
    command_args: Optional[list[str]] = None,
    env: Optional[list[str]] = None,
    allow: Optional[list[str]] = None,
    config: Optional[Path] = None,
    transport: str = "stdio",
    url: Optional[str] = None,
    header: Optional[list[str]] = None,
    read: Optional[str] = None,
    sse: Optional[str] = None,
    http: Optional[str] = None,
) -> None:
    """Manage MCP servers.

    Args:
        action: Action to perform (list, add, remove, enable, disable, test, resources,
            templates, prompts, serve).
        name: Server name (for add/remove/test/resources/prompts).
        command_args: Launch command followed by its arguments (stdio add).
        env: ``KEY=VALUE`` environment entries (stdio add).
        allow: For add — tool names exempt from approval; for serve — extra
            tool names to expose beyond the read-only default set.
        config: Optional explicit config file (used by list/test/resources/
            prompts/serve).
        transport: Client transport for add — ``stdio`` (default), ``sse`` or
            ``http``.
        url: Endpoint URL for the ``sse`` / ``http`` transports (add).
        header: ``KEY=VALUE`` HTTP header entries for sse/http (add).
        read: Resource URI to read (resources action).
        sse: ``HOST:PORT`` to serve over SSE (serve action).
        http: ``HOST:PORT`` to serve over streamable HTTP (serve action).
    """
    action = action.lower()

    if action == "list":
        _list_servers(config)
    elif action == "add":
        transport = (transport or "stdio").lower()
        if not name:
            console.print("[red]Error: server name required for 'add'[/red]")
            raise typer.Exit(1)
        if transport == "stdio" and not command_args:
            console.print("[red]Error: server name and command required for 'add'[/red]")
            console.print(
                "[dim]Usage: wairu mcp add <name> <command> \\[args...] "
                "\\[--env K=V] \\[--allow tool][/dim]"
            )
            raise typer.Exit(1)
        if transport in ("sse", "http") and not url:
            console.print(f"[red]Error: --url is required for --transport {transport}[/red]")
            console.print(
                "[dim]Usage: wairu mcp add <name> --transport "
                f"{transport} --url <url> \\[--header K=V][/dim]"
            )
            raise typer.Exit(1)
        _add_server(
            name,
            command_args or [],
            env or [],
            allow or [],
            transport=transport,
            url=url or "",
            header_entries=header or [],
        )
    elif action == "remove":
        if not name:
            console.print("[red]Error: server name required for 'remove'[/red]")
            console.print("[dim]Usage: wairu mcp remove <name>[/dim]")
            raise typer.Exit(1)
        _remove_server(name)
    elif action in {"enable", "disable"}:
        from wairu.config.mcp_write import set_mcp_profile_enabled

        if not name or command_args:
            raise typer.BadParameter(f"Use wairu mcp {action} SERVER.")
        try:
            profile = set_mcp_profile_enabled(config, name, action == "enable")
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(Text(f"{action.capitalize()}d MCP server {name} in {profile}."))
    elif action == "test":
        if not name:
            console.print("[red]Error: server name required for 'test'[/red]")
            console.print("[dim]Usage: wairu mcp test <name>[/dim]")
            raise typer.Exit(1)
        asyncio.run(_test_server(name, config))
    elif action in {"resources", "templates"}:
        if not name:
            console.print(f"[red]Error: server name required for '{action}'[/red]")
            raise typer.Exit(1)
        if action == "templates" and read:
            console.print("[red]Use 'mcp resources --read' with the expanded URI to read a resource.[/red]")
            raise typer.Exit(1)
        asyncio.run(_show_resources(name, config, read, templates=action == "templates"))
    elif action == "prompts":
        if not name:
            console.print("[red]Error: server name required for 'prompts'[/red]")
            console.print("[dim]Usage: wairu mcp prompts <name>[/dim]")
            raise typer.Exit(1)
        asyncio.run(_show_prompts(name, config))
    elif action == "serve":
        _serve(config, allow or [], sse=sse, http=http)
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print(
            "[dim]Available actions: list, add, remove, enable, disable, test, resources, "
            "templates, prompts, serve[/dim]"
        )
        raise typer.Exit(1)


# ------------------------------------------------------------------
# list
# ------------------------------------------------------------------


def _sdk_available() -> bool:
    """Whether the optional ``mcp`` SDK is importable."""
    try:
        import mcp  # noqa: F401
    except ImportError:
        return False
    return True


def _list_servers(config: Optional[Path]) -> None:
    """List configured MCP servers (defaults + user/explicit config merged)."""
    from wairu.plugins.mcp_bridge import load_mcp_config, load_mcp_server_configs

    servers = load_mcp_server_configs(load_mcp_config(config))

    if not _sdk_available():
        console.print(
            "[yellow]Note: the 'mcp' SDK is not installed — servers cannot be "
            "used until you run: pip install 'wairu\\[mcp]'[/yellow]"
        )

    if not servers:
        console.print("[dim]No MCP servers configured.[/dim]")
        console.print("[dim]Add one with: wairu mcp add <name> <command> \\[args...][/dim]")
        return

    table = Table(title="MCP Servers")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Transport", no_wrap=True)
    table.add_column("Endpoint")
    table.add_column("Allowed tools")

    for server in servers:
        status = "[green]enabled[/green]" if server.enabled else "[dim]disabled[/dim]"
        if server.transport == "stdio":
            endpoint = " ".join([server.command, *server.args])
        else:
            endpoint = server.url
        allowed = ", ".join(server.allow) if server.allow else "[dim]none (all HITL)[/dim]"
        table.add_row(server.name, status, server.transport, endpoint, allowed)

    console.print(table)


# ------------------------------------------------------------------
# add / remove — text-level user-config editing
# ------------------------------------------------------------------


def _toml_str(value: str) -> str:
    """Encode a string as a TOML basic string (JSON escaping is TOML-valid)."""
    return json.dumps(value)


def _format_server_block(
    name: str,
    command: str,
    args: list[str],
    env: dict[str, str],
    allow: list[str],
    transport: str = "stdio",
    url: str = "",
    headers: Optional[dict[str, str]] = None,
) -> str:
    """Render one ``[wairu.mcp.servers.<name>]`` table as TOML text."""
    lines = [f"[wairu.mcp.servers.{name}]"]
    if transport and transport != "stdio":
        lines.append(f"transport = {_toml_str(transport)}")
    if transport in ("sse", "http"):
        lines.append(f"url = {_toml_str(url)}")
        if headers:
            pairs = ", ".join(f"{_toml_str(k)} = {_toml_str(v)}" for k, v in headers.items())
            lines.append(f"headers = {{ {pairs} }}")
    else:
        lines.append(f"command = {_toml_str(command)}")
        lines.append(f"args = [{', '.join(_toml_str(a) for a in args)}]")
        if env:
            pairs = ", ".join(f"{_toml_str(k)} = {_toml_str(v)}" for k, v in env.items())
            lines.append(f"env = {{ {pairs} }}")
    lines.append("enabled = true")
    lines.append(f"allow = [{', '.join(_toml_str(t) for t in allow)}]")
    return "\n".join(lines) + "\n"


def _remove_server_block(text: str, name: str) -> tuple[str, bool]:
    """Remove the ``[wairu.mcp.servers.<name>]`` table from config text.

    Deletes from the table header up to (excluding) the next table header
    or EOF.  Everything else — comments, layout, other tables — is
    preserved verbatim.

    Args:
        text: Full config file text.
        name: Server name (bare key).

    Returns:
        ``(new_text, removed)``.
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    removed = False
    skipping = False
    for line in lines:
        match = _SERVER_HEADER_RE.match(line)
        if match:
            if match.group("name") == name:
                skipping = True
                removed = True
                continue
            skipping = False
            out.append(line)
            continue
        if skipping:
            if line.lstrip().startswith("["):  # next table starts — stop skipping
                skipping = False
                out.append(line)
            continue
        out.append(line)
    return "".join(out), removed


def _parse_env_entries(entries: list[str]) -> dict[str, str]:
    """Parse ``KEY=VALUE`` strings into a dict, rejecting malformed items."""
    env: dict[str, str] = {}
    for entry in entries:
        key, sep, value = entry.partition("=")
        if not sep or not key.strip():
            console.print(f"[red]Error: invalid --env entry {entry!r} (expected KEY=VALUE)[/red]")
            raise typer.Exit(1)
        env[key.strip()] = value
    return env


def _user_config_path() -> Path:
    """The user config file that add/remove edit."""
    from wairu.config import get_user_config_path

    return get_user_config_path()


def _add_server(
    name: str,
    command_args: list[str],
    env_entries: list[str],
    allow: list[str],
    transport: str = "stdio",
    url: str = "",
    header_entries: Optional[list[str]] = None,
) -> None:
    """Add (or replace) a server block in the user config."""
    if not _NAME_RE.match(name):
        console.print(
            f"[red]Error: invalid server name {name!r} — use letters, digits, "
            f"'_' or '-' (must not start with '-')[/red]"
        )
        raise typer.Exit(1)

    if transport not in ("stdio", "sse", "http"):
        console.print(
            f"[red]Error: invalid --transport {transport!r} "
            "(expected stdio, sse or http)[/red]"
        )
        raise typer.Exit(1)

    command = ""
    args: list[str] = []
    env: dict[str, str] = {}
    headers: dict[str, str] = {}
    if transport == "stdio":
        env = _parse_env_entries(env_entries)
        command, *args = command_args
    else:
        headers = _parse_env_entries(header_entries or [])

    path = _user_config_path()
    text = path.read_text() if path.exists() else ""

    text, replaced = _remove_server_block(text, name)
    block = _format_server_block(
        name, command, args, env, allow, transport=transport, url=url, headers=headers
    )
    if text and not text.endswith("\n"):
        text += "\n"
    if text:
        text += "\n"
    text += block

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)

    verb = "Updated" if replaced else "Added"
    console.print(f"[green]✓ {verb} MCP server '{name}' in {path}[/green]")
    console.print(
        "[dim]All its tools require approval by default; add tool names to "
        f"the 'allow' list of \\[wairu.mcp.servers.{name}] to exempt them.[/dim]"
    )
    console.print(f"[dim]Try it with: wairu mcp test {name}[/dim]")


def _remove_server(name: str) -> None:
    """Remove a server block from the user config."""
    path = _user_config_path()
    if not path.exists():
        console.print(f"[yellow]No user config at {path} — nothing to remove.[/yellow]")
        raise typer.Exit(1)

    text, removed = _remove_server_block(path.read_text(), name)
    if not removed:
        console.print(f"[yellow]MCP server '{name}' not found in {path}[/yellow]")
        raise typer.Exit(1)

    path.write_text(text)
    console.print(f"[green]✓ Removed MCP server '{name}' from {path}[/green]")


# ------------------------------------------------------------------
# test / resources / prompts (live server inspection)
# ------------------------------------------------------------------


def _resolve_server(name: str, config: Optional[Path]) -> Any:
    """Resolve a configured server by name (or exit); require the mcp SDK.

    Returns:
        The :class:`MCPServerConfig` for ``name``.
    """
    from wairu.plugins.mcp_bridge import load_mcp_config, load_mcp_server_configs

    servers = {s.name: s for s in load_mcp_server_configs(load_mcp_config(config))}
    server = servers.get(name)
    if server is None:
        console.print(f"[red]MCP server '{name}' is not configured.[/red]")
        if servers:
            console.print(f"[dim]Configured servers: {', '.join(sorted(servers))}[/dim]")
        else:
            console.print("[dim]Add one with: wairu mcp add <name> <command> \\[args...][/dim]")
        raise typer.Exit(1)

    if not _sdk_available():
        console.print(
            "[red]The 'mcp' SDK is not installed.[/red] "
            "Install it with: pip install 'wairu\\[mcp]'"
        )
        raise typer.Exit(1)
    return server


async def _test_server(name: str, config: Optional[Path]) -> None:
    """Connect to a configured server, list its tools, and disconnect."""
    from wairu.plugins.mcp_bridge import MCPToolSource

    server = _resolve_server(name, config)

    endpoint = (
        " ".join([server.command, *server.args])
        if server.transport == "stdio"
        else f"{server.transport} {server.url}"
    )
    console.print(f"Connecting to MCP server [cyan]{name}[/cyan] "
                  f"([dim]{endpoint}[/dim]) ...")

    source = MCPToolSource(server)
    try:
        definitions = await asyncio.to_thread(source.get_tool_definitions)
        if source.state != "connected":
            console.print(f"[red]✗ Could not connect to MCP server '{name}'[/red]")
            console.print("[dim]See the warning above for details.[/dim]")
            raise typer.Exit(1)

        console.print(f"[green]✓ Connected — {len(definitions)} tool(s)[/green]")
        if definitions:
            table = Table(title=f"Tools on '{name}'")
            table.add_column("Tool", style="green", no_wrap=True)
            table.add_column("Approval", no_wrap=True)
            table.add_column("Description")
            for td in definitions:
                approval = (
                    "[yellow]required[/yellow]" if td.requires_approval else "[green]auto[/green]"
                )
                table.add_row(td.name, approval, td.description)
            console.print(table)

        # Additive: note any resources/prompts the server also offers.
        try:
            resources = await source.list_resources()
        except (LookupError, ValueError) as exc:
            console.print(str(exc), markup=False)
            resources = []
        try:
            prompts = await source.list_prompts()
        except (LookupError, ValueError) as exc:
            console.print(str(exc), markup=False)
            prompts = []
        if resources or prompts:
            console.print(
                f"[dim]Also offers {len(resources)} resource(s) and "
                f"{len(prompts)} prompt(s) — inspect with "
                f"`wairu mcp resources {name}` / `wairu mcp prompts {name}`.[/dim]"
            )
    finally:
        await source.close()
    console.print("[dim]Disconnected.[/dim]")


async def _show_resources(name: str, config: Optional[Path], read: Optional[str], *, templates=False) -> None:
    """List a server's MCP resources, or read one with ``--read <uri>``."""
    from wairu.plugins.mcp_bridge import MCPToolSource

    server = _resolve_server(name, config)
    source = MCPToolSource(server)
    try:
        if read:
            value = await source.read_resource(read)
            if source.state != "connected":
                console.print(f"[red]✗ Could not connect to MCP server '{name}'[/red]")
                raise typer.Exit(1)
            text = value.get("text", "") if isinstance(value, dict) else str(value)
            console.print(f"Read resource {read}", markup=False)
            console.print(text or "(empty)", markup=False)
            if isinstance(value, dict) and value.get("truncated"):
                console.print("Resource output truncated.")
            return

        resources = await (source.list_resource_templates() if templates else source.list_resources())
        if source.state != "connected":
            console.print(f"[red]✗ Could not connect to MCP server '{name}'[/red]")
            raise typer.Exit(1)
        label = "Resource templates" if templates else "Resources"
        if not resources:
            console.print(f"Server '{name}' offers no MCP {label.lower()}.", markup=False)
            return
        table = Table(title=Text(f"{label} on '{name}'"))
        table.add_column("URI template" if templates else "URI", style="cyan", no_wrap=True)
        table.add_column("Name")
        table.add_column("Type", no_wrap=True)
        table.add_column("Description")
        locator = "uriTemplate" if templates else "uri"
        for res in resources:
            table.add_row(*(Text(res.get(key, "")) for key in (locator, "name", "mimeType", "description")))
        console.print(table)
        if not templates:
            console.print(f"Read one with: wairu mcp resources {name} --read <uri>", markup=False)
    except (LookupError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc
    finally:
        await source.close()


async def _show_prompts(name: str, config: Optional[Path]) -> None:
    """List a server's MCP prompts."""
    from wairu.plugins.mcp_bridge import MCPToolSource

    server = _resolve_server(name, config)
    source = MCPToolSource(server)
    try:
        prompts = await source.list_prompts()
        if source.state != "connected":
            console.print(f"[red]✗ Could not connect to MCP server '{name}'[/red]")
            raise typer.Exit(1)
        if not prompts:
            console.print(f"[dim]Server '{name}' offers no MCP prompts.[/dim]")
            return
        table = Table(title=f"Prompts on '{name}'")
        table.add_column("Prompt", style="green", no_wrap=True)
        table.add_column("Arguments")
        table.add_column("Description")
        for prompt in prompts:
            args = ", ".join(
                a.get("name", "") + ("*" if a.get("required") else "")
                for a in prompt.get("arguments", [])
            )
            table.add_row(Text(prompt.get("name", "")), Text(args or "none"), Text(prompt.get("description", "")))
        console.print(table)
        console.print("[dim]Arguments marked * are required.[/dim]")
    except (LookupError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc
    finally:
        await source.close()


# ------------------------------------------------------------------
# serve (server mode — expose wairu's builtin tools over MCP)
# ------------------------------------------------------------------


def _parse_host_port(value: str, default_port: int = 8000) -> tuple[str, int]:
    """Parse a ``HOST:PORT`` / ``HOST`` / ``:PORT`` string.

    Returns:
        ``(host, port)``, defaulting host to ``127.0.0.1`` and port to
        ``default_port``.
    """
    host, sep, port_str = value.rpartition(":")
    if not sep:  # bare host or bare port
        host, port_str = (value, "") if not value.isdigit() else ("", value)
    host = host.strip() or "127.0.0.1"
    if port_str.strip():
        try:
            port = int(port_str)
        except ValueError:
            console.print(f"[red]Error: invalid port in {value!r}[/red]")
            raise typer.Exit(1) from None
    else:
        port = default_port
    return host, port


def _serve_allow_set(config: Optional[Path], allow: list[str]) -> set[str]:
    """Merge --allow entries (comma-splittable) with ``[wairu.mcp.serve]`` allow."""
    from wairu.plugins.mcp_bridge import load_mcp_config

    allow_set: set[str] = set()
    for entry in allow:
        allow_set.update(part.strip() for part in entry.split(",") if part.strip())
    serve_cfg = load_mcp_config(config).get("serve", {})
    if isinstance(serve_cfg, dict):
        cfg_allow = serve_cfg.get("allow", [])
        if isinstance(cfg_allow, list):
            allow_set.update(str(t) for t in cfg_allow)
    return allow_set


def _serve(
    config: Optional[Path],
    allow: list[str],
    *,
    sse: Optional[str],
    http: Optional[str],
) -> None:
    """Serve wairu's builtin plugin tools over MCP (``wairu mcp serve``).

    Only genuinely read-only tools are exposed by default — low risk, no
    approval required, and marked ``idempotent`` (side-effect-free). Mutating
    tools (even low-risk ones such as ``note_save`` / ``todo_write``) and
    higher-risk tools require explicit allowlisting via ``--allow`` or the
    ``[wairu.mcp.serve]`` ``allow`` config. Server mode has no interactive
    HITL, so this boundary is the safety guard.
    """
    if not _sdk_available():
        console.print(
            "[red]The 'mcp' SDK is not installed.[/red] "
            "Install it with: pip install 'wairu\\[mcp]'"
        )
        raise typer.Exit(1)

    if sse and http:
        console.print("[red]Error: choose only one of --sse / --http[/red]")
        raise typer.Exit(1)

    if sse:
        run_transport = "sse"
        host, port = _parse_host_port(sse)
    elif http:
        run_transport = "streamable-http"
        host, port = _parse_host_port(http)
    else:
        run_transport = "stdio"
        host, port = "127.0.0.1", 8000

    allow_set = _serve_allow_set(config, allow)
    asyncio.run(_serve_async(config, allow_set, run_transport, host, port))


async def _serve_async(
    config: Optional[Path],
    allow_set: set[str],
    run_transport: str,
    host: str,
    port: int,
) -> None:
    """Build the plugin registry + FastMCP server and run it (one event loop).

    Diagnostics go to stderr so the stdio transport's stdout stays a clean MCP
    channel.
    """
    from wairu.plugins.mcp_server import build_wairu_mcp_server
    from wairu.plugins.registry import PluginRegistry
    from wairu.plugins.sources import RegistryToolSource

    err = Console(stderr=True)

    registry = PluginRegistry(auto_enable_builtin=True)
    await registry.discover_and_load()
    source = RegistryToolSource(registry)

    server, exposed, skipped = build_wairu_mcp_server(
        source, allow=allow_set, host=host, port=port
    )

    err.print(f"[green]wairu mcp serve[/green] — exposing {len(exposed)} tool(s) over "
              f"[cyan]{run_transport}[/cyan]")
    if exposed:
        err.print(f"[dim]Exposed: {', '.join(exposed)}[/dim]")
    if skipped:
        err.print(
            f"[yellow]Withheld {len(skipped)} non-read-only tool(s)[/yellow] "
            f"[dim](risk > low, not allowlisted): {', '.join(skipped)}[/dim]"
        )
        err.print("[dim]Allow one with: wairu mcp serve --allow <tool>[/dim]")
    if run_transport != "stdio":
        err.print(f"[dim]Listening on {host}:{port}[/dim]")

    try:
        if run_transport == "sse":
            await server.run_sse_async()
        elif run_transport == "streamable-http":
            await server.run_streamable_http_async()
        else:
            await server.run_stdio_async()
    finally:
        await registry.shutdown()


__all__ = ["mcp_command"]
