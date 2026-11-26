"""Validate profile reloads and replace individual MCP sources."""

from __future__ import annotations

import asyncio
from typing import Any

from wairu.config.resolver import resolve_config
from wairu.plugins.mcp_bridge import MCPToolSource, load_mcp_server_configs

_LIVE_PATH = ("wairu", "mcp", "servers")


def _validate_layers(snapshot) -> None:
    for layer in snapshot.layers:
        if layer.state == "loaded" or (layer.state == "missing" and layer.source in {"user", "workspace"}):
            continue
        raise ValueError(f"Configuration reload rejected the {layer.source} layer ({layer.state})")


def check_conversation_reload(session) -> None:
    """Verify the edited profile before closing the active conversation."""
    from llmcore.api import LLMCore

    from wairu.config import llmcore_config_path

    _validate_layers(resolve_config(session.config_path, scope="runtime"))
    try:
        proposed = LLMCore.load_config(llmcore_config_path(session.config_path)).get("storage.session", {})
    except Exception:
        raise ValueError("Could not read the edited llmcore profile.") from None
    client = session._llmcore
    if client is None:
        return
    active = client.config.get("storage.session", {})
    if not active.get("type") or active.get("path") == ":memory:" or active.get("type") == "memory":
        raise ValueError("This conversation has no persistent model history. Export it before reopening.")
    if not _same_value(active, proposed):
        raise ValueError("The conversation store changed. Restore its settings before reloading this conversation.")


def _same_value(previous: Any, proposed: Any) -> bool:
    if type(previous) is not type(proposed):
        return False
    if isinstance(previous, dict):
        return previous.keys() == proposed.keys() and all(_same_value(value, proposed[key]) for key, value in previous.items())
    if isinstance(previous, list):
        return len(previous) == len(proposed) and all(_same_value(a, b) for a, b in zip(previous, proposed, strict=True))
    return previous == proposed


def _restart_keys(previous: Any, proposed: Any, path: tuple[str, ...] = ()) -> list[str]:
    if path == _LIVE_PATH:
        return []
    if isinstance(previous, dict) and isinstance(proposed, dict):
        return [
            changed
            for key in sorted(previous.keys() | proposed.keys())
            for changed in _restart_keys(previous.get(key, {}), proposed.get(key, {}), (*path, key))
        ]
    return [] if _same_value(previous, proposed) else [".".join(path)]


async def reload_mcp_configuration(session) -> str:
    await _check_mcp_update(session)
    snapshot = await asyncio.to_thread(resolve_config, session.config_path, scope="runtime",
                                       track_provenance=True, include_mcp=True)
    _validate_layers(snapshot)
    changed = _restart_keys(session._config, snapshot.values)
    if changed:
        detail = ", ".join(changed[:5])
        raise ValueError(f"Restart required for {detail}")

    configs = load_mcp_server_configs(snapshot.mcp, strict=True)
    changed = await _replace_mcp_sources(session, configs, snapshot=snapshot)
    if not changed:
        return "MCP configuration is current."
    return f"Reloaded MCP configuration. {len(session._mcp_sources)} enabled servers."


async def reconnect_mcp_server(session, name: str) -> str:
    """Reconnect one enabled server using its configuration in this session."""
    await _check_mcp_update(session)
    if not any(source.server.name == name for source in session._mcp_sources):
        raise ValueError("Choose an enabled server from /mcp.")
    configs = [source.server for source in session._mcp_sources]
    await _replace_mcp_sources(session, configs, reconnect=name)
    source = next(source for source in session._mcp_sources if source.server.name == name)
    return f"Reconnected MCP server {name}. {source.health()['tools']} tools."


async def _check_mcp_update(session):
    if session.active_engine != "lite" or session._tool_dispatcher is None:
        raise ValueError("MCP updates require a running Lite dispatcher.")
    if await session._pending_recorded_turn():
        raise ValueError("Settle the pending recorded turn before updating MCP servers.")


async def _replace_mcp_sources(session, configs, *, snapshot=None, reconnect=None):
    previous = {source.server.name: source for source in session._mcp_sources}
    sources = []
    staged = []
    for config in configs:
        if not config.enabled:
            continue
        current = previous.get(config.name)
        if current is not None and current.server == config and config.name != reconnect:
            sources.append(current)
        else:
            source = MCPToolSource(config)
            sources.append(source)
            staged.append(source)
    retired = [source for source in previous.values() if source not in sources]
    changed = sources != session._mcp_sources

    published = False
    try:
        definitions = await asyncio.gather(*(asyncio.to_thread(source.get_tool_definitions) for source in staged))
        await _check_mcp_update(session)
        for source in staged:
            if not source.catalog_ready:
                action = "reconnect" if reconnect else "reload"
                reason = (source.health()["reason"] or "catalog unavailable").replace("_", " ")
                raise ValueError(f"MCP {action} could not discover {source.server.name!r} ({reason}).")

        if changed:
            if session._rune_catalog is not None:
                session._rune_catalog.replace_mcp_sources(
                    {source.name for source in retired},
                    [(source.name, tools) for source, tools in zip(staged, definitions, strict=True)],
                )
            session._tool_dispatcher.replace_mcp_sources(sources)
            session._mcp_sources = sources
        if snapshot is not None:
            session._config = snapshot.values
            session._config_snapshot = snapshot
            session._mcp_server_configs = configs
        published = True
    finally:
        closing = retired if published else staged
        if closing:
            cleanup = asyncio.gather(*(source.close() for source in closing), return_exceptions=True)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await asyncio.shield(cleanup)
                raise
    return changed
