"""Stage and apply one MCP configuration change in an idle Lite session."""

from __future__ import annotations

import asyncio
from typing import Any

from wairu.config.resolver import resolve_config
from wairu.plugins.mcp_bridge import MCPToolSource, load_mcp_server_configs

_LIVE_PATH = ("wairu", "mcp", "servers")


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
    dispatcher = session._tool_dispatcher
    if session.active_engine != "lite" or dispatcher is None:
        raise ValueError("Configuration reload requires a running Lite dispatcher")
    if await session._pending_recorded_turn():
        raise ValueError("Settle the pending recorded turn before reloading settings")

    snapshot = await asyncio.to_thread(resolve_config, session.config_path, scope="runtime",
                                       track_provenance=True, include_mcp=True)
    for layer in snapshot.layers:
        if layer.state == "loaded" or (layer.state == "missing" and layer.source in {"user", "workspace"}):
            continue
        raise ValueError(f"Configuration reload rejected the {layer.source} layer ({layer.state})")
    changed = _restart_keys(session._config, snapshot.values)
    if changed:
        detail = ", ".join(changed[:5])
        raise ValueError(f"Restart required for {detail}")

    configs = load_mcp_server_configs(snapshot.mcp, strict=True)
    previous = {source.server.name: source for source in session._mcp_sources}
    sources = []
    staged = []
    for config in configs:
        if not config.enabled:
            continue
        current = previous.get(config.name)
        if current is not None and current.server == config:
            sources.append(current)
        else:
            source = MCPToolSource(config)
            sources.append(source)
            staged.append(source)
    retired = [source for source in previous.values() if source not in sources]
    if not staged and not retired and sources == session._mcp_sources:
        session._config = snapshot.values
        session._config_snapshot = snapshot
        session._mcp_server_configs = configs
        return "MCP configuration is current."

    published = False
    try:
        definitions = await asyncio.gather(*(asyncio.to_thread(source.get_tool_definitions) for source in staged))
        if await session._pending_recorded_turn():
            raise ValueError("Settle the pending recorded turn before reloading settings")
        for source in staged:
            if not source.catalog_ready:
                raise ValueError(f"MCP reload could not discover {source.server.name!r}")

        if session._rune_catalog is not None:
            session._rune_catalog.replace_mcp_sources(
                {source.name for source in retired},
                [(source.name, tools) for source, tools in zip(staged, definitions, strict=True)],
            )
        dispatcher.replace_mcp_sources(sources)
        session._mcp_sources = sources
        session._mcp_server_configs = configs
        session._config = snapshot.values
        session._config_snapshot = snapshot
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
    return f"Reloaded MCP configuration. {len(sources)} enabled servers."
