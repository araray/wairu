"""Read the session's loaded settings and compare them with the selected TOML files."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

from wairu.config.resolver import (
    EffectiveConfig,
    display_value,
    is_sensitive_key,
    parse_key,
    resolve_config,
)
from wairu.repl.route_picker import current_route

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
_DISPLAY_LIMIT = 4_096


def _key_name(keys):
    return ".".join(part if _BARE_KEY.fullmatch(part) else json.dumps(part, ensure_ascii=False) for part in keys)


def _value_text(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= _DISPLAY_LIMIT else text[:_DISPLAY_LIMIT] + " … (display limit)"


def _setting_paths(values, prefix=()):
    for key, value in sorted(values.items()):
        path = (*prefix, key)
        if isinstance(value, dict) and value and not is_sensitive_key(path):
            yield from _setting_paths(value, path)
        else:
            yield path


def _public_path(keys):
    """Treat a sensitive table as one opaque setting."""
    for stop in range(1, len(keys)):
        if is_sensitive_key(keys[:stop]):
            return keys[:stop]
    return keys


@dataclass(frozen=True)
class SettingsInspection:
    files: EffectiveConfig
    title: str
    route: str
    route_details: tuple[str, ...]

    def entries(self):
        for path in _setting_paths(self.files.values):
            history = self.files.history(path)
            key = _key_name(path)
            yield key, f"{key} · {history[-1].source}" if history else key

    def sections(self):
        return ", ".join(_key_name((key,)) for key in sorted(self.files.values))

    def overview(self):
        lines = [f"Session route  {self.route}", *self.route_details, "", "File layers (lowest to highest priority)"]
        for layer in self.files.layers:
            lines.append(f"{layer.source} · {layer.state} · {_value_text(str(layer.path))}")
        if self.files.workspace_rejections:
            lines.extend(["", "Rejected workspace settings"])
            rejected = dict.fromkeys((_public_path(item.keys), item.reason) for item in self.files.workspace_rejections)
            lines.extend(f"{_key_name(path)} · {reason}" for path, reason in list(rejected)[:12])
            if len(rejected) > 12:
                lines.append(f"… {len(rejected) - 12} more rejected paths")
        return "\n".join(lines)

    def detail(self, key):
        keys = _public_path(parse_key(key))
        present, raw = self.files.lookup(keys)
        if not present:
            raise ValueError("No setting at that dotted key. Use /settings to browse sections.")
        lines = [f"{_key_name(keys)} = {_value_text(display_value(raw, keys))}"]
        history = self.files.history(keys)
        if history:
            lines.extend(["", "File contributions (lowest to highest priority)"])
            lines.extend(f"{entry.source} = {_value_text(entry.value)}" for entry in history)
        if keys[:2] == ("wairu", "mcp"):
            lines.extend(["", "Use /mcp to inspect the session's live MCP servers."])
        return "\n".join(lines)


async def inspect_settings(session, args):
    first = args.split(maxsplit=1)
    disk = bool(first and first[0] == "--disk")
    key = (first[1] if len(first) == 2 else "") if disk else args.strip()
    if len(key) > 1_024 or key.startswith("--"):
        raise ValueError("Use /settings [--disk] [DOTTED_KEY].")
    if disk:
        snapshot = await asyncio.to_thread(resolve_config, session.config_path, scope="runtime", track_provenance=True)
    else:
        snapshot = session._config_snapshot
    if snapshot is None:
        raise ValueError("The session has no loaded file settings.")
    title = "File settings on disk" if disk else "Loaded file settings"
    route = str(current_route(session))
    route = "".join(char if char.isprintable() else " " for char in route)
    sources = session.route_sources
    if session.recorded_pool_name:
        details = [f"Pool source  {sources.get('pool', 'session launch')}"]
    else:
        details = [f"{label} source  {sources.get(field, fallback)}" for label, field, fallback in (
            ("Provider", "provider", "session default"),
            ("Model", "model", "session default"),
            ("Effort", "effort", "adapter default"),
        )]
        if session._router is not None and session._router.enabled:
            details.append("Automatic tier routing is enabled")
    if session._llmcore is None:
        details.append("Language model client unavailable")
    return SettingsInspection(snapshot, title, route, tuple(details)), key
