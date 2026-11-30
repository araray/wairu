"""Read the session's loaded settings and compare them with the selected TOML files."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from wairu.config.resolver import (
    EffectiveConfig,
    display_value,
    is_sensitive_key,
    parse_key,
    resolve_config,
)
from wairu.repl.route_picker import current_route
from wairu.sessions.session_redaction import redact_known_secrets

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
_DISPLAY_LIMIT = 4_096
_DIFF_LIMIT = 24
_ABSENT = object()
_RUNTIME_PREFIX = "llmcore-runtime"
SETTINGS_OPTIONS = ("--disk", "--diff")


def _key_name(keys):
    return ".".join(part if _BARE_KEY.fullmatch(part) else json.dumps(part, ensure_ascii=False) for part in keys)


def _value_text(value, *, scan_secrets=False):
    text = json.dumps(value, ensure_ascii=False, default=str)
    if scan_secrets:
        text = redact_known_secrets(text)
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
    overview_label = "Active route and file layers"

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


def _project_urls(value):
    if isinstance(value, str) and "://" in value:
        url = urlsplit(value)
        return f"{url.scheme}://{url.netloc}" if url.netloc else "<redacted>"
    if isinstance(value, dict):
        return {key: _project_urls(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_project_urls(child) for child in value]
    return value


def _change_value(value, path):
    if value is _ABSENT:
        return "absent"
    return _value_text(_project_urls(display_value(value, path)), scan_secrets=True)


@dataclass(frozen=True)
class SettingChange:
    path: tuple[str, ...]
    loaded: str
    disk: str
    source: str

    @property
    def label(self):
        return f"{_key_name(self.path)} · {self.source}"

    def detail(self):
        lines = [self.label, f"Loaded = {self.loaded}", f"Now = {self.disk}"]
        if self.loaded == self.disk:
            lines.append("Values differ in details hidden by this view.")
        return "\n".join(lines)


def _changes(loaded, disk, path=(), *, snapshot=None):
    from wairu.repl.config_reload import _same_value

    if _same_value(loaded, disk):
        return
    if not is_sensitive_key(path) and (isinstance(loaded, dict) or isinstance(disk, dict)) and (
        (loaded is _ABSENT or isinstance(loaded, dict)) and (disk is _ABSENT or isinstance(disk, dict))
    ):
        previous = loaded if isinstance(loaded, dict) else {}
        current = disk if isinstance(disk, dict) else {}
        if previous or current:
            for key in sorted(previous.keys() | current.keys()):
                yield from _changes(previous.get(key, _ABSENT), current.get(key, _ABSENT), (*path, key), snapshot=snapshot)
            return
    history = snapshot.history(path) if snapshot is not None else ()
    source = history[-1].source if history else "effective model settings" if snapshot is None else "file settings"
    yield SettingChange(path, _change_value(loaded, path), _change_value(disk, path), source)


@dataclass(frozen=True)
class SettingsDiff:
    route: str
    changes: tuple[SettingChange, ...]
    guidance: tuple[str, ...]
    title = "Settings changes"
    overview_label = "Route and reload preview"

    def entries(self):
        for change in self.changes:
            yield _key_name(change.path), change.label

    def sections(self):
        return ", ".join(dict.fromkeys(_key_name((change.path[0],)) for change in self.changes)) or "none"

    def overview(self):
        lines = [f"Session route  {self.route}", *self.guidance, "", f"Changed settings  {len(self.changes)}"]
        lines.extend(change.label for change in self.changes[:_DIFF_LIMIT])
        if len(self.changes) > _DIFF_LIMIT:
            lines.append(f"… {len(self.changes) - _DIFF_LIMIT} more. Filter by key.")
        return "\n".join(lines)

    def detail(self, key):
        path = _public_path(parse_key(key))
        matches = [change for change in self.changes if change.path[:len(path)] == path]
        if not matches:
            return f"No comparable changes under {_key_name(path)}.\n" + "\n".join(self.guidance)
        text = "\n\n".join(change.detail() for change in matches[:_DIFF_LIMIT])
        if len(matches) > _DIFF_LIMIT:
            text += f"\n\n… {len(matches) - _DIFF_LIMIT} more. Filter by a more specific key."
        return text + "\n\n" + "\n".join(self.guidance)


def _session_store(runtime):
    storage = runtime.get("storage")
    return storage.get("session", {}) if isinstance(storage, dict) else {}


def _read_diff(session, route):
    from llmcore.api import LLMCore

    from wairu.config import llmcore_config_path
    from wairu.plugins.mcp_bridge import load_mcp_server_configs
    from wairu.repl.config_reload import _restart_keys, _validate_layers, require_same_session_store

    loaded = session._config_snapshot
    desired = resolve_config(session.config_path, scope="runtime", track_provenance=True, include_mcp=True)
    try:
        _validate_layers(desired)
    except ValueError as exc:
        return SettingsDiff(route, (), (str(exc), "Fix the profile layer and reopen the preview."))
    file_changes = tuple(_changes(loaded.values, desired.values, snapshot=desired))
    restart = _restart_keys(loaded.values, desired.values)
    guidance = []
    valid_mcp = True
    try:
        servers = load_mcp_server_configs(desired.mcp, strict=True)
    except ValueError:
        valid_mcp = False
        guidance.append("MCP settings are invalid. Fix the server configuration before applying it.")
    else:
        active_servers = session._mcp_server_configs
        if active_servers is not None and active_servers != servers and not restart:
            guidance.append("Use /config reload between Lite turns to apply the MCP server changes.")

    client = session._llmcore
    runtime_changes = ()
    reload_problem = None
    if client is None:
        guidance.append("Effective llmcore comparison unavailable. This session has no model client.")
    else:
        try:
            current_runtime = client.get_runtime_config()
            next_runtime = LLMCore.load_config(
                llmcore_config_path(session.config_path), load_dotenv_file=False,
            ).as_dict()
        except Exception:
            guidance.append("Could not compare effective llmcore settings without loading providers.")
        else:
            runtime_changes = tuple(_changes(
                {key: value for key, value in current_runtime.items() if key != "wairu"},
                {key: value for key, value in next_runtime.items() if key != "wairu"},
                (_RUNTIME_PREFIX,),
            ))
            if restart or runtime_changes:
                try:
                    require_same_session_store(_session_store(current_runtime), _session_store(next_runtime))
                except ValueError as exc:
                    reload_problem = str(exc)
    if reload_problem:
        guidance.append(reload_problem)
    elif valid_mcp and (restart or runtime_changes):
        guidance.append("Use /reload between turns to apply profile changes to this conversation.")
    elif not guidance:
        guidance.append("File settings changed without a reloadable runtime change." if file_changes
                        else "Loaded settings match the current profile.")
    return SettingsDiff(route, (*file_changes, *runtime_changes), tuple(guidance))


async def inspect_settings(session, args):
    first = args.split(maxsplit=1)
    mode = first[0] if first and first[0] in SETTINGS_OPTIONS else None
    key = (first[1] if len(first) == 2 else "") if mode else args.strip()
    if len(key) > 1_024 or key.startswith("--"):
        raise ValueError("Use /settings [--disk|--diff] [DOTTED_KEY].")
    route = str(current_route(session))
    route = "".join(char if char.isprintable() else " " for char in route)
    if mode == "--diff":
        if session._config_snapshot is None:
            raise ValueError("The session has no loaded file settings.")
        async with session._config_reload_lock:
            return await asyncio.to_thread(_read_diff, session, route), key
    if mode == "--disk":
        snapshot = await asyncio.to_thread(resolve_config, session.config_path, scope="runtime", track_provenance=True)
    else:
        snapshot = session._config_snapshot
    if snapshot is None:
        raise ValueError("The session has no loaded file settings.")
    title = "File settings on disk" if mode else "Loaded file settings"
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
