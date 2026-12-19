"""Resolve Wairu's TOML layers with Confy while keeping host-specific precedence."""

from __future__ import annotations

import json
import logging
import re
import tomllib
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from confy.loader import deep_merge
from confy.provenance import ProvenanceStore

if TYPE_CHECKING:
    from wairu.config.workspace import RejectedPreference

ConfigScope = Literal["cli", "runtime", "mcp"]
CONFIG_SCOPES = ("cli", "runtime", "mcp")
REDACTED = "<redacted>"
_MISSING = object()
_SECRET_FIELDS = {
    "args", "arguments", "auth", "authorization", "cmd", "command", "cookie", "cookies",
    "connectionstring", "dsn", "env", "environment", "headers", "hooks", "key",
    "oauth", "privatekey", "proxyauthorization", "refresh", "secret", "secrets",
}
_SECRET_SUFFIXES = ("apikey", "accesskey", "secretkey", "privatekey", "token", "password", "passphrase", "secret", "credentials")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigLayer:
    source: str
    path: Path
    state: str
    bundled_sha256: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EffectiveConfig:
    values: dict[str, Any] = field(repr=False)
    layers: tuple[ConfigLayer, ...]
    provenance: ProvenanceStore | None = field(default=None, repr=False)
    workspace_rejections: tuple[RejectedPreference, ...] = field(default=(), repr=False)
    mcp: dict[str, Any] | None = field(default=None, repr=False)

    def lookup(self, keys: tuple[str, ...]) -> tuple[bool, Any]:
        value: Any = self.values
        for key in keys:
            value = value.get(key, _MISSING) if isinstance(value, dict) else _MISSING
            if value is _MISSING:
                return False, None
        return True, value

    def history(self, keys: tuple[str, ...]):
        if self.provenance is None:
            return []
        return self.provenance.get_history(json.dumps(keys))


class ExplicitProfileError(ValueError):
    """An explicitly selected profile is unavailable for live execution."""

    def __init__(self, detail: str, reason: str):
        super().__init__(detail)
        self.reason = reason


def read_toml(path: Path) -> dict[str, Any]:
    """Read TOML from an explicitly chosen path, independent of file extension."""
    with path.open("rb") as stream:
        return tomllib.load(stream)


def toml_error_location(error: tomllib.TOMLDecodeError) -> str:
    location = re.search(r"\(at (?:line \d+, column \d+|end of document)\)$", str(error))
    return f" {location[0]}" if location else ""


def require_explicit_profile(path: Path | str | None, *, label: str = "profile") -> None:
    """Refuse an unreadable selected TOML layer before opening live work."""
    if path is None:
        return
    try:
        read_toml(Path(path))
    except FileNotFoundError:
        raise ExplicitProfileError(f"The selected {label} was not found. Check --config.", "missing") from None
    except tomllib.TOMLDecodeError as error:
        location = toml_error_location(error)
        raise ExplicitProfileError(
            f"Could not load the selected {label} as TOML{location}. Check --config.", "invalid_toml",
        ) from None
    except (OSError, UnicodeError):
        raise ExplicitProfileError(f"Could not read the selected {label}. Check --config.", "unreadable") from None


def _layers(path: Path | None, scope: ConfigScope) -> list[tuple[str, Path]]:
    from wairu.config import get_default_config_path, get_user_config_path

    layers = [("default", get_default_config_path())]
    if path is None or scope == "cli":
        layers.append(("user", get_user_config_path()))
    if path is not None:
        layers.append(("cli", Path(path)))
    return layers


def _mcp_section(config: dict[str, Any]) -> dict[str, Any]:
    wairu = config.get("wairu")
    mcp = wairu.get("mcp") if isinstance(wairu, dict) else None
    return mcp if isinstance(mcp, dict) else {}


def _merge_mcp(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Preserve the client host's replacement of an entire named server entry."""
    servers = dict(base.get("servers", {}))
    servers.update(update.get("servers", {}))
    merged = {**base, **update}
    if servers:
        merged["servers"] = servers
    return merged


def _record_layer(
    store: ProvenanceStore, source: str, data: dict[str, Any], prefix: tuple[str, ...] = (),
) -> None:
    for key, value in data.items():
        keys = (*prefix, key)
        projected = display_value(value, keys)
        store.record(json.dumps(keys), projected, source)
        if isinstance(value, dict):
            _record_layer(store, source, value, keys)


def resolve_config(
    path: Path | None = None, *, scope: ConfigScope = "cli", track_provenance: bool = False,
    workspace: Path | None = None, include_mcp: bool = False,
) -> EffectiveConfig:
    """Read only the selected TOML files and report their accepted or skipped layers."""
    if scope not in CONFIG_SCOPES:
        raise ValueError(f"Unknown configuration scope {scope!r}")
    values: dict[str, Any] = {}
    layers = []
    contributions = []
    mcp: dict[str, Any] | None = {} if include_mcp else None
    for source, filename in _layers(path, scope):
        content = None
        try:
            if source == "default":
                content = filename.read_bytes()
                incoming = tomllib.loads(content.decode("utf-8"))
            else:
                incoming = read_toml(filename)
            if scope == "mcp":
                incoming = _mcp_section(incoming)
                values = _merge_mcp(values, incoming)
            else:
                if mcp is not None:
                    wairu = incoming.get("wairu", {})
                    section = wairu.get("mcp", {}) if isinstance(wairu, dict) else {}
                    if not isinstance(section, dict) or not isinstance(section.get("servers", {}), dict):
                        raise ValueError("Invalid MCP settings table")
                    mcp = _merge_mcp(mcp, section)
                values = deep_merge(values, incoming)
        except FileNotFoundError:
            state = "missing"
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Skipped %s configuration layer (%s)", source, type(exc).__name__)
            state = "unreadable"
        else:
            state = "loaded"
            contributions.append((source, incoming))
        layers.append(ConfigLayer(source, filename, state, sha256(content).hexdigest()
                                  if content is not None and state == "loaded" else None))
    workspace_rejections = ()
    wairu = values.get("wairu")
    project = wairu.get("project") if isinstance(wairu, dict) else None
    if scope != "mcp" and isinstance(project, dict) and project.get("workspace_settings") is True:
        from wairu.config.workspace import read_workspace_preferences

        local = read_workspace_preferences(workspace if workspace is not None else Path.cwd())
        layers.insert(1, ConfigLayer("workspace", local.path, local.state))
        workspace_rejections = local.rejected
        if local.values:
            insert_at = 1 if contributions and contributions[0][0] == "default" else 0
            contributions.insert(insert_at, ("workspace", local.values))
            values = {}
            for _, incoming in contributions:
                values = deep_merge(values, incoming)
    provenance = ProvenanceStore() if track_provenance else None
    if provenance is not None:
        for source, incoming in contributions:
            layer = {"wairu": {"mcp": incoming}} if scope == "mcp" else incoming
            _record_layer(provenance, source, layer)
    if scope == "mcp":
        values = {"wairu": {"mcp": values}}
    return EffectiveConfig(values, tuple(layers), provenance, workspace_rejections, mcp)


def parse_key(key: str) -> tuple[str, ...]:
    """Accept a single dotted TOML key, including quoted literal components."""
    if "\n" in key or "\r" in key:
        raise ValueError("Expected a dotted configuration key")
    try:
        value: Any = tomllib.loads(f"{key} = 0")
    except ValueError:
        raise ValueError("Expected a dotted configuration key") from None
    parts = []
    while isinstance(value, dict) and len(value) == 1:
        part, value = next(iter(value.items()))
        parts.append(part)
    if not parts or value != 0:
        raise ValueError("Expected a dotted configuration key")
    return tuple(parts)


def is_sensitive_key(keys: tuple[str, ...]) -> bool:
    names = (re.sub(r"[^a-z0-9]", "", token.casefold()) for token in keys)
    return any(
        name in _SECRET_FIELDS or name.endswith(_SECRET_SUFFIXES)
        for name in names
    )


def display_value(value: Any, keys: tuple[str, ...]) -> Any:
    """Project a safe value for operator diagnostics, including nested arrays."""
    if is_sensitive_key(keys):
        return REDACTED
    if isinstance(value, dict):
        return {key: display_value(child, (*keys, key)) for key, child in value.items()}
    if isinstance(value, list):
        return [display_value(child, keys) for child in value]
    if isinstance(value, str) and "://" in value:
        try:
            url = urlsplit(value)
            host, port = url.hostname, url.port
            if (not url.scheme or not host or url.username is not None or url.password is not None
                    or url.query or url.fragment or any(char.isspace() or not char.isprintable() for char in host)):
                return REDACTED
        except ValueError:
            return REDACTED
        authority = f"[{host}]" if ":" in host else host
        return f"{url.scheme}://{authority}" + (f":{port}" if port is not None else "")
    return value
