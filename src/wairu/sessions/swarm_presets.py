"""Named read-only worker profiles from effective configuration."""

from __future__ import annotations

import re

from wairu.sessions.coordination_roles import PINNED_ROLE_REFERENCE, pinned_role_selector, recorded_role_selector
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_roles import WORKTREE_ROLE, bind_worker
from wairu.sessions.swarm_routes import canonical_worker_route, pinned_route, pool_grant, read_member_route, split_worker_route

_NAME = re.compile(r"[\w.-]{1,64}")
_DIGEST = re.compile(r"[a-f0-9]{64}")
_SCHEMA = "wairu.swarm.preset.v1"


def _name(value):
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _route(value):
    if not pool_grant(value):
        split_worker_route(value)


def resolve_swarm_preset(section, runtime, selector):
    name, separator, pin = selector.partition("@")
    if not _name(name) or (separator and not _DIGEST.fullmatch(pin)):
        raise ValueError("Choose a swarm preset by NAME or NAME@SHA256")
    entries = _entries(section)
    if name not in entries:
        raise ValueError(f"Unknown swarm preset {name!r}")
    entry = entries[name]
    if not isinstance(entry, dict) or entry.keys() - {"workers", "default"}:
        raise ValueError(f"Invalid fields in swarm preset {name!r}")
    configured = entry.get("workers")
    if not isinstance(configured, dict) or not 1 <= len(configured) <= 128:
        raise ValueError("A swarm preset needs one to 128 named worker profiles")
    workers = []
    for worker, options in configured.items():
        if not _name(worker) or not isinstance(options, dict) or options.keys() - {"route", "role", "memory"}:
            raise ValueError(f"Invalid worker profile {worker!r}")
        route, role = canonical_worker_route(options.get("route")), options.get("role")
        if role is not None:
            bound = bind_worker(runtime, role)
            if bound.descriptor.output == WORKTREE_ROLE:
                raise ValueError("Swarm presets use read-only roles. Assign a coding role with an explicit worktree.")
            role = pinned_role_selector(bound)
        profile = {"name": worker, "route": route, "role": role}
        if "memory" in options:
            from wairu.sessions.swarm_memory import worker_memory_policy

            profile["memory"] = worker_memory_policy(options["memory"], role)
        workers.append(profile)
    default = entry.get("default", workers[0]["name"])
    if not _name(default) or default not in configured:
        raise ValueError("The default swarm worker must name a configured profile")
    contract = {"schema": _SCHEMA, "name": name, "default": default, "workers": workers}
    digest = contract_digest(contract)
    if separator and digest != pin:
        raise ValueError("Swarm preset changed since inspection. Inspect the current preset.")
    return {**contract, "sha256": digest}


def _entries(section):
    presets = section.get("presets", {}) if isinstance(section, dict) else None
    if not isinstance(presets, dict):
        raise ValueError("Swarm presets must form a named TOML table")
    return presets


def swarm_preset_names(section):
    return sorted(name for name in _entries(section) if _name(name))


def swarm_preset_rows(section, runtime, selector=None):
    names = [selector] if selector is not None else sorted(_entries(section))
    return [resolve_swarm_preset(section, runtime, name) for name in names]


def browse_swarm_presets(section, runtime):
    """Inspect each profile separately so an invalid entry does not hide its peers."""
    options = []
    for name in sorted(_entries(section)):
        try:
            preset = resolve_swarm_preset(section, runtime, name)
        except ValueError as exc:
            options.append((name, None, str(exc)))
        else:
            options.append((name, preset, ""))
    return options


def worker_profiles(preset):
    """Read a compiled preset, checking its normalized contents and digest."""
    if (not isinstance(preset, dict) or preset.keys() != {"schema", "name", "default", "workers", "sha256"}
            or preset["schema"] != _SCHEMA or not _name(preset["name"]) or not _name(preset["default"])
            or not isinstance(preset["workers"], list) or not 1 <= len(preset["workers"]) <= 128):
        raise ValueError("Invalid recorded swarm preset")
    profiles = {}
    for profile in preset["workers"]:
        if (not isinstance(profile, dict) or profile.keys() - {"name", "route", "role", "memory"}
                or not {"name", "route", "role"} <= profile.keys()
                or not _name(profile["name"]) or profile["name"] in profiles
                or (profile["role"] is not None and (not isinstance(profile["role"], str)
                                                     or not PINNED_ROLE_REFERENCE.fullmatch(profile["role"])))):
            raise ValueError("Invalid recorded swarm worker profile")
        _route(profile["route"])
        if "memory" in profile:
            from wairu.sessions.swarm_memory import worker_memory_policy

            if worker_memory_policy(profile["memory"], profile["role"]) != profile["memory"]:
                raise ValueError("Recorded worker memory differs from the preset")
        profiles[profile["name"]] = profile
    if (preset["default"] not in profiles or
            preset["sha256"] != contract_digest({key: value for key, value in preset.items() if key != "sha256"})):
        raise ValueError("Recorded swarm preset differs from its digest")
    return profiles


def preset_grants(profiles):
    return (list(dict.fromkeys(p["route"] for p in profiles.values())),
            list(dict.fromkeys(p["role"] for p in profiles.values() if p["role"] is not None)))


def select_preset_workers(preset, profiles, count, arguments):
    """Resolve the same named positions for launch and receipt verification."""
    if {"model", "member_models", "role", "member_roles", "member_worktrees"} & arguments.keys():
        raise ValueError("Select named workers with the active swarm preset")
    chosen = {"worker", "member_workers"} & arguments.keys()
    if chosen and (not count or len(chosen) > 1):
        raise ValueError("Choose either worker or member_workers for fresh items only")
    names = arguments.get("member_workers", [arguments.get("worker", preset["default"])] * count)
    if (not isinstance(names, list) or len(names) != count
            or any(not isinstance(name, str) or name not in profiles for name in names)):
        raise ValueError("Choose one admitted worker profile per fresh item")
    return names


def preset_route_bindings(profiles, records):
    grants, _ = preset_grants(profiles)
    if not isinstance(records, list) or len(records) != len(grants):
        raise ValueError("A swarm preset requires every configured route binding")
    routes = [read_member_route(record) for record in records]
    if not all(pinned_route(route) for route in routes) or [route.grant for route in routes] != grants:
        raise ValueError("The saved route bindings differ from the swarm preset")
    return dict(zip(grants, routes, strict=True))


def manifest_worker_profiles(opened, routes, packets, continued):
    if "worker_preset" not in opened:
        if {"member_profiles", "worker_preset_routes"} & opened.keys():
            raise ValueError("Worker profiles have no admitted swarm preset")
        return []
    profiles = worker_profiles(opened["worker_preset"])
    bindings = preset_route_bindings(profiles, opened.get("worker_preset_routes"))
    names = opened.get("member_profiles")
    if (not isinstance(names, list) or len(names) != len(opened["items"]) or len(names) != len(routes)
            or any(name is not None for name in names[:continued])):
        raise ValueError("Invalid admitted worker profile positions")
    for index, name in enumerate(names[continued:], continued):
        profile = profiles.get(name) if isinstance(name, str) else None
        packet = packets[index] if packets else None
        role = recorded_role_selector(packet) if packet else None
        if not profile or bindings[profile["route"]] != routes[index] or profile["role"] != role:
            raise ValueError("Worker role or route differs from its admitted profile")
    return names
