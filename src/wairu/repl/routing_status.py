"""Operator access to the current llmcore routing manager."""

from __future__ import annotations

import math
from collections.abc import Mapping

from wairu.credentials import provider_instance_name
from wairu.repl.model_catalog import MODEL_ID

_USAGE = "Use /status routes [pool:NAME|lane:NAME|INSTANCE:MODEL]."


def _routing(session, *, draft_client=None):
    client = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    routing = getattr(client, "routing", None)
    if all(callable(getattr(routing, name, None)) for name in ("health", "pools", "lanes")):
        return routing
    return None


def _safe_key(value: str) -> bool:
    instance, colon, model = value.partition(":")
    return bool(provider_instance_name(instance) and (
        not colon or (1 <= len(model) <= 240 and model.isprintable() and "://" not in model and MODEL_ID.fullmatch(model))
    ))


def _target(spec):
    from llmcore.routing import Target

    from wairu.repl.route_picker import EFFORTS

    try:
        target = Target.parse(spec)
    except (ValueError, TypeError, AttributeError):
        return None
    if not _safe_key(target.key):
        return None
    effort = target.params.get("effort")
    label = f"{target.key} (effort {effort})" if effort in EFFORTS else target.key
    return target.key, label


def _health_view(routing):
    return {key: record for key, record in routing.health().items()
            if isinstance(key, str) and _safe_key(key) and isinstance(record, Mapping)}


def _inventory(routing):
    pools = {
        name: [target for spec in specs if (target := _target(spec)) is not None]
        for name, specs in routing.pools().items() if provider_instance_name(name)
    }
    lanes = {}
    for name, spec in routing.lanes().items():
        if not provider_instance_name(name):
            continue
        if spec.startswith("pool:") and provider_instance_name(spec[5:]):
            lanes[name] = (None, spec)
        elif target := _target(spec):
            lanes[name] = target
    return pools, lanes


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _format_health(record) -> str:
    if record is None:
        return "No health observations in this client"
    cooldown = record.get("cooldown_remaining")
    if record.get("unusable") is True:
        state = "Disabled for this client"
    elif _number(cooldown) and cooldown > 0:
        state = f"Cooldown · {math.ceil(cooldown):,}s remaining"
    elif record.get("available") is True:
        state = "Eligible"
    else:
        state = "Unavailable"
    parts = [state]
    for key, label in (
        ("successes", "succeeded"), ("failures", "failed"), ("consecutive_failures", "consecutive failures"),
        ("in_flight", "in flight"),
    ):
        if type(count := record.get(key)) is int and count >= 0 and (count or key in {"successes", "failures"}):
            parts.append(f"{count:,} {label}")
    latency = record.get("ewma_latency_seconds")
    if _number(latency):
        parts.append(f"{latency:.2f}s smoothed latency")
    return " · ".join(parts)


def route_health_warning(session, key: str, *, draft_client=None) -> str | None:
    routing = _routing(session, draft_client=draft_client)
    if routing is None or not _safe_key(key):
        return None
    record = routing.health().get(key)
    if not isinstance(record, Mapping):
        return None
    cooldown = record.get("cooldown_remaining")
    if record.get("unusable") is True or (_number(cooldown) and cooldown > 0):
        return f"llmcore router · {_format_health(record)}"
    return None


def route_status_rows(session, terms: list[str]) -> list[tuple[str, str]]:
    if len(terms) > 1:
        raise ValueError(_USAGE)
    routing = _routing(session)
    if routing is None:
        return [("llmcore routes", "Routing state is unavailable. Check /status providers.")]
    pools, lanes = _inventory(routing)
    health = _health_view(routing)
    known = set(health)
    known.update(key for targets in pools.values() for key, _ in targets)
    known.update(key for key, _ in lanes.values() if key is not None)
    rows = [("Scope", "Current llmcore client")]
    if terms:
        selection = terms[0]
        if selection.startswith("pool:") and selection[5:] in pools:
            pools = {selection[5:]: pools[selection[5:]]}
            lanes = {}
        elif selection.startswith("lane:") and selection[5:] in lanes:
            lanes = {selection[5:]: lanes[selection[5:]]}
            key, dest = lanes[selection[5:]]
            pools = {dest[5:]: pools[dest[5:]]} if key is None and dest[5:] in pools else {}
        elif selection in known:
            return [*rows, (selection, _format_health(health.get(selection)))]
        else:
            raise ValueError("Unknown route, pool or lane. Use /status routes to see current choices.")
        known = {key for targets in pools.values() for key, _ in targets}
        known.update(key for key, _ in lanes.values() if key is not None)
    elif pool := getattr(session, "recorded_pool_name", None):
        if provider_instance_name(pool):
            rows.append(("Selected coding pool", f"pool:{pool}"))
    rows.extend((f"lane:{name}", label) for name, (_, label) in sorted(lanes.items()))
    rows.extend((f"pool:{name}", ", ".join(label for _, label in targets) or "No displayable targets")
                for name, targets in sorted(pools.items()))
    rows.extend((key, _format_health(health.get(key))) for key in sorted(known))
    if len(rows) == 1:
        rows.append(("Routes", "No configured lanes, pools or request observations"))
    return rows


async def reset_route_health(session, terms: list[str]) -> str:
    if len(terms) != 1 or not _safe_key(terms[0]):
        raise ValueError("Use /model reset-health TARGET from /status routes.")
    routing = _routing(session)
    clear = getattr(routing, "clear_health", None)
    if not callable(clear):
        raise ValueError("This llmcore client does not expose route health reset.")
    key = terms[0]
    record = _health_view(routing).get(key)
    if record is None:
        raise ValueError("No health observations for that exact target in this client.")
    if record.get("in_flight") != 0:
        raise ValueError("Wait for this route's in-flight requests to finish before clearing its health.")
    await clear(key)
    return f"Cleared llmcore health for {key}."


def route_health_completions(session, *, observed_only=False):
    routing = _routing(session)
    if routing is None:
        return []
    targets = {key: "Observed route" for key in _health_view(routing)}
    if not observed_only:
        pools, lanes = _inventory(routing)
        targets.update((f"pool:{name}", "Configured pool") for name in pools)
        targets.update((f"lane:{name}", "Configured lane") for name in lanes)
        for members in pools.values():
            for key, _ in members:
                targets.setdefault(key, "Configured target")
        for key, _ in lanes.values():
            if key is not None:
                targets.setdefault(key, "Configured target")
    return sorted(targets.items())
