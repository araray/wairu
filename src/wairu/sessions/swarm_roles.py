"""Operator-selected Grimoire roles for read-only review workers."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from dataclasses import asdict, replace

from wairu.sessions.journal import contract_digest

REVIEW = "wairu.swarm.review.v1"


def _book(runtime):
    if runtime is None:
        from wairu.integrations.grimoire_runtime import bundled_runtime

        runtime = bundled_runtime()
    book = runtime.grimoire
    if not callable(getattr(book, "bind_role", None)):
        raise ValueError("Worker roles require Grimoire with versioned role bindings")
    return book


def _compatible(descriptor):
    return (
        descriptor.output == REVIEW
        and set(descriptor.effects) <= {"read_fs"}
        and descriptor.output_contract_sha256 is None
        and descriptor.rune_export_sha256 is None
    )


def worker_catalog(runtime):
    return [asdict(d) for d in _book(runtime).list_roles(output=REVIEW) if _compatible(d)]


def bind_worker(runtime, selector):
    from grimoire.exceptions import GrimoireError

    if not isinstance(selector, str) or not re.fullmatch(
        r"[\w.-]+(?:/[\w.-]+)+(?:@[0-9a-f]{64})?", selector
    ):
        raise ValueError("Choose a qualified worker role ID, optionally followed by @SHA256")
    role_id, _, digest = selector.partition("@")
    try:
        bound = _book(runtime).bind_role(role_id, expected_sha256=digest or None)
    except (GrimoireError, ValueError) as exc:
        raise ValueError(f"Cannot bind worker role {role_id!r}: {exc}") from exc
    if not _compatible(bound.descriptor):
        raise ValueError(f"{role_id} must use the host review protocol and read-only effects")
    return bound


def _missing_runes(packet, scoped):
    available = {td.rune_id for td, _ in scoped if getattr(td, "rune_id", None)}
    return sorted(set(packet["required_runes"]) - available)


def worker_info(runtime, selector=None, *, scoped=None):
    from wairu.subagents import subagent_system_prompt

    rows = (
        [role_packet(bind_worker(runtime, selector), subagent_system_prompt())]
        if selector
        else worker_catalog(runtime)
    )
    if scoped is not None:
        for row in rows:
            missing = _missing_runes(row, scoped)
            row.update(available=bool(scoped) and not missing, missing_runes=missing)
    return rows[0] if selector else rows


def check_readers(packet, scoped, ordinal):
    if not scoped:
        raise ValueError(f"Member {ordinal} has no permitted workspace readers")
    missing = _missing_runes(packet, scoped)
    if missing:
        raise ValueError(f"Member {ordinal} requires ungranted reader runes: {', '.join(missing)}")


def role_packet(bound, base):
    system = base + "\n\n" + bound.instructions
    return {
        **asdict(bound.descriptor),
        "sha256": bound.sha256,
        "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "system": system,
    }


def public_role(packet):
    return {key: value for key, value in packet.items() if key != "system"}


def freeze_readers(scoped):
    # Retain the authorized bound handlers, isolating the provider schema from
    # a later registration or in-place change on the parent's definitions.
    return [(replace(td, parameters=deepcopy(td.parameters)), source) for td, source in scoped]


def reader_catalog(scoped):
    from wairu.sessions.tool_dispatch import convert_tools_to_llmcore

    return [
        tool.model_dump(mode="json") for tool in convert_tools_to_llmcore([td for td, _ in scoped])
    ]


def freeze_roles(packets, base, scoped):
    """Store each distinct role once, even if every member chose the same specialist."""
    bindings = {}
    members = []
    for packet in packets:
        key = contract_digest(packet) if packet else None
        if packet:
            bindings[key] = packet
        members.append(key)
    return {
        "member_roles": members,
        "role_bindings": bindings,
        "default_system": base,
        "reader_catalog": reader_catalog(scoped),
    }


def manifest_roles(opened):
    from wairu.sessions.swarm_routes import SWARM_POOL_VERSION

    fields = {"member_roles", "role_bindings", "default_system", "reader_catalog"}
    version = opened.get("version")
    if version == SWARM_POOL_VERSION and not fields.intersection(opened):
        return []
    if version not in (4, SWARM_POOL_VERSION):
        if fields.intersection(opened):
            raise ValueError("Worker roles require receipt version 4")
        return []
    keys = opened.get("member_roles")
    bindings = opened.get("role_bindings")
    if (
        not isinstance(keys, list)
        or len(keys) != len(opened["items"])
        or not isinstance(bindings, dict)
        or not bindings
        or not isinstance(opened.get("reader_catalog"), list)
        or not opened["reader_catalog"]
        or not isinstance(opened.get("default_system"), str)
        or not opened["default_system"].strip()
        or any(key is not None and not isinstance(key, str) for key in keys)
        or {key for key in keys if key is not None} != set(bindings)
    ):
        raise ValueError("Invalid worker role manifest")
    for key, packet in bindings.items():
        if (
            not isinstance(packet, dict)
            or key != contract_digest(packet)
            or not isinstance(packet.get("system"), str)
            or hashlib.sha256(packet["system"].encode()).hexdigest() != packet.get("system_sha256")
        ):
            raise ValueError("Damaged archived worker role")
    return [bindings.get(key) for key in keys]
