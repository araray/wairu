"""Operator-selected Grimoire roles for read-only review workers."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from dataclasses import asdict, replace

from wairu.sessions.journal import contract_digest

REVIEW = "wairu.swarm.review.v1"
SCOPED_REVIEW = "wairu.swarm.review.v2"
REVIEW_OUTPUTS = (REVIEW, SCOPED_REVIEW)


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
        descriptor.output in REVIEW_OUTPUTS
        and set(descriptor.effects) <= {"read_fs"}
        and descriptor.output_contract_sha256 is None
        and descriptor.rune_export_sha256 is None
        and (descriptor.output == REVIEW or bool(descriptor.required_runes or descriptor.suggested_runes))
    )


def worker_catalog(runtime):
    book = _book(runtime)
    return sorted(
        (asdict(d) for output in REVIEW_OUTPUTS for d in book.list_roles(output=output) if _compatible(d)),
        key=lambda row: row["id"],
    )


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


def worker_info(runtime, selector=None, *, scoped=None):
    from wairu.subagents import subagent_system_prompt

    rows = (
        [role_packet(bind_worker(runtime, selector), subagent_system_prompt())]
        if selector
        else worker_catalog(runtime)
    )
    if scoped is not None:
        available = _reader_runes(scoped)
        for row in rows:
            missing = sorted(set(row["required_runes"]) - available)
            readers = _role_readers(row, scoped)
            row.update(available=bool(readers) and not missing, missing_runes=missing)
            if row["output"] == SCOPED_REVIEW:
                row["reader_tools"] = [td.name for td, _ in readers]
    return rows[0] if selector else rows


def check_readers(packet, scoped, ordinal):
    if not scoped:
        raise ValueError(f"Member {ordinal} has no permitted workspace readers")
    missing = sorted(set(packet["required_runes"]) - _reader_runes(scoped))
    if missing:
        raise ValueError(f"Member {ordinal} requires ungranted reader runes: {', '.join(missing)}")


def _reader_runes(scoped):
    return {td.rune_id for td, _ in scoped if getattr(td, "rune_id", None)}


def _role_readers(packet, scoped):
    if packet["output"] != SCOPED_REVIEW:
        return scoped
    runes = set(packet["required_runes"]) | set(packet["suggested_runes"])
    return [(td, source) for td, source in scoped if getattr(td, "rune_id", None) in runes]


def bind_role_readers(packet, scoped, ordinal):
    """Pin each restrictive role's effective tools, or verify its archived selection."""
    check_readers(packet, scoped, ordinal)
    if packet["output"] != SCOPED_REVIEW:
        return packet
    names = [td.name for td, _ in _role_readers(packet, scoped)]
    if not names:
        raise ValueError(f"Member {ordinal} has none of the scoped role's permitted readers")
    if packet.get("reader_tools", names) != names:
        raise ValueError(f"Member {ordinal} reader tools differ from its archived role")
    return {**packet, "reader_tools": names}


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
    from wairu.sessions.swarm_routes import SWARM_POOL_VERSION, SWARM_SCOPED_ROLES_VERSION

    fields = {"member_roles", "role_bindings", "default_system", "reader_catalog"}
    version = opened.get("version")
    if version == SWARM_POOL_VERSION and not fields.intersection(opened):
        return []
    if version not in (4, SWARM_POOL_VERSION, SWARM_SCOPED_ROLES_VERSION):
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
    scoped_roles = False
    for key, packet in bindings.items():
        if (
            not isinstance(packet, dict)
            or key != contract_digest(packet)
            or not isinstance(packet.get("system"), str)
            or hashlib.sha256(packet["system"].encode()).hexdigest() != packet.get("system_sha256")
        ):
            raise ValueError("Damaged archived worker role")
        if packet.get("output") == SCOPED_REVIEW:
            scoped_roles = True
            names = packet.get("reader_tools")
            catalog = opened["reader_catalog"]
            if (
                not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != len(names)
                or names != [row.get("name") for row in catalog if isinstance(row, dict) and row.get("name") in names]
            ):
                raise ValueError("Invalid archived worker reader tools")
        elif "reader_tools" in packet:
            raise ValueError("Archived reader tools require a scoped worker role")
    if scoped_roles != (version == SWARM_SCOPED_ROLES_VERSION):
        raise ValueError("Scoped worker roles require receipt version 6")
    return [bindings.get(key) for key in keys]
