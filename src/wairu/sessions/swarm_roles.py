"""Operator-selected Grimoire roles for review and assigned worktree workers."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import asdict, replace

from wairu.sessions.coordination_roles import (
    PINNED_ROLE_REFERENCE, ROLE_REFERENCE, PersonaPin, PersonaRole, bind_coordination_role, catalog_personas,
    persona_receipt, pinned_role_selector, recorded_role_selector,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_index import INDEX_READER
from wairu.sessions.swarm_source import REVIEW_FILE_READER

REVIEW = "wairu.swarm.review.v1"
SCOPED_REVIEW = "wairu.swarm.review.v2"
WORKTREE_ROLE = "wairu.swarm.worktree.v1"
WORKER_ROLE_OUTPUTS = (REVIEW, SCOPED_REVIEW, WORKTREE_ROLE)


def _book(runtime):
    if runtime is None:
        from wairu.integrations.grimoire_runtime import bundled_runtime

        runtime = bundled_runtime()
    book = runtime.grimoire
    if not callable(getattr(book, "bind_role", None)):
        raise ValueError("Worker roles require Grimoire with versioned role bindings")
    return book


def _compatible(descriptor):
    effects = set(descriptor.effects)
    return (
        descriptor.output in WORKER_ROLE_OUTPUTS
        and effects <= {"read_fs", "write_fs"}
        and ("write_fs" in effects) == (descriptor.output == WORKTREE_ROLE)
        and descriptor.output_contract_sha256 is None
        and descriptor.rune_export_sha256 is None
        and (descriptor.output != SCOPED_REVIEW or bool(descriptor.required_runes or descriptor.suggested_runes))
    )


def worker_catalog(runtime):
    book = _book(runtime)
    roles = {
        descriptor.id: asdict(descriptor) for output in WORKER_ROLE_OUTPUTS
        for descriptor in book.list_roles(output=output) if _compatible(descriptor)
    }
    personas = []
    for revision in catalog_personas(runtime, optional=True):
        for mode in revision.draft.modes:
            if mode.purpose == "swarm_worker" and (role := roles.get(mode.role_id)) and role["output"] == mode.output:
                personas.append({
                    **role, "id": f"persona:{revision.persona_id}@{revision.sha256}",
                    "name": revision.draft.display_name, "persona_revision": revision.revision,
                })
    return sorted([*roles.values(), *personas], key=lambda row: row["id"])


def bind_worker(runtime, selector):
    from grimoire.exceptions import GrimoireError

    if not isinstance(selector, str) or not ROLE_REFERENCE.fullmatch(selector):
        raise ValueError("Choose a qualified worker role or persona:ID, optionally followed by @SHA256")
    role_id = selector.partition("@")[0]
    try:
        bound = bind_coordination_role(runtime, _book(runtime), selector, "swarm_worker")
    except (GrimoireError, ValueError) as exc:
        raise ValueError(f"Cannot bind worker role {role_id!r}: {exc}") from exc
    if not _compatible(bound.descriptor):
        if bound.descriptor.output in (REVIEW, SCOPED_REVIEW):
            raise ValueError(f"{role_id} must use the host review protocol and read-only effects")
        raise ValueError(f"{role_id} must use a supported review or worktree role contract")
    return bound


def archive_worker_roles(runtime, selectors, *, worktrees):
    """Resolve the owner's role selectors before admitting the parent turn."""
    archived = {}
    for selector in selectors:
        bound = bind_worker(runtime, selector)
        if bound.descriptor.output == WORKTREE_ROLE and not worktrees:
            raise ValueError("Grant a managed worktree before enabling a coding role")
        record = asdict(bound)
        for field in ("effects", "required_runes", "suggested_runes"):
            record["descriptor"][field] = list(record["descriptor"][field])
        archived[pinned_role_selector(bound)] = record
    return archived


def read_worker_roles(selectors, archived, *, worktrees):
    """Verify role instructions with Grimoire without reopening the catalog."""
    from grimoire.roles import RoleDescriptor, bind_instructions

    if (not isinstance(archived, dict) or not selectors
            or set(archived) != set(selectors)
            or any(not PINNED_ROLE_REFERENCE.fullmatch(selector) for selector in selectors)
            or len({selector.partition("@")[0] for selector in selectors}) != len(selectors)):
        raise ValueError("Invalid archived Swarm role grants")
    roles = {}
    for selector in selectors:
        record = archived[selector]
        if (not isinstance(record, dict) or set(record) - {"persona"} != {"descriptor", "instructions", "sha256"}
                or not isinstance(record["descriptor"], dict) or not isinstance(record["instructions"], str)):
            raise ValueError("Invalid archived Swarm role binding")
        try:
            descriptor = RoleDescriptor(**record["descriptor"])
            bound = bind_instructions(descriptor, record["instructions"])
            if "persona" in record:
                recorded_role_selector({"persona": record["persona"]})
                bound = PersonaRole(descriptor, bound.instructions, bound.sha256, PersonaPin(**record["persona"]))
            valid = _compatible(descriptor)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid archived Swarm role binding") from exc
        if (not valid or pinned_role_selector(bound) != selector or bound.sha256 != record["sha256"]
                or (descriptor.output == WORKTREE_ROLE and not worktrees)):
            raise ValueError("An archived Swarm role differs from its recorded grant")
        roles[selector] = bound
    return roles


def worker_info(runtime, selector=None, *, scoped=None, writer_tools=()):
    from wairu.subagents import subagent_system_prompt

    rows = (
        [role_packet(bind_worker(runtime, selector), subagent_system_prompt())]
        if selector
        else worker_catalog(runtime)
    )
    if scoped is not None:
        for row in rows:
            permitted = writer_tools if row["output"] == WORKTREE_ROLE else scoped
            readers = _role_readers(row, permitted)
            missing = sorted(set(row["required_runes"]) - _reader_runes(readers))
            row.update(available=bool(readers) and not missing, missing_runes=missing)
            if row["output"] == SCOPED_REVIEW:
                row["reader_tools"] = [td.name for td, _ in readers]
    return rows[0] if selector else rows


def check_role_assignment(output, assignment, ordinal):
    if output == WORKTREE_ROLE and not assignment:
        raise ValueError(f"Member {ordinal} needs a managed worktree for its coding role")
    if output != WORKTREE_ROLE and assignment:
        raise ValueError(f"Member {ordinal} has a worktree. Review roles apply to read-only positions.")


def checked_launch_roles(runtime, arguments):
    """Check roles against the fresh positions before queuing a launch."""
    size = len(arguments.get("items", ()))
    roles = arguments.get("member_roles", [arguments.get("role")] * size)
    worktrees = arguments.get("member_worktrees", [None] * size)
    bindings = {}
    for ordinal, (selector, assignment) in enumerate(zip(roles, worktrees, strict=True), 1):
        if selector is not None:
            if selector not in bindings:
                bindings[selector] = bind_worker(runtime, selector)
            check_role_assignment(bindings[selector].descriptor.output, assignment, ordinal)
    return bindings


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
    readers = [(td, source) for td, source in scoped if getattr(td, "rune_id", None) in runes]
    if not any(td.name == "read_file_lines" for td, _ in readers):
        readers = [(td, source) for td, source in readers if td.name not in {INDEX_READER, REVIEW_FILE_READER}]
    return readers


def bind_role_readers(packet, scoped, ordinal):
    """Pin each restrictive role's effective tools, or verify its archived selection."""
    if packet["output"] != SCOPED_REVIEW:
        check_readers(packet, scoped, ordinal)
        return packet
    readers = _role_readers(packet, scoped)
    names = [td.name for td, _ in readers]
    if not names:
        raise ValueError(f"Member {ordinal} has none of the scoped role's permitted readers")
    check_readers(packet, readers, ordinal)
    if packet.get("reader_tools", names) != names:
        raise ValueError(f"Member {ordinal} reader tools differ from its archived role")
    return {**packet, "reader_tools": names}


def admit_member_role(packet, scoped, ordinal, *, checkout=None, writer_tools=()):
    check_role_assignment(packet["output"], checkout, ordinal)
    if checkout is None:
        return bind_role_readers(packet, scoped, ordinal)
    if packet.get("worktree_assignment") != checkout["assignment"]:
        raise ValueError(f"Member {ordinal} has a different worktree than its coding role")
    check_readers(packet, writer_tools, ordinal)
    return packet


def role_packet(bound, base):
    system = base + "\n\n" + bound.instructions
    return {
        **asdict(bound.descriptor),
        "sha256": bound.sha256,
        "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "system": system,
        **persona_receipt(bound),
    }


def worktree_instructions(base, binding):
    return f"{base}\nYour editable paths are {binding['owned_paths']!r}."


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


def require_parent_worker_roles(scope, opened, arguments):
    archived = scope.get("worker_role_bindings")
    if not archived:
        return
    from wairu.sessions.swarm_worktrees import member_worktrees

    continued = len(opened.get("continuations", ()))
    count = len(opened["items"]) - continued
    if preset := scope.get("worker_preset"):
        from wairu.sessions.swarm_presets import select_preset_workers, worker_profiles

        profiles = worker_profiles(preset)
        names = select_preset_workers(preset, profiles, count, arguments)
        if opened.get("member_profiles") != [None] * continued + names:
            raise ValueError("Swarm worker profiles differ from the recorded parent proposal")
        choices = [profiles[name]["role"] for name in names]
    else:
        if "member_roles" in arguments and "role" in arguments:
            raise ValueError("Choose either role or member_roles for fresh items only")
        choices = arguments.get("member_roles", [arguments.get("role")] * count)
        if not isinstance(choices, list) or len(choices) != count:
            raise ValueError("Swarm roles differ from the recorded parent proposal")
    roles = read_worker_roles(scope["roles"], archived, worktrees=scope.get("worktree_grants"))
    packets = manifest_roles(opened) or [None] * len(opened["items"])
    checkouts = member_worktrees(opened) or [None] * len(packets)
    for ordinal, selector in enumerate(choices, continued):
        actual = packets[ordinal]
        expected = None
        if selector is not None:
            if not isinstance(selector, str) or selector not in roles:
                raise ValueError("Swarm role is outside the recorded parent grant")
            if actual is None:
                raise ValueError("Swarm roles differ from the recorded parent proposal or grant")
            bound = roles[selector]
            checkout = checkouts[ordinal]
            check_role_assignment(bound.descriptor.output, checkout, ordinal + 1)
            base = worktree_instructions(opened["worktree_system"], checkout) if checkout else opened["default_system"]
            expected = role_packet(bound, base)
            if checkout:
                expected["worktree_assignment"] = checkout["assignment"]
            if "reader_tools" in actual:
                expected["reader_tools"] = actual["reader_tools"]
        if contract_digest(actual) != contract_digest(expected):
            raise ValueError("Swarm roles differ from the recorded parent proposal or grant")


def manifest_roles(opened):
    from wairu.sessions.swarm_routes import (
        SWARM_POOL_VERSION,
        SWARM_ROLE_VERSIONS,
        SWARM_SCOPED_ROLES_VERSION,
        SWARM_WRITER_ROLES_VERSION,
        swarm_manifest_version,
    )

    fields = {"member_roles", "role_bindings", "default_system", "reader_catalog"}
    version = swarm_manifest_version(opened)
    if version == SWARM_POOL_VERSION and not fields.intersection(opened):
        return []
    if version not in SWARM_ROLE_VERSIONS:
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
        if "persona" in packet:
            recorded_role_selector(packet)
        if packet.get("output") == SCOPED_REVIEW:
            scoped_roles = True
            names = packet.get("reader_tools")
            catalog = opened["reader_catalog"]
            if (
                not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != len(names)
                or names != [row.get("name") for row in catalog if isinstance(row, dict) and row.get("name") in names]
                or (INDEX_READER in names and ("read_file_lines" not in names or "code_index_grant" not in opened))
                or (REVIEW_FILE_READER in names and ("read_file_lines" not in names or "review_commits" not in opened))
            ):
                raise ValueError("Invalid archived worker reader tools")
        elif "reader_tools" in packet:
            raise ValueError("Archived reader tools require a scoped worker role")
    if (version == SWARM_SCOPED_ROLES_VERSION and not scoped_roles
            or scoped_roles and version not in (SWARM_SCOPED_ROLES_VERSION, SWARM_WRITER_ROLES_VERSION)):
        raise ValueError("Scoped worker roles require receipt version 6")
    packets = [bindings.get(key) for key in keys]
    if any(packet and packet.get("output") == WORKTREE_ROLE for packet in packets) != (version == SWARM_WRITER_ROLES_VERSION):
        raise ValueError("Worktree roles require receipt version 7")
    if version == SWARM_WRITER_ROLES_VERSION:
        from wairu.sessions.swarm_worktrees import member_worktrees

        worktrees = member_worktrees(opened) or [None] * len(keys)
        continued = len(opened.get("continuations", ()))
        for ordinal, (packet, checkout) in enumerate(zip(packets, worktrees, strict=True), 1):
            if packet:
                output = packet.get("output")
                if output not in WORKER_ROLE_OUTPUTS:
                    raise ValueError("Unsupported archived worker role contract")
                check_role_assignment(output, checkout, ordinal)
                if checkout:
                    prefix = worktree_instructions(opened["worktree_system"], checkout) + "\n\n"
                    if (packet.get("worktree_assignment") != checkout["assignment"]
                            or (ordinal > continued and not packet["system"].startswith(prefix))):
                        raise ValueError("The archived coding role differs from its assigned worktree")
                elif "worktree_assignment" in packet:
                    raise ValueError("The archived role names an unassigned worktree")
    return packets
