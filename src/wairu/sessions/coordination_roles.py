"""Role and persona references shared by Council and Swarm admission."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from grimoire.roles import BoundRole, RoleDescriptor

_IDENTITY = r"(?:[\w.-]+(?:/[\w.-]+)+|persona:[a-f0-9]{32})"
ROLE_REFERENCE = re.compile(_IDENTITY + r"(?:@[a-f0-9]{64})?")
PINNED_ROLE_REFERENCE = re.compile(_IDENTITY + r"@[a-f0-9]{64}")


@dataclass(frozen=True)
class PersonaPin:
    id: str
    name: str
    revision: int
    sha256: str
    origin: str
    dependencies_sha256: str


@dataclass(frozen=True)
class PersonaRole:
    descriptor: RoleDescriptor
    instructions: str
    sha256: str
    persona: PersonaPin


def persona_catalog(runtime, *, optional=False):
    layer = getattr(runtime, "user_layer", None)
    factory = getattr(getattr(runtime, "grimoire", None), "persona_catalog", None)
    if optional and (not layer or not callable(factory)):
        return None
    if not callable(factory):
        raise ValueError("Persona selection requires Grimoire with versioned persona catalogs")
    if not layer:
        raise ValueError("Configure a Grimoire user repository to select personas")
    return factory(layer)


def catalog_personas(runtime, *, optional=False):
    catalog = persona_catalog(runtime, optional=optional)
    try:
        return catalog.list_personas() if catalog is not None else []
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("Could not read the configured persona catalog") from exc


def bind_coordination_role(runtime, book, selector, purpose) -> BoundRole | PersonaRole:
    role_id, _, digest = selector.partition("@")
    if not role_id.startswith("persona:"):
        return book.bind_role(role_id, expected_sha256=digest or None)
    try:
        selected = persona_catalog(runtime).bind_persona(
            role_id.removeprefix("persona:"), purpose, expected_sha256=digest or None,
        )
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("Could not read the configured persona catalog") from exc
    revision = selected.persona
    pin = PersonaPin(revision.persona_id, revision.draft.display_name, revision.revision, revision.sha256,
                     selected.origin, selected.mode.dependencies_sha256)
    role = selected.role
    return PersonaRole(role.descriptor, role.instructions, role.sha256, pin)


def persona_receipt(bound):
    return {"persona": asdict(bound.persona)} if isinstance(bound, PersonaRole) else {}


def pinned_role_selector(bound):
    if isinstance(bound, PersonaRole):
        return f"persona:{bound.persona.id}@{bound.persona.sha256}"
    return f"{bound.descriptor.id}@{bound.sha256}"


def recorded_role_selector(packet):
    if "persona" in packet:
        persona = packet["persona"]
        fields = {"id", "name", "revision", "sha256", "origin", "dependencies_sha256"}
        if (not isinstance(persona, dict) or persona.keys() != fields
                or type(persona["revision"]) is not int or persona["revision"] < 1
                or any(not isinstance(persona[key], str) or not persona[key] for key in fields - {"revision"})
                or not re.fullmatch(r"[a-f0-9]{32}", persona["id"])
                or any(not re.fullmatch(r"[a-f0-9]{64}", persona[key]) for key in ("sha256", "dependencies_sha256"))):
            raise ValueError("Invalid recorded persona revision")
        return f"persona:{persona['id']}@{persona['sha256']}"
    return f"{packet['id']}@{packet['sha256']}"
