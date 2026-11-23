"""Resolve a named council roster from the host's effective configuration."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wairu.sessions.council import (
    CouncilRosterChanged,
    Seat,
    council_knowledge,
    council_order,
    parse_seats,
)
from wairu.sessions.council_roles import seat_roles
from wairu.sessions.journal import contract_digest


@dataclass(frozen=True)
class CouncilPreset:
    name: str
    revision: int
    seats: tuple[Seat, ...]
    rounds: int
    facilitator: Seat | None
    role_assignments: tuple[tuple[str, str], ...] = ()
    order: str = "concurrent"
    knowledge: str = "previous-round"

    @property
    def roles(self) -> dict[str, str]:
        return dict(self.role_assignments)

    def snapshot(self) -> dict:
        contract = {
            "schema": "wairu.council.preset.v1",
            "name": self.name,
            "revision": self.revision,
            **({"roles": self.roles} if self.role_assignments else {}),
            **({"order": self.order} if self.order != "concurrent" else {}),
            **({"knowledge": self.knowledge} if self.knowledge != "previous-round" else {}),
            "seats": [f"{s.name}={s.route_spec}" for s in self.seats],
            "max_rounds": self.rounds,
            "facilitator": self.facilitator.route_spec
            if self.facilitator
            else None,
        }
        calls = len(self.seats) * self.rounds + (self.rounds - 1 if self.facilitator else 0)
        return {**contract, "sha256": contract_digest(contract), "max_model_calls": calls}


def preset_names(section: dict) -> list[str]:
    if not isinstance(section, dict):
        raise ValueError("Council configuration must be a TOML table")
    names = section.get("presets", {})
    if not isinstance(names, dict):
        raise ValueError("Council presets must form a named TOML table")
    return sorted(names)


def resolve_preset(section: dict, selector: str) -> CouncilPreset:
    name, sep, digest = selector.partition("@")
    if not re.fullmatch(r"[\w.-]+", name) or (sep and not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("Choose a council preset by NAME or NAME@SHA256")
    try:
        preset = _read_preset(section, name)
    except ValueError as exc:
        if sep:
            raise CouncilRosterChanged(
                f"Inspected council preset {name!r} is no longer available. {exc}"
            ) from exc
        raise
    if sep and preset.snapshot()["sha256"] != digest:
        raise CouncilRosterChanged(
            "Council preset changed since inspection. Inspect the current roster."
        )
    return preset


def restore_preset(snapshot: dict) -> CouncilPreset:
    """Read the complete preset contract frozen by a host admission."""
    name = snapshot["name"]
    fields = {key: snapshot[key] for key in ("revision", "seats", "max_rounds", "roles", "order", "knowledge") if key in snapshot}
    if snapshot["facilitator"] is not None:
        fields["facilitator"] = snapshot["facilitator"]
    preset = resolve_preset({"presets": {name: fields}}, f"{name}@{snapshot['sha256']}")
    if preset.snapshot() != snapshot:
        raise ValueError("The frozen council preset is incomplete or changed")
    return preset


def _read_preset(section: dict, name: str) -> CouncilPreset:
    if name not in preset_names(section):
        raise ValueError(f"Unknown council preset {name!r}")
    entry = section["presets"][name]
    fields = {"revision", "seats", "max_rounds", "facilitator", "roles", "order", "knowledge"}
    if not isinstance(entry, dict) or entry.keys() - fields:
        raise ValueError(f"Invalid fields in council preset {name!r}")
    revision, specs, rounds = entry.get("revision"), entry.get("seats"), entry.get("max_rounds", 1)
    if type(revision) is not int or revision < 1:
        raise ValueError("A council preset needs a positive integer revision")
    if not isinstance(specs, list) or not all(isinstance(s, str) for s in specs):
        raise ValueError("Preset seats must be ordered NAME=PROVIDER/MODEL or NAME=pool:NAME strings")
    if type(rounds) is not int or not 1 <= rounds <= 3:
        raise ValueError("A council preset runs one to three rounds")
    seats = tuple(parse_seats(specs))
    facilitator = None
    if "facilitator" in entry:
        value = entry["facilitator"]
        if not isinstance(value, str) or rounds < 2:
            raise ValueError(
                "A preset facilitator needs a provider/model route and at least two rounds"
            )
        facilitator = Seat.from_spec("facilitator=" + value)
    roles = entry.get("roles", {})
    if not isinstance(roles, dict) or not all(isinstance(v, str) for v in roles.values()):
        raise ValueError("Preset roles must map voting seat names to qualified Grimoire role IDs")
    selected_roles = seat_roles([f"{key}={value}" for key, value in roles.items()], seats)
    order = council_order(entry.get("order", "concurrent"), facilitator, rounds)
    knowledge = council_knowledge(entry.get("knowledge", "previous-round"), order)
    return CouncilPreset(
        name, revision, seats, rounds, facilitator, tuple(selected_roles.items()), order=order, knowledge=knowledge,
    )
