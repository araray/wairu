"""Resolve a named council roster from the host's effective configuration."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from wairu.config import get_user_config_path
from wairu.sessions.council import (
    CouncilRosterChanged,
    Seat,
    council_knowledge,
    council_order,
    parse_seats,
)
from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS, council_quorum
from wairu.sessions.council_roles import seat_roles
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal

_CATEGORY = "council-preset"
_OWNER = "@wairu-operator"
_SOURCE_SCHEMA = "wairu.council.preset-sources.v1"
_SOURCE_LAYERS = frozenset({"default", "user", "workspace", "cli"})
_SOURCE_FIELDS = frozenset({
    "revision", "seats", "max_rounds", "facilitator", "roles", "order", "knowledge", "quorum", "seat_memory",
})


def _source_paths(fields, prefix=()):
    for key, value in sorted(fields.items()):
        if not prefix and key not in _SOURCE_FIELDS:
            continue
        path = (*prefix, key)
        if isinstance(value, dict):
            yield from _source_paths(value, path)
        elif value is not None:
            yield path


def preset_sources(preset: CouncilPreset, configured: dict, snapshot) -> dict | None:
    """Record only winning layer names for settings actually used by this preset."""
    if snapshot is None or snapshot.provenance is None:
        return None
    prefix = ("wairu", "council", "presets", preset.name)
    defined, value = snapshot.lookup(prefix)
    configured_presets = configured.get("presets", {})
    contract = preset.snapshot()
    source = {"schema": _SOURCE_SCHEMA, "preset_sha256": contract["sha256"], "fields": []}
    if preset.name not in configured_presets:
        return None if defined else {**source, "basis": "saved-preset"}
    if not defined or value != configured_presets[preset.name]:
        return None
    for path in _source_paths(contract):
        entries = snapshot.history((*prefix, *path))
        if entries and entries[-1].source in _SOURCE_LAYERS:
            source["fields"].append({"path": list(path), "source": entries[-1].source})
    return {**source, "basis": "resolved-files"}


def validate_preset_sources(preset, source) -> None:
    if (
        not isinstance(preset, dict) or not isinstance(source, dict)
        or set(source) != {"schema", "preset_sha256", "basis", "fields"}
        or source["schema"] != _SOURCE_SCHEMA or not isinstance(source["preset_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", source["preset_sha256"])
        or source["preset_sha256"] != preset.get("sha256")
        or source["basis"] not in ("resolved-files", "saved-preset") or not isinstance(source["fields"], list)
        or (source["basis"] == "saved-preset" and source["fields"])
    ):
        raise ValueError("Council preset sources differ from the admitted preset")
    allowed = set(_source_paths(preset))
    previous = ()
    for field in source["fields"]:
        if (
            not isinstance(field, dict) or set(field) != {"path", "source"}
            or not isinstance(field["path"], list) or not all(isinstance(key, str) for key in field["path"])
            or not isinstance(field["source"], str) or field["source"] not in _SOURCE_LAYERS
            or (path := tuple(field["path"])) not in allowed or path <= previous
        ):
            raise ValueError("Invalid council preset source field")
        previous = path


def format_preset_sources(source: dict) -> str:
    if source["basis"] == "saved-preset":
        return "Preset source · saved roster"
    fields = [f"{'.'.join(row['path'])} ({row['source']})" for row in source["fields"]]
    return "Preset sources · " + (", ".join(fields) or "unavailable")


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
    quorum: dict | None = None
    seat_memory: dict | None = None

    @property
    def roles(self) -> dict[str, str]:
        return dict(self.role_assignments)

    def settings(self) -> dict:
        return {
            "revision": self.revision,
            **({"roles": self.roles} if self.role_assignments else {}),
            **({"order": self.order} if self.order != "concurrent" else {}),
            **({"knowledge": self.knowledge} if self.knowledge != "previous-round" else {}),
            **({"quorum": council_quorum(self.quorum, [s.name for s in self.seats])} if self.quorum else {}),
            **({"seat_memory": self.seat_memory} if self.seat_memory else {}),
            "seats": [f"{s.name}={s.route_spec}" for s in self.seats],
            "max_rounds": self.rounds,
            **({"facilitator": self.facilitator.route_spec} if self.facilitator else {}),
        }

    def snapshot(self) -> dict:
        contract = {
            "schema": "wairu.council.preset.v1", "name": self.name,
            "facilitator": None, **self.settings(),
        }
        calls = sum(seat.model_calls for seat in self.seats) * self.rounds + (self.rounds - 1 if self.facilitator else 0)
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
    fields = {
        key: snapshot[key]
        for key in ("revision", "seats", "max_rounds", "roles", "order", "knowledge", "quorum", "seat_memory")
        if key in snapshot
    }
    if snapshot["facilitator"] is not None:
        fields["facilitator"] = snapshot["facilitator"]
    preset = resolve_preset({"presets": {name: fields}}, f"{name}@{snapshot['sha256']}")
    if preset.snapshot() != snapshot:
        raise ValueError("The frozen council preset is incomplete or changed")
    return preset


def _profile_scope(config_path) -> str:
    path = get_user_config_path() if config_path is None else Path(config_path)
    return contract_digest({"council_preset_profile": str(path.resolve())})


def council_presets_for_profile(config_path, section: dict) -> dict:
    """Include operator-saved presets without editing the runtime configuration."""
    preset_names(section)
    scope = _profile_scope(config_path)
    saved = {}
    try:
        with default_journal().transaction() as db:
            for row in db.execute(
                """SELECT s.id,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
                   WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind='preset.saved'""",
                (_OWNER, scope, _CATEGORY),
            ):
                preset = restore_preset(json.loads(row["body"]))
                if row["id"] != _preset_stream(scope, preset.name) or preset.name in saved:
                    raise ValueError("Invalid saved council preset identity")
                saved[preset.name] = preset.settings()
    except (FileNotFoundError, UninitializedJournal):
        pass
    except (KeyError, TypeError, OSError, sqlite3.Error, ValueError):
        raise ValueError("Could not read saved council presets for this config profile.") from None
    return {**section, "presets": {**saved, **section.get("presets", {})}}


def _preset_stream(scope, name):
    return contract_digest({"profile": scope, "council_preset": name})[:32]


def _configured_presets(config_path):
    from wairu.config.resolver import resolve_config

    config = resolve_config(config_path).values
    return preset_names(config.get("wairu", {}).get("council", {}))


def save_council_preset(config_path, name, settings) -> CouncilPreset:
    """Create or idempotently reopen a validated roster under a new name."""
    preset = resolve_preset({"presets": {name: settings}}, name)
    if name in _configured_presets(config_path):
        raise ValueError("That council preset name is already configured. Choose a new name.")
    _update_saved_preset(config_path, name, preset.snapshot())
    return preset


def forget_council_preset(config_path, name):
    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError("Choose a saved council preset by name.")
    _update_saved_preset(config_path, name, None)


def _update_saved_preset(config_path, name, snapshot):
    scope = _profile_scope(config_path)
    stream = _preset_stream(scope, name)
    journal = default_journal()
    if snapshot is None and not journal.path.is_file():
        raise ValueError("No local council preset saved under that name.")
    with journal.transaction(write=True) as db:
        row = db.execute(
            """SELECT s.tail,e.kind,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
               WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
            (stream, _OWNER, scope, _CATEGORY),
        ).fetchone()
        saved = row is not None and row["kind"] == "preset.saved"
        if saved and snapshot is not None:
            if json.loads(row["body"]) == snapshot:
                return
            raise ValueError("That local council preset name already exists. Choose a new name.")
        if not saved and snapshot is None:
            raise ValueError("No local council preset saved under that name.")
        tail = row["tail"] if row else 0
        journal.append_in_transaction(
            db, stream=stream, workspace=_OWNER, parent=scope, category=_CATEGORY,
            expected_tail=tail, command=f"preset:{tail + 1}",
            kind="preset.forgotten" if snapshot is None else "preset.saved",
            body={"name": name} if snapshot is None else snapshot,
        )


def _read_preset(section: dict, name: str) -> CouncilPreset:
    if name not in preset_names(section):
        raise ValueError(f"Unknown council preset {name!r}")
    entry = section["presets"][name]
    fields = {"revision", "seats", "max_rounds", "facilitator", "roles", "order", "knowledge", "quorum", "seat_memory"}
    if not isinstance(entry, dict) or entry.keys() - fields:
        raise ValueError(f"Invalid fields in council preset {name!r}")
    revision, specs, rounds = entry.get("revision"), entry.get("seats"), entry.get("max_rounds", 1)
    if type(revision) is not int or revision < 1:
        raise ValueError("A council preset needs a positive integer revision")
    if not isinstance(specs, list) or not all(isinstance(s, str) for s in specs):
        raise ValueError("Preset seats must be ordered NAME=PROVIDER/MODEL or NAME=pool:NAME strings")
    if type(rounds) is not int or not 1 <= rounds <= MAX_COUNCIL_ROUNDS:
        raise ValueError(f"A council preset runs 1 to {MAX_COUNCIL_ROUNDS} rounds")
    seats = tuple(parse_seats(specs, settings=section))
    facilitator = None
    if "facilitator" in entry:
        value = entry["facilitator"]
        if not isinstance(value, str) or rounds < 2:
            raise ValueError(
                "A preset facilitator needs a provider/model route and at least two rounds"
            )
        facilitator = Seat.from_spec("facilitator=" + value)
        if facilitator.engine != "lite":
            raise ValueError("The Council facilitator uses the Lite engine. Select Darwin on a voting seat.")
    roles = entry.get("roles", {})
    if not isinstance(roles, dict) or not all(isinstance(v, str) for v in roles.values()):
        raise ValueError("Preset roles must map voting seat names to qualified Grimoire role IDs")
    selected_roles = seat_roles([f"{key}={value}" for key, value in roles.items()], seats)
    order = council_order(entry.get("order", "concurrent"), facilitator, rounds)
    knowledge = council_knowledge(entry.get("knowledge", "previous-round"), order)
    quorum = council_quorum(entry["quorum"], [s.name for s in seats]) if "quorum" in entry else None
    memory = None
    if "seat_memory" in entry:
        from wairu.sessions.council_memory import council_memory_policy

        memory = council_memory_policy(entry["seat_memory"], selected_roles)
    return CouncilPreset(
        name, revision, seats, rounds, facilitator, tuple(selected_roles.items()), order=order, knowledge=knowledge,
        quorum=quorum, seat_memory=memory,
    )
