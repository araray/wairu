"""Content-addressed skill drafts and owner-published workspace versions."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from wairu.agent_skills import AgentSkills, GrimoireSkill, Skill
from wairu.sessions.journal import (
    SessionJournal,
    UninitializedJournal,
    contract_digest,
    default_journal,
)
from wairu.workspace_instructions import instruction_scope

_DRAFT = "skill-pack-draft"
_PUBLISHED = "skill-pack"
MAX_PACK_ENTRIES = 8
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.ASCII)
_REVISION = re.compile(r"[0-9a-f]{64}")
_REFERENCE = re.compile(r"pack/([a-z0-9-]{1,64})(?:@([0-9a-f]{64}))?(?:#([1-9][0-9]?))?")


def pack_entry_number(value: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]?", value) or not 1 <= int(value) <= MAX_PACK_ENTRIES:
        raise ValueError(f"Use an entry number from 1 to {MAX_PACK_ENTRIES}.")
    return int(value)


def _source(entry: Skill) -> dict:
    return {
        "id": entry.id,
        "origin": entry.origin,
        "description": entry.description,
        "model_invocable": entry.model_invocable,
        **(
            {"layer": entry.layer, "version": entry.document.version}
            if isinstance(entry, GrimoireSkill) else {"authority_fields": list(entry.authority_fields)}
        ),
    }


def _logical_name(entry: Skill) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", entry.name.casefold(), re.ASCII))


def review_groups(catalog: AgentSkills) -> list[dict]:
    """Report candidate overlap from declared names, namespaces and tags."""
    groups = defaultdict(set)
    for entry in catalog.visible(model=False):
        name = _logical_name(entry)
        if name:
            groups[f"Same name · {name}"].add(entry.id)
        prefix, separator, _ = name.partition("-")
        if separator and len(prefix) >= 3:
            groups[f"Name prefix · {prefix}"].add(entry.id)
        if isinstance(entry, GrimoireSkill):
            namespace = entry.document.id.rpartition("/")[0]
            if namespace:
                groups[f"Grimoire namespace · {namespace}"].add(entry.id)
        for tag in entry.tags:
            if (term := tag.strip().casefold()):
                groups[f"Shared tag · {term}"].add(entry.id)
    combined = {}
    for reason, members in sorted(groups.items()):
        if len(members) > 1:
            combined.setdefault(tuple(sorted(members)), []).append(reason)
    return [{"reasons": reasons, "sources": ids} for ids, reasons in combined.items()]


class SkillPacks:
    def __init__(self, cwd: Path, *, journal: SessionJournal | None = None):
        workspace, _ = instruction_scope(cwd)
        self.workspace = str(workspace)
        self.journal = journal if journal is not None else default_journal()
        self._scope = contract_digest({"workspace": self.workspace})

    def _stream(self, category: str, revision: str) -> str:
        return f"{category}:{self._scope}:{revision}"

    def _save(self, category: str, contract: dict) -> str:
        revision = contract_digest(contract)
        self.journal.append(
            stream=self._stream(category, revision), workspace=self.workspace, parent=contract["name"],
            category=category, expected_tail=0, command=revision, kind=category, body=contract,
        )
        return revision

    def _read(self, category: str, revision: str) -> dict:
        if not _REVISION.fullmatch(revision):
            raise ValueError("Supply the full revision shown by /skills packs.")
        try:
            rows = self.journal.events(self.workspace, category, self._stream(category, revision), limit=2)
        except (FileNotFoundError, UninitializedJournal, ValueError) as exc:
            raise ValueError("Skill pack revision is unavailable in this workspace.") from exc
        if len(rows) != 1 or rows[0]["seq"] != 1 or rows[0]["kind"] != category:
            raise ValueError("Skill pack revision has an invalid journal receipt.")
        body = rows[0]["body"]
        if not isinstance(body, dict) or body.get("version") != 1 or contract_digest(body) != revision:
            raise ValueError("Skill pack revision failed digest verification.")
        return body

    def draft(self, catalog: AgentSkills, name: str, selectors: list[str]) -> tuple[str, dict]:
        if len(name) > 64 or not _NAME.fullmatch(name):
            raise ValueError("Use a lowercase pack name with letters, digits and single hyphens.")
        if not selectors or len(selectors) > MAX_PACK_ENTRIES:
            raise ValueError(f"Select between 1 and {MAX_PACK_ENTRIES} source skills or sections.")
        own_catalog = catalog.visible(model=False)
        entries = []
        seen = set()
        for selector in selectors:
            selection = catalog.select(selector, model=False)
            if selection is None:
                raise ValueError(f"Source skill {selector!r} is unavailable.")
            entry, section = selection
            identity = (entry.id, section)
            if identity in seen:
                raise ValueError(f"Source {selector!r} is already in this draft.")
            seen.add(identity)
            selected = catalog.read(entry, section=section)
            name_key = _logical_name(entry)
            conflicts = [
                _source(other) for other in own_catalog
                if other.id != entry.id and name_key and _logical_name(other) == name_key
            ]
            entries.append({
                **_source(entry), "number": len(entries) + 1, "section": section,
                "source_sha256": selected["sha256"], "instructions": selected["instructions"],
                "conflicts": conflicts,
            })
        draft = {"version": 1, "name": name, "entries": entries}
        return self._save(_DRAFT, draft), draft

    def read_draft(self, revision: str) -> dict:
        return self._read(_DRAFT, revision)

    def publish(self, draft_revision: str, numbers: list[int]) -> tuple[str, dict]:
        draft = self.read_draft(draft_revision)
        if (not numbers or len(numbers) != len(set(numbers))
                or any(type(number) is not int or not 1 <= number <= len(draft["entries"]) for number in numbers)):
            raise ValueError("Select one or more distinct entry numbers from the reviewed draft.")
        pack = {"version": 1, "name": draft["name"], "draft": draft_revision, "entries": sorted(numbers)}
        return self._save(_PUBLISHED, pack), pack

    def list_versions(self) -> list[dict]:
        rows = []
        try:
            for category in (_PUBLISHED, _DRAFT):
                for stream in self.journal.streams(self.workspace, category, limit=20):
                    rows.append({
                        "revision": stream["id"].rsplit(":", 1)[1], "name": stream["parent"],
                        "published": category == _PUBLISHED,
                    })
        except (FileNotFoundError, UninitializedJournal):
            return []
        return rows

    def _latest(self, name: str) -> str:
        try:
            with self.journal.transaction() as db:
                row = db.execute(
                    "SELECT id FROM streams WHERE workspace=? AND category=? AND parent=? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (self.workspace, _PUBLISHED, name),
                ).fetchone()
        except (FileNotFoundError, UninitializedJournal):
            row = None
        if row is None:
            raise ValueError("No published skill pack with that name in this workspace.")
        return row["id"].rsplit(":", 1)[1]

    def inspect(self, reference: str) -> tuple[str, dict, list[dict]]:
        match = _REFERENCE.fullmatch(reference)
        if not match or not _NAME.fullmatch(match[1]):
            raise ValueError("Use pack/<name>[@<revision>][#<entry>] as shown by /skills packs.")
        name, revision, entry = match.groups()
        number = pack_entry_number(entry) if entry is not None else None
        revision = revision or self._latest(name)
        pack = self._read(_PUBLISHED, revision)
        if pack["name"] != name:
            raise ValueError("The pack name does not match that revision.")
        draft = self.read_draft(pack["draft"])
        allowed = pack["entries"]
        if number is not None and number not in allowed:
            raise ValueError("That entry was not published in this revision.")
        return revision, pack, [entry for entry in draft["entries"]
                                 if entry["number"] in allowed and (number is None or entry["number"] == number)]

    def selected_skill(self, reference: str) -> dict:
        if "#" not in reference:
            raise ValueError("Select an entry using pack/<name>#<entry>.")
        revision, pack, [entry] = self.inspect(reference)
        instructions = entry["instructions"]
        return {
            "id": f"pack/{pack['name']}@{revision}#{entry['number']}",
            "pack_revision": revision, "draft_revision": pack["draft"],
            "source": entry["id"], "source_section": entry["section"], "source_sha256": entry["source_sha256"],
            "sha256": hashlib.sha256(instructions.encode("utf-8")).hexdigest(), "instructions": instructions,
        }
