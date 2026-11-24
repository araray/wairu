"""Read-only discovery of local Agent Skills and layered Grimoire knowledge."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.workspace_instructions import (
    instruction_scope,
    open_directory_chain,
    read_regular_prefix,
)

if TYPE_CHECKING:
    from grimoire.models import SkillDoc

SKILL_TOOL = "skill"
_FILE_BYTES = 24_576
_HEADER_BYTES = 8_192
_MAX_ENTRIES = 256
_MATCH_LIMIT = 12
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.ASCII)
_WORDS = re.compile(r"[^\W_]+")
_FRONTMATTER = re.compile(r"\A(?:\ufeff)?---[^\S\n]*\r?\n(.*?)^---[^\S\n]*(?:\r?\n|$)", re.MULTILINE | re.DOTALL)
_AUTHORITY_FIELDS = {
    "agent", "allowed-tools", "allowed_tools", "allowedTools", "context", "effects", "hooks",
    "mcp", "model", "permissions", "role", "tool-allow", "tool_allow", "tools",
}


@dataclass(frozen=True)
class AgentSkill:
    root: Path
    folder: Path
    origin: str
    name: str
    description: str
    when_to_use: str
    tags: tuple[str, ...]
    model_invocable: bool
    user_invocable: bool
    metadata_hash: str
    authority_fields: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.origin}/{self.name}"

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "description": self.description, "tags": list(self.tags),
            **({"when_to_use": self.when_to_use} if self.when_to_use else {}),
        }

    def contract(self) -> tuple[str, str, str]:
        return self.id, str(self.folder), self.metadata_hash


@dataclass(frozen=True)
class GrimoireSkill:
    document: SkillDoc
    layer: str
    origin = "grimoire"
    model_invocable = True
    user_invocable = True
    when_to_use = ""

    @property
    def id(self) -> str:
        return f"grimoire/{self.document.id}"

    @property
    def name(self) -> str:
        return self.document.name

    @property
    def description(self) -> str:
        return " ".join((self.document.description or self.name).split())[:240]

    @property
    def tags(self) -> tuple[str, ...]:
        return tuple(tag[:64] for tag in self.document.tags[:12])

    def summary(self, terms: set[str] | None = None) -> dict[str, Any]:
        sections = self.document.sections
        if terms:
            sections = sorted(
                sections,
                key=lambda section: -len(terms.intersection(_WORDS.findall(f"{section.id} {section.heading}".lower()))),
            )
        return {
            "id": self.id, "title": self.name[:120], "description": self.description, "tags": list(self.tags),
            "layer": self.layer, "version": self.document.version,
            "sections": [{"id": section.id, "heading": section.heading[:120]} for section in sections[:12]],
            "section_count": len(sections),
        }

    def contract(self) -> tuple[str, str, str]:
        return self.id, self.layer, contract_digest({
            "summary": self.summary(),
            "sections": [(section.id, section.heading, section.tags) for section in self.document.sections],
        })

    def read(self, section_id: str) -> dict[str, Any]:
        from grimoire.skilldocs import SkillDocSelector

        selector = SkillDocSelector(self.document)
        selected = None
        if section_id:
            section = selector.by_id(section_id)
            if section is None:
                raise ValueError("Unknown Grimoire section. Search for the document to see its section IDs")
            selected = [section]
        body = selector.render(selected)
        encoded = body.encode("utf-8")
        if len(encoded) > _FILE_BYTES:
            detail = " Select a section by ID." if not section_id else ""
            raise ValueError(f"Grimoire instructions exceed the size limit.{detail}")
        return {
            "id": self.id, "layer": self.layer, "version": self.document.version,
            **({"section": section_id} if section_id else {}),
            "sha256": hashlib.sha256(encoded).hexdigest(), "instructions": body,
        }


Skill = AgentSkill | GrimoireSkill


def _read(root: Path, path: Path, limit: int) -> tuple[bytes, bool]:
    relative = path.relative_to(root)
    directory = path.parent
    if directory.resolve(strict=True) != directory:
        raise ValueError("Skill directories must be inside their original root")
    chain = tuple(root.joinpath(*relative.parts[:depth]) for depth in range(len(relative.parts)))
    with ExitStack() as stack:
        handle = open_directory_chain(root, chain, stack)[-1]
        data, truncated = read_regular_prefix(directory, path.name, handle, limit)
    if data is None:
        raise FileNotFoundError(path.name)
    return data, truncated


def _frontmatter(data: bytes) -> tuple[str, str]:
    match = _FRONTMATTER.match(data.decode("utf-8"))
    if match is None or len(match[0].encode()) > _HEADER_BYTES:
        raise ValueError("A skill needs bounded YAML frontmatter")
    return match[1], match.string[match.end():].strip()


def _metadata(root: Path, folder: Path, origin: str, data: bytes) -> AgentSkill:
    header, _ = _frontmatter(data)
    fields = yaml.safe_load(header)
    if not isinstance(fields, dict):
        raise ValueError("Invalid skill metadata")
    name, description = fields.get("name"), fields.get("description")
    if (
        not isinstance(name, str) or len(name) > 64 or not _NAME.fullmatch(name.lower())
        or not isinstance(description, str) or not description.strip()
        or fields.get("type", "prompt") not in ("prompt", "inline", "flow")
    ):
        raise ValueError("A skill needs a valid name, description, and type")
    raw_tags = fields.get("tags")
    tags = tuple(tag[:64] for tag in raw_tags[:12] if isinstance(tag, str)) if isinstance(raw_tags, list) else ()
    when = fields.get("when-to-use", fields.get("whenToUse", fields.get("when_to_use")))
    when_to_use = " ".join(when.split())[:240] if isinstance(when, str) else ""
    model_invocable = fields.get("type") != "flow" and all(
        fields.get(key, False) is False for key in (
            "disable-model-invocation", "disable_model_invocation", "disableModelInvocation",
        )
    )
    return AgentSkill(
        root, folder, origin, name.lower(), " ".join(description.split())[:240], when_to_use, tags,
        model_invocable, fields.get("user-invocable", True) is True,
        hashlib.sha256(header.encode()).hexdigest(),
        tuple(sorted(_AUTHORITY_FIELDS.intersection(fields))),
    )


class AgentSkills:
    def __init__(self, entries: list[Skill]):
        self.entries = tuple(entries)

    @classmethod
    def discover(
        cls, cwd: Path, *, skilldocs: Callable[[], list[tuple[SkillDoc, str]]] | None = None,
    ) -> AgentSkills:
        try:
            workspace, _ = instruction_scope(cwd)
        except (OSError, ValueError):
            return cls([])
        entries: dict[str, AgentSkill] = {}
        for base, origin in ((workspace, "workspace"), (Path.home().resolve(), "user")):
            configured = base / ".agents" / "skills"
            try:
                directory = configured.resolve(strict=True)
                if origin == "workspace" and directory != configured:
                    continue
                # An account may keep its shared skill root in a dotfiles checkout.
                root, chain = (base, (base, directory.parent, directory)) if origin == "workspace" else (directory, (directory,))
                with ExitStack() as stack:
                    handle = open_directory_chain(root, chain, stack)[-1]
                    with os.scandir(handle if handle is not None else directory) as listing:
                        folders = [entry.name for entry in islice(listing, _MAX_ENTRIES + 1)]
                if len(folders) > _MAX_ENTRIES:
                    continue
            except (OSError, RuntimeError):
                continue
            for folder in sorted(folders):
                location = directory / folder
                try:
                    prefix, _ = _read(root, location / "SKILL.md", _HEADER_BYTES)
                    entry = _metadata(root, location, origin, prefix)
                except (OSError, ValueError, RuntimeError, yaml.YAMLError):
                    continue
                entries.setdefault(entry.id, entry)
        documents = [GrimoireSkill(document, layer) for document, layer in skilldocs()] if skilldocs else []
        return cls([*entries.values(), *documents])

    def visible(self, *, model: bool) -> tuple[Skill, ...]:
        return tuple(entry for entry in self.entries if (entry.model_invocable if model else entry.user_invocable))

    def contract(self) -> list[tuple[str, str, str]]:
        return [entry.contract() for entry in self.visible(model=True)]

    def select(self, name: str, *, model: bool) -> tuple[Skill, str] | None:
        entries = self.visible(model=model)
        for entry in entries:
            if isinstance(entry, AgentSkill) and name.lower() in (entry.id, entry.name):
                return entry, ""
            if entry.id == name:
                return entry, ""
        document, _, section = name.rpartition("#")
        if section:
            for entry in entries:
                if isinstance(entry, GrimoireSkill) and entry.id == document:
                    return entry, section
        return None

    @staticmethod
    def read(entry: Skill, resource: str = "", *, section: str = "") -> dict[str, Any]:
        if isinstance(entry, GrimoireSkill):
            if resource:
                raise ValueError("Use a section ID to select part of a Grimoire document")
            return entry.read(section)
        path = Path(resource) if resource else Path("SKILL.md")
        if path.is_absolute() or ".." in path.parts or (resource and path.name == "SKILL.md"):
            raise ValueError("Use a supporting path relative to the selected skill")
        try:
            data, truncated = _read(entry.root, entry.folder / "SKILL.md", _FILE_BYTES)
            header, body = _frontmatter(data)
            if truncated or hashlib.sha256(header.encode()).hexdigest() != entry.metadata_hash:
                raise ValueError("Skill exceeds the size limit or changed since discovery")
            if resource:
                data, truncated = _read(entry.root, entry.folder / path, _FILE_BYTES)
                if truncated:
                    raise ValueError("Skill reference exceeds the size limit")
                body = data.decode("utf-8")
        except (OSError, RuntimeError):
            raise ValueError("Skill file or reference is unavailable") from None
        return {
            **entry.summary(), "file": path.as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
            "instructions" if not resource else "text": body,
        }

    async def invoke(self, name: str = "", query: str = "", resource: str = "") -> dict[str, Any]:
        if name and query:
            raise ValueError("Choose one skill name or a search query")
        if name:
            selection = self.select(name, model=True)
            if selection is None:
                raise ValueError("Unknown or unavailable skill. Search for an eligible skill first")
            entry, section = selection
            return await asyncio.to_thread(self.read, entry, resource, section=section)
        if resource:
            raise ValueError("A reference path requires a skill name")
        terms = set(_WORDS.findall(query.lower()))
        ranked = []
        for entry in self.visible(model=True):
            words = set(_WORDS.findall(" ".join((entry.name, entry.description, entry.when_to_use, *entry.tags)).lower()))
            if isinstance(entry, GrimoireSkill):
                words.update(_WORDS.findall(entry.id.lower()))
                for section in entry.document.sections:
                    words.update(_WORDS.findall(f"{section.id} {section.heading}".lower()))
            score = len(terms & words)
            if not terms or score:
                ranked.append((-score, entry.origin != "workspace", entry.id, entry))
        return {"skills": [
            entry.summary(terms) if isinstance(entry, GrimoireSkill) else entry.summary()
            for _, _, _, entry in sorted(ranked)[:_MATCH_LIMIT]
        ]}

    def definition(self) -> ToolDefinition:
        documents = any(isinstance(entry, GrimoireSkill) for entry in self.entries)
        description = (
            "Find reusable local project workflows by query. Load exact skill instructions by name "
            "or ID. After selecting a skill, read one supporting text file using its relative resource path. "
            "Skill instructions follow the user's request and the current tool and approval policy."
        )
        if documents:
            description += " Search also finds Grimoire knowledge. Append #section-id to a document ID to load only that section."
        return ToolDefinition(
            name=SKILL_TOOL,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 240 if documents else 96},
                    "query": {"type": "string", "maxLength": 240},
                    "resource": {"type": "string", "minLength": 1, "maxLength": 240},
                },
                "additionalProperties": False,
            },
            handler=self.invoke,
            idempotent=True,
        )
