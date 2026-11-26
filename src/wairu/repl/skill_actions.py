"""Shared selection and prompt recipe operations for the terminal hosts."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.agent_skills import AgentSkills
from wairu.sessions.journal import contract_digest
from wairu.sessions.skill_packs import (
    MAX_PACK_ENTRIES,
    SkillPacks,
    pack_entry_number,
    review_groups,
)

if TYPE_CHECKING:
    from grimoire.models import Ritual, RitualAssemblyPlan
    from grimoire.rituals.evaluator import RitualEvaluator

    from wairu.plugins.grimoire_runes import RuneToolSource


async def skill_catalog(session) -> AgentSkills:
    runtime = getattr(session, "_grimoire_runtime", None)
    return await asyncio.to_thread(
        AgentSkills.discover, Path.cwd(), skilldocs=runtime.skilldocs if runtime else None,
    )


async def select_skill(session, args: str):
    expected, name, request = parse_skill_request(args)
    if not name or not request:
        raise ValueError("Usage: /skills use [--expect SHA256] <skill> <request>")
    selected = await read_skill(session, name)
    if expected and contract_digest(selected) != expected:
        raise ValueError("Skill changed since preview. Review and select it again before sending.")
    return request, selected


def parse_skill_request(args):
    words = args.split(maxsplit=1)
    if words and words[0] == "--expect":
        fields = args.split(maxsplit=3)
        if len(fields) < 3 or not re.fullmatch(r"[0-9a-f]{64}", fields[1]):
            raise ValueError("Usage: /skills use --expect SHA256 <skill> <request>")
        return fields[1], fields[2], fields[3] if len(fields) == 4 else ""
    name, request = (words + ["", ""])[:2]
    return None, name, request


async def read_skill(session, name):
    if name.startswith("pack/"):
        return await asyncio.to_thread(lambda: SkillPacks(Path.cwd()).selected_skill(name))
    catalog = await skill_catalog(session)
    selection = catalog.select(name, model=False)
    if selection is None:
        raise ValueError(f"Skill {name!r} is unavailable. Use /skills to see available skills.")
    entry, section = selection
    return await asyncio.to_thread(catalog.read, entry, section=section)


async def browse_skills(session):
    catalog = await skill_catalog(session)
    return await asyncio.to_thread(_skill_rows, catalog)


def _skill_rows(catalog):
    from wairu.agent_skills import GrimoireSkill

    rows = []
    for entry in catalog.visible(model=False):
        rows.append((entry.id, entry.description))
        if isinstance(entry, GrimoireSkill):
            rows.extend((f"{entry.id}#{section.id}", section.heading) for section in entry.document.sections)
    store = SkillPacks(Path.cwd())
    for version in store.list_versions():
        if version["published"]:
            reference = f"pack/{version['name']}@{version['revision']}"
            _, _, entries = store.inspect(reference)
            rows.extend((f"{reference}#{entry['number']}", entry["description"]) for entry in entries)
    return [(name, label) for name, label in rows if name.isprintable() and len(name.split()) == 1]


def grimoire_skill_source(session) -> RuneToolSource | None:
    for source in getattr(session, "_grimoire_sources", None) or ():
        if getattr(source, "name", None) == "grimoire-skills":
            return source
    return None


class RecipeError(ValueError):
    """A recipe could not be prepared or rendered."""


def skill_text(text: str) -> str:
    return "".join(
        char if char in "\n\t" or unicodedata.category(char)[0] != "C" else repr(char)[1:-1]
        for char in text
    )


SKILL_PACK_ACTIONS = {"draft", "packs", "publish", "review"}


async def skill_pack_command(session, action: str, args: str) -> str:
    fields = args.split()
    catalog = None
    if (action == "draft" and len(fields) >= 2) or (action == "review" and not fields):
        catalog = await skill_catalog(session)
    return await asyncio.to_thread(_skill_pack_command, action, fields, catalog)


def _entry_label(entry: dict) -> str:
    source = entry["id"]
    if entry["section"]:
        source += "#" + entry["section"]
    return f"{entry['number']}. {source}"


def _format_entry(entry: dict) -> list[str]:
    scope = "model eligible at source" if entry["model_invocable"] else "manual only at source"
    lines = [
        _entry_label(entry), f"  {entry['description']}",
        f"  Origin · {entry['origin']} · {scope}", f"  Source SHA-256 · {entry['source_sha256']}",
    ]
    if entry.get("layer"):
        lines.append(f"  Grimoire layer · {entry['layer']} · version {entry['version']}")
    if entry.get("authority_fields"):
        lines.append("  Source declarations excluded from pack · " + ", ".join(entry["authority_fields"]))
    for other in entry["conflicts"]:
        origin = other.get("layer") or other["origin"]
        eligibility = "model eligible" if other["model_invocable"] else "manual only"
        lines.append(f"  Same name · {other['id']} · {origin} · {eligibility}")
    return lines


def _draft_report(revision: str, draft: dict, *, entry_number: int | None = None) -> str:
    lines = [f"Skill pack draft · {draft['name']}", revision]
    if entry_number is not None:
        if not 1 <= entry_number <= len(draft["entries"]):
            raise ValueError("Choose an entry number from this draft.")
        entry = draft["entries"][entry_number - 1]
        lines.extend(["", *_format_entry(entry), "", entry["instructions"]])
    else:
        for entry in draft["entries"]:
            lines.extend(["", *_format_entry(entry)])
        lines.extend(["", "/skills review DRAFT ENTRY · Inspect the saved text", "/skills publish DRAFT ENTRY... · Publish selected entries"])
    return "\n".join(lines)


def _skill_pack_command(action: str, fields: list[str], catalog: AgentSkills | None) -> str:
    if action == "review" and not fields:
        assert catalog is not None
        groups = review_groups(catalog)
        if not groups:
            return "No overlapping skill names, namespaces or tags found. /skills draft NAME SKILL... can group selected sources."
        lines = ["Skill groups to review"]
        for group in groups[:20]:
            lines.append(" · ".join(group["reasons"]))
            lines.extend(f"  {source}" for source in group["sources"][:MAX_PACK_ENTRIES])
            if len(group["sources"]) > MAX_PACK_ENTRIES:
                lines.append(f"  … {len(group['sources']) - MAX_PACK_ENTRIES} more sources")
        if len(groups) > 20:
            lines.append(f"… {len(groups) - 20} more groups")
        lines.append("/skills draft NAME SKILL... · Save selected source text for review")
        return "\n".join(lines)

    packs = SkillPacks(Path.cwd())
    if action == "draft" and len(fields) >= 2:
        assert catalog is not None
        revision, draft = packs.draft(catalog, fields[0], fields[1:])
        return _draft_report(revision, draft)
    if action == "review" and len(fields) in (1, 2):
        revision = fields[0]
        number = pack_entry_number(fields[1]) if len(fields) == 2 else None
        return _draft_report(revision, packs.read_draft(revision), entry_number=number)
    if action == "publish" and len(fields) >= 2:
        revision, pack = packs.publish(fields[0], [pack_entry_number(value) for value in fields[1:]])
        reference = f"pack/{pack['name']}@{revision}"
        return "\n".join([
            f"Published skill pack · {pack['name']}", reference,
            "Entries · " + ", ".join(map(str, pack["entries"])),
            f"/skills show pack/{pack['name']} · List selectable entries",
            f"/skills use pack/{pack['name']}#ENTRY REQUEST · Apply one entry to a turn",
        ])
    if action == "packs" and not fields:
        versions = packs.list_versions()
        if not versions:
            return "No skill packs or drafts in this workspace. Use /skills draft NAME SKILL... to create a draft."
        lines = ["Recent workspace skill packs and drafts"]
        for version in versions:
            name, revision = version["name"], version["revision"]
            if version["published"]:
                lines.append(f"Published · pack/{name}@{revision}")
            else:
                lines.extend([f"Draft · {name}", revision])
        return "\n".join(lines)
    syntax = {"draft": "NAME SKILL...", "review": "[DRAFT [ENTRY]]", "publish": "DRAFT ENTRY...", "packs": ""}
    raise ValueError(f"Usage: /skills {action} {syntax[action]}".rstrip())


def show_published_skill(reference: str) -> str:
    revision, pack, entries = SkillPacks(Path.cwd()).inspect(reference)
    if "#" in reference:
        [entry] = entries
        pinned = f"pack/{pack['name']}@{revision}#{entry['number']}"
        return "\n".join([pinned, *_format_entry(entry), "", entry["instructions"]])
    return "\n".join([
        f"Published skill pack · {pack['name']}", revision, f"Reviewed draft · {pack['draft']}",
        *(_entry_label(entry) for entry in entries),
        "/skills show PACK#ENTRY · Inspect one entry", "/skills use PACK#ENTRY REQUEST · Apply one entry",
    ])


@dataclass(frozen=True)
class PromptRecipe:
    source: RuneToolSource
    ritual: Ritual
    evaluator: RitualEvaluator
    plan: RitualAssemblyPlan

    @property
    def heading(self) -> str:
        return skill_text(f"Recipe plan · {self.ritual.name} ({len(self.plan.steps)} steps)")

    def describe(self) -> str:
        lines = ["Render prompt text locally. Review the steps before continuing.", ""]
        for index, step in enumerate(self.plan.steps, 1):
            spell = step.spell_id or "no spell"
            if not step.spell_found:
                spell += " (missing)"
            lines.append(f"{index}. {step.step_id} · {spell}")
            if step.condition:
                lines.append(f"   When {step.condition}")
            if step.output_capture:
                lines.append(f"   Capture to {step.output_capture}")
        return skill_text("\n".join(lines))

    def render(self) -> str:
        if not self.plan.ok:
            raise RecipeError("Cannot run. Missing spells: " + ", ".join(self.plan.missing_spells))
        repo = self.source.repo
        try:
            defaults = dict(repo.default_vars()) if repo is not None else {}
        except Exception:
            defaults = {}
        try:
            results = self.evaluator.evaluate(self.ritual, {}, defaults)
        except Exception as exc:
            raise RecipeError(f"Recipe run failed · {exc}") from exc

        lines = [f"Recipe result · {self.ritual.id}"]
        for step in results:
            if step.skipped:
                lines.append(f"• {step.step_id} · skipped ({step.skip_reason})")
            elif step.conjured is None:
                lines.append(f"• {step.step_id} · no spell (no-op)")
            else:
                lines.append(f"• {step.step_id} · rendered {step.spell_id}")
                try:
                    output = step.conjured.to_text().splitlines()
                except Exception:
                    lines.append("  (preview unavailable)")
                else:
                    lines.extend(f"  {line}" for line in output[:8])
                    if len(output) > 8:
                        lines.append(f"  … {len(output) - 8} more lines")
        lines.append("Recipe rendered prompt text locally (no tools ran).")
        return skill_text("\n".join(lines))


def prepare_recipe(session, ritual_id: str) -> PromptRecipe:
    if not ritual_id:
        raise RecipeError("Usage: /skills run <ritual>")
    source = grimoire_skill_source(session)
    if source is None:
        raise RecipeError("Set enabled = true under [wairu.grimoire.skills] to run recipes.")
    try:
        source.get_tool_definitions()  # Load the session's configured Grimoire repository.
        ritual = source.get_ritual(ritual_id)
        if ritual is None:
            available = ", ".join(str(item.id) for item in source.list_rituals()) or "(none)"
            raise RecipeError(f"Unknown recipe {ritual_id!r}\nAvailable: {available}")
        evaluator = source.ritual_evaluator()
        if evaluator is None:
            raise RecipeError("Ritual evaluator unavailable")
        return PromptRecipe(source, ritual, evaluator, evaluator.dry_run(ritual))
    except RecipeError:
        raise
    except Exception as exc:
        raise RecipeError(f"Failed to inspect recipe · {exc}") from exc
