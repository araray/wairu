"""Shared selection and prompt recipe operations for the terminal hosts."""

from __future__ import annotations

import asyncio
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.agent_skills import AgentSkills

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
    targets = args.split(maxsplit=1)
    if len(targets) != 2:
        raise ValueError("Usage: /skills use <skill> <request>")
    name, request = targets
    catalog = await skill_catalog(session)
    selection = catalog.select(name, model=False)
    if selection is None:
        raise ValueError(f"Skill {name!r} is unavailable. Use /skills to see available skills.")
    entry, section = selection
    return request, await asyncio.to_thread(catalog.read, entry, section=section)


def grimoire_skill_source(session) -> RuneToolSource | None:
    for source in getattr(session, "_grimoire_sources", None) or ():
        if getattr(source, "name", None) == "grimoire-skills":
            return source
    return None


class RecipeError(ValueError):
    """A recipe could not be prepared or rendered."""


def recipe_text(text: str) -> str:
    return "".join(
        char if char in "\n\t" or unicodedata.category(char)[0] != "C" else repr(char)[1:-1]
        for char in text
    )


@dataclass(frozen=True)
class PromptRecipe:
    source: RuneToolSource
    ritual: Ritual
    evaluator: RitualEvaluator
    plan: RitualAssemblyPlan

    @property
    def heading(self) -> str:
        return recipe_text(f"Recipe plan · {self.ritual.name} ({len(self.plan.steps)} steps)")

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
        return recipe_text("\n".join(lines))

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
        return recipe_text("\n".join(lines))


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
