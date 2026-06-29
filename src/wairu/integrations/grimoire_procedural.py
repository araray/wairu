"""Wairu-side procedural selection over an optional Grimoire facade.

This module intentionally does not execute spells, runes, or Wairu plugin
tools. It normalizes Grimoire intent-search results into Wairu-owned data
classes so sessions can surface relevant prompt/tool control-plane hints while
execution still goes through Wairu's plugin and HITL boundaries.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

_RISK_ORDER = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}


@dataclass(frozen=True)
class GrimoireProceduralSelectionConfig:
    """Config for Wairu's Grimoire procedural recommendation layer."""

    top_k: int = 5
    include_spells: bool = True
    include_tools: bool = True
    include_requires_approval: bool = True
    max_tool_risk: str | None = None
    tags: list[str] = field(default_factory=list)
    prompt_context: bool = True

    @classmethod
    def from_section(cls, section: dict[str, Any]) -> "GrimoireProceduralSelectionConfig":
        """Build config from ``[wairu.grimoire]`` values.

        Supports both flat keys and a nested ``procedural`` table so future
        config files can group the knobs without breaking existing defaults.
        """
        nested = section.get("procedural", {})
        if not isinstance(nested, dict):
            nested = {}

        def value(name: str, default: Any) -> Any:
            flat_name = f"procedural_{name}"
            if flat_name in section:
                return section[flat_name]
            return nested.get(name, default)

        return cls(
            top_k=max(0, _as_int(value("top_k", 5), default=5)),
            include_spells=_as_bool(value("include_spells", True), default=True),
            include_tools=_as_bool(value("include_tools", True), default=True),
            include_requires_approval=_as_bool(
                value("include_requires_approval", True),
                default=True,
            ),
            max_tool_risk=_normalize_optional_str(value("max_tool_risk", None)),
            tags=_as_str_list(value("tags", [])),
            prompt_context=_as_bool(value("prompt_context", True), default=True),
        )


@dataclass(frozen=True)
class ProceduralSpellRecommendation:
    """A Grimoire spell that appears relevant to the current Wairu goal."""

    spell_id: str
    name: str
    version: str
    description: str
    score: float
    highlight: str = ""
    tags: tuple[str, ...] = ()
    required_variables: tuple[str, ...] = ()
    suggested_runes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProceduralToolRecommendation:
    """A Grimoire rune command recommendation constrained by Wairu inventory."""

    rune_id: str
    rune_name: str
    command_name: str
    tool_name: str
    description: str
    score: float
    highlight: str = ""
    risk_level: str = "low"
    requires_approval: bool = False
    permissions: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    execution_target: str = ""
    available_in_wairu: bool = False


@dataclass(frozen=True)
class ProceduralSelection:
    """Combined procedural recommendations for a Wairu goal."""

    spells: tuple[ProceduralSpellRecommendation, ...] = ()
    tools: tuple[ProceduralToolRecommendation, ...] = ()

    @property
    def has_matches(self) -> bool:
        return bool(self.spells or self.tools)


class GrimoireProceduralSelector:
    """Normalize Grimoire procedural search for Wairu sessions."""

    def __init__(
        self,
        grimoire: Any,
        *,
        plugin_registry: Any = None,
        config: GrimoireProceduralSelectionConfig | None = None,
    ) -> None:
        self._grimoire = grimoire
        self._plugin_registry = plugin_registry
        self.config = config or GrimoireProceduralSelectionConfig()

    async def select_for_goal(self, goal: str) -> ProceduralSelection:
        """Return spell/tool recommendations for ``goal``.

        Tool results are filtered to commands that map to currently enabled
        Wairu plugin tools. That prevents stale Grimoire runtime runes from
        being presented as executable capabilities.
        """
        query = str(goal or "").strip()
        if not query or self.config.top_k <= 0:
            return ProceduralSelection()

        spells: tuple[ProceduralSpellRecommendation, ...] = ()
        tools: tuple[ProceduralToolRecommendation, ...] = ()

        if self.config.include_spells:
            spells = tuple(await self._select_spells(query))
        if self.config.include_tools:
            tools = tuple(await self._select_tools(query))

        return ProceduralSelection(spells=spells, tools=tools)

    def format_prompt_context(self, selection: ProceduralSelection) -> str:
        """Render recommendations as a compact prompt section."""
        if not selection.has_matches:
            return ""

        lines = ["--- Grimoire Procedural Hints ---"]
        if selection.spells:
            lines.append("Relevant spells:")
            for match in selection.spells:
                description = f": {match.description}" if match.description else ""
                lines.append(
                    f"  - {match.spell_id} ({match.name}, score={match.score:.2f})"
                    f"{description}"
                )
                if match.highlight:
                    lines.append(f"    intent: {_one_line(match.highlight, 220)}")
                if match.required_variables:
                    lines.append(
                        "    required variables: "
                        + ", ".join(sorted(match.required_variables))
                    )
                if match.suggested_runes:
                    lines.append(
                        "    suggested runes: " + ", ".join(sorted(match.suggested_runes))
                    )

        if selection.tools:
            lines.append("Relevant Wairu-backed rune commands:")
            for match in selection.tools:
                approval = "approval" if match.requires_approval else "no approval"
                lines.append(
                    f"  - {match.tool_name} via {match.rune_id}::{match.command_name} "
                    f"(risk={match.risk_level}, {approval}, score={match.score:.2f})"
                )
                text = match.highlight or match.description
                if text:
                    lines.append(f"    intent: {_one_line(text, 220)}")

        lines.append(
            "These are planning and inventory hints only; execute actions through "
            "the available Wairu tools and approval flow."
        )
        return "\n".join(lines)

    async def _select_spells(self, query: str) -> list[ProceduralSpellRecommendation]:
        finder = getattr(self._grimoire, "find_by_intent", None)
        if not callable(finder):
            return []

        raw = finder(query, top_k=self.config.top_k)
        matches = await raw if inspect.isawaitable(raw) else raw
        recommendations: list[ProceduralSpellRecommendation] = []
        for match in list(matches or []):
            recommendation = _spell_recommendation(match)
            if recommendation is not None:
                recommendations.append(recommendation)
        return sorted(recommendations, key=lambda item: (-item.score, item.spell_id))[
            : self.config.top_k
        ]

    async def _select_tools(self, query: str) -> list[ProceduralToolRecommendation]:
        finder = getattr(self._grimoire, "find_tools_by_intent", None)
        if not callable(finder):
            return []

        available_tools = _enabled_tool_names(self._plugin_registry)
        if not available_tools:
            return []

        kwargs: dict[str, Any] = {
            "top_k": max(self.config.top_k * 3, self.config.top_k),
            "tags": self.config.tags or None,
            "max_risk": self.config.max_tool_risk,
            "include_requires_approval": self.config.include_requires_approval,
        }
        raw = finder(query, **kwargs)
        matches = await raw if inspect.isawaitable(raw) else raw

        recommendations: list[ProceduralToolRecommendation] = []
        for match in list(matches or []):
            recommendation = _tool_recommendation(match, available_tools)
            if recommendation is None:
                continue
            if not recommendation.available_in_wairu:
                continue
            recommendations.append(recommendation)

        return sorted(recommendations, key=lambda item: (-item.score, item.rune_id))[
            : self.config.top_k
        ]


def _spell_recommendation(match: Any) -> ProceduralSpellRecommendation | None:
    spell = getattr(match, "spell", None)
    if spell is None:
        return None

    spell_id = str(getattr(spell, "id", "") or "")
    if not spell_id:
        return None

    return ProceduralSpellRecommendation(
        spell_id=spell_id,
        name=str(getattr(spell, "name", "") or spell_id),
        version=str(getattr(spell, "version", "") or ""),
        description=str(getattr(spell, "description", "") or ""),
        score=_as_float(getattr(match, "score", 0.0)),
        highlight=str(getattr(match, "highlight", "") or ""),
        tags=tuple(_as_str_list(getattr(spell, "tags", []))),
        required_variables=tuple(_spell_required_variables(spell)),
        suggested_runes=tuple(_as_str_list(getattr(spell, "suggests_runes", []))),
    )


def _tool_recommendation(
    match: Any,
    available_tools: set[str],
) -> ProceduralToolRecommendation | None:
    rune = getattr(match, "rune", None)
    command = getattr(match, "command", None)
    if rune is None or command is None:
        return None

    rune_id = str(getattr(rune, "id", "") or "")
    command_name = str(getattr(command, "name", "") or "")
    if not rune_id or not command_name:
        return None

    mappings = getattr(rune, "mappings", {}) or {}
    tool_name = str(mappings.get("wairu.tool") or command_name)
    risk_level = _risk_value(getattr(command, "risk_level", None)) or _risk_value(
        getattr(rune, "risk_level", None)
    )

    return ProceduralToolRecommendation(
        rune_id=rune_id,
        rune_name=str(getattr(rune, "name", "") or rune_id),
        command_name=command_name,
        tool_name=tool_name,
        description=str(
            getattr(command, "summary", None) or getattr(rune, "description", None) or ""
        ),
        score=_as_float(getattr(match, "score", 0.0)),
        highlight=str(getattr(match, "highlight", "") or ""),
        risk_level=risk_level or "low",
        requires_approval=bool(
            getattr(command, "requires_approval", False)
            or getattr(rune, "requires_approval", False)
        ),
        permissions=tuple(_enum_values(getattr(rune, "permissions", []))),
        tags=tuple(_as_str_list(getattr(rune, "tags", []))),
        execution_target=str(getattr(command, "execution_target", "") or ""),
        available_in_wairu=tool_name in available_tools,
    )


def _enabled_tool_names(plugin_registry: Any) -> set[str]:
    if plugin_registry is None:
        return set()

    tools: list[Any] = []
    get_all_tools = getattr(plugin_registry, "get_all_tools", None)
    if callable(get_all_tools):
        try:
            tools = list(get_all_tools() or [])
        except Exception:
            tools = []
    elif callable(getattr(plugin_registry, "get_enabled", None)):
        for plugin in list(plugin_registry.get_enabled() or []):
            try:
                tools.extend(plugin.get_tools() or [])
            except Exception:
                continue

    return {str(getattr(tool, "name", "")) for tool in tools if getattr(tool, "name", "")}


def _spell_required_variables(spell: Any) -> list[str]:
    required_variables = getattr(spell, "required_variables", None)
    if callable(required_variables):
        try:
            variables = required_variables()
            if isinstance(variables, dict):
                return [str(name) for name in variables.keys()]
        except Exception:
            return []

    variables = getattr(spell, "variables", {})
    if not isinstance(variables, dict):
        return []
    names: list[str] = []
    for name, spec in variables.items():
        if bool(getattr(spec, "required", False)) and getattr(spec, "default", None) is None:
            names.append(str(name))
    return names


def _risk_value(value: Any) -> str:
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _enum_values(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(getattr(item, "value", item)) for item in values]


def _as_int(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list | tuple | set):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def _one_line(value: str, limit: int) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "..."


__all__ = [
    "GrimoireProceduralSelectionConfig",
    "GrimoireProceduralSelector",
    "ProceduralSelection",
    "ProceduralSpellRecommendation",
    "ProceduralToolRecommendation",
]
