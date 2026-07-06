# src/wairu/personas.py
"""
Personas & profiles (F7): named bundles of system prompt, model tier, and
toolset that shape how Wairu behaves for a turn or a whole session.

A :class:`PersonaProfile` is resolved by name with a strict precedence:

1. A ``[wairu.personas.<name>]`` config profile (wairu owns the definition).
2. Otherwise an llmcore builtin persona of the same id
   (``assistant``/``analyst``/``developer``/``researcher``/``creative``),
   wrapped via :meth:`PersonaManager.apply_persona_to_prompt`.
3. Otherwise :class:`~wairu.exceptions.PersonaError` carrying the list of
   available names.

Personas are **off by default**: ``[wairu.persona] default = ""`` selects no
persona, and nothing about a session changes until one is applied.

Three levers a resolved profile can pull (all optional, all conservative):

* ``system_prompt`` / ``grimoire_spell`` — an overlay section injected into
  the prompt builder (grimoire rendered only when ``[wairu.grimoire]`` is
  enabled; otherwise it degrades to ``system_prompt``/none with a warning).
* ``tier`` — an F5 model-tier override (``fast``/``balanced``/``capable``)
  routed through the existing ``[wairu.model_tiers]`` map.
* ``tool_allow`` — a tool allowlist enforced by the dispatcher as a security
  boundary (hidden from advertisement *and* blocked at execution).

The Darwin engine additionally receives ``llmcore_persona`` — the builtin
persona id (set when a profile resolves from, or explicitly names, an llmcore
builtin) — so its cognitive cycle applies the matching persona config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from wairu.exceptions import PersonaError

logger = logging.getLogger(__name__)

#: Model-tier keys recognised for the F5 router override (mirrors
#: :data:`wairu.router.TIER_NAMES`).
VALID_TIERS = ("fast", "balanced", "capable")


@dataclass(frozen=True)
class PersonaProfile:
    """A resolved persona: prompt overlay, model tier, and tool allowlist.

    Attributes:
        name: The persona's canonical name (the resolution key).
        description: Human-readable one-liner for ``/persona list``.
        system_prompt: Optional prompt overlay text.  Used when no grimoire
            spell renders (or grimoire is disabled).
        grimoire_spell: Optional grimoire spell id rendered into the overlay
            when ``[wairu.grimoire]`` is enabled; degrades to
            ``system_prompt``/none otherwise.
        tier: Optional F5 model-tier key (``fast``/``balanced``/``capable``)
            forcing routing to that tier's configured model while active.
        tool_allow: Optional tool allowlist — ``None`` means *all* tools are
            allowed; a list (possibly empty = deny all) restricts the tools
            visible to and callable by the model.
        llmcore_persona: Optional llmcore builtin persona id passed to the
            Darwin cognitive cycle; ``None`` for a purely wairu-defined
            profile with no builtin mapping.
    """

    name: str
    description: str = ""
    system_prompt: Optional[str] = None
    grimoire_spell: Optional[str] = None
    tier: Optional[str] = None
    tool_allow: Optional[list[str]] = None
    llmcore_persona: Optional[str] = None


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def _opt_str(value: Any) -> Optional[str]:
    """Stripped string value, or ``None`` for missing/blank values."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_tool_allow(value: Any, *, persona: str) -> Optional[list[str]]:
    """Parse a ``tool_allow`` value into a list of tool names, or ``None``.

    ``None`` (key absent) means *all tools allowed*.  A list — or a
    comma/whitespace-separated string — yields the explicit allowlist
    (an empty result is a valid "deny all").  Any other type is ignored
    (treated as "no restriction") with a warning.
    """
    if value is None:
        return None
    if isinstance(value, str):
        items = [part.strip() for part in value.replace(",", " ").split()]
        return [item for item in items if item]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    logger.warning(
        "Persona %r: ignoring tool_allow of unsupported type %s (expected a list)",
        persona,
        type(value).__name__,
    )
    return None


def parse_persona_profile(name: str, section: Any) -> PersonaProfile:
    """Build a :class:`PersonaProfile` from a ``[wairu.personas.<name>]`` table.

    Args:
        name: The persona name (the config sub-table key).
        section: The parsed TOML table for this persona.

    Returns:
        The parsed profile.

    Raises:
        PersonaError: If ``section`` is not a table.
    """
    if not isinstance(section, dict):
        raise PersonaError(
            f"Persona profile {name!r} must be a table", persona_name=name
        )
    tier = _opt_str(section.get("tier"))
    if tier is not None:
        tier = tier.lower()
        if tier not in VALID_TIERS:
            logger.warning(
                "Persona %r: ignoring unknown tier %r (valid: %s)",
                name,
                tier,
                ", ".join(VALID_TIERS),
            )
            tier = None
    return PersonaProfile(
        name=name,
        description=str(section.get("description", "") or ""),
        system_prompt=_opt_str(section.get("system_prompt")),
        grimoire_spell=_opt_str(section.get("grimoire_spell")),
        tier=tier,
        tool_allow=_parse_tool_allow(section.get("tool_allow"), persona=name),
        llmcore_persona=_opt_str(section.get("llmcore_persona")),
    )


def _wairu_subsection(config: Any, name: str) -> dict[str, Any]:
    """Safely fetch ``config["wairu"][name]`` as a dict (``{}`` fallback)."""
    if not isinstance(config, dict):
        return {}
    wairu_section = config.get("wairu", {})
    if not isinstance(wairu_section, dict):
        return {}
    section = wairu_section.get(name, {})
    return section if isinstance(section, dict) else {}


def load_persona_profiles(config: Any) -> dict[str, PersonaProfile]:
    """Parse every ``[wairu.personas.<name>]`` profile from the config dict.

    A malformed individual profile is skipped with a warning rather than
    breaking the session; the remaining profiles still load.

    Args:
        config: The merged config dict (``{"wairu": {"personas": {...}}}``).

    Returns:
        Mapping of persona name → :class:`PersonaProfile`.
    """
    section = _wairu_subsection(config, "personas")
    profiles: dict[str, PersonaProfile] = {}
    for name, entry in section.items():
        if not isinstance(entry, dict):
            logger.debug("Persona %r ignored: expected a table, got %r", name, entry)
            continue
        try:
            profiles[str(name)] = parse_persona_profile(str(name), entry)
        except PersonaError as exc:
            logger.warning("Skipping invalid persona profile %r: %s", name, exc)
    return profiles


def default_persona_name(config: Any) -> str:
    """The configured default persona (``[wairu.persona] default``, ``""``=off)."""
    section = _wairu_subsection(config, "persona")
    return str(section.get("default", "") or "").strip()


# ---------------------------------------------------------------------------
# llmcore builtin bridge
# ---------------------------------------------------------------------------


def get_persona_manager() -> Optional[Any]:
    """Construct an llmcore :class:`PersonaManager`, or ``None`` if unavailable.

    Never raises — a missing/broken llmcore degrades to "no builtin personas"
    with a single debug log.
    """
    try:
        from llmcore.agents.persona import PersonaManager

        return PersonaManager()
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.debug("llmcore PersonaManager unavailable: %s", exc)
        return None


def profile_from_builtin(persona: Any, *, persona_manager: Any = None) -> PersonaProfile:
    """Wrap an llmcore builtin :class:`AgentPersona` as a :class:`PersonaProfile`.

    The system prompt overlay is produced via
    :meth:`PersonaManager.apply_persona_to_prompt` (applied to an empty base),
    falling back to :meth:`AgentPersona.get_system_prompt_addition`.  The
    builtin id is recorded as ``llmcore_persona`` so the Darwin path applies
    the matching persona config.
    """
    persona_id = str(getattr(persona, "id", "") or "")
    system_prompt: Optional[str] = None
    apply = getattr(persona_manager, "apply_persona_to_prompt", None)
    if callable(apply):
        try:
            system_prompt = str(apply("", persona) or "").strip() or None
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("apply_persona_to_prompt failed for %r: %s", persona_id, exc)
            system_prompt = None
    if system_prompt is None:
        getter = getattr(persona, "get_system_prompt_addition", None)
        if callable(getter):
            try:
                system_prompt = str(getter() or "").strip() or None
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("get_system_prompt_addition failed for %r: %s", persona_id, exc)
                system_prompt = None
    return PersonaProfile(
        name=persona_id,
        description=str(getattr(persona, "description", "") or ""),
        system_prompt=system_prompt,
        llmcore_persona=persona_id or None,
    )


def list_available_personas(config: Any, *, persona_manager: Any = None) -> list[str]:
    """All resolvable persona names: config profiles first, then builtins.

    Args:
        config: The merged config dict.
        persona_manager: Optional injected llmcore ``PersonaManager`` (tests
            pass a fake); ``None`` builds a real one lazily.
    """
    names = list(load_persona_profiles(config).keys())
    manager = persona_manager if persona_manager is not None else get_persona_manager()
    if manager is not None:
        try:
            for persona in manager.list_personas():
                persona_id = str(getattr(persona, "id", "") or "")
                if persona_id and persona_id not in names:
                    names.append(persona_id)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("PersonaManager.list_personas failed: %s", exc)
    return names


def resolve_persona(
    name: str,
    config: Any,
    *,
    persona_manager: Any = None,
) -> PersonaProfile:
    """Resolve ``name`` to a :class:`PersonaProfile` (config profile > builtin).

    Args:
        name: The persona name to resolve.
        config: The merged config dict.
        persona_manager: Optional injected llmcore ``PersonaManager`` (tests
            pass a fake); ``None`` builds a real one lazily only if needed.

    Returns:
        The resolved profile.

    Raises:
        PersonaError: When ``name`` is blank, or matches neither a config
            profile nor an llmcore builtin (the error carries the available
            names).
    """
    name = (name or "").strip()
    if not name:
        raise PersonaError("No persona name given")

    profiles = load_persona_profiles(config)
    if name in profiles:
        return profiles[name]

    manager = persona_manager if persona_manager is not None else get_persona_manager()
    if manager is not None:
        persona = None
        try:
            persona = manager.get_persona(name)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("PersonaManager.get_persona(%r) failed: %s", name, exc)
        if persona is not None:
            return profile_from_builtin(persona, persona_manager=manager)

    available = list_available_personas(config, persona_manager=manager)
    raise PersonaError(
        f"Unknown persona {name!r}",
        persona_name=name,
        available=available,
    )


# ---------------------------------------------------------------------------
# Prompt overlay rendering
# ---------------------------------------------------------------------------


def render_grimoire_spell(
    grimoire: Any,
    spell_id: str,
    *,
    variables: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Render a grimoire spell into plain overlay text, or ``None`` on failure.

    Args:
        grimoire: A live ``grimoire.Grimoire`` instance (``None`` → no render).
        spell_id: The spell id to conjure.
        variables: Optional template variables.

    Returns:
        The concatenated block text, or ``None`` when grimoire is absent, the
        spell cannot be conjured, or it yields no usable content (warned).
    """
    if grimoire is None or not spell_id:
        return None
    try:
        conjured = grimoire.conjure_spell(spell_id, variables=variables or {})
        messages = conjured.to_messages("raw")
    except Exception as exc:
        logger.warning(
            "Persona grimoire spell %r could not be rendered: %s", spell_id, exc
        )
        return None
    text = "\n\n".join(
        str(msg.get("content", "")).strip()
        for msg in messages
        if str(msg.get("content", "")).strip()
    )
    if not text:
        logger.warning("Persona grimoire spell %r produced no text content", spell_id)
        return None
    return text


def render_persona_prompt_section(
    profile: PersonaProfile,
    *,
    grimoire: Any = None,
) -> str:
    """Render the persona overlay section for the system prompt.

    Grimoire spells render only when a live ``grimoire`` instance is passed
    (``[wairu.grimoire]`` enabled); otherwise the profile degrades to its
    ``system_prompt`` (with a warning that grimoire was requested but off).
    An empty string means "inject nothing".

    Args:
        profile: The active persona profile.
        grimoire: Optional live grimoire instance for spell rendering.

    Returns:
        A delimited overlay block, or ``""`` when the persona contributes no
        prompt content.
    """
    body = ""
    if profile.grimoire_spell:
        if grimoire is not None:
            body = render_grimoire_spell(grimoire, profile.grimoire_spell) or ""
        else:
            logger.warning(
                "Persona %r requests grimoire spell %r but [wairu.grimoire] is not "
                "enabled — falling back to system_prompt/none",
                profile.name,
                profile.grimoire_spell,
            )
    if not body and profile.system_prompt:
        body = profile.system_prompt
    if not body:
        return ""
    return f"--- Persona: {profile.name} ---\n{body}"


__all__ = [
    "VALID_TIERS",
    "PersonaProfile",
    "default_persona_name",
    "get_persona_manager",
    "list_available_personas",
    "load_persona_profiles",
    "parse_persona_profile",
    "profile_from_builtin",
    "render_grimoire_spell",
    "render_persona_prompt_section",
    "resolve_persona",
]
