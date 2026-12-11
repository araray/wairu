# src/wairu/router.py
"""
Smart model router (F5 MVP): heuristic goal classification → model tier.

Maps each user turn (REPL) or goal (fly) to a model tier using llmcore's
:class:`~llmcore.agents.cognitive.goal_classifier.GoalClassifier` — the
pure-heuristic ``classify()`` path only (regex patterns + length fallback,
never an extra LLM call) — then resolves the suggested tier
(``fast``/``balanced``/``capable``) against the user's
``[wairu.model_tiers]`` config to a concrete ``(provider, model)`` pair.

Everything is conservative by default:

* ``[wairu.router] enabled`` defaults to ``false`` — no routing at all.
* An empty/missing ``[wairu.model_tiers]`` section makes the feature
  unavailable even when enabled (one debug log, no behavior change).
* A tier without a configured target, a classification error, or a missing
  llmcore classifier all degrade to "no decision" → the caller keeps its
  current default model.
* Callers must never route when the user explicitly passed ``--model``
  (``--model auto`` is the explicit opt-in instead — see
  :func:`is_auto_model`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Recognized tier names (the values GoalClassifier can suggest).
TIER_NAMES = ("fast", "balanced", "capable")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def is_auto_model(model: Optional[str]) -> bool:
    """Whether a CLI ``--model`` value is the ``auto`` routing sentinel."""
    return model is not None and model.strip().lower() == "auto"


@dataclass(frozen=True)
class TierTarget:
    """One ``[wairu.model_tiers]`` entry: the (provider, model) for a tier."""

    provider: str
    model: str


@dataclass(frozen=True)
class RouteDecision:
    """Outcome of routing one message/goal to a configured model tier.

    Attributes:
        complexity: The classified goal complexity (``trivial``/``simple``/
            ``moderate``/``complex``/``ambiguous``).
        tier: The chosen tier name (``fast``/``balanced``/``capable``).
        provider: Provider name from the tier's config entry.
        model: Model name from the tier's config entry.
    """

    complexity: str
    tier: str
    provider: str
    model: str

    @property
    def note(self) -> str:
        """One-line human-readable routing note for subtle UI display."""
        return f"routed: {self.complexity} → {self.tier} ({self.provider}/{self.model})"


class SmartRouter:
    """Heuristic goal-complexity router over the ``[wairu.model_tiers]`` map.

    The llmcore classifier is imported and constructed lazily on first use;
    when llmcore (or the classifier module) is unavailable the router
    degrades to "never routes" with a single debug log.

    Args:
        tiers: Mapping of tier name → :class:`TierTarget`.  Empty mapping →
            the router is :attr:`available` = ``False`` and never routes.
        enabled: Initial enabled state (the ``[wairu.router] enabled`` gate).
            Mutable at runtime — the REPL ``/model auto`` command toggles it.
    """

    def __init__(
        self,
        tiers: Optional[dict[str, TierTarget]] = None,
        *,
        enabled: bool = False,
    ) -> None:
        self._tiers: dict[str, TierTarget] = dict(tiers or {})
        self.enabled = bool(enabled)
        self._classifier: Any = None
        self._classifier_init_failed = False
        # One debug log per unseen/unconfigured tier (graceful, not chatty).
        self._missing_tier_logged: set[str] = set()
        # F7: an active persona can force a specific tier for every turn,
        # bypassing classification (but still needing a configured target).
        # None = no override (classification decides).
        self._tier_override: Optional[str] = None

    @property
    def available(self) -> bool:
        """Whether any tier target is configured (feature usable at all)."""
        return bool(self._tiers)

    def tier_target(self, tier: str) -> Optional[TierTarget]:
        """The configured target for ``tier``, or ``None``."""
        return self._tiers.get(tier)

    @property
    def tier_override(self) -> Optional[str]:
        """The active persona tier override, or ``None`` (F7)."""
        return self._tier_override

    def set_tier_override(self, tier: Optional[str]) -> None:
        """Force every turn to a specific tier (F7 persona), or clear it.

        Args:
            tier: A tier name (``fast``/``balanced``/``capable``) to force,
                or ``None`` to restore classification-based routing.  A tier
                without a configured ``[wairu.model_tiers]`` target simply
                never routes (logged once) — the override degrades to the
                current default model, it does not error.
        """
        self._tier_override = tier or None

    def classify(self, text: str) -> Optional[Any]:
        """Classify ``text`` with the heuristic-only GoalClassifier.

        Returns:
            The llmcore ``GoalClassification`` (complexity, intent,
            ``suggested_model_tier``, …), or ``None`` when the classifier is
            unavailable or classification raised (logged at debug level —
            callers fall back to the current default model).
        """
        classifier = self._get_classifier()
        if classifier is None:
            return None
        try:
            return classifier.classify(text)
        except Exception as e:
            logger.debug("Goal classification failed: %s", e)
            return None

    def route(self, text: str) -> Optional[RouteDecision]:
        """Route ``text`` to a configured tier target.

        Returns:
            A :class:`RouteDecision` when the router is enabled, the
            classification succeeded, AND the suggested tier has a configured
            ``[wairu.model_tiers]`` target; ``None`` in every other case
            (caller keeps its current model).

            When a persona :meth:`tier_override <set_tier_override>` is active
            it short-circuits classification: the forced tier is used directly
            (bypassing the ``enabled`` gate) whenever it has a configured
            target.
        """
        if not self._tiers:
            return None
        if self._tier_override is not None:
            return self._route_tier(self._tier_override, complexity="persona")
        if not self.enabled:
            return None
        classification = self.classify(text)
        if classification is None:
            return None
        tier = _enum_value(getattr(classification, "suggested_model_tier", None))
        complexity = _enum_value(getattr(classification, "complexity", None)) or "unknown"
        return self._route_tier(tier, complexity=complexity)

    def _route_tier(self, tier: str, *, complexity: str) -> Optional[RouteDecision]:
        """Resolve one tier name to a :class:`RouteDecision`, or ``None``.

        Shared by the classification path and the persona tier-override path:
        a tier without a configured ``[wairu.model_tiers]`` target yields
        ``None`` (logged once per tier).
        """
        target = self._tiers.get(tier)
        if target is None:
            if tier not in self._missing_tier_logged:
                self._missing_tier_logged.add(tier)
                logger.debug(
                    "Router: no [wairu.model_tiers] entry for tier %r — not routing", tier
                )
            return None
        return RouteDecision(
            complexity=complexity,
            tier=tier,
            provider=target.provider,
            model=target.model,
        )

    def _get_classifier(self) -> Any:
        """Lazily build the heuristic GoalClassifier (never raises)."""
        if self._classifier is not None or self._classifier_init_failed:
            return self._classifier
        try:
            from llmcore.agents.cognitive.goal_classifier import GoalClassifier

            # MVP: heuristic path only — use_llm_fallback=False guarantees
            # classify() is pure regex/length matching, no extra LLM calls.
            self._classifier = GoalClassifier(use_llm_fallback=False)
        except Exception as e:
            self._classifier_init_failed = True
            logger.debug("GoalClassifier unavailable — routing disabled: %s", e)
        return self._classifier


def _enum_value(value: Any) -> str:
    """String value of a (possibly enum) attribute; empty string when unset."""
    return str(getattr(value, "value", value) or "")


def load_tier_targets(config: Any) -> dict[str, TierTarget]:
    """Parse ``[wairu.model_tiers]`` into tier name → :class:`TierTarget`.

    Only the recognized :data:`TIER_NAMES` are read.  Entries that are not
    tables or that lack a non-empty ``provider`` or ``model`` are skipped
    with a debug log — a broken tier entry must never break a session.

    Args:
        config: The merged config dict (``{"wairu": {"model_tiers": …}}``).

    Returns:
        Mapping of valid tier targets (empty → feature unavailable).
    """
    section = _wairu_subsection(config, "model_tiers")
    tiers: dict[str, TierTarget] = {}
    for name in TIER_NAMES:
        entry = section.get(name)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            logger.debug("Router tier %r ignored: expected a table, got %r", name, entry)
            continue
        provider = str(entry.get("provider", "") or "").strip()
        model = str(entry.get("model", "") or "").strip()
        if not provider or not model:
            logger.debug(
                "Router tier %r ignored: both provider and model are required", name
            )
            continue
        tiers[name] = TierTarget(provider=provider, model=model)
    return tiers


def build_router(config: Any, *, enabled_override: Optional[bool] = None) -> SmartRouter:
    """Build a :class:`SmartRouter` from the merged wairu config dict.

    Never raises: any malformed config degrades to a disabled/unavailable
    router.

    Args:
        config: The merged config dict.
        enabled_override: Force the enabled state regardless of the
            ``[wairu.router] enabled`` key (``--model auto`` passes ``True``;
            an explicit ``--model NAME`` passes ``False``).  ``None`` uses
            the config value (default ``false``).

    Returns:
        The configured router (possibly disabled and/or unavailable).
    """
    tiers = load_tier_targets(config)
    router_section = _wairu_subsection(config, "router")
    enabled = bool(router_section.get("enabled", False))
    if enabled_override is not None:
        enabled = bool(enabled_override)
    if enabled and not tiers:
        logger.debug(
            "Router enabled but [wairu.model_tiers] has no valid entries — "
            "routing unavailable"
        )
    return SmartRouter(tiers, enabled=enabled)


def _wairu_subsection(config: Any, name: str) -> dict[str, Any]:
    """Safely fetch ``config["wairu"][name]`` as a dict (``{}`` fallback)."""
    if not isinstance(config, dict):
        return {}
    wairu_section = config.get("wairu", {})
    if not isinstance(wairu_section, dict):
        return {}
    section = wairu_section.get(name, {})
    return section if isinstance(section, dict) else {}


__all__ = [
    "TIER_NAMES",
    "RouteDecision",
    "SmartRouter",
    "TierTarget",
    "build_router",
    "is_auto_model",
    "load_tier_targets",
]
