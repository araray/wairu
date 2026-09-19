# src/wairu/sessions/moderation.py
"""
Moderation guard: the wairu-side wrapper of llmcore's moderation gateway (SF-1).

The heavy lifting lives in :mod:`llmcore.moderation` — a
:class:`~llmcore.moderation.ModerationGateway` (stage 1: raw per-category
scores) and a :class:`~llmcore.moderation.ModerationPolicy` (stage 2:
thresholds → allow/warn/block). This module is the thin adapter the
:class:`~wairu.sessions.tool_dispatch.ToolDispatcher` holds: it pairs a
gateway with a policy and exposes one ``check`` per surface, delegating to
the llmcore :func:`~llmcore.moderation.moderate` helper so the **fail-safe**
guarantee (enabled + gateway error ⇒ BLOCK) is preserved end-to-end.

The gateway/policy are built from the ``[wairu.moderation]`` config section
(see ``default_config.toml``). Moderation is **OFF by default**:
:func:`build_moderation_guard` returns ``None`` when the section is disabled
or absent, and the dispatcher then runs the byte-identical no-moderation
path. Construction failures while *enabled* propagate (matching llmcore's
factory contract) — a requested safety net is never silently dropped.

References:
    - IMPROVEMENT_PLAN_2026-07.md Section 5.5 (SF-1 moderation gateway)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

__all__ = ["ModerationGuard", "build_moderation_guard"]


class ModerationGuard:
    """Pairs an llmcore moderation gateway with a policy for the dispatcher.

    Holds the ``(gateway, policy)`` pair built from ``[wairu.moderation]`` and
    offers a single :meth:`check` coroutine per surface (``"input"``,
    ``"output"``, ...). Every check is routed through llmcore's
    :func:`~llmcore.moderation.moderate` helper, which turns a raw gateway
    verdict into a :class:`~llmcore.moderation.ModerationDecision` and — the
    fail-safe seam — converts any gateway exception into a BLOCK decision when
    the policy is fail-safe (the default). This class deliberately adds **no**
    try/except of its own: swallowing a gateway error here would defeat the
    fail-safe guarantee.
    """

    def __init__(self, gateway: Any, policy: Any) -> None:
        self._gateway = gateway
        self._policy = policy

    async def check(self, text: str, *, context: str) -> Any:
        """Moderate *text* and return the llmcore ``ModerationDecision``.

        Args:
            text: The content to classify (already known to be non-empty by
                the caller — empty input is not worth a gateway round-trip).
            context: Surface tag echoed into the decision and the spine event
                (``"input"``, ``"output"``, ...).

        Returns:
            The policy's :class:`~llmcore.moderation.ModerationDecision`.
            ``decision.allowed`` is ``False`` for a BLOCK (including the
            fail-safe block on a gateway error).
        """
        from llmcore.moderation import moderate

        return await moderate(self._gateway, self._policy, text, context=context)


def build_moderation_guard(section: Any) -> Optional[ModerationGuard]:
    """Build a :class:`ModerationGuard` from ``[wairu.moderation]``, or ``None``.

    The section is passed straight through to llmcore's
    :func:`~llmcore.moderation.build_moderation_gateway` and
    :func:`~llmcore.moderation.build_moderation_policy`. Because wairu nests
    the settings under ``[wairu.moderation]``, callers pass the already-
    extracted section dict (not the whole config) — llmcore treats a section
    without a nested ``moderation`` key as the section itself.

    Args:
        section: The ``[wairu.moderation]`` config section (dict-like), or
            ``None``/``{}`` for the default (disabled).

    Returns:
        A guard when moderation is enabled and constructible; ``None`` when
        disabled or absent (the byte-identical no-moderation path).

    Raises:
        Exception: Propagated from llmcore's factory when moderation is
            *enabled* but the gateway cannot be built (unknown provider,
            missing SDK, missing API key). A requested safety net is never
            silently disabled — this surfaces as a loud configuration error.
    """
    from llmcore.moderation import build_moderation_gateway, build_moderation_policy

    gateway = build_moderation_gateway(section)
    if gateway is None:
        return None
    policy = build_moderation_policy(section)
    logger.info("Moderation enabled ([wairu.moderation]); dispatcher pre/post checks active.")
    return ModerationGuard(gateway, policy)
