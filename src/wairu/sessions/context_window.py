# src/wairu/sessions/context_window.py
"""
Context Window — bounds what the lite loop replays per iteration (C-1).

The default lite loop (``ToolDispatcher`` → ``LLMCore.chat``) previously
relied on llmcore replaying the **full** stored session history every
iteration, so prompt tokens grew unboundedly until they hit the model's
context window (the P1 context explosion).  This module provides the
sliding-window policy and builder used by the dispatcher to keep the
replayed history bounded:

- :class:`ContextWindowPolicy` — the ``[wairu.context]`` config knobs
  (``max_history_turns``, ``max_history_tokens``, ``max_context_tokens``).
- :func:`build_history_window` — selects the most recent contiguous turns
  that fit both caps and reports how many older turns were elided.
- :func:`elision_marker` — the single marker line that replaces elided
  content (e.g. ``"[12 older turns elided]"``).

Token counting reuses ``llmcore.tokens.count_tokens`` (tiktoken when
available, deterministic estimate otherwise) — no wairu-side tokenizer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# (role, content) conversation turn as tracked by the dispatcher.
HistoryTurn = tuple[str, str]

_ELISION_MARKER_TEMPLATE = "[{count} older turns elided]"


def elision_marker(count: int) -> str:
    """Return the marker line summarising ``count`` elided older turns."""
    return _ELISION_MARKER_TEMPLATE.format(count=count)


def count_text_tokens(text: str, model: str | None = None) -> int:
    """Count tokens via ``llmcore.tokens.count_tokens`` (lazy import)."""
    from llmcore.tokens import count_tokens

    return count_tokens(text, model=model)


def declared_output_token_parameter(provider: Any, model: str) -> str | None:
    """Find the output limit spelling advertised by this adapter and model."""
    supported = getattr(provider, "get_supported_parameters", None)
    if not callable(supported):
        return None
    parameters = supported(model)
    return next((name for name in ("max_tokens", "max_completion_tokens", "max_output_tokens") if name in parameters), None)


@dataclass(frozen=True)
class ContextWindowPolicy:
    """Caps for the lite-loop sliding context window (``[wairu.context]``).

    Attributes:
        max_history_turns: Maximum number of recent turns replayed per
            iteration.  ``<= 0`` means "no turn cap".
        max_history_tokens: Maximum tokens of replayed history per
            iteration.  ``<= 0`` means "no token cap".
        max_context_tokens: Absolute cap on the prompt payload wairu
            assembles per call (system prompt + replayed history + current
            message).  The history budget shrinks so the total stays under
            this cap.  ``<= 0`` disables the absolute cap.
    """

    max_history_turns: int = 40
    max_history_tokens: int = 24000
    max_context_tokens: int = 32000

    @classmethod
    def from_config(cls, section: Any) -> "ContextWindowPolicy | None":
        """Build a policy from a ``[wairu.context]`` config section.

        Returns ``None`` (windowing disabled — legacy unbounded replay)
        when ``enabled = false`` or when every cap is ``<= 0``.  Missing
        or malformed keys fall back to the dataclass defaults.
        """
        if not isinstance(section, dict):
            section = {}

        if not bool(section.get("enabled", True)):
            return None

        defaults = cls()
        policy = cls(
            max_history_turns=_coerce_int(
                section.get("max_history_turns"), defaults.max_history_turns
            ),
            max_history_tokens=_coerce_int(
                section.get("max_history_tokens"), defaults.max_history_tokens
            ),
            max_context_tokens=_coerce_int(
                section.get("max_context_tokens"), defaults.max_context_tokens
            ),
        )
        if (
            policy.max_history_turns <= 0
            and policy.max_history_tokens <= 0
            and policy.max_context_tokens <= 0
        ):
            return None
        return policy

    def history_token_budget(self, reserved_tokens: int = 0) -> int | None:
        """Effective token budget for replayed history.

        ``reserved_tokens`` is the footprint of the non-history parts of
        the prompt (system prompt + current message); when
        ``max_context_tokens`` is set, the history budget shrinks so the
        assembled payload stays under the absolute cap.

        Returns ``None`` when no token cap applies.
        """
        budgets = []
        if self.max_history_tokens > 0:
            budgets.append(self.max_history_tokens)
        if self.max_context_tokens > 0:
            budgets.append(max(0, self.max_context_tokens - max(0, reserved_tokens)))
        return min(budgets) if budgets else None


def build_history_window(
    turns: list[HistoryTurn],
    policy: ContextWindowPolicy,
    *,
    model: str | None = None,
    reserved_tokens: int = 0,
) -> tuple[list[HistoryTurn], int]:
    """Select the most recent contiguous turns that fit the policy caps.

    Walks the history from newest to oldest, keeping turns while both the
    turn cap and the token budget hold.  Selection stops at the first turn
    that does not fit, so the kept window is always a contiguous suffix
    (no mid-conversation holes).

    Args:
        turns: Full ``(role, content)`` history, oldest first.
        policy: The window caps.
        model: Optional model name for token counting.
        reserved_tokens: Non-history prompt footprint counted against
            ``policy.max_context_tokens`` (see
            :meth:`ContextWindowPolicy.history_token_budget`).

    Returns:
        ``(kept_turns, elided_count)`` — kept turns oldest first, and how
        many older turns were left out.
    """
    if not turns:
        return [], 0

    token_budget = policy.history_token_budget(reserved_tokens)
    turn_cap = policy.max_history_turns if policy.max_history_turns > 0 else None

    kept: list[HistoryTurn] = []
    used_tokens = 0
    for turn in reversed(turns):
        if turn_cap is not None and len(kept) >= turn_cap:
            break
        if token_budget is not None:
            turn_tokens = count_text_tokens(turn[1], model=model)
            if used_tokens + turn_tokens > token_budget:
                break
            used_tokens += turn_tokens
        kept.append(turn)

    kept.reverse()
    return kept, len(turns) - len(kept)


def _coerce_int(value: Any, default: int) -> int:
    """Coerce a config value to int, falling back to ``default``."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


__all__ = [
    "ContextWindowPolicy",
    "HistoryTurn",
    "build_history_window",
    "count_text_tokens",
    "declared_output_token_parameter",
    "elision_marker",
]
