# src/wairu/solvers/summarizer.py
"""
DDS-03 Objective-Aware Summarizer (C-2).

Executes ``kind == "summarize"`` plan steps for the lite-loop solvers.
:class:`DefaultObjectiveAwareSummarizer` delegates to llmcore's compression
API (``llmcore.context.compression.ContextCompressor``) with a
``SummaryObjective`` derived from the current goal, and degrades gracefully:

- **llmcore missing** → a dependency-free truncation fallback (one warning).
- **No LLM provider** → llmcore's abstractive strategy falls back to its
  extractive (heuristic, zero-cost) strategy on its own; passing an
  ``llm_summarizer`` upgrades it to true LLM summarization.

Standing decision (plan §5.1 / C-2):
    DDS-03 summarize-as-plannable-step lives in the **lite-solver path** —
    the proactive/hybrid solvers insert and execute summarize steps between
    plan steps.  The Darwin engine does NOT use this machinery; its
    PERCEIVE-phase context budget covers observation compression there.
    If/when F4 makes Darwin the default engine, the solvers (and DDS-03
    with them) survive as the explicit lite fallback path.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from wairu.solvers.base import PlanStep, SolverState, SummarizePolicy

logger = logging.getLogger(__name__)

_VALID_STRATEGIES = {"truncation", "extractive", "abstractive"}

_FALLBACK_MARKER = "\n[... observation truncated (llmcore compression unavailable) ...]"


class ObjectiveAwareSummarizer(Protocol):
    """Protocol for solver-facing objective-aware summarizers."""

    async def summarize(
        self,
        text: str,
        *,
        objective: dict[str, Any] | None = None,
        strategy: str = "abstractive",
        max_tokens: int = 2_000,
    ) -> str: ...


class DefaultObjectiveAwareSummarizer:
    """Summarize observation text via llmcore compression, degrading safely.

    Args:
        llm_summarizer: Optional object satisfying llmcore's
            ``LLMSummarizer`` protocol (``async summarize(text, max_tokens)``).
            Without it, the abstractive strategy degrades to llmcore's
            extractive strategy (heuristic sentence extraction, no LLM cost).
        preserve_top_n: Number of leading ``---``-delimited sections kept
            verbatim by the compressor.  Observations are usually a single
            unstructured blob, so the default is 0 (compress everything).
    """

    def __init__(
        self,
        llm_summarizer: Any | None = None,
        preserve_top_n: int = 0,
    ) -> None:
        self._llm_summarizer = llm_summarizer
        self._preserve_top_n = preserve_top_n
        self._warned_fallback = False

    async def summarize(
        self,
        text: str,
        *,
        objective: dict[str, Any] | None = None,
        strategy: str = "abstractive",
        max_tokens: int = 2_000,
    ) -> str:
        """Compress ``text`` to ~``max_tokens`` honoring ``objective``."""
        if not text:
            return ""
        max_tokens = max(1, int(max_tokens))
        if strategy not in _VALID_STRATEGIES:
            logger.debug("Unknown summarizer strategy %r — using 'extractive'", strategy)
            strategy = "extractive"

        compression = _load_llmcore_compression()
        if compression is None:
            self._warn_fallback("llmcore is not installed")
            return _truncate_by_tokens(text, max_tokens)

        compressor_cls, objective_cls = compression
        try:
            compressor = compressor_cls(
                strategy=strategy,
                preserve_top_n=self._preserve_top_n,
                llm_summarizer=self._llm_summarizer,
            )
            result = await compressor.compress(
                content=text,
                target_tokens=max_tokens,
                summary_objective=objective_cls.from_value(objective),
            )
            return result.content
        except Exception as exc:
            self._warn_fallback(f"llmcore compression failed: {exc}")
            return _truncate_by_tokens(text, max_tokens)

    def _warn_fallback(self, reason: str) -> None:
        """Warn once per summarizer instance about degraded operation."""
        if self._warned_fallback:
            logger.debug("Summarizer fallback (again): %s", reason)
            return
        self._warned_fallback = True
        logger.warning(
            "DDS-03 summarizer degraded to truncation fallback: %s",
            reason,
        )


# ---------------------------------------------------------------------------
# Objective derivation
# ---------------------------------------------------------------------------


def derive_objective_from_goal(
    state: SolverState,
    next_step: PlanStep,
    policy: SummarizePolicy,
) -> dict[str, Any]:
    """Build a goal-aware ``SummaryObjective`` dict for a summarize step.

    Matches the shape ``SolverState.maybe_insert_summarize_step`` uses for
    its default objective, but preserves facts relevant to the session goal
    so an objective-aware (abstractive) summarizer keeps what the next plan
    step actually needs.
    """
    return {
        "purpose": f"enable next step: {next_step.description}",
        "preserve": [
            f"facts, values, and findings relevant to the goal: {state.goal}",
            "errors, warnings, file paths, identifiers, and concrete numbers",
        ],
        "drop": ["duplicated log lines", "boilerplate", "decorative formatting"],
        "target_audience": f"plan_step_{next_step.index + 1}",
        "max_tokens": policy.summary_max_tokens,
    }


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------


def observation_text_from_result(result: dict[str, Any]) -> str:
    """Assemble the iteration's observation text from a result dict.

    Concatenates executed-tool outputs (the dominant source of context
    growth in the lite loop) followed by the model's response text.
    """
    parts: list[str] = []
    tools_executed = result.get("tools_executed") or []
    if isinstance(tools_executed, list):
        for record in tools_executed:
            if not isinstance(record, dict):
                continue
            name = record.get("tool_name", "tool")
            payload = record.get("result")
            error = record.get("error")
            if payload is not None:
                payload_text = payload if isinstance(payload, str) else str(payload)
                parts.append(f"[{name}]\n{payload_text}")
            elif error:
                parts.append(f"[{name}] error: {error}")
    response = result.get("response")
    if isinstance(response, str) and response:
        parts.append(response)
    return "\n\n".join(parts)


def estimate_tokens(text: str) -> int:
    """Estimate token count, preferring llmcore's counter when available."""
    if not text:
        return 0
    try:
        from llmcore.tokens import count_tokens

        return count_tokens(text)
    except Exception:
        # ~4 chars/token — the standard offline estimate.
        return max(1, len(text) // 4)


def _truncate_by_tokens(text: str, max_tokens: int) -> str:
    """Dependency-free head-truncation to ~``max_tokens`` (4 chars/token)."""
    max_chars = max(1, max_tokens * 4)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + _FALLBACK_MARKER


def _load_llmcore_compression() -> tuple[type, type] | None:
    """Return ``(ContextCompressor, SummaryObjective)`` or None if missing."""
    try:
        from llmcore.context.compression import ContextCompressor, SummaryObjective
    except ImportError:
        return None
    return ContextCompressor, SummaryObjective


__all__ = [
    "DefaultObjectiveAwareSummarizer",
    "ObjectiveAwareSummarizer",
    "derive_objective_from_goal",
    "estimate_tokens",
    "observation_text_from_result",
]
