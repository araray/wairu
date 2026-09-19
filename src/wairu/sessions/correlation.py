# src/wairu/sessions/correlation.py
"""
Correlation-id plumbing onto the llmcore shared event spine (S-3).

Wairu generates one correlation id per logical operation — a ``wairu fly``
iteration or a REPL turn — and activates it on
:mod:`llmcore.shared_events` for the duration of that operation.  Every
event emitted anywhere inside the scope (llmcore observability events,
semantiscan bus events, cost records) then carries the same
``correlation_id``, enabling per-iteration / per-turn attribution.

The llmcore dependency is soft: ``llmcore.shared_events`` is imported
lazily and a failed import (no llmcore, or an llmcore predating the S-3
spine) is cached as "unavailable" — every helper here degrades to a no-op
and wairu behaves exactly as before.

Cost attribution (also S-3, best-effort): :func:`record_attribution`
folds one metered LLM call into a process-shared **in-memory** llmcore
``CostTracker`` (nothing is persisted to disk), but only while a
correlation id is active.  :func:`cost_summary_by_correlation` reads the
per-correlation totals back for the fly completion summary and ``/cost``.

References:
    - IMPROVEMENT_PLAN_2026-07.md Section 5.2 (S-3 federated event spine)
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "correlation_scope",
    "cost_summary_by_correlation",
    "current_correlation_id",
    "new_correlation_id",
    "record_attribution",
]


# ---------------------------------------------------------------------------
# Soft-imported llmcore.shared_events ("the spine")
# ---------------------------------------------------------------------------

#: Sentinel meaning the ``llmcore.shared_events`` import has not been attempted.
_SPINE_UNSET = object()

#: Cached ``llmcore.shared_events`` module; ``None`` when unavailable.
_spine: Any = _SPINE_UNSET


def _get_spine() -> Any:
    """Return ``llmcore.shared_events`` if importable, else ``None``.

    The import is attempted lazily on first use and the result (module or
    ``None``) is cached.  Soft dependency: wairu keeps working against
    environments without llmcore, or with an llmcore too old to provide
    ``shared_events``.
    """
    global _spine
    if _spine is _SPINE_UNSET:
        try:
            from llmcore import shared_events
        except ImportError:
            shared_events = None  # type: ignore[assignment]
        _spine = shared_events
    return _spine


def new_correlation_id(prefix: str = "wairu") -> str:
    """Generate a fresh correlation id with a readable *prefix*.

    Ids are plain strings, so this works with or without llmcore.
    """
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def current_correlation_id() -> str | None:
    """Return the ambient spine correlation id, or ``None``.

    ``None`` means either no scope is active or llmcore's spine is
    unavailable — callers cannot (and need not) distinguish the two.
    """
    spine = _get_spine()
    if spine is None:
        return None
    try:
        return spine.get_correlation_id()
    except Exception as e:  # pragma: no cover — defensive
        logger.debug("Correlation id lookup failed: %s", e)
        return None


@contextmanager
def correlation_scope(correlation_id: str | None = None) -> Iterator[str]:
    """Scope a correlation id onto the llmcore shared event spine (S-3).

    Args:
        correlation_id: Id to activate; a fresh one is generated when
            ``None``.

    Yields:
        The active correlation id.

    When llmcore is missing or predates ``shared_events`` the body still
    runs and the id is still yielded — the scope is then a pure no-op
    wrapper.  The previous spine id (if any) is restored on exit.
    """
    cid = correlation_id if correlation_id is not None else new_correlation_id()
    spine = _get_spine()
    token: Any = None
    if spine is not None:
        try:
            token = spine.set_correlation_id(cid)
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("Correlation context unavailable (no-op scope): %s", e)
            token = None
    try:
        yield cid
    finally:
        if token is not None:
            try:
                spine.reset_correlation_id(token)
            except Exception as e:  # pragma: no cover — defensive
                logger.debug("Correlation context reset failed: %s", e)


# ---------------------------------------------------------------------------
# Best-effort cost attribution (in-memory llmcore CostTracker)
# ---------------------------------------------------------------------------

#: Sentinel meaning the CostTracker construction has not been attempted.
_TRACKER_UNSET = object()

#: Cached attribution CostTracker; ``None`` when unavailable.
_tracker: Any = _TRACKER_UNSET


def _get_tracker() -> Any:
    """Return the process-shared attribution ``CostTracker``, or ``None``.

    Built lazily on the first attributed call.  ``None`` (cached) when
    llmcore is unavailable or its ``CostTracker`` predates
    ``summary_by_correlation`` (S-3).  The tracker uses an in-memory
    SQLite database, so attribution never writes to the user's disk.
    """
    global _tracker
    if _tracker is _TRACKER_UNSET:
        tracker: Any = None
        try:
            from llmcore.observability.cost_tracker import CostTracker

            if hasattr(CostTracker, "summary_by_correlation"):
                tracker = CostTracker(db_path=":memory:", retention_days=0)
        except Exception as e:
            logger.debug("Correlation cost tracker unavailable: %s", e)
            tracker = None
        _tracker = tracker
    return _tracker


def record_attribution(
    *,
    provider: str | None,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    session_id: str | None = None,
) -> None:
    """Attribute one metered LLM call to the active correlation id (S-3).

    Best-effort and additive: a no-op unless a correlation id is active
    AND llmcore provides an S-3-capable ``CostTracker``.  Never raises —
    attribution must not disturb the calling code path.

    Args:
        provider: Provider name of the call (``None`` → ``"unknown"``).
        model: Model name of the call (``None`` → ``"unknown"``).
        input_tokens: Prompt tokens of the call.
        output_tokens: Completion tokens of the call.
        session_id: Optional session id recorded alongside the call.
    """
    correlation_id = current_correlation_id()
    if correlation_id is None:
        return
    tracker = _get_tracker()
    if tracker is None:
        return
    try:
        tracker.record(
            provider=provider or "unknown",
            model=model or "unknown",
            operation="chat",
            input_tokens=max(0, int(input_tokens)),
            output_tokens=max(0, int(output_tokens)),
            session_id=session_id,
            correlation_id=correlation_id,
        )
    except Exception as e:
        logger.debug("Correlation cost attribution skipped: %s", e)


def cost_summary_by_correlation() -> dict[str, dict[str, Any]]:
    """Per-correlation usage totals from the attribution tracker (S-3).

    Returns:
        Mapping of correlation id to stats (``call_count``,
        ``input_tokens``, ``output_tokens``, ``total_tokens``,
        ``total_cost_usd``).  Empty when llmcore lacks
        ``CostTracker.summary_by_correlation`` or nothing was attributed
        yet.  Never raises.
    """
    tracker = _get_tracker()
    if tracker is None:
        return {}
    try:
        return dict(tracker.summary_by_correlation(days=1) or {})
    except Exception as e:
        logger.debug("Correlation cost summary unavailable: %s", e)
        return {}
