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
    "current_correlation_id",
    "new_correlation_id",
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
