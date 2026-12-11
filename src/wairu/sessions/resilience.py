# src/wairu/sessions/resilience.py
"""
Resilience primitives for wairu's network edges (R-1).

Provides typed error classification plus jittered exponential-backoff
retry for the two places wairu talks to the outside world: LLM chat
calls (``ToolDispatcher._chat``, plan generation) and plugin tool
execution (``execute_tool``).

Classification is keyed on llmcore's exception taxonomy when llmcore is
importable (``ProviderError`` retryability metadata, sandbox/storage
errors) and degrades gracefully to generic markers otherwise: a
``status_code`` attribute, timeouts, connection errors, and network
``errno`` values on ``OSError``.

Only :attr:`ErrorClass.TRANSIENT` and :attr:`ErrorClass.RATE_LIMIT`
failures are retried; :attr:`ErrorClass.FATAL` and
:attr:`ErrorClass.TOOL_ERROR` re-raise immediately.
"""

from __future__ import annotations

import asyncio
import errno
import inspect
import logging
import math
import random
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Optional ``(exc, attempt, delay)`` hook invoked before each backoff sleep.
RetryCallback = Callable[[BaseException, int, float], Any]

_RATE_LIMIT_STATUS = 429
_TRANSIENT_STATUSES = frozenset({408, 409, 425, 500, 502, 503, 504})

_TRANSIENT_ERRNOS = frozenset(
    {
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
        errno.ENETDOWN,
        errno.ENETRESET,
        errno.EPIPE,
        errno.EAGAIN,
    }
)

_RATE_LIMIT_MARKERS = ("rate limit", "rate limited", "too many requests")


class SingleModelAttempt:
    """Admit one native dispatch to a pinned instance and model."""

    def __init__(self, target, check_dispatch=None, *, schedule=None):
        self.route = target.instance, target.model
        self.used = False
        self.check_dispatch = check_dispatch
        self.schedule = schedule

    @asynccontextmanager
    async def slot(self, provider, model):
        if self.used or (provider, model) != self.route:
            raise ValueError("The model route changed or requested another attempt")
        async with self.schedule.slot(provider, model) if self.schedule is not None else nullcontext():
            if self.check_dispatch is not None:
                await asyncio.to_thread(self.check_dispatch)
            if self.used:
                raise ValueError("The model requested another attempt")
            self.used = True
            yield


class ErrorClass(Enum):
    """Coarse retry-oriented classification of an exception."""

    TRANSIENT = "transient"  # network blips, timeouts, 5xx — retry with backoff
    RATE_LIMIT = "rate_limit"  # 429 / provider throttling — retry, honor retry_after
    FATAL = "fatal"  # auth, config, context-length, bad request — never retry
    TOOL_ERROR = "tool_error"  # deterministic tool failure — never retry


def classify(exc: BaseException) -> ErrorClass:
    """Map an exception to an :class:`ErrorClass`.

    llmcore's taxonomy is consulted first (when importable); generic
    markers (``status_code`` attribute, timeouts, connection errors,
    network errnos) act as the fallback.  Unknown exceptions classify
    as :attr:`ErrorClass.FATAL` so they are never silently retried.
    """
    llmcore_exceptions = _llmcore_exceptions()
    if llmcore_exceptions is not None:
        known = _classify_llmcore(exc, llmcore_exceptions)
        if known is not None:
            return known
    return _classify_generic(exc)


def _llmcore_exceptions() -> Any:
    """Import ``llmcore.exceptions`` lazily; ``None`` when unavailable."""
    try:
        from llmcore import exceptions as llmcore_exceptions
    except Exception:  # pragma: no cover - llmcore absent or stubbed out
        return None
    return llmcore_exceptions


def _classify_llmcore(exc: BaseException, exc_mod: Any) -> Optional[ErrorClass]:
    """Classify against llmcore's exception taxonomy; ``None`` if unrelated."""

    def _cls(name: str) -> Any:
        candidate = getattr(exc_mod, name, None)
        return candidate if isinstance(candidate, type) else None

    provider_error = _cls("ProviderError")
    if provider_error is not None and isinstance(exc, provider_error):
        if getattr(exc, "retryable", None) is False:
            return ErrorClass.FATAL
        if getattr(exc, "status_code", None) == _RATE_LIMIT_STATUS or _has_rate_limit_marker(exc):
            return ErrorClass.RATE_LIMIT
        if getattr(exc, "retryable", False):
            return ErrorClass.TRANSIENT
        return ErrorClass.FATAL

    search_provider_error = _cls("SearchProviderError")
    if search_provider_error is not None and isinstance(exc, search_provider_error):
        # Carries a status_code but no retryability metadata — use the
        # generic status/marker rules.
        return _classify_generic(exc)

    storage_unavailable = _cls("StorageUnavailableError")
    if storage_unavailable is not None and isinstance(exc, storage_unavailable):
        return ErrorClass.TRANSIENT

    sandbox_error = _cls("SandboxError")
    if sandbox_error is not None and isinstance(exc, sandbox_error):
        transient_kinds = tuple(
            kind
            for kind in (_cls("SandboxTimeoutError"), _cls("SandboxConnectionError"))
            if kind is not None
        )
        if transient_kinds and isinstance(exc, transient_kinds):
            return ErrorClass.TRANSIENT
        return ErrorClass.TOOL_ERROR

    llmcore_error = _cls("LLMCoreError")
    if llmcore_error is not None and isinstance(exc, llmcore_error):
        # ConfigError, ContextLengthError, storage/embedding failures, ...
        return ErrorClass.FATAL

    return None


def _classify_generic(exc: BaseException) -> ErrorClass:
    """Classification fallback keyed on stdlib types and common attributes."""
    if isinstance(exc, TypeError):
        return ErrorClass.FATAL
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ErrorClass.TRANSIENT
    if isinstance(exc, ConnectionError):
        return ErrorClass.TRANSIENT
    if isinstance(exc, OSError):
        if exc.errno in _TRANSIENT_ERRNOS:
            return ErrorClass.TRANSIENT
        return ErrorClass.FATAL

    status_code = _coerce_status_code(getattr(exc, "status_code", None))
    if status_code is not None:
        if status_code == _RATE_LIMIT_STATUS:
            return ErrorClass.RATE_LIMIT
        if status_code in _TRANSIENT_STATUSES:
            return ErrorClass.TRANSIENT
        return ErrorClass.FATAL

    if _has_rate_limit_marker(exc):
        return ErrorClass.RATE_LIMIT

    return ErrorClass.FATAL


def _coerce_status_code(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _has_rate_limit_marker(exc: BaseException) -> bool:
    try:
        text = str(exc).lower()
    except Exception:  # pragma: no cover - degenerate __str__
        return False
    return any(marker in text for marker in _RATE_LIMIT_MARKERS)


def retry_after_hint(exc: BaseException) -> Optional[float]:
    """Extract a server-provided retry delay (seconds) from an exception."""
    for attr in ("retry_after", "retry_after_seconds"):
        value = getattr(exc, attr, None)
        if value is None:
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and seconds >= 0.0:
            return seconds
    return None


@dataclass(frozen=True)
class RetryPolicy:
    """Jittered exponential-backoff parameters for :func:`retry_call`.

    Attributes:
        max_attempts: Total attempts including the first call (1 = no retry).
        base_delay: Backoff delay in seconds before the second attempt.
        max_delay: Upper bound in seconds for any single delay.
    """

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0

    @classmethod
    def from_config(cls, section: Any) -> "RetryPolicy":
        """Build a policy from a ``[wairu.resilience]`` config section.

        Missing or malformed keys fall back to the dataclass defaults;
        values are clamped to sane ranges (``max_attempts >= 1``,
        non-negative delays, ``max_delay >= base_delay``).
        """
        defaults = cls()
        if not isinstance(section, dict):
            return defaults

        max_attempts = _coerce_number(section.get("max_attempts"), defaults.max_attempts, int)
        base_delay = _coerce_number(section.get("base_delay"), defaults.base_delay, float)
        max_delay = _coerce_number(section.get("max_delay"), defaults.max_delay, float)

        base_delay = max(0.0, base_delay)
        return cls(
            max_attempts=max(1, max_attempts),
            base_delay=base_delay,
            max_delay=max(base_delay, max_delay),
        )

    def compute_delay(self, attempt: int, *, retry_after: Optional[float] = None) -> float:
        """Delay in seconds before the attempt following failed ``attempt``.

        A server-provided ``retry_after`` takes precedence over the
        computed backoff (capped at ``max_delay``, no jitter).  Otherwise
        the delay grows exponentially from ``base_delay`` with equal
        jitter: uniform in ``[capped / 2, capped]``.
        """
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay)
        exponential = self.base_delay * (2 ** max(attempt - 1, 0))
        capped = min(max(exponential, 0.0), self.max_delay)
        return random.uniform(capped / 2.0, capped)


async def retry_call(
    fn: Callable[[], Awaitable[T]],
    *,
    policy: Optional[RetryPolicy] = None,
    on_retry: Optional[RetryCallback] = None,
    delay_managed: Callable[[BaseException], bool] | None = None,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> T:
    """Await ``fn()`` retrying TRANSIENT / RATE_LIMIT failures with backoff.

    FATAL and TOOL_ERROR classifications re-raise immediately, as does
    the final failed attempt.  When the exception exposes a
    ``retry_after`` / ``retry_after_seconds`` attribute (llmcore's
    ``ProviderError`` does for 429s) it takes precedence over the
    exponential backoff delay.

    Args:
        fn: Zero-argument callable returning an awaitable (the operation).
        policy: Retry parameters; defaults to ``RetryPolicy()``.
        on_retry: Optional ``(exc, attempt, delay)`` hook invoked before
            each backoff sleep; sync or async.
        sleep: Delay coroutine override (test hook); defaults to
            ``asyncio.sleep``.

    Returns:
        The successful result of ``fn()``.
    """
    active_policy = policy if policy is not None else RetryPolicy()
    sleeper = sleep if sleep is not None else asyncio.sleep

    for attempt in range(1, active_policy.max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            error_class = classify(exc)
            if error_class not in (ErrorClass.TRANSIENT, ErrorClass.RATE_LIMIT):
                raise
            if attempt >= active_policy.max_attempts:
                logger.warning(
                    "Giving up after %d attempt(s) (%s): %s",
                    attempt,
                    error_class.value,
                    type(exc).__name__,
                )
                raise

            delay = (
                0.0 if delay_managed and delay_managed(exc)
                else active_policy.compute_delay(attempt, retry_after=retry_after_hint(exc))
            )
            logger.warning(
                "Retryable %s error on attempt %d/%d — backing off %.2fs: %s",
                error_class.value,
                attempt,
                active_policy.max_attempts,
                delay,
                type(exc).__name__,
            )
            if on_retry is not None:
                outcome = on_retry(exc, attempt, delay)
                if inspect.isawaitable(outcome):
                    await outcome
            await sleeper(delay)

    raise RuntimeError("retry_call exited without result")  # pragma: no cover


def _coerce_number(value: Any, default: Any, converter: Callable[[Any], Any]) -> Any:
    if value is None or isinstance(value, bool):
        return default
    try:
        return converter(value)
    except (TypeError, ValueError):
        return default


__all__ = [
    "ErrorClass",
    "RetryCallback",
    "RetryPolicy",
    "classify",
    "retry_call",
]
