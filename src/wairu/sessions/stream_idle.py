# src/wairu/sessions/stream_idle.py
"""[wairu.protocol] ``stream_idle_seconds`` — recorded stream liveness.

A provider that keeps the HTTP transport open while sending only SSE
comments and empty normalized deltas used to hold Wairu's recorded turn
open until the endpoint itself closed, leaving the turn in an unknown
outcome. The policy adds a per-async-task monotonic idle deadline around
stream opening and draining: only model progress — advances in
``reasoning_chunks``/``text_chunks``/``tool_call_chunks``/``usage_chunks``
as reported by llmcore's ``AttemptContextPolicy.stream_activity_observer``
— resets the deadline. An increase in the raw chunk count or in HTTP bytes
alone is not activity. An idle expiry closes the active async iterator
through the existing cleanup while the durable state stays
``provider_outcome_unknown``. A verified drain ends the provider idle
deadline before local reply staging and accounting.
"""
from __future__ import annotations

import asyncio
import inspect
import math
from contextlib import asynccontextmanager
from dataclasses import replace as dataclass_replace
from secrets import token_bytes
from typing import Any

DEFAULT_STREAM_IDLE_SECONDS = 90.0
# llmcore batches activity samples at up to one second, so anything under
# two seconds cannot distinguish a stalled stream from sampling jitter.
MIN_STREAM_IDLE_SECONDS = 2.0
STREAM_ACTIVITY_FIELDS = ("reasoning_chunks", "text_chunks", "tool_call_chunks", "usage_chunks")


def headless_retry_idle_once_from_config(section: object) -> bool:
    """Parse ``[wairu.protocol] headless_retry_idle_once`` — strict boolean.

    Opt-in, default ``False``: an automatic one-time resend of the exact
    recorded Lite model request after a verified stream idle expiry. Any
    non-boolean value is a configuration error, never a silent default.
    """
    value = False
    if isinstance(section, dict) and "headless_retry_idle_once" in section:
        value = section["headless_retry_idle_once"]
    if type(value) is not bool:
        raise ValueError(
            "headless_retry_idle_once must be a boolean "
            "(true admits one automatic resend after a stream idle expiry)"
        )
    return value


class StreamIdleExpiry(Exception):
    """The recorded stream passed its idle deadline without model progress."""

    def __init__(self, idle_seconds: float) -> None:
        self.idle_seconds = float(idle_seconds)
        # Ordinary response text observed before the expiry (reasoning and
        # incomplete native tool arguments do not count). Set by the guard.
        self.text_chunks = 0
        super().__init__(
            f"The recorded model stream made no model progress for {self.idle_seconds:g} seconds",
        )


def stream_idle_seconds_from_config(section: object, *, override: object = None) -> float | None:
    """Shared parser/default for the headless and interactive entry points.

    Returns the enabled deadline in seconds, or ``None`` when disabled
    (``0``). Raises ``ValueError`` for non-numeric, non-finite or too-short
    values.
    """
    value = override if override is not None else DEFAULT_STREAM_IDLE_SECONDS
    if isinstance(section, dict) and "stream_idle_seconds" in section:
        value = section["stream_idle_seconds"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "stream_idle_seconds must be a number of seconds (0 disables the stream idle deadline)"
        )
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(
            "stream_idle_seconds must be a finite number of seconds (0 disables the stream idle deadline)"
        )
    if seconds == 0:
        return None
    if seconds < MIN_STREAM_IDLE_SECONDS:
        raise ValueError(
            "stream_idle_seconds must be 0 (disable) or at least 2 seconds: "
            "llmcore batches stream activity samples at up to one second"
        )
    return seconds


class StreamIdleGuard:
    """Watch model progress and enforce one monotonic idle deadline.

    The guard runs entirely in the task that awaits the stream: a single
    :func:`asyncio.timeout` spans stream opening (and draining), rescheduled
    whenever llmcore reports an increase in semantic activity counters. A
    provider-raised ``TimeoutError`` or an outer pause/cancellation stays
    distinct from an actual idle expiry via ``timeout.expired()``.
    """

    def __init__(self, idle_seconds: float, *, after_admission: bool = False) -> None:
        self.idle_seconds = float(idle_seconds)
        self._after_admission = after_admission
        self._counts = dict.fromkeys(STREAM_ACTIVITY_FIELDS, 0)
        self._timeout: asyncio.Timeout | None = None
        self.expired = False
        self.text_chunks = 0

    def observe(self, activity: Any) -> None:
        """Record one llmcore stream-activity sample; never raises."""
        try:
            counts = {field: int(getattr(activity, field)) for field in STREAM_ACTIVITY_FIELDS}
        except (AttributeError, TypeError, ValueError):
            return
        changed = any(counts[field] != self._counts[field] for field in STREAM_ACTIVITY_FIELDS)
        increased = any(counts[field] > self._counts[field] for field in STREAM_ACTIVITY_FIELDS)
        if changed:
            # llmcore batches samples at up to one second, so a text count is
            # only ever monotonic evidence that ordinary response text was
            # delivered in this attempt.
            self._counts = counts
            self.text_chunks = max(self.text_chunks, counts["text_chunks"])
        timeout = self._timeout
        if timeout is not None and not timeout.expired():
            if getattr(activity, "drained", False) is True:
                timeout.reschedule(None)
            elif increased and timeout.when() is not None:
                # Activity runs in the stream-consuming task between its awaits.
                timeout.reschedule(asyncio.get_running_loop().time() + self.idle_seconds)

    def admit(self) -> None:
        """Start a previously unarmed timer at the provider admission boundary."""
        timeout = self._timeout
        if timeout is not None and timeout.when() is None and not timeout.expired():
            timeout.reschedule(asyncio.get_running_loop().time() + self.idle_seconds)

    def progressed(self) -> bool:
        """Whether any normalized model-progress chunk has been observed."""
        return any(bool(self._counts[field]) for field in STREAM_ACTIVITY_FIELDS)

    @asynccontextmanager
    async def guarded(self):
        """One idle deadline spanning stream opening AND draining.

        The same original task carries the single active timer from the
        moment the stream is opened until the adapter verifies its drain.
        Local staging and accounting after that signal remain subject to
        the caller's outer deadline. Older observers leave the idle timer
        active through iterator cleanup.

        ``asyncio.timeout`` converts the cancellation of an expired deadline
        into ``TimeoutError`` in its ``__aexit__`` — outside the body — so
        the mapping to :class:`StreamIdleExpiry` must happen after the
        ``async with``. A provider-raised ``TimeoutError`` (deadline not
        expired) and an outer ``CancelledError`` propagate unchanged, keeping
        watchdog expiry distinct from provider or operator failures.
        """
        try:
            async with asyncio.timeout(None if self._after_admission else self.idle_seconds) as timeout:
                self._timeout = timeout
                try:
                    yield self
                finally:
                    self._timeout = None
        except TimeoutError as exc:
            if not timeout.expired():
                raise
            self.expired = True
            expiry = StreamIdleExpiry(self.idle_seconds)
            expiry.text_chunks = self.text_chunks
            raise expiry from exc


def attach_stream_idle_watchdog(
    method: Any, stream_args: dict[str, Any], idle_seconds: float | None, *, after_admission: bool = False,
):
    """Chain the idle watchdog onto ``stream_args``' attempt-context policy.

    Returns the :class:`StreamIdleGuard`, or ``None`` when the deadline is
    disabled or the installed llmcore lacks the observation capability. An
    existing policy keeps every trace/persistence observer; a watchdog-only
    context carries no content capture and a fresh 32-byte key. For a
    scheduled native stream, adapter entry follows route slot admission.
    """
    if idle_seconds is None:
        return None
    try:
        from llmcore.routing.context_manifest import AttemptContextPolicy
    except ImportError:
        return None
    if not hasattr(AttemptContextPolicy, "stream_activity_observer"):
        return None
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return None
    if "attempt_context" not in parameters or (after_admission and "attempt_observer" not in parameters):
        return None
    guard = StreamIdleGuard(idle_seconds, after_admission=after_admission)

    def observe_stream(activity):
        guard.observe(activity)
        return prior_stream(activity) if prior_stream is not None else None

    prior_stream = None
    policy = stream_args.get("attempt_context")
    if policy is not None:
        prior_stream = getattr(policy, "stream_activity_observer", None)
        try:
            stream_args["attempt_context"] = dataclass_replace(
                policy, stream_activity_observer=observe_stream,
            )
        except (TypeError, ValueError):
            return None
    else:
        stream_args["attempt_context"] = AttemptContextPolicy(
            token_bytes(32), capture_manifest=False, stream_activity_observer=observe_stream,
        )
    if after_admission:
        prior_attempt = stream_args.get("attempt_observer")

        def observe_attempt(event):
            if getattr(event, "phase", None) == "adapter_entered":
                guard.admit()
            return prior_attempt(event) if prior_attempt is not None else None

        stream_args["attempt_observer"] = observe_attempt
    return guard
