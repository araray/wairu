"""Metadata proof for a rate-limited recorded model request."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import secrets
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from wairu.sessions.resilience import RetryPolicy, retry_after_hint
from wairu.sessions.trace_http import MAX_EXCHANGES, HttpProjection, http_fields
from wairu.sessions.trace_provider import NATIVE_INPUT_PHASE, provider_fields

_active: ContextVar[ThrottleProbe | None] = ContextVar("recorded_throttle_probe", default=None)
logger = logging.getLogger(__name__)


def can_observe_direct_throttle(client, provider, route) -> bool:
    """Check HTTP evidence support for a route without a dynamic fallback."""
    if set(route) - {
        "target", "effort", "reasoning_effort", "max_tokens", "max_completion_tokens", "max_output_tokens",
        "response_token_reserve",
    }:
        return False
    try:
        from llmcore.exceptions import LLMCoreError
        from llmcore.routing import RoutingSettings
    except ImportError:
        return False
    try:
        if target := route.get("target"):
            provider = client.preview_chat_target(target).instance
        elif route:
            return False
        else:
            routing = RoutingSettings.from_config(client.config.get)
            if routing.enabled and (routing.default_pool or routing.default_lane or routing.classifier_chain):
                return False
        return getattr(client.get_provider(provider), "supports_chat_http_observation", False) is True
    except (AttributeError, TypeError, ValueError, LLMCoreError):
        return False


class ThrottleProbe:
    def __init__(self, reservation: str | None = None):
        self.reservation = reservation
        self._events: list[dict] = []
        self._wire = HttpProjection()
        self._invalid = False

    @contextmanager
    def tracking(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def _observe(self, event):
        if self._invalid or len(self._events) == MAX_EXCHANGES + 3:
            self._invalid = True
            return
        try:
            self._events.append(provider_fields(event))
        except ValueError:
            self._invalid = True

    def _observe_http(self, event):
        if not self._invalid:
            try:
                self._wire.accept(http_fields(event), {})
            except ValueError:
                self._invalid = True

    def retry_at(self, error: Exception, policy: RetryPolicy) -> int | None:
        from llmcore.exceptions import ProviderError
        from llmcore.routing.reservations import SpendUnconfirmed

        # Wairu wraps saved-stream consumption failures in UnsettledTurn.
        cause = error if isinstance(error, (ProviderError, SpendUnconfirmed)) else error.__cause__
        if self.reservation:
            if not isinstance(cause, SpendUnconfirmed) or not cause.rejected_before_response:
                return None
            provider_error = cause.provider_error
        else:
            provider_error = cause
        if (self._invalid or not isinstance(provider_error, ProviderError) or provider_error.status_code != 429
                or provider_error.retryable is not True or len(self._events) < 3):
            return None
        code = getattr(provider_error.original_exception, "code", None)
        if isinstance(code, str) and code in {"insufficient_quota", "billing_hard_limit_reached"}:
            return None
        resolved, entered, *prepared, finished = self._events
        if ((resolved["phase"], entered["phase"], finished["phase"]) != ("resolved", "adapter_entered", "finished")
                or entered.get("http_observation") != "enabled"
                or finished.get("outcome") != ("unconfirmed" if self.reservation else "failed")
                or finished.get("status_code") != 429 or finished.get("chunks", 0) != 0
                or not resolved.get("configured_instance") or not resolved.get("model")):
            return None
        if self.reservation:
            if [event["phase"] for event in prepared[:3]] != ["stream_opened", "stream_consumed", "sdk_entered"]:
                return None
            prepared = prepared[3:]
        if any(event["phase"] != NATIVE_INPUT_PHASE for event in prepared):
            return None
        request, attempt = resolved["provider_request"], resolved["provider_attempt"]
        route = (resolved["configured_instance"], resolved["model"])
        for sequence, event in enumerate(self._events, 1):
            expected_hold = self.reservation if event["phase"] in {"sdk_entered", "finished"} else None
            if ((event["provider_request"], event["provider_attempt"]) != (request, attempt)
                    or (event.get("configured_instance"), event.get("model")) != route
                    or event["route_ordinal"] != 1 or event["observation_sequence"] != sequence
                    or event["dropped_before"] or event.get("reservation_id") != expected_hold or event.get("requested_pool")):
                return None
        evidence = self._wire.attempts.get(attempt)
        if (len(self._wire.attempts) != 1 or not evidence or evidence["request"] != request
                or evidence["missing_observations"] or evidence["exchange_limit"]
                or evidence.get("reservation_id") != self.reservation):
            return None
        exchanges = evidence["exchanges"]
        if self.reservation and (len(exchanges) != 1 or exchanges.get(1, {}).get("request", {}).get("endpoint") != "chat_completions"):
            return None
        if not exchanges or sorted(exchanges) != list(range(1, len(exchanges) + 1)) or not all(
            exchange.get("request", {}).get("endpoint") in {"chat_completions", "responses", "messages"}
            and exchange.get("headers", {}).get("status_code") == 429
            and exchange.get("end", {}).get("outcome") in {"eof", "closed"}
            for exchange in exchanges.values()
        ):
            return None
        if prepared and [event["native_input"]["exchange"] for event in prepared] != sorted(exchanges):
            return None
        seconds = max(retry_after_hint(provider_error) or 0.0, policy.compute_delay(1))
        millis = time.time() * 1000 + seconds * 1000
        return math.ceil(millis) if math.isfinite(millis) and 0 < millis < 2**63 - 1 else None


def throttle_observation_options(method, options):
    probe = _active.get()
    if probe is None:
        return options
    try:
        from llmcore.routing.context_manifest import AttemptContextPolicy

        if (not {"attempt_context", "attempt_observer"} <= inspect.signature(method).parameters.keys()
                or not hasattr(AttemptContextPolicy, "http_observer")):
            return options
    except (ImportError, TypeError, ValueError):
        return options
    policy = options.get("attempt_context")
    prior_http = policy.http_observer if policy else None
    prior_attempt = options.get("attempt_observer")

    def observe_http(event):
        probe._observe_http(event)
        return prior_http(event) if prior_http else None

    def observe_attempt(event):
        probe._observe(event)
        if prior_attempt:
            # Keep the private proof out of a semantic-only capture.
            if prior_http is None and event.http_observation is not None:
                event = replace(event, http_observation=None)
            return prior_attempt(event)
        return None

    if policy is None:
        policy = AttemptContextPolicy(secrets.token_bytes(32), capture_manifest=False, http_observer=observe_http)
    else:
        policy = replace(policy, http_observer=observe_http)
    return {**options, "attempt_context": policy, "attempt_observer": observe_attempt}


async def wait_for_throttle_retry(
    retry_at_ms: int, policy: RetryPolicy, *, on_wait: Callable[[str], None] | None = None,
) -> None:
    from wairu.sessions.coding_receipts import UnsettledTurn

    # Check the wall-clock deadline again after a wake or clock adjustment.
    while (delay := retry_at_ms / 1000 - time.time()) > 0:
        if delay > policy.max_delay:
            raise UnsettledTurn(
                "provider_rate_limited", f"Provider cooldown has {math.ceil(delay):,} seconds left. Resume after it expires.",
            )
        if on_wait is not None:
            try:
                on_wait(f"Provider cooldown · {throttle_retry_status(retry_at_ms)}")
            except Exception as exc:
                logger.debug("Provider cooldown notice unavailable (%s)", type(exc).__name__)
            on_wait = None
        await asyncio.sleep(delay)


def throttle_retry_status(retry_at_ms: int, *, recovery: dict | None = None) -> str:
    remaining = math.ceil(retry_at_ms / 1000 - time.time())
    status = f"HTTP 429 · retry in {remaining:,}s" if remaining > 0 else "HTTP 429 · retry ready"
    if recovery and recovery.get("held_attempt"):
        charge = {"settled": "settled", "overrun": "exceeded quote"}.get(recovery.get("charge_state"), "unconfirmed")
        return f"{status} · original charge {charge}"
    return status
