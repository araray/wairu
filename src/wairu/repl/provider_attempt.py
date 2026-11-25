"""Content-free provider attempt diagnostics for the current terminal process."""

from __future__ import annotations

import inspect
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone

from wairu.credentials import provider_instance_name
from wairu.sessions.trace_provider import provider_fields

_OUTCOME_LABELS = {
    "returned": "returned",
    "failed": "failed",
    "cancelled": "cancelled",
    "closed": "stream closed",
    "schedule_denied": "scheduling denied",
    "schedule_release_failed": "scheduler release failed",
    "budget_denied": "budget denied",
    "unconfirmed": "outcome unconfirmed",
}
_PROGRESS_LABELS = {
    "resolved": "Preparing request",
    "adapter_entered": "Provider adapter running",
    "budget_denied": "Budget denied",
    "sdk_entered": "Spending admitted",
    "sdk_returned": "Provider response received",
    "stream_opened": "Opening response stream",
    "stream_consumed": "Reading response stream",
}


def _route_label(instance: str | None, model: str | None) -> str:
    return f"{instance}:{model}" if instance and model else instance or model or "route unavailable"


@dataclass(frozen=True)
class ProviderAttempt:
    instance: str | None
    model: str | None
    outcome: str
    status_code: int | None
    elapsed_ns: int | None
    finished_at: datetime | None = None

    @property
    def route(self) -> str:
        return _route_label(self.instance, self.model)

    def summary(self) -> str:
        parts = [self.route, _OUTCOME_LABELS[self.outcome]]
        if self.status_code is not None:
            parts.append(f"HTTP {self.status_code}")
        if self.elapsed_ns is not None:
            parts.append(f"{self.elapsed_ns / 1_000_000_000:.2f}s")
        return " · ".join(parts)


@dataclass(frozen=True)
class ProviderProgress:
    instance: str | None
    model: str | None
    phase: str
    resolved_ns: int

    def summary(self) -> str:
        elapsed = (time.monotonic_ns() - self.resolved_ns) / 1_000_000_000
        return f"{_route_label(self.instance, self.model)} · {_PROGRESS_LABELS[self.phase]} · {elapsed:.1f}s"


@dataclass(eq=False)
class _ProviderCall:
    progress: ProviderProgress | None = None


class LastProviderAttempt:
    """Keep a bounded history and compose with optional trace capture."""

    def __init__(self) -> None:
        self.latest: ProviderAttempt | None = None
        self._recent: deque[ProviderAttempt] = deque(maxlen=50)
        self._call: ContextVar[_ProviderCall | None] = ContextVar("foreground_provider_call", default=None)
        self._active: list[_ProviderCall] = []

    @contextmanager
    def tracking(self):
        call = _ProviderCall()
        token = self._call.set(call)
        self._active.append(call)
        try:
            yield
        finally:
            self._active.remove(call)
            self._call.reset(token)

    @property
    def current(self) -> ProviderProgress | None:
        return self._active[-1].progress if self._active else None

    def options(self, method, trace_options: dict | None = None) -> dict:
        options = trace_options or {}
        trace = options.get("attempt_observer")
        if trace is None:
            try:
                if "attempt_observer" not in inspect.signature(method).parameters:
                    return options
            except (TypeError, ValueError):
                return options
        resolved = None
        call = self._call.get()
        if call is not None:
            call.progress = None

        def observe(event):
            nonlocal resolved
            if call is not None or getattr(event, "phase", None) in ("resolved", "finished"):
                try:
                    fields = provider_fields(event)
                except ValueError:
                    pass
                else:
                    identity = fields["provider_attempt"]
                    at = fields["observed_ns"]
                    phase = fields["phase"]
                    instance = fields.get("configured_instance") or fields.get("provider")
                    model = fields.get("model")
                    if phase == "resolved":
                        resolved = identity, at, time.monotonic_ns()
                    if phase == "finished":
                        elapsed = at - resolved[1] if resolved and resolved[0] == identity and resolved[1] <= at else None
                        self.latest = ProviderAttempt(
                            instance, model, fields["outcome"], fields.get("status_code"), elapsed,
                            datetime.now(timezone.utc),
                        )
                        self._recent.append(self.latest)
                    if call is not None and resolved and resolved[0] == identity:
                        call.progress = (
                            ProviderProgress(instance, model, phase, resolved[2]) if phase != "finished" else None
                        )
            return trace(event) if trace is not None else None

        return {**options, "attempt_observer": observe}

    def since(self, previous: ProviderAttempt | None) -> ProviderAttempt | None:
        return self.latest if self.latest is not previous else None

    def recent(self, instance: str | None = None) -> tuple[ProviderAttempt, ...]:
        return tuple(attempt for attempt in reversed(self._recent) if instance is None or attempt.instance == instance)


def last_attempt_row(session, instance: str | None = None) -> tuple[str, str] | None:
    state = getattr(session, "_provider_attempts", None)
    if isinstance(state, LastProviderAttempt):
        if instance is None:
            attempt = state.latest
        else:
            name = provider_instance_name(instance)
            attempt = next(iter(state.recent(name)), None) if name else None
        if attempt is not None:
            return "Last provider attempt · this session", attempt.summary()
    return None


def current_attempt_row(session, instance: str | None = None, *, model: str | None = None) -> tuple[str, str] | None:
    state = getattr(session, "_provider_attempts", None)
    if isinstance(state, LastProviderAttempt) and (attempt := state.current):
        if (instance is None or attempt.instance == provider_instance_name(instance)) and (
            model is None or attempt.model == model
        ):
            return "Current provider attempt", attempt.summary()
    return None


def provider_failure(error: Exception, attempt: ProviderAttempt | None, provider: str | None = None) -> str | None:
    """Project error metadata and fixed guidance, keeping remote exception text private."""
    from llmcore.exceptions import ContextLengthError, NoTargetAvailableError, ProviderError

    status = attempt.status_code if attempt and (attempt.status_code or 0) >= 400 else None
    known = status is not None or (attempt is not None and attempt.outcome == "failed")
    context_limit = isinstance(error, ContextLengthError)
    pool_exhausted = isinstance(error, NoTargetAvailableError)
    current: BaseException | None = error
    for _ in range(4):
        if not isinstance(current, BaseException):
            break
        if isinstance(current, ProviderError):
            known = True
            if status is None and type(code := current.status_code) is int and 400 <= code <= 599:
                status = code
        current = (getattr(current, "last_error", None) or getattr(current, "original_exception", None)
                   or current.__cause__)
    if not (known or context_limit or pool_exhausted or isinstance(error, (TimeoutError, ConnectionError))):
        return None
    instance = provider_instance_name(attempt.instance if attempt else provider)
    if status == 401:
        login = f"/login {instance}" if instance else "/login"
        hint = f"The provider rejected authentication. Check /auth and update the active credential with {login} or its configured source."
    elif status == 403:
        hint = "The provider denied access. Check the credential's account permissions and model access."
    elif status == 404:
        hint = "The provider could not find the model or endpoint. Check the configured endpoint and exact ID with /model."
    elif status == 429:
        hint = "The provider rate-limited the request. Check the account quota and rate limits before retrying."
    elif status is not None and status >= 500:
        hint = "The provider returned a service error. Check its availability."
    elif context_limit:
        hint = "The request exceeded the model context limit. Inspect /context and select a larger model or reduce the input."
    elif pool_exhausted:
        hint = "No route in the pool was usable. Check its configured routes and /status providers."
    elif isinstance(error, TimeoutError):
        hint = "The request timed out. Check provider reachability."
    else:
        hint = "Check the selected route and credential source with /status providers."
    status_label = f" (HTTP {status})" if status is not None else ""
    route = f" · {attempt.route}" if attempt else f" · {instance}" if instance else ""
    return f"The request to the model failed{status_label}{route}. {hint}"
