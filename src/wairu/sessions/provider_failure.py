"""Classify model request failures using typed evidence and fixed public text."""

from functools import cache
from importlib import import_module
from math import ceil

from wairu.sessions.journal import format_elapsed_us

_DETAILS = {
    "authentication": ("Authentication rejected", "Check /auth and update the active credential."),
    "permission": ("Provider denied access", "Check the credential's account permissions and model access."),
    "quota": ("Account quota or billing limit", "Check the provider balance, quota and billing settings."),
    "missing_endpoint_or_model": ("Model or endpoint unavailable", "Check the configured endpoint and exact model ID."),
    "rate_limit": ("Provider rate limit", "Check the account quota and rate limits before retrying."),
    "request_rejected": ("Provider rejected the request", "Check the route and whether the model supports the request options."),
    "service_error": ("Provider service error", "Check provider availability."),
    "context_limit": ("Model context limit", "Inspect /context and select a larger context window or reduce the input."),
    "routes_exhausted": ("No usable route in the pool", "Check the configured routes with /status providers."),
    "transport_timeout": ("Model request timed out", "Check route capacity and provider reachability."),
    "transport_connection": ("Provider connection failed", "Check provider reachability and the configured endpoint."),
    "stream_unconfirmed": ("Stream ended without a verified reply", "Inspect recovery for a saved reply or resend eligibility."),
    "accounting_pending": ("Provider accounting was delayed", "Check the saved charge before authorizing another request."),
    "provider_configuration": ("Provider configuration error", "Check the selected route and credential source with /status providers."),
    "provider_error": ("Provider request failed", "Check the selected route and credential source with /status providers."),
}
_HTTP_KINDS = {401: "authentication", 402: "quota", 403: "permission", 404: "missing_endpoint_or_model", 429: "rate_limit"}
_TIMEOUT_DETAILS = {
    "connect": ("Provider connection timed out", "Check the configured endpoint and network reachability."),
    "read": ("Provider read timed out", "Check stream progress and the provider instance's timeout."),
    "write": ("Provider request write timed out", "Check the connection and the provider instance's timeout."),
    "pool": ("Timed out waiting for an HTTP connection", "Check the provider's HTTP connection limits and concurrency."),
    "route_queue": ("Route queue deadline elapsed", "Check route capacity and active or cooling requests."),
    "seat": ("Council seat deadline elapsed", "Check the seat timeout, route queue and request progress."),
    "stream_idle": ("Wairu stream idle deadline elapsed", "Check stream progress and wairu.protocol.stream_idle_seconds."),
}
CONNECTION_SCOPE_FIELD = "transport_connection_scope"
_CONNECTION_LABELS = {
    "connect": "Provider connection failed during setup",
    "read": "Provider connection failed while receiving data",
    "write": "Provider connection failed while sending data",
    "close": "Provider connection failed while closing",
    "protocol": "Provider connection failed at the HTTP protocol boundary",
    "proxy": "Provider connection failed at the proxy",
}
_QUOTA_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})
_MAX_RETRY_AFTER_SECONDS = 7 * 24 * 60 * 60


def _error_status(value):
    return type(value) is int and 400 <= value <= 599


def _supports_retry_interval(kind, status):
    return ((kind in ("rate_limit", "routes_exhausted") and status == 429)
            or (kind in ("service_error", "routes_exhausted") and status == 503))


def _retry_after_seconds(provider):
    delay = getattr(provider, "retry_after_seconds", None)
    return delay if type(delay) in (int, float) and 0 <= delay <= _MAX_RETRY_AFTER_SECONDS else None


def service_retry_after(error):
    """Accept a positive advisory from the provider that rejected this request."""
    from llmcore.exceptions import ProviderError

    if isinstance(error, ProviderError) and error.status_code == 503:
        return _retry_after_seconds(error) or None
    return None


@cache
def _http_error_types():
    clients = []
    for name in ("httpx", "httpx2"):
        try:
            clients.append(import_module(name))
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    return {
        name: tuple(getattr(client, name) for client in clients)
        for name in ("TransportError", "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout")
    }


def provider_failure_metadata(error, *, observed_status=None, observed_failure=False):
    """Return only a known category and optional typed provider metadata."""
    from llmcore.exceptions import (
        ConfigError,
        ContextLengthError,
        NoTargetAvailableError,
        ProviderError,
        StreamCompletionUnconfirmed,
    )

    from llmcore.routing.reservations import SpendUnconfirmed

    from wairu.sessions.stream_idle import StreamIdleExpiry

    chain = []
    stream_error = None
    current = error
    while isinstance(current, BaseException) and len(chain) < 6:
        chain.append(current)
        if isinstance(current, SpendUnconfirmed) and current.provider_error is not None:
            if getattr(current, "in_band", False):
                stream_error = current.provider_error
            current = current.provider_error
        else:
            current = (getattr(current, "last_error", None) or getattr(current, "original_exception", None)
                       or current.__cause__)
    provider = next((exc for exc in chain if isinstance(exc, ProviderError)), None)
    status = getattr(provider, "status_code", None)
    if not _error_status(status):
        status = observed_status if _error_status(observed_status) else None
    if any(isinstance(exc, SpendUnconfirmed) for exc in chain):
        try:
            from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
        except ImportError:
            pass
        else:
            if any(isinstance(exc, OpenRouterAccountingPending) for exc in chain):
                return {"kind": "accounting_pending", **({"status_code": status} if status is not None else {})}
    original = getattr(provider, "original_exception", None)
    code = getattr(original, "code", None)
    quota = status == 429 and isinstance(code, str) and code in _QUOTA_CODES
    http = _http_error_types()
    if any(isinstance(exc, NoTargetAvailableError) for exc in chain):
        kind = "routes_exhausted"
    elif any(isinstance(exc, ContextLengthError) for exc in chain):
        kind = "context_limit"
    elif quota:
        kind = "quota"
    elif status is not None:
        kind = _HTTP_KINDS.get(status, "service_error" if status >= 500 else "request_rejected")
    elif any(isinstance(exc, StreamCompletionUnconfirmed) for exc in chain):
        kind = "stream_unconfirmed"
    elif any(isinstance(exc, (TimeoutError, StreamIdleExpiry, *http["TimeoutException"])) for exc in chain):
        kind = "transport_timeout"
    elif any(isinstance(exc, (ConnectionError, *http["TransportError"])) for exc in chain):
        kind = "transport_connection"
    elif any(isinstance(exc, ConfigError) for exc in chain):
        kind = "provider_configuration"
    elif provider is not None or observed_failure:
        kind = "provider_error"
    else:
        return None
    record = {"kind": kind}
    if kind == "transport_timeout":
        scopes = (("stream_idle", (StreamIdleExpiry,)), ("connect", http["ConnectTimeout"]),
                  ("read", http["ReadTimeout"]), ("write", http["WriteTimeout"]), ("pool", http["PoolTimeout"]))
        if scope := next((scope for scope, classes in scopes if any(isinstance(exc, classes) for exc in chain)), None):
            record["timeout_scope"] = scope
    if status is not None:
        record["status_code"] = status
        if provider is not None and provider is stream_error and _error_status(provider.status_code):
            record["status_source"] = "stream"
    retry_after = _retry_after_seconds(provider)
    if not quota and _supports_retry_interval(kind, status) and retry_after is not None:
        record["retry_after_ms"] = ceil(retry_after * 1_000)
    return record


def valid_provider_failure(record):
    if not (
        isinstance(record, dict)
        and {"kind"} <= record.keys() <= {"kind", "status_code", "status_source", "retry_after_ms", "timeout_scope"}
        and isinstance(record["kind"], str) and record["kind"] in _DETAILS
        and ("status_code" not in record or _error_status(record["status_code"]))
    ):
        return False
    if "status_source" in record and not valid_stream_error_status(record):
        return False
    if "timeout_scope" in record and not (
        record["kind"] == "transport_timeout" and "status_code" not in record
        and isinstance(record["timeout_scope"], str) and record["timeout_scope"] in _TIMEOUT_DETAILS
    ):
        return False
    if "retry_after_ms" not in record:
        return True
    interval = record["retry_after_ms"]
    return (type(interval) is int and 0 <= interval <= _MAX_RETRY_AFTER_SECONDS * 1_000
            and _supports_retry_interval(record["kind"], record.get("status_code")))


def valid_stream_error_status(record):
    return record.get("status_source") == "stream" and _error_status(record.get("status_code"))


def format_provider_status(record):
    if status := record.get("status_code"):
        if record.get("kind") == "accounting_pending":
            return f"accounting HTTP {status}"
        source = "stream error" if record.get("status_source") == "stream" else "HTTP"
        return f"{source} {status}"
    return None


def valid_route_transport_failure(record, outcome, status=None):
    return (
        outcome in ("failed", "unconfirmed") and (status is None or (type(status) is int and 100 <= status < 400))
        and isinstance(record, dict) and {"kind"} <= record.keys() <= {"kind", "timeout_scope"}
        and record["kind"] in ("connection", "timeout")
        and ("timeout_scope" not in record or (
            record["kind"] == "timeout" and record["timeout_scope"] in ("connect", "read", "write", "pool")
        ))
    )


def valid_route_connection_scope(scope, route):
    return (isinstance(scope, str) and scope in _CONNECTION_LABELS
            and route.get("transport_failure") == {"kind": "connection"})


def format_route_transport_failure(record, *, connection_scope=None):
    if record["kind"] == "connection":
        return _CONNECTION_LABELS.get(connection_scope, _DETAILS["transport_connection"][0])
    return _TIMEOUT_DETAILS.get(record.get("timeout_scope"), _DETAILS["transport_timeout"])[0]


def route_transport_diagnosis(route):
    """Express a validated route failure in the request diagnosis vocabulary."""
    failure = route.get("transport_failure")
    if not valid_route_transport_failure(failure, route.get("outcome"), route.get("status_code")):
        return None
    return {**failure, "kind": f"transport_{failure['kind']}"}


def unconfirmed_buffered_failure(record):
    return (
        valid_provider_failure(record) and "status_code" not in record
        and record["kind"] in {"transport_connection", "transport_timeout"}
        and record.get("timeout_scope") in (None, "connect", "read", "write", "pool")
    )


def buffered_retry_failure(record):
    """Metadata eligible for a configured resend of an unconfirmed buffered request."""
    return unconfirmed_buffered_failure(record) and (
        record["kind"] == "transport_connection" or "timeout_scope" in record
    )


def provider_failure_advice(record):
    advice = _TIMEOUT_DETAILS.get(record.get("timeout_scope"), _DETAILS[record["kind"]])[1]
    if (interval := record.get("retry_after_ms")) is None:
        return advice
    source = "Last provider" if record["kind"] == "routes_exhausted" else "Provider"
    return f"{source} advised waiting {format_elapsed_us(interval * 1_000)} before retrying. {advice}"


def format_provider_failure(record):
    label = _TIMEOUT_DETAILS.get(record.get("timeout_scope"), _DETAILS[record["kind"]])[0]
    if status := format_provider_status(record):
        source = "last " if record["kind"] == "routes_exhausted" else ""
        label += f" ({source}{status})"
    return f"{label}. {provider_failure_advice(record)}"
