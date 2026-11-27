"""Classify model request failures using typed evidence and fixed public text."""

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
    "provider_configuration": ("Provider configuration error", "Check the selected route and credential source with /status providers."),
    "provider_error": ("Provider request failed", "Check the selected route and credential source with /status providers."),
}
_HTTP_KINDS = {401: "authentication", 402: "quota", 403: "permission", 404: "missing_endpoint_or_model", 429: "rate_limit"}
_QUOTA_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})


def _error_status(value):
    return type(value) is int and 400 <= value <= 599


def provider_failure_metadata(error, *, observed_status=None, observed_failure=False):
    """Return only a known category and optional typed provider metadata."""
    from httpx import NetworkError, TimeoutException
    from llmcore.exceptions import (
        ConfigError, ContextLengthError, NoTargetAvailableError, ProviderError, StreamCompletionUnconfirmed,
    )

    chain = []
    current = error
    while isinstance(current, BaseException) and len(chain) < 6:
        chain.append(current)
        current = getattr(current, "last_error", None) or getattr(current, "original_exception", None) or current.__cause__
    provider = next((exc for exc in chain if isinstance(exc, ProviderError)), None)
    status = getattr(provider, "status_code", None)
    if not _error_status(status):
        status = observed_status if _error_status(observed_status) else None
    original = getattr(provider, "original_exception", None)
    code = getattr(original, "code", None)
    if any(isinstance(exc, NoTargetAvailableError) for exc in chain):
        kind = "routes_exhausted"
    elif any(isinstance(exc, ContextLengthError) for exc in chain):
        kind = "context_limit"
    elif status == 429 and isinstance(code, str) and code in _QUOTA_CODES:
        kind = "quota"
    elif status is not None:
        kind = _HTTP_KINDS.get(status, "service_error" if status >= 500 else "request_rejected")
    elif any(isinstance(exc, StreamCompletionUnconfirmed) for exc in chain):
        kind = "stream_unconfirmed"
    elif any(isinstance(exc, (TimeoutError, TimeoutException)) for exc in chain):
        kind = "transport_timeout"
    elif any(isinstance(exc, (ConnectionError, NetworkError)) for exc in chain):
        kind = "transport_connection"
    elif any(isinstance(exc, ConfigError) for exc in chain):
        kind = "provider_configuration"
    elif provider is not None or observed_failure:
        kind = "provider_error"
    else:
        return None
    return {"kind": kind, **({"status_code": status} if status is not None else {})}


def valid_provider_failure(record):
    return (
        isinstance(record, dict) and {"kind"} <= record.keys() <= {"kind", "status_code"}
        and isinstance(record["kind"], str) and record["kind"] in _DETAILS
        and ("status_code" not in record or _error_status(record["status_code"]))
    )


def provider_failure_advice(record):
    return _DETAILS[record["kind"]][1]


def format_provider_failure(record):
    label = _DETAILS[record["kind"]][0]
    if status := record.get("status_code"):
        source = "last " if record["kind"] == "routes_exhausted" else ""
        label += f" ({source}HTTP {status})"
    return f"{label}. {provider_failure_advice(record)}"
