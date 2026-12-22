"""Configuration and public evidence for recorded context retries."""

from dataclasses import asdict

RETRY_EXHAUSTED = "The recorded turn exhausted its context retry"
REQUEST_CHANGED = "The coding request changed after the context rejection"
MANDATORY_INPUT_OVERFLOW = "The context retry still exceeded mandatory input"

_NATIVE_APIS = {
    "responses": (("openai", "kimi", "deepseek"), "Responses API"),
    "anthropic_messages": (("anthropic", "commandcode"), "Messages API"),
}
_LEGACY_CODES = {
    RETRY_EXHAUSTED: "retry_exhausted",
    REQUEST_CHANGED: "request_changed",
    MANDATORY_INPUT_OVERFLOW: "mandatory_input_overflow",
}
_LABELS = {
    "retry_exhausted": "Retry allowance exhausted",
    "request_changed": "Request changed after rejection",
    "projection_unavailable": "No usable history or feedback cut",
    "mandatory_input_overflow": "Mandatory input still exceeds the window",
    "retry_refused": "Retry refused before dispatch",
}


def direct_input_window_from_config(protocol, *, reactive):
    enabled = protocol.get("direct_input_window_preflight", False)
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.direct_input_window_preflight must be a boolean")
    if enabled and not reactive:
        raise ValueError("direct_input_window_preflight requires reactive compaction")
    return enabled


def record_context_rejection(receipt):
    serialize = getattr(receipt, "record", None)
    return serialize() if callable(serialize) else asdict(receipt)


def serving_context_counts(proof: dict) -> tuple[int, int] | None:
    actual, window = proof.get("serving_input_tokens"), proof.get("serving_context_window")
    if (proof.get("api", "chat_completions") == "chat_completions" and type(actual) is int and type(window) is int
            and 0 < window < actual < 2**63):
        return actual, window
    return None


def counted_context_input(proof: dict) -> int | None:
    count, limit = proof.get("counted_input_tokens"), proof.get("input_limit")
    if (native_context_api(proof) == "responses" and type(count) is int and type(limit) is int
            and 0 <= limit < count < 2**63):
        return count
    return None


def measured_native_context_excess(refusal: dict) -> int:
    """Estimate the savings needed from a definitive serialized-input rejection."""
    proof = refusal.get("rejection", {})
    if "limits" in proof or "preparation_source" in proof:
        return 0
    tokens, size = proof.get("input_tokens"), proof.get("input_bytes")
    if type(tokens) is not int or type(size) is not int or tokens <= 0 or size <= 0:
        return 0
    if refusal.get("request_not_sent") is True:
        limit = proof.get("input_limit")
        if type(limit) is not int or limit < 0:
            return 0
        if counted := counted_context_input(proof):
            tokens = max(tokens, counted)
    else:
        window, reserve = proof.get("context_window"), proof.get("reserved_tokens")
        if ("input_limit" in proof or type(window) is not int or window <= 0
                or type(reserve) is not int or reserve < 0):
            return 0
        limit = max(0, window - reserve)
        if counts := serving_context_counts(proof):
            actual, serving_window = counts
            # Keep the retry's response reserve when using server-reported prompt counts.
            return max(tokens - limit, actual - max(0, serving_window - reserve))
    return max(0, tokens - limit)


def native_context_api(rejection):
    api = rejection.get("api")
    if isinstance(api, str) and api in _NATIVE_APIS and rejection.get("provider") in _NATIVE_APIS[api][0]:
        return api
    return None


def native_context_api_label(api):
    return _NATIVE_APIS[api][1] if isinstance(api, str) and api in _NATIVE_APIS else None


def project_context_retry_stop(code, reason, *, not_sent):
    if not isinstance(code, str) or code not in _LABELS:
        code = _LEGACY_CODES.get(reason, "unspecified") if isinstance(reason, str) else "unspecified"
    return {"code": code, "request_not_sent": not_sent is True or code == "mandatory_input_overflow"}


def format_context_retry_stop(stop):
    code = stop["code"]
    label = _LABELS.get(code, "Context retry stopped")
    if stop["request_not_sent"] and code != "retry_refused":
        label += " · retry request not sent"
    return label


def saved_context_stop(turn):
    """Project the terminal decision without copying request or provider text."""
    if not (stop := turn.context_retry_stop):
        return None
    return {
        "step": stop["step"], "sequence": stop["sequence"],
        **project_context_retry_stop(stop.get("code"), stop.get("reason"), not_sent=stop.get("not_sent")),
        "retry_budget": {"limit": turn.max_context_retries, "used": turn.context_retry_count},
    }
