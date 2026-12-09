"""Public labels for recorded context retry stops."""

from dataclasses import asdict

RETRY_EXHAUSTED = "The recorded turn exhausted its context retry"
REQUEST_CHANGED = "The coding request changed after the context rejection"
MANDATORY_INPUT_OVERFLOW = "The context retry still exceeded mandatory input"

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


def record_context_rejection(receipt):
    serialize = getattr(receipt, "record", None)
    return serialize() if callable(serialize) else asdict(receipt)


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
