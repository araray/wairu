"""Diagnose differences in exact provider resends without retaining input values."""

import re

from wairu.sessions.journal import contract_digest

_LABELS = {
    "input": "request or tool feedback",
    "history": "saved conversation history",
    "tools": "tool declarations",
    "route": "model route",
    "providers": "provider settings",
    "routing": "routing settings",
    "context": "context settings",
    "runtime": "llmcore runtime settings",
    "recovery": "saved recovery context",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def buffered_retry_opening(protocol: dict) -> dict:
    enabled = protocol.get("coding_retry_unsent_once", True)
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.coding_retry_unsent_once must be a boolean")
    return {"coding_retry_unsent_once": True} if enabled else {}


def coding_request_config(config, receipts):
    """Capture effective request settings, with defaults scoped to the admission."""
    sections = {key: config.get(key, {}) for key in ("providers", "routing", "context_management", "llmcore")}
    drop = set()
    if receipts.headless_pool_scope:
        drop.update(("default_provider", "default_model"))
    elif (not receipts.interactive and "llmcore_bootstrap" in receipts.opened
          and sections["llmcore"].get("default_model") is None):
        drop.add("default_model")
    if drop:
        sections["llmcore"] = {key: value for key, value in sections["llmcore"].items() if key not in drop}
    return sections


def replay_parts(basis: dict) -> dict[str, str]:
    config = basis["config"]
    fields = {
        "input": basis["input"],
        "history": basis["history"],
        "tools": basis["tools"],
        "route": [basis["route"], config.get("worker_route"), config.get("worker_replay_scope")],
        "providers": config["providers"],
        "routing": config["routing"],
        "context": config["context_management"],
        "runtime": config["llmcore"],
        "recovery": [basis["handoff"], basis.get("rolling_cut"), basis["context_retry"]],
    }
    return {key: contract_digest({"value": value}) for key, value in fields.items()}


def valid_replay_parts(value) -> bool:
    return (
        isinstance(value, dict) and value.keys() == _LABELS.keys()
        and all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in value.values())
    )


def differing_replay_parts(original, current) -> tuple[str, ...]:
    if not valid_replay_parts(original) or not valid_replay_parts(current):
        return ()
    return tuple(key for key in _LABELS if original[key] != current[key])


def differing_replay_config(original, config) -> tuple[str, ...]:
    """Diagnose config drift before reconstructing an interactive request."""
    if not valid_replay_parts(original):
        return ()
    return tuple(
        key for key, section in (("providers", "providers"), ("routing", "routing"), ("runtime", "llmcore"))
        if original[key] != contract_digest({"value": config.get(section, {})})
    )


def replay_change_labels(value) -> str:
    if not isinstance(value, (tuple, list)) or any(not isinstance(key, str) or key not in _LABELS for key in value):
        return ""
    return ", ".join(_LABELS[key] for key in _LABELS if key in value)


def parse_retry_read_timeout(value: str) -> int:
    seconds = value.strip()
    if not re.fullmatch(r"[0-9]{1,10}", seconds) or not 0 < int(seconds) <= 2**31 - 1:
        raise ValueError("Enter a positive whole number of seconds up to 2147483647.")
    return int(seconds)
