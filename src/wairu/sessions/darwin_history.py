"""History limits for an individual Darwin turn."""

from copy import copy

_HISTORY_FIELDS = {
    "iterations": "max_history_iterations",
    "excerpt_chars": "max_history_observation_chars",
    "finalize_iterations": "finalize_history_iterations",
    "finalize_excerpt_chars": "finalize_history_observation_chars",
}


def darwin_history_limits(config: dict) -> dict[str, int]:
    limits = config.get("history_limits", {})
    if not isinstance(limits, dict) or not limits.keys() <= _HISTORY_FIELDS.keys():
        raise ValueError("[wairu.darwin].history_limits must contain recognized history limits.")
    for name, value in limits.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"[wairu.darwin.history_limits].{name} must be a positive integer.")
    return dict(limits)


def limit_darwin_history(cycle, limits):
    """Set llmcore's history limits on a copy of the shared cycle."""
    changes = {_HISTORY_FIELDS[key]: value for key, value in limits.items()}
    if not all(hasattr(cycle, key) for key in changes):
        raise ValueError("The installed llmcore cannot apply the recorded Darwin history limits.")
    selected = copy(cycle)
    for key, value in changes.items():
        setattr(selected, key, value)
    return selected


def darwin_history_rows(limits):
    for phase, prefix in (("Decision", ""), ("Synthesis", "finalize_")):
        details = []
        if count := limits.get(f"{prefix}iterations"):
            unit = "iteration" if count == 1 else "iterations"
            details.append(f"{count:,} {unit}")
        if size := limits.get(f"{prefix}excerpt_chars"):
            details.append(f"{size:,} characters per excerpt")
        if details:
            yield " · ".join([f"{phase} history", *details])
