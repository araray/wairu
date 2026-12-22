"""History limits for an individual Darwin turn."""

from copy import copy

_HISTORY_FIELDS = {
    "iterations": "max_history_iterations",
    "excerpt_chars": "max_history_observation_chars",
    "finalize_iterations": "finalize_history_iterations",
    "finalize_excerpt_chars": "finalize_history_observation_chars",
}
HISTORY_RETRY_OPTION = "retry_history_iterations"
RETRY_HISTORY_EXCERPT = "retry_excerpt_chars"


def retry_history_iterations(config: dict) -> int:
    limit = config.get(HISTORY_RETRY_OPTION, 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("[wairu.darwin].retry_history_iterations must be a nonnegative integer.")
    return limit


def darwin_history_limits(config: dict) -> dict[str, int]:
    limits = config.get("history_limits", {})
    if not isinstance(limits, dict) or not limits.keys() <= (_HISTORY_FIELDS.keys() | {RETRY_HISTORY_EXCERPT}):
        raise ValueError("[wairu.darwin].history_limits must contain recognized history limits.")
    for name, value in limits.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"[wairu.darwin.history_limits].{name} must be a positive integer.")
    if RETRY_HISTORY_EXCERPT in limits and not retry_history_iterations(config):
        raise ValueError("[wairu.darwin.history_limits].retry_excerpt_chars requires a positive retry_history_iterations.")
    return dict(limits)


def limit_darwin_history(cycle, limits):
    """Set llmcore's history limits on a copy of the shared cycle."""
    changes = {_HISTORY_FIELDS[key]: value for key, value in limits.items() if key in _HISTORY_FIELDS}
    if not changes:
        return cycle
    if not all(hasattr(cycle, key) for key in changes):
        raise ValueError("The installed llmcore cannot apply the recorded Darwin history limits.")
    selected = copy(cycle)
    for key, value in changes.items():
        setattr(selected, key, value)
    return selected


def darwin_history_rows(limits, *, retry_iterations=0):
    policies = (
        ("Decision", limits.get("iterations"), limits.get("excerpt_chars")),
        ("Synthesis", limits.get("finalize_iterations"), limits.get("finalize_excerpt_chars")),
        ("Retry", retry_iterations, limits.get(RETRY_HISTORY_EXCERPT) if retry_iterations else None),
    )
    for phase, count, size in policies:
        details = []
        if count:
            unit = "iteration" if count == 1 else "iterations"
            details.append(f"{count:,} {unit}")
        if size:
            details.append(f"{size:,} characters per excerpt")
        if details:
            yield " · ".join([f"{phase} history", *details])
