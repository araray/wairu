"""History limits for an individual Darwin turn."""

from copy import copy

_HISTORY_FIELDS = {
    "iterations": "max_history_iterations",
    "excerpt_chars": "max_history_observation_chars",
    "finalize_iterations": "finalize_history_iterations",
    "finalize_excerpt_chars": "finalize_history_observation_chars",
}
HISTORY_RETRY_OPTION = "retry_history_iterations"
FINALIZE_RETRY_OPTION = "retry_finalize_history_iterations"
RETRY_PRESERVE_REPEATED_RESULTS = "retry_preserve_repeated_results"
RETRY_PRESERVE_FINDING_LINES = "retry_preserve_finding_lines"
RETRY_HISTORY_EXCERPT = "retry_excerpt_chars"
FINALIZE_RETRY_EXCERPT = "retry_finalize_excerpt_chars"
RETRY_EXCERPT_FIELDS = frozenset({RETRY_HISTORY_EXCERPT, FINALIZE_RETRY_EXCERPT})


def retry_history_iterations(config: dict, *, finalize: bool = False) -> int:
    option = FINALIZE_RETRY_OPTION if finalize else HISTORY_RETRY_OPTION
    limit = config.get(option, 0)
    if type(limit) is not int or limit < 0:
        raise ValueError(f"[wairu.darwin].{option} must be a nonnegative integer.")
    return limit


def preserve_repeated_retry_results(config: dict, *, default: bool = False) -> bool:
    enabled = config.get(RETRY_PRESERVE_REPEATED_RESULTS, default)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{RETRY_PRESERVE_REPEATED_RESULTS} must be a boolean.")
    return enabled


def preserve_retry_finding_lines(config: dict) -> bool:
    enabled = config.get(RETRY_PRESERVE_FINDING_LINES, True)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{RETRY_PRESERVE_FINDING_LINES} must be a boolean.")
    return enabled


def darwin_history_limits(config: dict) -> dict[str, int]:
    limits = config.get("history_limits", {})
    if not isinstance(limits, dict) or not limits.keys() <= (
        _HISTORY_FIELDS.keys() | RETRY_EXCERPT_FIELDS
    ):
        raise ValueError("[wairu.darwin].history_limits must contain recognized history limits.")
    for name, value in limits.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"[wairu.darwin.history_limits].{name} must be a positive integer.")
    if RETRY_HISTORY_EXCERPT in limits and not retry_history_iterations(config):
        raise ValueError("[wairu.darwin.history_limits].retry_excerpt_chars requires a positive retry_history_iterations.")
    if FINALIZE_RETRY_EXCERPT in limits and not retry_history_iterations(config, finalize=True):
        raise ValueError(
            "[wairu.darwin.history_limits].retry_finalize_excerpt_chars requires a positive retry_finalize_history_iterations."
        )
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


def darwin_history_rows(limits, *, retry_iterations=0, finalize_retry_iterations=0, preserve_repeated_results=False):
    policies = (
        ("Decision", limits.get("iterations"), limits.get("excerpt_chars")),
        ("Synthesis", limits.get("finalize_iterations"), limits.get("finalize_excerpt_chars")),
        ("Retry", retry_iterations, limits.get(RETRY_HISTORY_EXCERPT) if retry_iterations else None),
        ("Synthesis retry", finalize_retry_iterations, limits.get(FINALIZE_RETRY_EXCERPT) if finalize_retry_iterations else None),
    )
    for phase, count, size in policies:
        details = []
        if count:
            unit = "iteration" if count == 1 else "iterations"
            details.append(f"{count:,} {unit}")
        if size:
            details.append(f"{size:,} characters per excerpt")
        if preserve_repeated_results and phase in {"Retry", "Synthesis retry"} and count:
            details.append("keeps original reads")
        if details:
            yield " · ".join([f"{phase} history", *details])
