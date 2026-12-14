"""Capacity recorded in typed workflow review plans."""

from wairu.sessions.stream_idle import stream_idle_seconds_from_config
from wairu.sessions.swarm_member_limits import MAX_MEMBER_SECONDS, MAX_MEMBERS
from wairu.sessions.usage import nonnegative_usd

DEFAULT_REVIEW_MEMBERS = 16
DEFAULT_REPORT_BYTES = 32 * 1024
PEER_WAIT = "wait_for_peer_reservations"
STREAM_IDLE = "stream_idle_seconds"
_BOUNDS = {
    "max_members": (2, MAX_MEMBERS),
    "max_parallel": (1, MAX_MEMBERS),
    "max_iterations_per_child": (1, 64),
    "timeout_seconds": (1, MAX_MEMBER_SECONDS),
    "report_bytes": (8 * 1024, 64 * 1024),
}


def _check_integer(key, value, bound):
    low, high = bound
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Set wairu.subagents.{key} to an integer from {low} to {high}")
    return value


def validate_review_profile(profile):
    required = _BOUNDS.keys() | {"max_cost_per_child"}
    if not isinstance(profile, dict) or not required <= profile.keys() <= required | {PEER_WAIT, STREAM_IDLE}:
        raise ValueError("Invalid workflow Swarm profile")
    for key, bound in _BOUNDS.items():
        _check_integer(key if key == "max_parallel" else f"workflow_{key}", profile[key], bound)
    if nonnegative_usd(profile["max_cost_per_child"]) is None:
        raise ValueError("Set wairu.subagents.max_cost_per_child to a finite nonnegative number")
    if profile["max_parallel"] > profile["max_members"]:
        raise ValueError("Workflow Swarm parallelism exceeds its admitted roster limit")
    if PEER_WAIT in profile and type(profile[PEER_WAIT]) is not bool:
        raise ValueError(f"Set wairu.subagents.workflow_{PEER_WAIT} to true or false")
    if STREAM_IDLE in profile:
        stream_idle_seconds_from_config(profile)


def review_profile(raw, protocol=None):
    members = raw.get("workflow_max_members", DEFAULT_REVIEW_MEMBERS)
    _check_integer("workflow_max_members", members, _BOUNDS["max_members"])
    try:
        # The shared subagent settings already accept numeric strings.
        parallel = max(1, int(raw.get("max_parallel", 3)))
        iterations = max(1, int(raw.get("max_iterations_per_child", 8)))
        cost = float(raw.get("max_cost_per_child") or 0.0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Use numeric max_parallel, max_iterations_per_child and max_cost_per_child settings") from exc
    requested_iterations = _check_integer(
        "workflow_max_iterations_per_child", raw.get("workflow_max_iterations_per_child", 3),
        _BOUNDS["max_iterations_per_child"],
    )
    profile = {
        "max_members": members,
        "max_parallel": min(parallel, members),
        "max_iterations_per_child": min(iterations, requested_iterations),
        "timeout_seconds": raw.get("workflow_timeout_seconds", 180),
        "report_bytes": raw.get("workflow_report_bytes", DEFAULT_REPORT_BYTES),
        "max_cost_per_child": cost,
        PEER_WAIT: raw.get(f"workflow_{PEER_WAIT}", raw.get(PEER_WAIT, True)),
    }
    if isinstance(protocol, dict) and STREAM_IDLE in protocol:
        profile[STREAM_IDLE] = stream_idle_seconds_from_config(protocol) or 0
    validate_review_profile(profile)
    return profile
