"""Bounds for operator-selected swarm reviewer time limits."""

MAX_MEMBER_SECONDS = 7200


def valid_member_timeout(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_MEMBER_SECONDS


def check_member_timeout(value: object) -> None:
    if not valid_member_timeout(value):
        raise ValueError(f"member_timeout_seconds must be an integer from 1 to {MAX_MEMBER_SECONDS}")
