"""Shared bounds for native Swarm rosters and worker time limits."""

MAX_MEMBERS = 128
MAX_MEMBER_SECONDS = 7200


def valid_member_timeout(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_MEMBER_SECONDS


def check_member_timeout(value: object) -> None:
    if not valid_member_timeout(value):
        raise ValueError(f"member_timeout_seconds must be an integer from 1 to {MAX_MEMBER_SECONDS}")


def parse_member_timeout(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or len(value) > len(str(MAX_MEMBER_SECONDS)):
        raise ValueError(f"--member-timeout requires seconds from 1 to {MAX_MEMBER_SECONDS}")
    seconds = int(value)
    check_member_timeout(seconds)
    return seconds
