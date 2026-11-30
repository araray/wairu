"""Deterministic UTC occurrences for local schedule rules."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from wairu.sessions.schedule_recurrence import (
    EPOCH as _EPOCH,
)
from wairu.sessions.schedule_recurrence import (
    LAST_UTC as _LAST,
)
from wairu.sessions.schedule_recurrence import (
    MAX_CATCHUP,
    RecurrenceCatchupLimit,
    cron_recurrence,
    resolve_wall,
    rule_recurrence,
    validate_expression,
)

_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
KINDS = ("worktree", "workflow")
ACTIONS = ("pause", "resume", "edit", "delete")
TIMING_FIELDS = ("at", "every", "local_time", "timezone", "weekday", "cron", "rrule")
DEFAULT_APPROVAL_TTL = 24 * 60 * 60
MAX_APPROVAL_TTL = 7 * DEFAULT_APPROVAL_TTL


def _epoch_seconds(value: datetime) -> int:
    return (value - _EPOCH) // timedelta(seconds=1)


def local_owner_uid() -> int | None:
    return os.geteuid() if hasattr(os, "geteuid") else None


def scheduled_time(text: str) -> int:
    """Normalize one explicit, timezone-qualified due instant to UTC epoch seconds."""
    try:
        due = datetime.fromisoformat(text)
        if due.tzinfo is None:
            raise ValueError
        utc = due.astimezone(timezone.utc)
        if due.microsecond or utc.microsecond:
            raise ValueError
        return _epoch_seconds(utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Choose a due time with a UTC offset and whole seconds") from exc


def format_due(utc: int) -> str:
    return (_EPOCH + timedelta(seconds=utc)).isoformat().removesuffix("+00:00") + "Z"


@dataclass(frozen=True)
class ScheduleRule:
    anchor_utc: int | None = None
    interval_seconds: int | None = None
    wall_time: str | None = None
    zone: str | None = None
    weekday: int | None = None
    cron: str | None = None
    rrule: str | None = None

    @classmethod
    def parse(
        cls, at: str | None, every: int | None, wall_time: str | None,
        zone: str | None, weekday: str | None,
        *, cron: str | None = None, rrule: str | None = None,
    ) -> ScheduleRule:
        if cron is not None or rrule is not None:
            if any(value is not None for value in (at, every, wall_time, weekday)):
                raise ValueError("Choose one absolute, local-time, cron or RRULE schedule")
            if cron is not None and rrule is None and zone is not None:
                validate_expression(cron, cron=True, zone=zone)
                return cls(cron=" ".join(cron.upper().split()), zone=zone)
            if rrule is not None and cron is None and zone is None:
                validate_expression(rrule, cron=False)
                return cls(rrule="\n".join(rrule.strip().splitlines()))
            raise ValueError("Choose --cron with --timezone, or --rrule with its own DTSTART timezone")
        if at is not None:
            if wall_time is not None or zone is not None or weekday is not None:
                raise ValueError("Choose --at with optional --every, or a local time and timezone")
            if every is not None and not 1 <= every <= _LAST:
                raise ValueError("Choose a positive interval in seconds")
            return cls(anchor_utc=scheduled_time(at), interval_seconds=every)
        if every is not None or wall_time is None or zone is None:
            raise ValueError("Choose --at with optional --every, or --local-time and --timezone")
        if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", wall_time):
            raise ValueError("Choose a local time in HH:MM format")
        try:
            ZoneInfo(zone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Choose an available IANA timezone") from exc
        if weekday is not None and weekday.lower() not in _WEEKDAYS:
            raise ValueError("Choose a weekday from mon, tue, wed, thu, fri, sat or sun")
        return cls(wall_time=wall_time, zone=zone, weekday=_WEEKDAYS.index(weekday.lower()) if weekday else None)

    @property
    def protocol_version(self):
        return 2 if self.cron is not None or self.rrule is not None else 1

    def record(self):
        return {key: value for key, value in asdict(self).items()
                if key not in ("cron", "rrule") or value is not None}

    def first(self, floor: int) -> int | None:
        """Return the first occurrence at or after the requested UTC second."""
        if floor > _LAST:
            return None
        if self.anchor_utc is None:
            return next(self._instants(floor), None)
        anchor = self.anchor_utc
        if floor <= anchor:
            return anchor
        if self.interval_seconds is None:
            return None
        interval = self.interval_seconds
        due = anchor + ((floor - anchor + interval - 1) // interval) * interval
        return due if due <= _LAST else None

    def preview(self, floor: int, limit: int = 3) -> list[str]:
        result = []
        for _ in range(limit):
            due = self.first(floor)
            if due is None:
                break
            result.append(format_due(due))
            floor = due + 1
        return result

    def coalesce(self, first: int, through: int) -> tuple[int, int]:
        """Return the latest due instant and the count of earlier due instants."""
        if through <= first:
            return first, 0
        if self.interval_seconds is not None:
            missed = (through - first) // self.interval_seconds
            return first + missed * self.interval_seconds, missed
        if self.anchor_utc is not None:
            return first, 0
        if self.cron is not None and self.zone == "UTC":
            return cron_recurrence(self.cron).utc_coalesce(first, through)
        if self.rrule is not None and (rule := rule_recurrence(self.rrule)).fixed_seconds is not None:
            return rule.utc_coalesce(first, through)
        latest, missed = first, 0
        for due in self._instants(first + 1, limit=through):
            if due > through:
                break
            latest = due
            missed += 1
            if self.protocol_version == 2 and missed > MAX_CATCHUP:
                raise RecurrenceCatchupLimit("Too many missed calendar occurrences for one schedule tick")
        return latest, missed

    def _instants(self, floor, *, limit=None):
        if self.cron is not None:
            return cron_recurrence(self.cron).instants(floor, ZoneInfo(self.zone), limit)
        if self.rrule is not None:
            return rule_recurrence(self.rrule).instants(floor, limit)
        return self._calendar(floor)

    def _calendar(self, floor: int) -> Iterator[int]:
        if self.zone is None or self.wall_time is None:
            raise ValueError("Calendar schedule is missing a timezone or wall time")
        try:
            zone = ZoneInfo(self.zone)
            day = (_EPOCH + timedelta(seconds=floor)).astimezone(zone).date()
            wall_time = time.fromisoformat(self.wall_time)
            step = timedelta(days=1)
            if self.weekday is not None:
                day += timedelta(days=(self.weekday - day.weekday()) % 7)
                step = timedelta(days=7)
            while True:
                wall = datetime.combine(day, wall_time)
                due = resolve_wall(wall, zone)
                if due is not None and due >= floor:
                    yield due
                day += step
        except OverflowError:
            return
