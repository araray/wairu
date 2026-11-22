"""Deterministic UTC occurrences for local schedule rules."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
DEFAULT_APPROVAL_TTL = 24 * 60 * 60
MAX_APPROVAL_TTL = 7 * DEFAULT_APPROVAL_TTL


def _epoch_seconds(value: datetime) -> int:
    return (value - _EPOCH) // timedelta(seconds=1)


_LAST = _epoch_seconds(datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc))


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

    @classmethod
    def parse(
        cls, at: str | None, every: int | None, wall_time: str | None,
        zone: str | None, weekday: str | None,
    ) -> ScheduleRule:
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

    def first(self, floor: int) -> int | None:
        """Return the first occurrence at or after the requested UTC second."""
        if floor > _LAST:
            return None
        if self.anchor_utc is None:
            return next(self._calendar(floor), None)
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
        if self.interval_seconds is not None:
            missed = (through - first) // self.interval_seconds
            return first + missed * self.interval_seconds, missed
        if self.anchor_utc is not None:
            return first, 0
        latest, missed = first, 0
        for due in self._calendar(first + 1):
            if due > through:
                break
            latest = due
            missed += 1
        return latest, missed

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
                instant = wall.replace(tzinfo=zone, fold=0).astimezone(timezone.utc)
                if instant.astimezone(zone).replace(tzinfo=None) == wall:
                    due = _epoch_seconds(instant)
                    if due >= floor:
                        yield due
                day += step
        except OverflowError:
            return
