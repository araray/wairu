"""Calendar recurrence arithmetic shared by the durable schedule registries."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import lcm, prod
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil.rrule import rrulestr

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SECOND = timedelta(seconds=1)
DAY = timedelta(days=1)
_LATEST_WALL = datetime(9999, 12, 31, 23, 59, 59)
_EARLIEST_WALL = datetime(1, 1, 1)
LAST_UTC = (_LATEST_WALL.replace(tzinfo=timezone.utc) - EPOCH) // SECOND
_DAYS_IN_CYCLE = 146_097
_CYCLES = {
    "MINUTELY": _DAYS_IN_CYCLE * 1440,
    "HOURLY": _DAYS_IN_CYCLE * 24,
    "DAILY": _DAYS_IN_CYCLE,
    "WEEKLY": _DAYS_IN_CYCLE // 7,
    "MONTHLY": 4800,
    "YEARLY": 400,
}
_WEEKDAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
_CRON_MONTHS = {
    name: i
    for i, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        1,
    )
}
_CRON_WEEKDAYS = {
    name: i for i, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
_PARTS = {
    "BYSECOND": (0, 59),
    "BYMINUTE": (0, 59),
    "BYHOUR": (0, 23),
    "BYMONTHDAY": (-31, 31),
    "BYYEARDAY": (-366, 366),
    "BYWEEKNO": (-53, 53),
    "BYMONTH": (1, 12),
    "BYSETPOS": (-366, 366),
}
_START = re.compile(r"DTSTART(?::([0-9]{8}T[0-9]{6})Z|;TZID=([^:;\s]+):([0-9]{8}T[0-9]{6}))")
_UTC_TIME = re.compile(r"[0-9]{8}T[0-9]{6}Z")
_BYDAY = re.compile(r"(?:[+-]?([1-9]|[1-4][0-9]|5[0-3]))?(MO|TU|WE|TH|FR|SA|SU)")
_CRON_TERM = re.compile(r"(\*|[0-9]+|[A-Z]{3})(?:-([0-9]+|[A-Z]{3}))?(?:/([0-9]+))?")
# Bound per-tick materialization for complex missed windows. Dense UTC rules use arithmetic.
MAX_CATCHUP = 200_000


class RecurrenceCatchupLimit(ValueError):
    """Stop before a long calendar scan can monopolize the schedule journal."""


def _offset_time(utc, zone):
    try:
        return (EPOCH + utc * SECOND).astimezone(zone).replace(tzinfo=None)
    except OverflowError:
        return _EARLIEST_WALL if utc < 0 else _LATEST_WALL


def resolve_wall(wall, zone):
    """Skip nonexistent wall times and select the earlier instant at an overlap."""
    try:
        instant = wall.replace(tzinfo=zone, fold=0).astimezone(timezone.utc)
        if instant.astimezone(zone).replace(tzinfo=None) == wall:
            return (instant - EPOCH) // SECOND
    except OverflowError:
        pass
    return None


def _bounded_wall(wall, *, days):
    try:
        return wall + timedelta(days=days)
    except OverflowError:
        return _LATEST_WALL


def _cron_field(field, low, high, names=None):
    def value(token):
        number = names[token] if names and token in names else int(token)
        if not low <= number <= high:
            raise ValueError(f"Use a cron value from {low} through {high}")
        return number

    values = set()
    for term in field.split(","):
        match = _CRON_TERM.fullmatch(term)
        if match is None:
            raise ValueError("Use cron values, ranges, lists or steps")
        start, end, step = match.groups()
        stride = int(step) if step else 1
        if start == "*":
            if end:
                raise ValueError("Cron wildcard cannot begin a range")
            first, last = low, high
        else:
            first = value(start)
            last = value(end) if end is not None else high if step else first
        if stride < 1 or first > last:
            raise ValueError("Use an ascending cron range and a positive step")
        values.update(range(first, last + 1, stride))
    return values


@dataclass(frozen=True)
class CronRecurrence:
    times: tuple[int, ...]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    either_day: bool

    def _dates(self, start, stop):
        day = start
        while day <= stop:
            if day.month in self.months:
                dom, dow = day.day in self.days, (day.weekday() + 1) % 7 in self.weekdays
                matches = dom or dow if self.either_day else dom and dow
                if matches:
                    yield day
            if day == stop:
                break
            day += DAY

    def instants(self, floor, zone, limit=None):
        start = _offset_time(floor, zone)
        upper = LAST_UTC if limit is None else limit
        stop = _offset_time(upper, zone)
        # For first-occurrence searches the calendar shape repeats every 400 years.
        bound = (
            min(stop, _bounded_wall(start, days=_DAYS_IN_CYCLE)) if limit is None else stop
        ).date()
        for day in self._dates(start.date(), bound):
            midnight = datetime.combine(day, datetime.min.time())
            for minute in self.times:
                due = resolve_wall(midnight + timedelta(minutes=minute), zone)
                if due is not None and floor <= due <= upper:
                    yield due

    def utc_coalesce(self, first, through):
        start, stop = _offset_time(first + 1, timezone.utc), _offset_time(through, timezone.utc)
        latest, missed = first, 0
        for day in self._dates(start.date(), stop.date()):
            low = (
                (start.hour * 60 + start.minute + bool(start.second)) if day == start.date() else 0
            )
            high = (stop.hour * 60 + stop.minute) if day == stop.date() else 1439
            left, right = bisect_left(self.times, low), bisect_right(self.times, high)
            if right > left:
                missed += right - left
                midnight = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
                latest = (midnight - EPOCH) // SECOND + 60 * self.times[right - 1]
        return latest, missed


@lru_cache(maxsize=128)
def cron_recurrence(expression):
    fields = expression.upper().split()
    if len(expression) > 1024 or len(fields) != 5:
        raise ValueError("Supply the five cron fields in order (minute hour day month weekday)")
    minute, hour, day, month, weekday = fields
    minutes, hours = _cron_field(minute, 0, 59), _cron_field(hour, 0, 23)
    months, weekdays = (
        _cron_field(month, 1, 12, _CRON_MONTHS),
        _cron_field(weekday, 0, 7, _CRON_WEEKDAYS),
    )
    cron = CronRecurrence(
        tuple(sorted(h * 60 + m for h in hours for m in minutes)),
        frozenset(_cron_field(day, 1, 31)),
        frozenset(months),
        frozenset(d % 7 for d in weekdays),
        not (day.startswith("*") or weekday.startswith("*")),
    )
    if next(cron._dates(datetime(2000, 1, 1).date(), datetime(2399, 12, 31).date()), None) is None:
        raise ValueError("Cron does not match a calendar day")
    return cron


def _basic_time(text):
    return datetime(
        int(text[:4]),
        int(text[4:6]),
        int(text[6:8]),
        int(text[9:11]),
        int(text[11:13]),
        int(text[13:15]),
    )


def _integer(text, low, high):
    if not re.fullmatch(r"[+-]?[0-9]{1,16}", text) or not low <= int(text) <= high:
        raise ValueError(f"Use an RRULE value from {low} through {high}")
    return int(text)


def _period_number(wall, frequency, week_start):
    days = wall.toordinal() - 1
    if frequency == "YEARLY":
        return wall.year - 1
    if frequency == "MONTHLY":
        return (wall.year - 1) * 12 + wall.month - 1
    if frequency == "WEEKLY":
        return (days - week_start) // 7
    return {
        "DAILY": days,
        "HOURLY": days * 24 + wall.hour,
        "MINUTELY": days * 1440 + wall.hour * 60 + wall.minute,
    }[frequency]


def _period_start(number, frequency, week_start):
    if frequency == "YEARLY":
        return datetime(number + 1, 1, 1)
    if frequency == "MONTHLY":
        return datetime(number // 12 + 1, number % 12 + 1, 1)
    if frequency == "WEEKLY":
        return _EARLIEST_WALL + timedelta(days=max(0, number * 7 + week_start))
    if frequency == "DAILY":
        return _EARLIEST_WALL + timedelta(days=number)
    if frequency == "HOURLY":
        return _EARLIEST_WALL + timedelta(hours=number)
    return _EARLIEST_WALL + timedelta(minutes=number)


@dataclass(frozen=True)
class RuleRecurrence:
    start: datetime
    zone: ZoneInfo
    expression: str
    frequency: str
    interval: int
    week_start: int
    count: int | None
    until: int
    fixed_seconds: int | None

    def instants(self, floor, limit=None):
        upper = min(LAST_UTC if limit is None else limit, self.until)
        if floor > upper:
            return
        if self.fixed_seconds is not None:
            anchor = resolve_wall(self.start, self.zone)
            end = (
                min(upper, anchor + (self.count - 1) * self.fixed_seconds) if self.count else upper
            )
            steps = max(0, (floor - anchor + self.fixed_seconds - 1) // self.fixed_seconds)
            yield from range(anchor + steps * self.fixed_seconds, end + 1, self.fixed_seconds)
            return
        lower_wall = max(self.start, _offset_time(floor, self.zone))
        anchor = self.start
        if self.count is None:
            index = _period_number(self.start, self.frequency, self.week_start)
            lower = _period_number(lower_wall, self.frequency, self.week_start)
            aligned = index + (lower - index) // self.interval * self.interval
            anchor = max(self.start, _period_start(aligned, self.frequency, self.week_start))
        utc_wall = _offset_time(upper, timezone.utc)
        wall_limit = _bounded_wall(utc_wall, days=1)
        if limit is None and self.count is None:
            origin = _period_number(anchor, self.frequency, self.week_start)
            search = origin + lcm(_CYCLES[self.frequency], self.interval)
            try:
                wall_limit = min(wall_limit, _period_start(search, self.frequency, self.week_start))
            except (ValueError, OverflowError):
                pass
        library = rrulestr(self.expression, dtstart=anchor).replace(until=wall_limit)
        seen = 0
        for wall in library:
            due = resolve_wall(wall, self.zone)
            if due is None:
                continue
            if due > upper:
                break
            if due >= floor:
                yield due
            seen += 1
            if self.count is not None and seen == self.count:
                break

    def utc_coalesce(self, first, through):
        upper = min(through, self.until)
        if self.count is not None:
            upper = min(
                upper, resolve_wall(self.start, self.zone) + (self.count - 1) * self.fixed_seconds
            )
        missed = max(0, (upper - first) // self.fixed_seconds)
        return first + missed * self.fixed_seconds, missed


def _rule_parts(line):
    if not line.startswith("RRULE:"):
        raise ValueError("Supply one DTSTART line followed by one RRULE line")
    fields = {}
    for clause in line[6:].split(";"):
        name, sep, value = clause.partition("=")
        if (
            not sep
            or not value
            or name in fields
            or name
            not in {
                *_PARTS,
                "FREQ",
                "INTERVAL",
                "COUNT",
                "UNTIL",
                "WKST",
                "BYDAY",
            }
        ):
            raise ValueError("Unknown, missing or repeated RRULE part")
        fields[name] = value
    return fields


@lru_cache(maxsize=128)
def rule_recurrence(expression):
    lines = expression.strip().splitlines()
    if len(expression) > 2048 or len(lines) != 2 or not (match := _START.fullmatch(lines[0])):
        raise ValueError("Supply DTSTART with UTC Z or IANA TZID, followed by one RRULE line")
    utc, zone_name, local = match.groups()
    zone = ZoneInfo(zone_name or "UTC")
    start = _basic_time(utc or local)
    if resolve_wall(start, zone) is None:
        raise ValueError("RRULE DTSTART must exist in the supplied timezone")
    fields = _rule_parts(lines[1].upper())
    frequency = fields.get("FREQ")
    if frequency not in _CYCLES:
        raise ValueError("RRULE FREQ must be MINUTELY, HOURLY, DAILY, WEEKLY, MONTHLY or YEARLY")
    interval = _integer(fields.get("INTERVAL", "1"), 1, 2**53 - 1)
    count = _integer(fields.pop("COUNT"), 1, 1000) if "COUNT" in fields else None
    end = fields.pop("UNTIL", None)
    until = LAST_UTC
    if end is not None:
        if count is not None or not _UTC_TIME.fullmatch(end):
            raise ValueError("Supply UTC UNTIL or COUNT, with one end condition per rule")
        until = resolve_wall(_basic_time(end), timezone.utc)
        if until < resolve_wall(start, zone):
            raise ValueError("RRULE UNTIL precedes DTSTART")
    week = fields.setdefault("WKST", "MO")
    if week not in _WEEKDAYS:
        raise ValueError("Use an RRULE weekday for WKST")
    original_by = {name for name in fields if name.startswith("BY")}
    if frequency in ("MINUTELY", "HOURLY") and original_by:
        raise ValueError("Minutely and hourly schedules take INTERVAL, COUNT or UNTIL")
    if ("BYMONTHDAY" in fields and frequency not in ("MONTHLY", "YEARLY")) or (
        {"BYYEARDAY", "BYWEEKNO"} & fields.keys() and frequency != "YEARLY"
    ):
        raise ValueError("RRULE date selectors require a monthly or yearly frequency")
    for name in original_by & _PARTS.keys():
        values = [_integer(part, *_PARTS[name]) for part in fields[name].split(",")]
        if len(set(values)) != len(values) or (_PARTS[name][0] < 0 and 0 in values):
            raise ValueError("Use distinct nonzero signed RRULE selectors")
        if name == "BYSECOND" and len(values) != 1:
            raise ValueError("A schedule supports one second within a minute")
    if "BYDAY" in fields:
        parts = fields["BYDAY"].split(",")
        matches = [_BYDAY.fullmatch(part) for part in parts]
        if not all(matches) or len(
            {(int(match[0][:-2] or 0), match[2]) for match in matches}
        ) != len(parts):
            raise ValueError("Invalid or repeated RRULE weekday")
        if any(match[1] for match in matches) and (
            frequency not in ("MONTHLY", "YEARLY") or "BYWEEKNO" in fields
        ):
            raise ValueError("Ordinal RRULE weekdays require monthly or yearly calendar days")
    duration = {"DAILY": 1, "WEEKLY": 7, "MONTHLY": 31, "YEARLY": 366}.get(frequency, 1)
    if (
        duration * prod(len(fields.get(name, "").split(",")) for name in ("BYHOUR", "BYMINUTE"))
        > 10_080
    ):
        raise ValueError("RRULE expands to more than 10,080 candidates per period")
    if "BYSETPOS" in fields and (len(original_by) < 2 or len(fields["BYSETPOS"].split(",")) > 31):
        raise ValueError("RRULE BYSETPOS needs a BY selector and up to 31 positions")

    # Keep RFC defaults explicit when seeking to a later period instead of the original DTSTART.
    if not {"BYWEEKNO", "BYYEARDAY", "BYMONTHDAY", "BYDAY"} & fields.keys():
        if frequency == "YEARLY":
            fields.setdefault("BYMONTH", str(start.month))
        if frequency in ("YEARLY", "MONTHLY"):
            fields["BYMONTHDAY"] = str(start.day)
        if frequency == "WEEKLY":
            fields["BYDAY"] = _WEEKDAYS[start.weekday()]
    if frequency not in ("HOURLY", "MINUTELY"):
        fields.setdefault("BYHOUR", str(start.hour))
    if frequency != "MINUTELY":
        fields.setdefault("BYMINUTE", str(start.minute))
    fields.setdefault("BYSECOND", str(start.second))
    normalized = "RRULE:" + ";".join(f"{name}={value}" for name, value in fields.items())
    rrulestr(normalized, dtstart=start)
    fixed = (
        interval * (60 if frequency == "MINUTELY" else 3600)
        if zone.key == "UTC" and frequency in ("HOURLY", "MINUTELY")
        else None
    )
    return RuleRecurrence(
        start, zone, normalized, frequency, interval, _WEEKDAYS.index(week), count, until, fixed
    )


def validate_expression(expression, *, cron, zone=None):
    try:
        if cron:
            ZoneInfo(zone)
            cron_recurrence(expression)
        else:
            rule_recurrence(expression)
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError("Choose an available IANA timezone") from exc
