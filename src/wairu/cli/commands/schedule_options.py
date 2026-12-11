"""Timing options shared by the worktree and typed workflow schedules."""

import json
import time
from typing import Annotated

import typer

from wairu.sessions.schedule_rules import ScheduleRule, scheduled_time

At = Annotated[str | None, typer.Option(help="Absolute due time with a timezone offset.")]
Every = Annotated[
    int | None, typer.Option(help="Fixed interval in seconds, anchored to --at.", min=1)
]
LocalTime = Annotated[str | None, typer.Option(help="Daily or weekly local time in HH:MM format.")]
Zone = Annotated[str | None, typer.Option(help="IANA timezone for a local time or cron.")]
Weekday = Annotated[
    str | None, typer.Option(help="Optional weekday (mon through sun) for a weekly rule.")
]
Revision = Annotated[int, typer.Option(help="Expected revision from schedule show.", min=1)]
Cron = Annotated[str | None, typer.Option(help="Five-field cron expression. Supply --timezone.")]
RRule = Annotated[str | None, typer.Option(help="Two lines with DTSTART and RRULE, including the zone.")]


def timing_rule(at, every, local_time, timezone, weekday, *, cron=None, rrule=None) -> ScheduleRule:
    try:
        return ScheduleRule.parse(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def preview(
    at: At = None,
    every: Every = None,
    local_time: LocalTime = None,
    timezone: Zone = None,
    weekday: Weekday = None,
    from_time: Annotated[
        str | None, typer.Option("--from", help="Preview from this absolute time.")
    ] = None,
    cron: Cron = None,
    rrule: RRule = None,
) -> None:
    """Preview the next three due instants without opening a journal."""
    rule = timing_rule(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule)
    try:
        floor = scheduled_time(from_time) if from_time is not None else rule.anchor_utc
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--from") from exc
    typer.echo(json.dumps(rule.preview(int(time.time()) if floor is None else floor)))
