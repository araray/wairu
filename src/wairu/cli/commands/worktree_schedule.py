"""Operator controls for recurring managed-worktree handoffs."""

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.cli.commands.schedule_options import (
    At,
    Cron,
    Every,
    LocalTime,
    Revision,
    RRule,
    Weekday,
    Zone,
    preview,
    timing_rule,
)
from wairu.sessions.journal import default_journal
from wairu.sessions.worktree_schedules import WorktreeSchedules
from wairu.sessions.worktrees import Worktrees

app = typer.Typer(help="Manage durable one-shot and recurring handoff schedules.")

app.command()(preview)


def _operate(method, *args, **kwargs):
    try:
        schedules = WorktreeSchedules(Worktrees(default_journal(), Path.cwd()))
        result = getattr(schedules, method)(*args, **kwargs)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command()
def create(
    assignment: str,
    base: Annotated[str, typer.Option(help="Exact target base commit.")],
    head: Annotated[str, typer.Option(help="Exact committed candidate.")],
    at: At = None,
    every: Every = None,
    local_time: LocalTime = None,
    timezone: Zone = None,
    weekday: Weekday = None,
    cron: Cron = None,
    rrule: RRule = None,
) -> None:
    """Enroll a pinned candidate and its timing rule."""
    _operate(
        "create", (assignment, base, head),
        timing_rule(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule),
    )


@app.command()
def edit(
    schedule: str,
    revision: Revision,
    assignment: Annotated[str | None, typer.Option(help="Replacement worktree assignment.")] = None,
    base: Annotated[str | None, typer.Option(help="Replacement exact target base.")] = None,
    head: Annotated[str | None, typer.Option(help="Replacement exact committed candidate.")] = None,
    at: At = None,
    every: Every = None,
    local_time: LocalTime = None,
    timezone: Zone = None,
    weekday: Weekday = None,
    cron: Cron = None,
    rrule: RRule = None,
) -> None:
    """Replace the timing rule and optionally enroll a new candidate."""
    target = None
    if assignment is not None or base is not None or head is not None:
        if assignment is None or base is None or head is None:
            raise typer.BadParameter(
                "Supply all of --assignment, --base and --head to replace the candidate"
            )
        target = (assignment, base, head)
    _operate(
        "change",
        schedule,
        revision,
        "edit",
        rule=timing_rule(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule),
        target=target,
    )


@app.command()
def show(schedule: str) -> None:
    """Inspect a schedule, the next three due times and the last handoff ID."""
    _operate("show", schedule)


@app.command("list")
def list_schedules(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List schedules in this Git repository."""
    _operate("list", limit)


@app.command()
def history(
    schedule: str,
    after: Annotated[int, typer.Option(min=0)] = 0,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 50,
) -> None:
    """Read durable definition changes, deliveries and skipped occurrences."""
    _operate("history", schedule, after, limit)


@app.command()
def pause(schedule: str, revision: Revision) -> None:
    """Pause this schedule and cancel any unclaimed occurrence."""
    _operate("change", schedule, revision, "pause")


@app.command()
def resume(schedule: str, revision: Revision) -> None:
    """Resume future delivery on the original timing rule."""
    _operate("change", schedule, revision, "resume")


@app.command()
def delete(schedule: str, revision: Revision) -> None:
    """Disable the schedule and preserve its history."""
    _operate("change", schedule, revision, "delete")
