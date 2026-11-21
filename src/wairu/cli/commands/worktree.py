"""Operator commands for managed Git worktree assignments."""

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.worktrees import Worktrees

app = typer.Typer(help="Manage Git worktree assignments and prepare reviewed changes.")


def _run(command: str, *args) -> None:
    try:
        worktrees = Worktrees(default_journal(), Path.cwd())
        result = getattr(worktrees, command)(*args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command()
def create(
    path: Path,
    target: Annotated[str, typer.Option(help="Local target branch to pin.")],
    owns: Annotated[list[str] | None, typer.Option(help="Owned repository-relative path.")] = None,
) -> None:
    """Reserve and check out a private branch in an unused directory."""
    _run("create", path, target, owns or [])


@app.command()
def show(assignment: str) -> None:
    """Show one assignment, its immutable base and its current checkout state."""
    _run("show", assignment)


@app.command("list")
def list_worktrees(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List worktree assignments in this repository."""
    _run("list", limit)


@app.command()
def retry(assignment: str) -> None:
    """Finish provisioning a reserved assignment when its original path is still safe."""
    _run("retry", assignment)


@app.command()
def review(
    assignment: str,
    base: Annotated[str, typer.Option(help="Exact target commit reviewed.")],
    head: Annotated[str, typer.Option(help="Exact assignment commit reviewed.")],
    reviewer: Annotated[str, typer.Option(help="Reviewer identity to record.")],
    decision: Annotated[str, typer.Option(help="Use approve or changes-requested.")],
    check: Annotated[list[str] | None, typer.Option(help="Reported test result or evidence.")] = None,
) -> None:
    """Record a verdict against the exact diff, with optional test evidence."""
    _run("review", assignment, base, head, reviewer, decision, check or [])


@app.command()
def prepare(
    assignment: str,
    review_seq: Annotated[int, typer.Option("--review", min=1, help="Sequence of an approval.")],
) -> None:
    """Publish a verified fast-forward branch for the operator to integrate."""
    _run("prepare", assignment, review_seq)
