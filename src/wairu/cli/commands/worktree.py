"""Operator commands for managed Git worktree assignments."""

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.worktrees import Worktrees

app = typer.Typer(help="Create and inspect managed Git worktree assignments.")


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
