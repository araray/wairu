"""Inspect the durable roster for local review batches from a second terminal."""

import json
import sqlite3
from pathlib import Path

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm

app = typer.Typer(help="Inspect persisted review swarms in the current workspace.")


@app.command("list")
def list_batches(limit: int = typer.Option(50, min=1, max=500)) -> None:
    """List recent authorized batches in this workspace, newest first."""
    try:
        rows = default_journal().streams(str(Path.cwd().resolve()), "swarm", limit=limit)
    except FileNotFoundError:
        rows = []
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows))


@app.command("status")
def status(batch_id: str) -> None:
    """Show the last committed state and result for every member in item order."""
    try:
        roster = read_swarm(default_journal(), str(Path.cwd().resolve()), batch_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(roster))
