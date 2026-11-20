"""Read local coding turn receipts without starting plugins or contacting a model."""

import json
import sqlite3
from pathlib import Path

import typer

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import default_journal

app = typer.Typer(help="Inspect recorded coding turns in this workspace.")


@app.command("list")
def list_turns(limit: int = typer.Option(50, min=1, max=500)) -> None:
    """Show recent turn IDs, newest first."""
    try:
        rows = default_journal().streams(str(Path.cwd().resolve()), "coding", limit=limit)
    except FileNotFoundError:
        rows = []
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows))


@app.command("show")
def show_turn(turn_id: str, events: bool = False) -> None:
    """Show committed call states. Include private prompt and tool content with --events."""
    try:
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id)
        if events:
            rows = list(turn.journal.replay(turn.workspace, turn.category, turn.id))
            typer.echo(json.dumps(rows, ensure_ascii=False))
        else:
            turn.load()
            typer.echo(json.dumps(turn.status(), ensure_ascii=False))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
