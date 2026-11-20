"""Allocate and inspect an operator-owned spending ceiling."""

import json
import sqlite3
from pathlib import Path

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.spending import BudgetLedger, usd_limit

app = typer.Typer(help="Manage shared USD budgets in this workspace.")


@app.command("create")
def create(
    usd: str = typer.Option(..., "--usd"), max_output_tokens: int = typer.Option(1200, min=1)
) -> None:
    """Create a durable budget that can be reused across swarms and councils."""
    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    try:
        budget = ledger.create(usd_limit(usd), max_output_tokens)
        typer.echo(json.dumps(ledger.status(budget)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("show")
def show(budget_id: str, attempts: bool = False) -> None:
    """Read the remaining budget and optionally each wire attempt without network access."""
    try:
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(ledger.status(budget_id, attempts=attempts)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
