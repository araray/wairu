"""Allocate and inspect an operator-owned spending ceiling."""

import json
import sqlite3
from dataclasses import asdict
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


@app.command("quote")
def quote(budget_id: str, route: str) -> None:
    """Price one full-context text dispatch from a local PROVIDER/MODEL card."""
    try:
        from llmcore.model_cards import get_model_card_registry
        from llmcore.routing.reservations import SpendQuote
    except ImportError as exc:
        raise typer.BadParameter("This llmcore build lacks shared spending quotes") from exc

    try:
        provider, delimiter, model = route.partition("/")
        if not provider or not delimiter or not model:
            raise ValueError("Use PROVIDER/MODEL")
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        balance = ledger.status(budget_id)
        card = get_model_card_registry().get(provider, model)
        tariff = SpendQuote.from_card(provider, model, card, balance["output_token_limit"])
        typer.echo(
            json.dumps(
                {
                    "budget_id": budget_id,
                    "unit": balance["unit"],
                    "quote": asdict(tariff),
                    "ceiling": tariff.ceiling_nusd,
                    "available": balance["available"],
                    "fits_available_funds": not balance["quote_breached"]
                    and tariff.ceiling_nusd <= balance["available"],
                }
            )
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
