"""Allocate and inspect an operator-owned spending ceiling."""

import asyncio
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
def show(
    budget_id: str, attempts: bool = False, by_workload: bool = typer.Option(
        False, "--by-workload", help="Break down settled and held amounts by workload.",
    ),
    by_route: bool = typer.Option(False, "--by-route", help="Break down usage and spending by the quoted provider route."),
) -> None:
    """Read the remaining budget, workload totals, and optional wire attempts."""
    try:
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(ledger.status(budget_id, attempts=attempts, by_workload=by_workload, by_route=by_route)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("list")
def list_budgets() -> None:
    """List allocated ceilings and available balances in the current workspace."""
    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    try:
        typer.echo(json.dumps(ledger.list_balances()))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("reconcile")
def reconcile(
    ctx: typer.Context, budget_id: str, attempt_id: str,
    capture: Path | None = typer.Option(None, "--capture", help="Retained private trace for an older attempt."),
    exchange: str | None = typer.Option(None, "--exchange", help="Select ATTEMPT.EXCHANGE in the private trace."),
) -> None:
    """Verify and settle a bound OpenRouter charge without resending inference."""
    try:
        if (capture is None) != (exchange is None):
            raise ValueError("Use --capture FILE and --exchange ATTEMPT.EXCHANGE together.")
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        config = (ctx.obj or {}).get("config_path")
        report = asyncio.run(_reconcile_openrouter(ledger, budget_id, attempt_id, config, capture, exchange))
        typer.echo(json.dumps({"budget_id": budget_id, "unit": "nanoUSD", "attempt": report}))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def _reconcile_openrouter(ledger, budget, attempt, config, capture, exchange):
    from llmcore.exceptions import LLMCoreError
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL, OpenRouterProvider
    from llmcore.providers.openrouter_spending import generation_fingerprint

    from wairu.credentials import CredentialError, open_provider_instance, openrouter_account_settings

    report, identifier = await asyncio.to_thread(ledger.openrouter_attempt, budget, attempt)
    if report["state"] in {"settled", "overrun"}:
        return report
    instance = report["quote"]["configured_instance"]
    if capture is not None:
        from wairu.sessions.trace_generation import read_trace_generation

        captured, identifier = await asyncio.to_thread(read_trace_generation, capture, exchange)
        if identifier is None or captured["instance"] != instance:
            raise ValueError("The trace exchange did not confirm a generation from the recorded provider instance.")
    if identifier is None:
        raise ValueError("This hold has no saved lookup ID. Supply a matching retained trace exchange.")
    if generation_fingerprint(identifier) != report["receipt"]["openrouter_generation_sha256"]:
        raise ValueError("The lookup ID differs from the generation bound to this attempt.")

    settings = await openrouter_account_settings(instance, config)
    try:
        async with open_provider_instance(instance, settings) as provider:
            if not isinstance(provider, OpenRouterProvider) or provider._direct_base_url() != OPENROUTER_BASE_URL:
                raise ValueError("The resolved origin differs from OpenRouter.")
            evidence = await provider.get_generation_usage(identifier, wait_for_record=True)
    except TimeoutError:
        raise ValueError("OpenRouter accounting timed out. The reservation remains held.") from None
    except (CredentialError, LLMCoreError) as exc:
        status = getattr(exc, "status_code", None)
        if status == 404:
            raise ValueError("OpenRouter has no accounting record yet. The reservation remains held.") from None
        if status in {401, 403} or isinstance(exc, CredentialError):
            raise ValueError("OpenRouter rejected the lookup. Check the recorded instance's credential.") from None
        raise ValueError("Could not read the verified charge from the recorded OpenRouter instance.") from None
    await asyncio.to_thread(ledger.finish, budget, report["owner"], attempt, None, None, charge=evidence)
    settled, _ = await asyncio.to_thread(ledger.openrouter_attempt, budget, attempt)
    return settled


@app.command("quote")
def quote(
    ctx: typer.Context, budget_id: str, route: str,
    endpoint: str | None = typer.Option(None, "--endpoint", help="Preview one public OpenRouter endpoint tariff."),
) -> None:
    """Price a guarded route, or quote each member with pool:NAME."""
    try:
        from llmcore.model_cards import get_model_card_registry
        from llmcore.routing.reservations import SpendQuote
    except ImportError as exc:
        raise typer.BadParameter("This llmcore build lacks shared spending quotes") from exc

    try:
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        balance = ledger.status(budget_id)
        if route.startswith("pool:"):
            if endpoint is not None:
                raise ValueError("Use --endpoint with an exact OpenRouter model")
            config = ctx.obj.get("config_path") if ctx.obj else None
            typer.echo(json.dumps(asyncio.run(_quote_pool(config, route.removeprefix("pool:"), balance))))
            return
        if route.startswith("openrouter:") and endpoint is not None:
            route = "openrouter/" + route.removeprefix("openrouter:")
        provider, delimiter, model = route.partition("/")
        if not provider or not delimiter or not model:
            raise ValueError("Use PROVIDER/MODEL")
        if endpoint is None:
            card = get_model_card_registry().get(provider, model)
            tariff = SpendQuote.from_card(provider, model, card, balance["output_token_limit"])
        else:
            if provider != "openrouter":
                raise ValueError("Use --endpoint with an exact OpenRouter model")
            tariff = asyncio.run(_quote_openrouter(model, endpoint, balance["output_token_limit"]))
        typer.echo(
            json.dumps(
                {
                    "budget_id": budget_id,
                    "unit": balance["unit"],
                    **({"quote_source": "openrouter_public_catalog"} if endpoint is not None else {}),
                    "quote": {key: value for key, value in asdict(tariff).items() if value is not None},
                    "ceiling": tariff.ceiling_nusd,
                    "available": balance["available"],
                    "fits_available_funds": not balance["quote_breached"]
                    and tariff.ceiling_nusd <= balance["available"],
                }
            )
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def _quote_openrouter(model, endpoint, output_limit):
    from llmcore.exceptions import ProviderError

    try:
        from llmcore.providers.openrouter_endpoint_prices import read_canonical_model, read_endpoint_prices
        from llmcore.providers.openrouter_spending import OpenRouterTextQuote
    except ImportError:
        raise ValueError("This llmcore build lacks OpenRouter endpoint quotes") from None
    try:
        canonical = await read_canonical_model(model)
        catalog = await read_endpoint_prices(model)
    except ProviderError as exc:
        raise ValueError(exc.message) from None
    return OpenRouterTextQuote.from_catalog(catalog, model, endpoint, output_limit, canonical_model=canonical)


async def _quote_pool(config, name, balance):
    from llmcore.exceptions import LLMCoreError
    from llmcore.routing.reservations import SpendQuote

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.coding_pool import CodingPool

    try:
        client = await _create_llmcore(config, None, None)
        try:
            if getattr(client, "supports_guarded_chat_pools", False) is not True:
                raise ValueError("This llmcore build lacks guarded chat pools")
            pool = CodingPool.preview(client, name, balance["output_token_limit"])
            members = []
            for offer in pool.offers:
                ceiling = SpendQuote(**offer["quote"]).ceiling_nusd
                members.append({
                    **offer, "ceiling": ceiling,
                    "fits_available_funds": not balance["quote_breached"] and ceiling <= balance["available"],
                })
        finally:
            await client.close()
    except LLMCoreError as exc:
        raise ValueError(str(exc)) from exc
    return {**balance, "pool": name, "members": members}
