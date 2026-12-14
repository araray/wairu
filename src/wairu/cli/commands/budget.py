"""Allocate and inspect an operator-owned spending ceiling."""

import asyncio
import inspect
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import typer

from wairu.config import load_default_config
from wairu.credentials import CredentialError, _load_provider_config, _provider_entries, provider_instance_name
from wairu.sessions.journal import default_journal
from wairu.sessions.managed_accounting import DEFAULT_ACCOUNTING_WAIT_SECONDS, MAX_ACCOUNTING_WAIT_SECONDS
from wairu.sessions.spending import MAX_SETTLEMENT_WAIT_SECONDS, BudgetLedger, usd_limit
from wairu.sessions.swarm_routes import canonical_worker_route, split_route

app = typer.Typer(help="Manage shared USD budgets in this workspace.")


@app.command("create")
def create(
    ctx: typer.Context,
    usd: str = typer.Option(..., "--usd"),
    max_output_tokens: int | None = typer.Option(None, min=1),
    council_max_output_tokens: int | None = typer.Option(
        None, "--council-max-output-tokens", min=1, help="Separate per-request ceiling for Council on this budget.",
    ),
    accounting_wait_seconds: int = typer.Option(
        DEFAULT_ACCOUNTING_WAIT_SECONDS, "--accounting-wait-seconds", min=0, max=MAX_ACCOUNTING_WAIT_SECONDS,
        help="Wait for the charge on a saved OpenRouter coding, swarm, or council reply. Use 0 to skip polling.",
    ),
    settlement_wait_seconds: int | None = typer.Option(
        None, "--settlement-wait-seconds", min=0, max=MAX_SETTLEMENT_WAIT_SECONDS,
        help="Wait this long for the local journal when committing a confirmed charge. Use 0 for the journal default.",
    ),
) -> None:
    """Create a durable budget that can be reused across swarms and councils."""
    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    try:
        defaults = load_default_config()["wairu"]["budget"]
        settings = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("budget", {})
        output = settings.get("max_output_tokens", defaults["max_output_tokens"]) if max_output_tokens is None else max_output_tokens
        council_output = council_max_output_tokens
        if council_output is None and max_output_tokens is None:
            council_output = settings.get("council_max_output_tokens", defaults["council_max_output_tokens"])
        settlement_wait = (settings.get("settlement_wait_seconds", defaults["settlement_wait_seconds"])
                           if settlement_wait_seconds is None else settlement_wait_seconds)
        budget = ledger.create(usd_limit(usd), output, accounting_wait_seconds=accounting_wait_seconds,
                               council_output_limit=council_output, settlement_wait_seconds=settlement_wait)
        typer.echo(json.dumps(ledger.status(budget)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("extend")
def extend(
    budget_id: str,
    usd: str | None = typer.Option(None, "--usd", help="New total limit in USD."),
    council_max_output_tokens: int | None = typer.Option(
        None, "--council-max-output-tokens", min=1, help="New per-request Council ceiling for future openings.",
    ),
) -> None:
    """Raise a workspace budget ceiling and keep its attempt history."""
    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    try:
        typer.echo(json.dumps(ledger.extend(budget_id, usd_limit(usd) if usd is not None else None,
                                            council_output_limit=council_max_output_tokens)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("show")
def show(
    budget_id: str, attempts: bool = False, by_workload: bool = typer.Option(
        False, "--by-workload", help="Break down settled and held amounts by workload.",
    ),
    by_route: bool = typer.Option(False, "--by-route", help="Break down usage and spending by the quoted provider route."),
    changes: bool = typer.Option(False, "--changes", help="Show authorized budget increases."),
) -> None:
    """Read the remaining budget, workload totals, and optional wire attempts."""
    try:
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(ledger.status(
            budget_id, attempts=attempts, by_workload=by_workload, by_route=by_route, changes=changes,
        )))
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
    ctx: typer.Context, budget_id: str,
    attempt_id: str | None = typer.Argument(
        None, help="Check just this attempt. Omit to check all pending OpenRouter charges once.",
    ),
    capture: Path | None = typer.Option(None, "--capture", help="Retained private trace for an older attempt."),
    exchange: str | None = typer.Option(None, "--exchange", help="Select ATTEMPT.EXCHANGE in the private trace."),
) -> None:
    """Settle available OpenRouter charges without resending inference."""
    from wairu.sessions.openrouter_recovery import reconcile_openrouter_budget, reconcile_openrouter_charge

    try:
        if (capture is None) != (exchange is None):
            raise ValueError("Use --capture FILE and --exchange ATTEMPT.EXCHANGE together.")
        if capture is not None and attempt_id is None:
            raise ValueError("Select a spending attempt when reconciling a retained trace exchange.")
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        config = (ctx.obj or {}).get("config_path")
        if attempt_id is None:
            typer.echo(json.dumps(asyncio.run(reconcile_openrouter_budget(ledger, budget_id, config_path=config))))
            return
        report = asyncio.run(reconcile_openrouter_charge(
            ledger, budget_id, attempt_id, config_path=config, capture=capture, exchange=exchange, allow_cancelled=True,
        ))
        typer.echo(json.dumps({"budget_id": budget_id, "unit": "nanoUSD", "attempt": report}))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("quote")
def quote(
    ctx: typer.Context, budget_id: str, route: str,
    endpoint: str | None = typer.Option(None, "--endpoint", help="Preview one public OpenRouter endpoint tariff."),
) -> None:
    """Price an INSTANCE:MODEL route or quote each member with pool:NAME."""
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
        provider, model = split_route(canonical_worker_route(route))
        provider = provider_instance_name(provider)
        if provider is None:
            raise ValueError("Use INSTANCE:MODEL")
        config_path = (ctx.obj or {}).get("config_path")
        config = _load_provider_config(SimpleNamespace(config_path=config_path), load_dotenv_file=False)
        settings = _provider_entries(config).get(provider, {})
        adapter = settings.get("type", provider)
        catalog_only = endpoint is not None
        if adapter == "openrouter" and not catalog_only:
            endpoint = settings.get("guarded_endpoint")
            if not isinstance(endpoint, str) or not endpoint:
                raise ValueError("Set guarded_endpoint for this OpenRouter instance or select --endpoint.")
        if endpoint is None:
            card = get_model_card_registry().get(provider, model)
            tariff = SpendQuote.from_card(provider, model, card, balance["output_token_limit"])
        else:
            if adapter != "openrouter":
                raise ValueError("Use --endpoint with an exact OpenRouter model")
            tariff = asyncio.run(_quote_openrouter(
                model, endpoint, balance["output_token_limit"], instance=provider, local_tools=not catalog_only,
            ))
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
    except (CredentialError, ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def _quote_openrouter(model, endpoint, output_limit, *, instance, local_tools):
    from llmcore.exceptions import ProviderError

    try:
        from llmcore.providers.openrouter_endpoint_prices import read_canonical_model, read_endpoint_prices
        from llmcore.providers.openrouter_spending import OpenRouterTextQuote
    except ImportError:
        raise ValueError("This llmcore build lacks OpenRouter endpoint quotes") from None
    try:
        canonical = await read_canonical_model(model)
        scope = {"endpoint": endpoint} if "endpoint" in inspect.signature(read_endpoint_prices).parameters else {}
        catalog = await read_endpoint_prices(model, **scope)
    except ProviderError as exc:
        raise ValueError(exc.message) from None
    return OpenRouterTextQuote.from_catalog(
        catalog, model, endpoint, output_limit, configured_instance=instance, canonical_model=canonical,
        local_tools=local_tools,
    )


async def _quote_pool(config, name, balance):
    from llmcore.exceptions import LLMCoreError
    from llmcore.routing.reservations import SpendQuote

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.coding_pool import CodingPool

    try:
        client = await _create_llmcore(config, None, None, require_default_provider=False, disable_warm_up=True)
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
