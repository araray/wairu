"""Inspect and manage destination-bound provider credentials from a local shell."""

import asyncio
import json
from types import SimpleNamespace

import typer

from wairu import credentials
from wairu.repl.catalog_cache import cache_profile

auth_app = typer.Typer(help="Inspect provider credentials and manage keys in the system keyring.", no_args_is_help=True)


def _profile(ctx: typer.Context) -> SimpleNamespace:
    path = (ctx.obj or {}).get("config_path")
    return SimpleNamespace(config_path=path, _catalog_cache_profile=cache_profile(path))


@auth_app.command("list")
def list_providers(
    ctx: typer.Context,
    provider: str | None = typer.Argument(None, help="Configured provider instance. Defaults to all instances."),
    as_json: bool = typer.Option(False, "--json", help="Print credential sources and destinations as JSON."),
) -> None:
    """List credential sources and setup metadata."""
    try:
        report = credentials.provider_credential_report(_profile(ctx), provider)
    except credentials.CredentialError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    if not report["providers"]:
        typer.echo("No provider instances configured.")
    for entry in report["providers"]:
        fields = [entry["instance"], entry["source"]]
        if destination := entry["destination"]:
            fields.append(destination)
        if environment := entry["environment_variable"]:
            fields.append(environment)
        typer.echo(" · ".join(fields))
    if notice := report.get("keyring_notice"):
        typer.echo(notice)


@auth_app.command()
def add(ctx: typer.Context, provider: str = typer.Argument(help="Configured provider instance.")) -> None:
    """Enter or replace a key through a hidden prompt and save it to the keyring."""
    saved, message = asyncio.run(credentials.register_provider_credential(_profile(ctx), provider))
    typer.echo(message, err=not saved)
    if not saved:
        raise typer.Exit(1)


@auth_app.command()
def remove(ctx: typer.Context, provider: str = typer.Argument(help="Configured provider instance.")) -> None:
    """Remove the saved key for this provider's current destination."""
    try:
        typer.echo(asyncio.run(credentials.remove_saved_provider_credential(_profile(ctx), provider)))
    except credentials.CredentialError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
