"""Inspect model catalog details."""

import asyncio
import json

import typer

model_app = typer.Typer(help="Inspect model catalogs.", no_args_is_help=True)


@model_app.command("endpoints")
def endpoints(
    model: str = typer.Argument(..., metavar="AUTHOR/MODEL", help="Exact OpenRouter model slug."),
    endpoint: str | None = typer.Option(None, "--endpoint", help="Select one exact upstream endpoint tag."),
    as_json: bool = typer.Option(False, "--json", help="Print the public catalog observation as JSON."),
) -> None:
    """Read the public OpenRouter endpoint catalog. No key is required."""
    from wairu.repl.model_endpoints import (
        format_openrouter_model_endpoints,
        openrouter_model_endpoints,
    )

    try:
        report = asyncio.run(openrouter_model_endpoints(model, endpoint))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report, ensure_ascii=False) if as_json else format_openrouter_model_endpoints(report))
