"""Offline inspection of OpenSpec and Spec Kit projects."""

from pathlib import Path

import typer

from wairu.specflow import SpecError, SpecSettings, display_status, emit_json, inspect_item, status

app = typer.Typer(no_args_is_help=True, help="Inspect and run OpenSpec and Spec Kit workflows.")


def _settings(ctx: typer.Context) -> SpecSettings:
    return SpecSettings.from_config((ctx.obj or {}).get("early_config", {}))


def _status(ctx, framework, json_output, *, include_items=True, archived=False):
    try:
        snapshot = status(Path.cwd(), _settings(ctx), framework, archived=archived, include_items=include_items)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    typer.echo(emit_json(snapshot) if json_output else display_status(snapshot))


def _error(exc, json_output):
    error = exc if isinstance(exc, SpecError) else SpecError("unavailable", str(exc))
    if json_output:
        typer.echo(emit_json(error.record()))
    else:
        typer.echo(str(error), err=True)
        if error.candidates:
            typer.echo("Choices · " + " · ".join(error.candidates), err=True)
    raise typer.Exit(2)


@app.command()
def detect(ctx: typer.Context, framework: str | None = None, json_output: bool = typer.Option(False, "--json")):
    """Find the workflow projects that contain the current directory."""
    _status(ctx, framework, json_output, include_items=False)


@app.command("status")
def status_command(ctx: typer.Context, framework: str | None = None,
                   json_output: bool = typer.Option(False, "--json")):
    """Show workflow artifacts, active selections and task counts."""
    _status(ctx, framework, json_output)


@app.command("list")
def list_command(ctx: typer.Context, framework: str | None = None, archived: bool = False,
                 json_output: bool = typer.Option(False, "--json")):
    """List current items, or archived OpenSpec changes."""
    _status(ctx, framework, json_output, archived=archived)


@app.command()
def show(ctx: typer.Context, framework: str, item: str | None = None, archived: bool = False,
         json_output: bool = typer.Option(False, "--json")):
    """Inspect one change or feature, including its file revisions."""
    try:
        snapshot = inspect_item(Path.cwd(), _settings(ctx), framework, item, archived=archived)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    typer.echo(emit_json(snapshot) if json_output else display_status({"projects": [snapshot]}))


@app.command()
def validate(ctx: typer.Context, framework: str, item: str | None = None,
             json_output: bool = typer.Option(False, "--json")):
    """Check a selected item's native structure and artifact readability."""
    try:
        snapshot = inspect_item(Path.cwd(), _settings(ctx), framework, item)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    selected = snapshot["items"][0]
    valid = not selected["issues"] and not selected["unsupported"]
    snapshot = {**snapshot, "schema": "wairu.spec.validation/v1", "valid": valid, "validator": "wairu-native"}
    typer.echo(emit_json(snapshot) if json_output else display_status({"projects": [snapshot]}))
    if not valid:
        raise typer.Exit(1)
