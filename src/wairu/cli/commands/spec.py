"""Offline inspection of OpenSpec and Spec Kit projects."""

from pathlib import Path

import typer

from wairu.spec_scope import scope_for_admission
from wairu.spec_workflows import prepare, workflow_for, workflow_prompt
from wairu.specflow import (
    SpecError,
    SpecSettings,
    display_status,
    emit_json,
    initialize,
    inspect_item,
    status,
)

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
def show(ctx: typer.Context, framework: str, item: str | None = typer.Argument(None), archived: bool = False,
         json_output: bool = typer.Option(False, "--json")):
    """Inspect one change or feature, including its file revisions."""
    try:
        snapshot = inspect_item(Path.cwd(), _settings(ctx), framework, item, archived=archived)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    typer.echo(emit_json(snapshot) if json_output else display_status({"projects": [snapshot]}))


@app.command()
def validate(ctx: typer.Context, framework: str, item: str | None = typer.Argument(None),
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


@app.command()
def context(ctx: typer.Context, framework: str, action: str | None = typer.Argument(None),
            request: str = typer.Argument(""),
            item: str | None = typer.Option(None, "--item")):
    """Show the resolved authoring context without contacting a model."""
    try:
        workflow = workflow_for(framework, action)
        record = prepare(Path.cwd(), _settings(ctx), workflow, request, selector=item)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, True)
    typer.echo(emit_json(record))


@app.command("init")
def init_project(ctx: typer.Context, framework: str, json_output: bool = typer.Option(False, "--json")):
    """Initialize the stock workflow in the current directory."""
    try:
        result = initialize(Path.cwd(), _settings(ctx), framework)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    typer.echo(emit_json(result) if json_output else (
        f"Created {result['created'][0]}" if result["created"] else f"{framework} already initialized."
    ))


@app.command()
def run(ctx: typer.Context, framework: str, action: str, request: str = typer.Argument(""),
        item: str | None = typer.Option(None, "--item"),
        provider: str | None = typer.Option(None, "--provider"),
        model: str | None = typer.Option(None, "--model"),
        route: str | None = typer.Option(None, "--route"),
        review_tools: bool = typer.Option(False, "--review-tools"),
        allow_tool: list[str] | None = typer.Option(None, "--allow-tool", help="Approve this scoped tool by name."),
        trace_file: Path | None = typer.Option(None, "--trace-file"),
        json_output: bool = typer.Option(False, "--json")):
    """Run a workflow in a recorded Lite turn under the current approval policy."""
    from wairu.cli.commands.print_cmd import print_command

    options = ctx.obj or {}
    try:
        workflow = workflow_for(framework, action)
        admission = prepare(Path.cwd(), _settings(ctx), workflow, request, selector=item)
        prompt = workflow_prompt(workflow, admission)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    raise typer.Exit(print_command(
        prompt, config=options.get("config_path"), early_config=options.get("early_config"),
        provider=provider, model=model, route=route, engine="lite", record_turn=True,
        spec_workflow_scope=scope_for_admission(admission),
        review_tools=review_tools, output_format="json" if json_output else "text",
        allowed_tools=",".join(allow_tool) if allow_tool else None,
        trace_file=trace_file, trace_context=trace_file is not None,
    ))
