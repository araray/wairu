"""Plan and operate typed Grimoire workflows in the current workspace."""

import asyncio
import json
import sqlite3
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from grimoire.exceptions import GrimoireError

from wairu.exceptions import WairuError
from wairu.sessions.journal import default_journal

app = typer.Typer(help="Run typed Grimoire workflows with durable local tool receipts.")
InputFile = Annotated[Path | None, typer.Option(help="A JSON object binding workflow inputs.")]


class Decision(str, Enum):
    approve = "approve"
    deny = "deny"


def _store():
    from wairu.sessions.workflows import Workflows

    return Workflows(default_journal(), Path.cwd().resolve())


def _operate(operation, *args):
    try:
        result = operation(*args)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
    except (GrimoireError, WairuError, OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))
    return result


def _config(ctx: typer.Context) -> dict:
    return (ctx.obj or {}).get("early_config", {})


async def _prepare(ctx: typer.Context, ritual: str, inputs: Path | None) -> dict:
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.tool_dispatch import _unique_json_fields
    from wairu.sessions.workflow_plan import MAX_DEFINITION_BYTES, compile_workflow
    from wairu.sessions.workflows import WorkflowTools

    values = {}
    if inputs is not None:
        with inputs.open("rb") as stream:
            raw = stream.read(MAX_DEFINITION_BYTES + 1)
        if len(raw) > MAX_DEFINITION_BYTES:
            raise ValueError("The workflow input file exceeds the size limit")
        values = json.loads(raw, object_pairs_hook=_unique_json_fields)
    config = _config(ctx)
    grimoire = build_grimoire_runtime(
        config.get("wairu", {}).get("grimoire", {}), validate=False
    ).grimoire
    host = await WorkflowTools.load(Path.cwd().resolve(), config)
    plan = compile_workflow(
        grimoire.get_ritual(ritual),
        values,
        host.tools,
        layer=grimoire.resolve_layer(ritual, "ritual"),
        runtime=host.digest,
    )
    await asyncio.to_thread(host.validate_static_paths, plan)
    return plan


@app.command()
def plan(ctx: typer.Context, ritual: str, inputs: InputFile = None) -> None:
    """Validate and show the graph without creating a workflow or executing tools."""
    _operate(_prepare, ctx, ritual, inputs)


@app.command("open")
def open_workflow(
    ctx: typer.Context,
    ritual: str,
    inputs: InputFile = None,
    expect: Annotated[
        str | None, typer.Option(help="Require this digest from workflow plan.")
    ] = None,
) -> None:
    """Pin a validated plan and return its durable run ID before executing tools."""

    async def admit():
        definition = await _prepare(ctx, ritual, inputs)
        if expect is not None and definition["sha256"] != expect:
            raise ValueError("Workflow plan changed since preview")
        return await asyncio.to_thread(_store().open, definition)

    _operate(admit)


@app.command()
def run(ctx: typer.Context, workflow: str) -> None:
    """Run ready steps and resume the same workflow after interruption or approval."""

    async def drive():
        from wairu.sessions.workflows import WorkflowTools

        host = await WorkflowTools.load(Path.cwd().resolve(), _config(ctx))
        return await _store().run(workflow, host)

    report = _operate(drive)
    if report["state"] in ("failed", "partial", "cancelled"):
        raise typer.Exit(1)


@app.command()
def show(workflow: str) -> None:
    """Inspect the pinned plan, approval offers and saved step outcomes."""
    _operate(_store().show, workflow)


@app.command("list")
def list_workflows(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List recent workflow runs in the current workspace."""
    _operate(_store().list, limit)


@app.command()
def decide(workflow: str, approval: str, decision: Decision) -> None:
    """Approve or deny one exact offer from the workflow's saved state."""
    _operate(_store().decide, workflow, approval, decision is Decision.approve)


@app.command()
def cancel(workflow: str) -> None:
    """Cancel an idle or interrupted workflow and keep its receipts."""
    _operate(_store().cancel, workflow)
