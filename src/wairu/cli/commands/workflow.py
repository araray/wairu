"""Plan and operate typed Grimoire workflows in the current workspace."""

import asyncio
import json
import sqlite3
from base64 import b64encode
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from grimoire.exceptions import GrimoireError

from wairu.exceptions import WairuError
from wairu.sessions.journal import default_journal
from wairu.sessions.tool_artifacts import RANGE_LIMIT

app = typer.Typer(help="Run typed Grimoire workflows with durable local tool receipts.")
InputFile = Annotated[Path | None, typer.Option(help="A JSON object binding workflow inputs.")]
ModelRoute = Annotated[
    str | None, typer.Option(help="Exact INSTANCE/MODEL for model and swarm steps.")
]
ModelBudget = Annotated[
    str | None, typer.Option(help="Workspace spending budget for model and swarm steps.")
]
ModelTokens = Annotated[
    int | None,
    typer.Option(help="Per-step output cap, further limited by the budget.", min=1, max=1600),
]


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


@asynccontextmanager
async def _model_client(ctx: typer.Context, instance: str, model: str):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.print_cmd import _create_llmcore

    try:
        client = await _create_llmcore((ctx.obj or {}).get("config_path"), instance, model)
    except LLMCoreError as exc:
        raise ValueError("The workflow model client could not be initialized") from exc
    try:
        yield client
    finally:
        await client.close()


async def _prepare(
    ctx: typer.Context,
    ritual: str,
    inputs: Path | None,
    model_route: str | None,
    budget: str | None,
    model_tokens: int | None,
) -> dict:
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.tool_dispatch import _unique_json_fields
    from wairu.sessions.workflow_models import DEFAULT_OUTPUT_TOKENS, enroll_model, route_parts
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
    model = None
    if model_route is not None or budget is not None or model_tokens is not None:
        if not model_route or not budget:
            raise ValueError("Model steps require both --model-route and --budget")
        instance, model_name = route_parts(model_route)
        store = _store()
        ledger = BudgetLedger(store.journal, store.workspace)
        async with _model_client(ctx, instance, model_name) as client:
            model = await asyncio.to_thread(
                enroll_model,
                client,
                ledger,
                model_route,
                budget,
                model_tokens or DEFAULT_OUTPUT_TOKENS,
            )
    plan = compile_workflow(
        grimoire.get_ritual(ritual),
        values,
        host.tools,
        layer=grimoire.resolve_layer(ritual, "ritual"),
        runtime=host.digest,
        model=model,
    )
    await asyncio.to_thread(host.validate_static_paths, plan)
    return plan


@app.command()
def plan(
    ctx: typer.Context,
    ritual: str,
    inputs: InputFile = None,
    model_route: ModelRoute = None,
    budget: ModelBudget = None,
    model_tokens: ModelTokens = None,
) -> None:
    """Validate and show the graph without creating a workflow or executing tools."""
    _operate(_prepare, ctx, ritual, inputs, model_route, budget, model_tokens)


@app.command("open")
def open_workflow(
    ctx: typer.Context,
    ritual: str,
    inputs: InputFile = None,
    expect: Annotated[
        str | None, typer.Option(help="Require this digest from workflow plan.")
    ] = None,
    model_route: ModelRoute = None,
    budget: ModelBudget = None,
    model_tokens: ModelTokens = None,
) -> None:
    """Pin a validated plan and return its durable run ID before executing tools."""

    async def admit():
        definition = await _prepare(ctx, ritual, inputs, model_route, budget, model_tokens)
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
        return await _store().run(
            workflow, host, model_client=lambda instance, model: _model_client(ctx, instance, model)
        )

    report = _operate(drive)
    if report["state"] in ("failed", "partial", "cancelled"):
        raise typer.Exit(1)


@app.command()
def show(workflow: str) -> None:
    """Inspect the pinned plan, approval offers and saved step outcomes."""
    _operate(_store().show, workflow)


@app.command("attach")
def attach(workflow: str) -> None:
    """Inspect a live workflow, review exact approvals and preview deliverables in AVUI."""
    try:
        from wairu.tui.workflow_inspector import WorkflowInspector
    except ImportError as exc:
        raise typer.BadParameter(
            "Workflow attach requires AVUI with its Python agent widgets"
        ) from exc
    try:
        asyncio.run(WorkflowInspector(_store(), workflow).run())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("artifacts")
def list_artifacts(workflow: str) -> None:
    """List settled deliverables and check their retained bytes."""
    _operate(_store().artifacts, workflow)


@app.command("output")
def artifact_output(
    workflow: str,
    artifact: str,
    offset: Annotated[int, typer.Option(min=0, help="Zero-based byte offset.")] = 0,
    limit: Annotated[
        int, typer.Option(min=1, max=RANGE_LIMIT, help="Maximum bytes in this page.")
    ] = 4096,
) -> None:
    """Open a verified byte range from a workflow deliverable in this workspace."""

    def read():
        record, payload = _store().read_artifact(workflow, artifact, offset, limit)
        return {
            **record,
            "start": offset,
            "end": offset + len(payload),
            "base64": b64encode(payload).decode("ascii"),
        }

    _operate(read)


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
