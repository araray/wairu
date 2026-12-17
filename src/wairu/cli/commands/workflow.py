"""Plan and operate typed Grimoire workflows in the current workspace."""

import asyncio
import json
import sqlite3
from base64 import b64encode
from contextlib import AsyncExitStack, asynccontextmanager
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from wairu.cli.commands.artifact_options import (
    ArtifactAfter,
    ArtifactSocket,
    ArtifactThrough,
    ArtifactTui,
    show_artifact_catalog,
    socket_artifact_output,
)
from wairu.cli.commands.schedule_options import (
    At,
    Cron,
    Every,
    LocalTime,
    Revision,
    RRule,
    Weekday,
    Zone,
    preview,
    timing_rule,
)
from wairu.exceptions import WairuError
from wairu.sessions.journal import default_journal
from wairu.sessions.schedule_rules import DEFAULT_APPROVAL_TTL, MAX_APPROVAL_TTL
from wairu.sessions.tool_artifacts import RANGE_LIMIT
from wairu.sessions.workflow_plan import MAX_WORKFLOW_JOBS

app = typer.Typer(help="Run typed Grimoire workflows with durable local tool receipts.")
schedule_app = typer.Typer(help="Schedule typed workflow definitions in this workspace.")
app.add_typer(schedule_app, name="schedule")
schedule_app.command()(preview)
InputFile = Annotated[Path | None, typer.Option(help="A JSON object binding workflow inputs.")]
ModelRoute = Annotated[
    str | None, typer.Option(help="Exact INSTANCE:MODEL[?effort=LEVEL] for model and swarm steps.")
]
ReviewRoute = Annotated[
    list[str] | None, typer.Option("--review-route", help="Grant an additional exact route to workflow reviewers.")
]
ModelBudget = Annotated[
    str | None, typer.Option(help="Shared workspace budget for model, swarm and council steps.")
]
CouncilPreset = Annotated[
    str | None, typer.Option(help="Configured NAME or NAME@SHA256 for council steps.")
]
CouncilTokens = Annotated[
    int | None, typer.Option(min=1, help="Council answer tokens per seat, further limited by the budget."),
]
ModelTokens = Annotated[
    int | None,
    typer.Option(help="Per-step output cap, further limited by the budget.", min=1, max=1600),
]
Jobs = Annotated[
    int,
    typer.Option(min=1, max=MAX_WORKFLOW_JOBS, help="Maximum independent steps active at once."),
]
Expect = Annotated[str | None, typer.Option(help="Require this digest from workflow plan.")]
PollSeconds = Annotated[int, typer.Option(min=1, max=300, help="Seconds between checks for work.")]
WorkerTraceDir = Annotated[
    Path | None, typer.Option(exists=True, file_okay=False, resolve_path=True, help="Capture private review worker traces here.")
]
CouncilTraceDir = Annotated[
    Path | None, typer.Option(exists=True, file_okay=False, resolve_path=True, help="Capture private council traces here.")
]
ModelTraceDir = Annotated[
    Path | None, typer.Option(exists=True, file_okay=False, resolve_path=True, help="Capture private model.ask traces here.")
]
WorkflowTraceHttp = Annotated[bool, typer.Option(help="Include native HTTP metadata in selected traces.")]
WorkflowTraceContext = Annotated[bool, typer.Option(help="Include private prepared inputs in selected traces.")]
WorkerTraceBodies = Annotated[
    int | None, typer.Option(min=1, max=1440, metavar="MINUTES", help="Retain private worker HTTP bodies."),
]
CouncilTraceBodies = Annotated[
    int | None, typer.Option(min=1, max=1440, metavar="MINUTES", help="Retain private council HTTP bodies."),
]
ModelTraceBodies = Annotated[
    int | None, typer.Option(min=1, max=1440, metavar="MINUTES", help="Retain private model.ask HTTP bodies."),
]
WorkflowSocket = Annotated[
    Path | None, typer.Option("--socket", help="Use this companion host in the current workspace.")
]
WebhookEnv = Annotated[
    str | None, typer.Option("--webhook-env", metavar="VARIABLE", help="Enroll the webhook URL in this environment variable.")
]
NotifyApprovals = Annotated[
    bool, typer.Option("--notify-approvals", help="Also send alerts for pending approvals on scheduled runs.")
]


class Decision(str, Enum):
    approve = "approve"
    deny = "deny"


def _store():
    from wairu.sessions.workflows import Workflows

    return Workflows(default_journal(), Path.cwd().resolve())


def local_schedules():
    from wairu.sessions.workflow_schedules import WorkflowSchedules

    return WorkflowSchedules(_store())


def _operate(operation, *args, **kwargs):
    from grimoire.exceptions import GrimoireError

    try:
        result = operation(*args, **kwargs)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
    except (GrimoireError, WairuError, OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))
    return result


def _config(ctx: typer.Context) -> dict:
    return (ctx.obj or {}).get("early_config", {})


@asynccontextmanager
async def _model_client(config_path: Path | None, instance: str | None, model: str | None, *, startup_providers=None):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.credentials import ProviderStartupError

    try:
        options = {} if startup_providers is None else {
            "startup_providers": startup_providers,
            "disable_warm_up": True,
            "require_default_provider": instance is not None,
        }
        client = await _create_llmcore(config_path, instance, model, **options)
    except LLMCoreError as exc:
        raise ProviderStartupError("The workflow model client could not be initialized") from exc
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
    council_preset: str | None,
    jobs: int,
    council_tokens: int | None = None,
    review_route: list[str] | None = None,
) -> dict:
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.program_sandbox import program_runtime
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_darwin import admit_workflow_darwin_binding
    from wairu.sessions.swarm_routes import canonical_worker_route
    from wairu.sessions.tool_dispatch import _unique_json_fields
    from wairu.sessions.workflow_models import (
        DEFAULT_OUTPUT_TOKENS,
        enroll_model,
        route_parts,
        workflow_output_limit,
    )
    from wairu.sessions.workflow_plan import (
        ASK,
        MAX_DEFINITION_BYTES,
        PROGRAM,
        REVIEW,
        compile_workflow,
    )
    from wairu.sessions.workflow_swarms import enroll_review_roles, enroll_review_route
    from wairu.sessions.workflows import WorkflowTools

    values = {}
    if inputs is not None:
        with inputs.open("rb") as stream:
            raw = stream.read(MAX_DEFINITION_BYTES + 1)
        if len(raw) > MAX_DEFINITION_BYTES:
            raise ValueError("The workflow input file exceeds the size limit")
        values = json.loads(raw, object_pairs_hook=_unique_json_fields)
    config = _config(ctx)
    config_path = (ctx.obj or {}).get("config_path")
    section = config.get("wairu", {})
    runtime = build_grimoire_runtime(section.get("grimoire", {}), validate=False)
    grimoire = runtime.grimoire
    ritual_spec = grimoire.get_ritual(ritual)
    typed_steps = [block for step in ritual_spec.steps
                   if isinstance(block := (step.model_extra or {}).get("wairu"), dict)]
    typed_tools = [block.get("tool") for block in typed_steps]
    uses_review_routes = any(
        block.get("tool") == REVIEW and isinstance(arguments := block.get("arguments"), dict)
        and {"route", "member_routes"} & arguments.keys()
        for block in typed_steps
    )
    host = await WorkflowTools.load(Path.cwd().resolve(), config)
    swarm_review = host.swarm_review_profile if REVIEW in typed_tools else None
    host = host.for_review(swarm_review)
    model = council = None
    enrolled_review_routes = {}
    if review_route and (not model_route or not uses_review_routes):
        raise ValueError("--review-route needs --model-route and a swarm.review route or member_routes argument")
    if council_tokens is not None and council_preset is None:
        raise ValueError("--council-tokens needs --council-preset")
    if any(value is not None for value in (model_route, council_preset, budget, model_tokens)):
        if (
            not budget
            or not (model_route or council_preset)
            or (model_tokens is not None and not model_route)
        ):
            raise ValueError(
                "Use --budget with --model-route or --council-preset. --model-tokens needs --model-route."
            )
        store = _store()
        ledger = BudgetLedger(store.journal, store.workspace)
    enroll_engines = None
    async with AsyncExitStack() as clients:
        if model_route:
            instance, model_name, _ = route_parts(model_route)
            review_instances = [route_parts(route)[0] for route in review_route or ()]
            startup = tuple(dict.fromkeys([instance, *review_instances]))
            client = await clients.enter_async_context(
                _model_client(config_path, instance, model_name, startup_providers=startup)
            )
            default_grant = canonical_worker_route(model_route)
            default_review_route = None
            output_tokens = model_tokens or DEFAULT_OUTPUT_TOKENS
            managed_review = REVIEW in typed_tools and ASK not in typed_tools and (
                getattr(client.get_provider(instance), "requires_explicit_managed_quote", False) is True
            )
            if (uses_review_routes or managed_review) and ASK not in typed_tools:
                limit = await asyncio.to_thread(workflow_output_limit, ledger, budget, output_tokens)
                default_review_route = await enroll_review_route(client, default_grant, limit)
                enrolled_review_routes[default_grant] = default_review_route
            model = await asyncio.to_thread(
                enroll_model,
                client,
                ledger,
                model_route,
                budget,
                output_tokens,
                scheduled=jobs > 1,
                review_route=default_review_route,
            )
            if uses_review_routes:
                unique = dict.fromkeys(canonical_worker_route(route) for route in (model_route, *(review_route or ())))
                for grant in unique:
                    if grant not in enrolled_review_routes:
                        enrolled_review_routes[grant] = await enroll_review_route(client, grant, model["output_limit"])
            enroll_engines = partial(admit_workflow_darwin_binding, client, section.get("swarm_darwin", {}), runtime)
        if council_preset:
            from wairu.sessions.council import council_effort_catalogs
            from wairu.sessions.council_presets import council_presets_for_profile, resolve_preset
            from wairu.sessions.workflow_councils import council_preset_providers, enroll_council

            settings = section.get("council", {})
            presets = await asyncio.to_thread(council_presets_for_profile, config_path, settings)
            selected = resolve_preset(presets, council_preset)
            first = selected.seats[0]
            providers = await asyncio.to_thread(council_preset_providers, config_path, selected)
            async with _model_client(config_path, first.provider, first.model, startup_providers=providers) as client:
                live_efforts = await council_effort_catalogs(client, selected.seats, selected.facilitator)
                council = await asyncio.to_thread(
                    enroll_council, client, ledger, selected, runtime, budget,
                    live_efforts=live_efforts, settings=settings, max_output_tokens=council_tokens,
                )
        plan = compile_workflow(
            ritual_spec,
            values,
            host.tools,
            layer=grimoire.resolve_layer(ritual, "ritual"),
            runtime=host.digest,
            model=model,
            council=council,
            swarm_review=swarm_review,
            enroll_review_roles=lambda choices: enroll_review_roles(runtime, host, choices),
            enrolled_review_routes=enrolled_review_routes,
            enroll_review_engines=enroll_engines,
            jobs=jobs,
            discovery_runtime=host.discovery_digest,
            program_runtime=await program_runtime() if PROGRAM in typed_tools else None,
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
    council_preset: CouncilPreset = None,
    council_tokens: CouncilTokens = None,
    jobs: Jobs = 1,
    review_route: ReviewRoute = None,
) -> None:
    """Validate and show the graph without creating a workflow or executing tools."""
    _operate(_prepare, ctx, ritual, inputs, model_route, budget, model_tokens, council_preset, jobs,
             council_tokens=council_tokens, review_route=review_route)


@app.command("open")
def open_workflow(
    ctx: typer.Context,
    ritual: str,
    inputs: InputFile = None,
    expect: Expect = None,
    model_route: ModelRoute = None,
    budget: ModelBudget = None,
    model_tokens: ModelTokens = None,
    council_preset: CouncilPreset = None,
    council_tokens: CouncilTokens = None,
    jobs: Jobs = 1,
    review_route: ReviewRoute = None,
) -> None:
    """Pin a validated plan and return its durable run ID before executing tools."""

    async def admit():
        definition = await _prepare(
            ctx, ritual, inputs, model_route, budget, model_tokens, council_preset, jobs,
            council_tokens=council_tokens, review_route=review_route,
        )
        _require_preview(definition, expect)
        return await asyncio.to_thread(_store().open, definition)

    _operate(admit)


def _require_preview(definition, expect):
    if expect is not None and definition["sha256"] != expect:
        raise ValueError("Workflow plan changed since preview")


def workflow_captures(worker_dir, council_dir, trace_http, trace_context, trace_worker_http_bodies=None,
                      *, trace_council_http_bodies=None, model_dir=None, trace_model_http_bodies=None):
    if trace_worker_http_bodies is not None and worker_dir is None:
        raise typer.BadParameter("--trace-worker-http-bodies requires --worker-trace-dir")
    if trace_council_http_bodies is not None and council_dir is None:
        raise typer.BadParameter("--trace-council-http-bodies requires --council-trace-dir")
    if trace_model_http_bodies is not None and model_dir is None:
        raise typer.BadParameter("--trace-model-http-bodies requires --model-trace-dir")
    if worker_dir is None and council_dir is None and model_dir is None:
        if trace_http or trace_context:
            flag = "--trace-http" if trace_http else "--trace-context"
            raise typer.BadParameter(f"{flag} requires --worker-trace-dir, --council-trace-dir or --model-trace-dir")
        return {}

    from wairu.sessions.trace_capture import CouncilCapture, WorkerCapture, WorkflowModelCapture

    options = {"context": trace_context, "http": trace_http}
    captures = {}
    if worker_dir is not None:
        captures["worker_capture"] = WorkerCapture(worker_dir, http_bodies=trace_worker_http_bodies, **options)
    if council_dir is not None:
        captures["council_capture"] = CouncilCapture(council_dir, http_bodies=trace_council_http_bodies, **options)
    if model_dir is not None:
        captures["model_capture"] = WorkflowModelCapture(model_dir, http_bodies=trace_model_http_bodies, **options)
    return captures


async def drive_workflow(workflows, workflow, config, config_path, *, cursor=None, **captures):
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.workflows import WorkflowTools

    host = await WorkflowTools.load(Path(workflows.workspace), config)
    client = partial(_model_client, config_path)

    def serve_model(instance, model):
        return client(instance, model, startup_providers=(instance,))

    def read_model_receipt(instance, model):
        from llmcore.api import LLMCore

        if (getattr(LLMCore, "supports_scoped_provider_startup", False)
                and getattr(LLMCore, "supports_optional_default_provider", False)):
            from wairu.sessions.coding_archive import session_store_client

            return session_store_client(config_path)
        return serve_model(instance, model)

    return await workflows.run(
        workflow,
        host,
        model_client=serve_model,
        saved_model_client=read_model_receipt,
        council_client=client,
        review_client=client,
        grimoire_runtime=lambda: build_grimoire_runtime(
            config.get("wairu", {}).get("grimoire", {}), validate=False
        ),
        worker_cursor=cursor,
        **captures,
    )


async def step_scheduled_workflow(workflows, workflow, cursor, config_path, **captures):
    from wairu.cli.main import _load_toml_config

    config = await asyncio.to_thread(_load_toml_config, config_path)
    return await drive_workflow(workflows, workflow, config, config_path, cursor=cursor, **captures)


def _retry_selection(value, label, syntax, *, limit=2**63 - 1):
    if value is None:
        return None
    step, _, number = value.rpartition(":")
    if (not step or not number.isascii() or not number.isdecimal()
            or len(number) > len(str(limit)) or not 0 < int(number) <= limit):
        raise typer.BadParameter(f"Choose a workflow step and a positive {label} as {syntax}")
    return step, int(number)


@app.command()
def run(
    ctx: typer.Context, workflow: str, worker_trace_dir: WorkerTraceDir = None,
    council_trace_dir: CouncilTraceDir = None, trace_http: WorkflowTraceHttp = False,
    trace_context: WorkflowTraceContext = False, trace_worker_http_bodies: WorkerTraceBodies = None,
    trace_council_http_bodies: CouncilTraceBodies = None,
    model_trace_dir: ModelTraceDir = None, trace_model_http_bodies: ModelTraceBodies = None,
    retry_review: Annotated[str | None, typer.Option(
        help="Allow a new provider request for one unconfirmed reviewer as STEP:MEMBER.",
    )] = None,
    retry_council: Annotated[str | None, typer.Option(
        help="Allow a new attempt for one unconfirmed Council seat or phase as STEP:START.",
    )] = None,
    retry_model: Annotated[str | None, typer.Option(
        help="Allow a resend of a pending model request as STEP:ATTEMPT.",
    )] = None,
) -> None:
    """Run ready steps and resume the same workflow after interruption or approval."""

    retry = _retry_selection(retry_review, "reviewer ordinal", "STEP:MEMBER", limit=999)
    council = _retry_selection(retry_council, "Council start sequence", "STEP:START")
    model = _retry_selection(retry_model, "model attempt number", "STEP:ATTEMPT")
    if sum(choice is not None for choice in (retry, council, model)) > 1:
        raise typer.BadParameter("Authorize one workflow provider retry at a time")
    report = _operate(
        drive_workflow, _store(), workflow, _config(ctx), (ctx.obj or {}).get("config_path"),
        **({"review_retry": retry} if retry else {}),
        **({"council_retry": council} if council else {}),
        **({"model_retry": model} if model else {}),
        **workflow_captures(worker_trace_dir, council_trace_dir, trace_http, trace_context, trace_worker_http_bodies,
                            trace_council_http_bodies=trace_council_http_bodies, model_dir=model_trace_dir,
                            trace_model_http_bodies=trace_model_http_bodies),
    )
    if report["state"] in ("failed", "partial", "cancelled", "recovery_pending") or any(
        step.get("recovery_pending") for step in report["steps"].values()
    ):
        raise typer.Exit(1)


@app.command()
def show(workflow: str, socket_path: WorkflowSocket = None) -> None:
    """Inspect the pinned plan, approval offers and saved step outcomes."""
    if socket_path is None:
        _operate(_store().show, workflow)
    else:
        _operate(_companion(socket_path, workflow).graph)


def _companion(socket_path, workflow):
    from wairu.host.workflow_access import SocketWorkflowAccess

    return SocketWorkflowAccess(socket_path, str(Path.cwd().resolve()), workflow)


@app.command("approval")
def inspect_approval(
    workflow: str, step: str, approval: str, socket_path: WorkflowSocket = None,
    review: Annotated[bool, typer.Option(help="Include the exact request when still pending.")] = False,
) -> None:
    """Read an offer or its saved decision receipt."""
    if socket_path is None:
        _operate(_store().approval_status, workflow, approval, step=step, review=review)
    else:
        _operate(_companion(socket_path, workflow).approval, step, approval, review=review)


@app.command("timeline")
def timeline(
    workflow: str,
    step: str,
    capture: list[Path] | None = typer.Option(None, "--capture", help="Select explicit private child captures."),
    tree: bool = typer.Option(False, "--tree", help="Render the admitted child timeline as text."),
) -> None:
    """Inspect a workflow step's approved review or council and its registered traces."""
    from wairu.sessions.swarm_timeline import format_swarm_timeline
    from wairu.sessions.trace_timeline import format_timeline
    from wairu.sessions.workflow_views import workflow_timeline

    try:
        evidence = workflow_timeline(_store(), workflow, step, captures=capture or (), recorded_captures=True)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if tree:
        formatter = format_timeline if evidence["kind"] == "council" else format_swarm_timeline
        typer.echo(formatter(evidence["report"]))
    else:
        typer.echo(json.dumps(evidence, ensure_ascii=False))


@app.command("watch")
def watch(
    workflow: str,
    step: str | None = typer.Option(None, "--step", help="Focus on one step and its admitted children."),
    once: bool = typer.Option(False, "--once", help="Read the current workflow and return."),
    json_output: bool = typer.Option(False, "--json", help="Emit workflow snapshots and trace activity as JSON Lines."),
    recorded_captures: bool = typer.Option(
        False, "--recorded-captures", help="Follow registered private model, review and council traces.",
    ),
) -> None:
    """Monitor the current workflow, its approvals and its native child requests."""
    from wairu.sessions.workflow_watch import format_workflow_watch, watch_workflow

    def emit(record):
        typer.echo(json.dumps(record) if json_output else format_workflow_watch(record))

    try:
        watch_workflow(_store(), workflow, emit, step=step, once=once, recorded_captures=recorded_captures)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("traces")
def traces(workflow: str, step: str) -> None:
    """Find the registered private captures for one approved model.ask step."""
    from wairu.sessions.trace_follow import open_capture
    from wairu.sessions.workflow_model_observation import workflow_model_traces

    try:
        scope, saved = workflow_model_traces(_store(), workflow, step)
        captures = []
        for capture in saved:
            row = {"run_id": capture.binding.run_id, "at": capture.at,
                   "start_sequence": capture.binding.workflow_model["start_sequence"]}
            try:
                with open_capture(capture.path, binding=capture.binding):
                    row.update(state="available", path=str(capture.path))
            except (OSError, ValueError):
                row["state"] = "unavailable"
            captures.append(row)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({**scope, "captures": captures}))


@app.command("attach")
def attach(
    workflow: str,
    capture: list[Path] | None = typer.Option(None, "--capture", help="Private captures of the selected review or council."),
    socket_path: WorkflowSocket = None,
) -> None:
    """Inspect a live workflow, review exact approvals and preview deliverables in AVUI."""
    try:
        from wairu.tui.workflow_inspector import WorkflowInspector
    except ImportError as exc:
        raise typer.BadParameter(
            "Workflow attach requires AVUI with its Python agent widgets"
        ) from exc
    if socket_path is not None and capture:
        raise typer.BadParameter("--capture is available for local journal attachment")
    try:
        asyncio.run(
            WorkflowInspector(_store(), workflow, captures=capture or (), socket_path=socket_path).run()
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("artifacts")
def list_artifacts(
    workflow: str, socket_path: ArtifactSocket = None, tui: ArtifactTui = False,
    after: ArtifactAfter = None, through: ArtifactThrough = None,
) -> None:
    """List settled deliverables and check their retained bytes."""
    if socket_path is None and not tui and after is None and through is None:
        _operate(_store().artifacts, workflow)
    else:
        show_artifact_catalog("workflow", workflow, socket_path, tui, after, through)


@app.command("output")
def artifact_output(
    workflow: str,
    artifact: str,
    offset: Annotated[int, typer.Option(min=0, help="Zero-based byte offset.")] = 0,
    limit: Annotated[
        int, typer.Option(min=1, max=RANGE_LIMIT, help="Maximum bytes in this page.")
    ] = 4096,
    socket_path: ArtifactSocket = None,
) -> None:
    """Open a verified byte range from a workflow deliverable in this workspace."""

    def read():
        if socket_path is not None:
            return socket_artifact_output("workflow", workflow, artifact, socket_path, offset, limit)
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
def decide(
    workflow: str, approval: str, decision: Decision, socket_path: WorkflowSocket = None,
    step: Annotated[str | None, typer.Option(help="Step ID from the reviewed companion offer.")] = None,
) -> None:
    """Approve or deny one exact offer from the workflow's saved state."""
    approved = decision is Decision.approve
    if socket_path is not None:
        if step is None:
            raise typer.BadParameter("Supply --step from the reviewed offer")
        _operate(_companion(socket_path, workflow).decide, step, approval, approved)
    elif step is not None:
        _operate(_store().decide_receipt, workflow, approval, approved, step=step)
    else:
        _operate(_store().decide, workflow, approval, approved)


@app.command()
def cancel(workflow: str) -> None:
    """Cancel an idle or interrupted workflow and keep its receipts."""
    _operate(_store().cancel, workflow)


@schedule_app.command("create")
def create_schedule(
    ctx: typer.Context,
    ritual: str,
    at: At = None,
    every: Every = None,
    local_time: LocalTime = None,
    timezone: Zone = None,
    weekday: Weekday = None,
    approval_ttl: Annotated[
        int,
        typer.Option(
            min=1, max=MAX_APPROVAL_TTL, help="Seconds an offered approval stays actionable."
        ),
    ] = DEFAULT_APPROVAL_TTL,
    inputs: InputFile = None,
    expect: Expect = None,
    model_route: ModelRoute = None,
    budget: ModelBudget = None,
    model_tokens: ModelTokens = None,
    council_preset: CouncilPreset = None,
    council_tokens: CouncilTokens = None,
    jobs: Jobs = 1,
    review_route: ReviewRoute = None,
    cron: Cron = None,
    rrule: RRule = None,
    webhook_env: WebhookEnv = None,
    notify_approvals: NotifyApprovals = False,
) -> None:
    """Enroll a pinned ritual and timing rule without executing its steps."""
    rule = timing_rule(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule)
    if notify_approvals and webhook_env is None:
        raise typer.BadParameter("--notify-approvals requires --webhook-env")

    async def admit():
        from wairu.sessions.workflow_notifications import enroll_webhook

        webhook = enroll_webhook(webhook_env, approvals=notify_approvals) if webhook_env is not None else None
        definition = await _prepare(
            ctx, ritual, inputs, model_route, budget, model_tokens, council_preset, jobs,
            council_tokens=council_tokens, review_route=review_route,
        )
        _require_preview(definition, expect)
        return await asyncio.to_thread(local_schedules().create, definition, rule, approval_ttl, webhook=webhook)

    _operate(admit)


@schedule_app.command("edit")
def edit_schedule(
    schedule: str,
    revision: Revision,
    at: At = None,
    every: Every = None,
    local_time: LocalTime = None,
    timezone: Zone = None,
    weekday: Weekday = None,
    from_run: Annotated[
        str | None, typer.Option(help="Pin the plan of this workspace workflow run.")
    ] = None,
    cron: Cron = None,
    rrule: RRule = None,
) -> None:
    """Replace timing and optionally select a previously opened plan."""
    rule = timing_rule(at, every, local_time, timezone, weekday, cron=cron, rrule=rrule)

    def edit():
        schedules = local_schedules()
        definition = schedules.workflows.show(from_run)["plan"] if from_run else None
        return schedules.change(schedule, revision, "edit", rule=rule, plan=definition)

    _operate(edit)


@schedule_app.command("show")
def show_schedule(schedule: str) -> None:
    """Inspect timing, history position and the latest workflow run ID."""
    _operate(local_schedules().show, schedule)


@schedule_app.command("list")
def list_schedules(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List typed workflow schedules in this workspace."""
    _operate(local_schedules().list, limit)


@schedule_app.command("history")
def schedule_history(
    schedule: str,
    after: Annotated[int, typer.Option(min=0)] = 0,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 50,
) -> None:
    """Read durable schedule revisions, deliveries and omitted occurrences."""
    _operate(local_schedules().history, schedule, after, limit)


@schedule_app.command("notify")
def change_schedule_webhook(
    schedule: str, revision: Revision, webhook_env: WebhookEnv = None,
    clear: Annotated[bool, typer.Option(help="Revoke the webhook and its outstanding notifications.")] = False,
    notify_approvals: NotifyApprovals = False,
) -> None:
    """Set or revoke the webhook for future workflow occurrences."""
    from wairu.sessions.workflow_notifications import enroll_webhook

    if clear == (webhook_env is not None):
        raise typer.BadParameter("Choose --webhook-env VARIABLE or --clear")
    if notify_approvals and webhook_env is None:
        raise typer.BadParameter("--notify-approvals requires --webhook-env")

    def change():
        webhook = enroll_webhook(webhook_env, approvals=notify_approvals) if webhook_env is not None else None
        return local_schedules().set_webhook(schedule, revision, webhook)

    _operate(change)


@schedule_app.command("notifications")
def schedule_notifications(
    schedule: str, limit: Annotated[int, typer.Option(min=1, max=500)] = 50,
) -> None:
    """Inspect webhook delivery outcomes and retry times."""
    _operate(local_schedules().notifications, schedule, limit)


@schedule_app.command("pause")
def pause_schedule(schedule: str, revision: Revision) -> None:
    """Pause future delivery and cancel an unclaimed occurrence."""
    _operate(local_schedules().change, schedule, revision, "pause")


@schedule_app.command("resume")
def resume_schedule(schedule: str, revision: Revision) -> None:
    """Resume future delivery from the original timing rule."""
    _operate(local_schedules().change, schedule, revision, "resume")


@schedule_app.command("delete")
def delete_schedule(schedule: str, revision: Revision) -> None:
    """Disable a schedule and retain its receipts."""
    _operate(local_schedules().change, schedule, revision, "delete")


@schedule_app.command("worker")
def schedule_worker(
    ctx: typer.Context,
    once: Annotated[bool, typer.Option(help="Process one bounded batch.")] = False,
    poll_seconds: PollSeconds = 5,
    worker_trace_dir: WorkerTraceDir = None,
    council_trace_dir: CouncilTraceDir = None,
    trace_http: WorkflowTraceHttp = False,
    trace_context: WorkflowTraceContext = False,
    trace_worker_http_bodies: WorkerTraceBodies = None,
    trace_council_http_bodies: CouncilTraceBodies = None,
    model_trace_dir: ModelTraceDir = None,
    trace_model_http_bodies: ModelTraceBodies = None,
) -> None:
    """Run due workflows or advance occurrences after an operator decides."""
    config_path = (ctx.obj or {}).get("config_path")
    captures = workflow_captures(worker_trace_dir, council_trace_dir, trace_http, trace_context, trace_worker_http_bodies,
                                 trace_council_http_bodies=trace_council_http_bodies, model_dir=model_trace_dir,
                                 trace_model_http_bodies=trace_model_http_bodies)
    schedules = local_schedules()

    async def drive(workflow, cursor):
        return await step_scheduled_workflow(
            schedules.workflows, workflow, cursor, config_path, **captures,
        )

    async def serve():
        while True:
            async for report in schedules.run_due(drive):
                typer.echo(json.dumps(report, ensure_ascii=False))
            if once:
                return
            await asyncio.sleep(poll_seconds)

    try:
        asyncio.run(serve())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
