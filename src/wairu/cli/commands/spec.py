"""Offline inspection of OpenSpec and Spec Kit projects."""

from pathlib import Path

import typer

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
             upstream: str | None = typer.Option(None, "--upstream", help="Use this installed OpenSpec executable."),
             json_output: bool = typer.Option(False, "--json")):
    """Check a selected item's native structure and artifact readability."""
    try:
        settings = _settings(ctx)
        if upstream:
            from wairu.spec_archive import validate_with_openspec

            if framework != "openspec":
                raise SpecError("unsupported_action", "Upstream validation is available for OpenSpec changes.")
            report = validate_with_openspec(Path.cwd(), settings, item, executable=upstream)
            typer.echo(emit_json(report))
            if not report["valid"]:
                raise typer.Exit(1)
            return
        snapshot = inspect_item(Path.cwd(), settings, framework, item)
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


@app.command("board")
def board_command(
    ctx: typer.Context,
    framework: str,
    parent: str | None = typer.Option(None, "--parent", help="Owning recorded conversation ID."),
    item: str | None = typer.Option(None, "--item"),
    task: list[str] = typer.Option([], "--task", help="Import one task. Omit to import all open stock tasks."),
    board: str | None = typer.Option(None, "--board", help="Publish to an existing board in the same conversation."),
    source: list[str] = typer.Option([], "--source", metavar="TASK=PATH:FIRST-LAST"),
    depends: list[str] = typer.Option([], "--depends", metavar="TASK=PREREQUISITE"),
    preview: bool = typer.Option(False, "--preview", help="Validate the import without publishing it."),
    expect_plan: str | None = typer.Option(None, "--expect-plan", metavar="SHA256"),
) -> None:
    """Import OpenSpec or Spec Kit tasks into the native Swarm board."""
    import sqlite3

    try:
        result = spec_board_options(
            _settings(ctx), framework=framework, parent=parent, item=item, task=task, board=board,
            source=source, depends=depends, preview=preview, expect_plan=expect_plan,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, True)
    typer.echo(emit_json(result))


def spec_board_options(settings, *, framework, parent, item, task, board, source, depends, preview, expect_plan):
    from wairu.sessions.journal import default_journal
    from wairu.spec_board import import_spec_board

    return import_spec_board(default_journal(), Path.cwd(), settings, framework, item, parent, task, board=board,
                             source=source, depends=depends, preview=preview, expect_plan=expect_plan)


@app.command("board-complete")
def board_complete_command(
    ctx: typer.Context,
    board: str,
    digest: str = typer.Argument(..., metavar="RECONCILIATION_SHA256"),
    parent: str | None = typer.Option(None, "--parent", help="Owning recorded conversation ID."),
    revision: int = typer.Option(..., "--revision", min=1, help="Current board task revision."),
) -> None:
    """Complete an imported board task from a settled specification reconciliation."""
    import sqlite3

    try:
        result = spec_board_complete_options(_settings(ctx), board=board, digest=digest, parent=parent,
                                             revision=revision)
    except (OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, True)
    typer.echo(emit_json(result))


def spec_board_complete_options(settings, *, board, digest, parent, revision):
    from wairu.sessions.journal import default_journal
    from wairu.spec_board import complete_spec_board_task

    if not parent:
        raise SpecError("invalid_board", "Choose the owning conversation with --parent.")
    return complete_spec_board_task(default_journal(), Path.cwd(), settings, board, parent, revision, digest)


def spec_board_in_session(action, fields, settings, parent):
    from typer.main import get_command

    parser = get_command(app).commands[action]
    try:
        context = parser.make_context(f"/spec {action}", fields, help_option_names=[])
    except Exception as exc:
        # The parser can use either Click or Typer's vendored implementation.
        raise ValueError(str(exc)) from exc
    with context:
        options = dict(context.params)
    if options["parent"] not in (None, parent):
        raise SpecError("invalid_board", f"Use the current conversation for /spec {action}.")
    options["parent"] = parent
    operation = spec_board_options if action == "board" else spec_board_complete_options
    return operation(settings, **options)


@app.command("swarm")
def spec_swarm(
    ctx: typer.Context,
    framework: str,
    item: str | None = typer.Option(None, "--item"),
    board: str | None = typer.Option(None, "--board", help="Use the exact task packets saved on this Swarm board."),
    parent: str | None = typer.Option(None, "--parent", help="The board's owning conversation ID."),
    task: list[str] = typer.Option(..., "--task", help="Assign one stock task ID. Repeat for more workers."),
    source: list[str] = typer.Option([], "--source", metavar="TASK=PATH:FIRST-LAST",
                                    help="Attach an exact line range from the selected spec item."),
    worktree: list[str] = typer.Option([], "--worktree", metavar="TASK=ASSIGNMENT",
                                      help="Grant a task an existing managed worktree."),
    draft_check: list[str] = typer.Option([], "--draft-check", metavar="TASK=CHECK",
                                         help="Pin a named check for a writable task."),
    model: str | None = typer.Option(None, "--model", metavar="INSTANCE:MODEL"),
    role: str | None = typer.Option(None, "--role"),
    budget: str | None = typer.Option(None, "--budget"),
    member_timeout: int | None = typer.Option(None, "--member-timeout", metavar="SECONDS"),
    request_id: str | None = typer.Option(None, "--request-id"),
    preview: bool = typer.Option(False, "--preview", help="Print the assignments without launching workers."),
    expect_plan: str | None = typer.Option(None, "--expect-plan", metavar="SHA256",
                                          help="Require the exact previously previewed plan."),
    trace_dir: Path | None = typer.Option(None, "--trace-dir"),
    trace_http_bodies: int | None = typer.Option(None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES"),
) -> None:
    """Assign revision-pinned OpenSpec or Spec Kit tasks to native Swarm workers."""
    import sqlite3

    from wairu.sessions.journal import default_journal
    from wairu.spec_swarm import prepare_spec_swarm

    try:
        if not preview and model is None:
            raise SpecError("invalid_assignment", "Choose an explicit --model INSTANCE:MODEL for the swarm.")
        journal = default_journal() if board is not None or not preview else None
        plan = prepare_spec_swarm(Path.cwd(), _settings(ctx), framework, item, task, source=source,
                                  worktree=worktree, draft_check=draft_check, model=model, role=role,
                                  budget=budget, member_timeout=member_timeout, board=board, parent=parent, journal=journal)
        if expect_plan is not None and plan["sha256"] != expect_plan:
            raise SpecError("plan_changed", "The assignments changed. Preview the current spec swarm plan.")
        if preview:
            typer.echo(emit_json(plan))
            return

        from wairu.cli.commands.swarm import _submit_operator
        from wairu.sessions.swarm_submissions import OperatorSubmission

        binding = plan.get("board")
        submission = (OperatorSubmission.bind(plan["root"], request_id, plan["manifest"], plan.get("budget"),
                                              spec_board=binding) if binding else None)
        report = _submit_operator(ctx, journal, plan["root"], plan["manifest"], plan.get("budget"), request_id,
                                  submission=submission, trace_dir=trace_dir, trace_http_bodies=trace_http_bodies)
        typer.echo(emit_json({**report, "spec_plan_sha256": plan["sha256"], "spec_tasks": plan["tasks"]}))
    except (SpecError, ValueError, OSError, sqlite3.Error) as exc:
        _error(exc, True)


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
def reconcile(
    ctx: typer.Context,
    writer: str = typer.Argument(..., metavar="BATCH/MEMBER@GENERATION[#RESULT]"),
    landing: str | None = typer.Option(None, "--landing", metavar="SHA256", help="Select a settled landing digest."),
    apply: str | None = typer.Option(None, "--apply", metavar="SHA256", help="Apply the exact checkbox preview."),
):
    """Mark a stock task from a verified and landed Swarm draft."""
    import sqlite3

    from wairu.sessions.journal import default_journal
    from wairu.spec_reconcile import reconcile_task

    try:
        result = reconcile_task(default_journal(), Path.cwd(), _settings(ctx), writer,
                                landing_digest=landing, apply=apply)
    except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, True)
    typer.echo(emit_json(result))


@app.command("archive")
def archive_change(ctx: typer.Context, change: str, upstream: str | None = typer.Option(None, "--upstream"),
                   skip_specs: bool = typer.Option(False, "--skip-specs"),
                   apply: str | None = typer.Option(None, "--apply", help="Apply or resume the original preview digest."),
                   timeout: int = typer.Option(45, "--timeout", min=1),
                   json_output: bool = typer.Option(False, "--json")):
    """Preview or apply a stock archive using the installed OpenSpec CLI."""
    import sqlite3

    from wairu.spec_archive import archive

    try:
        result = archive(Path.cwd(), _settings(ctx), change, executable=upstream,
                         skip_specs=skip_specs, apply=apply, timeout=timeout)
    except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, json_output)
    if json_output or result["state"] != "ready":
        typer.echo(emit_json(result))
    else:
        plan = result["plan"]
        typer.echo(f"Archive {change} · OpenSpec {plan['upstream_version']} · {plan['root']}")
        for path in plan["targets"]:
            typer.echo(f"  {path}")
        if plan["tasks"] is not None:
            typer.echo(f"Tasks remaining · {plan['tasks']['remaining']}")
        typer.echo(f"Apply the reviewed archive with --apply {result['sha256']}.")
    if result["state"] in {"check_upstream", "check_patch"}:
        raise typer.Exit(1)


@app.command("sync")
def sync_change(ctx: typer.Context, change: str, upstream: str | None = typer.Option(None, "--upstream"),
                apply: str | None = typer.Option(None, "--apply", help="Apply or resume the original preview digest."),
                timeout: int = typer.Option(45, "--timeout", min=1),
                json_output: bool = typer.Option(False, "--json")):
    """Preview or apply canonical OpenSpec changes and retain the active change."""
    import sqlite3

    from wairu.spec_archive import sync

    try:
        result = sync(Path.cwd(), _settings(ctx), change, executable=upstream, apply=apply, timeout=timeout)
    except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, json_output)
    if json_output or result["state"] != "ready":
        typer.echo(emit_json(result))
    else:
        for change in result["plan"]["specs"]:
            typer.echo(change["path"])
        typer.echo(f"Apply the reviewed sync with --apply {result['sha256']}.")
    if result["state"] == "check_patch":
        raise typer.Exit(1)


@app.command("bulk-archive")
def bulk_archive_changes(ctx: typer.Context, changes: list[str] | None = typer.Argument(None),
                         upstream: str | None = typer.Option(None, "--upstream"),
                         apply: str | None = typer.Option(None, "--apply", help="Apply or resume the original batch digest."),
                         timeout: int = typer.Option(45, "--timeout", min=1)):
    """Review or archive multiple active changes, with overlap detection."""
    import sqlite3

    from wairu.spec_archive import bulk_archive

    try:
        result = bulk_archive(Path.cwd(), _settings(ctx), changes or [], executable=upstream,
                              apply=apply, timeout=timeout)
    except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
        _error(exc, True)
    typer.echo(emit_json(result))
    if result["state"] == "check_upstream":
        raise typer.Exit(1)


@app.command()
def run(ctx: typer.Context, framework: str, action: str, request: str = typer.Argument(""),
        item: str | None = typer.Option(None, "--item"),
        provider: str | None = typer.Option(None, "--provider"),
        model: str | None = typer.Option(None, "--model"),
        route: str | None = typer.Option(None, "--route"),
        review_tools: bool = typer.Option(False, "--review-tools"),
        allow_tool: list[str] | None = typer.Option(None, "--allow-tool", help="Approve this scoped tool by name."),
        require_check: str | None = typer.Option(None, "--require-check", help="Pin one local verification command for implementation."),
        check_path: list[str] | None = typer.Option(None, "--check-path", help="Observe this exact project file. Repeat to select several."),
        check_timeout: int | None = typer.Option(None, "--check-timeout", metavar="SECONDS", help="Pin the verifier timeout."),
        require_complete_tasks: bool | None = typer.Option(
            None, "--require-complete-tasks/--allow-incomplete-tasks",
            help="Require the existing checklist to remain intact and every task to be checked.",
        ),
        trace_file: Path | None = typer.Option(None, "--trace-file"),
        trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
        trace_http_bodies: int | None = typer.Option(
            None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
            help="Retain private HTTP bodies from supported providers for this many minutes.",
        ),
        json_output: bool = typer.Option(False, "--json")):
    """Run a workflow in a recorded Lite turn under the current approval policy."""
    from wairu.cli.commands.print_cmd import print_command
    from wairu.sessions.required_check import valid_check_command, valid_check_timeout
    from wairu.spec_check_inputs import valid_input_scope
    from wairu.spec_verification import observe_task_checklist

    options = ctx.obj or {}
    try:
        workflow = workflow_for(framework, action)
        if check_path and require_check is None:
            raise SpecError("invalid_check", "--check-path requires --require-check.")
        if require_complete_tasks is not None and require_check is None:
            raise SpecError("invalid_check", "Task completion options require --require-check.")
        if check_timeout is not None:
            if require_check is None:
                raise SpecError("invalid_check", "--check-timeout requires --require-check.")
            if not valid_check_timeout(check_timeout):
                raise SpecError("invalid_check", "--check-timeout requires a supported positive whole-second timeout.")
        if require_check is not None:
            if workflow.scope != "implementation":
                raise SpecError("invalid_check", "--require-check is available for OpenSpec apply and Spec Kit implement.")
            if not valid_check_command(require_check):
                raise SpecError("invalid_check", "--require-check needs a nonempty command of at most 8192 characters.")
        cwd, settings = Path.cwd(), _settings(ctx)
        admission = prepare(cwd, settings, workflow, request, selector=item)
        if require_check is not None:
            if cwd.resolve() != Path(admission["root"]):
                raise SpecError("invalid_check", "Start a workflow with --require-check from its project root.")
            inputs = {
                "version": 1, "paths": sorted(set(check_path or ())), "max_paths": settings.verification_max_paths,
                "max_bytes": settings.verification_max_bytes, "seconds": settings.verification_scan_seconds,
            }
            if not valid_input_scope(inputs):
                raise SpecError("invalid_check", "Supply literal project-relative files within the verification path limit.")
            verification = {
                "framework": workflow.framework, "path": admission["item"], "max_task_bytes": settings.max_file_bytes,
                "inputs": inputs, "completion_freshness": True, "task_completion": None,
            }
            strict_tasks = settings.require_complete_tasks if require_complete_tasks is None else require_complete_tasks
            if strict_tasks:
                checklist = observe_task_checklist(Path(admission["root"]), verification)
                expected = next((row["sha256"] for row in admission["sources"]
                                 if row["path"] == f"{admission['item']}/tasks.md"), None)
                if checklist is None or not checklist["total"] or checklist["tasks_sha256"] != expected:
                    raise SpecError("tasks_unavailable", "Task completion requires a stable, nonempty tasks.md checklist.")
                verification["task_completion"] = checklist["checklist_sha256"]
            admission["scope"].update(required_check=require_check, verification_item=verification)
        prompt = workflow_prompt(workflow, admission)
    except (SpecError, OSError, ValueError) as exc:
        _error(exc, json_output)
    raise typer.Exit(print_command(
        prompt, config=options.get("config_path"), early_config=options.get("early_config"),
        provider=provider, model=model, route=route, engine="lite", record_turn=True,
        spec_workflow_scope=admission["scope"],
        require_check=require_check, reserve_check_round=require_check is not None, check_timeout=check_timeout,
        review_tools=review_tools, output_format="json" if json_output else "text",
        allowed_tools=",".join(allow_tool) if allow_tool else None,
        trace_file=trace_file, trace_context=trace_file is not None,
        trace_http=trace_http, trace_http_bodies=trace_http_bodies,
    ))
