"""Run, recover and inspect durable local review batches."""

import asyncio
import json
import re
import shlex
import sqlite3
import uuid
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from typing import Annotated

import typer

from wairu.cli.commands.swarm_board import app as board_app
from wairu.sessions.journal import default_journal
from wairu.sessions.operator_swarm_jobs import pinned_follow_routes
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_addresses import (
    inspect_worker_address,
    read_worker_message,
    read_worker_messages,
    submit_worker_message,
)
from wairu.sessions.swarm_broadcast import broadcast_message, read_broadcast
from wairu.sessions.swarm_continuations import WorkerAddress
from wairu.sessions.swarm_control import request_member_stop, request_members_stop, request_worker_stop, set_dispatch_hold
from wairu.sessions.swarm_follow_up import (
    bind_operator_follow,
    follow_arguments,
    follow_key_destination,
    follow_reader_grants,
    follow_review_index,
)
from wairu.sessions.swarm_inbox import read_message, submit_message, withdraw_message
from wairu.sessions.swarm_overload import RouteOverload
from wairu.sessions.swarm_peer_groups import (
    create_peer_group,
    link_peer_workers,
    read_peer_group,
    revoke_peer_group,
)
from wairu.sessions.swarm_peer_wakes import grant_peer_wake, revoke_peer_wake
from wairu.sessions.swarm_peers import revoke_peers
from wairu.sessions.swarm_reads import inspect_read_evidence, inspect_read_page
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import batch_retries, read_retry, request_retry
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    bootstrap_route,
    check_inline_template,
    continuation_routes,
    draft_check_options,
    eager_tool_options,
    engine_options,
    fresh_routes,
    operator_manifest,
    required_edit_options,
    required_edit_path_options,
    operator_swarm,
    read_manifest,
    read_submission,
    require_operator_profile,
    role_options,
    validate_submission,
    worktree_options,
)
from wairu.sessions.swarm_wake import list_wakes, read_wake, request_wake
from wairu.sessions.swarm_wake_history import MAX_SEQUENCE, format_batch_wakes, read_batch_wakes

app = typer.Typer(help="Run and inspect review swarms in the current workspace.")

_KeySource = Annotated[tuple[Path, str] | None, typer.Option(
    "--key-from-dotenv", metavar="FILE VARIABLE", help="Use one literal key for the single direct provider instance.",
)]
_WorkerTraceDir = Annotated[Path | None, typer.Option(
    "--trace-dir", file_okay=False, help="Record worker context and HTTP metadata in a private directory.",
)]
_WorkerTraceBodies = Annotated[int | None, typer.Option(
    "--trace-http-bodies", min=1, max=1440, metavar="MINUTES", help="Retain private worker HTTP bodies for this duration.",
)]
_RequireComplete = Annotated[bool, typer.Option(
    "--require-complete", help="Return exit status 1 unless every reviewer completed.",
)]
app.add_typer(board_app, name="board")
capacity_app = typer.Typer(help="Set route concurrency and shared provider quotas.")
app.add_typer(capacity_app, name="capacity")


@capacity_app.command("set")
def set_capacity(
    name: str,
    instances: list[str] = typer.Argument(..., metavar="INSTANCE..."),
    limit: int = typer.Option(..., "--limit", min=1),
    account: bool = typer.Option(False, "--account", help="Share capacity and cooldown across local workspaces."),
) -> None:
    """Set or replace a shared quota's limit and complete instance list."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(scheduler.set_capacity(name, limit, instances, account=account)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@capacity_app.command("list")
def list_capacity(account: bool = typer.Option(False, "--account", help="Show account groups only.")) -> None:
    """Show ticket counts and account cooldown deadlines for configured groups."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(scheduler.capacities(account_only=account)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@capacity_app.command("remove")
def remove_capacity(
    name: str,
    account: bool = typer.Option(False, "--account", help="Remove the limit shared across workspaces."),
) -> None:
    """Remove a shared quota from the selected scope."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        if not scheduler.remove_capacity(name, account=account):
            raise ValueError("Unknown shared capacity group")
        typer.echo(json.dumps({"removed": name, **({"scope": "account"} if account else {})}))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _capacity_route(reference: str) -> tuple[str, str]:
    from wairu.sessions.swarm_routes import canonical_worker_route, split_route

    return split_route(canonical_worker_route(reference))


@capacity_app.command("set-route")
def set_route_capacity(
    route: str = typer.Argument(..., metavar="INSTANCE:MODEL"),
    limit: int = typer.Option(..., "--limit", min=1),
    overload_failures: Annotated[int | None, typer.Option(
        "--overload-failures", min=0, help="Transport failures that trigger a cooldown. Zero disables it.",
    )] = None,
    overload_window: Annotated[float | None, typer.Option(
        "--overload-window", help="Window in seconds for counting failures. Defaults to 10 when enabled.",
    )] = None,
    overload_cooldown: Annotated[float | None, typer.Option(
        "--overload-cooldown", help="Seconds to wait before a single probe. Defaults to 5 when enabled.",
    )] = None,
) -> None:
    """Set an exact route's concurrency ceiling in this workspace."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        overload = None
        if overload_failures is not None:
            fields = dict(failures=overload_failures)
            if overload_window is not None:
                fields["window_seconds"] = overload_window
            if overload_cooldown is not None:
                fields["cooldown_seconds"] = overload_cooldown
            overload = RouteOverload(**fields)
        elif overload_window is not None or overload_cooldown is not None:
            raise ValueError("Set --overload-failures with the overload window or cooldown")
        typer.echo(json.dumps(scheduler.set_route_limit(*_capacity_route(route), limit, overload=overload)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@capacity_app.command("list-routes")
def list_route_capacity() -> None:
    """Show configured route ceilings and current adaptive capacity."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(scheduler.route_limits()))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@capacity_app.command("reset-route")
def reset_route_capacity(route: str = typer.Argument(..., metavar="INSTANCE:MODEL")) -> None:
    """Restore the workspace route's default ceiling."""
    try:
        scheduler = RouteScheduler(default_journal(), str(Path.cwd().resolve()))
        typer.echo(json.dumps(scheduler.set_route_limit(*_capacity_route(route), None)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def _coordinate_operator(
    ctx, journal, workspace, routes, budget, action, *, roles=(), preset_selector=None, recovering_preset=False,
    reader_grants=None, worktrees=None, route_scopes=None, code_index=None, key_from_dotenv=None, trace_dir=None,
    trace_http_bodies=None, key_destination=None, disable_warm_up=False, scoped_recovery=False,
):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.credentials import CredentialError, launch_key_destination
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_routes import pool_grant, worker_startup_providers
    from wairu.sessions.trace_capture import operator_worker_capture

    options = ctx.obj or {}
    require_operator_profile(options.get("config_path"))
    config = options.get("early_config", {})
    if preset_selector is not None or recovering_preset or reader_grants is not None or worktrees or code_index:
        from wairu.config.resolver import resolve_config

        config = resolve_config(options.get("config_path"), scope="runtime").values
    settings = config.get("wairu", {})
    runtime = await asyncio.to_thread(build_grimoire_runtime, settings.get("grimoire", {}))
    preset = None
    if preset_selector is not None:
        from wairu.sessions.swarm_presets import (
            preset_grants,
            resolve_swarm_preset,
            worker_profiles,
        )

        preset = await asyncio.to_thread(resolve_swarm_preset, settings.get("swarm", {}), runtime, preset_selector)
        routes, _ = preset_grants(worker_profiles(preset))
    provider, model = (None, None) if scoped_recovery else bootstrap_route(routes)
    grants = [route if isinstance(route, str) else route.grant for route in routes]
    pool_startup = provider is None and any(pool_grant(grant) for grant in grants)
    if key_from_dotenv is not None:
        from wairu.sessions.coding_pool import checked_destination
        from wairu.sessions.swarm_routes import MemberRoute, split_worker_route

        if (provider is None or any(pool_grant(grant) or split_worker_route(grant)[0] != provider for grant in grants)):
            raise ValueError("--key-from-dotenv requires every selected worker to use the same direct provider instance.")
    worker_capture = operator_worker_capture(trace_dir, trace_http_bodies)
    try:
        provider_scope = await asyncio.to_thread(worker_startup_providers, options.get("config_path"), routes)
        client = await _create_llmcore(
            options.get("config_path"), provider, model, **runtime.llmcore_options(),
            **({"startup_providers": provider_scope} if provider_scope else {}),
            **({"require_default_provider": False} if pool_startup or scoped_recovery else {}),
            **({"disable_warm_up": True} if disable_warm_up else {}),
            **({"key_from_dotenv": key_from_dotenv, "expected_key_destination": key_destination}
               if key_from_dotenv is not None else {}),
        )
        try:
            if key_from_dotenv is not None and any(
                isinstance(route, MemberRoute) and route.destination_revision
                and checked_destination(client, route.target) != route.destination_revision for route in routes
            ):
                raise ValueError("The admitted worker destination changed.")
            if route_scopes:
                from wairu.repl.model_catalog import require_provider_scopes

                require_provider_scopes(client.config, route_scopes)
            destination = launch_key_destination(client.config, provider) if key_from_dotenv is not None else None
            async with AsyncExitStack() as cleanup:
                swarm = await operator_swarm(
                    client, journal, workspace, config, runtime, routes=grants, budget=budget,
                    roles=roles or None, worker_preset=preset,
                    reader_grants=reader_grants, worktrees=worktrees, operator_writers=bool(worktrees),
                    **({"worker_capture": worker_capture} if worker_capture is not None else {}),
                    **({"code_index": code_index} if code_index is not None else {}),
                    **({"cleanup": cleanup} if settings.get("subagents", {}).get("research_tools") else {}),
                )
                return await action(swarm, destination, client)
        finally:
            await client.close()
    except LLMCoreError as exc:
        raise ValueError("The review worker model client could not be used") from exc
    except CredentialError as exc:
        raise ValueError(str(exc)) from exc


def _submit_operator(
    ctx, journal, workspace, args, budget, request_id, *, expected_submission=None, submission=None, route_scopes=None,
    key_from_dotenv=None, trace_dir=None, trace_http_bodies=None,
):
    if submission is None:
        if args.get("resume_agent_ids"):
            budget, submission = bind_operator_follow(journal, workspace, args, request_id, budget=budget)
        else:
            submission = OperatorSubmission.bind(workspace, request_id, args, budget)
    if expected_submission is not None and submission.sha256 != expected_submission:
        raise ValueError("The swarm manifest changed after launch. Submit the current manifest with a new request ID.")
    if operator_manifest(journal, workspace, submission.batch, submission=submission):
        reused = True
    else:
        key_destination = None
        if key_from_dotenv is not None and submission.source_pins:
            key_destination = follow_key_destination(journal, workspace, submission)
        selector = args.pop("preset", None)
        args.pop("compare_models", None)
        args.pop("expected_destinations", None)
        args.pop("expected_pool_reviews", None)
        args.pop("stream", None)
        args.pop("resume_verifications", None)
        args.pop("resume_draft_check", None)
        args.pop("review_commits", None)
        args.pop("member_draft_checks", None)
        args.pop("member_opening_sources", None)
        args.pop("member_opening_queries", None)
        args.pop("member_opening_symbols", None)
        args.pop("member_engines", None)
        args.pop("resume_engines", None)
        args.pop("check_base", None)
        args.pop("require_edit", None)
        args.pop("finish_partial", None)
        args.pop("member_required_edits", None)
        args.pop("member_required_edit_paths", None)
        args.pop("worker_generation_budget", None)
        args.pop("required_evidence_retry_turns", None)
        args.pop("member_tool_schema_eager", None)
        code_index = follow_review_index(journal, workspace, submission, args.pop("code_index", None))
        routes, roles = [], []
        if selector is None:
            config = (ctx.obj or {}).get("early_config", {})
            if submission.destinations is not None:
                continued = list(submission.destinations)
            elif submission.source_pins:
                pinned = pinned_follow_routes(journal, workspace, submission)
                continued = list(pinned) if key_from_dotenv is not None else [route.grant for route in pinned]
            else:
                continued = continuation_routes(journal, workspace, args.get("resume_agent_ids", {}))
            routes = [*fresh_routes(args, config), *continued]
            roles = [role for role in args.get("member_roles", [args.get("role")]) if role]
            if not roles:
                args.pop("member_roles", None)

        async def launch(swarm, destination, _client):
            pins = {selector.split("@", 1)[0]: selector for selector in swarm.role_grants}
            if "role" in args:
                args["role"] = pins[args["role"].split("@", 1)[0]]
            elif "member_roles" in args:
                args["member_roles"] = [pins[role.split("@", 1)[0]] if role else None for role in args["member_roles"]]
            return await swarm.run(**args, _operator_submission=replace(submission, key_destination=destination))

        result = asyncio.run(_coordinate_operator(
            ctx, journal, workspace, routes, budget, launch, roles=roles, preset_selector=selector,
            reader_grants=follow_reader_grants(journal, workspace, submission),
            worktrees=submission.worktrees, route_scopes=route_scopes, code_index=code_index,
            key_from_dotenv=key_from_dotenv, trace_dir=trace_dir, trace_http_bodies=trace_http_bodies,
            key_destination=key_destination,
            **({"disable_warm_up": True} if submission.expected_pool_reviews else {}),
        ))
        if not operator_manifest(journal, workspace, submission.batch, submission=submission):
            raise ValueError(result.get("error", "Swarm submission was refused"))
        reused = result.get("reused", False) or "batch_id" not in result
    report = read_swarm(journal, workspace, submission.batch, include_provider_failures=True)
    return {**report, "submission_reused": reused}


def _emit_operator_report(report, *, require_complete):
    typer.echo(json.dumps(report))
    if not require_complete:
        return
    incomplete = [row for row in report["members"] if row["state"] != "completed"]
    if report["state"] == "completed" and report["members"] and not incomplete:
        return
    typer.echo(f"Swarm {report['batch_id']} did not complete all workers ({report['state']}).", err=True)
    for member in incomplete:
        typer.echo(f"Worker {member['ordinal']} · {member['state'].replace('_', ' ')}", err=True)
    raise typer.Exit(1)


@app.command("run")
def run_swarm(
    ctx: typer.Context,
    manifest: Path | None = typer.Option(None, "--manifest", exists=True, dir_okay=False),
    task: list[str] = typer.Option([], "--task", metavar="ASSIGNMENT",
                                   help="Give one reviewer a literal assignment. Repeat for more reviewers."),
    template: str | None = typer.Option(None, "--template", metavar="TEMPLATE",
                                       help="Shared assignment with a literal {{item}} placeholder."),
    item: list[str] = typer.Option([], "--item", metavar="ITEM", help="Add one input to the template. Repeat for more reviewers."),
    compare_models: bool = typer.Option(False, "--compare-models",
                                        help="Give several explicit model routes the same read-only assignment."),
    budget: str | None = typer.Option(None, "--budget", help="Use this workspace budget with native guarded streaming."),
    stream: bool = typer.Option(False, "--stream", help="Use saved native streaming for fresh direct read-only reviewers."),
    request_id: str | None = typer.Option(None, "--request-id", help="Reuse this UUID to read the same batch."),
    preset: str | None = typer.Option(None, "--preset", help="Use a configured worker preset, optionally pinned as NAME@SHA256."),
    code_index: str | None = typer.Option(None, "--code-index", metavar="COLLECTION[@GENERATION]",
                                         help="Give workers a pinned keyword index with checkout-verified matches."),
    changes: str | None = typer.Option(None, "--changes", metavar="BASE[..HEAD|...HEAD]",
                                      help="Capture tracked Git changes against a base, commit pair or merge base."),
    staged: bool = typer.Option(False, "--staged", help="Review the index against HEAD or --changes BASE."),
    unstaged: bool = typer.Option(False, "--unstaged", help="Review tracked working-tree changes against the index."),
    verification: list[str] = typer.Option([], "--verification", metavar="ASSIGNMENT/RUN_ID",
                                            help="Attach a recorded check for the exact committed comparison."),
    require_read: list[str] = typer.Option([], "--require-read", metavar="SIDE:PATH:FIRST-LAST",
                                            help="Require each reviewer to read this range at the captured base or head."),
    require_workspace_read: list[str] = typer.Option([], "--require-workspace-read", metavar="PATH:FIRST-LAST",
                                                    help="Require each inline reviewer to read this live workspace range."),
    findings: Path | None = typer.Option(None, "--findings", exists=True, dir_okay=False,
                                        help="Check a JSON finding contract against the required read ranges."),
    together: bool = typer.Option(False, "--together", help="Review the selected Git patch as one cross-file change."),
    change_path: list[str] = typer.Option([], "--change-path", help="Restrict Git changes to a literal workspace path."),
    review: str | None = typer.Option(None, "--review", help="Set the review focus for Git changes."),
    model: list[str] = typer.Option([], "--model", metavar="INSTANCE:MODEL",
                                    help="Use a common route, or repeat once per assignment."),
    worktree: list[str] = typer.Option([], "--worktree", metavar="POSITION=ASSIGNMENT_ID",
                                       help="Give a numbered --task or --item an existing managed worktree."),
    opening_source: list[str] = typer.Option([], "--opening-source", metavar="POSITION=PATH:FIRST-LAST",
                                             help="Quote lines from a managed writer's original Git base. Repeat for more ranges."),
    opening_query: list[str] = typer.Option([], "--opening-query", metavar="POSITION=QUERY",
                                            help="Select a managed writer's opening evidence from --code-index."),
    opening_symbol: list[str] = typer.Option([], "--opening-symbol", metavar="POSITION=PATH#SYMBOL",
                                             help="Quote a declaration from a managed writer's original Git base."),
    draft_check: list[str] = typer.Option(
        [], "--draft-check", metavar="POSITION=CHECK",
        help="Select a pinned check or POSITION=@all. Omit to use the profile's writer check.",
    ),
    require_edit: list[str] = typer.Option([], "--require-edit", metavar="POSITION",
                                           help="Require a native edit and changed draft from this fresh writer. Repeat for others."),
    require_edit_path: list[str] = typer.Option(
        [], "--require-edit-path", metavar="POSITION=PATH",
        help="Require a settled native change to a specific owned file. Repeat for more files.",
    ),
    check_base: bool = typer.Option(False, "--check-base",
                                    help="Run each selected draft check before its fresh writer's first model request."),
    role: str | None = typer.Option(None, "--role", help="Use one Grimoire role for explicit or Git review assignments."),
    member_role: list[str] = typer.Option([], "--member-role", metavar="POSITION=ROLE_ID",
                                          help="Give a numbered --task or --item a Grimoire review role."),
    member_engine: list[str] = typer.Option([], "--member-engine", metavar="POSITION=ENGINE",
                                            help="Choose lite or darwin for a numbered fresh worktree worker."),
    member_eager_tools: list[str] = typer.Option([], "--member-eager-tools", metavar="POSITION=TOOL,TOOL",
                                                help="Choose initial tools for a fresh worker with a Lite schema budget."),
    member_timeout: int | None = typer.Option(None, "--member-timeout", metavar="SECONDS",
                                              help="Maximum running time for each reviewer."),
    evidence_retry_turns: int | None = typer.Option(None, "--evidence-retry-turns", min=0,
                                                    help="Extra turns to repair failed required evidence. Zero uses the ordinary turn limit."),
    max_output_tokens: int | None = typer.Option(None, "--max-output-tokens", min=1,
                                                  help="Per-request cap for direct Lite. Budgeted workers use the budget's cap."),
    reasoning_tokens: int | None = typer.Option(None, "--reasoning-tokens", min=0,
                                                 help="Reasoning allowance for direct Lite. Zero shares the generation cap."),
    expected_submission: str | None = typer.Option(None, "--expected-submission", hidden=True),
    expected_route_scopes: str | None = typer.Option(None, "--expected-route-scopes", hidden=True),
    local_job: str | None = typer.Option(None, "--local-job", hidden=True),
    local_owner: str | None = typer.Option(None, "--local-owner", hidden=True),
    local_verification: str | None = typer.Option(None, "--local-verification", hidden=True),
    local_recheck: bool = typer.Option(False, "--local-recheck", hidden=True),
    key_from_dotenv: _KeySource = None,
    trace_dir: _WorkerTraceDir = None,
    trace_http_bodies: _WorkerTraceBodies = None,
    require_complete: _RequireComplete = False,
) -> None:
    """Run literal or templated assignments, a JSON manifest, or tracked Git reviews."""
    from wairu.sessions.swarm_changes import capture_git_review, git_review_selector
    from wairu.sessions.swarm_evidence import parse_committed_read_ranges, parse_workspace_read_ranges

    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        generation = {key: value for key, value in (("max_output_tokens", max_output_tokens),
                                                      ("reasoning_tokens", reasoning_tokens)) if value is not None}
        changes = git_review_selector(changes, staged=staged, unstaged=unstaged, verifications=verification,
                                      required_reads=require_read)
        if require_workspace_read and (changes is not None or manifest is not None or worktree or not (task or item)):
            raise ValueError("Use --require-workspace-read with fresh read-only --task or --item assignments.")
        required_ranges = (parse_workspace_read_ranges(require_workspace_read) if require_workspace_read
                           else parse_committed_read_ranges(require_read))
        if findings is not None and (not required_ranges or manifest is not None or worktree):
            raise ValueError("Use --findings with required read ranges on a fresh read-only assignment.")
        if sum((manifest is not None, changes is not None, bool(task), template is not None)) > 1:
            raise ValueError("Choose --task, --template with --item, --manifest or --changes.")
        if bool(item) != (template is not None):
            raise ValueError("Use --template with at least one --item.")
        if template is not None:
            if compare_models:
                raise ValueError("Use --task for a model comparison on a single assignment.")
            check_inline_template(template, item)
        if changes is None and (change_path or review is not None or together):
            raise ValueError("--change-path, --review and --together require --changes.")
        if worktree and (not (task or item) or compare_models):
            raise ValueError("Use --worktree POSITION=ASSIGNMENT_ID with fresh --task assignments or explicit --item values.")
        if draft_check and not worktree:
            raise ValueError("Use --draft-check POSITION=CHECK with a fresh --worktree assignment.")
        if require_edit_path and not worktree:
            raise ValueError("Use --require-edit-path POSITION=PATH with a fresh --worktree assignment.")
        if require_edit and not worktree:
            raise ValueError("Use --require-edit POSITION with a fresh --worktree assignment.")
        if opening_source and (not worktree or manifest is not None):
            raise ValueError("Use --opening-source with a fresh --worktree assignment, or member_opening_sources in a manifest.")
        if opening_query and (not worktree or manifest is not None):
            raise ValueError("Use --opening-query with a fresh --worktree assignment, or member_opening_queries in a manifest.")
        if opening_symbol and (not worktree or manifest is not None):
            raise ValueError("Use --opening-symbol with a fresh --worktree assignment, or member_opening_symbols in a manifest.")
        if check_base and not draft_check:
            raise ValueError("Use --check-base with --draft-check POSITION=CHECK.")
        if member_role and (not (task or item) or compare_models or preset is not None or role is not None):
            raise ValueError("Use --member-role POSITION=ROLE_ID with explicit --task or --item assignments and individual roles.")
        if member_engine and (not (task or item) or compare_models or preset is not None):
            raise ValueError("Use --member-engine POSITION=ENGINE with fresh --task or --item assignments.")
        if member_eager_tools and not (task or item or changes is not None):
            raise ValueError("Use --member-eager-tools for inline assignments or member_tool_schema_eager in a manifest.")
        if not (changes is not None or task or item) and (model or role is not None or compare_models):
            raise ValueError("Use --model, --role and --compare-models with an inline assignment or --changes.")
        submission = None
        route_scopes = None
        if expected_route_scopes is not None:
            try:
                route_scopes = json.loads(expected_route_scopes)
            except ValueError:
                route_scopes = None
            if not (local_job and isinstance(route_scopes, dict) and route_scopes and all(
                re.fullmatch(r"[\w.-]+", name) and isinstance(scope, str) and re.fullmatch(r"[a-f0-9]{64}", scope)
                for name, scope in route_scopes.items()
            )):
                raise ValueError("Invalid saved provider configuration for the inline swarm launch")
        if local_job is not None or local_owner is not None or local_verification is not None or local_recheck:
            if (manifest is not None or preset is not None or code_index is not None or changes is not None
                    or member_timeout is not None or evidence_retry_turns is not None or stream or task or item or generation
                    or not all((local_job, local_owner, request_id, expected_submission))):
                raise ValueError("Invalid inline swarm launch")
            batch = OperatorSubmission.bind(workspace, request_id, {}, budget).batch
            binding = {"batch": batch, "sha256": expected_submission}
            payload = ProcessJobs(journal, workspace, local_owner).swarm_input(local_job, binding=binding)
            args = validate_submission(payload)
            if args.get("resume_agent_ids"):
                budget, submission = bind_operator_follow(journal, workspace, args, request_id, budget=budget,
                                                          verification=local_verification, recheck=local_recheck)
            else:
                if local_verification is not None or local_recheck:
                    raise ValueError("Verifier feedback requires a saved writable worker")
                submission = OperatorSubmission.bind(workspace, request_id, args, budget)
            if submission.sha256 != expected_submission:
                raise ValueError("The inline swarm assignments differ from the original launch")
        elif manifest is not None:
            args = read_submission(manifest, preset=preset, code_index=code_index, member_timeout=member_timeout,
                                   stream=stream, worker_generation_budget=generation, evidence_retry_turns=evidence_retry_turns)
        elif task or item or changes is not None:
            description = "Operator review"
            tasks = item or task
            commits = None
            if changes is not None:
                captured = asyncio.run(capture_git_review(
                    Path(workspace), changes, paths=change_path, focus=review, together=together,
                    staged=staged, unstaged=unstaged, verifications=verification,
                ))
                tasks = list(captured.assignments.values())
                commits = captured.commits
                description = "Git change review"
            args = {"description": "Model comparison" if compare_models else description,
                    "prompt_template": template or "{{item}}", "items": tasks}
            if commits:
                args["review_commits"] = commits
            if required_ranges:
                args["member_required_reads"] = [required_ranges] * len(tasks)
            if findings is not None:
                args["member_required_findings"] = [read_manifest(findings, "Swarm finding")] * len(tasks)
            if compare_models:
                args.update(compare_models=True, member_models=model)
            elif len(model) > 1:
                args["member_models"] = model
            elif model:
                args["model"] = model[0]
            if role is not None:
                args["role"] = role
            elif member_role:
                args["member_roles"] = role_options(len(tasks), member_role)
            if worktree:
                args["member_worktrees"] = worktree_options(len(tasks), worktree)
            if opening_source:
                args["member_opening_sources"] = opening_source
            if opening_query:
                args["member_opening_queries"] = opening_query
            if opening_symbol:
                args["member_opening_symbols"] = opening_symbol
            if draft_check:
                args["member_draft_checks"] = draft_check_options(len(tasks), draft_check)
            if require_edit:
                args["member_required_edits"] = required_edit_options(require_edit)
            if require_edit_path:
                args["member_required_edit_paths"] = required_edit_path_options(len(tasks), require_edit_path)
            if member_engine:
                args["member_engines"] = engine_options(len(tasks), member_engine)
            if member_eager_tools:
                args["member_tool_schema_eager"] = eager_tool_options(len(tasks), member_eager_tools)
            if check_base:
                args["check_base"] = True
            args = validate_submission(args, preset=preset, code_index=code_index, member_timeout=member_timeout,
                                       stream=stream, worker_generation_budget=generation, evidence_retry_turns=evidence_retry_turns)
        else:
            raise ValueError("Use --task, --template with --item, --manifest or --changes.")
        report = _submit_operator(ctx, journal, workspace, args, budget, request_id,
                                  expected_submission=expected_submission, submission=submission, route_scopes=route_scopes,
                                  key_from_dotenv=key_from_dotenv, trace_dir=trace_dir, trace_http_bodies=trace_http_bodies)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    # The detached supervisor already supplies a pinned submission. Its
    # process outcome should agree with the batch, including on reuse.
    _emit_operator_report(report, require_complete=require_complete or expected_submission is not None)


@app.command("follow")
def follow_worker(
    ctx: typer.Context,
    worker: str = typer.Argument(..., help="Stable agent_id from an operator swarm roster."),
    instruction: str = typer.Argument(..., help="The new assignment, quoted as one argument."),
    request_id: str | None = typer.Option(None, "--request-id", help="Reuse this UUID to read the same follow-up."),
    verification: str | None = typer.Option(
        None, "--verification", metavar="RUN_ID", help="Attach a failed committed or sealed draft check from this writer.",
    ),
    recheck: bool = typer.Option(
        False, "--recheck", help="Run the selected check after edit rounds in a detached draft checkout under your account.",
    ),
    draft_check: str | None = typer.Option(
        None, "--draft-check", metavar="NAME",
        help="Run this check from the original profile after edits, or use @all for every check.",
    ),
    require_edit: bool = typer.Option(False, "--require-edit", help="Require a recorded edit and a changed writer checkout."),
    finish_partial: bool = typer.Option(
        False, "--finish-partial", help="Preserve verified edits and complete the saved writer's required files.",
    ),
    require_edit_path: list[str] = typer.Option(
        [], "--require-edit-path", metavar="PATH", help="Require a settled native change to this owned file. Repeat for more files.",
    ),
    engine: str | None = typer.Option(None, "--engine", help="Choose lite or retain the original darwin worker."),
    member_timeout: int | None = typer.Option(None, "--member-timeout", metavar="SECONDS",
                                               help="Maximum running time for this follow-up."),
    key_from_dotenv: _KeySource = None,
    trace_dir: _WorkerTraceDir = None,
    trace_http_bodies: _WorkerTraceBodies = None,
    require_complete: _RequireComplete = False,
) -> None:
    """Give a saved operator worker a new assignment under its original grant."""
    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        args = follow_arguments(worker, instruction, require_edit=require_edit, engine=engine, member_timeout=member_timeout,
                                draft_check=draft_check, required_paths=require_edit_path, finish_partial=finish_partial)
        budget, submission = bind_operator_follow(
            journal, workspace, args, request_id, verification=verification, recheck=recheck,
        )
        report = _submit_operator(ctx, journal, workspace, args, budget, request_id, submission=submission,
                                  key_from_dotenv=key_from_dotenv, trace_dir=trace_dir, trace_http_bodies=trace_http_bodies)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit_operator_report(report, require_complete=require_complete)


@app.command("resume")
def resume_swarm(
    ctx: typer.Context,
    batch_id: str,
    generation: int = typer.Option(..., "--generation", min=1, help="Generation inspected in swarm status."),
    member: list[int] | None = typer.Option(None, "--member", help="Repeat to select members. With --settle, select saved results."),
    failed: bool = typer.Option(False, "--failed", help="Select only failed members."),
    settle: bool = typer.Option(False, "--settle", help="Publish saved results without starting workers."),
    retry_unknown: bool = typer.Option(False, "--retry-unknown", help="Authorize retry when an earlier request might have run."),
    retry_unknown_member: list[int] | None = typer.Option(
        None, "--retry-unknown-member", min=1, max=128, metavar="POSITION",
        help="Authorize a resend for this selected member only. Repeat for other approved members.",
    ),
    retry_read_timeout: int | None = typer.Option(
        None, "--retry-read-timeout", min=1, max=2**31 - 1, metavar="SECONDS",
        help="Set the HTTP read timeout for one selected direct Lite worker resend.",
    ),
    restart: bool = typer.Option(
        False, "--restart",
        help="Start fresh sessions for selected buffered members. Use the reviewed recovery command for a managed writer.",
    ),
    restart_member: list[int] | None = typer.Option(None, "--restart-member", min=1, max=128,
                                                    help="Start a fresh session for this selected member only."),
    checkout_sha256: str | None = typer.Option(
        None, "--checkout-sha256", metavar="DIGEST",
        help="Use the exact managed checkout inspected by swarm recovery.",
    ),
    reviewed_at: int | None = typer.Option(None, "--at", min=1, hidden=True),
    key_from_dotenv: _KeySource = None,
    trace_dir: _WorkerTraceDir = None,
    trace_http_bodies: _WorkerTraceBodies = None,
) -> None:
    """Recover a manifest-submitted batch from its saved route, role and reader scope."""
    from wairu.credentials import (
        compatible_provider_needs_key,
        first_missing_provider_credential,
        format_missing_provider_credential,
    )
    from wairu.sessions.swarm_receipts import (
        operator_settlement_offer,
        operator_settlement_state,
        settle_operator_swarm,
        settle_saved_swarm,
    )
    from wairu.sessions.swarm_retry import (
        fresh_worker_selection, retry_candidate, select_retry_members, unknown_retry_selection, validate_restart_checkout,
    )
    from wairu.sessions.swarm_index import reviewed_index
    from wairu.sessions.swarm_routes import OPERATOR_REPLAY_SCOPE, MemberRoute, operator_recovery_routes
    from wairu.sessions.swarm_view import select_worker_attempt

    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        batch = uuid.UUID(batch_id).hex
        if settle:
            if any((failed, retry_unknown, retry_unknown_member, retry_read_timeout, restart, restart_member,
                    checkout_sha256 is not None, key_from_dotenv, trace_dir, trace_http_bodies)):
                raise ValueError("Use --settle without retry options, credentials or tracing")
            report = asyncio.run(settle_saved_swarm(
                journal, workspace, batch, generation, reviewed_at, config_path=(ctx.obj or {}).get("config_path"),
                selection=member or (),
            ))
            typer.echo(json.dumps(report))
            return
        opening = operator_manifest(journal, workspace, batch)
        if opening is None:
            raise ValueError("Unknown operator swarm in this workspace")
        roster = read_swarm(journal, workspace, batch)
        if roster["generation"] != generation:
            raise ValueError(f"Stale generation {generation}. This swarm is on generation {roster['generation']}")
        if reviewed_at is not None and reviewed_at != roster["through_seq"]:
            raise ValueError("The reviewed roster has changed")
        retry_members = unknown_retry_selection(member, retry_unknown, retry_unknown_member)
        if retry_read_timeout is not None and (
            not retry_unknown or len(member or ()) != 1 or failed or restart or restart_member
            or opening["operator_submission"].get("tower")
        ):
            raise ValueError("--retry-read-timeout requires --retry-unknown and one explicitly selected operator worker")
        if failed:
            if member or restart or restart_member:
                raise ValueError("Use --failed or select workers explicitly with --member")
            member = [row["ordinal"] for row in roster["members"] if row["state"] == "failed" and retry_candidate(row)]
            if not member:
                raise ValueError("There are no failed members to resume. Use swarm recovery to inspect the recorded outcomes.")
        if opening["operator_submission"].get("tower"):
            from wairu.sessions.tower import Tower
            from wairu.sessions.tower_missions import resume
            from wairu.sessions.worktrees import Worktrees

            if reviewed_at is not None or checkout_sha256 is not None:
                raise ValueError("Recover Tower writers through their Tower roster")
            if any(value is not None for value in (key_from_dotenv, trace_dir, trace_http_bodies)):
                raise ValueError("Recover Tower writers with the Tower command and its configured credentials.")
            if restart or restart_member:
                raise ValueError("Tower writers recover the original checkout and worker history")
            if retry_members:
                raise ValueError("Recover Tower writers through their Tower retry command")
            tower = Tower(Worktrees(journal, Path(workspace)))
            _, report = asyncio.run(resume(
                tower, batch, generation, member or None, retry_unknown, (ctx.obj or {}).get("config_path"),
            ))
            typer.echo(json.dumps(report))
            return
        exact_selection = bool(
            member or failed or retry_unknown or restart or restart_member or reviewed_at is not None
        )
        retained = any(row.get("retained_completion") for row in roster["members"])
        if not exact_selection and not (key_from_dotenv or trace_dir or trace_http_bodies):
            saved_draft = roster["state"] == "open" and any(
                row["state"] == "started" and row.get("generation", 1) == generation and row.get("saved_checked_draft")
                for row in roster["members"]
            )
            if (roster["state"] in {"open", "completed"} and operator_settlement_state(roster) == "completed") or (
                retained and operator_settlement_offer(roster)
            ) or saved_draft:
                report = asyncio.run(settle_operator_swarm(
                    journal, workspace, batch, generation, roster["through_seq"],
                    config_path=(ctx.obj or {}).get("config_path"),
                ))
                typer.echo(json.dumps(report))
                return
        if restart and not member:
            raise ValueError("A fresh worker restart requires individual --member selections")
        fresh_members = fresh_worker_selection(member, restart, restart_member)
        validate_restart_checkout(checkout_sha256, generation, reviewed_at, member, fresh_members,
                                  retry_unknown or retry_members)
        recovering_preset = "worker_preset" in opening
        selected = select_retry_members(roster, member or None, retry_unknown,
                                        fresh_members=fresh_members, retry_unknown_members=retry_members)
        ordinals = [row["ordinal"] for row in selected]
        routes = operator_recovery_routes(opening, selected)
        scoped_recovery = (
            opening.get("worker_replay_scope") == OPERATOR_REPLAY_SCOPE and key_from_dotenv is None
            and all(isinstance(route, MemberRoute) for route in routes)
        )
        if opening.get("worker_replay_scope") != OPERATOR_REPLAY_SCOPE and key_from_dotenv is None:
            routes = [route.grant for route in routes]
        index = reviewed_index(opening)
        code_index = f"{index['collection']}@{index['generation']}" if index else None

        key_destination = opening["operator_submission"].get("key_destination")
        if key_from_dotenv is not None and key_destination is None:
            raise ValueError("This swarm has no saved named key destination. Start a new swarm with --key-from-dotenv.")

        async def recover(swarm, _destination, client):
            attempted = ordinals
            deferred = []
            if scoped_recovery:
                available = set(client.get_available_providers())
                for ordinal, route in zip(ordinals, routes, strict=True):
                    if route.instance not in available or compatible_provider_needs_key(client.get_provider(route.instance)):
                        deferred.append({"ordinal": ordinal, "instance": route.instance})
                if deferred:
                    if exact_selection or len(deferred) == len(ordinals):
                        unavailable = ", ".join(f"worker {row['ordinal']} ({row['instance']})" for row in deferred)
                        detail = f"Restore the approved provider for {unavailable} before retrying this selection."
                        requirement = await asyncio.to_thread(
                            first_missing_provider_credential, SimpleNamespace(_llmcore=client),
                            [row["instance"] for row in deferred], config=client.config,
                        )
                        if requirement:
                            detail += f" {format_missing_provider_credential(requirement)}"
                        raise ValueError(detail)
                    blocked = {row["ordinal"] for row in deferred}
                    attempted = [ordinal for ordinal in ordinals if ordinal not in blocked]
            result = await swarm.resume(batch, generation=generation, members=attempted,
                                        retry_unknown=retry_unknown, retry_unknown_members=retry_unknown_member,
                                        restart=restart, restart_members=restart_member,
                                        reviewed_at=roster["through_seq"], retry_read_timeout=retry_read_timeout,
                                        **({"checkout_sha256": checkout_sha256} if checkout_sha256 is not None else {}),
                                        defer_changed_worktrees=not exact_selection)
            return result, attempted, deferred

        result, attempted, deferred = asyncio.run(_coordinate_operator(
            ctx, journal, workspace, routes, opening.get("budget_id"), recover,
            recovering_preset=recovering_preset,
            reader_grants=opening["operator_submission"].get("readers"),
            worktrees=opening["operator_submission"].get("worktrees"),
            code_index=code_index,
            key_from_dotenv=key_from_dotenv, trace_dir=trace_dir, trace_http_bodies=trace_http_bodies,
            key_destination=key_destination, scoped_recovery=scoped_recovery,
        ))
        if "batch_id" not in result:
            raise ValueError(result.get("error", "Swarm recovery was refused"))
        report = read_swarm(journal, workspace, batch)
        retry_generation = generation + 1
        incomplete = []
        deferred_worktrees = result.get("deferred_worktrees", [])
        blocked_worktrees = {row["ordinal"] for row in deferred_worktrees}
        for ordinal in attempted:
            if ordinal in blocked_worktrees:
                continue
            _, attempt = select_worker_attempt(report, ordinal, retry_generation)
            if attempt["state"] != "completed":
                incomplete.append(f"Worker {ordinal} · {attempt['state'].replace('_', ' ')}")
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if deferred:
        report["deferred_members"] = deferred
    typer.echo(json.dumps(report))
    if incomplete or deferred or deferred_worktrees:
        typer.echo(f"Swarm retry generation {retry_generation} did not complete all selected workers.", err=True)
        for line in incomplete:
            typer.echo(line, err=True)
        for row in deferred:
            typer.echo(f"Worker {row['ordinal']} · provider {row['instance']} unavailable", err=True)
        for row in deferred_worktrees:
            typer.echo(f"Worker {row['ordinal']} · {row['detail']}", err=True)
        typer.echo(f"wairu swarm status {batch}", err=True)
        raise typer.Exit(1)


@app.command("presets")
def presets(ctx: typer.Context, name: str | None = typer.Argument(None)) -> None:
    """Inspect effective worker profiles and their role digests without a model client."""
    from wairu.config.resolver import resolve_config
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_presets import swarm_preset_rows

    try:
        settings = resolve_config((ctx.obj or {}).get("config_path"), scope="runtime").values.get("wairu", {})
        runtime = build_grimoire_runtime(settings.get("grimoire", {}))
        rows = swarm_preset_rows(settings.get("swarm", {}), runtime, name)
        typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _preview_memory(profile, preset, task, worker, details):
    from wairu.config.resolver import resolve_config
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_memory import preview_swarm_memory
    from wairu.sessions.swarm_presets import resolve_swarm_preset

    settings = resolve_config(profile, scope="runtime").values.get("wairu", {})
    runtime = build_grimoire_runtime(settings.get("grimoire", {}))
    selected = resolve_swarm_preset(settings.get("swarm", {}), runtime, preset)
    return preview_swarm_memory(default_journal(), str(Path.cwd().resolve()), selected, runtime, task,
                                worker=worker, details=details)


@app.command("preview-memory")
def preview_memory(
    ctx: typer.Context,
    preset: str = typer.Argument(..., help="Worker preset NAME or NAME@SHA256."),
    task: str = typer.Argument(..., help="The expanded assignment to send to the worker."),
    worker: str | None = typer.Option(None, "--worker", help="Named worker, or use the preset default."),
    details: int = typer.Option(0, "--details", min=0, help="Maximum omitted lesson IDs to show."),
) -> None:
    """Preview private lesson selection locally for a trained Swarm worker."""
    try:
        report = _preview_memory((ctx.obj or {}).get("config_path"), preset, task, worker, details)
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def swarm_memory_command(profile, arguments):
    from typer.main import get_command

    cmd = get_command(app).commands["preview-memory"]
    try:
        context = cmd.make_context("/swarm preview-memory", shlex.split(arguments), help_option_names=[])
    except Exception as exc:
        raise ValueError(str(exc)) from exc
    with context:
        return json.dumps(_preview_memory(profile, **context.params), ensure_ascii=False, indent=2)


@app.command("roles")
def roles(ctx: typer.Context, role_id: str | None = typer.Argument(None)) -> None:
    """List worker roles and personas or inspect their exact instructions."""
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_roles import worker_info

    try:
        section = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("grimoire", {})
        runtime = build_grimoire_runtime(section)
        info = worker_info(runtime, role_id)
        typer.echo(json.dumps(info, ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("list")
def list_batches(limit: int = typer.Option(50, min=1, max=500)) -> None:
    """List recent authorized batches in this workspace, newest first."""
    try:
        rows = default_journal().streams(str(Path.cwd().resolve()), "swarm", limit=limit)
    except FileNotFoundError:
        rows = []
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows))


@app.command("status")
def status(batch_id: str) -> None:
    """Show the last committed state and result for every member in item order."""
    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        roster = read_swarm(journal, workspace, batch_id, include_provider_failures=True)
        if any(member.get("required_reads") for member in roster["members"]):
            from wairu.sessions.swarm_watch import observe_swarm_workers

            activity = observe_swarm_workers(journal, workspace, roster)
            for member in roster["members"]:
                for field in ("read_coverage", "finding_progress"):
                    if current := activity.get(field, {}).get(member["ordinal"]):
                        member[field] = current
        if receipts := batch_retries(journal, workspace, batch_id):
            roster["retry_requests"] = receipts
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(roster))


@app.command("watch")
def watch(
    batch_id: str | None = typer.Argument(None, help="Batch ID from a recorded swarm."),
    member: list[int] | None = typer.Option(None, "--member", min=1, max=128, help="Repeat to watch selected workers."),
    once: bool = typer.Option(False, "--once", help="Read one snapshot and return."),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON line per changed snapshot."),
    recorded_captures: bool = typer.Option(False, "--recorded-captures", help="Follow private captures recorded by each worker."),
    request_id: str | None = typer.Option(None, "--request-id", help="Watch the batch for an operator launch UUID."),
    wait_for_start: int | None = typer.Option(None, "--wait-for-start", min=1, max=300, metavar="SECONDS",
                                             help="Wait up to this long for the batch to be admitted."),
) -> None:
    """Monitor worker requests, tools and checks from the original workspace."""
    from wairu.sessions.swarm_watch import format_swarm_watch, watch_swarm

    def emit(snapshot):
        if json_output:
            typer.echo(json.dumps(snapshot))
        elif "capture" in snapshot:
            from wairu.cli.turn_trace_watch import format_trace_watch
            from wairu.host.job_access import plain_output

            detail = format_trace_watch(snapshot)
            if path := snapshot.get("path"):
                detail += f" · {path}"
            typer.echo(plain_output(f"Member {snapshot['member']} · g{snapshot['generation']} · {detail}"))
        else:
            typer.echo(format_swarm_watch(snapshot))

    try:
        if (batch_id is None) == (request_id is None):
            raise ValueError("Supply a batch ID or --request-id.")
        workspace = str(Path.cwd().resolve())
        batch = OperatorSubmission.bind(workspace, request_id, {}, None).batch if request_id is not None else uuid.UUID(batch_id).hex
        watch_swarm(default_journal(), workspace, batch, emit,
                    members=member or (), once=once, recorded_captures=recorded_captures, wait_for_start=wait_for_start)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("withhold")
def withhold(
    batch_id: str,
    generation: int = typer.Option(..., "--generation", min=1, help="Generation shown in swarm recovery."),
    at: int = typer.Option(..., "--at", min=1, help="Journal cursor shown in swarm recovery."),
    member: int = typer.Option(..., "--member", min=1, help="The saved writer whose report to withhold."),
) -> None:
    """Keep the current checkout and withhold one saved writer report from its recorded parent."""
    from wairu.sessions.swarm_offline_settlement import withhold_saved_writer

    try:
        receipt = withhold_saved_writer(default_journal(), str(Path.cwd().resolve()), batch_id, member, generation, at)
        typer.echo(json.dumps(receipt))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("recovery")
def recovery(
    batch_id: str,
    member: list[int] | None = typer.Option(None, "--member", min=1, max=128, help="Repeat to inspect selected workers."),
    text: bool = typer.Option(False, "--text", help="Show recovery reasons and commands as text."),
    socket_path: Path | None = typer.Option(None, "--socket", help="Read the recovery view from a shared local host."),
) -> None:
    """Inspect recovery options without starting any workers."""
    from wairu.sessions.swarm_recovery_view import format_swarm_recovery, read_swarm_recovery

    try:
        if socket_path is None:
            report = read_swarm_recovery(default_journal(), str(Path.cwd().resolve()), batch_id, member or [])
        else:
            from wairu.host.client import attach_host

            async def read_recovery():
                async with attach_host(socket_path, workspace=Path.cwd()) as client:
                    return await client.read_swarm_recovery(batch_id, members=member or [])

            report = asyncio.run(read_recovery())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_recovery(report) if text else json.dumps(report))


@app.command("brief")
def brief(
    batch_id: str,
    member: list[str] = typer.Option([], "--member", metavar="N[@GENERATION]",
                                     help="Choose a worker generation. Repeat to compare reports."),
    focus: str | None = typer.Option(None, "--focus", help="Add a question to the synthesis prompt."),
    read_bytes: int = typer.Option(0, "--read-bytes", min=0, help="Include archived source excerpts within a byte budget."),
) -> None:
    """Print a synthesis prompt with saved reports and their exact receipts."""
    from wairu.sessions.swarm_brief import workspace_swarm_brief

    try:
        typer.echo(workspace_swarm_brief(batch_id, member, focus, read_bytes=read_bytes))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("result")
def result(
    batch_id: str,
    member: int = typer.Argument(..., min=1, max=128),
    generation: int | None = typer.Option(None, "--generation", min=1),
    receipt: int | None = typer.Option(None, "--receipt", min=1),
    page: int = typer.Option(1, "--page", min=1),
) -> None:
    """Read one page of a worker's saved result and show its journal receipt."""
    from wairu.sessions.swarm_view import swarm_result_report

    try:
        report = swarm_result_report(
            default_journal(), str(Path.cwd().resolve()), uuid.UUID(batch_id).hex, member,
            generation=generation, receipt=receipt, page=page, prefix="wairu swarm",
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(report)


@app.command("find")
def find(
    query: str = typer.Argument(..., help="Literal phrase to find in completed worker reports."),
    batch: str | None = typer.Option(None, "--batch", help="Search one saved batch."),
    before: int | None = typer.Option(None, "--before", min=1, help="Resume at the supplied older-results cursor."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Find saved reports and get the exact result receipt and page for each hit."""
    from wairu.sessions.swarm_finding_search import format_swarm_findings, search_swarm_findings

    try:
        result = search_swarm_findings(default_journal(), str(Path.cwd().resolve()), query, batch=batch, before=before)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        hits = [{**hit.ref.coordinates(), "page": hit.page, "excerpt": hit.excerpt} for hit in result.hits]
        typer.echo(json.dumps({"hits": hits, "next_before": result.next_before}, ensure_ascii=False))
    else:
        typer.echo(format_swarm_findings(result, prefix="wairu swarm"))


@app.command("assignment")
def assignment(
    batch_id: str,
    member: int = typer.Argument(..., min=1, max=128),
    page: int = typer.Option(1, "--page", min=1),
    digest: str | None = typer.Option(None, "--sha256", help="Require the saved assignment digest."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Read the assignment text saved when a worker was admitted."""
    from wairu.sessions.swarm_assignments import read_worker_assignment

    try:
        saved = read_worker_assignment(default_journal(), str(Path.cwd().resolve()), batch_id, member, digest=digest)
        report = json.dumps(saved.record(page)) if json_output else saved.report(page, prefix="wairu swarm")
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(report)


@app.command("live")
def live(
    batch_id: str,
    member: int = typer.Argument(..., min=1, max=128),
    generation: int | None = typer.Option(None, "--generation", min=1),
    follow: bool = typer.Option(False, "--follow", help="Emit changed snapshots as JSON lines until the worker ends."),
) -> None:
    """Read the visible response of an active streaming swarm worker."""
    from wairu.sessions.swarm_live import TERMINAL_LIVE_STATES, read_swarm_live

    try:
        batch = uuid.UUID(batch_id).hex
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        previous = None
        while True:
            report = read_swarm_live(journal, workspace, batch, member, generation=generation)
            if report != previous:
                typer.echo(json.dumps(report))
            if not follow or report["state"] in TERMINAL_LIVE_STATES:
                return
            generation = report["generation"]
            previous = report
            sleep(0.5)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("diff")
def worker_diff(
    batch_id: str,
    member: int = typer.Argument(..., min=1, max=128),
    generation: int | None = typer.Option(None, "--generation", min=1),
    receipt: int | None = typer.Option(None, "--receipt", min=1),
    operation: int | None = typer.Option(None, "--operation", min=1),
    page: int = typer.Option(1, "--page", min=1),
    json_output: bool = typer.Option(False, "--json"),
    patch: bool = typer.Option(False, "--patch", help="Export a Git patch from confirmed file images."),
    max_bytes: int | None = typer.Option(None, "--max-bytes", min=1, help="Maximum total input bytes for --patch."),
) -> None:
    """Read the saved edits and outcomes at one worktree worker result."""
    from wairu.sessions.swarm_diff import format_swarm_diff, read_swarm_diff

    try:
        journal, workspace, batch = default_journal(), str(Path.cwd().resolve()), uuid.UUID(batch_id).hex
        if patch:
            from wairu.sessions.swarm_patch_export import read_swarm_patch

            if operation is not None or page != 1 or json_output:
                raise ValueError("--patch exports all confirmed edits as Git patch bytes")
            options = {"max_bytes": max_bytes} if max_bytes is not None else {}
            data = read_swarm_patch(journal, workspace, batch, member, generation=generation, receipt=receipt, **options)
            stream = typer.get_binary_stream("stdout")
            stream.write(data)
            stream.flush()
            return
        if max_bytes is not None:
            raise ValueError("--max-bytes requires --patch")
        report = read_swarm_diff(journal, workspace, batch, member,
                                 generation=generation, receipt=receipt, operation=operation, page=page)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output else format_swarm_diff(report))


@app.command("commit")
def worker_commit(
    batch_id: str,
    member: int = typer.Argument(..., min=1, max=128),
    generation: int | None = typer.Option(None, "--generation", min=1),
    receipt: int | None = typer.Option(None, "--receipt", min=1),
    expected: str | None = typer.Option(None, "--apply", help="Confirm the exact digest from the preview."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Preview or commit the saved changes of a successful worktree worker."""
    from wairu.sessions.swarm_commits import commit_worker_result, format_worker_commit

    try:
        report = commit_worker_result(default_journal(), str(Path.cwd().resolve()), batch_id, member,
                                      generation=generation, receipt=receipt, expected=expected)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output else format_worker_commit(report))


@app.command("compare")
def compare(
    batch_id: str,
    left: str = typer.Argument(..., help="MEMBER[@GENERATION] or BATCH:MEMBER[@GENERATION]."),
    right: str = typer.Argument(..., help="Member selector, BATCH:MEMBER[@GENERATION], or previous."),
    left_page: int = typer.Option(1, min=1),
    right_page: int = typer.Option(1, min=1),
    metrics: bool = typer.Option(False, "--metrics", help="Compare usage and request measurements."),
    json_output: bool = typer.Option(False, "--json", help="Print the metrics comparison as JSON."),
) -> None:
    """Compare saved worker reports or inspect a continued worker against its predecessor."""
    from wairu.sessions.swarm_view import format_swarm_comparison, read_worker_comparison

    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if metrics:
            if left_page != 1 or right_page != 1:
                raise ValueError("Report page options apply to the findings view.")
            from wairu.sessions.swarm_comparison import format_swarm_metrics_comparison, read_swarm_metrics_comparison

            report = read_swarm_metrics_comparison(journal, workspace, batch_id, left, right)
            output = json.dumps(report, indent=2) if json_output else format_swarm_metrics_comparison(report)
        else:
            if json_output:
                raise ValueError("Use --json with --metrics.")
            reports = read_worker_comparison(journal, workspace, batch_id, left, right,
                                             left_page=left_page, right_page=right_page)
            output = format_swarm_comparison(reports)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(output)


@app.command("reads")
def reads(batch_id: str, member: int = typer.Option(..., "--member", min=1, max=128),
          before: int | None = typer.Option(None, "--before", min=1)) -> None:
    """List one worker's native file reads, newest first."""
    try:
        page = inspect_read_page(default_journal(), str(Path.cwd().resolve()), batch_id, member=member, before=before)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(page, indent=2))


@app.command("usage")
def usage(
    batch_id: str,
    member: int | None = typer.Option(None, "--member", min=1, max=128),
    generation: int | None = typer.Option(None, "--generation", min=1),
    details: bool = typer.Option(False, "--attempts", help="Show individual ledger or worker usage receipts."),
    tree: bool = typer.Option(False, "--tree", help="Include the entire review tree and its peer wakes."),
    text: bool = typer.Option(False, "--text", help="Print a terminal report."),
) -> None:
    """Inspect recorded tokens, settled charges and open holds for one swarm."""
    from wairu.sessions.swarm_usage import format_swarm_usage, local_swarm_usage

    try:
        report = local_swarm_usage(batch_id, member=member, generation=generation, details=details, tree=tree)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_usage(report) if text else json.dumps(report, indent=2))


@app.command("read")
def read(batch_id: str, read_id: str, member: int | None = typer.Option(None, "--member", min=1, max=128),
         quote: bool = typer.Option(False, "--quote", help="Print the verified rows as a ready-to-paste chat quote.")) -> None:
    """Inspect verified historical display rows from a worker's native file read."""
    from wairu.sessions.swarm_reads import worker_read_quote

    try:
        report = inspect_read_evidence(default_journal(), str(Path.cwd().resolve()), batch_id, read_id, member=member)
        output = worker_read_quote(report) if quote else json.dumps(report, indent=2)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(output)


@app.command("timeline")
def timeline(
    batch_id: str,
    member: int | None = typer.Option(None, min=1, help="Original member ordinal to inspect."),
    capture: list[Path] | None = typer.Option(None, "--capture", help="Attach a private worker capture. Repeat for more."),
    tree: bool = typer.Option(False, "--tree", help="Show the receipt timeline as text."),
    socket_path: Path | None = typer.Option(None, "--socket", help="Read the timeline from a shared local host."),
) -> None:
    """Follow original assignments through restarts and selective retries."""
    from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_local_swarm_timeline

    try:
        if socket_path is None:
            report = inspect_local_swarm_timeline(batch_id, member, captures=capture or ())
        else:
            if capture:
                raise ValueError("Choose a local timeline to attach private captures")
            from wairu.host.client import attach_host

            async def read_timeline():
                async with attach_host(socket_path, workspace=Path.cwd()) as client:
                    return await client.read_swarm_timeline(batch_id, member=member)

            report = asyncio.run(read_timeline())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_timeline(report) if tree else json.dumps(report, indent=2))


@app.command("receipt")
def tool_receipt(
    batch_id: str,
    turn_id: str = typer.Argument(..., help="Full worker turn ID from the swarm timeline."),
    sequence: int = typer.Argument(..., min=1, help="Tool result receipt in that worker turn."),
    output: bool = typer.Option(False, "--output", help="Include redacted saved output."),
    offset: int | None = typer.Option(None, "--offset", min=0, help="Start at this output character offset."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Maximum characters of redacted output."),
    export_search: Path | None = typer.Option(None, "--export-search", help="Save a native keyword search as a private receipt."),
    json_output: bool = typer.Option(False, "--json"),
    socket_path: Path | None = typer.Option(None, "--socket", help="Read from a shared local host."),
) -> None:
    """Open a settled tool result from one recorded swarm worker turn."""
    from wairu.sessions.swarm_timeline import read_swarm_tool_receipt
    from wairu.sessions.tool_inventory_receipts import TOOL_OUTPUT_PAGE, format_tool_receipt

    if not output and (offset is not None or limit is not None):
        raise typer.BadParameter("Use --output with --offset or --limit.")
    command = "wairu swarm receipt"
    workspace = Path.cwd().resolve()
    try:
        if export_search is not None:
            from wairu.sessions.code_search_receipt import write_code_search_receipt
            from wairu.sessions.swarm_index import recorded_search_receipt

            if output or socket_path is not None:
                raise ValueError("Export a search from the local journal without --output or --socket.")
            payload = recorded_search_receipt(default_journal(), workspace, batch_id, turn_id, sequence)
            typer.echo(json.dumps(write_code_search_receipt(export_search, payload), ensure_ascii=False))
            return
        if socket_path is None:
            report = read_swarm_tool_receipt(default_journal(), str(workspace), batch_id, turn_id, sequence, output=output,
                                             offset=offset or 0, limit=limit if limit is not None else TOOL_OUTPUT_PAGE)
        else:
            from wairu.host.client import attach_host

            async def read_attached():
                async with attach_host(socket_path, workspace=workspace) as client:
                    return await client.read_swarm_tool_receipt(batch_id, turn_id, sequence, output=output,
                                                                offset=offset or 0, limit=limit)

            report = asyncio.run(read_attached())
            command += f" --socket {shlex.quote(str(socket_path))}"
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    coordinate = f"{report['worker']['batch']} {report['turn_id']} {sequence}"
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output else
               format_tool_receipt(report, command=command, coordinate=coordinate))


@app.command("research-findings")
def research_findings(
    batch_id: str,
    member: int | None = typer.Option(None, "--member", min=1, help="Filter by original member ordinal."),
    json_output: bool = typer.Option(False, "--json", help="Output structured finding and receipt references."),
) -> None:
    """List archived findings recorded by this swarm and their Council selectors."""
    from wairu.sessions.swarm_timeline import format_swarm_research_findings, read_swarm_research_findings

    try:
        report = read_swarm_research_findings(default_journal(), str(Path.cwd().resolve()), batch_id, member)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, indent=2) if json_output else format_swarm_research_findings(report))


@app.command("recover-draft")
def recover_draft(
    batch_id: str,
    member: int = typer.Argument(..., min=1, help="Original member ordinal to inspect."),
    run: str | None = typer.Option(None, "--run", help="Select a full run ID from swarm recovery or the worker timeline."),
    output: bool = typer.Option(False, "--output", help="Include the bounded diagnostic saved by the verifier."),
    repair: bool = typer.Option(False, "--repair", help="Select approved edits retained after the checkout changed."),
    worktree: Path | None = typer.Option(None, "--worktree", help="Seed a fresh managed assignment at this path."),
    verifier_profile: Path | None = typer.Option(
        None, "--verifier-profile", help="Pin a replacement profile after an unavailable check, timeout, or unconfirmed test exit.",
    ),
) -> None:
    """Inspect or recover a retained draft from a worktree writer."""
    from wairu.sessions.swarm_draft_recovery import recover_checked_draft
    from wairu.sessions.worktree_verifiers import read_profile

    try:
        profile = read_profile(verifier_profile) if verifier_profile is not None else None
        report = recover_checked_draft(default_journal(), Path.cwd().resolve(), batch_id, member,
                                      run=run, output=output, worktree=worktree, verification_profile=profile,
                                      repair=repair)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if repair and (recovered := report.get("worktree")) and recovered["target_head"] and recovered["head"]:
        report["verification_command"] = (
            f"wairu worktree verify-profile {recovered['assignment']} --base {recovered['target_head']}"
            f" --head {recovered['head']}"
        )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("lineage")
def lineage(
    worker: str = typer.Argument(..., help="Original stable agent ID from swarm status."),
    capture: list[Path] | None = typer.Option(None, "--capture", help="Attach a private worker capture. Repeat for more."),
    tree: bool = typer.Option(False, "--tree", help="Show the continuation timeline as text."),
    socket_path: Path | None = typer.Option(None, "--socket", help="Read the lineage from a shared local host."),
) -> None:
    """Follow one stable worker across its admitted continuation batches."""
    from wairu.sessions.swarm_lineage import format_swarm_lineage, inspect_local_swarm_lineage

    try:
        if socket_path is None:
            report = inspect_local_swarm_lineage(worker, captures=capture or ())
        else:
            if capture:
                raise ValueError("Choose a local lineage to attach private captures")
            from wairu.host.client import attach_host

            async def read_lineage():
                async with attach_host(socket_path, workspace=Path.cwd()) as client:
                    return await client.read_swarm_lineage(worker)

            report = asyncio.run(read_lineage())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_lineage(report) if tree else json.dumps(report, indent=2))


@app.command("tree")
def tree(
    batch_id: str,
    text: bool = typer.Option(False, "--text", help="Show readable batch states and parent links."),
    before: int | None = typer.Option(None, "--before", min=1, help="Show wake activations before this sequence."),
) -> None:
    """Show the verified local review tree from any of its batches."""
    from wairu.sessions.swarm_tree import format_swarm_tree, inspect_local_swarm_tree

    try:
        report = inspect_local_swarm_tree(batch_id, before=before)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_tree(report) if text else json.dumps(report, indent=2))


@app.command("request-retry")
def request_selected_retry(
    batch_id: str,
    parent: str = typer.Option(..., help="Parent session ID from swarm status."),
    generation: int = typer.Option(..., min=1),
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq from swarm status."),
    member: list[int] = typer.Option(..., help="Repeat --member to select several ordinals."),
    retry_unknown: bool = False,
    request_id: str | None = typer.Option(None, help="Reuse this ID to read the same receipt."),
) -> None:
    """Queue a selected retry for the original owner without running a model."""
    try:
        receipt = request_retry(
            default_journal(), str(Path.cwd().resolve()), parent, batch_id, generation, at,
            member, retry_unknown, request_id or uuid.uuid4().hex,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("retry-status")
def retry_status(request_id: str, parent: str = typer.Option(...)) -> None:
    """Read the disposition of a retry request in this parent session."""
    try:
        receipt = read_retry(default_journal(), str(Path.cwd().resolve()), parent, request_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


def _dispatch_hold(batch: str, generation: int, *, pause: bool) -> None:
    try:
        receipt = set_dispatch_hold(default_journal(), str(Path.cwd().resolve()), batch, generation, pause=pause)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("pause")
def pause_dispatch(batch: str, generation: int = typer.Option(..., min=1, help="Generation from swarm status.")) -> None:
    """Hold new provider requests while admitted work finishes."""
    _dispatch_hold(batch, generation, pause=True)


@app.command("continue")
def continue_dispatch(batch: str, generation: int = typer.Option(..., min=1, help="Generation from swarm status.")) -> None:
    """Release a swarm's dispatch hold."""
    _dispatch_hold(batch, generation, pause=False)


@app.command("stop")
def stop(
    batch_id: str,
    member: list[int] | None = typer.Option(None, min=1, help="Member ordinal from swarm status. Repeat to select several."),
    generation: int | None = typer.Option(None, min=1, help="Require this observed generation."),
    all_members: bool = typer.Option(False, "--all", help="Stop all unfinished members in the observed generation."),
) -> None:
    """Request a stop for selected swarm members or the observed generation."""
    try:
        if bool(member) == all_members:
            raise ValueError("Choose --member N or --all.")
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if member and len(member) == 1:
            receipt = request_member_stop(journal, workspace, batch_id, member[0], generation)
        else:
            if generation is None:
                raise ValueError("Use --generation with --all or multiple --member selections.")
            receipt = request_members_stop(journal, workspace, batch_id, generation, member or None)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("stop-worker")
def stop_worker(
    worker: str,
    parent: str = typer.Option(..., help="Parent session ID from swarm address."),
    target: str = typer.Option(..., help="Batch/member position displayed by swarm address."),
    generation: int = typer.Option(..., min=1, help="Generation displayed by swarm address."),
) -> None:
    """Stop a stable worker at the exact address you inspected."""
    try:
        receipt = request_worker_stop(
            default_journal(), str(Path.cwd().resolve()), parent, WorkerAddress(worker, target, generation),
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("steer")
def steer(
    batch_id: str,
    text: str,
    member: int = typer.Option(..., min=1),
    generation: int = typer.Option(..., min=1),
    parent: str = typer.Option(..., help="Parent session ID from swarm status."),
    message_id: str | None = typer.Option(
        None, help="Reuse this ID when resubmitting the same message."
    ),
) -> None:
    """Queue an operator instruction for one worker at its next model request."""
    try:
        receipt = submit_message(
            default_journal(),
            str(Path.cwd().resolve()),
            parent,
            batch_id,
            member,
            generation,
            uuid.uuid4().hex if message_id is None else message_id,
            text,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("withdraw")
def withdraw(
    batch_id: str,
    sequence: int = typer.Argument(..., min=1),
    member: int = typer.Option(..., min=1),
    generation: int = typer.Option(..., min=1),
    parent: str = typer.Option(..., help="Parent session ID from swarm status."),
) -> None:
    """Withdraw a queued instruction by its receipt sequence and reviewed worker position."""
    try:
        receipt = withdraw_message(default_journal(), str(Path.cwd().resolve()), parent,
                                   batch_id, member, generation, sequence)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("broadcast")
def broadcast(
    batch_id: str, text: str, generation: int = typer.Option(..., min=1), parent: str = typer.Option(...),
    broadcast_id: str | None = typer.Option(None, help="Reuse this ID to recover the same broadcast."),
) -> None:
    """Send one instruction to every active member of the reviewed generation."""
    try:
        receipt = broadcast_message(default_journal(), str(Path.cwd().resolve()), parent, batch_id, generation,
                                    broadcast_id if broadcast_id is not None else uuid.uuid4().hex, text)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("broadcast-status")
def broadcast_status(batch_id: str, broadcast_id: str, parent: str = typer.Option(...)) -> None:
    """Read the delivery state of each original broadcast recipient."""
    try:
        receipt = read_broadcast(default_journal(), str(Path.cwd().resolve()), parent, batch_id, broadcast_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("address")
def worker_address(worker: str, parent: str = typer.Option(...)) -> None:
    """Find the current batch position and generation of an original worker ID."""
    try:
        address = inspect_worker_address(default_journal(), str(Path.cwd().resolve()), parent, worker)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(address, ensure_ascii=False))


@app.command("steer-worker")
def steer_worker(
    worker: str,
    text: str,
    parent: str = typer.Option(...),
    target: str = typer.Option(..., help="Observed batch/member from swarm address."),
    generation: int = typer.Option(..., min=1),
    message_id: str | None = typer.Option(None, help="Reuse this client ID to read the same receipt."),
) -> None:
    """Queue an instruction at the observed address of a stable worker."""
    try:
        receipt = submit_worker_message(
            default_journal(), str(Path.cwd().resolve()), parent, worker, target, generation,
            uuid.uuid4().hex if message_id is None else message_id, text,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("worker-message")
def worker_message(worker: str, message_id: str, parent: str = typer.Option(...)) -> None:
    """Read a stable worker's instruction and delivery history across transfers."""
    try:
        receipt = read_worker_message(
            default_journal(), str(Path.cwd().resolve()), parent, worker, message_id,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("worker-messages")
def worker_messages(
    worker: str,
    parent: str = typer.Option(...),
    before: int | None = typer.Option(None, min=1, help="List messages before this inbox sequence."),
) -> None:
    """List a stable worker's message receipts across transfers."""
    try:
        page = read_worker_messages(default_journal(), str(Path.cwd().resolve()), parent, worker, before=before)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(page, ensure_ascii=False))


@app.command("wake-worker")
def wake_worker(
    worker: str,
    text: str,
    parent: str = typer.Option(...),
    target: str = typer.Option(..., help="Settled address from swarm address."),
    generation: int = typer.Option(..., min=1, help="Wake generation from swarm address."),
    message_id: str | None = typer.Option(None, help="Reuse this ID to retrieve the original wake."),
) -> None:
    """Queue an operator instruction for a completed reviewer."""
    try:
        receipt = request_wake(
            default_journal(), str(Path.cwd().resolve()), parent, worker, target, generation,
            uuid.uuid4().hex if message_id is None else message_id, text,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("wakes")
def wakes(parent: str = typer.Option(...)) -> None:
    """List recent wake requests scoped to the workspace and parent."""
    try:
        receipts = list_wakes(default_journal(), str(Path.cwd().resolve()), parent)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipts, ensure_ascii=False))


@app.command("wake-status")
def wake_status(request: str, parent: str = typer.Option(...)) -> None:
    """Read the original wake receipt and its provider delivery attempts."""
    try:
        receipt = read_wake(default_journal(), str(Path.cwd().resolve()), parent, request)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("wake-history")
def wake_history(
    batch_id: str,
    before: int | None = typer.Option(None, min=1, max=MAX_SEQUENCE, help="Exclusive cursor from next_before."),
    tree: bool = typer.Option(False, "--tree", help="Display wake and delivery receipts as text."),
) -> None:
    """Follow wakes sent from, addressed to or activated in this batch."""
    try:
        report = read_batch_wakes(default_journal(), str(Path.cwd().resolve()), uuid.UUID(batch_id).hex, before=before)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if tree:
        typer.echo(format_batch_wakes(report))
        if cursor := report["next_before"]:
            typer.echo(f"Older requests · --before {cursor}")
    else:
        typer.echo(json.dumps(report, ensure_ascii=False))


@app.command("revoke-peers")
def revoke_peer_grant(
    batch_id: str, parent: str = typer.Option(...), generation: int = typer.Option(..., min=1)
) -> None:
    """Close peer admission for this generation. Already queued observations keep their order."""
    try:
        receipt = revoke_peers(
            default_journal(), str(Path.cwd().resolve()), parent, batch_id, generation
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


def _peer_group_command(operation, parent, *args):
    try:
        result = operation(default_journal(), str(Path.cwd().resolve()), parent, *args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result if isinstance(result, dict) else {"group_id": result}))


@app.command("peer-group-create")
def peer_group_create(parent: str = typer.Option(...)) -> None:
    """Create a scoped peer group for batches in one parent session."""
    _peer_group_command(create_peer_group, parent)


@app.command("peer-group")
def peer_group(group: str, parent: str = typer.Option(...)) -> None:
    """Inspect a peer group and its directed worker grants."""
    _peer_group_command(read_peer_group, parent, group)


@app.command("link-peers")
def link_peers(group: str, sender: str, recipient: str, parent: str = typer.Option(...)) -> None:
    """Permit one stable worker to send to another enrolled worker."""
    _peer_group_command(link_peer_workers, parent, group, sender, recipient)


@app.command("revoke-peer-group")
def revoke_group(group: str, parent: str = typer.Option(...)) -> None:
    """Revoke future cross-batch sends by members of a local peer group."""
    _peer_group_command(revoke_peer_group, parent, group)


@app.command("grant-peer-wake")
def grant_wake(
    group: str, sender: str, recipient: str,
    parent: str = typer.Option(...),
    activations: int = typer.Option(..., min=1, help="Maximum activations that can include this grant."),
    ttl_seconds: int = typer.Option(..., min=1, help="Lifetime of this directed wake grant in seconds."),
) -> None:
    """Allow a linked reviewer to wake a parked recipient on its original budget."""
    _peer_group_command(grant_peer_wake, parent, group, sender, recipient, activations, ttl_seconds)


@app.command("revoke-peer-wake")
def revoke_wake(group: str, grant: str, parent: str = typer.Option(...)) -> None:
    """Revoke a single grant and block its pending native wake requests."""
    _peer_group_command(revoke_peer_wake, parent, group, grant)


@app.command("message")
def message(
    batch_id: str,
    message_id: str | None = typer.Argument(None),
    parent: str = typer.Option(...),
    sequence: int | None = typer.Option(None, help="Read the inbox receipt number shown in the worker timeline."),
) -> None:
    """Read a peer observation or operator instruction from its parent session."""
    try:
        record = read_message(
            default_journal(), str(Path.cwd().resolve()), parent, batch_id, message_id, sequence=sequence,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(record))


@app.command("attach")
def attach(
    ctx: typer.Context,
    batch_id: str,
    socket_path: Path | None = typer.Option(None, "--socket", help="Use a shared local Wairu host."),
) -> None:
    """Open the live AVUI member graph in this terminal."""
    try:
        from wairu.tui.swarm_inspector import SwarmInspector
    except ImportError as exc:
        raise typer.BadParameter(
            "Swarm attach requires AVUI with its Python agent widgets"
        ) from exc
    try:
        if socket_path is not None:
            from wairu.host.local_socket import require_peer_credentials

            require_peer_credentials()
        batch = uuid.UUID(batch_id).hex
        interactive = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("interactive", {})
        inspector = SwarmInspector(
            default_journal() if socket_path is None else None, str(Path.cwd().resolve()),
            batch, socket_path=socket_path, peer_receipt_retries=interactive.get("peer_receipt_retries"),
        )
        asyncio.run(inspector.run())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
