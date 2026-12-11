"""Operator commands for managed Git worktree assignments."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.cli.commands.worktree_handoff import app as handoff_app
from wairu.sessions.journal import default_journal
from wairu.sessions.worktree_verifiers import read_profile
from wairu.sessions.worktrees import Worktrees

app = typer.Typer(help="Manage Git worktree assignments and prepare reviewed changes.")
app.add_typer(handoff_app, name="handoff")


def _run(command: str, *args, **kwargs):
    try:
        worktrees = Worktrees(default_journal(), Path.cwd())
        result = getattr(worktrees, command)(*args, **kwargs)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))
    return result


@app.command()
def create(
    ctx: typer.Context,
    path: Path,
    target: Annotated[str, typer.Option(help="Local target branch to pin.")],
    owns: Annotated[list[str] | None, typer.Option(help="Owned repository-relative path.")] = None,
    require_verification: Annotated[bool, typer.Option(help="Require a passing verifier receipt for approval.")] = False,
    verifier_profile: Annotated[
        Path | None, typer.Option(help="Pin verifier checks and optional writer defaults from this TOML file."),
    ] = None,
    reviewer_preset: Annotated[str | None, typer.Option(help="Pin a configured council preset to required review.")] = None,
    review_budget: Annotated[str | None, typer.Option(help="Bind the review to this workspace spending budget.")] = None,
    review_diff_bytes: Annotated[int | None, typer.Option(min=1, help="Maximum complete Git diff bytes for council review.")] = None,
    review_packet_bytes: Annotated[int | None, typer.Option(min=1, help="Maximum serialized council evidence bytes.")] = None,
    review_context_lines: Annotated[int | None, typer.Option(help="Preferred Git context lines around council changes.")] = None,
) -> None:
    """Reserve and check out a private branch in an unused directory."""
    from wairu.config.resolver import resolve_config
    from wairu.sessions.worktree_advice import (
        DEFAULT_REVIEW_CONTEXT_LINES,
        worktree_review_context_lines,
        worktree_review_limits,
        worktree_review_pin_wait,
    )

    try:
        profile = read_profile(verifier_profile) if verifier_profile is not None else None
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--verifier-profile") from exc
    config = resolve_config((ctx.obj or {}).get("config_path"))
    found, settings = config.lookup(("wairu", "worktree_review"))
    limits = None
    pin_wait = None
    try:
        configured_context = DEFAULT_REVIEW_CONTEXT_LINES
        if found and isinstance(settings, dict):
            settings = dict(settings)
            if "pin_wait_seconds" in settings:
                pin_wait = worktree_review_pin_wait(settings.pop("pin_wait_seconds"))
            configured_context = settings.pop("context_lines", DEFAULT_REVIEW_CONTEXT_LINES)
            found = bool(settings)
        context_lines = worktree_review_context_lines(
            configured_context if review_context_lines is None else review_context_lines,
        )
        if found or review_diff_bytes is not None or review_packet_bytes is not None:
            limits = worktree_review_limits(settings if found else None)
            if review_diff_bytes is not None:
                limits["max_diff_bytes"] = review_diff_bytes
            if review_packet_bytes is not None:
                limits["max_packet_bytes"] = review_packet_bytes
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if bool(reviewer_preset) != bool(review_budget) or (reviewer_preset and profile is None):
        raise typer.BadParameter("Pinned review requires --reviewer-preset, --review-budget and --verifier-profile")
    policy = None
    if reviewer_preset:
        from wairu.cli.commands.council import pin_worktree_review

        try:
            policy = asyncio.run(pin_worktree_review(reviewer_preset, review_budget, ctx.obj or {}))
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise typer.BadParameter(str(exc), param_hint="--reviewer-preset") from exc
    _run("create", path, target, owns or [], require_verification, profile, policy,
         review_limits=limits, review_pin_wait_seconds=pin_wait, review_context_lines=context_lines)


@app.command()
def show(assignment: str) -> None:
    """Show one assignment, its immutable base and its current checkout state."""
    _run("show", assignment)


@app.command("list")
def list_worktrees(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List worktree assignments in this repository."""
    _run("list", limit)


@app.command()
def retry(assignment: str) -> None:
    """Finish provisioning a reserved assignment when its original path is still safe."""
    _run("retry", assignment)


@app.command()
def retire(
    assignment: str,
    at: Annotated[int, typer.Option(min=1, help="Observed through_seq from worktree show.")],
    head: Annotated[str, typer.Option(help="Exact Git object ID to retain.")],
) -> None:
    """Release the exact clean checkout and keep its commit and journal."""
    _run("retire", assignment, at, head)


@app.command()
def cancel_retirement(
    assignment: str,
    at: Annotated[int, typer.Option(min=1, help="Observed retirement request_seq from worktree show.")],
) -> None:
    """Release a pending retirement while the original checkout still exists."""
    _run("cancel_retirement", assignment, at)


@app.command()
def verify(
    assignment: str,
    argv: Annotated[list[str], typer.Argument(help="Exact command and arguments after --.")],
    base: Annotated[str, typer.Option(help="Current target commit.")],
    head: Annotated[str, typer.Option(help="Exact assignment commit to verify.")],
    timeout: Annotated[int, typer.Option(min=1, max=3600, help="Command timeout in seconds.")] = 120,
    run: Annotated[str | None, typer.Option("--run-id", help="Reuse this run ID to reopen its receipt.")] = None,
) -> None:
    """Run a verifier in a temporary checkout and record the outcome."""
    result = _run("verify", assignment, base, head, argv, timeout, run)
    if result["state"] != "passed":
        raise typer.Exit(1)


@app.command()
def verify_profile(
    assignment: str,
    base: Annotated[str, typer.Option(help="Current target commit.")],
    head: Annotated[str, typer.Option(help="Exact assignment commit to verify.")],
    round_id: Annotated[str | None, typer.Option(help="Use a fresh ID to authorize another round.")] = None,
) -> None:
    """Run the pinned checks, or reopen their receipts for this revision pair."""
    result = _run("verify_profile", assignment, base, head, round_id)
    if result["state"] != "passed":
        raise typer.Exit(1)


@app.command()
def verification(assignment: str, run: str) -> None:
    """Inspect the retained result and bounded output of a verifier run."""
    _run("verification", assignment, run)


@app.command()
def review(
    assignment: str,
    base: Annotated[str, typer.Option(help="Exact target commit reviewed.")],
    head: Annotated[str, typer.Option(help="Exact assignment commit reviewed.")],
    reviewer: Annotated[str, typer.Option(help="Reviewer identity to record.")],
    decision: Annotated[str, typer.Option(help="Use approve or changes-requested.")],
    check: Annotated[list[str] | None, typer.Option(help="Reported test result or evidence.")] = None,
    verification: Annotated[
        list[int] | None, typer.Option(help="Verifier receipt sequence. Approval requires a passing result."),
    ] = None,
    council: Annotated[str | None, typer.Option(help="Cite a closed worktree council.")] = None,
    council_seat: Annotated[str | None, typer.Option(help="Cite this named voter's advice from the council.")] = None,
) -> None:
    """Record a verdict against the exact diff, with optional test evidence."""
    _run("review", assignment, base, head, reviewer, decision, check or [], tuple(verification or ()),
         council, council_seat)


@app.command()
def prepare(
    assignment: str,
    review_seq: Annotated[int, typer.Option("--review", min=1, help="Sequence of an approval.")],
) -> None:
    """Publish a verified fast-forward branch for the operator to integrate."""
    _run("prepare", assignment, review_seq)


@app.command()
def land(
    assignment: str,
    review: Annotated[int, typer.Argument(min=1, help="Sequence of the latest approved review.")],
    apply_digest: Annotated[str | None, typer.Option("--apply", help="Apply the exact integration preview.")] = None,
    abort_digest: Annotated[str | None, typer.Option("--abort", help="Abort an interrupted integration.")] = None,
) -> None:
    """Preview, apply or abort a fast-forward from an approved worktree review."""
    _run("land", assignment, review, *_confirmation(apply_digest, abort_digest))


@app.command()
def rebase(
    assignment: str,
    apply_digest: Annotated[str | None, typer.Option("--apply", help="Apply the exact rebase preview.")] = None,
    abort_digest: Annotated[str | None, typer.Option("--abort", help="Abort an interrupted rebase.")] = None,
) -> None:
    """Preview or replay committed changes onto the assignment's current target."""
    result = _run("rebase", assignment, *_confirmation(apply_digest, abort_digest))
    if result["state"] == "conflict":
        raise typer.Exit(1)


def _confirmation(apply_digest, abort_digest):
    if apply_digest is not None and abort_digest is not None:
        raise typer.BadParameter("Choose --apply or --abort")
    return (abort_digest, True) if abort_digest is not None else (apply_digest, False)
