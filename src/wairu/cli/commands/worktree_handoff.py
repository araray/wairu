"""Operator enrollment and execution of durable worktree handoffs."""

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Annotated

import typer

from wairu.sessions.journal import CoordinatorBusy, default_journal
from wairu.sessions.worktree_handoffs import WorktreeHandoffs, scheduled_time
from wairu.sessions.worktrees import Worktrees

app = typer.Typer(help="Queue pinned verification and review of exact worktree commits.")


def _queue() -> WorktreeHandoffs:
    return WorktreeHandoffs(Worktrees(default_journal(), Path.cwd()))


def _result(operation, *args):
    try:
        result = getattr(_queue(), operation)(*args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


async def _review(job, receipts, config: Path | None):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.council import consult_options
    from wairu.cli.main import _load_toml_config

    current = await asyncio.to_thread(_load_toml_config, config)
    try:
        return await consult_options(
            question_file=None, question=None, seat=[], option=[], seat_seconds=120,
            rounds=None, record=True, facilitator=None, budget=None, swarm=None, member=[],
            config=config, grimoire=current.get("wairu", {}).get("grimoire", {}),
            worktree=job["assignment"], worktree_base=job["base"], worktree_head=job["head"],
            verification=receipts,
        )
    except LLMCoreError as exc:
        raise ValueError("Unable to continue the enrolled reviewer") from exc


@app.command()
def enqueue(
    assignment: str,
    base: Annotated[str, typer.Option(help="Exact target base commit.")],
    head: Annotated[str, typer.Option(help="Exact committed candidate.")],
    at: Annotated[str | None, typer.Option(help="One due instant, such as 2027-01-15T19:00:00Z.")] = None,
) -> None:
    """Enqueue the candidate's pinned verifier and council. Ready immediately if no time is given."""
    try:
        due = scheduled_time(at) if at is not None else None
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--at") from exc
    _result("enqueue", assignment, base, head, due)


@app.command()
def show(handoff: str) -> None:
    """Read a handoff and its verifier and council receipts."""
    _result("show", handoff)


@app.command("list")
def list_handoffs(limit: Annotated[int, typer.Option(min=1, max=500)] = 50) -> None:
    """List scheduled and settled handoffs in this Git repository."""
    _result("list", limit)


@app.command()
def cancel(handoff: str) -> None:
    """Cancel a handoff while no worker owns it."""
    _result("control", handoff, "cancel")


@app.command()
def retry(handoff: str) -> None:
    """Requeue a blocked council using its original evidence and retry policy."""
    _result("control", handoff, "retry")


@app.command()
def run(ctx: typer.Context, handoff: str) -> None:
    """Run a specific due handoff or reopen its settled state."""
    config = (ctx.obj or {}).get("config_path")

    async def review(job, receipts):
        return await _review(job, receipts, config)

    try:
        result = asyncio.run(_queue().run(handoff, review))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))
    if result["state"] != "reviewed":
        raise typer.Exit(1)


@app.command()
def worker(
    ctx: typer.Context,
    once: Annotated[bool, typer.Option(help="Process one batch of up to 20 due handoffs, then exit.")] = False,
    poll_seconds: Annotated[int, typer.Option(min=1, max=300, help="Seconds between polling cycles.")] = 5,
) -> None:
    """Process due handoffs for this Git repository under the local operator."""
    config = (ctx.obj or {}).get("config_path")

    async def review(job, receipts):
        return await _review(job, receipts, config)

    async def serve():
        queue = _queue()
        while True:
            now = int(time.time())
            for job in await asyncio.to_thread(queue.due, now):
                try:
                    result = await queue.run(job, review, now=now)
                except CoordinatorBusy:
                    continue
                typer.echo(json.dumps(result))
            if once:
                return
            await asyncio.sleep(poll_seconds)

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
