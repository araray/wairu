"""Operator controls for a local swarm's shared task board."""

import json
import sqlite3
from pathlib import Path

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_task_proposals import decide_proposal, list_proposals, read_proposal
from wairu.sessions.swarm_tasks import (
    add_task,
    assign_task,
    create_board,
    read_board,
    read_board_history,
    revoke_board,
    task_evidence,
    update_task,
)

app = typer.Typer(help="Create, inspect and review tasks shared by guarded swarm workers.", no_args_is_help=True)


def _command(operation, parent, *args, **kwargs):
    try:
        result = operation(default_journal(), str(Path.cwd().resolve()), parent, *args, **kwargs)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command()
def create(parent: str = typer.Option(..., help="Owning recorded conversation ID.")) -> None:
    """Create a board that the owning conversation can enroll in a swarm."""
    _command(create_board, parent)


@app.command()
def show(board: str, parent: str = typer.Option(...)) -> None:
    """List tasks, dependency readiness and exact worker claim receipts."""
    _command(read_board, parent, board)


@app.command()
def attach(
    board: str,
    parent: str = typer.Option(...),
    socket_path: Path | None = typer.Option(None, "--socket", help="Use a shared local Wairu host."),
) -> None:
    """Open the AVUI dependency graph, task history and review controls."""
    import asyncio

    from wairu.host.swarm_board_access import LocalBoardAccess, SocketBoardAccess

    try:
        from wairu.tui.swarm_board import inspect_board
    except ImportError as exc:
        raise typer.BadParameter("Task board attach requires AVUI with its Python agent widgets") from exc
    try:
        workspace = str(Path.cwd().resolve())
        access = (LocalBoardAccess(default_journal(), workspace, parent, board) if socket_path is None
                  else SocketBoardAccess(socket_path, workspace, parent, board))
        asyncio.run(inspect_board(access))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def history(
    board: str,
    parent: str = typer.Option(...),
    after: int = typer.Option(0, min=0),
    limit: int = typer.Option(50, min=1, max=128),
) -> None:
    """Read claim, submission and operator decision receipts in journal order."""
    _command(read_board_history, parent, board, after=after, limit=limit)


@app.command()
def add(
    board: str,
    task_id: str,
    subject: str,
    description: str = typer.Option(...),
    parent: str = typer.Option(...),
    depends: list[str] = typer.Option(None, "--depends", help="An existing task ID. Repeat for multiple dependencies."),
) -> None:
    """Publish a task on the board."""
    _command(add_task, parent, board, task_id, subject, description, depends or [])


@app.command()
def evidence(board: str, task_id: str, revision: int, parent: str = typer.Option(...)) -> None:
    """Inspect the exact worktree verification for a submitted revision."""
    _command(task_evidence, parent, board, task_id, revision)


@app.command()
def update(
    board: str,
    task_id: str,
    revision: int,
    action: str = typer.Argument(..., help="accept, return, release, cancel or dependencies"),
    parent: str = typer.Option(...),
    reason: str | None = typer.Option(None),
    depends: list[str] = typer.Option(None, "--depends"),
    evidence_sha256: str | None = typer.Option(None, "--evidence", help="Accept only this inspected verification digest."),
) -> None:
    """Review an exact submission or change a pending task's dependencies."""
    _command(update_task, parent, board, task_id, revision, action, reason=reason, depends=depends or [],
             evidence_sha256=evidence_sha256)


@app.command()
def assign(
    board: str,
    task_id: str,
    revision: int,
    worker_id: str | None = typer.Option(None, "--worker", help="Offer to this stable worker ID."),
    withdraw: bool = typer.Option(False, "--withdraw", help="Return the offered task to the open queue."),
    parent: str = typer.Option(...),
) -> None:
    """Offer a ready task to one enrolled worker or withdraw an offer."""
    if withdraw == (worker_id is not None):
        raise typer.BadParameter("Use either --worker WORKER_ID or --withdraw")
    _command(assign_task, parent, board, task_id, revision, worker_id)


@app.command()
def revoke(board: str, parent: str = typer.Option(...)) -> None:
    """Freeze a board and retain its claims and submissions for inspection."""
    _command(revoke_board, parent, board)


@app.command()
def proposals(board: str, parent: str = typer.Option(...), limit: int = typer.Option(40, min=1, max=100)) -> None:
    """List recorded coordinator proposals and their current eligibility."""
    _command(list_proposals, parent, board, limit=limit)


@app.command()
def proposal(board: str, proposal_id: str, parent: str = typer.Option(...)) -> None:
    """Inspect the exact proposed graph, captured criteria and digest."""
    _command(read_proposal, parent, board, proposal_id)


@app.command("decide-proposal")
def review_proposal(
    board: str,
    proposal_id: str,
    digest: str,
    action: str = typer.Argument(..., help="accept or reject"),
    parent: str = typer.Option(...),
    reason: str = typer.Option(...),
) -> None:
    """Publish the entire reviewed graph or record its rejection."""
    _command(decide_proposal, parent, board, proposal_id, digest, action, reason)
