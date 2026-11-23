"""Inspect the durable roster for local review batches from a second terminal."""

import json
import sqlite3
import uuid
from pathlib import Path

import typer

from wairu.cli.commands.swarm_board import app as board_app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_addresses import (
    inspect_worker_address,
    read_worker_message,
    submit_worker_message,
)
from wairu.sessions.swarm_broadcast import broadcast_message, read_broadcast
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import read_message, submit_message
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
from wairu.sessions.swarm_wake import list_wakes, read_wake, request_wake
from wairu.sessions.swarm_wake_history import MAX_SEQUENCE, format_batch_wakes, read_batch_wakes

app = typer.Typer(help="Inspect persisted review swarms in the current workspace.")
app.add_typer(board_app, name="board")


@app.command("roles")
def roles(ctx: typer.Context, role_id: str | None = typer.Argument(None)) -> None:
    """List review roles or inspect the exact system message of a selected worker."""
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_roles import worker_info

    try:
        section = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("grimoire", {})
        runtime = build_grimoire_runtime(section)
        info = worker_info(runtime, role_id)
        typer.echo(json.dumps(info, ensure_ascii=False, indent=2))
    except ValueError as exc:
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
        roster = read_swarm(journal, workspace, batch_id)
        if receipts := batch_retries(journal, workspace, batch_id):
            roster["retry_requests"] = receipts
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(roster))


@app.command("reads")
def reads(batch_id: str, member: int = typer.Option(..., "--member", min=1, max=128),
          before: int | None = typer.Option(None, "--before", min=1)) -> None:
    """List one worker's native file reads, newest first."""
    try:
        page = inspect_read_page(default_journal(), str(Path.cwd().resolve()), batch_id, member=member, before=before)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(page, indent=2))


@app.command("read")
def read(batch_id: str, read_id: str, member: int | None = typer.Option(None, "--member", min=1, max=128)) -> None:
    """Inspect verified historical display rows from a worker's native file read."""
    try:
        report = inspect_read_evidence(default_journal(), str(Path.cwd().resolve()), batch_id, read_id, member=member)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, indent=2))


@app.command("timeline")
def timeline(
    batch_id: str,
    member: int | None = typer.Option(None, min=1, help="Original member ordinal to inspect."),
    capture: list[Path] | None = typer.Option(None, "--capture", help="Attach a private worker capture. Repeat for more."),
    tree: bool = typer.Option(False, "--tree", help="Show the receipt timeline as text."),
) -> None:
    """Follow original assignments through restarts and selective retries."""
    from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_local_swarm_timeline

    try:
        report = inspect_local_swarm_timeline(batch_id, member, captures=capture or ())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_timeline(report) if tree else json.dumps(report, indent=2))


@app.command("lineage")
def lineage(
    worker: str = typer.Argument(..., help="Original stable agent ID from swarm status."),
    capture: list[Path] | None = typer.Option(None, "--capture", help="Attach a private worker capture. Repeat for more."),
    tree: bool = typer.Option(False, "--tree", help="Show the continuation timeline as text."),
) -> None:
    """Follow one stable worker across its admitted continuation batches."""
    from wairu.sessions.swarm_lineage import format_swarm_lineage, inspect_local_swarm_lineage

    try:
        report = inspect_local_swarm_lineage(worker, captures=capture or ())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_swarm_lineage(report) if tree else json.dumps(report, indent=2))


@app.command("tree")
def tree(
    batch_id: str,
    text: bool = typer.Option(False, "--text", help="Show readable batch states and parent links."),
) -> None:
    """Show the verified local review tree from any of its batches."""
    from wairu.sessions.swarm_tree import format_swarm_tree, inspect_local_swarm_tree

    try:
        report = inspect_local_swarm_tree(batch_id)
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


@app.command("stop")
def stop(
    batch_id: str,
    member: int = typer.Option(..., min=1, help="Original member ordinal from swarm status."),
    generation: int | None = typer.Option(None, min=1, help="Require this observed generation."),
) -> None:
    """Ask the current coordinator to stop one member. Siblings keep running."""
    try:
        receipt = request_member_stop(
            default_journal(), str(Path.cwd().resolve()), batch_id, member, generation
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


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
def message(batch_id: str, message_id: str, parent: str = typer.Option(...)) -> None:
    """Read a peer observation or operator instruction from its parent session."""
    try:
        record = read_message(
            default_journal(), str(Path.cwd().resolve()), parent, batch_id, message_id
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(record))


@app.command("attach")
def attach(
    batch_id: str,
    socket_path: Path | None = typer.Option(None, "--socket", help="Use a shared local Wairu host."),
) -> None:
    """Open the live AVUI member graph in this terminal."""
    import asyncio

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
        inspector = SwarmInspector(
            default_journal() if socket_path is None else None, str(Path.cwd().resolve()),
            batch, socket_path=socket_path,
        )
        asyncio.run(inspector.run())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
