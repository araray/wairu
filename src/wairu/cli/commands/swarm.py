"""Inspect the durable roster for local review batches from a second terminal."""

import json
import sqlite3
import uuid
from pathlib import Path

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import read_message, submit_message
from wairu.sessions.swarm_peers import revoke_peers
from wairu.sessions.swarm_receipts import read_swarm

app = typer.Typer(help="Inspect persisted review swarms in the current workspace.")


@app.command("roles")
def roles(ctx: typer.Context, role_id: str | None = typer.Argument(None)) -> None:
    """List review roles or inspect the exact system message of a selected worker."""
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_roles import bind_worker, role_packet, worker_catalog
    from wairu.subagents import subagent_system_prompt

    try:
        section = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("grimoire", {})
        runtime = build_grimoire_runtime(section)
        info = (role_packet(bind_worker(runtime, role_id), subagent_system_prompt())
                if role_id else worker_catalog(runtime))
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
        roster = read_swarm(default_journal(), str(Path.cwd().resolve()), batch_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(roster))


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
def attach(batch_id: str) -> None:
    """Open the live AVUI member graph in this terminal."""
    import asyncio

    try:
        from wairu.tui.swarm_inspector import SwarmInspector
    except ImportError as exc:
        raise typer.BadParameter(
            "Swarm attach requires AVUI with its Python agent widgets"
        ) from exc
    try:
        inspector = SwarmInspector(default_journal(), str(Path.cwd().resolve()), batch_id)
        asyncio.run(inspector.run())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
