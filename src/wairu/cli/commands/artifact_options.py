"""CLI access to retained artifacts exposed by the companion host."""

import asyncio
import json
import sqlite3
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from wairu.host.artifact_access import ArtifactAccess
from wairu.sessions.tool_artifacts import RANGE_LIMIT

artifact_app = typer.Typer(help="Find, inspect, and export verified workspace artifacts.", no_args_is_help=True)


class ArtifactKind(str, Enum):
    media = "media"
    research = "research"
    turn = "turn"
    workflow = "workflow"

ArtifactSocket = Annotated[Path | None, typer.Option("--socket", help="Read from this shared workspace host.")]
ArtifactTui = Annotated[bool, typer.Option("--tui", help="Browse the verified artifacts in AVUI.")]
ArtifactAfter = Annotated[int | None, typer.Option(min=0, help="Start at this catalog offset.")]
ArtifactThrough = Annotated[int | None, typer.Option(min=1, help="Retain this journal prefix across pages.")]
ArtifactExpected = Annotated[str | None, typer.Option(help="SHA-256 from the reviewed catalog row.")]


def show_artifact_catalog(kind, stream, socket_path, tui, after, through):
    try:
        access = ArtifactAccess(str(Path.cwd().resolve()), kind, stream, socket_path=socket_path)
        if tui:
            from wairu.tui.artifact_browser import browse_artifacts

            asyncio.run(browse_artifacts(access, after=after or 0, through=through))
        else:
            report = asyncio.run(access.catalog(after=after or 0, through=through))
            typer.echo(json.dumps(report, ensure_ascii=False))
    except ImportError as exc:
        raise typer.BadParameter("Artifact browsing requires AVUI with its Python widgets") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@artifact_app.command("list")
def list_artifacts(
    kind: ArtifactKind, stream: str, socket_path: ArtifactSocket = None, tui: ArtifactTui = False,
    after: ArtifactAfter = None, through: ArtifactThrough = None,
) -> None:
    """List the settled artifacts in a media or research run, recorded turn or workflow."""
    show_artifact_catalog(kind.value, stream, socket_path, tui, after, through)


@artifact_app.command("recent")
def recent_artifacts(kind: str, limit: Annotated[int, typer.Option(min=1, max=100)] = 20) -> None:
    """Find recent media or research catalogs in the current workspace."""
    from wairu.sessions.journal import default_journal
    from wairu.sessions.produced_artifacts import recent_artifact_batches

    try:
        catalogs = recent_artifact_batches(default_journal(), str(Path.cwd().resolve()), kind, limit)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({"kind": kind, "catalogs": catalogs}, ensure_ascii=False))


@artifact_app.command("open")
def open_artifact(
    kind: ArtifactKind, stream: str, artifact: str, socket_path: ArtifactSocket = None,
    offset: Annotated[int, typer.Option(min=0, help="Zero-based byte offset.")] = 0,
    limit: Annotated[int, typer.Option(min=1, max=RANGE_LIMIT, help="Maximum bytes in this page.")] = 4096,
    expected: ArtifactExpected = None,
) -> None:
    """Read a verified byte range as base64 in a JSON response."""
    try:
        access = ArtifactAccess(str(Path.cwd().resolve()), kind.value, stream, socket_path=socket_path)
        response, _ = asyncio.run(access.open(artifact, offset=offset, limit=limit, expected=expected))
        typer.echo(json.dumps(response, ensure_ascii=False))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@artifact_app.command("export")
def export_artifact(
    kind: ArtifactKind, stream: str, artifact: str,
    output: Annotated[Path, typer.Option("--output", help="New file for the verified retained bytes.")],
    socket_path: ArtifactSocket = None, expected: ArtifactExpected = None,
) -> None:
    """Recover a complete retained artifact to a new private file."""
    try:
        access = ArtifactAccess(str(Path.cwd().resolve()), kind.value, stream, socket_path=socket_path)
        record = asyncio.run(access.export(artifact, output, expected=expected))
        typer.echo(json.dumps({"artifact": record, "output": str(output)}, ensure_ascii=False))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def socket_artifact_output(kind, stream, artifact_id, socket_path, offset, limit):
    access = ArtifactAccess(str(Path.cwd().resolve()), kind, stream, socket_path=socket_path)
    reply, _ = asyncio.run(access.open(artifact_id, offset=offset, limit=limit))
    return {
        **{key: value for key, value in reply["artifact"].items() if key != "sequence"},
        **{key: reply[key] for key in ("start", "end", "base64")},
    }
