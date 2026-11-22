"""Shared arguments for retained artifacts exposed by the companion host."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.host.artifact_access import ArtifactAccess

ArtifactSocket = Annotated[Path | None, typer.Option("--socket", help="Read from this shared workspace host.")]
ArtifactTui = Annotated[bool, typer.Option("--tui", help="Browse the verified artifacts in AVUI.")]
ArtifactAfter = Annotated[int | None, typer.Option(min=0, help="Start at this catalog offset.")]
ArtifactThrough = Annotated[int | None, typer.Option(min=1, help="Retain this journal prefix across pages.")]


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


def socket_artifact_output(kind, stream, artifact_id, socket_path, offset, limit):
    access = ArtifactAccess(str(Path.cwd().resolve()), kind, stream, socket_path=socket_path)
    reply, _ = asyncio.run(access.open(artifact_id, offset=offset, limit=limit))
    return {
        **{key: value for key, value in reply["artifact"].items() if key != "sequence"},
        **{key: reply[key] for key in ("start", "end", "base64")},
    }
