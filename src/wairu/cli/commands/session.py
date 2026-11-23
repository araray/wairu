"""Inspect and move private conversation archives."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

import typer

from wairu.sessions.portable import describe_archive, export_archive, import_archive, read_archive

app = typer.Typer(help="Transfer settled conversations between local session stores.")


def _run(ctx: typer.Context, operation: Callable[..., Awaitable[dict]], *args) -> dict:
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    async def execute() -> dict:
        path = (ctx.obj or {}).get("config_path")
        client = await LLMCore.create(config_file_path=str(path) if path else None)
        try:
            return await operation(client, *args)
        finally:
            await client.close()

    try:
        return asyncio.run(execute())
    except LLMCoreError as exc:
        raise typer.BadParameter("Could not access the configured llmcore session store") from exc
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _read(path: Path) -> dict:
    try:
        return read_archive(path)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("export")
def export(ctx: typer.Context, session_id: str, output: Path) -> None:
    """Write a private archive with the selected conversation's settled history."""
    result = _run(ctx, export_archive, session_id, Path.cwd().resolve(), output)
    typer.echo(json.dumps(result))


@app.command("inspect")
def inspect(archive: Path) -> None:
    """Validate an archive and show its provenance and message counts."""
    typer.echo(json.dumps(describe_archive(_read(archive))))


@app.command("import")
def import_(ctx: typer.Context, archive: Path) -> None:
    """Import history into a new session and print its ID for wairu run --session."""
    result = _run(ctx, import_archive, _read(archive), Path.cwd().resolve())
    typer.echo(json.dumps(result))
