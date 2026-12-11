"""Operate jobs in an explicitly configured Docker target."""

import asyncio
import base64
import json
from dataclasses import asdict
from pathlib import Path

import typer

from wairu.plugins.registry import workspace_plugin_config
from wairu.sessions.managed_jobs import (
    ManagedJobError,
    ManagedJobScope,
    find_managed_job,
    list_managed_artifacts,
    publish_managed_artifact,
    read_managed_artifact,
)
from wairu.sessions.managed_source import read_source

managed_jobs_app = typer.Typer(help="Run and inspect jobs in the configured managed Docker target.")


@managed_jobs_app.callback()
def managed_scope(
    ctx: typer.Context,
    session: str | None = typer.Option(None, "--session", help="Access managed jobs owned by this conversation."),
):
    ctx.obj = {**(ctx.obj or {}), "managed_owner": session}


def _run(ctx, action, *arguments, use_scope=False):
    config = (ctx.obj or {}).get("early_config", {}).get("wairu", {})
    settings = workspace_plugin_config(
        config.get("plugins"), managed_execution=config.get("managed_execution"),
    ).get("managed_jobs")
    if settings is None:
        typer.echo("Enable [wairu.managed_execution] to use managed jobs.", err=True)
        raise typer.Exit(1)
    try:
        from llmcore.agents.sandbox.managed import ManagedStartUnknown
    except ImportError as exc:
        typer.echo("Use an llmcore build with managed Docker execution.", err=True)
        raise typer.Exit(1) from exc

    async def operation():
        scope = ManagedJobScope(settings, str(Path.cwd().resolve()), ctx.obj["managed_owner"])
        if use_scope:
            return await action(scope, *arguments)
        async with scope.backend() as backend:
            return await action(backend, *arguments)

    try:
        result = asyncio.run(operation())
    except ManagedStartUnknown as exc:
        typer.echo(json.dumps({"state": "unknown_start", "operation_key": arguments[0], "detail": str(exc)}))
        raise typer.Exit(1) from exc
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@managed_jobs_app.command("environment")
def environment(ctx: typer.Context):
    """Show the bound target's execution guarantees."""
    async def describe(backend):
        return asdict(backend.describe_environment())

    _run(ctx, describe)


@managed_jobs_app.command("list")
def list_jobs(
    ctx: typer.Context, limit: int = typer.Option(16, "--limit", min=1, max=32),
    before: tuple[str, str] | None = typer.Option(None, "--before", help="Operation key and generation from next_before."),
):
    """Find the most recent jobs in the configured workspace and conversation."""
    async def browse(backend):
        if not callable(list_operations := getattr(backend, "list_operations", None)):
            raise ManagedJobError("The llmcore Docker backend lacks managed job discovery.")
        cursor = (await find_managed_job(backend, *before)).handle if before else None
        return asdict(await list_operations(limit, before=cursor))

    _run(ctx, browse)


@managed_jobs_app.command("start")
def start_job(
    ctx: typer.Context,
    key: str = typer.Argument(help="Stable operation key to reuse if a reply is lost."),
    argv: list[str] = typer.Argument(help="Executable and arguments. Place -- before the command."),
    cwd: str = typer.Option(".", "--cwd", help="Path relative to the configured container workspace root."),
    seconds: int = typer.Option(60, "--timeout", min=1, max=86400),
    output_limit: int = typer.Option(512 * 1024, "--output-limit", min=1, max=512 * 1024),
    git_ref: str = typer.Option("", "--git-ref", help="Stage the committed workspace at this Git ref."),
    artifacts: list[str] = typer.Option(None, "--artifact", help="Retain a path relative to $LLMCORE_ARTIFACT_DIR. Repeat to retain more."),
):
    """Run exact argv in an isolated managed container."""
    async def start(scope, operation_key):
        return await scope.start(operation_key, {
            "argv": argv, "cwd": cwd, "timeout_seconds": seconds, "output_limit": output_limit, "git_ref": git_ref,
            "artifacts": artifacts,
        })

    _run(ctx, start, key, use_scope=True)


@managed_jobs_app.command("source")
def source(
    ctx: typer.Context, git_ref: str, path: str, offset: int = typer.Option(0, "--offset", min=0),
    limit: int = typer.Option(4096, "--limit", min=1, max=32768),
    raw: bool = typer.Option(False, "--base64"),
):
    """Read exact committed source before using it in a managed job."""
    async def read(scope):
        return await read_source(
            scope.workspace, git_ref, path, offset, limit, "base64" if raw else "text",
            allowed_dirs=scope.settings.get("files_allowed_dirs", ()),
        )

    _run(ctx, read, use_scope=True)


@managed_jobs_app.command("show")
def show_job(ctx: typer.Context, key: str):
    """Look up the original job in the configured workspace."""
    async def show(backend, operation_key):
        return asdict(await find_managed_job(backend, operation_key))

    _run(ctx, show, key)


@managed_jobs_app.command("read")
def read_job(
    ctx: typer.Context, key: str,
    stream: str = typer.Option("stdout", "--stream"),
    offset: int = typer.Option(0, "--offset", min=0),
    limit: int = typer.Option(4096, "--limit", min=1, max=32768),
    raw: bool = typer.Option(False, "--base64", help="Return the exact bytes."),
):
    """Read a bounded page from a managed job."""
    async def read(backend, operation_key):
        status = await find_managed_job(backend, operation_key)
        page = asdict(await backend.read_output(status.handle, stream, offset, limit))
        data = page.pop("data")
        if raw:
            return {**page, "base64": base64.b64encode(data).decode("ascii")}
        return {**page, "text": data.decode("utf-8", errors="replace")}

    _run(ctx, read, key)


@managed_jobs_app.command("artifacts")
def artifacts(ctx: typer.Context, key: str, generation: str = typer.Option(..., "--generation")):
    """Inspect the declared artifacts of one settled job generation."""
    _run(ctx, list_managed_artifacts, key, generation)


@managed_jobs_app.command("export")
def export_artifact(
    ctx: typer.Context, key: str, path: str, destination: Path,
    generation: str = typer.Option(..., "--generation"),
    sha256: str | None = typer.Option(None, "--sha256", help="Require this digest from a previous artifact listing."),
):
    """Write one verified artifact to a new private local file."""
    async def export(backend, operation_key):
        handle, content = await read_managed_artifact(backend, operation_key, generation, path)
        await publish_managed_artifact(content, destination, sha256)
        return {"handle": asdict(handle), "artifact": asdict(content.receipt), "destination": str(destination)}

    _run(ctx, export, key)


@managed_jobs_app.command("wait")
def wait_job(ctx: typer.Context, key: str, seconds: float = typer.Option(10.0, "--wait", min=0, max=10)):
    """Wait briefly while leaving an unfinished job running."""
    async def wait(backend, operation_key):
        status = await find_managed_job(backend, operation_key)
        return asdict(await backend.wait_process(status.handle, seconds))

    _run(ctx, wait, key)


@managed_jobs_app.command("stop")
def stop_job(ctx: typer.Context, key: str):
    """Request cancellation of the original job generation."""
    async def stop(backend, operation_key):
        status = await find_managed_job(backend, operation_key)
        return {"handle": asdict(status.handle), "cancellation": await backend.cancel_process(status.handle)}

    _run(ctx, stop, key)


@managed_jobs_app.command("remove")
def remove_job(ctx: typer.Context, key: str):
    """Remove an unstarted or stopped job and its retained container files."""
    async def remove(backend, operation_key):
        status = await find_managed_job(backend, operation_key)
        await backend.remove_process(status.handle)
        return {"handle": asdict(status.handle), "removed": True}

    _run(ctx, remove, key)
