"""Operate jobs in an explicitly configured Docker target."""

import asyncio
import base64
import json
import shlex
from dataclasses import asdict
from pathlib import Path

import typer

managed_jobs_app = typer.Typer(help="Run and inspect jobs in the configured managed Docker target.")


def _run(ctx, action, *arguments):
    config = (ctx.obj or {}).get("early_config", {}).get("wairu", {})
    settings = config.get("managed_execution", {})
    if not isinstance(settings, dict) or settings.get("enabled") is not True:
        typer.echo("Enable [wairu.managed_execution] to use managed jobs.", err=True)
        raise typer.Exit(1)
    image = settings.get("image")
    if not isinstance(image, str) or not image:
        typer.echo("Set an explicit image in [wairu.managed_execution].", err=True)
        raise typer.Exit(1)
    try:
        from llmcore.agents.sandbox.managed import ManagedExecutionError, ManagedStartUnknown
        from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
    except ImportError as exc:
        typer.echo("Use an llmcore build with managed Docker execution.", err=True)
        raise typer.Exit(1) from exc

    async def operation():
        backend = await asyncio.to_thread(
            DockerManagedExecution.connect, image=image, scope=str(Path.cwd().resolve()),
            root=settings.get("workspace_root", "/tmp"),
            socket_path=settings.get("socket_path", "/var/run/docker.sock"),
        )
        try:
            return await action(backend, *arguments)
        finally:
            await backend.close()

    try:
        result = asyncio.run(operation())
    except ManagedStartUnknown as exc:
        typer.echo(json.dumps({"state": "unknown_start", "operation_key": arguments[0], "detail": str(exc)}))
        raise typer.Exit(1) from exc
    except (ManagedExecutionError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


async def _find(backend, key):
    from llmcore.agents.sandbox.managed import ManagedExecutionError

    status = await backend.lookup_operation(key)
    if status is None:
        raise ManagedExecutionError("No managed job found for this operation key in the configured workspace")
    return status


@managed_jobs_app.command("environment")
def environment(ctx: typer.Context):
    """Show the bound target's execution guarantees."""
    async def describe(backend):
        return asdict(backend.describe_environment())

    _run(ctx, describe)


@managed_jobs_app.command("start")
def start_job(
    ctx: typer.Context,
    key: str = typer.Argument(help="Stable operation key to reuse if a reply is lost."),
    argv: list[str] = typer.Argument(help="Executable and arguments. Place -- before the command."),
    cwd: str = typer.Option(".", "--cwd", help="Path relative to the configured container workspace root."),
    seconds: int = typer.Option(60, "--timeout", min=1, max=86400),
    output_limit: int = typer.Option(512 * 1024, "--output-limit", min=1, max=512 * 1024),
):
    """Run exact argv in an isolated managed container."""
    config = (ctx.obj or {}).get("early_config", {}).get("wairu", {})
    blocked = config.get("plugins", {}).get("shell", {}).get("blocked_commands", ("rm -rf /", ":(){ :|:& };:"))
    if any(rule in shlex.join(argv) for rule in blocked):
        typer.echo("Command matches a blocked shell pattern.", err=True)
        raise typer.Exit(1)

    async def start(backend, operation_key):
        from llmcore.agents.sandbox.managed import ProcessRequest

        request = ProcessRequest(
            operation_key, backend.describe_environment().revision, tuple(argv), cwd, seconds, output_limit,
        )
        return {"handle": asdict(await backend.start_process(request))}

    _run(ctx, start, key)


@managed_jobs_app.command("show")
def show_job(ctx: typer.Context, key: str):
    """Look up the original job in the configured workspace."""
    async def show(backend, operation_key):
        return asdict(await _find(backend, operation_key))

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
        status = await _find(backend, operation_key)
        page = asdict(await backend.read_output(status.handle, stream, offset, limit))
        data = page.pop("data")
        if raw:
            return {**page, "base64": base64.b64encode(data).decode("ascii")}
        return {**page, "text": data.decode("utf-8", errors="replace")}

    _run(ctx, read, key)


@managed_jobs_app.command("wait")
def wait_job(ctx: typer.Context, key: str, seconds: float = typer.Option(10.0, "--wait", min=0, max=10)):
    """Wait briefly while leaving an unfinished job running."""
    async def wait(backend, operation_key):
        status = await _find(backend, operation_key)
        return asdict(await backend.wait_process(status.handle, seconds))

    _run(ctx, wait, key)


@managed_jobs_app.command("stop")
def stop_job(ctx: typer.Context, key: str):
    """Request cancellation of the original job generation."""
    async def stop(backend, operation_key):
        status = await _find(backend, operation_key)
        return {"handle": asdict(status.handle), "cancellation": await backend.cancel_process(status.handle)}

    _run(ctx, stop, key)


@managed_jobs_app.command("remove")
def remove_job(ctx: typer.Context, key: str):
    """Remove an unstarted or stopped job and its retained container files."""
    async def remove(backend, operation_key):
        status = await _find(backend, operation_key)
        await backend.remove_process(status.handle)
        return {"handle": asdict(status.handle), "removed": True}

    _run(ctx, remove, key)
