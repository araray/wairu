"""Inspect or control local background commands from any terminal in the workspace."""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import typer

from wairu.cli.commands.managed_jobs import managed_jobs_app
from wairu.sessions.journal import default_journal
from wairu.sessions.process_jobs import (
    COMPLETION_LIMIT,
    MAX_JOB_WAIT_SECONDS,
    PAGE_BYTES,
    START_GRACE,
    JobError,
    ProcessJobs,
    wait_for_job_output,
    wait_for_jobs,
)

jobs_app = typer.Typer(help="Run and inspect persistent local commands.")
jobs_app.add_typer(managed_jobs_app, name="managed")


def _store(session=None, *, startup_timeout_seconds=START_GRACE):
    return ProcessJobs(default_journal(), Path.cwd(), session, startup_timeout_seconds=startup_timeout_seconds)


def _invoke(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (JobError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


def _print(operation, *args, **kwargs):
    typer.echo(json.dumps(_invoke(operation, *args, **kwargs), ensure_ascii=False))


@jobs_app.command("start")
def start_job(
    ctx: typer.Context,
    argv: list[str] = typer.Argument(help="Executable and arguments. Use -- before the command."),
    cwd: str = typer.Option(".", "--cwd", help="Working directory inside this workspace."),
    label: str = typer.Option("", "--label", help="Short description."),
    seconds: int = typer.Option(1800, "--timeout", min=1, max=86400),
    session: str = typer.Option("local", "--session", help="Make the job visible to this Wairu conversation."),
    pty: bool = typer.Option(False, "--pty", help="Use an interactive terminal with merged output."),
):
    """Run a command in the background and return its job ID."""
    config = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("plugins", {})
    blocked = config.get("shell", {}).get("blocked_commands", ("rm -rf /", ":(){ :|:& };:"))
    startup = config.get("jobs", {}).get("startup_timeout_seconds", START_GRACE)
    _print(_store(session, startup_timeout_seconds=startup).start,
           argv, cwd=cwd, label=label, timeout_seconds=seconds, blocked=blocked, terminal=pty)


def _require_terminal_support():
    if os.name != "posix":
        raise JobError("Interactive local jobs require a POSIX terminal")


@jobs_app.command("send")
def send_job(job_id: str, session: str | None = typer.Option(None, "--session")):
    """Send terminal input from stdin."""
    def send():
        _require_terminal_support()
        from wairu.sessions.job_terminal import MAX_INPUT, send_input, terminal_job

        jobs = _store(session)
        terminal_job(jobs, job_id)
        data = sys.stdin.buffer.read(MAX_INPUT + 1)
        send_input(jobs, job_id, data)
        return {"job_id": job_id, "sent_bytes": len(data)}

    _print(send)


@jobs_app.command("resize")
def resize_job(
    job_id: str,
    rows: int = typer.Argument(min=1, max=65535),
    columns: int = typer.Argument(min=1, max=65535),
    session: str | None = typer.Option(None, "--session"),
):
    """Set the size of a running job's terminal."""
    def resize():
        _require_terminal_support()
        from wairu.sessions.job_terminal import resize_terminal

        resize_terminal(_store(session), job_id, rows, columns)
        return {"job_id": job_id, "rows": rows, "columns": columns}

    _print(resize)


@jobs_app.command("attach")
def attach_job(
    job_id: str,
    offset: int = typer.Option(0, "--offset", min=0, help="Start replay at this output byte cursor."),
    session: str | None = typer.Option(None, "--session"),
):
    """Attach your terminal to a PTY job. Press Ctrl+] to disconnect."""
    def attach():
        _require_terminal_support()
        from wairu.sessions.job_terminal import attach_terminal

        asyncio.run(attach_terminal(_store(session), job_id, offset))

    _invoke(attach)


@jobs_app.command("list")
def list_jobs(session: str | None = typer.Option(None, "--session")):
    """List recent jobs in the current workspace."""
    _print(_store(session).list, include_sample=True)


@jobs_app.command("show")
def show_job(job_id: str, session: str | None = typer.Option(None, "--session")):
    """Show job state, byte counts, and live or final resource measurements."""
    _print(_store(session).inspect, job_id, include_sample=True)


@jobs_app.command("read")
def read_job(
    job_id: str,
    stream: str = typer.Option("stdout", "--stream"),
    offset: int = typer.Option(0, "--offset", min=0),
    limit: int = typer.Option(4096, "--limit", min=1, max=PAGE_BYTES),
    wait: float = typer.Option(0.0, "--wait", min=0, max=10),
    raw: bool = typer.Option(False, "--base64", help="Return exact bytes as base64."),
    session: str | None = typer.Option(None, "--session"),
):
    """Read output from an absolute byte cursor."""
    def read():
        page, data = asyncio.run(wait_for_job_output(_store(session), job_id, stream, offset, limit, wait, include_sample=True))
        if raw:
            return {**page, "base64": base64.b64encode(data).decode("ascii")}
        return {**page, "text": data.decode("utf-8", errors="replace")}

    _print(read)


@jobs_app.command("stop")
def stop_job(job_id: str, session: str | None = typer.Option(None, "--session")):
    """Stop a job in the current workspace."""
    _print(_store(session).stop, job_id)


@jobs_app.command("detach")
def detach_job(job_id: str, session: str | None = typer.Option(None, "--session")):
    """Release the foreground wait while the approved command keeps running."""
    _print(_store(session).detach, job_id)


@jobs_app.command("wait")
def wait_jobs(
    job_ids: list[str] = typer.Argument(),
    seconds: float = typer.Option(float(MAX_JOB_WAIT_SECONDS), "--wait", min=0, max=MAX_JOB_WAIT_SECONDS),
    any_job: bool = typer.Option(False, "--any", help="Return after the first named job settles."),
    session: str | None = typer.Option(None, "--session"),
):
    """Wait for the named jobs and return their states in the requested order."""
    _print(lambda: asyncio.run(wait_for_jobs(_store(session), job_ids, seconds, mode="any" if any_job else "all")))


@jobs_app.command("completions")
def completions(
    session: str = typer.Option(..., "--session", help="Conversation ID, or local for CLI-owned jobs."),
    after: int | None = typer.Option(None, "--after", min=0, help="Resume an earlier cursor. Omit to read the current tip."),
    reviewers: bool = typer.Option(False, "--reviewers", help="Read individual background swarm reviewer results."),
):
    """Read committed job completions for a conversation cursor."""
    jobs = _store(session)
    _print(jobs.review_completions if reviewers else jobs.completions, after)


@jobs_app.command("reviews")
def reviews(
    session: str = typer.Option(..., "--session", help="Conversation ID that launched the background reviews."),
    before: int | None = typer.Option(None, "--before", min=1, help="Exclusive cursor from next_before."),
    limit: int = typer.Option(20, min=1, max=COMPLETION_LIMIT),
):
    """List saved background reviews with their exact worker result receipts."""
    _print(_store(session).review_history, before, limit)
