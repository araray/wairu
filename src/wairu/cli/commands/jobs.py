"""Inspect or control local background commands from any terminal in the workspace."""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import typer

from wairu.sessions.journal import default_journal
from wairu.sessions.process_jobs import (
    MAX_JOB_WAIT_SECONDS,
    PAGE_BYTES,
    JobError,
    ProcessJobs,
    wait_for_job_output,
    wait_for_jobs,
)

jobs_app = typer.Typer(help="Run and inspect persistent local commands.")


def _store(session=None):
    return ProcessJobs(default_journal(), Path.cwd(), session)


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
    _print(_store(session).start, argv, cwd=cwd, label=label, timeout_seconds=seconds, blocked=blocked, terminal=pty)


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
    _invoke(_attach_terminal, _store(session), job_id, offset)


def _attach_terminal(jobs, job_id, offset):
    _require_terminal_support()
    import select
    import termios
    import tty
    from contextlib import suppress

    from wairu.sessions.job_terminal import resize_terminal, send_input, terminal_job
    from wairu.sessions.process_jobs import ACTIVE_JOB_STATES

    terminal_job(jobs, job_id)
    input_fd, output_fd = sys.stdin.fileno(), sys.stdout.fileno()
    if not (os.isatty(input_fd) and os.isatty(output_fd)):
        raise JobError("Use a terminal for jobs attach")
    saved = termios.tcgetattr(input_fd)
    size = None
    try:
        tty.setraw(input_fd)
        while True:
            page, data = jobs.read(job_id, "stdout", offset, PAGE_BYTES)
            offset = page["next_offset"]
            if gap := page["gap"]:
                sys.stdout.buffer.write(f"\r\n[Wairu output bytes {gap[0]} through {gap[1] - 1} expired]\r\n".encode())
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
            more = offset < page["total_bytes"]
            state = page["job"]["state"]
            if state not in ACTIVE_JOB_STATES:
                if more:
                    continue
                return
            if state in {"queued", "running"}:
                dimensions = os.get_terminal_size(output_fd)
                if dimensions != size and dimensions.lines and dimensions.columns:
                    try:
                        resize_terminal(jobs, job_id, dimensions.lines, dimensions.columns)
                    except JobError:
                        if terminal_job(jobs, job_id)["state"] in {"queued", "running"}:
                            raise
                        continue
                    size = dimensions
            if select.select([input_fd], [], [], 0 if more else 0.1)[0]:
                data = os.read(input_fd, 4096)
                if not data:
                    return
                send, escape, _ = data.partition(b"\x1d")
                if send and state in {"queued", "running"}:
                    try:
                        send_input(jobs, job_id, send)
                    except JobError:
                        if terminal_job(jobs, job_id)["state"] in {"queued", "running"}:
                            raise
                if escape:
                    return
    finally:
        # A detached full-screen program may have left display modes enabled.
        with suppress(OSError):
            sys.stdout.buffer.write(b"\x1b[?1049l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[0m")
            sys.stdout.buffer.flush()
        with suppress(termios.error):
            termios.tcsetattr(input_fd, termios.TCSAFLUSH, saved)


@jobs_app.command("list")
def list_jobs(session: str | None = typer.Option(None, "--session")):
    """List recent jobs in the current workspace."""
    _print(_store(session).list)


@jobs_app.command("show")
def show_job(job_id: str, session: str | None = typer.Option(None, "--session")):
    """Show a job's state and byte counts."""
    _print(_store(session).inspect, job_id)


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
        page, data = asyncio.run(wait_for_job_output(_store(session), job_id, stream, offset, limit, wait))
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
):
    """Read committed job completions for a conversation cursor."""
    _print(_store(session).completions, after)
