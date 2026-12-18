"""Inspect and move private conversation archives."""

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

import typer

from wairu.cli.commands.artifact_options import ArtifactSocket
from wairu.host.conversation_history import ConversationHistory
from wairu.sessions.journal import default_journal
from wairu.sessions.portable import describe_archive, export_archive, export_redacted_archive, import_archive, read_archive
from wairu.sessions.session_history import browse_sessions, set_session_title, show_session
from wairu.sessions.turn_comparison import TURN_HISTORY_MAX
from wairu.sessions.turn_usage import WORKSPACE_USAGE_LIMIT, WORKSPACE_USAGE_MAX

app = typer.Typer(help="Find recorded conversations and transfer settled history.")


def _history(operation, *args, **kwargs) -> None:
    try:
        result = operation(default_journal(), str(Path.cwd().resolve()), *args, **kwargs)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


def _history_view(local, shared, *args, socket_path, **options):
    if socket_path is None:
        _history(local, *args, **options)
        return
    try:
        history = ConversationHistory(Path.cwd(), socket_path=socket_path)
        result = asyncio.run(shared(history, *args, **options))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("list")
def list_sessions(
    limit: int = typer.Option(20, min=1, max=100),
    cursor: str | None = typer.Option(None, help="Use the next_cursor from the previous page."),
    since: str | None = typer.Option(None, help="Include activity on or after this UTC date."),
    before: str | None = typer.Option(None, help="Include activity before this UTC date."),
    pending: bool = typer.Option(False, "--pending", help="List conversations with an unfinished turn."),
    socket_path: ArtifactSocket = None,
) -> None:
    """List recorded conversations in this checkout."""
    _history_view(browse_sessions, ConversationHistory.browse, socket_path=socket_path, limit=limit, cursor=cursor,
                  since=since, before=before, pending_only=pending)


@app.command("search")
def search(
    query: str,
    role: str = typer.Option("any", help="Search user text, assistant text, or any."),
    limit: int = typer.Option(20, min=1, max=100),
    cursor: str | None = typer.Option(None, help="Use the next_cursor from the previous page."),
    since: str | None = typer.Option(None, help="Include turns settled on or after this UTC date."),
    before: str | None = typer.Option(None, help="Include turns settled before this UTC date."),
    turns: bool = typer.Option(False, "--turns", help="Return every matching settled turn."),
    socket_path: ArtifactSocket = None,
) -> None:
    """Find matches in recorded conversations in this checkout."""
    _history_view(browse_sessions, ConversationHistory.browse, socket_path=socket_path, query=query, role=role,
                  limit=limit, cursor=cursor, since=since, before=before, by_turn=turns)


@app.command("show")
def show(
    session_id: str, limit: int = typer.Option(8, min=0, max=50),
    cursor: str | None = typer.Option(None, help="Read the older transcript page using next_cursor."),
    at_turn: str | None = typer.Option(None, help="End the transcript page at this settled turn."),
    socket_path: ArtifactSocket = None,
) -> None:
    """Show settled turns and the resume turn ID at the transcript snapshot."""
    _history_view(show_session, ConversationHistory.show, session_id, socket_path=socket_path, limit=limit,
                  cursor=cursor, at_turn=at_turn)


@app.command("browse")
def browse_shared(
    query: str | None = typer.Argument(None, help="Optional search text."),
    socket_path: Path = typer.Option(..., "--socket", help="Browse conversations on this shared local Wairu host."),
    turns: bool = typer.Option(False, "--turns", help="Browse individual matching turns."),
    pending: bool = typer.Option(False, "--pending", help="Browse conversations with unfinished turns."),
) -> None:
    """Find, inspect and attach to a shared conversation from the terminal."""
    try:
        from wairu.tui.session_browser import browse_companion_sessions
    except ImportError as exc:
        raise typer.BadParameter("Session browse requires AVUI with its Python agent widgets") from exc
    try:
        history = ConversationHistory(Path.cwd(), socket_path=socket_path)
        asyncio.run(browse_companion_sessions(history, query=query, by_turn=turns, pending_only=pending))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("rename")
def rename_session(session_id: str, title: str) -> None:
    """Set the title of a recorded conversation in this checkout."""
    def rename(journal, workspace):
        show_session(journal, workspace, session_id, limit=0)
        return {"session_id": session_id, "title": set_session_title(journal, workspace, session_id, title)}

    _history(rename)


@app.command("usage")
def session_usage(
    session_id: str | None = typer.Argument(None, help="Conversation ID, or an anchor turn ID with --socket."),
    socket_path: Path | None = typer.Option(None, "--socket", help="Read usage from this shared local Wairu host."),
    workspace: bool = typer.Option(False, "--workspace", help="Include coding, provider tools, swarms, councils and Darwin."),
    since: str | None = typer.Option(None, help="Include workspace records opened on or after this UTC date."),
    before: str | None = typer.Option(None, help="Include workspace records opened before this UTC date."),
    limit: int | None = typer.Option(
        None, min=1, max=WORKSPACE_USAGE_MAX,
        help=f"Count up to this many records per workspace workload. Default {WORKSPACE_USAGE_LIMIT}.",
    ),
) -> None:
    """Summarize journaled model, provider-tool and worker usage for a conversation or checkout."""
    if workspace:
        if session_id is not None or socket_path is not None:
            raise typer.BadParameter("--workspace reads the local checkout without a conversation ID or --socket")
        from wairu.repl.usage_stats import recorded_workspace_usage_json
        from wairu.sessions.turn_usage import read_recorded_workspace_usage

        def workspace_report(journal, checkout):
            return recorded_workspace_usage_json(read_recorded_workspace_usage(
                journal, checkout, since=since, before=before, limit=limit or WORKSPACE_USAGE_LIMIT,
            ))

        _history(workspace_report)
        return

    if since is not None or before is not None or limit is not None:
        raise typer.BadParameter("--since, --before, and --limit require --workspace")
    if session_id is None:
        raise typer.BadParameter("Pass a conversation ID or --workspace")
    if socket_path is not None:
        from wairu.host.client import attach_host

        async def read_shared():
            async with attach_host(socket_path, workspace=Path.cwd()) as client:
                return await client.read_conversation_usage(session_id)

        try:
            result = asyncio.run(read_shared())
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(json.dumps(result, ensure_ascii=False))
        return

    from wairu.repl.usage_stats import recorded_conversation_usage_json
    from wairu.sessions.turn_usage import read_recorded_conversation_usage

    def report(journal, workspace, parent):
        raw = read_recorded_conversation_usage(journal, workspace, parent)
        if not raw["turns"]:
            raise ValueError("No recorded coding turns for that conversation in this workspace")
        return recorded_conversation_usage_json(raw)

    _history(report, session_id)


@app.command("usage-history")
def session_usage_history(
    session_id: str,
    limit: int = typer.Option(8, min=1, max=TURN_HISTORY_MAX),
    before: str | None = typer.Option(None, help="Use next_before from the previous page."),
) -> None:
    """Page through closed turns with their journaled timing and usage."""
    from wairu.sessions.turn_comparison import read_turn_usage_history

    _history(read_turn_usage_history, session_id, limit=limit, before=before)


@app.command("tool-profile")
def session_tool_profile(
    session_id: str,
    tool: str | None = typer.Option(None, "--tool", help="Choose an exact tool name."),
    limit: int = typer.Option(TURN_HISTORY_MAX, min=1, max=TURN_HISTORY_MAX, help="Closed turns to include."),
    before: str | None = typer.Option(None, help="Use next_before from the previous page."),
) -> None:
    """Report recorded local tool outcomes and timing for one conversation."""
    from wairu.sessions.turn_comparison import read_tool_profile

    _history(read_tool_profile, session_id, tool=tool, limit=limit, before=before)


def _run(ctx: typer.Context, operation: Callable[..., Awaitable[dict]], *args, **options) -> dict:
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_archive import session_store_client

    async def execute() -> dict:
        async with session_store_client((ctx.obj or {}).get("config_path")) as client:
            return await operation(client, *args, **options)

    try:
        return asyncio.run(execute())
    except LLMCoreError as exc:
        raise typer.BadParameter("Could not access the configured llmcore session store") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _read(path: Path) -> dict:
    try:
        return read_archive(path)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _read_foreign(source: str, path: Path):
    from wairu.sessions.foreign_transcript import read_foreign_session

    try:
        return read_foreign_session(source, path)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("export")
def export(
    ctx: typer.Context, session_id: str, output: Path,
    redacted: bool = typer.Option(False, "--redacted", help="Export settled transcript text with redaction."),
    redact_file: Path | None = typer.Option(None, "--redact-file", help="UTF-8 file of literal text to mask, one per line."),
    include_images: bool = typer.Option(False, "--include-images", help="Include saved inline images in the private archive."),
) -> None:
    """Write a private full archive or a redacted transcript archive."""
    if redacted:
        if include_images:
            raise typer.BadParameter("Choose either --redacted or --include-images")
        _history(export_redacted_archive, session_id, output, redact_file=redact_file)
        return
    if redact_file is not None:
        raise typer.BadParameter("Use --redact-file with --redacted")
    result = _run(ctx, export_archive, session_id, Path.cwd().resolve(), output, include_images=include_images)
    typer.echo(json.dumps(result))


@app.command("fork")
def fork(ctx: typer.Context, turn_id: str, name: str | None = typer.Option(None, help="Name the new branch.")) -> None:
    """Create an independent conversation through a settled turn."""
    from wairu.sessions.session_forks import fork_conversation

    result = _run(ctx, fork_conversation, default_journal(), str(Path.cwd().resolve()), turn_id, name)
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("inspect")
def inspect(
    archive: Path,
    source: str | None = typer.Option(None, "--from", help="Read a kimi or deepseek transcript source."),
) -> None:
    """Validate an archive and show its provenance and message counts."""
    result = _read_foreign(source, archive).describe() if source is not None else describe_archive(_read(archive))
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("migrate")
def migrate(ctx: typer.Context, legacy_session_id: str) -> None:
    """Copy a legacy session into this checkout's recorded conversations."""
    from wairu.sessions.legacy_session import migrate_legacy_session

    result = _run(ctx, migrate_legacy_session, default_journal(), str(Path.cwd().resolve()), legacy_session_id)
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("import")
def import_(
    ctx: typer.Context, archive: Path,
    source: str | None = typer.Option(None, "--from", help="Import settled text from kimi or deepseek."),
) -> None:
    """Import history into a new session and print its ID."""
    workspace = Path.cwd().resolve()
    if source is not None:
        from wairu.sessions.legacy_session import import_foreign_history

        transcript = _read_foreign(source, archive)
        result = _run(ctx, import_foreign_history, default_journal(), str(workspace), transcript)
    else:
        result = _run(ctx, import_archive, _read(archive), workspace)
    typer.echo(json.dumps(result, ensure_ascii=False))
