"""Inspect local coding receipts and review history handoffs."""

import asyncio
import json
import shlex
import sqlite3
import sys
from base64 import b64encode
from pathlib import Path
from uuid import UUID, uuid4

import typer

from wairu.cli.commands.artifact_options import (
    ArtifactAfter,
    ArtifactSocket,
    ArtifactThrough,
    ArtifactTui,
    show_artifact_catalog,
    socket_artifact_output,
)
from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT, review_handoff
from wairu.sessions.coding_receipts import CodingReceipts, decide_interactive_approval
from wairu.sessions.headless_repair import DEFAULT_DIAGNOSTIC_BYTES
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.tool_artifacts import RANGE_LIMIT, WorkspaceOutputQuota

app = typer.Typer(help="Inspect, approve, archive and compact recorded coding turns.")


@app.command("review")
def review_turn(
    turn_id: str,
    socket_path: Path = typer.Option(..., "--socket", help="Use this shared local Wairu host."),
    approve: str | None = typer.Option(None, "--approve", metavar="REVIEW_ID", help="Approve the inspected Darwin review."),
    deny: str | None = typer.Option(None, "--deny", metavar="REVIEW_ID", help="Deny the inspected Darwin review."),
) -> None:
    """Read or decide the exact saved Darwin review from another terminal."""
    from wairu.host.client import attach_host

    if approve is not None and deny is not None:
        raise typer.BadParameter("Supply --approve or --deny.")

    async def invoke():
        selected = UUID(turn_id).hex
        async with attach_host(socket_path, workspace=Path.cwd()) as client:
            if approve is None and deny is None:
                return await client.call("darwin.review.read", turn_id=selected)
            return await client.call("darwin.review.decide", turn_id=selected,
                                     review_id=approve if approve is not None else deny, approved=approve is not None)

    try:
        report = asyncio.run(invoke())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("attach")
def attach_turn(
    ctx: typer.Context,
    turn_id: str,
    socket_path: Path = typer.Option(..., "--socket", help="Use this shared local Wairu host."),
    conversation: bool = typer.Option(False, "--conversation", help="Watch the whole recorded conversation."),
    include_darwin: bool = typer.Option(False, "--include-darwin", help="Read a mixed Lite and Darwin conversation."),
) -> None:
    """Watch a recorded turn and review its approvals in an AVUI terminal."""
    from wairu.host.local_socket import require_peer_credentials

    if include_darwin and not conversation:
        raise typer.BadParameter("Use --include-darwin with --conversation.")
    try:
        from wairu.tui.turn_observer import TurnObserver
    except ImportError as exc:
        raise typer.BadParameter("Turn attach requires AVUI with its Python agent widgets") from exc
    try:
        require_peer_credentials()
        observer = TurnObserver(socket_path, str(Path.cwd().resolve()), UUID(turn_id).hex, conversation=conversation,
                                include_darwin=include_darwin, config_path=(ctx.obj or {}).get("config_path"))
        asyncio.run(observer.run())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("list")
def list_turns(limit: int = typer.Option(50, min=1, max=500)) -> None:
    """Show recent turn IDs, newest first."""
    try:
        from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING

        journal, workspace = default_journal(), str(Path.cwd().resolve())
        rows = journal.streams(workspace, "coding", limit=limit)
        rows.extend({**row, "engine": "darwin"} for row in journal.streams(workspace, DARWIN_RECORDING, limit=limit))
        rows.extend({**row, "engine": "darwin"}
                    for row in journal.streams(workspace, INTERACTIVE_DARWIN_RECORDING, limit=limit))
        rows.sort(key=lambda row: row["created"], reverse=True)
        rows = rows[:limit]
    except (FileNotFoundError, UninitializedJournal):
        rows = []
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows))


@app.command("text")
def turn_text(
    turn_id: str,
    coordinate: int = typer.Argument(..., min=1, max=2**63 - 1, help="Turn sequence or conversation position."),
    conversation: bool = typer.Option(False, "--conversation", help="Use a conversation position under this anchor."),
    include_darwin: bool = typer.Option(False, "--include-darwin", help="Use a mixed Lite and Darwin conversation position."),
    socket_path: ArtifactSocket = None,
) -> None:
    """Write the exact saved transcript text as UTF-8 bytes, suitable for redirection."""
    from wairu.host.client import attach_host
    from wairu.host.transcript import text_bytes, text_source

    if include_darwin and not conversation:
        raise typer.BadParameter("Use --include-darwin with --conversation.")
    workspace = Path.cwd().resolve()
    try:
        selected = UUID(turn_id).hex
        if socket_path is None:
            with default_journal().transaction() as db:
                db.execute("BEGIN")
                source, seq = text_source(db, str(workspace), selected, coordinate,
                                          conversation=conversation, include_darwin=include_darwin)
                data = text_bytes(db, source, seq, include_tool_text=True)
            sys.stdout.buffer.write(data)
        else:
            async def write_attached():
                async with attach_host(socket_path, workspace=workspace) as client:
                    async for data in client.transcript_text_chunks(
                        selected, coordinate, conversation=conversation, include_darwin=include_darwin,
                    ):
                        sys.stdout.buffer.write(data)

            asyncio.run(write_attached())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("dialogue")
def turn_dialogue(
    session: str = typer.Argument(..., help="Conversation ID in the current workspace."),
    query: str = typer.Argument("", help="Optional literal phrase."),
    before: str | None = typer.Option(None, "--before", help="The next_before turn ID from a previous page."),
    turn_id: str | None = typer.Option(None, "--turn", help="Read one exact turn."),
    lines: str | None = typer.Option(None, "--lines", help="Read an inclusive FIRST-LAST line range with --turn."),
    limit: int = typer.Option(4, min=1, max=20, help="Maximum results in this page."),
    scan: int = typer.Option(96, min=1, max=500, help="Maximum settled exchanges examined per page."),
    max_bytes: int = typer.Option(4096, "--max-bytes", min=1024, max=32768, help="Maximum encoded exchange bytes."),
) -> None:
    """Search or page settled interactive exchanges in the current conversation."""
    from wairu.sessions.dialogue_lookup import (
        DialogueLookupPolicy,
        lookup_dialogue,
        lookup_dialogue_lines,
    )

    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if lines is not None:
            if not turn_id or before is not None or query:
                raise ValueError("Use --lines FIRST-LAST with --turn TURN and no search query or earlier cursor.")
            page = lookup_dialogue_lines(journal, workspace, session, turn_id, lines, max_bytes=max_bytes)
        else:
            page = lookup_dialogue(journal, workspace, session, query=query, older_than=before, turn_id=turn_id,
                                   policy=DialogueLookupPolicy(scan, limit, max_bytes))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(page, ensure_ascii=False))


@app.command("show")
def show_turn(turn_id: str, events: bool = False) -> None:
    """Show committed call states. Include private prompt and tool content with --events."""
    try:
        from wairu.sessions.darwin_recording import find_darwin_recording

        if (darwin := find_darwin_recording(turn_id, include_interactive=True)) is not None:
            writer = darwin.writer
            if events:
                report = list(writer.journal.replay(writer.workspace, writer.category, writer.id))
            else:
                darwin.load()
                report = darwin.status()
                if darwin.opening.get("darwin_steering") == 1:
                    from wairu.sessions.turn_steering import steering_receipts

                    report.update(darwin_steering=1, steering=steering_receipts(writer.journal, writer.workspace, writer.id))
            typer.echo(json.dumps(report, ensure_ascii=False))
            return
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id)
        if events:
            rows = list(turn.journal.replay(turn.workspace, turn.category, turn.id))
            typer.echo(json.dumps(rows, ensure_ascii=False))
        else:
            turn.load()
            status = turn.status()
            if turn.opened.get("headless_steering"):
                from wairu.sessions.turn_steering import steering_receipts

                status.update(headless_steering=True, steering=steering_receipts(turn.journal, turn.workspace, turn.id))
            typer.echo(json.dumps(status, ensure_ascii=False))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("watch")
def turn_watch(
    turn_id: str,
    after: int = typer.Option(0, "--after", min=0, help="Continue after this committed journal sequence."),
    once: bool = typer.Option(False, "--once", help="Read through the current committed cursor and exit."),
    json_output: bool = typer.Option(False, "--json", help="Emit versioned JSON Lines."),
    capture: list[Path] | None = typer.Option(None, "--capture", help="Follow provider and context metadata from this trace. Repeat for recovery traces."),
    recorded_captures: bool = typer.Option(False, "--recorded-captures", help="Also follow private captures saved by this turn."),
) -> None:
    """Follow committed model, approval and tool activity in this workspace."""
    from wairu.cli.turn_watch import format_watch_record, watch_turn

    def emit(record):
        typer.echo(json.dumps(record, ensure_ascii=True) if json_output else format_watch_record(record))

    try:
        watch_turn(default_journal(), str(Path.cwd().resolve()), turn_id, emit, after=after, once=once,
                   captures=capture or (), recorded_captures=recorded_captures)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("steer")
def steer(
    turn_id: str,
    text: str = typer.Argument(..., help="Correction text, or - to read it from stdin."),
    at: int = typer.Option(..., "--at", min=1, help="Reviewed journal cursor from turn watch or turn show."),
    command_id: str | None = typer.Option(None, "--command-id", help="Reuse this UUID to retry the same submission."),
) -> None:
    """Queue operator guidance on a recorded headless or Darwin turn that accepts it."""
    from wairu.sessions.turn_steering import MAX_STEER_BYTES, queue_steering

    try:
        if text == "-":
            text = sys.stdin.buffer.read(MAX_STEER_BYTES + 1).decode()
        receipt = queue_steering(default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex,
                                 UUID(command_id).hex if command_id else uuid4().hex, at, text, headless=True)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("cancel")
def cancel(
    turn_id: str,
    at: int = typer.Option(..., "--at", min=1, help="Reviewed journal cursor from turn watch or turn show."),
    command_id: str | None = typer.Option(None, "--command-id", help="Reuse this UUID to retry the same stop request."),
) -> None:
    """Stop a recorded headless turn at its observed cursor."""
    from wairu.sessions.turn_cancellation import cancel_headless_turn

    try:
        result = asyncio.run(cancel_headless_turn(default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex,
                                                  UUID(command_id).hex if command_id else uuid4().hex, at))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command("pause")
def pause(
    turn_id: str,
    at: int = typer.Option(..., "--at", min=1, help="Reviewed journal cursor from turn watch or turn show."),
    command_id: str | None = typer.Option(None, "--command-id", help="Reuse this UUID to retry the same pause."),
) -> None:
    """Pause a recorded headless Lite or recorded Darwin turn at its reviewed cursor."""
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.turn_pausing import pause_darwin_turn, pause_headless_turn

    try:
        journal, workspace, turn = default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex
        command = UUID(command_id).hex if command_id else uuid4().hex
        darwin = find_darwin_recording(turn, include_interactive=True, journal=journal, workspace=workspace)
        args = (journal, workspace, turn, command, at)
        result = pause_darwin_turn(*args) if darwin is not None else asyncio.run(pause_headless_turn(*args))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command("diff")
def turn_diff(
    turn_id: str,
    operation: int | None = typer.Option(None, min=1),
    page: int = typer.Option(1, min=1),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Show reviewed file changes and their recorded outcomes."""
    from wairu.sessions.turn_diff import format_turn_diff, read_turn_diff

    workspace = Path.cwd().resolve()
    try:
        report = read_turn_diff(default_journal(), str(workspace), turn_id, operation=operation, page=page)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output
               else format_turn_diff(report, workspace, prefix="wairu turn diff"))


@app.command("recovery")
def turn_recovery(ctx: typer.Context, turn_id: str, json_output: bool = typer.Option(False, "--json")) -> None:
    """Inspect the next recorded boundary, incomplete work, and spending holds."""
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording
    from wairu.sessions.darwin_recovery import format_headless_darwin_recovery, inspect_headless_darwin_recovery
    from wairu.sessions.darwin_retry import format_darwin_provider_retry, inspect_darwin_provider_retry
    from wairu.sessions.turn_recovery import format_turn_recovery, read_turn_recovery

    try:
        journal, workspace, turn = default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex
        darwin = find_darwin_recording(turn, include_interactive=True, journal=journal, workspace=workspace)
        if darwin and darwin.writer.category == INTERACTIVE_DARWIN_RECORDING:
            snapshot = inspect_darwin_provider_retry(journal, workspace, turn)
            detail = format_darwin_provider_retry(snapshot, can_authorize=True, surface="cli")
        elif darwin:
            snapshot = inspect_headless_darwin_recovery(darwin, config_path=(ctx.obj or {}).get("config_path"))
            detail = format_headless_darwin_recovery(snapshot) if not json_output else ""
        else:
            snapshot = read_turn_recovery(journal, workspace, turn)
            detail = format_turn_recovery(snapshot, surface="cli", can_authorize=True) if not json_output else ""
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(snapshot, ensure_ascii=False) if json_output else detail)


@app.command("repair")
def repair_turn(
    ctx: typer.Context,
    turn_id: str,
    plan: bool = typer.Option(False, "--plan", help="Show the repair prompt and scope without calling a provider."),
    instruction: str = typer.Option("", "--instruction", help="Add an instruction to this repair."),
    diagnostic_bytes: int = typer.Option(DEFAULT_DIAGNOSTIC_BYTES, "--diagnostic-bytes", min=0, max=RANGE_LIMIT,
                                         help="Bytes to read per verifier output stream. Zero omits output excerpts."),
    compiler_source_bytes: int | None = typer.Option(None, "--compiler-source-bytes", min=0,
                                                     help="Byte budget for current source at recorded compiler locations."),
    require_edit: list[str] | None = typer.Option(None, "--require-edit", help="Require a settled edit of this workspace path. Repeatable."),
    focus: bool | None = typer.Option(None, "--focus/--full-scope", help="Focus on one prior edit when the failure repeats."),
    attempts: int | None = typer.Option(None, "--attempts", min=1, help="Limit the number of repair turns in this series."),
    max_tool_rounds: int | None = typer.Option(None, "--max-tool-rounds", min=2, help="Override the original round cap."),
    output_format: str = typer.Option("text", "--output-format", help="Use text, json or jsonl."),
    trace_file: Path | None = typer.Option(None, "--trace-file", help="Save a private trace of the new turn."),
) -> None:
    """Repair a recorded verifier failure or timeout, with an optional saved series."""
    from wairu.cli.commands.print_cmd import OUTPUT_FORMATS, _resolve_persona_tool_allow, print_command
    from wairu.cli.headless_jsonl import jsonl_stdout
    from wairu.cli.headless_repair import repair_turn_options, run_repair_series
    from wairu.plugins.registry import workspace_plugin_config
    from wairu.sessions.headless_repair import read_headless_repair, repair_edit_checkpoint_fields
    from wairu.sessions.hooks import build_hook_runner
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.repair_callers import effective_caller_files, repair_caller_seconds
    from wairu.sessions.repair_compiler_context import COMPILER_REPAIR_READERS, compiler_repair_settings
    from wairu.sessions.repair_focus import focus_tools, repair_focus_enabled
    from wairu.sessions.repair_progress import repair_progress_enabled
    from wairu.sessions.repair_series import read_repair_series

    if output_format not in OUTPUT_FORMATS:
        raise typer.BadParameter("Choose text, json or jsonl for --output-format.")
    settings = ctx.obj or {}
    wairu = (settings.get("early_config") or {}).get("wairu", {})
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    protocol = wairu.get("protocol") or {}
    try:
        root = UUID(turn_id).hex
        children = read_repair_series(journal, workspace, root)
        saved = children[-1]["series"] if children else None
        default_limit = saved["limit"] if saved else protocol.get("repair_attempts", 1)
        limit = attempts if attempts is not None else default_limit
        if type(limit) is not int or not 1 <= limit < 2**31:
            raise ValueError("[wairu.protocol].repair_attempts must be a positive 32-bit integer.")
        focused = repair_focus_enabled(protocol) if focus is None else focus
        caller_seconds = repair_caller_seconds(protocol) if focused else 0
        compiler_context = compiler_repair_settings(protocol, byte_override=compiler_source_bytes)
        regression_feedback = repair_progress_enabled(protocol)
        revisioned_reads = protocol.get("repair_revisioned_reads", protocol.get("revisioned_file_reads", True))
        if type(revisioned_reads) is not bool:
            raise ValueError("[wairu.protocol].repair_revisioned_reads must be a boolean.")
        files = compiler_files = None
        if caller_seconds or compiler_context[0]:
            file_settings = workspace_plugin_config(wairu.get("plugins")).get("files")
            persona_allow = _resolve_persona_tool_allow(settings.get("early_config"))
            hooks = build_hook_runner(wairu.get("hooks"))
            if caller_seconds:
                files = effective_caller_files(file_settings, persona_allow, hooks)
            if compiler_context[0]:
                compiler_files = effective_caller_files(file_settings, persona_allow, hooks, COMPILER_REPAIR_READERS)
        policy = contract_digest({
            "instruction": instruction, "diagnostic_bytes": diagnostic_bytes, "require_edit": require_edit or [],
            "focus": focused, "max_tool_rounds": max_tool_rounds, "compiler_context": compiler_context,
            "caller_seconds": caller_seconds, "regression_feedback": regression_feedback,
            "revisioned_reads": revisioned_reads,
        })
        series = {"root": root, "limit": limit, "attempt": 1, "policy": policy}
        if saved and saved != {**series, "attempt": saved["attempt"]}:
            raise ValueError("Continue this repair series with the original attempt limit and planning options.")

        def prepare(source, first):
            repair = read_headless_repair(
                journal, workspace, source, diagnostic_bytes=diagnostic_bytes, instruction=instruction,
                regression_feedback=regression_feedback, focus_unchanged_failure=focused,
                max_tool_rounds=max_tool_rounds, caller_seconds=caller_seconds, files=files,
                compiler_context=compiler_context, compiler_files=compiler_files,
                require_edit=require_edit if first else None,
            )
            repair.update(repair_edit_checkpoint_fields(protocol, repair["max_tool_rounds"],
                                                       focus=repair.get("headless_repair_focus")))
            if revisioned_reads and not repair.get("headless_repair_focus") and "read_file" in repair["tool_scope"]:
                repair["repair_revisioned_reads"] = True
            return repair

        if not plan and limit > 1:
            raise typer.Exit(run_repair_series(
                print_command, prepare, journal, workspace, series, children=children, output_format=output_format,
                config=settings.get("config_path"), early_config=settings.get("early_config"), trace_file=trace_file,
            ))
        repair = prepare(root, True)
        rounds = repair["max_tool_rounds"]
        if plan:
            from wairu.sessions.headless_compaction import headless_compaction_policy, repair_compaction_settings
            from wairu.sessions.required_edits import last_edit_recovery_fields

            compaction = wairu.get("compaction")
            repair["headless_compaction"] = headless_compaction_policy(repair_compaction_settings(compaction))
            if repair["required_edits"] and not repair.get("headless_repair_focus"):
                repair.update(last_edit_recovery_fields(protocol, reserves_check=True, rounds=rounds))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if plan:
        if selected := repair.get("headless_repair_focus"):
            repair["focused_tools"] = sorted(focus_tools(selected))
        if limit > 1:
            repair["repair_series"] = {"root_turn_id": root, "limit": limit, "opened": len(children),
                                       **({"latest_turn_id": children[-1]["turn_id"]} if children else {})}
        typer.echo(json.dumps({**repair, "max_tool_rounds": rounds}, ensure_ascii=False, indent=2))
        return
    options = repair_turn_options(
        repair, output_format=output_format, config=settings.get("config_path"),
        early_config=settings.get("early_config"), trace_file=trace_file,
    )
    if output_format == "jsonl":
        with jsonl_stdout() as stream:
            code = stream.run(print_command, resume=False, **options)
    else:
        code = print_command(**options)
    raise typer.Exit(code)


@app.command("restore-repair")
def restore_repair(
    ctx: typer.Context,
    turn_id: str,
    expected: str | None = typer.Option(None, "--apply", help="Apply the exact digest from the restoration preview."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Preview or restore tracked files from a stronger exact verifier in the repair ancestry."""
    from wairu.sessions.journal import CoordinatorBusy
    from wairu.sessions.repair_restore import format_repair_restore, restore_repair_files

    settings = (ctx.obj or {}).get("early_config") or {}
    config = settings.get("wairu", {}).get("plugins", {}).get("files", {})
    try:
        if not isinstance(config, dict) or config.get("enabled", True) is False:
            raise ValueError("The current profile has disabled workspace files.")
        allowed = config.get("allowed_dirs", [])
        if not isinstance(allowed, list) or any(not isinstance(path, str) or not path for path in allowed):
            raise ValueError("Workspace allowed_dirs must be a list of paths.")
        report = restore_repair_files(default_journal(), Path.cwd(), turn_id, allowed_dirs=allowed, expected=expected)
    except (CoordinatorBusy, OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output else format_repair_restore(report))
    if report["state"] in ("conflict", "stopped"):
        raise typer.Exit(1)


@app.command("usage")
def turn_usage(
    turn_id: str,
    json_output: bool = typer.Option(False, "--json"),
    attempts: bool = typer.Option(False, "--attempts", help="Show usage and transport observations per request."),
    limit: int | None = typer.Option(None, "--limit", min=1, max=50, help="Page size for --attempts (default 12)."),
    before: int | None = typer.Option(None, "--before", min=1, help="Page before a Lite receipt or a Darwin attempt number."),
) -> None:
    """Show a recorded turn's model, tool, timing, and worker usage."""
    from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage

    workspace = str(Path.cwd().resolve())
    journal = default_journal()
    try:
        if not attempts and (limit is not None or before is not None):
            raise ValueError("--limit and --before require --attempts")
        turn_id = UUID(turn_id).hex
        darwin = read_darwin_turn_usage(journal, workspace, turn_id, attempts=attempts, limit=limit or 12, before=before)
        if darwin is not None:
            if json_output:
                typer.echo(json.dumps(darwin, ensure_ascii=False))
            else:
                from wairu.repl.usage_stats import darwin_turn_usage_rows

                typer.echo("\n".join(f"{label}: {value}" for label, value in darwin_turn_usage_rows(darwin)))
            return
        if attempts:
            from wairu.sessions.recorded_provider import read_turn_attempts, turn_attempt_rows

            report = read_turn_attempts(journal, workspace, turn_id, limit=limit or 12, before=before, include_usage=True)
            typer.echo(json.dumps(report, ensure_ascii=False) if json_output else
                       "\n".join(f"{label}: {value}" for label, value in turn_attempt_rows(report)))
            return
        from wairu.repl.usage_stats import recorded_turn_usage_rows
        from wairu.sessions.turn_usage import read_turn_usage

        report = read_turn_usage(journal, workspace, turn_id)
        if report is None:
            raise ValueError("Unknown recorded turn in this workspace")
        rows = asyncio.run(recorded_turn_usage_rows(report, journal, workspace))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        fields = (
            "turn_id", "through_seq", "phase", "recorded_route", "model_requests",
            "journal_span_us", "model_request_timing", "wall_timing", "request_transitions",
            "first_stream_text_timing", "first_tool_proposal_timing", "provider_latency", "tool_activity",
            "steps", "tools", "budget_id", "spending",
        )
        payload = {key: report[key] for key in fields}
        if count := report.get("automatic_idle_retries"):
            payload["automatic_idle_retries"] = count
        if stop := report.get("tool_stop"):
            payload["tool_stop"] = stop
        if limit := report.get("tool_round_limit_reached"):
            payload["tool_round_limit_reached"] = limit
        if limit := report.get("max_output_tokens"):
            payload["max_output_tokens"] = limit
        if limit := report.get("reasoning_tokens"):
            payload["reasoning_tokens"] = limit
        if check := report.get("required_check"):
            payload["required_check"] = check
        payload.update({key: report[key] for key in ("check_checkpoint", "checkpoints", "check_finish") if key in report})
        payload.update({key: report[key] for key in ("shell_feedback_offload", "file_feedback_offload") if key in report})
        if task_list := report.get("task_list"):
            payload["task_list"] = task_list
        payload.update({key: report[key] for key in ("native_input", "interactive_compaction", "interactive_tokenizer_fallback")
                        if key in report})
        payload["rows"] = [{"metric": label, "value": value} for label, value in rows]
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo("\n".join(f"{label}: {value}" for label, value in rows))


@app.command("compare")
def turn_compare(
    left: str = typer.Argument(..., metavar="LEFT_TURN"),
    right: str = typer.Argument(..., metavar="RIGHT_TURN"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Compare timing, tokens, and spending for two recorded turns in this workspace."""
    from wairu.sessions.turn_comparison import read_turn_comparison, turn_comparison_rows

    try:
        report = read_turn_comparison(default_journal(), str(Path.cwd().resolve()), (left, right))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        typer.echo(json.dumps(report, ensure_ascii=False))
    else:
        typer.echo("\n".join(f"{label}: {value}" for label, value in turn_comparison_rows(report)))


@app.command("verify-findings")
def turn_verify_findings(
    turn_id: str,
    manifest: Path = typer.Argument(..., metavar="MANIFEST", dir_okay=False),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Check saved findings against source from observed model requests."""
    from wairu.sessions.swarm_findings import finding_summary
    from wairu.sessions.swarm_submissions import read_manifest
    from wairu.sessions.turn_findings import verify_local_turn_findings

    try:
        contract = read_manifest(manifest, "foreground finding")
        report = verify_local_turn_findings(turn_id, contract)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        typer.echo(json.dumps(report, ensure_ascii=False))
    else:
        from wairu.host.job_access import plain_output
        from wairu.sessions.session_redaction import redact_known_secrets

        label = "Verified" if report["status"] == "verified" else "Incomplete"
        text = f"Findings · {label} · {report['verified']}/{report['required']}\n{finding_summary(report['report'])}"
        typer.echo(plain_output(redact_known_secrets(text)))
    if report["status"] != "verified":
        raise typer.Exit(1)


@app.command("tools")
def turn_tools(
    turn_id: str,
    attempt: int | None = typer.Option(None, "--attempt", min=1, help="Model-attempt receipt sequence."),
    socket_path: ArtifactSocket = None,
) -> None:
    """Read a recorded model attempt's tool inventory and provider outcomes."""
    from wairu.host.client import attach_host
    from wairu.host.protocol import HostError
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    try:
        workspace = str(Path.cwd().resolve())
        if socket_path is None:
            result = read_tool_inventory(default_journal(), workspace, turn_id, attempt)
        else:
            async def read_attached():
                async with attach_host(socket_path, workspace=workspace) as client:
                    return await client.turn_tools(turn_id, attempt=attempt)

            result = asyncio.run(read_attached())
    except (HostError, OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("receipt")
def turn_tool_receipt(
    turn_id: str,
    sequence: int = typer.Argument(..., min=1, help="Tool result receipt printed during the turn."),
    output: bool = typer.Option(False, "--output", help="Include a redacted page of the saved tool result."),
    offset: int | None = typer.Option(None, "--offset", min=0, help="Read from this output character offset."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Maximum characters of redacted output."),
    json_output: bool = typer.Option(False, "--json"),
    socket_path: ArtifactSocket = None,
) -> None:
    """Inspect a recorded tool result by exact receipt sequence and turn ID or prefix."""
    from wairu.sessions.tool_inventory_receipts import TOOL_OUTPUT_PAGE, format_tool_receipt, read_tool_receipt

    if not output and (offset is not None or limit is not None):
        raise typer.BadParameter("Use --output with --offset or --limit.")
    command = "wairu turn receipt"
    try:
        workspace = Path.cwd().resolve()
        if socket_path is None:
            report = read_tool_receipt(default_journal(), str(workspace), sequence, turn_id=turn_id, output=output,
                                       offset=offset or 0, limit=limit if limit is not None else TOOL_OUTPUT_PAGE)
        else:
            from wairu.host.client import attach_host

            async def read_attached():
                async with attach_host(socket_path, workspace=workspace) as client:
                    return await client.read_tool_receipt(turn_id, sequence, output=output, offset=offset or 0, limit=limit)

            report = asyncio.run(read_attached())
            command += f" --socket {shlex.quote(str(socket_path))}"
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False) if json_output else
               format_tool_receipt(report, command=command))


@app.command("attempts")
def turn_attempts(
    turn_id: str,
    limit: int = typer.Option(12, "--limit", min=1, max=50),
    before: int | None = typer.Option(None, "--before", min=1, help="Read requests older than this receipt."),
    json_output: bool = typer.Option(False, "--json"),
    socket_path: ArtifactSocket = None,
) -> None:
    """Inspect all kinds of recorded model requests and their provider observations."""
    from wairu.sessions.recorded_provider import read_turn_attempts, turn_attempt_rows

    try:
        workspace = Path.cwd().resolve()
        if socket_path is None:
            result = read_turn_attempts(default_journal(), str(workspace), turn_id, limit=limit, before=before)
        else:
            from wairu.host.client import attach_host

            async def read_attached():
                async with attach_host(socket_path, workspace=workspace) as client:
                    return await client.read_turn_attempts(turn_id, limit=limit, before=before)

            result = asyncio.run(read_attached())
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False) if json_output else
               "\n".join(f"{label}: {value}" for label, value in turn_attempt_rows(result)))


@app.command("output")
def tool_output(
    turn_id: str,
    artifact_id: str,
    offset: int = typer.Option(0, min=0, help="Zero-based byte offset."),
    limit: int = typer.Option(4096, min=1, max=RANGE_LIMIT, help="Maximum bytes in this page."),
    socket_path: ArtifactSocket = None,
    find: str | None = typer.Option(None, "--find", help="Find literal UTF-8 text at or after the offset."),
) -> None:
    """Read or search verified bytes from a settled tool result in this workspace."""
    try:
        if socket_path is not None:
            result = socket_artifact_output("turn", turn_id, artifact_id, socket_path, offset, limit, find=find)
            typer.echo(json.dumps(result, ensure_ascii=False))
            return
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id)
        turn.load()
        if find is None:
            record, data = turn.read_output(artifact_id, offset, limit)
        else:
            record, offset, data = turn.find_output(artifact_id, offset, limit, find)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({**record, "start": offset, "end": offset + len(data), "base64": b64encode(data).decode()}))


@app.command("artifacts")
def turn_artifacts(
    turn_id: str, socket_path: ArtifactSocket = None, tui: ArtifactTui = False,
    after: ArtifactAfter = None, through: ArtifactThrough = None,
) -> None:
    """List retained shell and MCP artifacts linked to settled calls in this turn."""
    show_artifact_catalog("turn", turn_id, socket_path, tui, after, through)


@app.command("clean-output")
def clean_output() -> None:
    """Reclaim expired output and abandoned staging bytes in this workspace."""
    try:
        result = WorkspaceOutputQuota(default_journal(), str(Path.cwd().resolve())).reclaim()
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command("approval")
def review_approval(
    turn_id: str,
    request_id: str | None = typer.Argument(None, help="Request from turn watch or turn show."),
) -> None:
    """Inspect one headless tool proposal's private arguments and file preview."""
    from wairu.sessions.coding_receipts import read_headless_approval

    try:
        result = read_headless_approval(default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex, request_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("decide")
def decide(
    turn_id: str,
    request_id: str,
    decision: str,
    session: str | None = typer.Option(None, "--session", help="Parent session for an interactive turn."),
    at: int = typer.Option(..., "--at", min=1, help="Current through_seq from turn show."),
    reason: str | None = typer.Option(None, "--reason", help="One line of feedback to send with a denial."),
) -> None:
    """Decide one pending recorded approval without starting a model or tool."""
    if decision not in {"allow", "deny"}:
        raise typer.BadParameter("Choose allow or deny")
    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if session is None:
            from wairu.sessions.coding_receipts import decide_headless_approval

            result = decide_headless_approval(journal, workspace, UUID(turn_id).hex, request_id, at, decision == "allow",
                                             denial_reason=reason)
        else:
            result = decide_interactive_approval(journal, workspace, turn_id, session, request_id, at, decision == "allow",
                                                 denial_reason=reason)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True))


@app.command("question")
def show_question(
    turn_id: str,
    question_id: str | None = typer.Argument(None, help="Question ID from turn watch. Defaults to the latest question."),
) -> None:
    """Read a recorded headless question and its answer revision."""
    from wairu.sessions.user_questions import read_headless_question

    try:
        result = read_headless_question(default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex, question_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("answer")
def answer_question(
    turn_id: str,
    question_id: str,
    at: int = typer.Option(..., "--at", min=1, help="Question revision from turn question."),
    choice: str | None = typer.Option(None, "--choice", help="Answer one question with a published choice ID."),
    text: str | None = typer.Option(None, "--text", help="Answer one question with text."),
    answer_file: str | None = typer.Option(None, "--answer-file", help="Read an answer JSON file, or - for stdin."),
    command_id: str | None = typer.Option(None, "--command-id", help="Reuse this UUID to retry the same answer."),
) -> None:
    """Submit one answer to a recorded headless question."""
    from wairu.sessions.user_questions import answer_headless_question, read_answer_json

    if sum(value is not None for value in (choice, text, answer_file)) != 1:
        raise typer.BadParameter("Choose exactly one of --choice, --text or --answer-file")
    try:
        if answer_file == "-":
            answer = read_answer_json(sys.stdin.buffer)
        elif answer_file is not None:
            with Path(answer_file).open("rb") as source:
                answer = read_answer_json(source)
        else:
            answer = {"choice_id": choice} if choice is not None else {"text": text}
        result = answer_headless_question(
            default_journal(), str(Path.cwd().resolve()), UUID(turn_id).hex, question_id, at,
            UUID(command_id).hex if command_id else uuid4().hex, answer,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True))


@app.command("retry-provider")
def retry_provider(
    turn_id: str,
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq from turn show."),
) -> None:
    """Authorize a resend with a pinned input if the attempt has no recoverable reply."""
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording
    from wairu.sessions.darwin_retry import authorize_darwin_provider_retry

    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        darwin = find_darwin_recording(turn_id, include_interactive=True, journal=journal, workspace=workspace)
        if darwin:
            if darwin.writer.category == INTERACTIVE_DARWIN_RECORDING:
                result = authorize_darwin_provider_retry(journal, workspace, darwin.writer.id, at)
            else:
                result = asyncio.run(darwin.authorize_pool_retry(at))
        else:
            result = CodingReceipts(journal, workspace, turn_id).authorize_provider_retry(at)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result))


@app.command("resolve-mcp")
def resolve_mcp(
    turn_id: str,
    effect: int = typer.Argument(..., min=1, help="Pending MCP effect receipt from turn recovery."),
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq from turn recovery."),
    result: Path = typer.Option(..., "--result", help="JSON file with the outcome you observed."),
) -> None:
    """Record an observed MCP result for a pending effect without repeating the call."""
    from wairu.sessions.mcp_recovery import resolve_mcp_result

    try:
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id)
        receipt = resolve_mcp_result(turn, effect, at, result)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, ensure_ascii=False))


@app.command("skip-hook")
def skip_hook(
    turn_id: str,
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq from turn show."),
) -> None:
    """Skip a post-tool hook after its tool result has settled."""
    from wairu.sessions.darwin_recording import find_darwin_recording

    try:
        turn = find_darwin_recording(UUID(turn_id).hex, include_interactive=True)
        if turn is None:
            raise ValueError("No recorded Darwin turn in this workspace.")
        receipt = asyncio.run(turn.skip_post_tool_hook(at))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("resolve-shell")
def resolve_shell(
    turn_id: str,
    effect: str = typer.Argument(..., help="Pending shell effect sequence for Lite or invocation ID for Darwin."),
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq from turn recovery."),
    result: Path | None = typer.Option(None, "--result", help="JSON file with the outcome you observed."),
    unknown: str | None = typer.Option(None, "--unknown", help="Reason the original exit could not be verified."),
) -> None:
    """Attach an operator's observation to an interrupted local shell command."""
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.shell_recovery import read_shell_observation, record_shell_observation

    if (result is None) == (unknown is None):
        raise typer.BadParameter("Provide either --result FILE or --unknown REASON.")
    try:
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        observation = read_shell_observation(result) if result is not None else {"unknown": unknown}
        if darwin := find_darwin_recording(turn_id, include_interactive=True, journal=journal, workspace=workspace):
            receipt = asyncio.run(darwin.resolve_shell(UUID(effect).hex, at, observation))
        else:
            sequence = int(effect)
            if sequence < 1:
                raise ValueError("Use a positive Lite effect sequence.")
            receipt = record_shell_observation(CodingReceipts(journal, workspace, turn_id), sequence, at, observation)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt))


@app.command("archive")
def archive(
    ctx: typer.Context,
    turn_id: str,
    session: str = typer.Option(..., "--session", help="Parent session from the recorded turn."),
    at: int = typer.Option(..., "--at", min=1, help="Reviewed through_seq. Reuse it on retry."),
) -> None:
    """Archive an interrupted turn and continue from its verified conversation."""
    from wairu.sessions.coding_archive import archive_turn

    try:
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id, parent=session)
        result = asyncio.run(archive_turn(turn, at, (ctx.obj or {}).get("config_path")))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command("handoff")
def handoff(
    ctx: typer.Context,
    turn_id: str,
    session: str = typer.Option(..., "--session", help="Parent session from the recorded turn."),
    keep_recent: int = typer.Option(
        DEFAULT_KEEP_RECENT, "--keep-recent", min=1, help="Minimum number of recent messages outside the handoff.",
    ),
    commit: str | None = typer.Option(None, "--commit", help="Commit the exact reviewed proposal ID."),
    summarize: bool = typer.Option(False, "--summarize", help="Ask the configured summary route once for a draft."),
    focus: str | None = typer.Option(None, "--focus", help="Prioritize these details in a reviewed model draft."),
    offload_images: bool = typer.Option(False, "--offload-images", help="Reference older saved inline images in the cut."),
    budget: str | None = typer.Option(None, "--budget", help="Charge the draft to this existing workspace budget."),
) -> None:
    """Preview a private conversation handoff, or commit the exact reviewed text."""
    from wairu.sessions.handoff_summary import validate_summary_focus

    summarize = summarize or focus is not None
    if summarize and commit:
        raise typer.BadParameter("Request a summary first, then use --commit by itself")
    if budget and not summarize:
        raise typer.BadParameter("--budget requires --summarize or --focus")
    app_config = ctx.obj or {}
    route = None
    if summarize:
        settings = app_config.get("early_config", {}).get("wairu", {}).get("compaction")
        route = settings.get("summary_route") if isinstance(settings, dict) else None
        if not isinstance(route, str) or not route.strip():
            raise typer.BadParameter("Set wairu.compaction.summary_route to a configured instance and model")
    try:
        validate_summary_focus(focus)
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn_id, parent=session)
        result = asyncio.run(review_handoff(
            turn, keep_recent, commit, app_config.get("config_path"), summary_route=route, budget=budget,
            offload_images=offload_images, summary_focus=focus,
        ))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True))
