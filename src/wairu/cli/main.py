# src/wairu/cli/main.py
"""
Wairu CLI Main Entry Point

This module provides the main Typer application and CLI entry point.
It registers all command groups and handles global options.

Usage:
    wairu [OPTIONS] COMMAND [ARGS]...

Commands:
    run      Start interactive REPL mode (default)
    fly      Start autonomous operation with a goal
    daemon   Manage daemon mode
    status   Show system status
    goal     Manage goals
    plugin   Manage plugins
    config   Configuration management
"""

import logging
import os
import sqlite3
import sys
from contextlib import nullcontext
from io import TextIOWrapper
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.text import Text

from wairu import __version__
from wairu.cli.commands.artifact_options import artifact_app
from wairu.cli.commands.auth import auth_app
from wairu.cli.commands.budget import app as budget_app
from wairu.cli.commands.council import app as council_app
from wairu.cli.commands.goal_waiver import app as goal_waiver_app
from wairu.cli.commands.index import index_app
from wairu.cli.commands.jobs import jobs_app
from wairu.cli.commands.model import model_app
from wairu.cli.commands.persona import app as persona_app
from wairu.cli.commands.session import app as session_app
from wairu.cli.commands.spec import app as spec_app
from wairu.cli.commands.swarm import app as swarm_app
from wairu.cli.commands.turn import app as turn_app
from wairu.cli.commands.workflow import app as workflow_app
from wairu.cli.commands.worktree import app as worktree_app
from wairu.config import get_user_data_dir
from wairu.exceptions import GrimoireStartupError, WairuError
from wairu.sessions.local_process import MAX_OUTPUT_TAIL_LINES


def _silence_third_party_progress_bars() -> None:
    """Silence embedding-model progress bars/warnings that otherwise bleed into
    the interactive REPL and fly output ("Loading weights"/"Batches" tqdm bars
    from huggingface/sentence-transformers pulled in by semantic context
    synthesis).  Read at model-load time (runtime), so setting them when this
    module imports is early enough.  Wairu's own progress is rich-based, never
    tqdm, so this is safe; ``setdefault`` lets a user re-enable via the env.
    """
    for var, val in (
        ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
        ("TQDM_DISABLE", "1"),
        ("TOKENIZERS_PARALLELISM", "false"),
        ("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1"),
    ):
        os.environ.setdefault(var, val)

    # sentence-transformers' encode() passes show_progress_bar=True EXPLICITLY
    # (the "Batches" bar), i.e. disable=False, which overrides both TQDM_DISABLE
    # and a partialmethod default — so wrap tqdm.__init__ to FORCE disable=True
    # regardless of the caller, unless the user re-enabled bars via TQDM_DISABLE=0.
    if os.environ.get("TQDM_DISABLE") not in (None, "", "0", "false", "False"):
        try:
            import tqdm as _tqdm

            _orig_tqdm_init = _tqdm.std.tqdm.__init__

            def _forced_disable_init(self: Any, *args: Any, **kwargs: Any) -> None:
                kwargs["disable"] = True
                _orig_tqdm_init(self, *args, **kwargs)

            _tqdm.std.tqdm.__init__ = _forced_disable_init  # type: ignore[assignment]
        except Exception:  # pragma: no cover - defensive; tqdm shape may vary
            pass


_silence_third_party_progress_bars()

# Initialize Typer app with rich help formatting
app = typer.Typer(
    name="wairu",
    help="General-purpose AI agent harness for software development, research and multi-model discussion.",
    add_completion=True,
    no_args_is_help=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)

app.add_typer(artifact_app, name="artifact")
app.add_typer(auth_app, name="auth")
app.add_typer(budget_app, name="budget")
app.add_typer(council_app, name="council")
app.add_typer(goal_waiver_app, name="goal-waiver")
app.add_typer(index_app, name="index")
app.add_typer(jobs_app, name="jobs")
app.add_typer(model_app, name="model")
app.add_typer(persona_app, name="persona")
app.add_typer(session_app, name="session")
app.add_typer(spec_app, name="spec")
app.add_typer(swarm_app, name="swarm")
app.add_typer(turn_app, name="turn")
app.add_typer(workflow_app, name="workflow")
app.add_typer(worktree_app, name="worktree")

# Rich console for output
console = Console()

# Configure logging
logger = logging.getLogger("wairu")


def version_callback(value: bool) -> None:
    """Display version information and exit."""
    if value:
        console.print(f"[bold blue]wairu[/bold blue] version [green]{__version__}[/green]")
        console.print("[dim]Powered by llmcore's Darwin cognitive cycle[/dim]")
        raise typer.Exit()


def _load_toml_config(config_path: Optional[Path]) -> dict[str, Any]:
    from wairu.config.resolver import resolve_config

    return resolve_config(config_path).values


def configure_logging(
    verbose: bool,
    debug: bool,
    config_path: Optional[Path] = None,
    *,
    effective_config: dict[str, Any] | None = None,
) -> None:
    """
    Configure logging based on CLI flags and config file.

    Diagnostic logs go to ``wairu/logs/wairu.log`` under the effective
    XDG data home. If that file cannot be opened, stderr reports the
    failure and the command continues. ``--verbose`` adds INFO-level
    console logging and ``--debug`` adds DEBUG-level console logging.

    Priority (highest to lowest):
    1. --debug flag (DEBUG level)
    2. --verbose flag (INFO level)
    3. Config file logging.level or wairu.log_level
    4. Default (WARNING level)

    Also suppresses noisy third-party loggers.
    """
    # Load config file if provided
    config = effective_config if effective_config is not None else _load_toml_config(config_path)
    wairu_config = config.get("wairu", {})
    logging_config = config.get("logging", {})
    if not isinstance(logging_config, dict):
        logging_config = {}
    level_names = logging.getLevelNamesMapping()

    # Determine log level (CLI flags take precedence)
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        # Read from config
        level_str = logging_config.get("level")
        if not level_str and isinstance(wairu_config, dict):
            level_str = wairu_config.get("log_level")
        level = logging.WARNING
        if isinstance(level_str, str):
            level = level_names.get(level_str.upper(), level)

    log_file = get_user_data_dir() / "logs" / "wairu.log"
    file_handler: logging.Handler
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
    except OSError as exc:
        file_handler = logging.NullHandler()
        detail = exc.strerror or str(exc)
        typer.echo(f"Warning: could not open the Wairu diagnostic log at {log_file}. {detail}", err=True)
    else:
        file_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(file_fmt))

    # ── Root logger: file only by default ────────────────────────
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # allow everything through root
    # Remove any existing handlers (basicConfig leftovers)
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.addHandler(file_handler)

    # ── Console handler (only with --verbose / --debug) ──────────
    if verbose or debug:
        console_fmt = (
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            if debug
            else "%(levelname)s: %(message)s"
        )
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(logging.Formatter(console_fmt))
        root.addHandler(console_handler)

    # Suppress noisy loggers (always at least WARNING unless debug mode)
    noisy_loggers = [
        "asyncio",
        "wairu",
        "wairu.sessions",
        "wairu.sessions.manager",
        "wairu.plugins",
        "wairu.plugins.registry",
        "wairu.solvers",
        "llmcore",
        "llmcore.providers",
        "llmcore.providers.manager",
        "llmcore.storage",
        "llmcore.storage.manager",
        "llmcore.api",
        "httpx",
        "httpcore",
        "httpx2",
        "httpcore2",
        "openai",
        "anthropic",
        "google",
        "google.genai",
        "aiosqlite",
        "chromadb",
        "urllib3",
        "confy",
    ]

    min_level = logging.DEBUG if debug else max(level, logging.WARNING)
    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(min_level)

    # Apply component-specific levels from config
    components = logging_config.get("components", {})
    if isinstance(components, dict):
        for component, level_str in components.items():
            if isinstance(level_str, str):
                logging.getLogger(component).setLevel(level_names.get(level_str.upper(), logging.WARNING))
    # Confy's loader can log raw file and environment values, including secrets.
    logging.getLogger("confy.loader").disabled = True


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to configuration file.",
        envvar="WAIRU_CONFIG",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-V",
        help="Enable verbose output.",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        help="Enable debug output.",
    ),
    print_prompt: Optional[str] = typer.Option(
        None,
        "--print",
        "-p",
        help=(
            "Headless mode: run ONE agentic turn with PROMPT and exit. "
            "Use '-' to read the prompt from stdin; piped stdin is appended "
            "to a literal prompt."
        ),
    ),
    preview_context: bool = typer.Option(
        False, "--preview-context", help="Preview the opening Lite context for --print without sending it.",
    ),
    context_text: bool = typer.Option(
        False, "--context-text", help="Include prepared message excerpts in --preview-context.",
    ),
    record_turn: bool = typer.Option(
        False, "--record-turn", help="Record a recoverable headless coding turn and print its ID on stderr."
    ),
    pin_task: bool = typer.Option(False, "--pin-task", help="Keep the initial headless task in later native requests."),
    allow_steering: bool = typer.Option(False, "--allow-steering", help="Accept operator corrections during a recorded headless turn."),
    review_tools: bool = typer.Option(False, "--review-tools", help="Wait for an exact review of headless tool calls that require approval."),
    review_only: Optional[str] = typer.Option(
        None, "--review-only", metavar="TOOL[,TOOL...]",
        help=(
            "With --review-tools, limit manual review to these approval-gated tools; ungated and already"
            " auto-approved tools stay eligible. Named tools still require review."
        ),
    ),
    tool_scope: str | None = typer.Option(
        None, "--tool-scope", metavar="TOOL[,TOOL...]",
        help="Limit visible and callable tools for a recorded headless Lite or Darwin turn.",
    ),
    allow_questions: bool = typer.Option(False, "--allow-questions", help="Let a recorded headless turn ask blocking questions."),
    swarm: bool = typer.Option(False, "--swarm", help="Expose an independent Swarm to a new recorded prompt."),
    swarm_readers: str | None = typer.Option(
        None, "--swarm-readers", metavar="TOOL[,TOOL...]",
        help="Grant exact workspace readers to Swarm workers independently of the parent tool scope.",
    ),
    swarm_require_reads: bool = typer.Option(
        False, "--swarm-require-reads", help="Require an observed numbered source read for each fresh Swarm assignment.",
    ),
    swarm_nested_reviewers: int | None = typer.Option(
        None, "--swarm-nested-reviewers", metavar="N", help="Grant this many nested read-only reviewers per approved Swarm tree.",
    ),
    swarm_nested_depth: int | None = typer.Option(
        None, "--swarm-nested-depth", metavar="N", help="Set the maximum number of delegation levels below a root reviewer.",
    ),
    swarm_require_nested_reads: bool = typer.Option(
        False, "--swarm-require-nested-reads", help="Require pinned numbered source ranges for each nested reviewer.",
    ),
    swarm_max_batches: int | None = typer.Option(
        None, "--swarm-max-batches", min=0, help="Cap new batches in this recorded turn. Zero means unlimited.",
    ),
    swarm_worktree: list[str] = typer.Option(
        [], "--swarm-worktree", metavar="ASSIGNMENT", help="Grant a managed checkout to the headless Swarm. Repeat for more workers.",
    ),
    swarm_worker_engine: str | None = typer.Option(
        None, "--swarm-worker-engine", metavar="ENGINE", help="Allow Darwin for managed writers alongside the default Lite engine.",
    ),
    swarm_require_edit: list[str] = typer.Option(
        [], "--swarm-require-edit", metavar="ASSIGNMENT", help="Require a native edit when the Swarm uses this granted checkout.",
    ),
    swarm_require_edit_path: list[str] = typer.Option(
        [], "--swarm-require-edit-path", metavar="ASSIGNMENT=PATH",
        help="Require a verified edit to this file when the Swarm uses the granted checkout. Repeat for more files.",
    ),
    swarm_role: list[str] = typer.Option(
        [], "--swarm-role", metavar="ROLE[@SHA256]", help="Grant a versioned Grimoire role or persona to the headless Swarm.",
    ),
    swarm_route: str | None = typer.Option(
        None, "--swarm-route", metavar="INSTANCE:MODEL[?effort=LEVEL]|pool:NAME",
        help="Pin the reviewer model or budgeted pool for a new headless Darwin Swarm.",
    ),
    swarm_budget: str | None = typer.Option(
        None, "--swarm-budget", metavar="ID", help="Meter headless Darwin reviewers against a separate workspace budget.",
    ),
    council_preset: str | None = typer.Option(
        None, "--council-preset", metavar="PRESET", help="Expose a private Council preset to a recorded headless prompt.",
    ),
    council_budget: str | None = typer.Option(
        None, "--council-budget", metavar="ID", help="Use a separate workspace budget for the headless private Council.",
    ),
    swarm_retry: str | None = typer.Option(
        None, "--swarm-retry", metavar="SELECTION",
        help="Recover a headless Swarm with BATCH --generation G and optional --member or --retry-unknown-member flags. "
             "Use BATCH for an unopened Darwin batch or to reattach an admitted Darwin recovery.",
    ),
    budget: str | None = typer.Option(
        None, "--budget", help="Workspace spending limit for a new recorded headless coding turn.",
    ),
    pool: str | None = typer.Option(
        None, "--pool", help="Explicit llmcore pool for a new budgeted recorded coding turn.",
    ),
    resume_turn: Optional[str] = typer.Option(
        None, "--resume-turn", help="Continue a recorded coding turn by ID in the same workspace."
    ),
    retry_provider_at: int | None = typer.Option(
        None, "--retry-provider-at", min=1, metavar="CURSOR",
        help="With --resume-turn, authorize one provider resend at the reviewed journal cursor.",
    ),
    retry_read_timeout: int | None = typer.Option(
        None, "--retry-read-timeout", min=1, max=2**31 - 1, metavar="SECONDS",
        help="Override the provider read timeout for this authorized resend on a supported route.",
    ),
    continue_session: bool = typer.Option(
        False, "--continue", help="Reopen the latest recorded conversation in this workspace.",
    ),
    resume_session: str | None = typer.Option(
        None, "--resume", "--session", "-S", metavar="SESSION_ID",
        help="Reopen a recorded conversation by its session ID in this workspace.",
    ),
    trace_file: Optional[Path] = typer.Option(
        None, "--trace-file", help="Record a private metadata trace for a headless lite run."
    ),
    trace_context: bool = typer.Option(
        False, "--trace-context", help="Include private context and tool comparison evidence."
    ),
    trace_draft: bool = typer.Option(
        False, "--trace-draft", help="Compare a new Lite turn's local draft with recorded adapter inputs."
    ),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes.",
    ),
    trace_workers: bool = typer.Option(
        False, "--trace-workers", help="Capture each recorded headless swarm worker alongside --trace-file.",
    ),
    trace_worker_http_bodies: int | None = typer.Option(
        None, "--trace-worker-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private swarm worker HTTP bodies for this many minutes.",
    ),
    trace_council: bool = typer.Option(
        False, "--trace-council", help="Capture each private headless Council alongside --trace-file.",
    ),
    output_format: str = typer.Option(
        "text",
        "--output-format",
        help="Headless output format: text, json, or versioned jsonl.",
    ),
    response_schema: Optional[Path] = typer.Option(
        None, "--response-schema", help="Validate a headless Lite or Darwin answer against this local JSON Schema.",
    ),
    require_check: str | None = typer.Option(
        None, "--require-check", metavar="COMMAND",
        help="Require a successful local shell exit for this command. Lite records it. Darwin runs it before publishing.",
    ),
    repair_attempts: int | None = typer.Option(
        None, "--repair-attempts", min=0, metavar="COUNT",
        help="Automatically repair an eligible failed headless Lite check up to COUNT times.",
    ),
    require_edit: list[str] = typer.Option(
        [], "--require-edit", metavar="PATH", help="Require a settled native edit to this workspace file. Repeat for each file.",
    ),
    require_findings: Path | None = typer.Option(
        None, "--require-findings", metavar="MANIFEST",
        help="Require cited findings from observed source feedback in a recorded headless Lite or Darwin turn.",
    ),
    findings_repairs: int | None = typer.Option(
        None, "--findings-repairs", min=0, help="Maximum answer corrections for --require-findings. Use 0 to grade once.",
    ),
    findings_from_swarm: bool | None = typer.Option(
        None, "--findings-from-swarm/--no-findings-from-swarm",
        help="Use checked Swarm source reads as evidence for new recorded headless Darwin findings.",
    ),
    reserve_check_round: bool = typer.Option(
        False, "--reserve-check-round", help="Keep the final tool round for --require-check in a new Lite turn.",
    ),
    check_tail_lines: int | None = typer.Option(
        None, "--check-tail-lines", min=1, max=MAX_OUTPUT_TAIL_LINES, help="Keep this many final lines per verifier output stream.",
    ),
    check_timeout: int | None = typer.Option(
        None, "--check-timeout", metavar="SECONDS",
        help="Pin the required check's run_command timeout in whole seconds.",
    ),
    allowed_tools: Optional[str] = typer.Option(
        None,
        "--allowed-tools",
        help="Headless mode: comma-separated tool names to auto-approve.",
    ),
    permission_mode: str | None = typer.Option(
        None,
        "--permission-mode",
        help="Headless approval policy: default, allow-low, deny-all, or approve-all.",
    ),
    image: Optional[str] = typer.Option(
        None,
        "--image",
        help="Headless mode: attach a local image to the prompt (needs a vision model).",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        help="Configured LLM provider instance.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model ID or INSTANCE:MODEL.",
    ),
    effort: str | None = typer.Option(
        None, "--effort", help="Reasoning effort for a new direct model route.",
    ),
    route: str | None = typer.Option(None, "--route", metavar="NAME", help="Launch with a route saved by /model save NAME."),
    key_from_dotenv: tuple[Path, str] | None = typer.Option(
        None, "--key-from-dotenv", metavar="FILE VARIABLE",
        help="Use one literal dotenv value as the selected provider's key for this launch.",
    ),
    max_tool_rounds: int | None = typer.Option(
        None, "--max-tool-rounds", min=0, metavar="N", help="Limit tool-capable steps for new Lite turns. Zero disables tools.",
    ),
    tool_schema_budget: int | None = typer.Option(
        None, "--tool-schema-budget", min=0, metavar="TOKENS",
        help="Limit estimated tool schema tokens for new Lite turns. Zero uses the regular catalog.",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Headless execution engine: lite (default), darwin, or auto.",
    ),
) -> None:
    """
    Wairu connects models and tools for software development, research and discussion.

    [bold]Interactive Mode[/bold] (default):
        wairu run

    [bold]Autonomous Mode[/bold]:
        wairu fly "Your goal here"

    [bold]Headless Mode[/bold] (one turn, then exit):
        wairu -p "Your prompt" --output-format json

    [bold]Background Daemon[/bold]:
        wairu daemon start
    """
    # Configure logging early, BEFORE any llmcore imports
    # This must happen first to suppress provider init messages
    early_config = _load_toml_config(config)
    configure_logging(verbose, debug, config_path=config, effective_config=early_config)

    # Store global options in context for subcommands
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config
    ctx.obj["verbose"] = verbose
    ctx.obj["debug"] = debug

    # Also store loaded config to avoid re-loading
    ctx.obj["early_config"] = early_config

    if continue_session and resume_session is not None:
        raise typer.BadParameter("Use either --continue or --resume.")
    if continue_session or resume_session is not None:
        if any(value is not None for value in (ctx.invoked_subcommand, print_prompt, resume_turn)):
            selector = "--continue" if continue_session else "--resume SESSION_ID"
            raise typer.BadParameter(f"Use wairu {selector} on its own, or wairu run {selector} with run options.")

    if effort is not None and ctx.invoked_subcommand is not None:
        raise typer.BadParameter("Place --effort after the run subcommand, or use it with --print.")
    if route is not None and ctx.invoked_subcommand is not None:
        raise typer.BadParameter("Place --route after the run subcommand, or use it with --print.")
    if key_from_dotenv is not None and ctx.invoked_subcommand is not None:
        raise typer.BadParameter("Place --key-from-dotenv after the run subcommand, or use it without a subcommand.")
    if key_from_dotenv is not None and preview_context:
        raise typer.BadParameter("Omit --key-from-dotenv for context previews.")
    if max_tool_rounds is not None and ctx.invoked_subcommand is not None:
        raise typer.BadParameter("Place --max-tool-rounds after the run subcommand, or use it with --print.")
    if tool_schema_budget is not None and ctx.invoked_subcommand is not None:
        raise typer.BadParameter("Place --tool-schema-budget after the run subcommand, or use it with --print.")

    if require_check is not None:
        if ctx.invoked_subcommand is not None:
            raise typer.BadParameter("Place --require-check after the run subcommand, or use it with --print.")
    if repair_attempts is not None and (ctx.invoked_subcommand is not None or (print_prompt is None and resume_turn is None)):
        raise typer.BadParameter("Use --repair-attempts with --print or --resume-turn.")
    if require_edit:
        if ctx.invoked_subcommand is not None:
            raise typer.BadParameter("Place --require-edit after the run subcommand, or use it with --print.")
        record_turn |= print_prompt is not None
    if require_findings is not None:
        if ctx.invoked_subcommand is not None or (print_prompt is None and resume_turn is None):
            raise typer.BadParameter("Use --require-findings with --print or --resume-turn.")
        record_turn |= print_prompt is not None
    if findings_repairs is not None and (ctx.invoked_subcommand is not None
            or (resume_turn is None and (require_findings is None or print_prompt is None))):
        raise typer.BadParameter("Use --findings-repairs with --require-findings or --resume-turn.")
    if findings_from_swarm is not None and (ctx.invoked_subcommand is not None or print_prompt is None
                                           or resume_turn is not None or require_findings is None):
        raise typer.BadParameter("Set --findings-from-swarm on a new Darwin --print with --require-findings.")
    # On --resume-turn these three become assertions of the exact values saved
    # in the recorded turn opening; print_command compares them after load.
    if reserve_check_round and (preview_context or (resume_turn is None and require_check is None)):
        raise typer.BadParameter(
            "Use --reserve-check-round with --require-check for new Lite turns, or with --resume-turn to assert the recorded value."
        )
    if check_tail_lines is not None and resume_turn is None and require_check is None:
        raise typer.BadParameter(
            "Use --check-tail-lines with --require-check, or with --resume-turn to assert the recorded value."
        )
    if check_timeout is not None and (
        resume_turn is None and (require_check is None or print_prompt is None)
    ):
        raise typer.BadParameter(
            "Use --check-timeout with --require-check, or with --resume-turn to assert the recorded value."
        )

    # Headless one-shot mode (F11): wairu -p "PROMPT" [--output-format json]
    if swarm and print_prompt is None:
        raise typer.BadParameter("--swarm requires a new --print prompt.")
    if (swarm_worktree or swarm_require_edit or swarm_require_edit_path or swarm_worker_engine is not None or swarm_role) and (
        not swarm or resume_turn is not None
    ):
        raise typer.BadParameter("Use Swarm grants with --swarm on a new --print prompt.")
    if swarm_worker_engine not in (None, "lite", "darwin"):
        raise typer.BadParameter("Choose lite or darwin for --swarm-worker-engine.")
    if swarm_worker_engine == "darwin" and not swarm_worktree:
        raise typer.BadParameter("Grant a managed checkout with --swarm-worktree ASSIGNMENT to allow Darwin writers.")
    if (swarm_route is not None or swarm_budget is not None) and not swarm:
        raise typer.BadParameter("--swarm-route and --swarm-budget require --swarm on a new Darwin prompt.")
    if council_budget is not None and council_preset is None:
        raise typer.BadParameter("--council-budget requires --council-preset.")
    if council_preset is not None and (print_prompt is None or (council_budget is None and budget is None)):
        raise typer.BadParameter("--council-preset requires a new --print prompt and --council-budget or --budget.")
    if swarm_retry is not None and resume_turn is None:
        raise typer.BadParameter("--swarm-retry requires --resume-turn.")
    if retry_provider_at is not None and resume_turn is None:
        raise typer.BadParameter("--retry-provider-at requires --resume-turn.")
    if retry_read_timeout is not None and retry_provider_at is None:
        raise typer.BadParameter("--retry-read-timeout requires --retry-provider-at.")
    if preview_context and (print_prompt is None or resume_turn is not None or trace_file is not None):
        raise typer.BadParameter("Use --preview-context with a new --print prompt, without --trace-file.")
    if context_text and not preview_context:
        raise typer.BadParameter("--context-text requires --preview-context.")
    if pin_task and (print_prompt is None or resume_turn is not None):
        raise typer.BadParameter("--pin-task requires a new --print prompt.")
    if allow_steering and (print_prompt is None or resume_turn is not None):
        raise typer.BadParameter("--allow-steering requires a new --print prompt.")
    # --review-tools/--review-only also work on --resume-turn as assertions of
    # the recorded review profile; print_command rejects a claiming mismatch.
    if review_tools and print_prompt is None and resume_turn is None:
        raise typer.BadParameter(
            "--review-tools requires a new --print prompt, or --resume-turn to assert the recorded review settings."
        )
    if review_only is not None:
        if not review_tools:
            raise typer.BadParameter("--review-only requires --review-tools.")
        if print_prompt is None and resume_turn is None:
            raise typer.BadParameter(
                "--review-only requires a new --print prompt, or --resume-turn to assert the recorded review scope."
            )
        if not review_only.strip() or any(not part.strip() for part in review_only.split(",")):
            raise typer.BadParameter("--review-only requires nonblank comma-separated tool names.")
    if tool_scope is not None and print_prompt is None and resume_turn is None:
        raise typer.BadParameter("--tool-scope requires --print or --resume-turn.")
    if swarm_readers is not None and resume_turn is None and (print_prompt is None or not swarm):
        raise typer.BadParameter("--swarm-readers requires --swarm on a new --print prompt or --resume-turn.")
    if swarm_require_reads and (print_prompt is None or not swarm or resume_turn is not None):
        raise typer.BadParameter("--swarm-require-reads requires --swarm on a new --print prompt.")
    if (swarm_nested_depth is not None or swarm_require_nested_reads) and swarm_nested_reviewers is None:
        raise typer.BadParameter("--swarm-nested-depth and --swarm-require-nested-reads require --swarm-nested-reviewers.")
    if swarm_nested_reviewers is not None and (print_prompt is None or not swarm or resume_turn is not None):
        raise typer.BadParameter("--swarm-nested-reviewers requires --swarm on a new --print prompt.")
    if swarm_max_batches is not None and (print_prompt is None or not swarm or resume_turn is not None):
        raise typer.BadParameter("--swarm-max-batches requires --swarm on a new --print prompt.")
    if allow_questions and (print_prompt is None or resume_turn is not None):
        raise typer.BadParameter("--allow-questions requires a new headless turn with -p")
    if trace_draft and (print_prompt is None or resume_turn is not None or preview_context or trace_file is None):
        raise typer.BadParameter("--trace-draft requires a new Lite --print prompt and --trace-file.")
    # A resume never opens a new recorded turn; review assertions only compare
    # against the saved opening, so they must not flip record_turn on.
    record_turn |= resume_turn is None and (
        swarm or council_preset is not None or pin_task or allow_steering or review_tools or allow_questions or trace_draft
    )
    if record_turn and print_prompt is None:
        raise typer.BadParameter("--record-turn requires --print.")
    if budget is not None and (not (record_turn or (require_check is not None and print_prompt is not None))
                              or resume_turn is not None):
        raise typer.BadParameter("--budget requires a new --record-turn.")
    if pool is not None and (budget is None or provider is not None or model is not None):
        raise typer.BadParameter("--pool requires --budget and selects the route for this recorded turn.")
    if resume_turn is not None and print_prompt is not None:
        raise typer.BadParameter("--resume-turn takes its prompt from the journal.")
    if response_schema is not None and print_prompt is None and resume_turn is None:
        raise typer.BadParameter("--response-schema requires --print or --resume-turn.")
    if trace_file and print_prompt is None and resume_turn is None:
        raise typer.BadParameter("--trace-file requires --print.")
    if trace_context and trace_file is None:
        raise typer.BadParameter("--trace-context requires --trace-file.")
    if trace_http and trace_file is None:
        raise typer.BadParameter("--trace-http requires --trace-file.")
    if trace_http_bodies is not None and trace_file is None:
        raise typer.BadParameter("--trace-http-bodies requires --trace-file.")
    if trace_workers or trace_worker_http_bodies is not None:
        if trace_file is None:
            raise typer.BadParameter("Headless worker tracing requires --trace-file.")
        if not swarm and resume_turn is None:
            raise typer.BadParameter("Headless worker tracing requires --swarm or --resume-turn.")
    if trace_council and (trace_file is None or (council_preset is None and resume_turn is None)):
        raise typer.BadParameter("--trace-council requires --trace-file and a recorded private Council grant.")
    if print_prompt is not None or resume_turn is not None:
        if ctx.invoked_subcommand is not None:
            if output_format == "jsonl":
                print("Error: --print/-p cannot be combined with a subcommand", file=sys.stderr)
            else:
                console.print("[red]Error:[/red] --print/-p cannot be combined with a subcommand")
            raise typer.Exit(1)

        from wairu.cli.commands.print_cmd import print_command
        from wairu.cli.headless_jsonl import jsonl_stdout

        options = dict(
            prompt=print_prompt or "",
            **({"preview_context": True, "context_text": context_text} if preview_context else {}),
            **({"record_turn": True} if record_turn else {}),
            **({"pin_task": True} if pin_task else {}),
            **({"allow_steering": True} if allow_steering else {}),
            **({"review_tools": True} if review_tools else {}),
            **({"review_only": review_only} if review_only is not None else {}),
            **({"tool_scope": tool_scope} if tool_scope is not None else {}),
            **({"allow_questions": True} if allow_questions else {}),
            **({"swarm": True} if swarm else {}),
            **({"swarm_readers": swarm_readers} if swarm_readers is not None else {}),
            **({"swarm_require_reads": True} if swarm_require_reads else {}),
            **({"swarm_nested_reviewers": swarm_nested_reviewers} if swarm_nested_reviewers is not None else {}),
            **({"swarm_nested_depth": swarm_nested_depth} if swarm_nested_depth is not None else {}),
            **({"swarm_require_nested_reads": True} if swarm_require_nested_reads else {}),
            **({"swarm_max_batches": swarm_max_batches} if swarm_max_batches is not None else {}),
            **({"swarm_worktrees": swarm_worktree} if swarm_worktree else {}),
            **({"swarm_worker_engine": swarm_worker_engine} if swarm_worker_engine is not None else {}),
            **({"swarm_required_edits": swarm_require_edit} if swarm_require_edit else {}),
            **({"swarm_required_edit_paths": swarm_require_edit_path} if swarm_require_edit_path else {}),
            **({"swarm_roles": swarm_role} if swarm_role else {}),
            **({"swarm_route": swarm_route} if swarm_route is not None else {}),
            **({"swarm_budget": swarm_budget} if swarm_budget is not None else {}),
            **({"council_preset": council_preset} if council_preset is not None else {}),
            **({"council_budget": council_budget} if council_budget is not None else {}),
            **({"swarm_retry": swarm_retry} if swarm_retry is not None else {}),
            **({"scoped_instructions_default": True} if ctx.obj.get("next_profile") else {}),
            **({"batch_reads_default": True} if ctx.obj.get("next_profile") else {}),
            **({"resume_turn": resume_turn} if resume_turn is not None else {}),
            **({"retry_provider_at": retry_provider_at} if retry_provider_at is not None else {}),
            **({"retry_read_timeout": retry_read_timeout} if retry_read_timeout is not None else {}),
            **({"budget": budget} if budget is not None else {}),
            **({"pool": pool} if pool is not None else {}),
            config=config,
            provider=provider,
            model=model,
            **({"effort": effort} if effort is not None else {}),
            **({"route": route} if route is not None else {}),
            **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
            **({"tool_round_limit": max_tool_rounds} if max_tool_rounds is not None else {}),
            **({"tool_schema_budget_override": tool_schema_budget} if tool_schema_budget is not None else {}),
            output_format=output_format,
            **({"response_schema_path": response_schema} if response_schema is not None else {}),
            **({"require_check": require_check} if require_check is not None else {}),
            **({"require_edit": require_edit} if require_edit else {}),
            **({"require_findings_path": require_findings} if require_findings is not None else {}),
            **({"findings_repairs": findings_repairs} if findings_repairs is not None else {}),
            **({"findings_from_swarm": findings_from_swarm} if findings_from_swarm is not None else {}),
            **({"reserve_check_round": True} if reserve_check_round else {}),
            **({"check_tail_lines": check_tail_lines} if check_tail_lines is not None else {}),
            **({"check_timeout": check_timeout} if check_timeout is not None else {}),
            allowed_tools=allowed_tools,
            permission_mode=permission_mode,
            image=image,
            engine=engine,
            early_config=ctx.obj["early_config"],
            **({"trace_file": trace_file} if trace_file else {}),
            **({"trace_context": True} if trace_context else {}),
            **({"trace_draft": True} if trace_draft else {}),
            **({"trace_http": True} if trace_http else {}),
            **({"trace_http_bodies": trace_http_bodies} if trace_http_bodies is not None else {}),
            **({"trace_workers": True} if trace_workers else {}),
            **({"trace_worker_http_bodies": trace_worker_http_bodies} if trace_worker_http_bodies is not None else {}),
            **({"trace_council": True} if trace_council else {}),
        )
        from wairu.cli.headless_repair import run_automatic_repair

        try:
            automatic = run_automatic_repair(print_command, options, repair_attempts)
        except (ValueError, OSError, sqlite3.Error) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if automatic is not None:
            raise typer.Exit(automatic)
        with jsonl_stdout() if output_format == "jsonl" else nullcontext() as stream:
            if stream:
                code = stream.run(print_command, resume=resume_turn is not None, **options)
            else:
                code = print_command(**options)
            raise typer.Exit(code)

    # If no command specified, default to 'run'
    if ctx.invoked_subcommand is None:
        # Import here to avoid circular imports
        from wairu.cli.commands.run import run_command

        next_profile = ctx.obj.get("next_profile", False)
        run_command(
            config=config,
            provider=provider,
            model=model,
            session=None,
            tui=None,
            early_config=ctx.obj["early_config"],
            **({"next_profile": True} if next_profile else {}),
            **({"engine": engine} if engine is not None or next_profile else {}),
            **({"effort": effort} if effort is not None else {}),
            **({"route": route} if route is not None else {}),
            **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
            **({"tool_round_limit": max_tool_rounds} if max_tool_rounds is not None else {}),
            **({"tool_schema_budget_override": tool_schema_budget} if tool_schema_budget is not None else {}),
            **({"required_check": require_check} if require_check is not None else {}),
            **({"require_edit": require_edit} if require_edit else {}),
            **({"reserve_check_round": True} if reserve_check_round else {}),
            **({"check_tail_lines": check_tail_lines} if check_tail_lines is not None else {}),
            **({"continue_session": True} if continue_session else {}),
            **({"resume_session": resume_session} if resume_session is not None else {}),
        )


# Import and register command groups
# Note: Commands are registered via add_typer or @app.command()


@app.command(name="lsp")
def lsp_command(
    ctx: typer.Context,
    operation: str = typer.Argument(help="definition, references, implementation, hover, symbols, or diagnostics"),
    file_path: str = typer.Argument(help="File inside the current workspace."),
    line: int | None = typer.Argument(None, help="One-based line for a positional query."),
    character: int | None = typer.Argument(None, help="One-based UTF-16 character for a positional query."),
    expected_revision: str = typer.Option("", "--expected-revision", help="Exact SHA-256 revision of the document."),
) -> None:
    """Query a configured local language server and print JSON."""
    import asyncio
    import json

    from wairu.plugins.builtin.lsp import query_disk_lsp

    effective = (ctx.obj or {}).get("early_config", {})
    settings = effective.get("wairu", {}).get("plugins")

    try:
        result = asyncio.run(query_disk_lsp(settings, operation, file_path, line, character, expected_revision))
    except (OSError, ValueError) as exc:
        result = {"error": str(exc), "code": "invalid_configuration"}
    typer.echo(json.dumps(result, ensure_ascii=False))
    if "error" in result:
        raise typer.Exit(1)


@app.command(name="trace")
def trace(
    ctx: typer.Context,
    action: str,
    path: Path | None = typer.Argument(None, exists=True, dir_okay=False),
    left: str | None = typer.Argument(None, help="Attempt selector, effect journal sequence, or second timeline capture."),
    right: str | None = typer.Argument(None, help="Second comparison attempt, third timeline capture, generation instance, or note claim."),
    more: list[Path] = typer.Argument(None, help="Additional capture paths for find, timeline or metrics."),
    tree: bool = typer.Option(False, "--tree", help="Render the trace or comparison as text."),
    sources: bool = typer.Option(False, "--sources", help="Verify Council inputs against the recorded workspace admission."),
    host_step: bool = typer.Option(False, "--host", help="Show the linked host attempt and recorded tool outcomes for wire-response."),
    profile: str | None = typer.Option(None, "--profile", help="Export profile. Defaults to shareable."),
    output: Path | None = typer.Option(None, "--output", "-o", dir_okay=False, help="New local report or body range file."),
    direction: str | None = typer.Option(None, "--direction", help="Request or response for a retained body."),
    offset: int | None = typer.Option(None, "--offset", min=0, help="Body byte offset or number of trace matches to skip."),
    limit: int | None = typer.Option(None, "--limit", min=1, max=16384, help="Limit body bytes, search matches or recent captures."),
    captures: list[Path] = typer.Option(None, "--capture", help="Additional capture for timeline, find or metrics."),
    against: Path | None = typer.Option(
        None, "--against", exists=True, dir_okay=False, help="Read the right-hand side of trace diff or wire-diff from this capture.",
    ),
    turn_id: str | None = typer.Option(None, "--turn", help="Recorded coding turn to inspect with trace timeline or loops."),
    session: str | None = typer.Option(None, "--session", help="Summarize this conversation's latest captures with trace metrics."),
    where: list[str] = typer.Option(None, "--where", help="Trace filter or preset. Repeat to require every condition."),
    save: str | None = typer.Option(None, "--save", help="Save the filters of trace find under a workspace name."),
    forget: str | None = typer.Option(None, "--forget", help="Remove a workspace preset with trace queries."),
    claim_file: Path | None = typer.Option(None, "--claim-file", help="Read a trace note's claim from a local text file."),
    subject: str | None = typer.Option(None, "--subject", help="Short subject for a trace note."),
    hypothesis: bool = typer.Option(False, "--hypothesis", help="Label a trace note as a hypothesis."),
    counterexample: str | None = typer.Option(None, "--counterexample", help="Counterexample or test for a trace note."),
    evidence: list[str] = typer.Option(None, "--evidence", help="Additional attempt cited by a trace note. Repeat as needed."),
) -> None:
    """Follow, inspect, compare, or export native trace evidence."""
    import asyncio
    import json
    import sqlite3

    from wairu.sessions.trace import inspect_context_diff, inspect_context_progression, inspect_trace
    from wairu.sessions.trace_ancestry import format_ancestry, inspect_ancestry
    from wairu.sessions.trace_bodies import inspect_http_body, prune_http_bodies
    from wairu.sessions.trace_context import format_context_diff
    from wairu.sessions.trace_council_inputs import (
        format_council_inputs,
        inspect_council_inputs,
        inspect_local_council_inputs,
    )
    from wairu.sessions.trace_export import (
        export_shareable_trace,
        format_trace_report,
        read_trace_report,
    )
    from wairu.sessions.trace_http import format_http, inspect_http
    from wairu.sessions.trace_links import format_effect_link, inspect_local_effect
    from wairu.sessions.trace_notes import (
        add_trace_note,
        format_note_checkpoint,
        format_trace_notes,
        inspect_note_checkpoint,
        list_trace_notes,
    )
    from wairu.sessions.trace_tools import format_tool_surfaces, inspect_tool_surfaces

    try:
        if against is not None and (action not in ("diff", "wire-diff") or left is None or right is None):
            raise ValueError("Use --against with trace diff or wire-diff and two selectors.")
        if sources and action != "inputs":
            raise ValueError("Use --sources with trace inputs.")
        if host_step and action != "wire-response":
            raise ValueError("Use --host with trace wire-response.")
        if (captures or more) and action not in ("timeline", "find", "metrics"):
            raise ValueError("Additional captures apply to trace timeline, find or metrics.")
        if turn_id is not None and action not in ("timeline", "loops"):
            raise ValueError("Use --turn with trace timeline or loops.")
        if action != "note" and (hypothesis or evidence or any(x is not None for x in (claim_file, subject, counterexample))):
            raise ValueError("Note options apply to trace note.")
        if session is not None and action != "metrics":
            raise ValueError("Use --session with trace metrics.")
        if action == "metrics":
            from wairu.sessions.trace_metrics import format_trace_metrics, inspect_trace_metrics

            if where or any(value is not None for value in (profile, output, direction, offset, save, forget)):
                raise ValueError("Use trace metrics FILE [FILE ...] or trace metrics --session ID [--limit N].")
            paths = [part for part in (path, left, right) if part is not None] + (more or []) + (captures or [])
            report = inspect_trace_metrics(paths, conversation=session, limit=limit)
            typer.echo(format_trace_metrics(report) if tree else json.dumps(report, indent=2))
            if report["captures"] and not any(row["state"] == "read" for row in report["captures"]):
                raise typer.Exit(1)
            return
        if action in ("find", "queries"):
            from wairu.sessions.trace_find import format_trace_query, run_trace_query

            if profile is not None or output is not None or direction is not None:
                raise ValueError("Body and export options are unavailable in trace searches.")
            paths = [part for part in (path, left, right) if part is not None] + (more or []) + (captures or [])
            report = run_trace_query(action, paths, where=where or (), save=save, forget=forget, offset=offset, limit=limit)
            typer.echo(format_trace_query(report) if tree else json.dumps(report, indent=2))
            if action == "find" and "captures" in report and not any(row["state"] == "read" for row in report["captures"]):
                raise typer.Exit(1)
            return
        if where or save is not None or forget is not None:
            raise ValueError("Query options apply to trace find or queries.")
        if action == "prune-bodies" and all(value is None for value in (
            path, left, right, output, profile, direction, offset, limit,
        )) and not tree:
            typer.echo(json.dumps(prune_http_bodies(), indent=2))
            return
        if path is None and action not in ("timeline", "loops"):
            raise ValueError("Choose a trace file, or use trace prune-bodies in the original workspace.")
        if action == "prompt":
            from wairu.sessions.trace_prompts import format_retained_prompt, inspect_retained_prompt

            if (left is None or right is None or not right.isascii() or not right.isdecimal() or len(right) > 2
                    or any(value is not None for value in (profile, output, direction, offset, limit))):
                raise ValueError("Use wairu trace prompt FILE ATTEMPT EXCHANGE [--tree] to read private request text.")
            prompt = inspect_retained_prompt(path, left, int(right))
            typer.echo(format_retained_prompt(prompt) if tree else json.dumps(prompt, indent=2))
            return
        if action == "body" and left is not None and right is not None and direction is not None and not tree:
            if profile is not None or (output is None and (offset is not None or limit is not None)):
                raise ValueError("Give --output NEW_FILE with --offset or --limit for a body range.")
            if not right.isascii() or not right.isdecimal() or len(right) > 2:
                raise ValueError("Choose an HTTP exchange number from the trace.")
            result = inspect_http_body(path, left, int(right), direction, output=output,
                                       **({"offset": offset} if offset is not None else {}),
                                       **({"limit": limit} if limit is not None else {}))
            typer.echo(json.dumps(result, indent=2))
            return
        if direction is not None or offset is not None or limit is not None or action == "body":
            raise ValueError("Use trace body FILE ATTEMPT EXCHANGE --direction request|response.")
        if action == "export" and left is None and right is None and not tree:
            if profile not in (None, "shareable") or output is None:
                raise ValueError("Use wairu trace export FILE --profile shareable --output NEW_FILE.")
            report = export_shareable_trace(path, output)
            typer.echo(json.dumps({key: report[key] for key in ("schema", "sha256")}))
            return
        if profile is not None or output is not None:
            raise ValueError("--profile and --output apply to trace export.")
        if action == "retention":
            from wairu.sessions.trace_bodies import format_http_retention, inspect_http_retention

            if right is not None or limit is not None:
                raise ValueError("Use wairu trace retention FILE [ATTEMPT] [--tree].")
            report = inspect_http_retention(path, left)
            typer.echo(format_http_retention(report) if tree else json.dumps(report, indent=2))
        elif action == "show" and left is None and right is None:
            summary = read_trace_report(path, local_replies=True)
            typer.echo(format_trace_report(summary) if tree else json.dumps(summary, indent=2))
        elif action == "follow" and left is None and right is None and not tree:
            from wairu.sessions.trace_follow import follow_trace

            try:
                follow_trace(path, lambda frame: typer.echo(json.dumps(frame, ensure_ascii=True, allow_nan=False)))
            except KeyboardInterrupt:
                raise typer.Exit(130) from None
        elif action == "timing" and left is None and right is None:
            from wairu.sessions.trace_timing import format_trace_timing, inspect_trace_timing

            timing = inspect_trace_timing(path)
            typer.echo(format_trace_timing(timing) if tree else json.dumps(timing, indent=2))
        elif action == "explain" and right is None:
            from wairu.sessions.trace_explain import explain_trace_call, format_trace_explanation

            explanation = explain_trace_call(path, left)
            typer.echo(format_trace_explanation(explanation) if tree else json.dumps(explanation, indent=2))
        elif action == "loops":
            from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

            if (path is None) == (turn_id is None) or left is not None or right is not None:
                raise ValueError("Use wairu trace loops FILE or wairu trace loops --turn TURN_ID.")
            loops = inspect_trace_loops(path=path, turn_id=turn_id)
            typer.echo(format_trace_loops(loops) if tree else json.dumps(loops, indent=2))
        elif action == "diff" and left is not None and right is not None:
            comparison = inspect_context_diff(path, left, right, against=against)
            typer.echo(format_context_diff(comparison) if tree else json.dumps(comparison, indent=2))
        elif action == "wire-diff":
            from wairu.sessions.trace_wire_diff import WIRE_DIFF_USAGE, format_wire_diff, inspect_wire_diff

            if left is None or right is None:
                raise ValueError(WIRE_DIFF_USAGE)
            comparison = inspect_wire_diff(path, left, right, against=against)
            typer.echo(format_wire_diff(comparison) if tree else json.dumps(comparison, indent=2))
        elif action == "wire-size":
            from wairu.sessions.trace_wire_size import WIRE_SIZE_USAGE, format_wire_size, inspect_wire_size

            if left is None or right is not None or limit is not None:
                raise ValueError(WIRE_SIZE_USAGE)
            report = inspect_wire_size(path, left)
            typer.echo(format_wire_size(report) if tree else json.dumps(report, indent=2))
        elif action == "wire-tools":
            from wairu.sessions.trace_wire_diff import (
                WIRE_TOOLS_USAGE,
                format_wire_tools,
                inspect_wire_tools,
            )

            if left is None or right is not None or more:
                raise ValueError(WIRE_TOOLS_USAGE)
            inventory = inspect_wire_tools(path, left)
            typer.echo(format_wire_tools(inventory) if tree else json.dumps(inventory, indent=2))
        elif action == "wire-response":
            from wairu.sessions.trace_wire_response import (
                WIRE_RESPONSE_USAGE,
                format_wire_response,
                inspect_wire_response,
            )

            if left is None or right is not None:
                raise ValueError(WIRE_RESPONSE_USAGE)
            response = inspect_wire_response(path, left, host=host_step)
            typer.echo(format_wire_response(response) if tree else json.dumps(response, indent=2))
        elif action == "generation":
            from wairu.sessions.trace_generation import GENERATION_USAGE, format_generation, inspect_generation, lookup_generation

            if left is None:
                raise ValueError(GENERATION_USAGE)
            if right is None:
                report = inspect_generation(path, left)
            else:
                report = asyncio.run(lookup_generation(path, left, right, config_path=(ctx.obj or {}).get("config_path")))
            typer.echo(format_generation(report) if tree else json.dumps(report, indent=2))
        elif action == "context" and left is None and right is None:
            from wairu.sessions.trace_context import format_context_progression

            report = inspect_context_progression(path, local_replies=True)
            typer.echo(format_context_progression(report) if tree else json.dumps(report, indent=2))
        elif action == "tools" and right is None:
            surfaces = inspect_tool_surfaces(read_trace_report(path, include_context=True), left)
            typer.echo(format_tool_surfaces(surfaces) if tree else json.dumps(surfaces, indent=2))
        elif action == "note" and left is not None:
            note = add_trace_note(path, left, right, claim_file=claim_file, subject=subject,
                                  hypothesis=hypothesis, counterexample=counterexample, evidence=evidence or ())
            typer.echo(f"Saved {note['kind']} · note {note['id']}" if tree else json.dumps(note, indent=2))
        elif action == "notes" and right is None:
            notes = list_trace_notes(path, left)
            typer.echo(format_trace_notes(notes) if tree else json.dumps(notes, indent=2))
        elif action == "checkpoint" and left is not None and right is None:
            checkpoint = inspect_note_checkpoint(path, left)
            typer.echo(format_note_checkpoint(checkpoint) if tree else json.dumps(checkpoint, indent=2))
        elif action == "ancestry" and left is not None and right is None:
            ancestry = inspect_ancestry(inspect_trace(path, include_context=True), left)
            typer.echo(format_ancestry(ancestry) if tree else json.dumps(ancestry, indent=2))
        elif action == "inputs" and left is not None and right is None:
            inspect_inputs = inspect_local_council_inputs if sources else inspect_council_inputs
            inputs = inspect_inputs(inspect_trace(path, include_context=True), left)
            typer.echo(format_council_inputs(inputs) if tree else json.dumps(inputs, indent=2))
        elif action == "http" and left is not None and right is None:
            http = inspect_http(inspect_trace(path), left)
            typer.echo(format_http(http) if tree else json.dumps(http, indent=2))
        elif action == "effect" and left is not None and right is None:
            effect = inspect_local_effect(read_trace_report(path), left)
            typer.echo(format_effect_link(effect) if tree else json.dumps(effect, indent=2))
        elif action == "timeline":
            from wairu.sessions.trace_timeline import format_timeline, inspect_local_timeline

            paths = [Path(part) for part in (path, left, right) if part is not None]
            paths.extend(more or ())
            paths.extend(captures or ())
            timeline = inspect_local_timeline(paths, turn_id=turn_id)
            typer.echo(format_timeline(timeline) if tree else json.dumps(timeline, indent=2))
        else:
            raise ValueError("Choose a trace action such as show, follow, context, find, wire-response, generation, or timeline.")
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _interactive_trace_options(
    trace_dir, trace_context, trace_workers, trace_http, trace_http_bodies, trace_worker_http_bodies=None,
):
    options = {"trace_context": trace_context, "trace_workers": trace_workers, "trace_http": trace_http,
               "trace_http_bodies": trace_http_bodies, "trace_worker_http_bodies": trace_worker_http_bodies}
    if trace_dir is None:
        for name, value in options.items():
            if value:
                raise typer.BadParameter(f"--{name.replace('_', '-')} requires --trace-dir")
        return {}
    from wairu.sessions.trace_capture import prepare_capture_directory

    try:
        directory = prepare_capture_directory(trace_dir)
    except OSError as exc:
        raise typer.BadParameter(f"Cannot use {str(trace_dir)!r} for --trace-dir: {exc.strerror or exc}") from exc
    return {"trace_dir": directory, "trace_context": trace_context,
            **{name: value for name, value in options.items() if value}}


@app.command(name="acp")
def acp_command(
    ctx: typer.Context,
    workspace: Optional[Path] = typer.Option(None, "--workspace", exists=True, file_okay=False, dir_okay=True,
                                             help="Bind the stdio agent to this workspace."),
    engine: str = typer.Option("lite", "--engine", help="Recorded editor runtime (lite or darwin)."),
    edit_handoff: bool = typer.Option(False, "--edit-handoff", help="Ask the editor to apply and save approved file edits."),
    trace_dir: Path | None = typer.Option(
        None, "--trace-dir", file_okay=False, resolve_path=True,
        help="Write a private trace for each recorded turn or recovery.",
    ),
    trace_context: bool = typer.Option(False, "--trace-context", help="Include private context and tool comparison evidence."),
    trace_workers: bool = typer.Option(False, "--trace-workers", help="Capture each recorded swarm worker turn."),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes per recorded turn.",
    ),
    trace_worker_http_bodies: int | None = typer.Option(
        None, "--trace-worker-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Capture recorded swarm workers and retain their private HTTP bodies for this many minutes.",
    ),
):
    """Serve recorded editor sessions over ACP v1 on stdio."""
    import asyncio
    import os

    engine = engine.strip().lower()
    if engine not in {"lite", "darwin"}:
        raise typer.BadParameter("Choose lite or darwin.", param_hint="--engine")
    try:
        from wairu.host.acp import serve_acp
    except ModuleNotFoundError as exc:
        if exc.name != "acp":
            raise
        typer.echo("Install Wairu with the acp extra to use this command.", err=True)
        raise typer.Exit(2) from None
    trace_options = _interactive_trace_options(
        trace_dir, trace_context, trace_workers, trace_http, trace_http_bodies, trace_worker_http_bodies,
    )
    root = (workspace or Path.cwd()).resolve()
    config = ctx.obj.get("config_path") if ctx.obj else None
    config = config.resolve() if config else None
    os.chdir(root)
    asyncio.run(serve_acp(root, config, engine=engine, edit_handoff=edit_handoff, trace_options=trace_options))


@app.command(name="run")
def run(
    ctx: typer.Context,
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help="LLM provider (anthropic, openai, etc.)",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model ID or INSTANCE:MODEL. Use 'auto' to enable smart routing.",
    ),
    effort: str | None = typer.Option(None, "--effort", help="Reasoning effort for a new direct model route."),
    route: str | None = typer.Option(None, "--route", metavar="NAME", help="Launch with a route saved by /model save NAME."),
    key_from_dotenv: tuple[Path, str] | None = typer.Option(
        None, "--key-from-dotenv", metavar="FILE VARIABLE",
        help="Use one literal dotenv value as the selected provider's key for this Lite session.",
    ),
    max_tool_rounds: int | None = typer.Option(
        None, "--max-tool-rounds", min=0, metavar="N", help="Limit tool-capable steps for new Lite turns. Zero disables tools.",
    ),
    tool_schema_budget: int | None = typer.Option(
        None, "--tool-schema-budget", min=0, metavar="TOKENS",
        help="Limit estimated tool schema tokens for new Lite turns. Zero uses the regular catalog.",
    ),
    session: Optional[str] = typer.Option(
        None,
        "--session",
        "-s",
        help="Start or attach to a session ID. Use --resume to restore a recorded turn.",
    ),
    tui: Optional[bool] = typer.Option(
        None,
        "--tui/--no-tui",
        help="Use the configured full-screen client or the plain REPL. With no flag, follow the profile.",
    ),
    tui_backend: Optional[str] = typer.Option(
        None, "--tui-backend", help="Select a full-screen client: avui or textual."
    ),
    persona: Optional[str] = typer.Option(
        None,
        "--persona",
        help="Persona to activate (F7); overrides [wairu.persona] default",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Runtime engine to start in: lite (default), darwin, or auto",
    ),
    record_turns: bool | None = typer.Option(
        None, "--record-turns/--no-record-turns",
        help="Override the profile recording preference. Darwin can specify its own recording setting.",
    ),
    resume_turn: str | None = typer.Option(None, "--resume-turn", help="Reopen a recorded interactive turn."),
    response_schema: Path | None = typer.Option(None, "--response-schema", help="Require a JSON Schema for new recorded Lite or Darwin turns."),
    require_check: str | None = typer.Option(
        None, "--require-check", metavar="COMMAND", help="Require this local verifier for new recorded Lite or interactive Darwin turns.",
    ),
    require_edit: list[str] = typer.Option(
        [], "--require-edit", metavar="PATH", help="Require a settled native edit to this workspace file. Repeat for each file.",
    ),
    reserve_check_round: bool = typer.Option(
        False, "--reserve-check-round", help="Keep the final tool round for --require-check in new Lite turns.",
    ),
    check_tail_lines: int | None = typer.Option(
        None, "--check-tail-lines", min=1, max=MAX_OUTPUT_TAIL_LINES, help="Keep this many final lines per verifier output stream.",
    ),
    continue_session: bool = typer.Option(
        False, "--continue", help="Reopen the latest recorded conversation in this workspace.",
    ),
    resume_session: str | None = typer.Option(
        None, "--resume", metavar="SESSION_ID",
        help="Reopen a recorded conversation by its session ID in this workspace.",
    ),
    budget: str | None = typer.Option(None, "--budget", help="Workspace budget for recorded Lite or Darwin model phases."),
    pool: str | None = typer.Option(None, "--pool", help="Explicit llmcore pool for budgeted recorded turns."),
    trace_dir: Path | None = typer.Option(
        None, "--trace-dir", file_okay=False, resolve_path=True,
        help="Write a private trace for each recorded Lite or Darwin turn.",
    ),
    trace_context: bool = typer.Option(
        False, "--trace-context", help="Include private context and tool comparison evidence in these traces.",
    ),
    trace_workers: bool = typer.Option(False, "--trace-workers", help="Capture each recorded swarm worker turn."),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes per turn.",
    ),
    trace_worker_http_bodies: int | None = typer.Option(
        None, "--trace-worker-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Capture recorded swarm workers and retain their private HTTP bodies for this many minutes.",
    ),
) -> None:
    """
    Start Wairu in interactive REPL mode.

    This is the default command when running wairu without arguments.
    Provides a conversational interface with Darwin agent capabilities.

    [bold]Examples:[/bold]
        wairu run
        wairu run --tui
        wairu run -p anthropic -m claude-sonnet-4-20250514
        wairu run -s my-session --no-tui
        wairu run --persona reviewer
        wairu run --engine darwin
    """
    from wairu.cli.commands.run import record_turns_enabled, run_command
    from wairu.repl.session import normalize_engine

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    early_config = ctx.obj.get("early_config", {}) if ctx.obj else {}
    next_profile = (ctx.obj or {}).get("next_profile", False)
    recording = record_turns_enabled(early_config, record_turns, next_profile=next_profile, engine=engine)
    if require_check is not None:
        recording = normalize_engine(engine) != "darwin"
    if require_edit:
        recording = True
    reopening_conversation = continue_session or resume_session is not None
    if record_turns is False and resume_turn is not None:
        raise typer.BadParameter("--no-record-turns conflicts with --resume-turn.")
    guarded_darwin = budget is not None and normalize_engine(engine) == "darwin" and record_turns is not False
    if budget is not None and (not (recording or guarded_darwin) or resume_turn is not None or reopening_conversation):
        raise typer.BadParameter("--budget requires a new recorded Lite or Darwin conversation.")
    if pool is not None and (not pool.strip() or budget is None or provider is not None or model is not None):
        raise typer.BadParameter("--pool requires --budget and selects the route for recorded turns.")
    darwin_capture = normalize_engine(engine) in ("darwin", "auto")
    if trace_dir is not None and not (recording or resume_turn or reopening_conversation or darwin_capture):
        raise typer.BadParameter("--trace-dir requires recorded Lite turns, a saved conversation, or --engine darwin/auto.")
    schema = None
    if response_schema is not None:
        from wairu.sessions.response_schema import ResponseSchema

        schema_engine = normalize_engine(engine) if engine is not None else "lite"
        if resume_turn is not None or record_turns is False:
            raise typer.BadParameter("Use --response-schema with new recorded turns. A pending turn uses its saved schema.")
        if schema_engine not in {"lite", "darwin"}:
            raise typer.BadParameter("--response-schema requires the Lite or Darwin engine.")
        if schema_engine == "lite" and not (recording or reopening_conversation):
            raise typer.BadParameter("Use --record-turns to select a response schema in Lite.")
        try:
            schema = ResponseSchema.read(response_schema.expanduser())
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    trace_options = _interactive_trace_options(
        trace_dir, trace_context, trace_workers, trace_http, trace_http_bodies, trace_worker_http_bodies,
    )
    run_command(
        config=config_path,
        provider=provider,
        model=model,
        session=session,
        tui=tui,
        early_config=early_config,
        **({"tui_backend": tui_backend} if tui_backend else {}),
        persona=persona,
        engine=engine,
        record_turns=record_turns,
        **({"next_profile": True} if next_profile else {}),
        **({"resume_turn": resume_turn} if resume_turn else {}),
        **({"continue_session": True} if continue_session else {}),
        **({"resume_session": resume_session} if resume_session is not None else {}),
        **({"budget": budget} if budget is not None else {}),
        **({"pool": pool} if pool is not None else {}),
        **({"effort": effort} if effort is not None else {}),
        **({"route": route} if route is not None else {}),
        **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
        **({"tool_round_limit": max_tool_rounds} if max_tool_rounds is not None else {}),
        **({"tool_schema_budget_override": tool_schema_budget} if tool_schema_budget is not None else {}),
        **({"response_schema": schema} if schema is not None else {}),
        **({"required_check": require_check} if require_check is not None else {}),
        **({"require_edit": require_edit} if require_edit else {}),
        **({"reserve_check_round": True} if reserve_check_round else {}),
        **({"check_tail_lines": check_tail_lines} if check_tail_lines is not None else {}),
        **trace_options,
    )


@app.command(name="fly")
def fly(
    ctx: typer.Context,
    goal: str = typer.Argument(
        ...,
        help="The goal to pursue autonomously",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help="LLM provider",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model to use; 'auto' enables smart routing for this run",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Execution engine: lite, darwin, or auto",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume the checkpoint for the original goal or display its saved completed Darwin answer.",
    ),
    skip_unknown_effect: str | None = typer.Option(
        None, "--skip-unknown-effect", help="Skip this unresolved Darwin invocation after reviewing its effects.",
    ),
    warm_up: Optional[bool] = typer.Option(
        None,
        "--warm-up/--no-warm-up",
        help="Eagerly warm llmcore providers and embeddings before first use",
    ),
    max_iterations: int = typer.Option(
        10,
        "--max-iterations",
        "-n",
        help="Maximum cognitive cycle iterations",
    ),
    max_hours: float = typer.Option(
        24.0,
        "--max-hours",
        help="Maximum runtime in hours",
    ),
    max_cost: float = typer.Option(
        10.0,
        "--max-cost",
        help="Maximum cost in USD",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Plan only, don't execute",
    ),
    persona: Optional[str] = typer.Option(
        None,
        "--persona",
        help="Persona to activate (F7); overrides [wairu.persona] default",
    ),
) -> None:
    """
    Start autonomous operation with a goal.

    The agent will pursue the goal using Darwin's cognitive cycle,
    making decisions and taking actions until the goal is complete
    or constraints are hit.

    [bold]Examples:[/bold]
        wairu fly "Fix all failing tests"
        wairu fly "Create a REST API for user management" --max-hours 4
        wairu fly "Monitor repo for issues" --max-cost 5.0
        wairu fly "Review the auth module" --persona reviewer
    """
    from wairu.cli.commands.fly import fly_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    early_config = ctx.obj.get("early_config", {}) if ctx.obj else {}
    fly_command(
        goal=goal,
        config=config_path,
        provider=provider,
        model=model,
        engine=engine,
        resume=resume,
        warm_up=warm_up,
        max_iterations=max_iterations,
        max_hours=max_hours,
        max_cost=max_cost,
        dry_run=dry_run,
        early_config=early_config,
        persona=persona,
        **({"skip_unknown_effect": skip_unknown_effect} if skip_unknown_effect is not None else {}),
    )


@app.command(name="research")
def research(
    ctx: typer.Context,
    topic: str = typer.Argument(
        ...,
        help="The research topic or question to investigate",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help="LLM provider",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model to use",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Execution engine: lite, darwin, or auto",
    ),
    depth: str = typer.Option(
        "medium",
        "--depth",
        help="Research depth preset: shallow, medium, or deep",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Path to write the final report to",
    ),
    evidence_output: Optional[Path] = typer.Option(
        None, "--evidence-output", help="Save verified imported-document passages to a new private receipt file.",
    ),
    retain_artifacts: bool = typer.Option(
        False, "--retain-artifacts", help="Retain the report and evidence receipt in this workspace for 24 hours.",
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue a saved study or finish delivering its report.",
    ),
    skip_unknown_effect: str | None = typer.Option(
        None, "--skip-unknown-effect", help="Skip an unresolved Darwin invocation after reviewing its effects.",
    ),
    max_iterations: Optional[int] = typer.Option(
        None,
        "--max-iterations",
        "-n",
        help="Override the depth preset's iteration ceiling",
    ),
    max_cost: Optional[float] = typer.Option(
        None,
        "--max-cost",
        help="Override the depth preset's cost ceiling (USD)",
    ),
    max_hours: float | None = typer.Option(
        None,
        "--max-hours",
        help="Maximum runtime in hours (2 for a new study)",
    ),
) -> None:
    """Run an autonomous research session on a topic.

    This is a specialization of [bold]fly[/bold] tuned for open-ended
    research: higher iteration/cost ceilings, a research-oriented goal
    framing, and guidance to use web_search/web_fetch and cite sources.
    The final report is included in the session transcript and exported
    alongside other fly transcripts.

    [bold]Examples:[/bold]
        wairu research "Latest advances in RLHF"
        wairu research "Compare DPO vs PPO" --depth shallow
        wairu research "Survey graph RAG" --depth deep --max-cost 8
    """
    from wairu.cli.commands.research import research_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    early_config = ctx.obj.get("early_config", {}) if ctx.obj else {}
    research_command(
        topic=topic,
        config=config_path,
        provider=provider,
        model=model,
        engine=engine,
        depth=depth,
        output=output,
        max_iterations=max_iterations,
        max_cost=max_cost,
        max_hours=max_hours,
        early_config=early_config,
        evidence_output=evidence_output,
        retain_artifacts=retain_artifacts,
        resume=resume,
        skip_unknown_effect=skip_unknown_effect,
    )


@app.command(name="verify-research")
def verify_research(
    receipt: Path = typer.Argument(..., help="A research evidence receipt exported by Wairu."),
    expect: str = typer.Option("", "--expect", help="Receipt SHA-256 printed by the original run."),
    source: Optional[list[str]] = typer.Option(
        None, "--source", metavar="SHA256=FILE", help="Check an original source file against its recorded digest. Repeatable.",
    ),
) -> None:
    """Check research evidence offline and optionally verify original document bytes."""
    import json

    from wairu.sessions.research_receipt import verify_research_receipt

    try:
        paths = {}
        for binding in source or ():
            digest, separator, filename = binding.partition("=")
            digest = digest.removeprefix("sha256:")
            if not separator or not digest or not filename or digest in paths:
                raise ValueError("Supply each source once as SHA256=FILE")
            paths[digest] = Path(filename)
        report = verify_research_receipt(receipt, expect=expect, sources=paths)
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(report, ensure_ascii=False))
    if report["status"] != "success":
        raise typer.Exit(1)


@app.command(name="status")
def status(
    ctx: typer.Context,
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-V",
        help="Show detailed status",
    ),
    providers: bool = typer.Option(False, "--providers", help="Show only offline provider diagnostics"),
    provider: Optional[str] = typer.Option(None, "--provider", metavar="INSTANCE", help="Inspect one provider"),
    check_provider: Optional[str] = typer.Option(None, "--check-provider", metavar="INSTANCE[:MODEL]",
                                                help="Query a configured model catalog without running inference"),
    check_chat: bool = typer.Option(False, "--check-chat", help="Make a bounded chat request with --check-provider"),
    check_tools: bool = typer.Option(False, "--check-tools", help="Test a bounded native tool round trip with --check-provider"),
    check_effort: str | None = typer.Option(None, "--check-effort", help="Reasoning level for a chat or tool probe"),
    account: str | None = typer.Option(None, "--account", metavar="INSTANCE",
                                      help="Query one provider for its balance or API key limits"),
    workspace: bool = typer.Option(False, "--workspace", help="Show saved conversations and headless work in this checkout"),
    fly: bool = typer.Option(False, "--fly", help="Inspect the saved Fly checkpoint without contacting a provider"),
    as_json: bool = typer.Option(False, "--json", help="Print provider, account, workspace, or Fly status as JSON"),
) -> None:
    """
    Show system status.

    Displays information about:
    - Configuration status
    - Offline provider diagnostics
    - Storage backends
    - Active sessions
    - Resource usage

    [bold]Examples:[/bold]
        wairu status
        wairu status --verbose
        wairu status --provider openai --json
        wairu status --account openrouter --json
        wairu status --fly --json
    """
    import asyncio
    import json
    from types import SimpleNamespace

    from wairu.cli.commands.status import status_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    try:
        if fly:
            if any((providers, provider is not None, verbose, workspace, account is not None,
                    check_provider is not None, check_chat, check_tools, check_effort is not None)):
                raise ValueError("Use --fly with optional --json.")
            from wairu.sessions.fly_status import fly_checkpoint_rows, read_fly_checkpoint_report

            report = read_fly_checkpoint_report(config_path)
            typer.echo(json.dumps(report, allow_nan=False) if as_json else
                       "\n".join(f"{label} · {value}" for label, value in fly_checkpoint_rows(report)))
            return
        if account is not None:
            if any((providers, provider is not None, verbose, workspace, check_provider is not None,
                    check_chat, check_tools, check_effort is not None)):
                raise ValueError("Use --account INSTANCE with optional --json.")
            from wairu.repl.account_balance import provider_account_rows, read_provider_account

            report = asyncio.run(read_provider_account(SimpleNamespace(config_path=config_path), account))
            typer.echo(json.dumps(report) if as_json else
                       "\n".join(f"{label} · {value}" for label, value in provider_account_rows(report)))
            return
        if check_provider is not None:
            if providers or provider is not None or verbose or workspace:
                raise ValueError("Use --check-provider with --check-chat or --check-tools, and optionally --check-effort and --json.")
            from wairu.repl.provider_check import check_provider as probe, format_provider_check

            report = asyncio.run(probe(SimpleNamespace(config_path=config_path), check_provider,
                                       chat=check_chat, tools=check_tools, effort=check_effort))
            typer.echo(json.dumps(report) if as_json else format_provider_check(report))
            if report["status"] != "responded":
                raise typer.Exit(1)
            return
        if check_chat or check_tools or check_effort is not None:
            raise ValueError("Inference probe options require --check-provider INSTANCE[:MODEL].")
        status_command(config=config_path, verbose=verbose, providers_only=providers, provider=provider,
                       as_json=as_json, workspace_only=workspace)
    except ValueError as exc:
        hint = ("--fly" if fly else "--account" if account is not None else "--check-provider" if check_provider is not None
                else "--workspace" if workspace else "--provider")
        raise typer.BadParameter(str(exc), param_hint=hint) from exc


@app.command(name="goal")
def goal(
    ctx: typer.Context,
    action: str = typer.Argument(
        "list",
        help="Legacy or verified goal action.",
    ),
    goal_text: Optional[str] = typer.Argument(
        None,
        help="Goal text for set or the first operand for a verified goal action.",
    ),
    operands: Optional[list[str]] = typer.Argument(None, help="Additional verified goal operands."),
    session: Optional[str] = typer.Option(None, "--session", help="Recorded session for a verified goal action."),
    rounds: Optional[int] = typer.Option(None, "--rounds", help="Total round limit for the first verified goal run."),
    route: Optional[str] = typer.Option(None, "--route", help="Exact INSTANCE:MODEL[?effort=LEVEL] for the first goal run."),
    budget: Optional[str] = typer.Option(None, "--budget", help="Workspace spending budget for the first goal run."),
    verify_rounds: bool = typer.Option(False, "--verify-rounds", help="Run the enrolled verifier against each settled candidate."),
    fresh_rounds: bool = typer.Option(False, "--fresh-rounds", help="Start each verified round with a fresh worker."),
    deadline_seconds: Optional[int] = typer.Option(None, "--deadline-seconds", help="Total wall-clock limit for fresh rounds."),
    worker_trace_dir: Path | None = typer.Option(
        None, "--trace-dir", file_okay=False, help="Record goal worker context and HTTP metadata in a private directory.",
    ),
    worker_trace_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES", help="Retain private goal worker HTTP bodies.",
    ),
    watch_json: bool = typer.Option(False, "--json", help="Emit goal watch snapshots as JSON lines."),
) -> None:
    """
    Manage goals.

    [bold]Actions:[/bold]
        list     List active goals
        set      Set a new primary goal
        progress Show goal progress
        clear    Clear all goals

    Recorded session actions use --session SESSION with status, track, pause,
    resume, cancel, complete, waive, revoke-waiver or history. Use
    goal checks VERIFICATION CHECK --session SESSION to read one local check receipt.
    Use goal watch --session SESSION to follow worker and check activity.
    Use goal run AT --session SESSION --rounds N --route INSTANCE:MODEL --budget BUDGET
    for bounded work on an accepted plan. Reopen an interrupted run with the current
    revision and session. Capture options can be set for each invocation.

    [bold]Examples:[/bold]
        wairu goal list
        wairu goal set "Complete the implementation"
        wairu goal progress
    """
    import json
    import sqlite3

    from wairu.cli.commands.goal import goal_command
    from wairu.sessions.journal import default_journal
    from wairu.sessions.verified_goals import VERIFIED_GOAL_ACTIONS, verified_goal_command

    if watch_json and action != "watch":
        raise typer.BadParameter("--json applies to goal watch")
    if action == "run":
        from wairu.cli.commands.goal_run import goal_run_command

        if not session or not goal_text or operands:
            raise typer.BadParameter("Use goal run AT --session SESSION")
        goal_run_command(ctx.obj or {}, default_journal(), session, goal_text, rounds, route, budget, verify_rounds,
                         fresh_rounds=fresh_rounds, deadline_seconds=deadline_seconds,
                         trace_dir=worker_trace_dir, trace_http_bodies=worker_trace_bodies)
        return
    if verify_rounds or fresh_rounds or any(value is not None for value in (rounds, route, budget, deadline_seconds)):
        raise typer.BadParameter("Round, route, budget and deadline options apply to goal run")
    if worker_trace_dir is not None or worker_trace_bodies is not None:
        raise typer.BadParameter("Goal capture options apply to goal run")
    if action == "watch":
        from wairu.sessions.goal_live_activity import watch_goal
        from wairu.sessions.verified_goals import format_verified_goal

        if not session or goal_text or operands:
            raise typer.BadParameter("Use goal watch --session SESSION [--json]")

        def emit(goal):
            typer.echo(json.dumps({"schema": "wairu.goal.watch.v1", "goal": goal}, ensure_ascii=False)
                       if watch_json else format_verified_goal(goal))

        try:
            watch_goal(default_journal(), str(Path.cwd().resolve()), session, emit)
        except KeyboardInterrupt:
            raise typer.Exit(130) from None
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise typer.BadParameter(str(exc)) from exc
        return
    if action == "checks":
        from wairu.sessions.goal_candidate_checks import read_candidate_check

        if not session or not goal_text or not operands or len(operands) != 1:
            raise typer.BadParameter("Use goal checks VERIFICATION CHECK --session SESSION")
        try:
            receipt = read_candidate_check(default_journal(), str(Path.cwd().resolve()), session, goal_text, operands[0])
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(json.dumps(receipt, ensure_ascii=False))
        return
    if action in VERIFIED_GOAL_ACTIONS:
        if not session:
            raise typer.BadParameter("Choose the recorded session with --session")
        arguments = " ".join([action, *([goal_text] if goal_text else []), *(operands or [])])
        try:
            result = verified_goal_command(default_journal(), str(Path.cwd().resolve()), session, arguments)
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(json.dumps(result, ensure_ascii=False))
        if action == "complete" and result["state"] != "completed":
            raise typer.Exit(1)
        return
    if session or operands:
        raise typer.BadParameter("Additional operands and --session apply to verified goal actions")

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    goal_command(
        action=action,
        goal_text=goal_text,
        config=config_path,
    )


@app.command(name="todos")
def todos(
    session: str | None = typer.Option(None, "--session", help="Recorded conversation ID."),
    turn: str | None = typer.Option(None, "--turn", help="Recorded headless turn ID."),
) -> None:
    """Inspect a recorded conversation's or headless turn's durable task list."""
    import json
    import sqlite3

    from wairu.sessions.journal import default_journal
    from wairu.sessions.session_tasks import read_tasks

    if (session is None) == (turn is None):
        raise typer.BadParameter("Choose one of --session or --turn.")
    workspace, journal = str(Path.cwd().resolve()), default_journal()
    try:
        if turn is not None:
            from wairu.sessions.coding_receipts import CodingReceipts

            receipts = CodingReceipts(journal, workspace, turn)
            receipts.load()
            if not receipts.headless_task_profile or receipts.task_policy is None:
                raise ValueError("This headless turn has no admitted native task list.")
            view = read_tasks(journal, workspace, receipts.id, headless=True)
        else:
            view = read_tasks(journal, workspace, session)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(view, ensure_ascii=False))


@app.command(name="config")
def config(
    ctx: typer.Context,
    action: str = typer.Argument(
        "show",
        help="Action: show, explain, snapshot, edit, validate, path",
    ),
    key: Optional[str] = typer.Argument(None, help="Configuration key for explain or snapshot."),
    scope: str = typer.Option("cli", "--scope", help="File resolution for show, explain, and snapshot: cli, runtime, or mcp."),
) -> None:
    """
    Configuration management.

    [bold]Actions:[/bold]
        show       Display effective configuration with source annotations
        explain    Show the effective value and file contributions for one key
        snapshot   Print the safe effective-configuration snapshot as JSON
        edit       Open user config file in $EDITOR
        validate   Check config syntax and values
        path       Print config file locations

    [bold]Examples:[/bold]
        wairu config
        wairu config show
        wairu config edit
        wairu config explain wairu.context.max_context_tokens
        wairu config snapshot --scope runtime
        wairu config validate
    """
    from wairu.cli.commands.config import config_command
    from wairu.config.resolver import CONFIG_SCOPES

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    if scope not in CONFIG_SCOPES:
        raise typer.BadParameter("Choose cli, runtime, or mcp", param_hint="--scope")
    try:
        code = config_command(action=action, config=config_path, key=key, scope=scope)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if code:
        raise typer.Exit(code)


@app.command(name="plugin")
def plugin(
    ctx: typer.Context,
    action: str = typer.Argument(
        "list",
        help="Action: list, info, enable, disable",
    ),
    plugin_name: Optional[str] = typer.Argument(
        None,
        help="Plugin name (for info/enable/disable actions)",
    ),
) -> None:
    """
    Manage plugins.

    [bold]Actions:[/bold]
        list     List all loaded plugins and their status
        info     Show detailed information about a plugin
        enable   Enable a disabled plugin
        disable  Disable an enabled plugin

    [bold]Examples:[/bold]
        wairu plugin
        wairu plugin list
        wairu plugin info shell
        wairu plugin enable shell
        wairu plugin disable shell
    """
    from wairu.cli.commands.plugin import plugin_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    plugin_command(action=action, plugin_name=plugin_name, config=config_path)


@app.command(name="mcp")
def mcp(
    ctx: typer.Context,
    action: str = typer.Argument(
        "list",
        help="Action: list, add, remove, enable, disable, test, resources, templates, prompts, serve",
    ),
    name: Optional[str] = typer.Argument(
        None,
        help="Configured server name",
    ),
    command_args: Optional[list[str]] = typer.Argument(
        None,
        help="Server launch command and its arguments (for stdio add). "
        "Prefix with -- if the arguments contain dashes.",
    ),
    env: Optional[list[str]] = typer.Option(
        None,
        "--env",
        "-e",
        help="KEY=VALUE environment entry for the server (repeatable, for add)",
    ),
    allow: Optional[list[str]] = typer.Option(
        None,
        "--allow",
        help="Tool name exempt from HITL approval (repeatable, for add)",
    ),
    transport: str = typer.Option(
        "stdio",
        "--transport",
        "-t",
        help="Transport for add: stdio (default), sse, or http",
    ),
    url: Optional[str] = typer.Option(
        None,
        "--url",
        help="Endpoint URL for --transport sse|http (for add)",
    ),
    header: Optional[list[str]] = typer.Option(
        None,
        "--header",
        "-H",
        help="KEY=VALUE HTTP header for sse|http (repeatable, for add)",
    ),
    read: Optional[str] = typer.Option(
        None,
        "--read",
        help="Resource URI to read (for the 'resources' action)",
    ),
    sse: Optional[str] = typer.Option(
        None,
        "--sse",
        help="Serve over SSE at HOST:PORT (for the 'serve' action)",
    ),
    http: Optional[str] = typer.Option(
        None,
        "--http",
        help="Serve over streamable HTTP at HOST:PORT (for the 'serve' action)",
    ),
) -> None:
    r"""
    Manage MCP (Model Context Protocol) servers.

    Configured servers' tools appear in the REPL and fly sessions as
    "<name>__<tool>", requiring approval unless allowlisted. Servers may use
    the stdio transport (a launched subprocess) or connect to a running
    server over sse/http. Requires the mcp SDK: pip install 'wairu\[mcp]'.

    [bold]Actions:[/bold]
        list       Show configured servers and their status
        add        Add a server to ~/.config/wairu/config.toml
        remove     Remove a server from the user config
        enable     Enable a declared server in the active profile
        disable    Disable a declared server in the active profile
        test       Connect to a server, list its tools, disconnect
        resources  List a server's MCP resources (--read <uri> to read one)
        templates  List a server's parameterized resource URIs
        prompts    List a server's MCP prompts
        serve      Expose wairu's builtin tools over MCP (read-only by default;
                   --allow <tool> exposes a mutating tool; --sse/--http HOST:PORT)

    [bold]Examples:[/bold]
        wairu mcp
        wairu mcp add semantiscan semantiscan-mcp --allow search
        wairu mcp add files uvx -- mcp-server-filesystem /data
        wairu mcp add remote --transport sse --url https://host/sse --allow search
        wairu mcp test semantiscan
        wairu mcp resources semantiscan
        wairu mcp serve
        wairu mcp serve --http 127.0.0.1:8000 --allow write_file
        wairu mcp remove semantiscan
    """
    from wairu.cli.commands.mcp import mcp_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    mcp_command(
        action=action,
        name=name,
        command_args=command_args,
        env=env,
        allow=allow,
        config=config_path,
        transport=transport,
        url=url,
        header=header,
        read=read,
        sse=sse,
        http=http,
    )


@app.command(name="daemon")
def daemon(
    ctx: typer.Context,
    action: str = typer.Argument(
        "status",
        help="Action: start, stop, pause, resume, status, logs, systemd",
    ),
    goal: Optional[str] = typer.Option(
        None,
        "--goal",
        "-g",
        help="Goal for autonomous operation (required for systemd)",
    ),
    worktree_handoffs: bool = typer.Option(
        False,
        "--worktree-handoffs",
        help="Serve scheduled worktree handoffs in the current repository (start only)",
    ),
    workflow_schedules: bool = typer.Option(
        False,
        "--workflow-schedules",
        help="Serve scheduled typed workflows in the current workspace (start only)",
    ),
    worker_trace_dir: Path | None = typer.Option(
        None, "--worker-trace-dir", exists=True, file_okay=False, resolve_path=True,
        help="Capture private workflow review worker traces here.",
    ),
    council_trace_dir: Path | None = typer.Option(
        None, "--council-trace-dir", exists=True, file_okay=False, resolve_path=True,
        help="Capture private workflow council traces here.",
    ),
    model_trace_dir: Path | None = typer.Option(
        None, "--model-trace-dir", exists=True, file_okay=False, resolve_path=True,
        help="Capture private workflow model.ask traces here.",
    ),
    trace_http: bool = typer.Option(False, "--trace-http", help="Include native HTTP metadata in selected workflow traces."),
    trace_context: bool = typer.Option(False, "--trace-context", help="Include private prepared inputs in selected workflow traces."),
    trace_worker_http_bodies: int | None = typer.Option(
        None, "--trace-worker-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies for recorded workflow workers in --worker-trace-dir.",
    ),
    trace_council_http_bodies: int | None = typer.Option(
        None, "--trace-council-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies for recorded workflow councils in --council-trace-dir.",
    ),
    trace_model_http_bodies: int | None = typer.Option(
        None, "--trace-model-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies for recorded model.ask steps in --model-trace-dir.",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help="LLM provider override",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model override",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Execution engine: lite, darwin, or auto",
    ),
    warm_up: Optional[bool] = typer.Option(
        None,
        "--warm-up/--no-warm-up",
        help="Eagerly warm llmcore providers and embeddings before first use",
    ),
    max_iterations: int = typer.Option(
        100,
        "--max-iterations",
        help="Maximum cognitive cycle iterations",
    ),
    max_cost: float = typer.Option(
        50.0,
        "--max-cost",
        help="Maximum cost in USD",
    ),
    lines: int = typer.Option(
        50,
        "--lines",
        "-n",
        help="Number of log lines to display (for logs action)",
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output file path (for systemd action)",
    ),
) -> None:
    """
    Manage the background daemon for 24/7 autonomous operation.

    The daemon serves an autonomous session, scheduled worktree handoffs, or both.
    It communicates over a Unix domain socket.

    [bold]Actions:[/bold]
        start    Start the daemon with a goal or worktree queue
        stop     Stop the running daemon
        pause    Pause admission of new iterations and handoffs
        resume   Resume admission
        status   Show daemon status
        logs     View recent daemon logs
        systemd  Generate a systemd unit file

    [bold]Examples:[/bold]
        wairu daemon start --goal "Monitor and fix failing tests"
        wairu daemon start --worktree-handoffs
        wairu daemon status
        wairu daemon logs --lines 100
        wairu daemon stop
        wairu daemon systemd --goal "Monitor codebase" --output wairu.service
    """
    from wairu.cli.commands.daemon import daemon_command

    config_path = ctx.obj.get("config_path") if ctx.obj else None
    early_config = ctx.obj.get("early_config", {}) if ctx.obj else {}
    daemon_command(
        action=action,
        goal=goal,
        config=config_path,
        provider=provider,
        model=model,
        engine=engine,
        warm_up=warm_up,
        max_iterations=max_iterations,
        max_cost=max_cost,
        lines=lines,
        output=output,
        early_config=early_config,
        worktree_handoffs=worktree_handoffs,
        workflow_schedules=workflow_schedules,
        **({"worker_trace_dir": worker_trace_dir, "trace_http": trace_http} if worker_trace_dir or trace_http else {}),
        **({"trace_context": True} if trace_context else {}),
        **({"council_trace_dir": council_trace_dir} if council_trace_dir else {}),
        **({"trace_worker_http_bodies": trace_worker_http_bodies} if trace_worker_http_bodies is not None else {}),
        **({"trace_council_http_bodies": trace_council_http_bodies} if trace_council_http_bodies is not None else {}),
        **({"model_trace_dir": model_trace_dir} if model_trace_dir else {}),
        **({"trace_model_http_bodies": trace_model_http_bodies} if trace_model_http_bodies is not None else {}),
    )


@app.command()
def init(
    ctx: typer.Context,
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing configuration",
    ),
) -> None:
    """
    Initialize wairu configuration and project context.

    Creates a configuration file at ~/.config/wairu/config.toml with all
    available options documented. When the current directory looks like a
    project (git repo or a build manifest such as pyproject.toml or
    package.json), also generates a WAIRU.md project context file (F3) —
    injected into every session started inside the project. An existing
    WAIRU.md is never overwritten, even with --force.

    [bold]Examples:[/bold]
        wairu init
        wairu init --force
    """
    import shutil

    from wairu.config import get_default_config_path, get_user_config_path
    from wairu.project_context import looks_like_project, write_wairu_md

    default_config = get_default_config_path()
    user_config = get_user_config_path()
    created_any = False

    # --- User configuration -------------------------------------------------
    if user_config.exists() and not force:
        console.print(f"[yellow]Configuration already exists:[/yellow] {user_config}")
        console.print("[dim]Use --force to overwrite[/dim]")
    elif not default_config.exists():
        console.print("[red]Error:[/red] Default configuration not found in package")
        raise typer.Exit(1)
    else:
        user_config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(default_config, user_config)
        created_any = True
        console.print(f"[green]✓ Configuration created:[/green] {user_config}")
        console.print("\n[dim]Edit this file to customize your settings.[/dim]")
        console.print("[dim]API keys should be set via environment variables:[/dim]")
        console.print("[dim]  export ANTHROPIC_API_KEY=sk-ant-...[/dim]")
        console.print("[dim]  export OPENAI_API_KEY=sk-...[/dim]")

    # --- Project context (F3) ------------------------------------------------
    project_dir = Path.cwd()
    if looks_like_project(project_dir):
        try:
            created = write_wairu_md(project_dir)
        except OSError as e:
            console.print(f"[yellow]Could not write WAIRU.md:[/yellow] {e}")
        else:
            if created is not None:
                created_any = True
                console.print(f"[green]✓ Project context created:[/green] {created}")
                console.print(
                    "[dim]Edit WAIRU.md — it is injected into every wairu session "
                    "started in this project.[/dim]"
                )
            else:
                console.print(
                    f"[dim]WAIRU.md already present in {project_dir} — left untouched.[/dim]"
                )
    else:
        console.print(
            "[dim]No project detected in the current directory — skipping WAIRU.md.[/dim]"
        )

    if not created_any:
        raise typer.Exit(1)


@app.command("host")
def host_command(
    ctx: typer.Context,
    read_only: bool = typer.Option(False, help="Disable controls that change the workspace journal."),
    socket_path: Path | None = typer.Option(None, "--socket", help="Serve an owner-private Linux Unix socket."),
) -> None:
    """Serve the local workspace companion protocol."""
    from wairu.host.protocol import serve_stdio
    from wairu.host.service import HostService
    from wairu.sessions.journal import default_journal

    try:
        service = HostService(default_journal(), str(Path.cwd().resolve()), read_only=read_only,
                              config_path=(ctx.obj or {}).get("config_path"))
        if socket_path is None:
            sys.stdout.flush()
            with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as protocol:
                os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
                serve_stdio(sys.stdin.buffer, protocol, service)
        else:
            import asyncio

            from wairu.host.local_socket import serve_local

            asyncio.run(serve_local(socket_path, service))
    except BrokenPipeError:
        # Prevent a second flush of the closed response pipe on interpreter exit.
        with open(os.devnull, "wb") as discard:
            os.dup2(discard.fileno(), sys.stdout.fileno())
    except KeyboardInterrupt:
        raise typer.Exit(130)
    except ValueError as exc:
        if socket_path is None:
            typer.echo("Wairu host stopped after an internal error.", err=True)
        else:
            typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    except OSError as exc:
        typer.echo(f"Wairu host could not open its transport. {exc.strerror or type(exc).__name__}", err=True)
        raise typer.Exit(1) from exc
    except Exception:
        typer.echo("Wairu host stopped after an internal error.", err=True)
        raise typer.Exit(1)


@app.command("web")
def web_command(
    ctx: typer.Context,
    socket_path: Path = typer.Option(..., "--socket", help="Attach to an owner-private host in this workspace."),
    port: int = typer.Option(0, min=0, max=65535, help="Loopback port. Zero selects a free port."),
    control: bool = typer.Option(False, "--control", help="Enable reviewed operator actions on a writable host."),
    share_origin: str | None = typer.Option(None, help="Opt in to shares with this configured HTTPS tunnel origin."),
    share_port: int = typer.Option(0, min=0, max=65535, help="Separate loopback port for the tunnel upstream."),
) -> None:
    """Open a local browser companion for recorded work."""
    import asyncio

    from wairu.host.web import serve_web

    try:
        settings = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("web", {})
        if not isinstance(settings, dict):
            raise ValueError("[wairu.web] must be a table")
        job_output = {key: settings[key] for key in ("job_poll_ms", "job_output_chars") if key in settings}
        asyncio.run(serve_web(socket_path, Path.cwd().resolve(), port, control, typer.echo,
                              share_origin=share_origin, share_port=share_port, job_output=job_output))
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError) as exc:
        typer.echo(f"Wairu browser companion could not start. {exc}", err=True)
        raise typer.Exit(1) from None


def _main(*, next_profile: bool = False) -> None:
    """Run the packaged CLI with the selected interactive defaults."""
    # CPython may use an ANSI code page for Windows pipes and redirected files.
    if os.name == "nt" and (sys.flags.ignore_environment or not os.environ.get("PYTHONIOENCODING")):
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, TextIOWrapper) and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors=stream.errors)

    # A prepared virtual environment can provide tokenizers without a
    # download on the first provider selection. Respect explicit overrides.
    tokenizer_cache = Path(sys.prefix) / "share" / "tiktoken"
    if tokenizer_cache.is_dir() and "DATA_GYM_CACHE_DIR" not in os.environ:
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(tokenizer_cache))
    try:
        app(obj={"next_profile": True} if next_profile else None)
    except GrimoireStartupError as error:
        console.print(Text(str(error), style="red"))
        sys.exit(1)
    except WairuError as e:
        console.print(f"[red]Error:[/red] {e}")
        logger.debug("Wairu error details", exc_info=True)
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
        sys.exit(130)
    except Exception as e:
        console.print(f"[red]Unexpected error:[/red] {e}")
        logger.exception("Unexpected error")
        sys.exit(1)


def main() -> None:
    _main()


def next_main() -> None:
    _main(next_profile=True)


if __name__ == "__main__":
    main()
