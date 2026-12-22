# src/wairu/cli/commands/run.py
"""
Wairu Run Command - Interactive REPL Mode

This command starts Wairu in interactive mode, providing a conversational
interface powered by llmcore's Darwin cognitive cycle.

Usage:
    wairu run [OPTIONS]

Features:
- Natural language interaction
- REPL commands (/help, /goal, /status, etc.)
- Rich TUI with syntax highlighting
- Session persistence
"""

import asyncio
import importlib.util
import logging
import shlex
import sqlite3
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from wairu.credentials import CredentialError, SessionProviderKeys, load_launch_provider_key, provider_instance_name
from wairu.config.resolver import ExplicitProfileError, require_explicit_profile
from wairu.exceptions import ConfigurationError, GrimoireStartupError, SessionError
from wairu.repl.session import FreshConversation, REPLSession, normalize_engine
from wairu.sessions.required_check import (
    RequiredCheckOverride, RequiredCheckSelection, valid_check_command, valid_check_tail_lines,
)
from wairu.sessions.session_history import SessionSelection
from wairu.tui.components import display_error, display_welcome

if TYPE_CHECKING:
    from wairu.plugins.swarm import TerminalSwarmGrant
    from wairu.repl.startup_route import StartupRoute
    from wairu.sessions.response_schema import ResponseSchema

logger = logging.getLogger(__name__)
console = Console()


@dataclass(frozen=True)
class _ReadyConversation:
    session: REPLSession
    notices: list[str]
    backend: str
    draft: str
    fresh: FreshConversation | None
    welcome: bool
    remember_reloaded_route: bool
    keep_journal_open: bool


async def _discard_conversation(session: REPLSession) -> None:
    try:
        await session.cleanup(discard=True)
    except Exception as exc:
        logger.warning("Unpublished conversation cleanup failed (%s)", type(exc).__name__)


def _load_config_early(config_path: Optional[Path]) -> dict[str, Any]:
    from wairu.config.resolver import resolve_config

    return resolve_config(config_path).values


def _launch_setting(config, key, explicit, source):
    if explicit:
        return explicit, source
    for section in ("wairu", "llmcore"):
        if value := config.get(section, {}).get(key):
            return value, f"launch configuration · {section}.{key}"
    return "default", "built-in default"


def _textual_available() -> bool:
    """Whether the optional ``textual`` package can be imported (F2 "Full").

    A lightweight, import-free probe (``find_spec``) so the check itself never
    pulls textual into a plain ``import wairu.*`` / default ``wairu run``.
    """
    try:
        return importlib.util.find_spec("textual") is not None
    except (ImportError, ValueError):
        return False


def _resolve_textual_launch(tui: Optional[bool], early_config: dict[str, Any]) -> bool:
    """Decide whether ``wairu run`` should launch the full-screen Textual app.

    Tri-state ``--tui/--no-tui`` (F2 "Full"):

    * ``True``  (``--tui``)    → launch the Textual app.
    * ``False`` (``--no-tui``) → never; the standard REPL with rich streaming off.
    * ``None``  (no flag)      → the ``[wairu.interactive] tui`` default
      (itself ``false``), so the plain ``wairu run`` is unchanged.
    """
    if tui is True:
        return True
    if tui is False:
        return False
    interactive: Any = {}
    if isinstance(early_config, dict):
        wairu_cfg = early_config.get("wairu", {})
        if isinstance(wairu_cfg, dict):
            interactive = wairu_cfg.get("interactive", {})
    return bool(interactive.get("tui", False)) if isinstance(interactive, dict) else False


def record_turns_enabled(
    config: dict[str, Any], override: bool | None, *, next_profile: bool = False,
) -> bool:
    if override is not None:
        return override
    if next_profile:
        return True
    wairu = config.get("wairu", {})
    interactive = wairu.get("interactive", {}) if isinstance(wairu, dict) else {}
    return isinstance(interactive, dict) and interactive.get("record_turns") is True


def run_command(
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    session: Optional[str] = None,
    tui: Optional[bool] = None,
    early_config: Optional[dict[str, Any]] = None,
    persona: Optional[str] = None,
    engine: Optional[str] = None,
    tui_backend: Optional[str] = None,
    record_turns: bool | None = None,
    resume_turn: str | None = None,
    budget: str | None = None,
    pool: str | None = None,
    trace_dir: Path | None = None,
    trace_context: bool = False,
    trace_workers: bool = False,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    trace_worker_http_bodies: int | None = None,
    continue_session: bool = False,
    resume_session: str | None = None,
    next_profile: bool = False,
    effort: str | None = None,
    route: str | None = None,
    key_from_dotenv: tuple[Path, str] | None = None,
    response_schema: "ResponseSchema | None" = None,
    tool_round_limit: int | None = None,
    tool_schema_budget_override: int | None = None,
    required_check: str | None = None,
    require_edit: list[str] | None = None,
    reserve_check_round: bool = False,
    check_tail_lines: int | None = None,
) -> None:
    """
    Start Wairu in interactive REPL mode.

    Args:
        config: Path to configuration file
        provider: LLM provider override
        model: Model ID or INSTANCE:MODEL override
        effort: Explicit reasoning effort for a new direct session
        route: Profile-local named provider, model and effort
        session: Session ID to resume
        tui: Tri-state interface selector (F2 "Full"). ``True`` (``--tui``)
            launches the full-screen Textual app; ``False`` (``--no-tui``) uses
            the standard prompt_toolkit REPL with rich streaming disabled;
            ``None`` (no flag) defers to ``[wairu.interactive] tui`` (default
            false → the standard streaming REPL, unchanged).
        early_config: Pre-loaded config dict (to avoid re-loading)
        persona: Persona to activate at start (F7); overrides
            [wairu.persona] default. None uses the config default (off).
        engine: Runtime engine to start in — "lite" (default), "darwin", or
            "auto". None defers to the config default ([wairu.darwin]
            repl_routing → auto, else lite). Switchable at runtime via /engine.
        record_turns: Override the interactive profile's recording preference.
        continue_session: Reopen the latest recorded conversation in this workspace.
        resume_session: Reopen a recorded conversation by ID in this workspace.
        next_profile: Default to recorded turns, scoped instructions and terminal AVUI.
    """
    try:
        require_explicit_profile(config)
    except ExplicitProfileError as error:
        raise ConfigurationError(str(error)) from None
    guarded_darwin = budget is not None and normalize_engine(engine) == "darwin"
    if budget is not None and normalize_engine(engine) == "auto":
        raise ConfigurationError("Select --engine lite or --engine darwin for a budgeted run.")
    if guarded_darwin and record_turns is False:
        raise ConfigurationError("Guarded Darwin requires recording. Omit --no-record-turns.")
    if reserve_check_round and required_check is None:
        raise ConfigurationError("Use --reserve-check-round with --require-check.")
    if check_tail_lines is not None and (required_check is None or not valid_check_tail_lines(check_tail_lines)):
        raise ConfigurationError("Use --check-tail-lines with --require-check and a preview of 1 to 2000 lines.")
    check_selection: RequiredCheckOverride = required_check
    if required_check is not None:
        if not valid_check_command(required_check):
            raise ConfigurationError("--require-check requires a nonempty command of at most 8192 characters.")
        if resume_turn is not None:
            raise ConfigurationError("Omit --require-check with --resume-turn. The pending turn uses its saved verifier.")
        if normalize_engine(engine) == "darwin":
            if continue_session or resume_session is not None:
                raise ConfigurationError("Omit --require-check when resuming a Darwin conversation with its saved verifier.")
            if reserve_check_round:
                raise ConfigurationError("--reserve-check-round configures recorded Lite. Darwin runs its verifier at completion.")
        else:
            if record_turns is False or (engine is not None and normalize_engine(engine) != "lite"):
                raise ConfigurationError("--require-check requires recorded Lite or explicit --engine darwin.")
            engine, record_turns = "lite", True
        if reserve_check_round:
            if tool_round_limit is not None and tool_round_limit < 2:
                raise ConfigurationError("--reserve-check-round needs at least two tool rounds.")
        if reserve_check_round or check_tail_lines is not None:
            check_selection = RequiredCheckSelection(required_check, reserve_check_round or None, check_tail_lines)
    required_edit_paths = None
    if require_edit:
        from wairu.sessions.required_edits import prepare_edit_paths

        if (resume_turn is not None or record_turns is False or tool_round_limit == 0
                or (engine is not None and normalize_engine(engine) != "lite")):
            raise ConfigurationError("--require-edit requires new recorded Lite turns with file tools.")
        try:
            required_edit_paths = prepare_edit_paths(Path.cwd(), require_edit)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
        engine, record_turns = "lite", True
    from wairu.router import is_auto_model

    if key_from_dotenv is not None:
        if budget is not None or pool is not None or (
            engine is not None and normalize_engine(engine) != "lite"
        ):
            raise ConfigurationError("--key-from-dotenv requires a direct Lite session.")
        engine = "lite"
    resume_route_override = False
    conversation_selector = continue_session or resume_session is not None
    if conversation_selector:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_history import UnknownRecordedSession, browse_sessions, select_session

        if continue_session and resume_session is not None:
            raise ConfigurationError("Use either --continue or --resume.")
        selector = "--continue" if continue_session else "--resume"
        if session is not None or resume_turn is not None:
            raise ConfigurationError(f"{selector} conflicts with --session and --resume-turn.")
        if record_turns is False:
            raise ConfigurationError(f"{selector} requires recorded turns. Omit --no-record-turns.")
        if any(value is not None for value in (persona, budget, pool)):
            raise ConfigurationError(f"{selector} loads the saved conversation. Omit persona and budget options.")
        resume_route_override = any(value is not None for value in (provider, model, effort, route))
        if is_auto_model(model):
            raise ConfigurationError(f"Choose a direct model with {selector}. Use /model auto after reopening to enable routing.")
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if resume_session is not None:
            try:
                selection = select_session(journal, workspace, resume_session)
            except UnknownRecordedSession as exc:
                raise ConfigurationError(f"{exc}. Use wairu session list to find a session ID.") from None
        else:
            recent = browse_sessions(journal, workspace, limit=1)["sessions"]
            if not recent:
                raise ConfigurationError(
                    "No recorded conversations in this workspace. Start with wairu run --record-turns."
                )
            [latest] = recent
            selection = SessionSelection(latest["session_id"], latest["resume_turn_id"],
                                         engine=latest.get("resume_engine"))
        selected_engine = selection.engine or "lite"
        if engine is not None and normalize_engine(engine) not in ("auto", selected_engine):
            raise ConfigurationError(f"{selector} uses the saved {selected_engine.title()} engine.")
        session, resume_turn = selection.session_id, selection.turn_id
        engine = "auto" if normalize_engine(engine) == "auto" else selected_engine
        if engine in ("lite", "auto"):
            record_turns = True

    use_saved_key_route = (key_from_dotenv is not None and not resume_route_override
                           and (resume_turn is not None or conversation_selector))
    if use_saved_key_route and any(value is not None for value in (provider, model, effort, route)):
        raise ConfigurationError("Omit route options when using --key-from-dotenv with --resume-turn. The turn uses its saved route.")
    if record_turns is False and resume_turn is not None:
        raise ConfigurationError("--no-record-turns conflicts with --resume-turn.")
    from wairu.repl.route_picker import EFFORTS, parse_launch_model

    if effort is not None:
        effort = effort.casefold()
        if effort not in ("default", *EFFORTS):
            raise ConfigurationError(f"Choose --effort from default, {', '.join(EFFORTS)}.")
        if is_auto_model(model) or (resume_turn is not None and not resume_route_override) or pool is not None:
            raise ConfigurationError("--effort requires a new direct route.")
    named_launch_route = None
    try:
        if route is None:
            provider, model, qualified = parse_launch_model(
                config, provider, model, load_dotenv_file=key_from_dotenv is None,
            )
        else:
            from wairu.repl.startup_route import read_named_launch_route

            if (any(value is not None for value in (provider, model, effort, budget, pool))
                    or (resume_turn is not None and not resume_route_override)):
                raise ValueError("Use --route without --provider, --model, --effort, --resume-turn, --budget or --pool.")
            named_launch_route = read_named_launch_route(
                config, route, **({"load_dotenv_file": False} if key_from_dotenv is not None else {}),
            )
            qualified = False
        if key_from_dotenv is not None and not use_saved_key_route and named_launch_route is None:
            provider = provider_instance_name(provider)
            if provider is None or (is_auto_model(model) and not qualified):
                raise ValueError("--key-from-dotenv requires --provider, --model INSTANCE:MODEL or --route for a direct route.")
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from None
    # A provider-qualified model called 'auto' is still an exact model ID.
    split_route = (
        provider is not None and model is not None and not is_auto_model(model)
        and normalize_engine(engine) != "darwin"
    )
    exact_launch = effort is not None or qualified or split_route
    direct_launch = route is None and (budget is None or effort is not None) and (
        resume_route_override or (exact_launch and resume_turn is None)
    )
    if named_launch_route is not None:
        if engine is not None and normalize_engine(engine) != "lite":
            raise ConfigurationError("--route requires the Lite engine.")
        engine = "lite"
    # Use provided early_config or load fresh (for direct invocation without CLI)
    if early_config is None:
        early_config = _load_config_early(config)
    record_turns = not guarded_darwin and record_turns_enabled(early_config, record_turns, next_profile=next_profile)
    if response_schema is not None:
        if normalize_engine(engine) == "darwin":
            darwin = early_config.get("wairu", {}).get("darwin", {})
            darwin_records = isinstance(darwin, dict) and darwin.get("repl_record_turns", record_turns) is True
            if not guarded_darwin and not darwin_records:
                raise ConfigurationError("Set [wairu.darwin] repl_record_turns = true to select a response schema in Darwin.")
        else:
            if (engine is not None and normalize_engine(engine) not in ("lite", "auto")) or not record_turns:
                raise ConfigurationError("Interactive response schemas require a recorded engine profile.")
            engine = engine or "lite"
    engine_is_default = next_profile and engine is None
    if engine_is_default:
        engine = "lite"
    if budget is not None and (not (record_turns or guarded_darwin) or resume_turn is not None):
        raise ConfigurationError("--budget requires a new recorded Lite or Darwin conversation.")
    if pool is not None and (not pool.strip() or budget is None or provider is not None or model is not None):
        raise ConfigurationError("--pool requires --budget and selects the route for recorded turns.")

    interactive = early_config.get("wairu", {}).get("interactive", {})
    backend = tui_backend or ("avui" if next_profile else interactive.get("tui_backend") or "textual")
    if tui_backend and tui is False:
        raise ConfigurationError("--tui-backend conflicts with --no-tui.")
    automatic_avui = next_profile and tui is None and tui_backend is None
    fullscreen = bool(tui_backend) or (
        sys.stdin.isatty() and sys.stdout.isatty() if automatic_avui else _resolve_textual_launch(tui, early_config)
    )
    if fullscreen and backend not in ("avui", "textual"):
        raise ConfigurationError("Choose the avui or textual TUI backend.")
    launch_textual = fullscreen and backend == "textual"
    launch_avui = fullscreen and backend == "avui"
    if launch_avui:
        try:
            from wairu.tui.avui_app import WairuAvui  # noqa: F401
        except ImportError as exc:
            if not automatic_avui:
                raise ConfigurationError(
                    "Install the AVUI Python wheel and its dependencies in Wairu's environment."
                ) from exc
            console.print("[yellow]AVUI is unavailable. Opening the classic terminal.[/yellow]")
            launch_avui = False
    # Rich streaming stays on unless the user explicitly passed --no-tui (the
    # full-screen app also relies on the streaming callbacks being wired).
    enable_streaming = tui is not False

    try:
        asyncio.run(
            _run_conversations(
                config=config,
                provider=provider,
                model=model,
                session_id=session,
                enable_tui=enable_streaming,
                early_config=early_config,
                persona=persona,
                engine=engine,
                **({"engine_is_default": True}
                   if engine_is_default and (session is not None or resume_turn is not None) else {}),
                launch_textual=launch_textual,
                **({"launch_effort": effort or "default"}
                   if direct_launch and (effort is not None or model is not None or provider is None) else {}),
                **({"named_launch_route": named_launch_route} if named_launch_route is not None else {}),
                **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
                **({"launch_avui": True} if launch_avui else {}),
                **({"record_turns": True} if record_turns else {}),
                **({"next_profile": True, "scoped_instructions_default": True, "batch_reads_default": True}
                   if next_profile else {}),
                **({"resume_turn": resume_turn} if resume_turn else {}),
                **({"conversation_resume": True} if conversation_selector else {}),
                **({"resume_route_override": True} if resume_route_override else {}),
                **({"budget": budget} if budget is not None else {}),
                **({"pool": pool} if pool is not None else {}),
                **({"response_schema": response_schema} if response_schema is not None else {}),
                **({"required_check": check_selection} if check_selection is not None else {}),
                **({"required_edit_paths": required_edit_paths} if required_edit_paths else {}),
                **({"tool_round_limit": tool_round_limit} if tool_round_limit is not None else {}),
                **({"tool_schema_budget_override": tool_schema_budget_override}
                   if tool_schema_budget_override is not None else {}),
                **({"trace_dir": trace_dir, "trace_context": trace_context} if trace_dir is not None else {}),
                **({"trace_workers": True} if trace_workers else {}),
                **({"trace_http": True} if trace_http else {}),
                **({"trace_http_bodies": trace_http_bodies} if trace_http_bodies is not None else {}),
                **({"trace_worker_http_bodies": trace_worker_http_bodies} if trace_worker_http_bodies is not None else {}),
            )
        )
    except KeyboardInterrupt:
        console.print("\n[dim]Session saved. Goodbye![/dim]")
    except GrimoireStartupError:
        raise
    except Exception as e:
        display_error(f"Failed to start interactive mode: {e}")
        logger.exception("Run command failed")
        raise


async def _run_conversations(**options) -> None:
    launch_route = {key: options.get(key) for key in ("provider", "model", "persona", "launch_effort")}
    if options.get("resume_route_override"):
        launch_route.clear()
    provider_keys = SessionProviderKeys(isolated_launch=options.get("key_from_dotenv") is not None)
    prepared = None

    async def prepare_reload(active, selection):
        nonlocal prepared
        from wairu.repl.config_reload import ProfileReloadRejected, check_prepared_reload

        next_options = {key: value for key, value in options.items()
                        if key not in ("key_from_dotenv", "resume_route_override", "resume_draft", "resume_swarm_grant")}
        next_options.update(session_id=selection.target_session, resume_turn=None, fresh=selection)
        candidate = None
        try:
            next_options["early_config"] = await asyncio.to_thread(_load_config_early, options["config"])
            candidate = await _prepare_interactive(**next_options, provider_keys=provider_keys, staging=True)
            await check_prepared_reload(active, candidate.session, selection.persona)
        except (ProfileReloadRejected, GrimoireStartupError) as exc:
            raise ValueError(f"Reload rejected. The current conversation is still active. {exc}") from None
        except Exception as exc:
            logger.warning("Profile reload preparation failed (%s)", type(exc).__name__)
            raise ValueError("Reload rejected during startup. The current conversation is still active. "
                             "Use /settings --diff to inspect the profile.") from None
        else:
            prepared, candidate = candidate, None
            options["early_config"] = next_options["early_config"]
        finally:
            if candidate is not None:
                await _discard_conversation(candidate.session)

    try:
        while True:
            ready, prepared = prepared, None
            selection = await _run_interactive(**options, provider_keys=provider_keys,
                                               prepared=ready, prepare_reload=prepare_reload)
            options.pop("key_from_dotenv", None)
            options.pop("resume_draft", None)
            options.pop("resume_swarm_grant", None)
            options.pop("resume_route_override", None)
            if isinstance(selection, FreshConversation):
                if selection.reloading and prepared is None:
                    options["early_config"] = await asyncio.to_thread(_load_config_early, options["config"])
                options.update(session_id=selection.target_session, resume_turn=None, fresh=selection)
                continue
            if not isinstance(selection, SessionSelection):
                return
            options.pop("fresh", None)
            options.update(session_id=selection.session_id, resume_turn=selection.turn_id, record_turns=True,
                           engine=selection.engine or ("lite" if selection.turn_id is None else None),
                           engine_is_default=False, provider=None, model=None, persona=None, budget=None, pool=None,
                           launch_effort=None, conversation_resume=True,
                           required_check=selection.required_check_override)
            options.pop("named_launch_route", None)
            if selection.draft:
                options["resume_draft"] = selection.draft
            if selection.swarm_grant is not None:
                options["resume_swarm_grant"] = selection.swarm_grant
            if selection.turn_id is None:
                options.update(launch_route)
    finally:
        try:
            if prepared is not None:
                await _discard_conversation(prepared.session)
        finally:
            provider_keys.clear()


async def _prepare_interactive(
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    session_id: Optional[str],
    enable_tui: bool,
    early_config: dict[str, Any],
    persona: Optional[str] = None,
    engine: Optional[str] = None,
    engine_is_default: bool = False,
    launch_textual: bool = False,
    launch_avui: bool = False,
    next_profile: bool = False,
    record_turns: bool = False,
    resume_turn: str | None = None,
    budget: str | None = None,
    pool: str | None = None,
    trace_dir: Path | None = None,
    trace_context: bool = False,
    trace_workers: bool = False,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    trace_worker_http_bodies: int | None = None,
    fresh: FreshConversation | None = None,
    provider_keys: SessionProviderKeys | None = None,
    key_from_dotenv: tuple[Path, str] | None = None,
    conversation_resume: bool = False,
    resume_route_override: bool = False,
    launch_effort: str | None = None,
    named_launch_route: "StartupRoute | None" = None,
    resume_draft: str = "",
    response_schema: "ResponseSchema | None" = None,
    scoped_instructions_default: bool = False,
    batch_reads_default: bool = False,
    tool_round_limit: int | None = None,
    tool_schema_budget_override: int | None = None,
    required_check: RequiredCheckOverride = None,
    required_edit_paths: list[str] | None = None,
    staging: bool = False,
    resume_swarm_grant: "TerminalSwarmGrant | None" = None,
) -> _ReadyConversation:
    """Build an interactive session before it takes over the terminal."""
    from wairu import __version__
    from wairu.repl.session import VALID_ENGINES
    from wairu.router import is_auto_model

    if resume_route_override or (key_from_dotenv is not None and session_id is not None and resume_turn is None):
        from wairu.sessions.coding_receipts import pending_interactive
        from wairu.sessions.journal import default_journal

        workspace = str(Path.cwd().resolve())
        pending = await asyncio.to_thread(pending_interactive, default_journal(), workspace, session_id)
        if pending is not None:
            raise ConfigurationError(f"Turn {pending} is pending. Reopen it with the saved route and finish or archive it first.")

    if fresh is not None:
        provider, model, persona, engine = fresh.provider, fresh.model, fresh.persona, fresh.engine
        record_turns, budget, pool = fresh.record_turns, fresh.budget, fresh.pool
        tool_round_limit = fresh.tool_round_limit
        tool_schema_budget_override = fresh.tool_schema_budget_override
        required_check = fresh.required_check_override
        launch_effort = None
        named_launch_route = None
        if fresh.reloading and budget is None:
            if fresh.manual_route:
                launch_effort = fresh.effort or "default"
            else:
                provider = model = None
    reopen_in_auto = not engine_is_default and normalize_engine(engine) == "auto"
    saved_darwin_route = darwin = None
    if resume_turn is not None:
        from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording

        try:
            darwin = await asyncio.to_thread(find_darwin_recording, resume_turn, include_interactive=True)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None
        if darwin is not None:
            if darwin.writer.category != INTERACTIVE_DARWIN_RECORDING:
                raise ConfigurationError("Resume a headless turn with wairu --resume-turn ID.")
            if session_id is not None and darwin.writer.parent != session_id:
                raise ConfigurationError("The recorded turn belongs to a different session.")
            session_id = darwin.writer.parent
            if (resume_route_override or key_from_dotenv is not None
                    or any(value is not None for value in (budget, pool, provider, model, launch_effort, named_launch_route, persona))
                    or (engine is not None and not engine_is_default and normalize_engine(engine) not in ("darwin", "auto"))):
                raise ConfigurationError("Reopen this Darwin turn with its saved engine, persona, budget and route.")
            from wairu.sessions.session_history import select_session

            selected = await asyncio.to_thread(select_session, darwin.writer.journal, darwin.writer.workspace, session_id)
            if selected.turn_id != darwin.writer.id:
                raise ConfigurationError(
                    f"Current recorded turn is {selected.turn_id}. Use wairu --resume {shlex.quote(session_id)} "
                    f"to reopen or wairu session show {shlex.quote(session_id)} --at-turn {darwin.writer.id} "
                    "to read an earlier settled turn."
                )
            await asyncio.to_thread(darwin.load)
    if fresh is None and session_id is not None and resume_turn is None:
        from wairu.sessions.darwin_parent_spending import PARENT_SPEND
        from wairu.sessions.darwin_recording import latest_interactive_darwin
        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_forks import read_rewind_guard

        guarded = await asyncio.to_thread(latest_interactive_darwin, session_id, prefer_pending=True)
        if guarded is not None and guarded.opening.get(PARENT_SPEND) is not None:
            if ((engine is not None and not engine_is_default and normalize_engine(engine) != "darwin")
                    or any(value is not None for value in (budget, pool, provider, model, launch_effort, named_launch_route))):
                raise ConfigurationError("Reopen this guarded Darwin conversation with its saved engine, budget and route.")
            darwin = guarded
        guard = await asyncio.to_thread(read_rewind_guard, default_journal(), str(Path.cwd().resolve()), session_id)
        if guard is not None:
            if resume_route_override:
                raise ConfigurationError("This branch uses its recorded budget. Reopen it with the saved route.")
            if (budget is not None and budget != guard["budget"]) or (pool is not None and pool != guard["pool"]):
                raise ConfigurationError("Open this branch under its recorded budget and provider pool.")
            budget, pool = guard["budget"], guard["pool"]
            if named_launch_route is not None:
                raise ConfigurationError("Open this guarded branch without --route.")
            guard_engine = guard.get("engine", "lite")
            if engine is not None and not engine_is_default and normalize_engine(engine) not in (guard_engine, "auto"):
                raise ConfigurationError(f"Open this guarded branch in recorded {guard_engine.title()}.")
            if pool is not None and any(value is not None for value in (provider, model, launch_effort)):
                raise ConfigurationError("Open this guarded branch without route overrides.")
            engine, record_turns = guard_engine, guard_engine == "lite"

    if darwin is not None:
        from wairu.sessions.darwin_parent_spending import PARENT_SPEND
        from wairu.sessions.fly_checkpoint import FlyDarwinRoute

        spend = darwin.opening.get(PARENT_SPEND)
        engine = "auto" if reopen_in_auto and spend is None else "darwin"
        record_turns = engine == "auto"
        if spend is not None:
            budget, pool = spend["budget"], spend.get("pool", {}).get("name")
        saved_darwin_route = FlyDarwinRoute.from_extra(darwin.opening)
        provider, model = saved_darwin_route.provider, saved_darwin_route.model
        launch_effort = darwin.opening.get("effort")
        persona = darwin.opening.get("persona_name", persona)

    darwin_pool = pool is not None and normalize_engine(engine) == "darwin"
    if darwin_pool and saved_darwin_route is None:
        from llmcore.api import LLMCore

        from wairu.sessions.darwin_parent_spending import parent_pool_anchor

        try:
            provider, model = parent_pool_anchor(LLMCore.load_config(str(config) if config else None), pool)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None
    explicit_launch_route = any(value is not None for value in (provider, model, launch_effort, named_launch_route))
    route_source = "recorded turn" if saved_darwin_route else "previous chat" if fresh is not None else "launch option"
    provider_source = model_source = route_source
    receipts = None
    if (resume_turn is None and fresh is None and session_id is not None and record_turns and darwin is None
            and normalize_engine(engine) != "darwin"
            and not resume_route_override and key_from_dotenv is None
            and all(value is None for value in (provider, model, launch_effort, named_launch_route, persona, budget, pool))):
        from wairu.repl.recovery import pending_conversation_answer

        receipts = await pending_conversation_answer(str(Path.cwd().resolve()), session_id, config)
        if receipts is not None:
            resume_turn = receipts.id
    if resume_turn and darwin is None:
        from wairu.sessions.coding_receipts import CodingReceipts
        from wairu.sessions.journal import default_journal

        workspace, journal = str(Path.cwd().resolve()), default_journal()
        if receipts is None:
            receipts = CodingReceipts(journal, workspace, resume_turn)
            await asyncio.to_thread(receipts.load)
        if not receipts.interactive:
            raise ConfigurationError("Resume a headless turn with wairu --resume-turn ID.")
        if engine is not None and not engine_is_default and normalize_engine(engine) not in ("lite", "auto"):
            raise ConfigurationError("Reopen this turn with its saved Lite engine.")
        engine = "auto" if reopen_in_auto and receipts.budget_id is None else "lite"
        parent = receipts.opened["parent_session"]
        if session_id is not None and session_id != parent:
            raise ConfigurationError("The recorded turn belongs to a different session.")
        receipts.parent = session_id = parent
        if resume_route_override and receipts.budget_id is not None:
            raise ConfigurationError("This conversation uses its recorded budget. Reopen it with the saved route.")
        if resume_route_override and receipts.closed is None and receipts.archived is None:
            raise ConfigurationError(f"Turn {receipts.id} is pending. Reopen it with the saved route and finish or archive it first.")
        pool = receipts.pool_name
        if pool and (provider is not None or model is not None):
            raise ConfigurationError("Resume this turn with its recorded pool and omit --provider and --model.")
        if not resume_route_override:
            if provider is None:
                provider, provider_source = receipts.opened["provider"], "recorded turn"
            if model is None:
                model, model_source = receipts.opened["model"], "recorded turn"
        persona = persona if persona is not None else receipts.opened["persona"]

    resume_darwin = (
        darwin if darwin is not None and resume_turn is not None and (darwin.pending or not conversation_resume)
        else None
    )

    if resume_route_override and provider is None and named_launch_route is None:
        from types import SimpleNamespace

        from wairu.repl.model_catalog import session_provider_scope
        from wairu.repl.startup_route import read_session_route

        try:
            saved = await asyncio.to_thread(read_session_route, config, workspace, session_id)
            if saved and saved.selected:
                choice = saved.selected.choice
                scope = await asyncio.to_thread(session_provider_scope, SimpleNamespace(config_path=config), choice.provider)
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
            raise ConfigurationError("Could not read the saved route. Choose a provider with --model INSTANCE:MODEL.") from None
        if saved and saved.selected:
            if scope != saved.selected.scope:
                raise ConfigurationError("The saved provider configuration changed. Choose a provider with --model INSTANCE:MODEL.")
            provider, provider_source = choice.provider, "saved conversation route"
            if model is None:
                model, model_source = choice.model, "saved conversation route"
        elif receipts is not None:
            provider, provider_source = receipts.opened["provider"], "recorded turn"
            if model is None:
                model, model_source = receipts.opened["model"], "recorded turn"

    # F2 "Full": if the full-screen app was requested but textual is not
    # installed, degrade gracefully to the standard REPL with a clear message
    # (never crash — the minimal-deps install has no textual).
    if launch_textual and not _textual_available():
        console.print(
            "[yellow]The --tui full-screen interface needs the optional "
            "'textual' package, which is not installed.[/yellow]"
        )
        console.print(
            "[dim]Install it with: pip install 'wairu[tui]'. "
            "Falling back to the standard REPL.[/dim]"
        )
        launch_textual = False

    # Validate --engine early so a typo warns loudly instead of silently
    # deferring to the config default inside REPLSession.
    if engine is not None and normalize_engine(engine) is None:
        console.print(
            f"[yellow]Unknown engine '{engine}' — ignoring "
            f"(choose one of: {', '.join(VALID_ENGINES)}).[/yellow]"
        )
        engine = None

    # F5 smart router: an explicit CLI --provider or --model pins the session
    # (never routed — same rule as `wairu fly`); the special value
    # `--model auto` instead opts in to routing for this session.
    router_enabled = fresh.router_enabled if fresh is not None else None
    explicit_model = any(value is not None for value in (provider, model, launch_effort, named_launch_route))
    if launch_effort is None and is_auto_model(model):
        model = None
        explicit_model = False
        router_enabled = True
    if pool:
        router_enabled = False

    startup_route, startup_notice = named_launch_route, ""
    if (fresh is None and session_id is None and receipts is None and budget is None and not pool
            and not explicit_model and router_enabled is not True):
        from wairu.repl.startup_route import read_startup_route

        try:
            startup_route = await asyncio.to_thread(read_startup_route, config)
        except (OSError, sqlite3.Error, TypeError, KeyError, ValueError):
            startup_notice = "Could not read the saved startup route. Using configuration."

    if named_launch_route is not None:
        provider, model = named_launch_route.choice.provider, named_launch_route.choice.model
        provider_source = model_source = "named launch route"
    launch_key_provider = None
    if key_from_dotenv is not None:
        from types import SimpleNamespace

        saved_key_route = receipts.opened.get("interactive_key_route") if receipts is not None else None
        destination = None
        scope = startup_route.scope if startup_route is not None else None
        if not resume_route_override and (conversation_resume or receipts is not None):
            if budget is not None or (receipts is not None and receipts.budget_id is not None):
                raise ConfigurationError("--key-from-dotenv requires a direct, unbudgeted Lite session.")
            if conversation_resume and (receipts is None or receipts.closed is not None):
                from wairu.repl.startup_route import read_session_route

                try:
                    saved = await asyncio.to_thread(
                        read_session_route, config, str(Path.cwd().resolve()), session_id,
                    )
                except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
                    raise ConfigurationError(
                        "Could not read the saved conversation route. Choose --model INSTANCE:MODEL."
                    ) from None
                if saved is not None:
                    if saved.selected is None:
                        raise ConfigurationError("Choose a direct route with --model INSTANCE:MODEL to supply a key file.")
                    startup_route = saved.selected
                    provider, model = startup_route.choice.provider, startup_route.choice.model
                    provider_source = model_source = "saved conversation route"
                    scope, destination = startup_route.scope, saved.credential_destination
                    if (destination is None and saved_key_route is not None
                            and (provider, scope) == (saved_key_route["provider"], saved_key_route["scope"])):
                        destination = saved_key_route["destination"]
                    if destination is None:
                        raise ConfigurationError(
                            "The saved conversation route has no credential destination. Use --model INSTANCE:MODEL."
                        )
            if startup_route is None:
                if receipts is None:
                    raise ConfigurationError("No saved direct route for this conversation. Choose --model INSTANCE:MODEL.")
                if saved_key_route is None:
                    raise ConfigurationError(
                        "This turn has no recorded credential destination. Reopen with its original route and use /auth session."
                    )
                scope, destination = saved_key_route["scope"], saved_key_route["destination"]
        launch_key_provider = provider
        try:
            provider_keys = await asyncio.to_thread(
                load_launch_provider_key, SimpleNamespace(config_path=config), launch_key_provider, key_from_dotenv,
                scope=scope, expected_destination=destination, session_keys=provider_keys,
            )
        except CredentialError as exc:
            raise ConfigurationError(str(exc)) from None
    effective_provider, provider_source = _launch_setting(early_config, "default_provider", provider, provider_source)
    effective_model, model_source = _launch_setting(early_config, "default_model", model, model_source)
    provider_default_model = provider is not None and model is None and (
        launch_effort is not None or (fresh is None and (receipts is None or resume_route_override))
    )
    route_sources = {"provider": provider_source, "model": model_source}
    if pool:
        route_sources = {"pool": "recorded turn" if receipts is not None else route_source}
    elif provider_default_model:
        route_sources["model"] = "provider default selection"
    if launch_effort is not None:
        route_sources["effort"] = route_source
    restore_session_route = bool(
        session_id is not None and fresh is None and not explicit_launch_route and budget is None and not pool
        and key_from_dotenv is None
        and (receipts is None or (conversation_resume and receipts.closed is not None and receipts.budget_id is None))
    )

    # Display welcome banner with actual values. Skipped for the full-screen
    # app — it renders its own header, and a rich banner would flash then be
    # cleared when the alternate screen takes over.
    display_after_initialize = (
        startup_route is not None or restore_session_route or launch_effort is not None or provider_default_model
        or (not pool and effective_provider != "default" and effective_model == "default")
    )
    if not staging and not display_after_initialize and not (launch_textual or launch_avui):
        display_welcome(
            version=__version__,
            provider="pool" if pool else effective_provider,
            model=escape(pool) if pool else effective_model,
            session_id=session_id,
        )

    # Initialize REPL session.
    # Pass the effective (resolved) provider/model so the session always has
    # the correct values even when no CLI overrides were given.
    repl_session = REPLSession(
        config_path=config,
        provider=None if pool and not darwin_pool else (effective_provider if effective_provider != "default" else provider),
        model=None if (pool and not darwin_pool) or provider_default_model else (effective_model if effective_model != "default" else model),
        session_id=session_id,
        enable_tui=enable_tui,
        explicit_model=explicit_model,
        router_enabled=router_enabled,
        persona=persona,
        engine=engine,
        provider_keys=provider_keys,
        **({"launch_key_provider": launch_key_provider} if launch_key_provider is not None else {}),
        route_sources=route_sources,
        **({"launch_effort": launch_effort} if launch_effort is not None else {}),
        **({"launch_provider_default": True} if provider_default_model and launch_effort is None else {}),
        **({"restore_session_route": True} if restore_session_route else {}),
        **({"startup_route": startup_route} if startup_route else {}),
        **({"startup_route_is_explicit": True} if startup_route and (named_launch_route or launch_key_provider) else {}),
        **({"record_turns": True} if record_turns else {}),
        **({"next_profile": True} if next_profile else {}),
        **({"scoped_instructions_default": True} if scoped_instructions_default else {}),
        **({"batch_reads_default": True} if batch_reads_default else {}),
        **({"response_schema": response_schema} if response_schema is not None else {}),
        **({"required_check": required_check} if required_check is not None else {}),
        **({"required_edit_paths": required_edit_paths} if required_edit_paths else {}),
        **({"tool_round_limit": tool_round_limit} if tool_round_limit is not None else {}),
        **({"tool_schema_budget_override": tool_schema_budget_override} if tool_schema_budget_override is not None else {}),
        **({"resume_turn": receipts} if receipts else {}),
        **({"resume_swarm_grant": resume_swarm_grant} if resume_swarm_grant is not None else {}),
        **({"resume_darwin_turn": resume_darwin} if resume_darwin is not None else {}),
        **({"budget": budget} if budget is not None else {}),
        **({"pool": pool} if pool and receipts is None else {}),
        **({"trace_dir": trace_dir, "trace_context": trace_context} if trace_dir is not None else {}),
        **({"trace_workers": True} if trace_workers else {}),
        **({"trace_http": True} if trace_http else {}),
        **({"trace_http_bodies": trace_http_bodies} if trace_http_bodies is not None else {}),
        **({"trace_worker_http_bodies": trace_worker_http_bodies} if trace_worker_http_bodies is not None else {}),
    )

    try:
        if staging:
            repl_session._staging_profile_reload = True
        if fresh is not None and fresh.reloading:
            repl_session._session_start_hook_fired = True
        # Initialize session (loads config, creates agent)
        await repl_session.initialize()
        if launch_key_provider is not None and repl_session._llmcore is None:
            raise ConfigurationError(repl_session.startup_route_notice or "Could not activate the route with the imported key.")
        if fresh is not None and not fresh.reloading and fresh.worker_route is not None:
            await repl_session.restore_worker_route(fresh.worker_route)
        startup_notice = repl_session.startup_route_notice or startup_notice
        show_model_notice = not (repl_session.startup_credential_missing and repl_session.has_turn_to_resume)
        notices = [startup_notice] if startup_notice and show_model_notice else []
        if record_turns and session_id is None and fresh is None and not launch_textual:
            from wairu.sessions.journal import default_journal
            from wairu.sessions.session_history import has_pending_workspace_conversation

            try:
                pending = await asyncio.to_thread(
                    has_pending_workspace_conversation, default_journal(), str(Path.cwd().resolve()),
                )
            except (OSError, sqlite3.Error) as exc:
                logger.debug("Could not inspect pending workspace conversations: %s", exc)
            else:
                if pending:
                    notices.append("This workspace has unfinished turns. Use /resume --pending to reopen one.")
        if show_model_notice and getattr(repl_session, "needs_model_selection", False) is True:
            notices.append("No active model. Use /model to choose a route or /provider to set up a key.")
        if fresh is not None:
            repl_session.manual_route = fresh.manual_route
            if not fresh.reloading or launch_effort is None:
                repl_session.reasoning_effort = fresh.effort
                repl_session.listed_effort_required = fresh.listed_effort_required
            if fresh.persona is None and repl_session.active_persona is not None:
                repl_session.clear_persona()
        from wairu.sessions.tool_dispatch import keep_coding_journal_open_from_config

        return _ReadyConversation(
            repl_session, notices, "avui" if launch_avui else "textual" if launch_textual else "classic",
            resume_draft, fresh, display_after_initialize or staging,
            bool(fresh and fresh.reloading and launch_effort is not None and not repl_session.needs_model_selection),
            keep_coding_journal_open_from_config(early_config.get("wairu", {}).get("protocol")),
        )
    except BaseException:
        await _discard_conversation(repl_session)
        raise


async def _run_interactive(*, prepared=None, prepare_reload=None, **options) -> SessionSelection | FreshConversation | None:
    from wairu import __version__
    from wairu.sessions.journal import default_journal

    ready = prepared or await _prepare_interactive(**options)
    session = ready.session
    if prepared is not None:
        session._staging_profile_reload = False
    if prepare_reload is not None:
        session._prepare_profile_reload = partial(prepare_reload, session)
    fresh = ready.fresh
    try:
        if ready.welcome and ready.backend == "classic":
            info = session.get_session_info()
            display_welcome(version=__version__, provider=escape(info["provider"]), model=escape(info["model"]),
                            session_id=options["session_id"])
        if ready.backend != "avui":
            for notice in ready.notices:
                console.print(Text(notice, style="yellow"))
            if fresh is not None and fresh.reloading:
                console.print("Reloaded profile for this conversation.")
        async with default_journal().retain_wal(enabled=ready.keep_journal_open):
            if ready.remember_reloaded_route:
                from wairu.repl.route_picker import current_route

                await session.remember_route(current_route(session))
            draft = {"draft": ready.draft} if ready.draft else {}
            if ready.backend == "avui":
                from wairu.tui.avui_app import WairuAvui

                av = WairuAvui(session)
                for notice in ready.notices:
                    av.system(escape(notice))
                if fresh is not None:
                    if fresh.reloading:
                        report = "Reloaded profile for this conversation."
                    else:
                        action = "Opened the rewound branch." if fresh.target_session else "Started a fresh conversation."
                        report = f"{action} Previous session {fresh.previous_session} is saved."
                        if fresh.pending_turn is not None:
                            report += f" Pending turn {fresh.pending_turn} remains with that session."
                    av.system(escape(report))
                await av.run(**draft)
            elif ready.backend == "textual":
                from wairu.tui.textual_app import run_textual_app

                await run_textual_app(session)
            else:
                await session.run(**draft)
        return session.fresh_conversation or session.session_selection
    except ConfigurationError as exc:
        display_error(f"Configuration error: {exc}")
        raise
    except SessionError as exc:
        display_error(f"Session error: {exc}")
        raise
    finally:
        session._prepare_profile_reload = None
        await session.cleanup()


async def _simple_repl(session: REPLSession) -> None:
    """
    Simple REPL without TUI.

    This is a fallback for when TUI is disabled.
    Uses prompt_toolkit for input handling.
    """
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.history import FileHistory

    # Get history file path
    history_path = session.get_history_path()

    prompt_session: PromptSession[str] = PromptSession(
        history=FileHistory(str(history_path)),
        auto_suggest=AutoSuggestFromHistory(),
    )

    console.print("\n[dim]Type /help for commands, or just chat![/dim]\n")

    while True:
        try:
            # Get user input
            user_input = await prompt_session.prompt_async("wairu> ")

            if not user_input.strip():
                continue

            # Process input through session
            await session.process_input(user_input, operator_shell=True)

        except EOFError:
            # Ctrl+D - exit cleanly
            break
        except KeyboardInterrupt:
            # Ctrl+C - show hint
            console.print("\n[yellow]Interrupted. Type /quit to exit.[/yellow]")
            continue


# Exported for direct import
__all__ = ["run_command"]
