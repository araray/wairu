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
import logging
from pathlib import Path
from typing import Any, Optional

from rich.console import Console

from wairu.exceptions import ConfigurationError, SessionError
from wairu.repl.session import REPLSession
from wairu.tui.components import display_error, display_welcome

logger = logging.getLogger(__name__)
console = Console()


def _load_config_early(config_path: Optional[Path]) -> dict[str, Any]:
    """
    Load configuration file early for logging setup and banner display.

    This is a lightweight config load before full LLMCore initialization.
    Only used as fallback when early_config is not passed from main.py.
    Uses the same resolution chain: package default → user → CLI config.
    """
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found]
        except ImportError:
            return {}

    def _read(path: Optional[Path]) -> dict[str, Any]:
        if not path or not path.exists():
            return {}
        try:
            with open(path, "rb") as f:
                return tomllib.load(f)
        except Exception:
            return {}

    def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        result = dict(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = _merge(result[key], value)
            else:
                result[key] = value
        return result

    try:
        from wairu.config import get_default_config_path, get_user_config_path

        effective = _read(get_default_config_path())
        effective = _merge(effective, _read(get_user_config_path()))
    except Exception:
        effective = {}

    if config_path:
        effective = _merge(effective, _read(config_path))

    return effective


def run_command(
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    session: Optional[str] = None,
    tui: bool = True,
    early_config: Optional[dict[str, Any]] = None,
    persona: Optional[str] = None,
    engine: Optional[str] = None,
) -> None:
    """
    Start Wairu in interactive REPL mode.

    Args:
        config: Path to configuration file
        provider: LLM provider override
        model: Model override
        session: Session ID to resume
        tui: Enable rich TUI (default: True)
        early_config: Pre-loaded config dict (to avoid re-loading)
        persona: Persona to activate at start (F7); overrides
            [wairu.persona] default. None uses the config default (off).
        engine: Runtime engine to start in — "lite" (default), "darwin", or
            "auto". None defers to the config default ([wairu.darwin]
            repl_routing → auto, else lite). Switchable at runtime via /engine.
    """
    # Use provided early_config or load fresh (for direct invocation without CLI)
    if early_config is None:
        early_config = _load_config_early(config)

    try:
        asyncio.run(
            _run_interactive(
                config=config,
                provider=provider,
                model=model,
                session_id=session,
                enable_tui=tui,
                early_config=early_config,
                persona=persona,
                engine=engine,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[dim]Session saved. Goodbye![/dim]")
    except Exception as e:
        display_error(f"Failed to start interactive mode: {e}")
        logger.exception("Run command failed")
        raise


async def _run_interactive(
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    session_id: Optional[str],
    enable_tui: bool,
    early_config: dict[str, Any],
    persona: Optional[str] = None,
    engine: Optional[str] = None,
) -> None:
    """
    Run the interactive session.

    This is the main async entry point for interactive mode.
    It initializes all components and starts the REPL loop.
    """
    from wairu import __version__
    from wairu.repl.session import VALID_ENGINES, normalize_engine
    from wairu.router import is_auto_model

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
    router_enabled: Optional[bool] = None
    explicit_model = model is not None or provider is not None
    if is_auto_model(model):
        model = None
        explicit_model = False
        router_enabled = True

    # Determine provider and model from config (CLI args take precedence)
    wairu_config = early_config.get("wairu", {})
    llmcore_config = early_config.get("llmcore", {})

    effective_provider = (
        provider
        or wairu_config.get("default_provider")
        or llmcore_config.get("default_provider")
        or "default"
    )
    effective_model = (
        model
        or wairu_config.get("default_model")
        or llmcore_config.get("default_model")
        or "default"
    )

    # Display welcome banner with actual values
    display_welcome(
        version=__version__,
        provider=effective_provider,
        model=effective_model,
        session_id=session_id,
    )

    # Initialize REPL session.
    # Pass the effective (resolved) provider/model so the session always has
    # the correct values even when no CLI overrides were given.
    repl_session = REPLSession(
        config_path=config,
        provider=effective_provider if effective_provider != "default" else provider,
        model=effective_model if effective_model != "default" else model,
        session_id=session_id,
        enable_tui=enable_tui,
        explicit_model=explicit_model,
        router_enabled=router_enabled,
        persona=persona,
        engine=engine,
    )

    try:
        # Initialize session (loads config, creates agent)
        await repl_session.initialize()

        # Run the main REPL loop
        await repl_session.run()

    except ConfigurationError as e:
        display_error(f"Configuration error: {e}")
        raise
    except SessionError as e:
        display_error(f"Session error: {e}")
        raise
    finally:
        # Save session state
        await repl_session.cleanup()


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
            await session.process_input(user_input)

        except EOFError:
            # Ctrl+D - exit cleanly
            break
        except KeyboardInterrupt:
            # Ctrl+C - show hint
            console.print("\n[yellow]Interrupted. Type /quit to exit.[/yellow]")
            continue


# Exported for direct import
__all__ = ["run_command"]
