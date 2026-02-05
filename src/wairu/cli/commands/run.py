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
from typing import Optional

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from wairu.exceptions import ConfigurationError, SessionError
from wairu.repl.session import REPLSession
from wairu.tui.components import display_error, display_welcome

logger = logging.getLogger(__name__)
console = Console()


def run_command(
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    session: Optional[str] = None,
    tui: bool = True,
) -> None:
    """
    Start Wairu in interactive REPL mode.

    Args:
        config: Path to configuration file
        provider: LLM provider override
        model: Model override
        session: Session ID to resume
        tui: Enable rich TUI (default: True)
    """
    try:
        asyncio.run(
            _run_interactive(
                config=config,
                provider=provider,
                model=model,
                session_id=session,
                enable_tui=tui,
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
) -> None:
    """
    Run the interactive session.

    This is the main async entry point for interactive mode.
    It initializes all components and starts the REPL loop.
    """
    from wairu import __version__

    # Display welcome banner
    display_welcome(
        version=__version__,
        provider=provider or "default",
        model=model or "default",
        session_id=session_id,
    )

    # Initialize REPL session
    repl_session = REPLSession(
        config_path=config,
        provider=provider,
        model=model,
        session_id=session_id,
        enable_tui=enable_tui,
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
