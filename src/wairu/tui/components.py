# src/wairu/tui/components.py
"""
Wairu TUI Components

Rich-based terminal UI components for Wairu:
- ThinkingSpinner: Animated spinner for processing indicators
- Display functions for messages, errors, panels
- Progress visualization
- Syntax highlighting for code
"""

import threading
from typing import Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console()


class ThinkingSpinner:
    """
    Animated thinking spinner.

    Shows an animated spinner while the agent is processing.
    Can be started and stopped to indicate processing state.

    Example:
        spinner = ThinkingSpinner()
        spinner.start()
        # ... do processing ...
        spinner.stop()
    """

    def __init__(self, message: str = "Thinking"):
        self.message = message
        self._live: Optional[Live] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the spinner animation."""
        self._stop_event.clear()

        # Create progress display
        progress = Progress(
            SpinnerColumn(spinner_name="dots"),
            TextColumn("[cyan]{task.description}[/cyan]"),
            console=console,
            transient=True,
        )

        self._live = Live(progress, console=console, refresh_per_second=10)
        self._live.start()

        progress.add_task(self.message, total=None)

    def stop(self) -> None:
        """Stop the spinner animation."""
        self._stop_event.set()

        if self._live:
            self._live.stop()
            self._live = None

    def update(self, message: str) -> None:
        """Update the spinner message."""
        self.message = message


def display_welcome(
    version: str,
    provider: str = "default",
    model: str = "default",
    session_id: Optional[str] = None,
) -> None:
    """
    Display welcome banner.

    Args:
        version: Wairu version
        provider: LLM provider name
        model: Model name
        session_id: Current session ID
    """
    welcome_text = f"""[bold blue]Wairu[/bold blue] - Agentic CLI for AI-Assisted Development

Provider: [cyan]{provider}[/cyan] | Model: [cyan]{model}[/cyan]"""

    if session_id:
        welcome_text += f"\nSession: [dim]{session_id}[/dim]"

    welcome_text += "\n\nType [bold]/help[/bold] for commands, or just chat!"

    console.print(
        Panel(
            welcome_text,
            title=f"v{version}",
            border_style="blue",
            padding=(1, 2),
        )
    )


def display_assistant_message(message: str) -> None:
    """
    Display an assistant message with markdown rendering.

    Args:
        message: The message content (supports markdown)
    """
    console.print()

    # Check if message contains code blocks
    if "```" in message:
        # Render as markdown for proper code highlighting
        console.print(Markdown(message))
    else:
        # Simple text with cyan prefix
        console.print(f"[bold cyan]Wairu:[/bold cyan] {message}")

    console.print()


def display_user_message(message: str) -> None:
    """
    Display a user message.

    Args:
        message: The user's message
    """
    console.print(f"[bold green]You:[/bold green] {message}")


def display_error(message: str) -> None:
    """
    Display an error message.

    Args:
        message: The error message
    """
    console.print(f"[bold red]Error:[/bold red] {message}")


def display_warning(message: str) -> None:
    """
    Display a warning message.

    Args:
        message: The warning message
    """
    console.print(f"[yellow]Warning:[/yellow] {message}")


def display_system_message(message: str) -> None:
    """
    Display a system message.

    Args:
        message: The system message
    """
    console.print(f"[dim]{message}[/dim]")


def display_code(code: str, language: str = "python") -> None:
    """
    Display syntax-highlighted code.

    Args:
        code: The code to display
        language: Programming language for highlighting
    """
    syntax = Syntax(code, language, theme="monokai", line_numbers=True)
    console.print(syntax)


def create_progress_panel(
    title: str,
    current: int,
    total: int,
    status: str = "",
) -> Panel:
    """
    Create a progress panel.

    Args:
        title: Panel title
        current: Current progress value
        total: Total value
        status: Optional status text

    Returns:
        Rich Panel with progress bar
    """
    percentage = (current / total * 100) if total > 0 else 0

    # Create progress bar
    filled = int(percentage / 5)
    bar = "█" * filled + "░" * (20 - filled)

    content = f"[{bar}] {percentage:.0f}%"
    if status:
        content += f"\n{status}"

    return Panel(
        content,
        title=title,
        border_style="cyan",
    )


def create_status_table(data: dict) -> Table:
    """
    Create a status table.

    Args:
        data: Dictionary of status key-value pairs

    Returns:
        Rich Table
    """
    table = Table(box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    for key, value in data.items():
        table.add_row(str(key), str(value))

    return table


def create_goal_panel(
    goal: str,
    progress: float = 0.0,
    sub_goals: Optional[list] = None,
) -> Panel:
    """
    Create a goal progress panel.

    Args:
        goal: Main goal description
        progress: Progress percentage (0.0 to 1.0)
        sub_goals: Optional list of sub-goals

    Returns:
        Rich Panel with goal information
    """
    percentage = progress * 100
    filled = int(percentage / 5)
    bar = "█" * filled + "░" * (20 - filled)

    content = Text()
    content.append(f"[{bar}] {percentage:.0f}%\n\n", style="cyan")
    content.append(goal, style="bold")

    if sub_goals:
        content.append("\n\nSub-goals:\n", style="dim")
        for sub in sub_goals:
            status = "✓" if sub.get("completed", False) else "○"
            content.append(f"  {status} {sub.get('description', '')}\n")

    return Panel(
        content,
        title="Current Goal",
        border_style="green",
    )


__all__ = [
    "ThinkingSpinner",
    "create_goal_panel",
    "create_progress_panel",
    "create_status_table",
    "display_assistant_message",
    "display_code",
    "display_error",
    "display_system_message",
    "display_user_message",
    "display_warning",
    "display_welcome",
]
