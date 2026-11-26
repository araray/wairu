# src/wairu/tui/components.py
"""
Wairu TUI Components

Rich-based terminal UI components for Wairu:
- ThinkingSpinner: Animated spinner for processing indicators
- StreamRenderer: rich.Live incremental renderer for streamed turns (F2)
- Display functions for messages, errors, panels
- Progress visualization
- Syntax highlighting for code
"""

import threading
from typing import Any, Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from wairu.sessions.tool_outcomes import shell_exit_label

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


def format_tool_activity_line(
    tool_name: str,
    arguments: Optional[dict[str, Any]],
    status: str = "start",
    max_args_width: int = 80,
) -> Optional[str]:
    """Format a one-line tool-activity entry (F2), e.g. ``⚒ read_file(path=...)``.

    Args:
        tool_name: Name of the tool being executed.
        arguments: The tool-call arguments or observed shell exit details.
        status: One of ``"start"``, ``"success"``, ``"error"``, ``"denied"``.
        max_args_width: Truncation width for the rendered argument list.

    Returns:
        A rich-markup string, or ``None`` for statuses that render nothing
        (ordinary ``"success"`` events have a matching start line).
    """
    if tool_name == "run_command" and status in ("success", "error") and type((arguments or {}).get("exit_code")) is int:
        style = "dim" if status == "success" else "red"
        return f"[{style}]⚒ run_command — {shell_exit_label(arguments)}[/{style}]"
    if status == "success":
        return None
    name = escape(str(tool_name))
    if status == "error":
        if (arguments or {}).get("error_code") == "stale_target":
            return f"[red]⚒ {name} — target changed. A new edit requires approval.[/red]"
        return f"[red]⚒ {name} — failed[/red]"
    if status == "denied":
        return f"[yellow]⚒ {name} — denied (awaiting approval)[/yellow]"
    args_str = ", ".join(f"{k}={v!r}" for k, v in (arguments or {}).items())
    if len(args_str) > max_args_width:
        args_str = args_str[: max_args_width - 3] + "..."
    return f"[dim]⚒ {name}({escape(args_str)})[/dim]"


def format_darwin_stream_line(update: dict, max_args_width: int = 60) -> Optional[str]:
    """One-line live entry for a streaming Darwin iteration (F4).

    Renders e.g. ``◆ iter 3 · act — run_command(cmd='ls') → 12 files`` as a
    dim line (red when the update carries an error).  Accepts both the
    Wairu iteration-result shape (``darwin_iterations``) and the raw
    normalized-update shape (``darwin_iteration``).

    Args:
        update: A streaming Darwin update/result dict.
        max_args_width: Truncation width for the action-argument summary.

    Returns:
        A rich-markup string, or ``None`` when the update has nothing
        worth a line (no phase/action/observation/error).
    """
    iteration = (
        update.get("darwin_iterations")
        or update.get("darwin_iteration")
        or update.get("iteration")
        or "?"
    )
    phase = str(update.get("phase") or "")
    action = update.get("action")
    observation = update.get("observation")
    error = update.get("error")
    if not (phase or action or observation or error):
        return None

    parts = [f"◆ iter {iteration}"]
    if phase:
        parts.append(f"· {phase}")
    if action:
        args = str(update.get("action_args") or "")
        if len(args) > max_args_width:
            args = args[: max_args_width - 3] + "..."
        parts.append(f"— {action}({args})")
    if observation:
        obs = " ".join(str(observation).split())
        if len(obs) > 80:
            obs = obs[:77] + "..."
        parts.append(f"→ {obs}")
    text = escape(" ".join(parts))
    if error:
        return f"[red]{text} ✗ {escape(str(error)[:120])}[/red]"
    return f"[dim]{text}[/dim]"


class StreamRenderer:
    """Incremental renderer for one streaming assistant turn (F2).

    Shows a thinking spinner inside a *transient* ``rich.Live`` region until
    the first token arrives, then renders the accumulating response text
    in-place.  Tool-activity lines are printed permanently *above* the live
    region as tool calls execute.  On :meth:`stop` the live region
    disappears — the caller prints the final message via
    :func:`display_assistant_message`, so the permanent transcript output is
    identical to the non-streaming path (which also makes a retried,
    partially re-emitted stream harmless: only the live preview flickers).

    Example::

        renderer = StreamRenderer()
        renderer.start()
        renderer.on_token("Hel")           # from ToolDispatcher on_token
        renderer.tool_activity("read_file", {"path": "x"}, "start")
        renderer.stop()
    """

    def __init__(self, message: str = "Thinking") -> None:
        self.message = message
        self._live: Optional[Live] = None
        self._parts: list[str] = []
        self._paused = False

    @property
    def text(self) -> str:
        """The response text accumulated so far."""
        return "".join(self._parts)

    def start(self) -> None:
        """Start the live region (idempotent)."""
        if self._live is not None:
            return
        self._live = Live(
            self._render(),
            console=console,
            refresh_per_second=8,
            transient=True,
        )
        self._live.start()

    def on_token(self, delta: str) -> None:
        """Append a streamed text delta and refresh the live region."""
        self._parts.append(delta)
        if self._live is not None:
            self._live.update(self._render())

    def tool_activity(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        status: str = "start",
    ) -> None:
        """Print a permanent one-line tool-activity entry above the stream."""
        line = format_tool_activity_line(tool_name, arguments, status)
        if line is None:
            return
        target = self._live.console if self._live is not None else console
        target.print(line)

    def pause(self) -> None:
        """Temporarily hide the live region (e.g. while prompting for approval)."""
        if self._live is not None:
            self._live.stop()
            self._live = None
            self._paused = True

    def resume(self) -> None:
        """Restore the live region after :meth:`pause`."""
        if self._paused:
            self._paused = False
            self.start()

    def stop(self) -> None:
        """Stop and clear the live region (accumulated text stays readable)."""
        self._paused = False
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _render(self) -> Any:
        """Current renderable: spinner before the first token, text after."""
        if not self._parts:
            return Spinner("dots", text=Text(self.message, style="cyan"))
        return Text(self.text)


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


def display_assistant_message(message: str, *, literal: bool = False) -> None:
    """
    Display an assistant message with markdown rendering.

    Args:
        message: The message content (supports markdown)
    """
    console.print()

    if literal:
        console.print(Text.assemble(("Wairu: ", "bold cyan"), message))
    elif "```" in message:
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


#: Diff lines beyond this cap are elided in approval prompts (F3).
DIFF_PREVIEW_MAX_LINES = 120


def create_diff_panel(
    diff: str,
    path: str = "",
    is_creation: bool = False,
    max_lines: int = DIFF_PREVIEW_MAX_LINES,
) -> Panel:
    """Render a unified diff as a syntax-colored panel for approval prompts (F3).

    Args:
        diff: Unified diff text (as produced by
            :func:`wairu.sessions.mutation_preview.unified_diff_text`).
        path: Target file path shown in the panel title.
        is_creation: Whether the mutation creates a new file.
        max_lines: Diffs longer than this are truncated with an elision note.

    Returns:
        A rich ``Panel`` wrapping the colored diff.
    """
    lines = diff.splitlines()
    elided = 0
    if len(lines) > max_lines:
        elided = len(lines) - max_lines
        lines = lines[:max_lines]

    body = Syntax("\n".join(lines), "diff", theme="ansi_dark", word_wrap=False)
    renderable: Any = body
    if elided:
        renderable = Table.grid()
        renderable.add_row(body)
        renderable.add_row(Text(f"... diff truncated ({elided} more lines)", style="dim"))

    title = "Proposed change"
    if path:
        title += f": {path}"
    if is_creation:
        title += " (new file)"
    return Panel(renderable, title=title, border_style="yellow", expand=False)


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


# Checklist glyphs per todos-plugin status.
_TODO_GLYPHS = {
    "pending": "☐",
    "in_progress": "▸",
    "completed": "☑",
    "cancelled": "✗",
}

_TODO_STYLES = {
    "pending": "",
    "in_progress": "bold yellow",
    "completed": "dim",
    "cancelled": "dim strike",
}


def create_todo_panel(todos: list) -> Panel:
    """Compact checkbox panel of the todos plugin state (F2 plan panel).

    Args:
        todos: List of ``{id, content, status}`` dicts as returned by the
            todos plugin (statuses: pending/in_progress/completed/cancelled).
            The ``in_progress`` item is highlighted.

    Returns:
        Rich Panel with one checklist line per item.
    """
    from wairu.sessions.session_tasks import task_evidence_label

    body = Text()
    done = 0
    for index, item in enumerate(todos):
        status = str(item.get("status", "pending")) if isinstance(item, dict) else "pending"
        content = str(item.get("content", "")) if isinstance(item, dict) else str(item)
        if status == "completed":
            done += 1
        glyph = _TODO_GLYPHS.get(status, "☐")
        if index:
            body.append("\n")
        if isinstance(item, dict):
            content += task_evidence_label(item)
        body.append(f"{glyph} {content}", style=_TODO_STYLES.get(status, ""))

    return Panel(
        body,
        title=f"Plan ({done}/{len(todos)} done)",
        title_align="left",
        border_style="cyan",
        padding=(0, 1),
    )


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
    "DIFF_PREVIEW_MAX_LINES",
    "StreamRenderer",
    "ThinkingSpinner",
    "create_diff_panel",
    "create_goal_panel",
    "create_progress_panel",
    "create_status_table",
    "create_todo_panel",
    "display_assistant_message",
    "display_code",
    "display_error",
    "display_system_message",
    "display_user_message",
    "display_warning",
    "display_welcome",
    "format_darwin_stream_line",
    "format_tool_activity_line",
]
