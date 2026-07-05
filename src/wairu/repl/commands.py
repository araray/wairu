# src/wairu/repl/commands.py
"""
Wairu REPL Commands

Handles REPL commands like /help, /goal, /status, /exit, etc.
Commands are prefixed with / to distinguish from regular chat messages.
"""

import logging
from typing import TYPE_CHECKING, Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    from wairu.repl.session import REPLSession

logger = logging.getLogger(__name__)
console = Console()


class REPLCommandHandler:
    """
    Handler for REPL commands.

    Manages a registry of commands and dispatches them based on user input.
    Commands are case-insensitive and can have arguments.

    Args:
        session: The parent REPL session
    """

    def __init__(self, session: "REPLSession"):
        self.session = session
        self._commands: dict[str, Callable] = {
            "help": self._cmd_help,
            "h": self._cmd_help,
            "?": self._cmd_help,
            "quit": self._cmd_quit,
            "exit": self._cmd_quit,
            "q": self._cmd_quit,
            "goal": self._cmd_goal,
            "g": self._cmd_goal,
            "status": self._cmd_status,
            "s": self._cmd_status,
            "clear": self._cmd_clear,
            "cls": self._cmd_clear,
            "history": self._cmd_history,
            "session": self._cmd_session,
            "save": self._cmd_save,
            "model": self._cmd_model,
        }

    async def handle(self, command_line: str) -> bool:
        """
        Handle a command line.

        Args:
            command_line: Full command line starting with /

        Returns:
            True to continue REPL, False to exit
        """
        # Remove leading /
        command_line = command_line.lstrip("/").strip()

        if not command_line:
            console.print("[yellow]Empty command. Type /help for available commands.[/yellow]")
            return True

        # Split into command and arguments
        parts = command_line.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        # Look up command
        handler = self._commands.get(cmd)

        if handler:
            return await handler(args)
        else:
            console.print(f"[red]Unknown command: /{cmd}[/red]")
            console.print("[dim]Type /help to see available commands[/dim]")
            return True

    async def _cmd_help(self, args: str) -> bool:
        """Show help information."""
        help_text = """
[bold]REPL Commands[/bold]

[cyan]/help, /h, /?[/cyan]     Show this help message
[cyan]/quit, /exit, /q[/cyan]  Exit Wairu
[cyan]/goal, /g[/cyan]         Manage goals
  [dim]/goal[/dim]            Show current goal
  [dim]/goal set <text>[/dim] Set a new goal
  [dim]/goal clear[/dim]      Clear current goal
[cyan]/status, /s[/cyan]       Show session status
[cyan]/clear, /cls[/cyan]      Clear the screen
[cyan]/history[/cyan]          Show conversation history
[cyan]/session[/cyan]          Show session info
[cyan]/save[/cyan]             Save current session
[cyan]/model[/cyan]            Show or change model
  [dim]/model[/dim]           Show current model
  [dim]/model <name>[/dim]    Change to specified model

[bold]Tips[/bold]
• Just type normally to chat with the assistant
• Use Tab for auto-completion
• Use ↑/↓ arrows to navigate history
• Press Ctrl+D to exit
        """
        console.print(Panel(help_text.strip(), title="Help", border_style="blue"))
        return True

    async def _cmd_quit(self, args: str) -> bool:
        """Exit the REPL."""
        console.print("[dim]Goodbye![/dim]")
        return False  # Signal to exit

    async def _cmd_goal(self, args: str) -> bool:
        """Manage goals."""
        if not args:
            # Show current goal
            await self._show_current_goal()
        elif args.startswith("set "):
            goal_text = args[4:].strip()
            if goal_text:
                await self._set_goal(goal_text)
            else:
                console.print("[red]Please provide goal text[/red]")
        elif args == "clear":
            await self._clear_goal()
        else:
            console.print(f"[yellow]Unknown goal action: {args}[/yellow]")
            console.print("[dim]Usage: /goal [set <text>|clear][/dim]")
        return True

    async def _show_current_goal(self) -> None:
        """Show current active goal."""
        if self.session._goal_manager:
            try:
                goals = await self.session._goal_manager.get_active_goals()
                if goals:
                    console.print("\n[bold]Current Goals:[/bold]")
                    for i, goal in enumerate(goals, 1):
                        desc = goal.description if hasattr(goal, "description") else str(goal)
                        prog = goal.progress if hasattr(goal, "progress") else 0
                        console.print(f"  {i}. {desc} ({prog * 100:.0f}%)")
                    console.print()
                else:
                    console.print("[dim]No active goals[/dim]")
            except Exception as e:
                console.print(f"[dim]No goals: {e}[/dim]")
        else:
            console.print("[dim]Goal manager not available[/dim]")

    async def _set_goal(self, goal_text: str) -> None:
        """Set a new goal."""
        if self.session._goal_manager:
            try:
                await self.session._goal_manager.set_primary_goal(goal_text)
                console.print(f"[green]✓ Goal set:[/green] {goal_text}")
            except Exception as e:
                console.print(f"[red]Failed to set goal: {e}[/red]")
        else:
            console.print("[yellow]Goal manager not available[/yellow]")

    async def _clear_goal(self) -> None:
        """Clear current goal."""
        if self.session._goal_manager:
            try:
                await self.session._goal_manager.clear_all_goals()
                console.print("[green]✓ Goals cleared[/green]")
            except Exception as e:
                console.print(f"[red]Failed to clear goals: {e}[/red]")
        else:
            console.print("[yellow]Goal manager not available[/yellow]")

    async def _cmd_status(self, args: str) -> bool:
        """Show session status."""
        info = self.session.get_session_info()

        table = Table(title="Session Status", box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Session ID", info["session_id"])
        table.add_row("Turn count", str(info["turn_count"]))
        table.add_row("Tokens used", f"{info['tokens_used']:,}")
        table.add_row("Provider", info["provider"])
        table.add_row("Model", info["model"])

        console.print()
        console.print(table)
        console.print()
        return True

    async def _cmd_clear(self, args: str) -> bool:
        """Clear the screen."""
        console.clear()
        return True

    async def _cmd_history(self, args: str) -> bool:
        """Show conversation history (transcript), falling back to command history.

        On a resumed session the transcript includes turns restored from the
        llmcore session — the source of truth for transcripts (PR-2).
        """
        from rich.markup import escape

        get_transcript = getattr(self.session, "get_transcript", None)
        transcript = get_transcript() if callable(get_transcript) else []

        if isinstance(transcript, list) and transcript:
            console.print("\n[bold]Conversation History:[/bold]")
            for i, turn in enumerate(transcript[-20:], 1):
                role = str(turn.get("role", "?"))
                content = " ".join(str(turn.get("content", "")).split())
                if len(content) > 120:
                    content = content[:117] + "..."
                style = "cyan" if role == "user" else "green"
                console.print(f"  {i}. [{style}]{role}[/{style}]: {escape(content)}")
            console.print()
            return True

        history_path = self.session.get_history_path()

        if history_path.exists():
            try:
                import asyncio

                text = await asyncio.to_thread(history_path.read_text)
                lines = text.splitlines()[-20:]  # Last 20 entries

                if lines:
                    console.print("\n[bold]Recent History:[/bold]")
                    for i, line in enumerate(lines, 1):
                        console.print(f"  {i}. {line.strip()}")
                    console.print()
                else:
                    console.print("[dim]No history yet[/dim]")
            except Exception as e:
                console.print(f"[red]Failed to read history: {e}[/red]")
        else:
            console.print("[dim]No history file yet[/dim]")
        return True

    async def _cmd_session(self, args: str) -> bool:
        """Show session information."""
        console.print(f"\n[bold]Current Session:[/bold] {self.session.session_id}")
        console.print(f"[dim]Data directory: {self.session._data_dir}[/dim]")
        console.print(
            f"[dim]Session file: {self.session._session_dir / f'{self.session.session_id}.json'}[/dim]\n"
        )
        return True

    async def _cmd_save(self, args: str) -> bool:
        """Save current session."""
        await self.session._save_session()
        console.print("[green]✓ Session saved[/green]")
        return True

    async def _cmd_model(self, args: str) -> bool:
        """Show or change model."""
        if not args:
            # Show current model using session info (which resolves from config)
            info = self.session.get_session_info()
            console.print(f"\n[bold]Current model:[/bold] {info['model']}")
            console.print(f"[bold]Provider:[/bold] {info['provider']}\n")
        else:
            # Change model
            new_model = args.strip()
            self.session.model = new_model
            console.print(f"[green]✓ Model changed to:[/green] {new_model}")
        return True


__all__ = ["REPLCommandHandler"]
