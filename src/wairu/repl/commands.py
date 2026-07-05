# src/wairu/repl/commands.py
"""
Wairu REPL Commands

Handles REPL commands like /help, /goal, /status, /exit, etc.
Commands are prefixed with / to distinguish from regular chat messages.

Commands are declared with the :func:`command` decorator and collected in a
:class:`CommandRegistry` (F2).  Plugins can contribute commands via the
optional :meth:`~wairu.plugins.base.WairuPlugin.get_commands` hook, consumed
at REPL init through :meth:`REPLCommandHandler.register_plugin_commands`.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    from wairu.repl.session import REPLSession

logger = logging.getLogger(__name__)
console = Console()


# ---------------------------------------------------------------------------
# Command registry (F2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandSpec:
    """Declaration of one slash command.

    Attributes:
        name: Canonical command name (without the leading ``/``).
        handler: The callable that executes the command.  Builtin handlers
            are bound methods taking ``(args: str)``; plugin handlers may
            take ``(args)`` or ``(session, args)`` (see
            :meth:`REPLCommandHandler.register_plugin_commands`).  Sync or
            async.  Returning exactly ``False`` exits the REPL; any other
            return value (including ``None``) continues.
        aliases: Alternative names resolving to the same command.
        help: Help text.  The first line is the summary shown in ``/help``;
            any further lines are rendered as dim detail lines below it.
        source: Origin label — ``"builtin"`` or the contributing plugin name.
    """

    name: str
    handler: Callable[..., Any]
    aliases: tuple[str, ...] = ()
    help: str = ""
    source: str = "builtin"


def command(
    name: str,
    *,
    aliases: Sequence[str] = (),
    help: str = "",  # noqa: A002 — mirrors CommandSpec.help; argparse-style API
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator marking a :class:`REPLCommandHandler` method as a command.

    The attached :class:`CommandSpec` is discovered (in definition order)
    when the handler is instantiated, with the method bound to the instance.

    Args:
        name: Canonical command name (without ``/``).
        aliases: Alternative names.
        help: Help text (first line = summary, rest = detail lines).
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func._command_spec = CommandSpec(  # type: ignore[attr-defined]
            name=name,
            handler=func,
            aliases=tuple(aliases),
            help=help,
        )
        return func

    return decorator


@dataclass
class CommandRegistry:
    """Registry mapping command names (and aliases) to :class:`CommandSpec`.

    Preserves registration order for ``/help`` rendering.  Lookups are
    case-insensitive (names are stored lowercased).
    """

    _specs: list[CommandSpec] = field(default_factory=list)
    _lookup: dict[str, CommandSpec] = field(default_factory=dict)

    def register(self, spec: CommandSpec) -> bool:
        """Register a command spec.

        Returns:
            ``True`` when registered; ``False`` when the name or any alias
            collides with an existing command (nothing is registered and a
            warning is logged — first registration wins).
        """
        keys = [spec.name.lower(), *(a.lower() for a in spec.aliases)]
        taken = [k for k in keys if k in self._lookup]
        if taken:
            logger.warning(
                "Command %r from %s collides with existing command(s) %s — skipped",
                spec.name,
                spec.source,
                ", ".join(f"/{k}" for k in taken),
            )
            return False
        self._specs.append(spec)
        for key in keys:
            self._lookup[key] = spec
        return True

    def resolve(self, token: str) -> CommandSpec | None:
        """Resolve a command name or alias (case-insensitive)."""
        return self._lookup.get(token.lower())

    def specs(self) -> list[CommandSpec]:
        """All registered specs in registration order."""
        return list(self._specs)


# ---------------------------------------------------------------------------
# Command handler
# ---------------------------------------------------------------------------


class REPLCommandHandler:
    """
    Handler for REPL commands.

    Builds a :class:`CommandRegistry` from the methods decorated with
    :func:`command` (builtins) and any plugin-contributed commands, and
    dispatches command lines against it.  Commands are case-insensitive
    and can have arguments.

    Args:
        session: The parent REPL session
    """

    def __init__(self, session: "REPLSession"):
        self.session = session
        self.registry = CommandRegistry()
        self._register_builtin_commands()

    def _register_builtin_commands(self) -> None:
        """Collect ``@command``-decorated methods in definition order."""
        seen: set[str] = set()
        for klass in reversed(type(self).__mro__):
            for attr_name, attr in vars(klass).items():
                spec = getattr(attr, "_command_spec", None)
                if spec is None or attr_name in seen:
                    continue
                seen.add(attr_name)
                self.registry.register(replace(spec, handler=getattr(self, attr_name)))

    async def register_plugin_commands(self, plugin_registry: Any) -> int:
        """Consume :meth:`WairuPlugin.get_commands` from all enabled plugins.

        Each plugin may return a mapping of command name → handler, where
        the handler is either a plain callable (sync or async, taking
        ``(args)`` or ``(session, args)``) or a full :class:`CommandSpec`
        (the dict key wins as canonical name).  Name collisions with
        existing commands are skipped with a warning — builtins always win.

        Args:
            plugin_registry: A :class:`~wairu.plugins.registry.PluginRegistry`.

        Returns:
            Number of commands registered.
        """
        added = 0
        for plugin in plugin_registry.get_enabled():
            try:
                commands = await plugin.get_commands()
            except Exception as e:
                logger.warning("Plugin %s get_commands() failed: %s", plugin.name, e)
                continue
            if not commands:
                continue
            for name, value in commands.items():
                if isinstance(value, CommandSpec):
                    spec = replace(value, name=str(name), source=plugin.name)
                elif callable(value):
                    spec = CommandSpec(
                        name=str(name),
                        handler=value,
                        help=inspect.getdoc(value) or "",
                        source=plugin.name,
                    )
                else:
                    logger.warning(
                        "Plugin %s command %r is not callable — skipped", plugin.name, name
                    )
                    continue
                if self.registry.register(spec):
                    added += 1
        return added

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
        spec = self.registry.resolve(cmd)

        if spec is not None:
            return await self._invoke(spec, args)
        else:
            console.print(f"[red]Unknown command: /{cmd}[/red]")
            console.print("[dim]Type /help to see available commands[/dim]")
            return True

    async def _invoke(self, spec: CommandSpec, args: str) -> bool:
        """Invoke a command handler, normalising signature and return value.

        Handlers taking two positional parameters receive ``(session, args)``
        (the plugin-friendly shape); one-parameter handlers receive
        ``(args)`` (the builtin bound-method shape).  Only an explicit
        ``False`` return exits the REPL.
        """
        handler = spec.handler
        try:
            positional = [
                p
                for p in inspect.signature(handler).parameters.values()
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            positional = []

        if len(positional) >= 2:
            result = handler(self.session, args)
        else:
            result = handler(args)
        if inspect.isawaitable(result):
            result = await result
        return result is not False

    # ------------------------------------------------------------------
    # Builtin commands
    # ------------------------------------------------------------------

    @command("help", aliases=("h", "?"), help="Show this help message")
    async def _cmd_help(self, args: str) -> bool:
        """Show help information."""
        console.print(Panel(self._format_help(), title="Help", border_style="blue"))
        return True

    def _format_help(self) -> str:
        """Render the command list (from the registry) plus usage tips."""
        specs = self.registry.specs()
        labels = [
            ", ".join(f"/{n}" for n in (spec.name, *spec.aliases)) for spec in specs
        ]
        width = max((len(label) for label in labels), default=0) + 2

        lines = ["[bold]REPL Commands[/bold]", ""]
        for spec, label in zip(specs, labels, strict=True):
            summary, *details = (spec.help or "").splitlines() or [""]
            if spec.source != "builtin":
                summary = f"{summary} [dim](plugin: {spec.source})[/dim]"
            lines.append(f"[cyan]{label}[/cyan]{' ' * (width - len(label))}{summary}")
            for detail in details:
                lines.append(f"  [dim]{detail}[/dim]")

        lines += [
            "",
            "[bold]Tips[/bold]",
            "• Just type normally to chat with the assistant",
            "• Use Tab for auto-completion",
            "• Use ↑/↓ arrows to navigate history",
            "• Press Ctrl+D to exit",
        ]
        return "\n".join(lines)

    @command("quit", aliases=("exit", "q"), help="Exit Wairu")
    async def _cmd_quit(self, args: str) -> bool:
        """Exit the REPL."""
        console.print("[dim]Goodbye![/dim]")
        return False  # Signal to exit

    @command(
        "goal",
        aliases=("g",),
        help=(
            "Manage goals\n"
            "/goal            Show current goal\n"
            "/goal set <text> Set a new goal\n"
            "/goal clear      Clear current goal"
        ),
    )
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

    @command("status", aliases=("s",), help="Show session status")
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

    @command("clear", aliases=("cls",), help="Clear the screen")
    async def _cmd_clear(self, args: str) -> bool:
        """Clear the screen."""
        console.clear()
        return True

    @command("history", help="Show conversation history")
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

    @command("session", help="Show session info")
    async def _cmd_session(self, args: str) -> bool:
        """Show session information."""
        console.print(f"\n[bold]Current Session:[/bold] {self.session.session_id}")
        console.print(f"[dim]Data directory: {self.session._data_dir}[/dim]")
        console.print(
            f"[dim]Session file: {self.session._session_dir / f'{self.session.session_id}.json'}[/dim]\n"
        )
        return True

    @command("save", help="Save current session")
    async def _cmd_save(self, args: str) -> bool:
        """Save current session."""
        await self.session._save_session()
        console.print("[green]✓ Session saved[/green]")
        return True

    @command(
        "model",
        help=(
            "Show or change model\n"
            "/model           Show current model\n"
            "/model <name>    Change to specified model"
        ),
    )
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


__all__ = [
    "CommandRegistry",
    "CommandSpec",
    "REPLCommandHandler",
    "command",
]
