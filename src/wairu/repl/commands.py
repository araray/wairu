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

import asyncio
import inspect
import logging
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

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
        # Most recent /resume listing — indexes given to ``/resume <n>``
        # resolve against it.
        self._resume_listing: Optional[list[Any]] = None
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
            "/model <name>    Change to specified model\n"
            "/model auto      Toggle smart routing (F5, needs [wairu.model_tiers])"
        ),
    )
    async def _cmd_model(self, args: str) -> bool:
        """Show or change model, or toggle F5 smart routing with ``auto``."""
        args = args.strip()
        router = getattr(self.session, "_router", None)
        if not args:
            # Show current model using session info (which resolves from config)
            info = self.session.get_session_info()
            console.print(f"\n[bold]Current model:[/bold] {info['model']}")
            console.print(f"[bold]Provider:[/bold] {info['provider']}")
            if router is not None and router.available:
                state = "enabled" if router.enabled else "disabled"
                console.print(f"[bold]Smart routing:[/bold] {state}")
            console.print()
        elif args.lower() == "auto":
            # F5: toggle per-turn smart routing at runtime.
            if router is None or not router.available:
                console.print(
                    "[yellow]Smart routing unavailable — configure "
                    "[wairu.model_tiers] first[/yellow]"
                )
                return True
            router.enabled = not router.enabled
            if router.enabled:
                console.print(
                    "[green]✓ Smart routing enabled[/green] "
                    "[dim](per-turn tier selection; /model auto to disable)[/dim]"
                )
            else:
                console.print("[green]✓ Smart routing disabled[/green]")
        else:
            # Change model. An explicit model pins the session — routing off.
            self.session.model = args
            console.print(f"[green]✓ Model changed to:[/green] {args}")
            if router is not None and getattr(router, "enabled", False):
                router.enabled = False
                console.print("[dim]Smart routing disabled (explicit model set)[/dim]")
        return True

    @command(
        "persona",
        help=(
            "Show, switch, or clear the active persona (F7)\n"
            "/persona            Show the active persona (or 'none')\n"
            "/persona list       List available personas\n"
            "/persona show <name>  Show a persona's details\n"
            "/persona use <name>   Apply a persona (prompt/tier/tools)\n"
            "/persona off        Deactivate the current persona"
        ),
    )
    async def _cmd_persona(self, args: str) -> bool:
        """List, show, switch, or clear the active persona (F7)."""
        parts = args.split(maxsplit=1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        if not sub:
            return self._persona_show_active()
        if sub == "list":
            return self._persona_list()
        if sub == "off" or sub == "none" or sub == "clear":
            return self._persona_off()
        if sub == "show":
            return self._persona_show(rest)
        if sub == "use":
            return self._persona_use(rest)
        # Bare "/persona <name>" is a friendly alias for "/persona use <name>".
        return self._persona_use(args.strip())

    def _persona_list(self) -> bool:
        from wairu.personas import list_available_personas

        try:
            names = list_available_personas(getattr(self.session, "_config", None))
        except Exception as e:
            console.print(f"[red]Failed to list personas: {e}[/red]")
            return True
        if not names:
            console.print("[dim]No personas available[/dim]")
            return True
        active = getattr(self.session, "active_persona", None)
        active_name = getattr(active, "name", None)
        table = Table(title=f"Personas ({len(names)})", box=None)
        table.add_column("", style="cyan", width=2)
        table.add_column("Name", style="green")
        for name in names:
            marker = "[cyan]*[/cyan]" if name == active_name else ""
            table.add_row(marker, name)
        console.print()
        console.print(table)
        console.print("[dim]Apply with /persona use <name>  (* = active)[/dim]\n")
        return True

    def _persona_show_active(self) -> bool:
        active = getattr(self.session, "active_persona", None)
        if active is None:
            console.print("[dim]No active persona (/persona list to see options)[/dim]")
            return True
        self._render_persona(active)
        return True

    def _persona_show(self, name: str) -> bool:
        if not name:
            return self._persona_show_active()
        from wairu.personas import resolve_persona

        try:
            profile = resolve_persona(name, getattr(self.session, "_config", None))
        except Exception as e:
            console.print(f"[red]{e}[/red]")
            return True
        self._render_persona(profile)
        return True

    def _persona_use(self, name: str) -> bool:
        if not name:
            console.print("[yellow]Usage: /persona use <name>[/yellow]")
            return True
        try:
            profile = self.session.use_persona(name)
        except Exception as e:
            console.print(f"[red]{e}[/red]")
            return True
        console.print(f"[green]✓ Persona active:[/green] {profile.name}")
        bits = []
        if profile.tier:
            bits.append(f"tier={profile.tier}")
        if profile.tool_allow is not None:
            bits.append(f"tools={len(profile.tool_allow)} allowed")
        if bits:
            console.print(f"[dim]{'  '.join(bits)}[/dim]")
        return True

    def _persona_off(self) -> bool:
        active = getattr(self.session, "active_persona", None)
        if active is None:
            console.print("[dim]No active persona[/dim]")
            return True
        self.session.clear_persona()
        console.print("[green]✓ Persona deactivated[/green]")
        return True

    @staticmethod
    def _render_persona(profile: Any) -> None:
        lines = [f"[bold]{profile.name}[/bold]"]
        if profile.description:
            lines.append(profile.description)
        lines.append("")
        lines.append(f"[cyan]tier[/cyan]           {profile.tier or '[dim](default)[/dim]'}")
        if profile.grimoire_spell:
            lines.append(f"[cyan]grimoire spell[/cyan] {profile.grimoire_spell}")
        if profile.llmcore_persona:
            lines.append(f"[cyan]darwin persona[/cyan] {profile.llmcore_persona}")
        if profile.tool_allow is None:
            lines.append("[cyan]tools[/cyan]          all tools allowed")
        else:
            allowed = ", ".join(profile.tool_allow) if profile.tool_allow else "(none)"
            lines.append(f"[cyan]tools[/cyan]          {allowed}")
        if profile.system_prompt:
            preview = profile.system_prompt.strip().splitlines()[0][:100]
            lines.append("")
            lines.append(f"[dim]prompt: {preview}[/dim]")
        console.print(Panel("\n".join(lines), title="Persona", border_style="blue"))

    @command(
        "resume",
        help=(
            "List or resume recent sessions\n"
            "/resume          List recent llmcore sessions\n"
            "/resume <n|id>   Re-attach to a session by index or id"
        ),
    )
    async def _cmd_resume(self, args: str) -> bool:
        """List recent llmcore sessions or re-attach to one (F2)."""
        llmcore = getattr(self.session, "_llmcore", None)
        if llmcore is None:
            console.print("[yellow]llmcore not available — cannot list sessions[/yellow]")
            return True
        if not args:
            return await self._list_resume_sessions(llmcore)
        return await self._pick_resume_session(llmcore, args.strip())

    async def _fetch_recent_sessions(self, llmcore: Any, limit: int = 20) -> Optional[list[Any]]:
        """Fetch and cache the most recently updated llmcore sessions."""
        try:
            sessions = await llmcore.list_sessions(limit=None)
        except Exception as e:
            console.print(f"[red]Failed to list sessions: {e}[/red]")
            return None
        sessions = sorted(sessions or [], key=_session_sort_key, reverse=True)[:limit]
        self._resume_listing = sessions
        return sessions

    async def _list_resume_sessions(self, llmcore: Any) -> bool:
        """Render the /resume picker table."""
        sessions = await self._fetch_recent_sessions(llmcore)
        if sessions is None:
            return True
        if not sessions:
            console.print("[dim]No stored llmcore sessions found[/dim]")
            return True

        table = Table(title="Recent Sessions", box=None)
        table.add_column("#", style="cyan", justify="right")
        table.add_column("ID", style="green")
        table.add_column("Model")
        table.add_column("Msgs", justify="right")
        table.add_column("Updated", style="dim")
        for i, chat_session in enumerate(sessions, 1):
            session_id = str(getattr(chat_session, "id", "?"))
            marker = " [cyan]*[/cyan]" if session_id == self.session.llmcore_session_id else ""
            table.add_row(
                str(i),
                f"{session_id}{marker}",
                _session_model(chat_session),
                str(len(getattr(chat_session, "messages", None) or [])),
                _format_timestamp(getattr(chat_session, "updated_at", None)),
            )
        console.print()
        console.print(table)
        console.print("[dim]Pick with /resume <#> or /resume <id>  (* = current)[/dim]\n")
        return True

    async def _pick_resume_session(self, llmcore: Any, token: str) -> bool:
        """Resolve a /resume argument (index or id) and re-attach to it."""
        if token.isdigit():
            listing = self._resume_listing
            if listing is None:
                listing = await self._fetch_recent_sessions(llmcore)
                if listing is None:
                    return True
            index = int(token)
            if not 1 <= index <= len(listing):
                console.print(f"[red]No session at index {index} — run /resume to list[/red]")
                return True
            target_id = str(getattr(listing[index - 1], "id", ""))
        else:
            target_id = token

        if target_id == self.session.llmcore_session_id:
            console.print("[dim]Already attached to that session[/dim]")
            return True

        # Validate before switching so a typo never detaches the session.
        try:
            await llmcore.get_session(target_id)
        except Exception as e:
            console.print(f"[red]Session '{target_id}' not found: {e}[/red]")
            return True

        try:
            await self.session.resume_llmcore_session(target_id)
        except Exception as e:
            console.print(f"[red]Failed to resume '{target_id}': {e}[/red]")
            return True

        transcript = self.session.get_transcript()
        console.print(f"[green]✓ Attached to llmcore session:[/green] {target_id}")
        console.print(
            f"[dim]{len(transcript)} transcript message(s) restored — /history to view[/dim]"
        )
        return True

    @command("tools", help="List tools visible to the dispatcher")
    async def _cmd_tools(self, args: str) -> bool:
        """List every tool on the dispatcher bus with risk/approval markers (F2)."""
        dispatcher = getattr(self.session, "_tool_dispatcher", None)
        if dispatcher is None:
            console.print("[yellow]Tool dispatcher not available — no tools loaded[/yellow]")
            return True
        try:
            # Off the event loop: listing may lazily connect a tool source
            # (e.g. an MCP server spawn + handshake) and block for seconds.
            entries = await asyncio.to_thread(dispatcher.list_tool_entries)
        except Exception as e:
            console.print(f"[red]Failed to list tools: {e}[/red]")
            return True
        if not entries:
            console.print("[dim]No tools registered[/dim]")
            return True

        risk_styles = {"low": "green", "medium": "yellow", "high": "red"}
        table = Table(title=f"Tools ({len(entries)})", box=None)
        table.add_column("Tool", style="cyan")
        table.add_column("Risk")
        table.add_column("Approval")
        table.add_column("Source", style="dim")
        table.add_column("Description")
        for tool_def, source in entries:
            risk = str(getattr(tool_def, "risk_level", "unknown"))
            style = risk_styles.get(risk, "white")
            approval = (
                "[yellow]⚠ ask[/yellow]"
                if getattr(tool_def, "requires_approval", False)
                else "[green]auto[/green]"
            )
            label = (
                "plugins"
                if source is None
                else str(getattr(source, "name", None) or type(source).__name__)
            )
            description = " ".join(str(getattr(tool_def, "description", "")).split())
            if len(description) > 60:
                description = description[:57] + "..."
            table.add_row(
                str(tool_def.name),
                f"[{style}]{risk}[/{style}]",
                approval,
                label,
                description,
            )
        console.print()
        console.print(table)
        console.print()
        return True

    @command(
        "undo",
        help=(
            "Revert the most recent file mutation\n"
            "Restores the pre-image snapshot from .wairu/undo (or deletes a created file)."
        ),
    )
    async def _cmd_undo(self, args: str) -> bool:
        """Revert the most recent mutating file-tool execution (F3)."""
        undo = getattr(self.session, "_undo_manager", None)
        if undo is None:
            console.print("[yellow]Undo not available — tool calling is not initialized[/yellow]")
            return True
        result = await asyncio.to_thread(undo.undo_last)
        if result.ok:
            console.print(f"[green]✓ {result.message}[/green]")
        else:
            console.print(f"[yellow]{result.message}[/yellow]")
        return True

    @command("cost", help="Show token usage and estimated cost")
    async def _cmd_cost(self, args: str) -> bool:
        """Show wairu token counters plus llmcore session stats/cost (F2/F12).

        The "This run" block comes from the dispatcher's live
        :class:`~wairu.sessions.usage.UsageTally` (F12) and covers the
        current process only; llmcore figures are best-effort:
        ``get_session_token_stats`` and ``estimate_session_cost`` are
        queried when available and their failures degrade to the
        wairu-side counter only.
        """
        info = self.session.get_session_info()

        table = Table(title="Session Cost", box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Tokens used (wairu)", f"{info['tokens_used']:,}")

        # F12: live dispatcher tally — this run's metered usage.
        tally = self._dispatcher_usage_tally()
        if tally is not None and (tally.calls or tally.unmetered_calls):
            calls = str(tally.calls)
            if tally.unmetered_calls:
                calls += f" (+{tally.unmetered_calls} unmetered)"
            table.add_row("This run — input tokens", f"{tally.input_tokens:,}")
            table.add_row("This run — output tokens", f"{tally.output_tokens:,}")
            table.add_row("This run — LLM calls", calls)
            if tally.cost_available:
                table.add_row("This run — est. cost", f"${tally.cost_usd:.4f}")
            last_turn = f"in {tally.turn_input_tokens:,} / out {tally.turn_output_tokens:,}"
            if tally.turn_cost_available:
                last_turn += f" · est ${tally.turn_cost_usd:.4f}"
            table.add_row("Last turn", last_turn)

        # S-3: per-turn attributed cost from the correlation tracker —
        # shown only when attribution data exists for the latest turn.
        attributed = self._last_turn_attribution()
        if attributed is not None:
            turn_no, stats = attributed
            table.add_row(
                f"Turn {turn_no} — attributed",
                f"{stats.get('call_count', 0)} call(s) · "
                f"{stats.get('total_tokens') or 0:,} tokens · "
                f"${stats.get('total_cost_usd') or 0.0:.4f}",
            )

        llmcore = getattr(self.session, "_llmcore", None)
        session_id = getattr(self.session, "llmcore_session_id", None)

        stats = None
        if llmcore is not None and session_id and hasattr(llmcore, "get_session_token_stats"):
            try:
                stats = await llmcore.get_session_token_stats(session_id)
            except Exception as e:
                logger.debug("Session token stats unavailable: %s", e)
        if stats is not None:
            table.add_row("Prompt tokens", f"{getattr(stats, 'total_prompt_tokens', 0):,}")
            table.add_row(
                "Completion tokens", f"{getattr(stats, 'total_completion_tokens', 0):,}"
            )
            table.add_row("Total tokens", f"{getattr(stats, 'total_tokens', 0):,}")
            table.add_row("Interactions", str(getattr(stats, "interaction_count", 0)))
            cached = getattr(stats, "total_cached_tokens", 0)
            if cached:
                table.add_row("Cached tokens", f"{cached:,}")

        cost = None
        if llmcore is not None and session_id and hasattr(llmcore, "estimate_session_cost"):
            try:
                cost = await llmcore.estimate_session_cost(session_id)
            except Exception as e:
                logger.debug("Session cost estimate unavailable: %s", e)
        if cost is not None and getattr(cost, "pricing_source", "unavailable") != "unavailable":
            currency = getattr(cost, "currency", "USD")
            table.add_row(
                "Estimated cost", f"{getattr(cost, 'total_cost', 0.0):.4f} {currency}"
            )
            table.add_row("Pricing source", str(cost.pricing_source))

        console.print()
        console.print(table)
        if stats is None and cost is None:
            console.print(
                "[dim]llmcore session stats unavailable — showing wairu counters only[/dim]"
            )
        console.print()
        return True

    @command(
        "memory",
        help=(
            "Inspect long-term memory (F6)\n"
            "/memory search <query>  Search stored memories\n"
            "/memory recent          Show the most recent memories\n"
            "/memory forget <id>     Forget a memory by id"
        ),
    )
    async def _cmd_memory(self, args: str) -> bool:
        """Search / list / forget long-term memories (F6).

        Requires ``[wairu.memory] long_term = true`` (and semantiscan); when
        disabled, prints how to enable instead of failing.
        """
        parts = args.strip().split(maxsplit=1)
        action = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        if action not in ("search", "recent", "forget"):
            console.print(
                "[dim]Usage: /memory search <query> | /memory recent | /memory forget <id>[/dim]"
            )
            return True

        memory = await self._get_long_term_memory()
        if memory is None:
            console.print(
                "[yellow]Long-term memory is disabled.[/yellow] Enable it with "
                "[cyan]long_term = true[/cyan] under [cyan]\\[wairu.memory][/cyan] "
                "in your config (requires the semantiscan package)."
            )
            return True

        try:
            if action == "search":
                if not rest:
                    console.print("[dim]Usage: /memory search <query>[/dim]")
                    return True
                memories = await memory.recall(rest, top_k=10)
                if not memories:
                    console.print("[dim]No memories matched.[/dim]")
                    return True
                self._render_memories(memories, title=f"Memories matching {rest!r}")
            elif action == "recent":
                memories = await memory.recent(limit=10)
                if not memories:
                    console.print("[dim]No memories stored yet.[/dim]")
                    return True
                self._render_memories(memories, title="Recent memories")
            else:  # forget
                if not rest:
                    console.print("[dim]Usage: /memory forget <id>[/dim]")
                    return True
                if await memory.forget(rest):
                    console.print(f"[green]✓ Forgot memory {rest}[/green]")
                else:
                    console.print(f"[yellow]No memory found with id '{rest}'[/yellow]")
        except Exception as e:
            console.print(f"[red]Memory operation failed: {e}[/red]")
        return True

    def _dispatcher_usage_tally(self) -> Any:
        """The live dispatcher's :class:`UsageTally`, or ``None`` (F12).

        Type-checked so sessions doubled with ``MagicMock`` (tests) or
        without a dispatcher degrade to no tally rows.
        """
        from wairu.sessions.usage import UsageTally

        dispatcher = getattr(self.session, "_tool_dispatcher", None)
        tally = getattr(dispatcher, "usage_tally", None)
        return tally if isinstance(tally, UsageTally) else None

    def _last_turn_attribution(self) -> Optional[tuple[int, dict[str, Any]]]:
        """S-3 attributed stats for the latest turn, or ``None``.

        ``None`` unless the session tracked turn correlation ids AND the
        correlation cost tracker holds data for the latest turn's id.
        Type-checked so ``MagicMock`` session doubles degrade to no row;
        never raises.
        """
        try:
            from wairu.sessions.correlation import cost_summary_by_correlation

            turn_ids = getattr(self.session, "_turn_correlation_ids", None)
            if not isinstance(turn_ids, dict) or not turn_ids:
                return None
            summary = cost_summary_by_correlation()
            if not summary:
                return None
            turn_no = max(turn_ids)
            stats = summary.get(turn_ids[turn_no])
            if not isinstance(stats, dict):
                return None
            return turn_no, stats
        except Exception as e:
            logger.debug("Correlation attribution unavailable: %s", e)
            return None

    async def _get_long_term_memory(self) -> Any:
        """The session-shared LongTermMemory, or ``None`` when disabled."""
        try:
            from wairu.long_term_memory import long_term_memory_from_registry

            registry = getattr(self.session, "_plugin_registry", None)
            return await long_term_memory_from_registry(registry)
        except Exception as e:
            logger.debug("Long-term memory unavailable: %s", e)
            return None

    @staticmethod
    def _render_memories(memories: list[dict[str, Any]], title: str) -> None:
        """Render memory dicts (from recall/recent) as a compact table."""
        has_score = any("score" in m for m in memories)
        table = Table(title=title, box=None)
        table.add_column("Id", style="cyan", no_wrap=True)
        table.add_column("Memory")
        table.add_column("Tags", style="dim")
        table.add_column("Score" if has_score else "Created", style="dim", justify="right")
        for m in memories:
            text = " ".join(str(m.get("text", "")).split())
            if len(text) > 80:
                text = text[:77] + "..."
            tags = ", ".join(str(t) for t in (m.get("tags") or []))
            last = (
                f"{float(m.get('score', 0.0)):.2f}"
                if has_score
                else _format_timestamp(m.get("created_at"))
            )
            table.add_row(str(m.get("id", "")), text, tags, last)
        console.print()
        console.print(table)
        console.print()


# ---------------------------------------------------------------------------
# /resume display helpers
# ---------------------------------------------------------------------------


def _session_sort_key(chat_session: Any) -> float:
    """Sortable epoch for a session's ``updated_at`` (0.0 when unknown)."""
    ts = getattr(chat_session, "updated_at", None)
    if hasattr(ts, "timestamp"):
        try:
            return float(ts.timestamp())
        except Exception:
            return 0.0
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _session_model(chat_session: Any) -> str:
    """Best-effort model name for a stored llmcore session."""
    metadata = getattr(chat_session, "metadata", None) or {}
    model = metadata.get("model") if isinstance(metadata, dict) else None
    if model:
        return str(model)
    for message in reversed(getattr(chat_session, "messages", None) or []):
        message_metadata = getattr(message, "metadata", None) or {}
        if isinstance(message_metadata, dict) and message_metadata.get("model"):
            return str(message_metadata["model"])
    return "-"


def _format_timestamp(ts: Any) -> str:
    """Compact display form of a datetime/ISO-string timestamp."""
    if hasattr(ts, "strftime"):
        return ts.strftime("%Y-%m-%d %H:%M")
    if isinstance(ts, str):
        return ts[:16].replace("T", " ")
    return "-"


__all__ = [
    "CommandRegistry",
    "CommandSpec",
    "REPLCommandHandler",
    "command",
]
