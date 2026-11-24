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

import argparse
import asyncio
import inspect
import json
import logging
import re
import shlex
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from wairu.repl.session import REPLSession

logger = logging.getLogger(__name__)
console = Console()
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _escape_terminal_controls(text: str) -> str:
    return _CONTROL.sub(lambda match: repr(match[0])[1:-1], text)


def parse_compaction(args: str) -> argparse.Namespace:
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT

    parser = argparse.ArgumentParser(prog="/compact", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--keep-recent", type=int, default=DEFAULT_KEEP_RECENT)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--commit")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--offload-images", action="store_true")
    try:
        flags, unknown = parser.parse_known_args(shlex.split(args))
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if unknown or flags.keep_recent < 1:
        raise ValueError("Use /help compact for options. --keep-recent needs a positive message count.")
    if flags.commit is not None and (
        flags.preview or flags.summarize or not re.fullmatch("[0-9a-f]{64}", flags.commit)
    ):
        raise ValueError("Use /compact --commit PROPOSAL and the same --keep-recent and media options.")
    return flags


def format_compaction(review, flags) -> str:
    amount = review["estimate"]
    applied = "sequence" in review
    action = "Compacted" if applied else "Proposed handoff for"
    text = (
        f"{action} {len(review['source_ids'])} older messages. "
        f"{review['retained_messages']} recent messages kept. "
        f"Local estimate for covered context {amount['source_tokens']:,} → {amount['handoff_tokens']:,} tokens."
    )
    if not applied:
        command = f"/compact --commit {review['proposal']} --keep-recent {flags.keep_recent}"
        if flags.offload_images:
            command += " --offload-images"
        text += f"\n{_escape_terminal_controls(review['text'])}\n{command}"
    return text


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
    options: tuple[str, ...] = ()


def command(
    name: str,
    *,
    aliases: Sequence[str] = (),
    help: str = "",  # noqa: A002 — mirrors CommandSpec.help; argparse-style API
    options: Sequence[str] = (),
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
            options=tuple(options),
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

    def complete(self, draft: str) -> list[tuple[str, str]]:
        """Return full-draft replacements using only public command metadata."""
        prefix = draft.lstrip()
        if not prefix.startswith("/") or "\n" in prefix or "\r" in prefix:
            return []
        token, space, suffix = prefix[1:].partition(" ")
        lead = draft[:len(draft) - len(prefix)]
        if space:
            spec = self.resolve(token)
            if spec is None:
                return []
            options = tuple(self._lookup) if spec.name == "help" else spec.options
            return [
                (f"{lead}/{token} {name}", "")
                for name in options if name.startswith(suffix.lower())
            ]
        rows = []
        for name, spec in self._lookup.items():
            if name.startswith(token.lower()) and (token or name == spec.name):
                summary = spec.help.split("\n", 1)[0]
                if name != spec.name:
                    summary = f"Alias for /{spec.name} · {summary}"
                rows.append((f"{lead}/{name}", summary))
        return sorted(rows, key=lambda row: (row[0].strip() != prefix.lower(), row[0]))


# ---------------------------------------------------------------------------
# Command handler
# ---------------------------------------------------------------------------


def _swarm_retry_options(tokens: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    members = []
    it = iter(tokens)
    for flag in it:
        if flag == "--retry-unknown" and "retry_unknown" not in options:
            options["retry_unknown"] = True
        elif flag == "--restart" and "restart" not in options:
            options["restart"] = True
        elif flag == "--member" or (flag == "--generation" and "generation" not in options):
            value = next(it, "")
            if not value.isascii() or not value.isdecimal() or int(value) < 1:
                raise ValueError(f"{flag} requires a positive integer")
            if flag == "--member":
                members.append(int(value))
            else:
                options["generation"] = int(value)
        else:
            raise ValueError(f"Unexpected swarm resume option {flag}")
    if members:
        options["members"] = members
    return options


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
        command_line = command_line.lstrip().lstrip("/").strip()

        if not command_line:
            return await self._cmd_help("")

        # Split into command and arguments
        parts = command_line.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        # Look up command
        spec = self.registry.resolve(cmd)

        if spec is not None:
            from wairu.repl.command_input import credential_command_has_extra_input

            if credential_command_has_extra_input(f"/{command_line}"):
                console.print("Use /help auth for key setup. Only enter the key at the hidden prompt.", style="yellow")
                return True
            return await self._invoke(spec, args)
        else:
            console.print("Unknown slash command.", style="red")
            matches = self.registry.complete(f"/{cmd}")
            if matches:
                console.print("Matches " + ", ".join(item for item, _ in matches[:5]), markup=False)
            console.print("Use /help for available commands.", style="dim")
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

    @command("help", aliases=("h", "?"), help="List commands or use /help COMMAND for syntax")
    async def _cmd_help(self, args: str) -> bool:
        """Show help information."""
        if args:
            spec = self.registry.resolve(args.strip().lstrip("/"))
            if spec is None:
                console.print("Unknown command. Use /help to list commands.", style="yellow")
                return True
            names = ", ".join(f"/{name}" for name in (spec.name, *spec.aliases))
            console.print(Panel(Text(spec.help or "No help available."), title=Text(names), border_style="blue"))
            return True
        console.print(Panel(self._format_help(), title="Help", border_style="blue"))
        return True

    def _format_help(self) -> str:
        """Render the command list (from the registry) plus usage tips."""
        from rich.markup import escape

        specs = sorted(self.registry.specs(), key=lambda spec: spec.name.casefold())
        labels = [
            ", ".join(f"/{n}" for n in (spec.name, *spec.aliases)) for spec in specs
        ]
        width = max((len(label) for label in labels), default=0) + 2

        lines = ["[bold]REPL Commands[/bold]", ""]
        for spec, label in zip(specs, labels, strict=True):
            summary = spec.help.split("\n", 1)[0]
            if spec.name == "swarm":
                summary = "Run and inspect review workers and their recorded batches"
            summary = escape(summary)
            if spec.source != "builtin":
                summary = f"{summary} [dim](plugin: {escape(spec.source)})[/dim]"
            lines.append(f"[cyan]{escape(label)}[/cyan]{' ' * (width - len(label))}{summary}")

        lines += [
            "",
            "[bold]Tips[/bold]",
            "• Just type normally to chat with the assistant",
            "• Use Tab for completion and /help COMMAND for syntax",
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
            "/goal clear      Clear current goal\n"
            "/goal status     Inspect the current verified goal\n"
            "/goal track ASSIGNMENT PLAN_REVISION DIGEST\n"
            "/goal run AT [--rounds N --route INSTANCE/MODEL --budget BUDGET]\n"
            "  Add --verify-rounds on the first run to use the enrolled verifier after each round\n"
            "/goal complete AT BASE HEAD, or /goal pause|resume|cancel AT\n"
            "/goal waive AT CHECK REASON or /goal revoke-waiver AT CHECK\n"
            "/goal history [AFTER]"
        ),
    )
    async def _cmd_goal(self, args: str) -> bool:
        """Manage goals."""
        from wairu.sessions.foreground_goals import format_goal_driver
        from wairu.sessions.journal import default_journal
        from wairu.sessions.verified_goals import VERIFIED_GOAL_ACTIONS, format_verified_goal, verified_goal_command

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
        elif (action := args.split()[0]) == "run" or action in VERIFIED_GOAL_ACTIONS:
            try:
                if action == "run":
                    view, state = await self.session.arm_goal(args[len(action):])
                    console.print(format_goal_driver(state), markup=False, highlight=False)
                else:
                    view = await asyncio.to_thread(
                        verified_goal_command, default_journal(), str(Path.cwd().resolve()), self.session.session_id, args,
                    )
                    if action == "status":
                        console.print(format_goal_driver(self.session.goal_driver_view()), markup=False, highlight=False)
                console.print(format_verified_goal(view), markup=False, highlight=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False, highlight=False)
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

    @command("status", aliases=("s",), help="Show route, runtime, context and usage coverage")
    async def _cmd_status(self, args: str) -> bool:
        from wairu.repl.usage_stats import status_rows

        await self._show_statistics("Session Status", status_rows, args)
        return True

    @command(
        "tower",
        options=("assign", "base", "batch", "batches", "commit", "draft", "enroll", "graph", "land", "launch", "off", "on", "pause", "plan", "resume", "review", "run", "status", "stop", "teardown"),
        help=(
            "Coordinate managed worktrees in this Git repository\n"
            "/tower [status]                         Show base, assignments and batch activity\n"
            "/tower on | off                         Enable or disable Tower\n"
            "/tower [base] LOCAL_BRANCH              Select an existing local base\n"
            "/tower assign PATH [--owns PATH] [--require-verification | --verifier-profile FILE]\n"
            "  With --verifier-profile, add --reviewer-preset NAME --review-budget ID for council review\n"
            "/tower enroll ASSIGNMENT                Include an existing managed worktree\n"
            "/tower launch FILE [--apply DIGEST]     Review or launch parallel missions\n"
            "/tower plan FILE [--apply DIGEST]       Review a mission dependency graph\n"
            "/tower draft --route INSTANCE:MODEL --budget ID [--owns PATH] [--reads PATH]\n"
            "  [--kind build|survey|artifact] [--survey-route INSTANCE:MODEL] [--finding ID] [--peer-messages]\n"
            "  [--auto-commit] [--auto-rebase] [--auto-review --review-profile-from ASSIGNMENT] -- OBJECTIVE\n"
            "/tower draft list | show DRAFT | resume DRAFT | apply DRAFT DIGEST\n"
            "/tower findings [list [--state STATE] [--assignment ID] [--batch BATCH] [--before ID]]\n"
            "/tower findings show ID                 Inspect the finding and its Git evidence\n"
            "/tower findings council ID --preset PRESET [--budget ID] [--apply DIGEST]\n"
            "/tower findings route ID ASSIGNMENT --at REV [--reason TEXT]\n"
            "/tower findings resolve ID COMMIT --at REV --reason TEXT\n"
            "/tower findings resolve ID --plan PLAN [--at REV --apply DIGEST --reason TEXT]\n"
            "/tower findings dismiss ID --at REV --reason TEXT\n"
            "/tower graph [PLAN]                     Inspect planned missions and dependencies\n"
            "/tower run PLAN [--watch]               Launch ready missions and optionally watch for landings\n"
            "/tower pause PLAN                       Disarm new waves for a plan\n"
            "/tower batch BATCH                      Inspect mission results\n"
            "/tower batches [--before BATCH]          Browse repository batch history and recovery actions\n"
            "/tower commit BATCH MEMBER              Commit a finished writer's recorded files in its assignment\n"
            "/tower timeline BATCH [MEMBER]          Follow mission, worker and review receipts\n"
            "/tower send BATCH MISSION GENERATION [--id ID] -- INSTRUCTION\n"
            "/tower broadcast BATCH GENERATION [--id ID] -- INSTRUCTION\n"
            "/tower messages BATCH [MISSION] [--id ID] | BATCH --broadcast ID\n"
            "/tower revoke-peers BATCH GENERATION     Stop new sibling observations\n"
            "/tower survey BATCH MEMBER              Inspect a sealed read-only mission report\n"
            "/tower artifact BATCH MEMBER            Preview the committed deliverables\n"
            "/tower artifact BATCH MEMBER --manifest DIGEST [--offset N]\n"
            "/tower artifact BATCH MEMBER --show DIGEST PATH\n"
            "/tower artifact BATCH MEMBER --accept DIGEST | --abort DIGEST\n"
            "/tower artifact BATCH MEMBER --changes-requested DIGEST --reason TEXT\n"
            "/tower artifact BATCH MEMBER --revise DIGEST  Continue the worker from its rejected delivery\n"
            "/tower stop BATCH MEMBER GENERATION     Stop a selected mission\n"
            "/tower resume BATCH --generation G [--member N] [--retry-unknown]\n"
            "/tower review BATCH MEMBER [--apply DIGEST]  Verify and review a committed mission\n"
            "/tower rebase ASSIGNMENT [--apply DIGEST | --abort DIGEST]  Replay on the current target\n"
            "/tower land ASSIGNMENT [REVIEW] [--apply DIGEST | --abort DIGEST]  Approve and integrate a reviewed build\n"
            "/tower teardown [--apply DIGEST]        Preview or retire reviewed checkouts"
        ),
    )
    async def _cmd_tower(self, args: str) -> bool:
        from threading import Event

        from wairu.repl.tower import is_tower_inspection, is_tower_runner, run_tower, tower_report

        try:
            if is_tower_runner(f"/tower {args}"):
                report = await run_tower(args, self.session.config_path, lambda msg: console.print(Text(msg)))
            elif is_tower_inspection(f"/tower {args}"):
                report = await asyncio.to_thread(tower_report, args)
            else:
                stop = Event()
                operation = asyncio.create_task(asyncio.to_thread(tower_report, args, stop=stop))
                while not operation.done():
                    try:
                        await asyncio.shield(operation)
                    except asyncio.CancelledError:
                        stop.set()
                report = operation.result()
        except (ValueError, OSError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text(_escape_terminal_controls(report)))
        return True

    @command("clear", aliases=("cls",), help="Clear the screen")
    async def _cmd_clear(self, args: str) -> bool:
        """Clear the screen."""
        console.clear()
        return True

    @command("btw", help="Ask a side question from the completed conversation. /btw [QUESTION]")
    async def _cmd_btw(self, args: str) -> bool:
        from prompt_toolkit import PromptSession

        from wairu.repl.side_chat import SideConversation, side_error, side_usage

        if not args and (getattr(self.session, "_ui", None) is not None or not getattr(self.session, "_prompt_session", None)):
            console.print("Use /btw QUESTION here.")
            return True
        try:
            side = SideConversation(self.session)
        except Exception as exc:
            console.print(Text(side_error(exc), style="yellow"))
            return True
        prompt = None if args else PromptSession()
        question = args
        while True:
            try:
                if prompt is not None:
                    question = (await prompt.prompt_async("Side question (blank returns to chat) > ")).strip()
                if not question:
                    return True
                answer, usage = await side.ask(question)
                console.print(Text(_escape_terminal_controls(answer)))
                console.print(Text(side_usage(usage), style="dim"))
            except (EOFError, KeyboardInterrupt):
                return True
            except Exception as exc:
                console.print(Text(side_error(exc), style="yellow"))
            if prompt is None:
                return True

    @command("new", help="Start a fresh conversation and keep the previous one")
    async def _cmd_new(self, args: str) -> bool:
        if args.strip():
            console.print("Usage: /new")
            return True
        try:
            pending = await self.session.start_fresh_conversation()
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        if pending:
            console.print(f"Pending turn {pending} remains with the saved conversation.", markup=False)
        console.print(f"Saved conversation {self.session.session_id}. Starting a fresh one.", markup=False)
        return False

    @command(
        "compact", options=("cancel", "--preview", "--keep-recent", "--summarize", "--offload-images", "--commit"),
        help=(
            "Compact older Lite context and keep the full transcript\n"
            "/compact [--keep-recent N]\n"
            "/compact --preview [--keep-recent N]\n"
            "/compact --commit PROPOSAL [--keep-recent N]\n"
            "AVUI can queue it behind a running turn. /compact cancel clears the queue.\n"
            "Add --summarize to request a reviewed model draft for a recorded session.\n"
            "Use --offload-images to include saved image references in a recorded session."
        ),
    )
    async def _cmd_compact(self, args: str) -> bool:
        if args.casefold() == "cancel":
            console.print("No compaction is queued.")
            return True
        try:
            flags = parse_compaction(args)
            review = await self.session.compact_history(**vars(flags))
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        console.print(Text(format_compaction(review, flags)))
        return True

    @command("title", aliases=("rename",), help="Show or change the conversation title. /title [TEXT]")
    async def _cmd_title(self, args: str) -> bool:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_history import set_session_title

        try:
            if args:
                title = await asyncio.to_thread(
                    set_session_title, default_journal(), str(Path.cwd().resolve()), self.session.session_id, args,
                )
            else:
                title = await self.session.conversation_title()
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
        else:
            console.print(Text(f"Title set · {title}" if args else title or "Untitled conversation"))
        return True

    @command("export-md", aliases=("export",), help="Export the visible conversation. /export-md [PATH]")
    async def _cmd_export_md(self, args: str) -> bool:
        from wairu.repl.transcript import export_markdown

        try:
            paths = shlex.split(args)
            if len(paths) > 1:
                raise ValueError("Usage: /export-md [PATH]")
            path = Path(paths[0]).expanduser() if paths else Path(f"wairu-{self.session.session_id}.md")
            count = await asyncio.to_thread(export_markdown, self.session.get_transcript(), path)
        except FileExistsError:
            console.print("The export destination already exists. Choose a new path.", style="yellow")
        except (OSError, ValueError) as exc:
            console.print(Text(str(exc), style="yellow"))
        else:
            console.print(f"Exported {count} messages to {path}.", markup=False, highlight=False)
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
                if turn.get("kind") == "steering":
                    role = "steering"
                content = " ".join(str(turn.get("content", "")).split())
                if len(content) > 120:
                    content = content[:117] + "..."
                style = "cyan" if role in {"user", "steering"} else "green"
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

    @command("session", help="Show session info or export history with /session export PATH")
    async def _cmd_session(self, args: str) -> bool:
        """Show session information."""
        if args.strip():
            from pathlib import Path

            from llmcore.exceptions import LLMCoreError

            from wairu.sessions.portable import export_archive

            action, _, path = args.strip().partition(" ")
            if action != "export" or not path.strip():
                console.print("Usage: /session export PATH")
                return True
            if self.session._llmcore is None:
                console.print("The llmcore session store is unavailable")
                return True
            try:
                result = await export_archive(self.session._llmcore, self.session.llmcore_session_id,
                                              Path.cwd().resolve(), Path(path.strip()).expanduser())
            except LLMCoreError:
                console.print("Could not read the conversation from the configured store")
            except (OSError, ValueError) as exc:
                console.print(str(exc), markup=False)
            else:
                console.print(f"Exported {result['messages']} messages to the private archive.")
            return True
        console.print(f"\n[bold]Current Session:[/bold] {self.session.session_id}")
        console.print(f"[dim]Conversation ID: {self.session.llmcore_session_id}[/dim]")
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
        aliases=("models",),
        options=("pick", "show", "auto", "default", "default show", "default save", "default clear"),
        help=(
            "Choose a provider, model and reasoning effort\n"
            "/model [pick]                               Open the picker\n"
            "/model show                                 Show the active route\n"
            "/model MODEL or /model INSTANCE:MODEL        Set the exact route\n"
            "Add --effort LEVEL to set a supported reasoning level.\n"
            "/model auto                                 Toggle configured tier routing\n"
            "/model default [show|save|clear]              Manage the startup route for this config profile"
        ),
    )
    async def _cmd_model(self, args: str) -> bool:
        from wairu.repl.route_picker import apply_route, choose_route, current_route, parse_model_reference

        args = args.strip()
        words = args.lower().split()
        if words[:1] == ["default"]:
            from wairu.repl.startup_route import startup_route_command

            try:
                console.print(Text(await startup_route_command(self.session, words[1:])))
            except ValueError as exc:
                console.print(Text(str(exc), style="yellow"))
            return True
        pool = getattr(self.session, "recorded_pool_name", None)
        if isinstance(pool, str) and pool:
            console.print("Guarded model pool: ", pool, sep="", markup=False)
            if args not in ("", "show"):
                console.print("Start a new run to select a different route.")
            return True
        router = getattr(self.session, "_router", None)
        if args.lower() == "auto":
            if router is None or not router.available:
                console.print("Smart routing unavailable. Configure [wairu.model_tiers] first.", markup=False)
                return True
            router.enabled = not router.enabled
            if router.enabled:
                self.session.manual_route = False
                self.session.reasoning_effort = None
            console.print(f"Smart routing {'enabled' if router.enabled else 'disabled'}.")
            return True
        if args.lower() == "show":
            console.print(f"Current route · {current_route(self.session)}", markup=False)
            return True
        try:
            if args.lower() in {"", "pick"}:
                prompt = getattr(self.session, "_prompt_session", None)
                if getattr(self.session, "_ui", None) is not None or not prompt:
                    console.print(f"Current route · {current_route(self.session)}", markup=False)
                    console.print("Use /model INSTANCE:MODEL or open the AVUI picker.")
                    return True
                from prompt_toolkit import PromptSession

                route = await choose_route(self.session, PromptSession().prompt_async)
            else:
                parts = shlex.split(args)
                if not parts or parts[0].startswith("-"):
                    raise ValueError("Use /model INSTANCE:MODEL [--effort LEVEL].")
                if len(parts) == 1:
                    model, effort = parts[0], None
                elif len(parts) == 3 and parts[1] == "--effort":
                    model, effort = parts[0], parts[2]
                else:
                    raise ValueError("Use /model INSTANCE:MODEL [--effort LEVEL].")
                provider, model_id = parse_model_reference(self.session, model)
                route = await apply_route(self.session, provider=provider, model=model_id, effort=effort)
            if route is not None:
                console.print(f"Route selected · {route}", markup=False)
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command(
        "secondary-model",
        options=("default", "pick", "show"),
        help=(
            "Choose the model for fresh independent swarm workers\n"
            "/secondary-model [pick]             Open the worker model picker\n"
            "/secondary-model INSTANCE:MODEL     Select an exact worker route\n"
            "/secondary-model show|default       Show or clear the selection"
        ),
    )
    async def _cmd_secondary_model(self, args: str) -> bool:
        from wairu.repl.route_picker import apply_worker_route, choose_route, parse_model_reference, worker_route_text

        try:
            parts = shlex.split(args)
            if not parts or parts == ["pick"]:
                if getattr(self.session, "_ui", None) is None and getattr(self.session, "_prompt_session", None):
                    from prompt_toolkit import PromptSession

                    if await choose_route(self.session, PromptSession().prompt_async, worker=True) is None:
                        return True
            elif parts == ["default"]:
                await apply_worker_route(self.session, None, None)
            elif parts != ["show"]:
                if len(parts) != 1:
                    raise ValueError("Use /secondary-model INSTANCE:MODEL.")
                await apply_worker_route(self.session, *parse_model_reference(self.session, parts[0]))
            console.print(Text(worker_route_text(self.session)))
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command(
        "provider",
        aliases=("providers",),
        options=("add", "list", "refresh"),
        help=(
            "Choose a provider, with key setup for missing credentials\n"
            "/provider             Open the provider picker\n"
            "/provider INSTANCE    Select that provider's default model\n"
            "/provider list        List configured providers\n"
            "/provider refresh [INSTANCE]    Fetch one provider's model list or all ready lists\n"
            "/provider add NAME BASE_URL MODEL [--key-env VARIABLE | --no-key] [--context TOKENS]\n"
            "    Add an OpenAI-compatible endpoint"
        ),
    )
    async def _cmd_provider(self, args: str) -> bool:
        from wairu.repl.model_catalog import refresh_catalogs
        from wairu.repl.route_picker import apply_route, choose_route, current_route, provider_choices

        try:
            parts = shlex.split(args)
            if parts and parts[0].casefold() == "add":
                from wairu.config.provider_setup import add_provider

                console.print(Text(await add_provider(self.session, parts[1:])))
            elif parts and parts[0].casefold() == "refresh":
                if len(parts) > 2:
                    raise ValueError("Use /provider refresh [INSTANCE].")
                results = await refresh_catalogs(self.session, parts[1] if len(parts) == 2 else None)
                for result in results:
                    console.print(Text(str(result), style="yellow" if result.problem else None))
            elif not parts and getattr(self.session, "_ui", None) is None:
                from prompt_toolkit import PromptSession

                route = await choose_route(self.session, PromptSession().prompt_async, provider_only=True)
                if route is not None:
                    console.print(f"Route selected · {route}", markup=False)
            elif not parts or parts == ["list"]:
                console.print(f"Current route · {current_route(self.session)}", markup=False)
                providers = await provider_choices(self.session)
                if providers:
                    for provider in providers:
                        console.print(Text(str(provider), style="dim" if provider.needs_key else None))
                else:
                    console.print("No configured providers.")
                console.print("Use /model to choose a route or /auth to inspect key sources.")
            elif len(parts) == 1:
                route = await apply_route(self.session, provider=parts[0], default_model=True, effort="default")
                console.print(f"Route selected · {route}", markup=False)
            else:
                raise ValueError("Use /provider [INSTANCE].")
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command("effort", options=("default",), help="Show reasoning levels or use /effort LEVEL (default clears)")
    async def _cmd_effort(self, args: str) -> bool:
        from wairu.repl.route_picker import apply_route, current_route, effort_choices

        try:
            parts = shlex.split(args)
            if not parts:
                route = current_route(self.session)
                levels = effort_choices(self.session, route.provider, route.model)
                console.print(f"Current route · {route}", markup=False)
                console.print("Available effort · " + (", ".join(levels) or "provider default"), markup=False)
            elif len(parts) == 1:
                route = await apply_route(self.session, effort=parts[0])
                console.print(f"Route selected · {route}", markup=False)
            else:
                raise ValueError("Use /effort [LEVEL].")
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command(
        "auth",
        options=("list", "add", "remove"),
        help=(
            "Manage provider keys in the operating system keyring\n"
            "/auth [list]\n/auth add INSTANCE\n/auth remove INSTANCE\n"
            "Enter the key only at the hidden prompt."
        ),
    )
    async def _cmd_auth(self, args: str) -> bool:
        from wairu.credentials import handle_credentials

        console.print(Text(await handle_credentials(self.session, args)))
        return True

    @command("login", help="Register a key with a hidden prompt. /login [INSTANCE]")
    async def _cmd_login(self, args: str) -> bool:
        return await self._key_command("add", args)

    @command("logout", help="Remove a key from the OS keyring. /logout [INSTANCE]")
    async def _cmd_logout(self, args: str) -> bool:
        return await self._key_command("remove", args)

    async def _key_command(self, action: str, instance: str) -> bool:
        if not instance:
            value = self.session.get_session_info()["provider"]
            if value in {"default", "pool"}:
                console.print("Specify a configured provider instance.")
                return True
            instance = value
        return await self._cmd_auth(f"{action} {instance}")

    @command("version", help="Show the installed Wairu version")
    async def _cmd_version(self, args: str) -> bool:
        from wairu import __version__

        console.print(f"Wairu {__version__}")
        return True

    @command(
        "engine",
        help=(
            "Show or switch the runtime engine (lite/darwin/auto)\n"
            "/engine          Show the active engine + Darwin availability\n"
            "/engine lite     Every turn uses the default tool loop (the default)\n"
            "/engine darwin   Force every turn through the Darwin cognitive cycle\n"
            "/engine auto     Let the F5 router pick per turn (complex → darwin)"
        ),
    )
    async def _cmd_engine(self, args: str) -> bool:
        """Show or switch the runtime engine (lite/darwin/auto) (task)."""
        args = args.strip()
        session = self.session
        if not args:
            active = getattr(session, "active_engine", "lite")
            console.print(f"\n[bold]Active engine:[/bold] {active}")
            available = bool(getattr(session, "darwin_available", False))
            state = (
                "[green]available[/green]" if available else "[yellow]unavailable[/yellow]"
            )
            console.print(f"[bold]Darwin engine:[/bold] {state}")
            console.print(
                "[dim]lite = default tool loop · darwin = full cognitive cycle · "
                "auto = router picks per turn[/dim]\n"
            )
            return True
        switch = getattr(session, "set_engine", None)
        if not callable(switch):
            console.print("[red]Engine switching is not available in this session.[/red]")
            return True
        changed, message = switch(args)
        if changed:
            console.print(f"[green]✓ {message}[/green]")
        else:
            console.print(f"[yellow]{message}[/yellow]")
        return True

    @command(
        "image",
        aliases=("img",),
        help=(
            "Attach a local image to the next message: /image <path> [message]\n"
            "The image rides your next turn via the inline_images convention so a "
            "vision-capable model can see it. If you add a message after the path, "
            "it is sent immediately with the image attached."
        ),
    )
    async def _cmd_image(self, args: str) -> bool:
        """Stage a local image for the next turn (F12)."""
        parts = args.strip().split(maxsplit=1)
        if not parts or not parts[0]:
            console.print("[yellow]Usage:[/yellow] /image <path> [message]")
            return True
        path = parts[0]
        inline_message = parts[1].strip() if len(parts) > 1 else ""

        stage = getattr(self.session, "stage_image_attachment", None)
        if not callable(stage):
            console.print("[red]Image attachments are not available in this session.[/red]")
            return True
        try:
            info = stage(path)
        except FileNotFoundError:
            console.print(f"[red]Image not found:[/red] {path}")
            return True
        except ValueError as e:
            console.print(f"[red]Cannot attach image:[/red] {e}")
            return True
        except Exception as e:  # defensive: never crash the REPL on attach
            console.print(f"[red]Failed to attach image:[/red] {e}")
            return True

        console.print(
            f"[green]Attached[/green] {path} "
            f"([dim]{info['media_type']}[/dim]) — sent with your next message."
        )
        if inline_message:
            await self.session.process_input(inline_message)
        return True

    @command("image-ref", help="Reattach an image from the saved handoff. /image-ref REF [message]")
    async def _cmd_image_ref(self, args: str) -> bool:
        parts = args.split(maxsplit=1)
        if not parts:
            console.print("Use /image-ref REF [message].")
            return True
        try:
            media_type = await self.session.stage_saved_image(parts[0])
        except (OSError, ValueError) as exc:
            console.print(Text(f"Cannot reattach image. {exc}"))
            return True
        console.print(Text(f"Queued saved image ({media_type}) for the next message."))
        if len(parts) == 2:
            await self.session.process_input(parts[1])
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

    @command("fork", help="Fork a settled turn with /fork [TURN] [--name NAME]")
    async def _cmd_fork(self, args: str) -> bool:
        from llmcore.exceptions import LLMCoreError

        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_forks import fork_conversation
        from wairu.sessions.session_history import show_session

        client = self.session._llmcore
        if client is None:
            console.print("The llmcore session store is unavailable")
            return True
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        try:
            fields = shlex.split(args)
            name = None
            if "--name" in fields:
                at = fields.index("--name")
                if at != len(fields) - 2:
                    raise ValueError("Usage: /fork [TURN] [--name NAME]")
                name = fields[-1]
                fields = fields[:at]
            if len(fields) > 1 or (fields and fields[0].startswith("-")):
                raise ValueError("Usage: /fork [TURN] [--name NAME]")
            if not fields:
                owner = await asyncio.to_thread(show_session, journal, workspace, self.session.session_id, limit=1)
                if not owner["turns"]:
                    raise ValueError("Choose a settled turn to fork")
                fields = [owner["turns"][0]["turn_id"]]
            result = await fork_conversation(client, journal, workspace, fields[0], name)
        except LLMCoreError:
            console.print("Could not read or save the fork in the configured session store")
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(str(exc), markup=False)
        else:
            console.print(f"Conversation fork {result['session_id']} · {result['name']}", markup=False)
        return True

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

    @command("council", help="Consult selected models and inspect recorded decisions. Use /council for options.")
    async def _cmd_council(self, args: str) -> bool:
        from wairu.cli.commands.council import council_command

        try:
            message = await council_command(self.session, args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = f"Council command failed. {exc}"
        console.print(message, markup=False, highlight=False)
        return True

    @command(
        "trace", options=("ancestry", "body", "checkpoint", "diff", "effect", "explain", "find", "http", "inputs",
                          "note", "notes", "queries", "timeline", "tools"),
        help=("Inspect private or shareable traces\n"
              "/trace FILE                        Show the trace\n"
              "/trace diff FILE LEFT RIGHT         Compare prepared inputs\n"
              "/trace explain FILE [CALL]                     Follow a tool call and its receipts\n"
              "/trace find FILE [FILE ...] --where CONDITION   Search captured attempts\n"
              "/trace find --where CONDITION --save NAME      Save a workspace predicate\n"
              "/trace queries [--forget NAME]                  List or remove predicates\n"
              "/trace tools FILE [ATTEMPT]          Inspect tool declarations and changes\n"
              "/trace note FILE ATTEMPT CLAIM       Save a private note\n"
              "  --claim-file PATH  --subject TEXT  --hypothesis  --counterexample TEXT  --evidence ATTEMPT\n"
              "/trace notes FILE [ATTEMPT]          List verified notes\n"
              "/trace checkpoint FILE NOTE          Inspect a note's saved attempt"),
    )
    async def _cmd_trace(self, args: str) -> bool:
        from wairu.sessions.trace import inspect_trace_command

        try:
            console.print(await asyncio.to_thread(inspect_trace_command, args), markup=False, highlight=False)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(str(exc), markup=False, highlight=False)
        return True

    @command("context", help="Show last context or preview a draft with /context [--text] DRAFT")
    async def _cmd_context(self, args: str) -> bool:
        from llmcore.exceptions import LLMCoreError

        try:
            message = await self.session.inspect_context(args)
        except (LLMCoreError, OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("plan", help="Review a recorded session plan with /plan on, show, accept or revise")
    async def _cmd_plan(self, args: str) -> bool:
        try:
            message = await self.session.review_session_plan(args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("todos", help="Inspect tasks and their linked criterion evidence")
    async def _cmd_todos(self, args: str) -> bool:
        from wairu.sessions.session_tasks import format_tasks

        try:
            message = "Use /todos" if args.strip() else format_tasks(await self.session.task_view())
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("index", help="Rebuild the code index in a background job with /index [DIRECTORY]")
    async def _cmd_index(self, args: str) -> bool:
        import shlex

        from wairu.sessions.code_index_job import prepare_index_request, start_index_job

        try:
            paths = shlex.split(args)
            if len(paths) > 1:
                raise ValueError("Use /index [DIRECTORY]. Quote paths with spaces.")
            request = await asyncio.to_thread(
                prepare_index_request, self.session.config_path, paths[0] if paths else "",
            )
            job = await asyncio.to_thread(start_index_job, request, owner=self.session.session_id)
            message = f"Code index job {job['job_id']}. Use /jobs read {job['job_id']} for output."
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("jobs", help="List jobs or use /jobs read ID [stdout|stderr] [OFFSET], /jobs stop ID or /jobs detach ID")
    async def _cmd_jobs(self, args: str) -> bool:
        from wairu.host.job_access import LocalJobAccess, run_job_command
        from wairu.sessions.journal import default_journal
        from wairu.sessions.process_jobs import ProcessJobs

        jobs = ProcessJobs(default_journal(), Path.cwd(), self.session.session_id)
        try:
            message = await run_job_command(LocalJobAccess(jobs), args.split())
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("swarm", help="Use /swarm TASK for one turn. Control local review workers: /swarm on [--preset NAME] [--fork] [--peer-messages] [--peer-group ID] [--accept-retries] [--accept-wakes] [--budget ID] [--guarded-stream] [--nested-reviewers N] [--nested-depth D] [--route INSTANCE/MODEL|pool:NAME] [--role ROLE]|off|presets [NAME]|roles [ID]|status|timeline BATCH [--member N] [--capture FILE ...]|lineage WORKER [--capture FILE ...]|tree BATCH|stop MEMBER|steer MEMBER TEXT|broadcast TEXT|address WORKER|steer-worker WORKER TARGET GENERATION TEXT|wake-worker WORKER TARGET GENERATION TEXT|revoke-peers GENERATION|revoke-peer-group ID|revoke-peer-wake GROUP GRANT|accept REQUEST|activate REQUEST or /swarm resume BATCH_ID [--member N] [--generation G] [--retry-unknown]\nRecover a paused recorded parent: /swarm recover BATCH_ID --generation G [--member N] [--retry-unknown] [--restart]")
    async def _cmd_swarm(self, args: str) -> bool:
        swarm = getattr(self.session, "_swarm", None)
        choice = args.strip().lower()
        if choice.split()[:1] in (["timeline"], ["lineage"], ["tree"]):
            from wairu.sessions.swarm_lineage import (
                format_swarm_lineage,
                inspect_swarm_lineage_command,
            )
            from wairu.sessions.swarm_timeline import (
                format_swarm_timeline,
                inspect_swarm_timeline_command,
            )
            from wairu.sessions.swarm_tree import format_swarm_tree, inspect_swarm_tree_command

            try:
                action = choice.split()[0]
                inspect, render = {
                    "lineage": (inspect_swarm_lineage_command, format_swarm_lineage),
                    "timeline": (inspect_swarm_timeline_command, format_swarm_timeline),
                    "tree": (inspect_swarm_tree_command, format_swarm_tree),
                }[action]
                report = await asyncio.to_thread(inspect, args.strip()[len(action):])
                console.print(render(report), markup=False, highlight=False)
            except (ValueError, OSError) as exc:
                console.print(str(exc), markup=False)
        elif swarm is None:
            console.print("Swarm unavailable. Initialize the lite session and its plugins.")
        elif choice in ("", "status"):
            try:
                console.print(await swarm.status_text(), markup=False, highlight=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(f"Could not inspect swarm: {exc}", markup=False)
        elif choice.split()[:1] == ["board"]:
            tokens = args.split()
            try:
                if len(tokens) != 2:
                    raise ValueError("Usage: /swarm board ID")
                console.print(await swarm.board_status_text(tokens[1]), markup=False, highlight=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["roles"]:
            tokens = args.split()
            try:
                if len(tokens) > 2:
                    raise ValueError("Usage: /swarm roles [QUALIFIED_ID]")
                info = await asyncio.to_thread(swarm.inspect_roles, tokens[1] if len(tokens) == 2 else None)
                console.print(json.dumps(info, ensure_ascii=False, indent=2), markup=False, highlight=False)
            except (ValueError, OSError) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["presets"]:
            from wairu.sessions.swarm_presets import swarm_preset_rows

            tokens = args.split()
            try:
                if len(tokens) > 2:
                    raise ValueError("Usage: /swarm presets [NAME]")
                info = await asyncio.to_thread(swarm_preset_rows, self.session._wairu_config_section("swarm"),
                                               swarm.runtime, tokens[1] if len(tokens) == 2 else None)
                console.print(json.dumps(info, ensure_ascii=False, indent=2), markup=False, highlight=False)
            except (ValueError, OSError) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] in (["address"], ["steer-worker"], ["wake-worker"]):
            from wairu.sessions.swarm_addresses import worker_message_args

            operation, *values = args.split(maxsplit=1)
            payload = values[0] if values else ""
            try:
                if operation == "address":
                    if len(payload.split()) != 1:
                        raise ValueError("Usage: /swarm address WORKER")
                    receipt = await swarm.worker_address(payload.strip())
                elif operation == "wake-worker":
                    receipt = await swarm.request_worker_wake(*worker_message_args(payload))
                else:
                    receipt = await swarm.steer_worker(*worker_message_args(payload))
                console.print(json.dumps(receipt, ensure_ascii=False), markup=False, highlight=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["broadcast"]:
            from wairu.sessions.swarm_broadcast import format_broadcast

            try:
                parts = args.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError("Usage: /swarm broadcast TEXT")
                receipt = await swarm.broadcast_active_members(parts[1])
                console.print(format_broadcast(receipt), markup=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["steer"]:
            parts = args.split(maxsplit=2)
            try:
                if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdecimal():
                    raise ValueError("Usage: /swarm steer MEMBER TEXT")
                receipt = await swarm.steer_active_member(int(parts[1]), parts[2])
                console.print(f"Queued message {receipt['sequence']} for member {receipt['member']} in generation {receipt['generation']}.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["revoke-peer-wake"]:
            tokens = args.split()
            try:
                if len(tokens) != 3:
                    raise ValueError("Usage: /swarm revoke-peer-wake GROUP GRANT")
                receipt = await swarm.revoke_worker_wake(tokens[1], tokens[2])
                console.print(f"Wake grant {receipt['id']} revoked.", markup=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["revoke-peer-group"]:
            tokens = args.split()
            try:
                if len(tokens) != 2:
                    raise ValueError("Usage: /swarm revoke-peer-group ID")
                receipt = await swarm.revoke_worker_group(tokens[1])
                console.print(f"Peer group {receipt['group_id']} revoked.", markup=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["revoke-peers"]:
            tokens = args.split()
            try:
                if len(tokens) != 2 or not tokens[1].isascii() or not tokens[1].isdecimal():
                    raise ValueError("Usage: /swarm revoke-peers GENERATION")
                receipt = await swarm.revoke_active_peers(int(tokens[1]))
                console.print(f"Peer messaging revoked for generation {receipt['generation']}.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["stop"]:
            tokens = args.split()
            try:
                if len(tokens) != 2 or not tokens[1].isascii() or not tokens[1].isdecimal():
                    raise ValueError("Usage: /swarm stop MEMBER")
                receipt = await swarm.stop_active_member(int(tokens[1]))
                console.print(f"Stop requested for member {receipt['member']} in generation {receipt['generation']}.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] in (["accept"], ["activate"]):
            tokens = args.split()
            operation = tokens[0].lower()
            if len(tokens) != 2:
                console.print(f"Usage: /swarm {operation} REQUEST", markup=False)
            elif self.session.active_engine != "lite":
                console.print("Local review workers require /engine lite.")
            else:
                try:
                    handler = swarm.accept_wake if operation == "activate" else self.session.accept_swarm_retry
                    result = await handler(tokens[1])
                    console.print(json.dumps(result, ensure_ascii=True), markup=False, highlight=False)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    console.print(str(exc), markup=False)
        elif choice.split()[:1] in (["resume"], ["recover"]):
            tokens = args.split()
            recovering = tokens[0].lower() == "recover"
            if len(tokens) < 2:
                generation = "--generation G" if recovering else "[--generation G]"
                console.print(f"Usage: /swarm {tokens[0]} BATCH_ID {generation} [--member N] [--retry-unknown] [--restart]", markup=False)
            elif self.session.active_engine != "lite":
                console.print("Local review workers require /engine lite.")
            else:
                try:
                    options = _swarm_retry_options(tokens[2:])
                    if recovering:
                        if "generation" not in options:
                            raise ValueError("/swarm recover requires the inspected --generation G")
                        await self.session.recover_recorded_swarm(tokens[1], **options)
                    else:
                        result = await swarm.resume(tokens[1], **options)
                        console.print(json.dumps(result, ensure_ascii=True), markup=False, highlight=False)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["on"] and self.session.active_engine != "lite":
            console.print("Local review workers require /engine lite.")
        else:
            if choice.split()[:1] == ["on"]:
                tokens = args.split()[1:]
                budget_id, allow_fork, allow_peers, accept_retries = None, False, False, False
                accept_wakes = guarded_streams = False
                peer_group = board = None
                preset_selector = None
                nested_reviewers = nested_depth = None
                routes, roles, worktrees = [], [], []
                try:
                    while tokens:
                        option = tokens.pop(0)
                        if option == "--fork" and not allow_fork:
                            allow_fork = True
                        elif option == "--peer-messages" and not allow_peers:
                            allow_peers = True
                        elif option == "--peer-group" and peer_group is None and tokens and not tokens[0].startswith("-"):
                            peer_group = tokens.pop(0)
                        elif option == "--board" and board is None and tokens and not tokens[0].startswith("-"):
                            board = tokens.pop(0)
                        elif option == "--accept-retries" and not accept_retries:
                            accept_retries = True
                        elif option == "--accept-wakes" and not accept_wakes:
                            accept_wakes = True
                        elif option == "--budget" and budget_id is None and tokens and not tokens[0].startswith("-"):
                            budget_id = tokens.pop(0)
                        elif option == "--guarded-stream" and not guarded_streams:
                            guarded_streams = True
                        elif option == "--preset" and preset_selector is None and tokens and not tokens[0].startswith("-"):
                            preset_selector = tokens.pop(0)
                        elif option == "--nested-reviewers" and nested_reviewers is None and tokens:
                            nested_reviewers = int(tokens.pop(0))
                        elif option == "--nested-depth" and nested_depth is None and tokens:
                            nested_depth = int(tokens.pop(0))
                        elif option == "--route" and tokens and not tokens[0].startswith("-"):
                            routes.append(tokens.pop(0))
                        elif option == "--role" and tokens and not tokens[0].startswith("-"):
                            roles.append(tokens.pop(0))
                        elif option == "--worktree" and tokens and not tokens[0].startswith("-"):
                            worktrees.append(tokens.pop(0))
                        else:
                            raise ValueError("Usage: /swarm on [--preset NAME] [--fork] [--peer-messages] [--peer-group ID] [--board ID] [--accept-retries] [--accept-wakes] [--budget ID] [--guarded-stream] [--nested-reviewers N] [--nested-depth D] [--route INSTANCE/MODEL|pool:NAME] [--role ROLE] [--worktree ASSIGNMENT]")
                    preset = None
                    if preset_selector is not None:
                        from wairu.sessions.swarm_presets import resolve_swarm_preset

                        if routes or roles:
                            raise ValueError("Choose a swarm preset or explicit route and role grants")
                        preset = await asyncio.to_thread(resolve_swarm_preset, self.session._wairu_config_section("swarm"),
                                                         swarm.runtime, preset_selector)
                        guarded_streams = guarded_streams or budget_id is not None
                    from wairu.sessions.swarm_task_proposals import PROTOCOL as PROPOSAL_PROTOCOL
                    from wairu.sessions.swarm_tasks import PROTOCOL as BOARD_PROTOCOL

                    secondary = getattr(self.session, "worker_route", None)
                    if preset or (routes and secondary not in routes):
                        secondary = None
                    await asyncio.to_thread(
                        swarm.set_enabled, True, allow_fork=allow_fork, budget_id=budget_id,
                        **({"worker_default": secondary} if secondary else {}),
                        **({"routes": routes} if routes else {}),
                        **({"roles": roles} if roles else {}),
                        **({"worktree_grants": worktrees} if worktrees else {}),
                        **({"allow_peers": True} if allow_peers else {}),
                        **({"peer_group": peer_group} if peer_group else {}),
                        **({"task_board": {"id": board, "version": BOARD_PROTOCOL}} if board else {}),
                        **({"task_proposals": PROPOSAL_PROTOCOL} if board and swarm.dispatcher.supports_board_proposals() else {}),
                        **({"accept_attached_retries": True} if accept_retries else {}),
                        **({"accept_worker_wakes": True} if accept_wakes else {}),
                        **({"guarded_streams": True} if guarded_streams else {}),
                        **({"nested_reviewers": nested_reviewers} if nested_reviewers is not None else {}),
                        **({"nested_depth": nested_depth} if nested_depth is not None else {}),
                        **({"worker_preset": preset} if preset else {}),
                    )
                except (ValueError, OSError, sqlite3.Error) as exc:
                    console.print(str(exc), markup=False)
                    return True
            elif choice == "off":
                swarm.set_enabled(False)
            else:
                action, *text = args.strip().split(maxsplit=1)
                if action.lower() in {"off", "status", "help"} or action.startswith("-") or (action.lower() == "task" and not text):
                    console.print("Usage: /swarm TASK | task TASK | on [OPTIONS] | off | status", markup=False)
                else:
                    await self.session._chat(text[0] if action.lower() == "task" else args.strip(), swarm_task=True)
                return True
            if swarm.enabled and swarm.budget_id:
                console.print(f"Worker spending is charged to budget {swarm.budget_id}.", markup=False)
            if swarm.enabled and getattr(swarm, "guarded_streams", False) is True:
                console.print("Guarded native streaming is enabled for new worker batches.", markup=False)
            if swarm.enabled and getattr(swarm, "allow_peers", False) is True:
                console.print("Running reviewers may exchange peer observations within each new batch.")
            group = getattr(swarm, "peer_group", None)
            if swarm.enabled and isinstance(group, str):
                console.print(f"New batches can join peer group {group}.", markup=False)
                swarm.start_peer_wakes()
            if swarm.enabled and swarm.allow_fork:
                console.print("Parent-history forks are enabled for this session.")
            if swarm.enabled and getattr(swarm, "accept_attached_retries", False) is True:
                console.print("Idle AVUI can accept selected retry requests for this parent.")
            if swarm.enabled and getattr(swarm, "accept_worker_wakes", False) is True:
                console.print("Idle AVUI can activate queued wakes for this parent.")
            if swarm.enabled and (preset := getattr(swarm, "worker_preset", None)):
                console.print(f"Worker preset {preset['name']} (default {preset['default']}).", markup=False)
            console.print(f"Local swarm {'on' if swarm.enabled else 'off'}.")
        return True

    @command("config", options=("reload",), help="Apply MCP profile edits with /config reload")
    async def _cmd_config(self, args: str) -> bool:
        from rich.text import Text

        if args.strip() != "reload":
            console.print("Usage: /config reload")
            return True
        try:
            console.print(Text(await self.session.reload_configuration()))
        except ValueError as exc:
            console.print(Text(str(exc)))
        return True

    @command("mcp", help="Show live MCP server status")
    async def _cmd_mcp(self, args: str) -> bool:
        from rich.markup import escape

        if args.strip():
            console.print("Usage: /mcp")
            return True
        sources = getattr(self.session, "_mcp_sources", ())
        if not sources:
            console.print("No enabled MCP servers.")
            return True
        table = Table(title="MCP servers", box=None)
        for title in ("Server", "Transport", "State", "Tools", "Detail"):
            table.add_column(title)
        for source in sources:
            health = source.health()
            detail = (health["reason"] or "").replace("_", " ")
            if health["retry_in_seconds"] > 0:
                detail += f" · retry in {health['retry_in_seconds']:.1f}s"
            table.add_row(escape(health["server"]), health["transport"], health["state"], str(health["tools"]), detail)
        console.print(table)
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
            "Restores a reviewed patch or the most recent single-file snapshot."
        ),
    )
    async def _cmd_undo(self, args: str) -> bool:
        """Revert the most recent mutating file-tool execution (F3)."""
        undo = getattr(self.session, "_undo_manager", None)
        if undo is None:
            console.print("[yellow]Undo not available — tool calling is not initialized[/yellow]")
            return True
        dispatcher = getattr(self.session, "_tool_dispatcher", None)
        result = await dispatcher.undo_last() if dispatcher else await asyncio.to_thread(undo.undo_last)
        message = ("✓ " if result.ok else "") + result.message
        console.print(Text(_escape_terminal_controls(message), style="green" if result.ok else "yellow"))
        if result.diff:
            console.print(Text(_escape_terminal_controls(result.diff)))
        return True

    @command("notices", help="Open recent activity notifications in AVUI")
    async def _cmd_notices(self, args: str) -> bool:
        console.print("Notification history is available in the AVUI terminal.")
        return True

    @command(
        "usage",
        options=("session", "run", "last"),
        help=(
            "Show token, caching, context and cost coverage\n"
            "/usage [session|run|last]    Saved conversation, process, or latest turn"
        ),
    )
    async def _cmd_usage(self, args: str) -> bool:
        from wairu.repl.usage_stats import usage_rows

        await self._show_statistics("Usage", usage_rows, args)
        return True

    async def _show_statistics(self, title, read_rows, args) -> None:
        try:
            rows = await read_rows(self.session, args)
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
            return
        table = Table(title=title, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value")
        for label, value in rows:
            table.add_row(Text(label), Text(value))
        console.print(table)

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
            "/memory explain [query]  Inspect the latest recall or preview a query\n"
            "/memory recent          Show the most recent memories\n"
            "/memory forget <id>     Exclude a memory and show cleanup evidence"
        ),
    )
    async def _cmd_memory(self, args: str) -> bool:
        """Search, explain, list or forget long-term memories.

        Requires ``[wairu.memory] long_term = true`` (and semantiscan); when
        disabled, prints how to enable instead of failing.
        """
        parts = args.strip().split(maxsplit=1)
        action = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        if action not in ("search", "explain", "recent", "forget"):
            console.print(
                "[dim]Usage: /memory search <query> | /memory explain [query] | /memory recent | /memory forget <id>[/dim]"
            )
            return True
        if action == "explain" and not rest:
            observation = getattr(self.session, "_last_memory_recall", None)
            if isinstance(observation, dict):
                self._render_memory_recall(observation)
            else:
                console.print("[dim]No automatic memory recall available for this session.[/dim]")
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
            if action == "explain":
                preview = await memory.recall_with_explanation(rest, top_k=memory.recall_top_k, preview=True)
                self._render_memory_recall(preview.observation)
            elif action == "search":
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
                receipt = await memory.forget_with_receipt(rest)
                self._render_memory_forget(rest, receipt)
        except Exception as e:
            console.print(f"[red]Memory operation failed: {e}[/red]")
        return True

    @command(
        "skills",
        help=(
            "/skills               List available skills and recipes\n"
            "/skills show <name>   Show a skill, knowledge document, or rune contract\n"
            "/skills use <name> <request>   Apply a skill to this turn\n"
            "/skills run <ritual>  Run a recipe (per-step, with confirmation)"
        ),
    )
    async def _cmd_skills(self, args: str) -> bool:
        """Discover skills and Grimoire knowledge, or select a skill or recipe."""
        parts = args.strip().split(maxsplit=1)
        action = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        local = ()
        if action in ("", "show", "use"):
            from wairu.agent_skills import AgentSkills, GrimoireSkill

            runtime = getattr(self.session, "_grimoire_runtime", None)
            catalog = await asyncio.to_thread(
                AgentSkills.discover, Path.cwd(), skilldocs=runtime.skilldocs if runtime else None,
            )
            local = catalog.visible(model=False)
            if not action and local:
                table = Table(title="Skills", box=None)
                table.add_column("Skill")
                table.add_column("Description")
                for entry in local:
                    table.add_row(Text(entry.id), Text(entry.description))
                console.print(table)
            if action in ("show", "use"):
                targets = rest.split(maxsplit=1)
                name = targets[0] if targets else ""
                selection = catalog.select(name, model=False)
                if action == "use" and (not selection or len(targets) < 2):
                    console.print("[dim]Usage: /skills use <skill> <request>[/dim]")
                    return True
                if selection:
                    entry, section = selection
                    if action == "show" and isinstance(entry, GrimoireSkill) and not section:
                        summary = entry.summary()
                        if summary["sections"]:
                            table = Table(title=f"Sections of {entry.id}", box=None)
                            table.add_column("Section")
                            table.add_column("Heading")
                            for row in summary["sections"]:
                                table.add_row(Text(f"{entry.id}#{row['id']}"), Text(row["heading"]))
                            console.print(table)
                    try:
                        selected = await asyncio.to_thread(catalog.read, entry, section=section)
                    except ValueError as exc:
                        console.print(Text(str(exc)))
                        return True
                    if action == "show":
                        console.print(Panel(Text(selected["instructions"]), title=Text(name)))
                    else:
                        await self.session._chat(targets[1], selected_skill=selected)
                    return True

        source = self._grimoire_skill_source()
        if source is None:
            if local and not action:
                return True
            console.print(
                "[yellow]Grimoire skills are disabled.[/yellow] Enable them with "
                "[cyan]enabled = true[/cyan] under "
                "[cyan]\\[wairu.grimoire.skills][/cyan] (needs "
                "[cyan]\\[wairu.grimoire][/cyan] enabled + a repo_path)."
            )
            return True

        # Trigger the source's lazy repo load off the event loop.
        try:
            await asyncio.to_thread(source.get_tool_definitions)
        except Exception as e:
            console.print(f"[red]Failed to load grimoire skills: {e}[/red]")
            return True

        if not action:
            return self._skills_list(source)
        if action == "show":
            return self._skills_show(source, rest)
        if action == "run":
            return await self._skills_run(source, rest)
        console.print(
            "[dim]Usage: /skills | /skills show <name> | /skills use <name> <request> | /skills run <ritual>[/dim]"
        )
        return True

    def _grimoire_skill_source(self) -> Any:
        """The session's grimoire rune source, or ``None`` when unavailable."""
        sources = getattr(self.session, "_grimoire_sources", None) or []
        for source in sources:
            if getattr(source, "name", "") == "grimoire-skills":
                return source
        return None

    def _skills_list(self, source: Any) -> bool:
        """Render the runes + rituals catalog for ``/skills`` with no args."""
        runes = source.list_runes()
        rituals = source.list_rituals()
        if not runes and not rituals:
            console.print(
                "[dim]No skills or recipes found in the grimoire repo "
                f"(state: {getattr(source, 'state', 'unknown')})[/dim]"
            )
            return True

        risk_styles = {"medium": "yellow", "high": "red"}
        if runes:
            table = Table(title=f"Skills — runes ({len(runes)})", box=None)
            table.add_column("Skill", style="cyan")
            table.add_column("Name")
            table.add_column("Cmds", justify="right")
            table.add_column("Risk")
            table.add_column("Description")
            from wairu.plugins.grimoire_runes import rune_risk_floor

            for rune in runes:
                risk = rune_risk_floor(getattr(rune, "risk_level", None))
                style = risk_styles.get(risk, "white")
                description = " ".join(str(getattr(rune, "description", "") or "").split())
                if len(description) > 50:
                    description = description[:47] + "..."
                table.add_row(
                    str(rune.id),
                    str(rune.name),
                    str(len(getattr(rune, "commands", []))),
                    f"[{style}]{risk}[/{style}]",
                    description,
                )
            console.print()
            console.print(table)

        if rituals:
            table = Table(title=f"Recipes — rituals ({len(rituals)})", box=None)
            table.add_column("Recipe", style="cyan")
            table.add_column("Name")
            table.add_column("Steps", justify="right")
            table.add_column("Description")
            for ritual in rituals:
                description = " ".join(str(getattr(ritual, "description", "") or "").split())
                if len(description) > 50:
                    description = description[:47] + "..."
                table.add_row(
                    str(ritual.id),
                    str(ritual.name),
                    str(len(getattr(ritual, "steps", []))),
                    description,
                )
            console.print()
            console.print(table)

        console.print(
            "[dim]Contract-only: skills describe capabilities — act via your "
            "tools. /skills show <rune> · /skills run <ritual>[/dim]\n"
        )
        return True

    def _skills_show(self, source: Any, rune_id: str) -> bool:
        """Render one rune's command contracts for ``/skills show``."""
        if not rune_id:
            console.print("[dim]Usage: /skills show <rune>[/dim]")
            return True
        rune = source.get_rune(rune_id)
        if rune is None:
            available = ", ".join(str(r.id) for r in source.list_runes()) or "(none)"
            console.print(f"[red]Unknown skill '{rune_id}'[/red]")
            console.print(f"[dim]Available: {available}[/dim]")
            return True

        from wairu.plugins.grimoire_runes import rune_command_to_definition

        async def _noop(**_kwargs: Any) -> Any:  # handler placeholder (never run)
            return None

        header = [f"[bold]{rune.name}[/bold] [dim]({rune.id})[/dim]"]
        if getattr(rune, "description", None):
            header.append(str(rune.description))
        perms = [str(getattr(p, "value", p)) for p in (getattr(rune, "permissions", None) or [])]
        if perms:
            header.append(f"[dim]permissions: {', '.join(perms)}[/dim]")
        console.print(Panel("\n".join(header), border_style="blue"))

        commands = list(getattr(rune, "commands", []))
        if not commands:
            console.print("[dim]This skill declares no commands[/dim]")
            return True

        table = Table(title=f"Commands ({len(commands)})", box=None)
        table.add_column("Tool", style="cyan")
        table.add_column("Risk")
        table.add_column("Approval")
        table.add_column("Params")
        table.add_column("Summary")
        risk_styles = {"medium": "yellow", "high": "red"}
        for command_spec in commands:
            definition = rune_command_to_definition(rune, command_spec, _noop)
            style = risk_styles.get(definition.risk_level, "white")
            params = ", ".join(
                (definition.parameters.get("properties") or {}).keys()
            ) or "(none)"
            summary = " ".join(str(getattr(command_spec, "summary", "") or "").split())
            if len(summary) > 44:
                summary = summary[:41] + "..."
            approval = (
                "[yellow]⚠ ask[/yellow]"
                if definition.requires_approval
                else "[green]auto[/green]"
            )
            table.add_row(
                str(definition.name),
                f"[{style}]{definition.risk_level}[/{style}]",
                approval,
                params,
                summary,
            )
        console.print()
        console.print(table)
        console.print(
            "[dim]Contract-only: these are capability descriptions, not "
            "executable tools.[/dim]\n"
        )
        return True

    async def _skills_run(self, source: Any, ritual_id: str) -> bool:
        """Run a ritual recipe step-by-step for ``/skills run`` (F8).

        Rituals *conjure* spells (they produce prompt text) — no ritual step
        maps to a tool execution, so there is nothing here to approval-gate at
        the tool level.  A single confirmation gates the whole run; each step's
        conjured output is then displayed.
        """
        if not ritual_id:
            console.print("[dim]Usage: /skills run <ritual>[/dim]")
            return True
        ritual = source.get_ritual(ritual_id)
        if ritual is None:
            available = ", ".join(str(r.id) for r in source.list_rituals()) or "(none)"
            console.print(f"[red]Unknown recipe '{ritual_id}'[/red]")
            console.print(f"[dim]Available: {available}[/dim]")
            return True
        evaluator = source.ritual_evaluator()
        if evaluator is None:
            console.print("[red]Ritual evaluator unavailable[/red]")
            return True

        try:
            plan = await asyncio.to_thread(evaluator.dry_run, ritual)
        except Exception as e:
            console.print(f"[red]Failed to inspect recipe: {e}[/red]")
            return True

        table = Table(title=f"Recipe plan — {ritual.name} ({len(plan.steps)} steps)", box=None)
        table.add_column("#", style="cyan", justify="right")
        table.add_column("Step")
        table.add_column("Spell")
        table.add_column("When", style="dim")
        table.add_column("Capture", style="dim")
        for i, step in enumerate(plan.steps, 1):
            spell = step.spell_id or "[dim](none)[/dim]"
            if step.spell_id and not step.spell_found:
                spell = f"[red]{step.spell_id} (missing)[/red]"
            table.add_row(
                str(i),
                str(step.step_id),
                spell,
                str(step.condition or ""),
                str(step.output_capture or ""),
            )
        console.print()
        console.print(table)

        if not plan.ok:
            console.print(
                f"[red]Cannot run: missing spell(s) {', '.join(plan.missing_spells)}[/red]\n"
            )
            return True

        if not await self._confirm(f"Run recipe '{ritual.id}' ({len(plan.steps)} steps)?"):
            console.print("[dim]Recipe run cancelled[/dim]\n")
            return True

        defaults: dict[str, Any] = {}
        repo = getattr(source, "repo", None)
        if repo is not None:
            try:
                defaults = dict(repo.default_vars())
            except Exception:
                defaults = {}
        try:
            results = await asyncio.to_thread(evaluator.evaluate, ritual, {}, defaults)
        except Exception as e:
            console.print(f"[red]Recipe run failed: {e}[/red]\n")
            return True

        console.print()
        for step in results:
            if step.skipped:
                console.print(
                    f"[dim]• {step.step_id}: skipped ({step.skip_reason})[/dim]"
                )
                continue
            if step.conjured is None:
                console.print(f"[dim]• {step.step_id}: no spell (no-op)[/dim]")
                continue
            console.print(f"[green]• {step.step_id}[/green] → spell [cyan]{step.spell_id}[/cyan]")
            try:
                text = step.conjured.to_text()
            except Exception:
                text = ""
            preview = "\n".join(text.splitlines()[:8])
            if preview.strip():
                console.print(Panel(preview, border_style="dim", expand=False))
        console.print(
            "[dim]Recipe conjured prompt text only (no tools ran).[/dim]\n"
        )
        return True

    async def _confirm(self, question: str) -> bool:
        """Ask a yes/no question via the session prompt; ``False`` when unavailable."""
        prompt_session = getattr(self.session, "_prompt_session", None)
        if prompt_session is None or not hasattr(prompt_session, "prompt_async"):
            console.print("[yellow]Cannot confirm interactively — aborting[/yellow]")
            return False
        try:
            answer = await prompt_session.prompt_async(f"{question} [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return str(answer).strip().lower() in ("y", "yes")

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
    def _render_memory_recall(observation: dict) -> None:
        preview = observation["mode"] == "preview"
        title = "Memory recall preview" if preview else "Latest automatic memory recall"
        console.print(Text(title, style="bold"))
        strategy = observation["strategy"].replace("_", " ")
        details = f"Namespace {observation['namespace']} · {strategy} · limit {observation['limit']}"
        if observation["eligible_candidates"] is not None:
            details += f" · {observation['eligible_candidates']} eligible"
        if observation["retrieval_time_ms"] is not None:
            details += f" · {observation['retrieval_time_ms']} ms"
        console.print(Text(details, style="dim"))
        if placement := observation["placement"]:
            field = "system prompt" if placement["slot"] == "system_prompt" else "user prompt"
            console.print(Text(f"Prepared in the {field}.", style="dim"))
        if observation["strategy"] in ("metastore_lexical", "metastore_lexical_fallback"):
            console.print(Text("Relevance comes from word matches in stored memory text and summaries.", style="dim"))
        elif strategy.startswith("metastore"):
            console.print(Text("The relevance term uses the metadata-search baseline.", style="dim"))
        if not observation["items"]:
            console.print("[dim]No memories matched.[/dim]")
            return
        table = Table(box=None)
        table.add_column("Rank", justify="right")
        table.add_column("Memory")
        table.add_column("Score", justify="right")
        table.add_column("Weighted contributions")
        table.add_column("Selection")
        for item in observation["items"]:
            identity = [item["id"] or "unknown"]
            identity.extend(value for value in (item["tier"], item["source"]) if value)
            if item["source_session"]:
                identity.append(f"session {item['source_session']}")
            if item["expires_at"]:
                identity.append(f"expires {item['expires_at']}")
            scores = ", ".join(f"{key} {value:.4f}" for key, value in item["contributions"].items())
            status = "Previewed" if preview else "Selected"
            table.add_row(
                str(item["rank"]), Text("\n".join(identity)),
                f"{item['score']:.4f}" if item["score"] is not None else "Unavailable",
                scores or "Unavailable", status if item["excerpt_sha256"] else "Empty excerpt",
            )
        console.print(table)

    @staticmethod
    def _render_memory_forget(entity_id: str, receipt: dict[str, Any]) -> None:
        status = receipt["status"]
        if status == "not_found":
            console.print(Text(f"No memory found with id '{entity_id}' in this namespace.", style="yellow"))
            return
        if status == "legacy":
            console.print(Text(f"Memory {entity_id} marked for exclusion. Cleanup verification unavailable.", style="yellow"))
            return

        title, style = {
            "forgotten": ("Memory excluded from future recall", "green"),
            "partial": ("Memory excluded from future recall. Cleanup incomplete.", "yellow"),
            "unconfirmed": ("Memory recall exclusion could not be verified.", "yellow"),
        }[status]
        console.print(Text(title, style=style))
        table = Table(box=None)
        table.add_column("Memory ID")
        table.add_column("Relation")
        table.add_column("MetaStore recall")
        table.add_column("Vector index")
        vectors = {
            "removed": "Removal verified",
            "absent": "Absence verified",
            "unconfigured": "Unconfigured",
            "pending": "Still present",
            "unverified": "Unverified",
            "invalid_link": "Invalid vector link",
        }
        for record in receipt["records"]:
            table.add_row(
                Text(record["entity_id"]), record["relation"].capitalize(),
                record["metastore"].capitalize(), vectors[record["vector"]],
            )
        console.print(table)
        if receipt["lineage"] == "partial":
            console.print(Text("Derived-memory cleanup could not finish.", style="yellow"))
        console.print(Text("MetaStore audit records and session history are retained.", style="dim"))
        if run_id := receipt.get("run_id"):
            console.print(Text(f"Receipt {run_id}", style="dim"))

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
