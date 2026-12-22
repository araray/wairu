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
import os
import re
import shlex
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from wairu.repl.appearance import (
    NEXT_HELP,
    NEXT_OPTIONS,
    NEXT_THEMES,
    THEME_HELP,
    THEME_NAMES,
    THEME_OPTIONS,
    avui_launch_command,
    parse_theme_command,
    profile_theme,
    save_theme,
)
from wairu.repl.mcp_commands import MCP_HELP, MCP_OPTIONS
from wairu.repl.schedule_commands import SCHEDULE_HELP, SCHEDULE_OPTIONS
from wairu.repl.skill_actions import (
    SKILL_PACK_ACTIONS,
    RecipeError,
    grimoire_skill_source,
    prepare_recipe,
    select_skill,
    show_published_skill,
    skill_catalog,
    skill_pack_command,
    skill_text,
)
from wairu.repl.worktree_commands import WORKTREE_HELP, WORKTREE_OPTIONS

if TYPE_CHECKING:
    from wairu.repl.session import REPLSession

logger = logging.getLogger(__name__)
console = Console()
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _escape_terminal_controls(text: str) -> str:
    return _CONTROL.sub(lambda match: repr(match[0])[1:-1], text)


async def _run_git_operation(operation, *args):
    from threading import Event

    stop = Event()
    task = asyncio.create_task(asyncio.to_thread(operation, *args, stop=stop))
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
    return task.result()


def parse_compaction(args: str) -> argparse.Namespace:
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT
    from wairu.sessions.handoff_summary import validate_summary_focus

    parser = argparse.ArgumentParser(prog="/compact", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--keep-recent", type=int, default=DEFAULT_KEEP_RECENT)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--commit")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--focus")
    parser.add_argument("--offload-images", action="store_true")
    try:
        tokens = [f"--focus={args}"] if args.strip() and not args.lstrip().startswith("-") else shlex.split(args)
        flags, unknown = parser.parse_known_args(tokens)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if unknown or flags.keep_recent < 1:
        raise ValueError("Use /help compact for options. --keep-recent needs a positive message count.")
    if flags.commit is not None and (
        flags.preview or flags.summarize or flags.focus is not None or not re.fullmatch("[0-9a-f]{64}", flags.commit)
    ):
        raise ValueError("Use /compact --commit PROPOSAL and the same --keep-recent and media options.")
    validate_summary_focus(flags.focus)
    return flags


def format_compaction(review, flags) -> str:
    amount = review["estimate"]
    applied = "sequence" in review
    summary = review.get("summary")
    summary_state = ""
    if summary:
        label = "Local extract" if summary.get("projection") == "literal" else "Summary draft"
        summary_state = f"\n{label} · {summary['outcome'].replace('_', ' ')}"
    if not applied and not review.get("proposal"):
        return (
            f"Lite history · Handoff declined · local token estimate {amount['source_tokens']:,} → {amount['handoff_tokens']:,}."
            f"{summary_state}"
        )
    action = "Compacted" if applied else "Proposed handoff for"
    text = (
        f"Lite history · {action} {len(review['source_ids'])} older messages. "
        f"{review['retained_messages']} recent messages kept. "
        f"Local estimate for covered context {amount['source_tokens']:,} → {amount['handoff_tokens']:,} tokens."
    )
    if not applied:
        command = f"/compact --commit {review['proposal']} --keep-recent {flags.keep_recent}"
        if flags.offload_images:
            command += " --offload-images"
        text += f"{summary_state}\n{_escape_terminal_controls(review['text'])}\n{command}"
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

    Preserves registration order internally. Lookups are case-insensitive.
    """

    _specs: list[CommandSpec] = field(default_factory=list)
    _lookup: dict[str, CommandSpec] = field(default_factory=dict)
    _argument_options: Callable[[str, str], list[tuple[str, str]]] | None = None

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

    @staticmethod
    def _completion_summary(name, spec):
        summary = spec.help.split("\n", 1)[0]
        return summary if name == spec.name else f"Alias for /{spec.name} · {summary}"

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
            if spec.name == "help":
                if suffix.startswith("--") and "--browse" in spec.options and "--browse".startswith(suffix):
                    return [(f"{lead}/{token} --browse", "Browse commands in NEXT")]
                slash = "/" if suffix.startswith("/") else ""
                return [(f"{lead}/{token} {slash}{name}", self._completion_summary(name, self._lookup[name]))
                        for name in sorted(self._lookup) if name.startswith(suffix[len(slash):].lower())]
            choices = {name: "" for name in spec.options if name.startswith(suffix.lower())}
            if spec.source == "builtin" and self._argument_options is not None:
                for name, hint in self._argument_options(spec.name, suffix):
                    choices.setdefault(name, hint)
            return [(f"{lead}/{token} {name}", hint) for name, hint in choices.items()]
        rows = []
        for name, spec in self._lookup.items():
            if name.startswith(token.lower()) and (token or name == spec.name):
                rows.append((f"{lead}/{name}", self._completion_summary(name, spec)))
        return sorted(rows, key=lambda row: (row[0].strip() != prefix.lower(), row[0]))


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
        self.registry = CommandRegistry(_argument_options=self._argument_options)
        # Most recent /resume listing — indexes given to ``/resume <n>``
        # resolve against it.
        self._resume_listing: Optional[list[Any]] = None
        self._register_builtin_commands()

    def _argument_options(self, command: str, suffix: str) -> list[tuple[str, str]]:
        try:
            if command == "mcp":
                action, space, prefix = suffix.partition(" ")
                action = action.casefold()
                if not space:
                    return []
                if action == "reconnect":
                    names = [source.server.name for source in getattr(self.session, "_mcp_sources", ())]
                    hint = "Reconnect an enabled server"
                elif action in {"enable", "disable"}:
                    names = [config.name for config in (getattr(self.session, "_mcp_server_configs", None) or ())
                             if config.enabled == (action == "disable")]
                    hint = f"{action.capitalize()} a configured server"
                else:
                    return []
                return [(f"{action} {shlex.quote(name)}", hint) for name in sorted(names) if name.startswith(prefix)]
            if command in {"swarm", "council"}:
                from wairu.repl.multi_agent_completion import multi_agent_completions

                return multi_agent_completions(self.session, command, suffix)
            if command == "usage":
                action, space, prefix = suffix.partition(" ")
                if action.casefold() == "budget" and space:
                    from wairu.repl.usage_stats import budget_id_completions

                    return [(f"{action} {budget}", hint) for budget, hint in budget_id_completions(prefix)]
            if command in {"status", "usage"}:
                stem, space, fragment = suffix.rpartition(" ")
                selector = stem.casefold().split()
                compare = command == "usage" and selector[:1] == ["compare"] and len(selector) <= 2
                history = command == "usage" and selector[:1] == ["history"] and selector[-1:] == ["--before"]
                exact = ((command == "usage" and selector == ["turn"])
                         or (command == "status" and selector == ["attempts", "--turn"]))
                if space and (exact or compare or history):
                    from wairu.repl.usage_stats import turn_id_completions

                    choices = turn_id_completions(
                        self.session, fragment, include_darwin=command == "usage", include_headless=exact,
                        closed_only=history, exclude=selector[1] if compare and len(selector) == 2 else None,
                    )
                    return [(f"{stem}{space}{ident}", hint) for ident, hint in choices]
            from wairu.repl.route_completion import route_argument_completions

            return route_argument_completions(self.session, command, suffix)
        except Exception as exc:
            logger.debug("Command argument completion unavailable (%s)", type(exc).__name__)
            return []

    def _builtin_help(self, spec: CommandSpec) -> str:
        # In classic help these are project milestone IDs. In NEXT they look
        # like composer shortcuts. Keep real, focus-specific hints intact.
        if getattr(self.session, "next_profile", False) is True:
            if spec.name == "theme":
                return NEXT_HELP
            if spec.name == "usage":
                return spec.help + "\n/usage view    Open the NEXT dashboard (Alt+U). Press 5 for turn history."
            if spec.name == "status":
                return (spec.help + "\n/status view   Inspect local runtime state on page 3 of the NEXT dashboard."
                        "\n/status workspace view   Inspect the recorded headless queue on page 9.")
            if spec.name == "help":
                return spec.help + "\n/help --browse    Find a command and stage its name for review (Alt+K)."
            if spec.name == "engine":
                return spec.help.replace("the F5 classifier", "the classifier", 1)
            if spec.name == "memory":
                return spec.help.replace(" (F6)", "", 1)
            if spec.name == "persona":
                return spec.help.replace(" (F7)", "", 1)
        return spec.help

    def _register_builtin_commands(self) -> None:
        """Collect ``@command``-decorated methods in definition order."""
        seen: set[str] = set()
        for klass in reversed(type(self).__mro__):
            for attr_name, attr in vars(klass).items():
                spec = getattr(attr, "_command_spec", None)
                if spec is None or attr_name in seen:
                    continue
                seen.add(attr_name)
                if getattr(self.session, "next_profile", False) is True:
                    if spec.name == "theme":
                        spec = replace(spec, options=NEXT_OPTIONS)
                    elif spec.name in ("usage", "status", "help"):
                        option = "--browse" if spec.name == "help" else "view"
                        spec = replace(spec, options=(*spec.options, option))
                self.registry.register(replace(spec, handler=getattr(self, attr_name), help=self._builtin_help(spec)))
        from wairu.spec_workflows import WORKFLOWS
        from wairu.specflow import SpecError, SpecSettings

        try:
            settings = SpecSettings.from_config(getattr(self.session, "_config", None) or {})
        except SpecError:
            return
        if settings.enabled and settings.aliases:
            for workflow in WORKFLOWS:
                canonical, *aliases = workflow.names
                options = ("--item",)
                if workflow.scope == "implementation":
                    options += ("--require-check", "--check-path", "--check-timeout",
                                "--require-complete-tasks", "--allow-incomplete-tasks")
                self.registry.register(CommandSpec(
                    canonical, partial(self._run_spec_alias, workflow), tuple(aliases), workflow.guidance,
                    options=options,
                ))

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
        specs = await self.collect_plugin_commands(plugin_registry)
        return sum(self.registry.register(spec) for spec in specs)

    async def collect_plugin_commands(self, plugin_registry: Any) -> list[CommandSpec]:
        """Read plugin commands before publishing any of their handlers."""
        specs = []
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
                specs.append(spec)
        return specs

    async def handle(self, command_line: str) -> bool:
        """
        Handle a command line.

        Args:
            command_line: Full command line starting with /

        Returns:
            True to continue REPL, False to exit
        """
        # Remove leading /
        command_line = command_line.lstrip().lstrip("/").lstrip()

        if not command_line:
            return await self._cmd_help("")

        # Split into command and arguments
        parts = command_line.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        if cmd in {"dictate", "draft"}:
            args = command_line[len(parts[0]):].lstrip(" \t")
        if cmd not in {"draft", "shell"}:
            args = args.rstrip()

        # Look up command
        spec = self.registry.resolve(cmd)

        if spec is not None:
            from wairu.repl.command_input import credential_command_has_extra_input

            if credential_command_has_extra_input(f"/{command_line.rstrip()}"):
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
        # Side illustrations leave fewer columns for the transcript than the
        # terminal reports. Ask the active UI before laying out the panel.
        columns = None
        if getattr(self.session, "next_profile", False) is True:
            width = getattr(getattr(self.session, "_ui", None), "command_help_width", None)
            if isinstance(width, int) and width > 0:
                columns = min(width, console.width)
        body = self._format_help(columns=columns)
        console.print(Panel(body, title="Help", border_style="blue", width=columns))
        return True

    def _format_help(self, *, columns: int | None = None) -> str | Group:
        """Render the command list (from the registry) plus usage tips."""
        from rich.markup import escape

        specs = sorted(self.registry.specs(), key=lambda spec: spec.name.casefold())
        labels = [
            ", ".join(f"/{n}" for n in (spec.name, *spec.aliases)) for spec in specs
        ]
        width = max((len(label) for label in labels), default=0) + 2

        lines = ["[bold]REPL Commands[/bold]", ""]
        table = None
        side_by_side = columns is not None and columns >= 60
        if columns is not None:
            # Keep descriptions in their own column even for long alias lists.
            table = Table.grid(padding=(0, 2), expand=True)
            if side_by_side:
                table.add_column(width=min(width - 2, 26, columns // 3))
            table.add_column(ratio=1)
        for spec, label in zip(specs, labels, strict=True):
            summary = spec.help.split("\n", 1)[0]
            if spec.name == "swarm":
                summary = "Run and inspect review workers and their recorded batches"
            summary = escape(summary)
            if spec.source != "builtin":
                summary = f"{summary} [dim](plugin: {escape(spec.source)})[/dim]"
            if table is None:
                lines.append(f"[cyan]{escape(label)}[/cyan]{' ' * (width - len(label))}{summary}")
            elif side_by_side:
                table.add_row(Text(label, style="cyan"), summary)
            else:
                table.add_row(Text(label, style="cyan"))
                table.add_row(summary)

        tips = [
            "",
            "[bold]Tips[/bold]",
            "• Just type normally to chat with the assistant",
            "• Use Tab for completion and /help COMMAND for syntax",
            "• Recall input with Alt+Up/Alt+Down in AVUI or ↑/↓ in the classic terminal",
            "• Press Ctrl+D to exit",
        ]
        if getattr(self.session, "next_profile", False) is True:
            tips.append("• NEXT   Alt+K browses commands · Alt+U opens the usage dashboard")
        if table is not None:
            return Group("\n".join(lines), table, "\n".join(tips))
        return "\n".join(lines + tips)

    @command("quit", aliases=("exit", "q"), options=("--after-turn",),
             help="Exit Wairu. /quit --after-turn waits for the current turn in AVUI.")
    async def _cmd_quit(self, args: str) -> bool:
        """Exit the REPL."""
        if args.strip() not in ("", "--after-turn"):
            console.print("Use /quit or /quit --after-turn.")
            return True
        console.print("[dim]Goodbye![/dim]")
        return False  # Signal to exit

    @command(
        "goal",
        aliases=("g",),
        options=("cancel", "clear", "complete", "history", "next", "next list", "next manage", "next start",
                 "next edit", "next move", "next remove", "pause", "resume", "resume --rounds", "run", "set", "start",
                 "start --rounds", "status", "track"),
        help=(
            "Manage goals\n"
            "/goal            Show current goal\n"
            "/goal [start] [--rounds N] OBJECTIVE  Start a conversation goal\n"
            "/goal resume [--rounds N]            Authorize more rounds\n"
            "/goal pause|cancel|complete          Control the conversation goal\n"
            "/goal next OBJECTIVE                Queue an upcoming conversation goal\n"
            "/goal next [list|manage|start|edit ID TEXT|move ID POSITION|remove ID]\n"
            "/goal set <text> Set a goal for the legacy goal manager\n"
            "/goal clear      Clear legacy goals\n"
            "/goal status     Inspect conversation and verified goals\n"
            "/goal track ASSIGNMENT PLAN_REVISION DIGEST\n"
            "/goal run AT [--rounds N --route INSTANCE:MODEL[?effort=LEVEL] --budget BUDGET]\n"
            "  Add --verify-rounds on the first run to use the enrolled verifier after each round\n"
            "  Use --fresh-rounds [--deadline-seconds N] for fresh workers and candidate verification\n"
            "/goal complete AT BASE HEAD, or /goal pause|resume|cancel AT\n"
            "/goal waive AT CHECK REASON or /goal revoke-waiver AT CHECK\n"
            "/goal history [AFTER]"
        ),
    )
    async def _cmd_goal(self, args: str) -> bool:
        """Manage goals."""
        from wairu.sessions.conversation_goals import parse_conversation_goal_rounds
        from wairu.sessions.foreground_goals import format_goal_driver
        from wairu.sessions.goal_run_requests import (
            control_goal_run, format_goal_run_request, goal_run_status, parse_goal_run_control,
        )
        from wairu.sessions.journal import default_journal
        from wairu.sessions.verified_goals import VERIFIED_GOAL_ACTIONS, format_verified_goal, verified_goal_command

        args = args.strip()
        parts = args.split(maxsplit=1)
        action = parts[0] if parts else ""
        rest = parts[1] if len(parts) > 1 else ""
        resume_with_rounds = action == "resume" and rest and rest.split(maxsplit=1)[0].partition("=")[0] == "--rounds"
        if not args:
            text = await self.session.conversation_goal_command("status")
            if text == "No conversation goal.":
                await self._show_current_goal()
            else:
                console.print(text, markup=False)
        elif args.startswith("set "):
            goal_text = args[4:].strip()
            if goal_text:
                await self._set_goal(goal_text)
            else:
                console.print("[red]Please provide goal text[/red]")
        elif args == "clear":
            await self._clear_goal()
        elif action == "next":
            try:
                console.print(await self.session.upcoming_goal_command(rest), markup=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif resume_with_rounds or (action in {"pause", "resume", "complete", "cancel"} and not rest):
            try:
                rounds, remaining = parse_conversation_goal_rounds(rest)
                if remaining:
                    raise ValueError("Use /goal resume [--rounds N] to continue the conversation goal.")
                console.print(await self.session.conversation_goal_command(action, rounds=rounds), markup=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif action == "run" or action in VERIFIED_GOAL_ACTIONS:
            try:
                if action == "run":
                    if control := parse_goal_run_control(rest):
                        receipt = await asyncio.to_thread(
                            control_goal_run, default_journal(), str(Path.cwd().resolve()), self.session.session_id, *control,
                        )
                        console.print(format_goal_run_request(receipt), markup=False, highlight=False)
                        return True
                    view, state = await self.session.arm_goal(args[len(action):])
                    console.print(format_goal_driver(state), markup=False, highlight=False)
                else:
                    view = await asyncio.to_thread(
                        verified_goal_command, default_journal(), str(Path.cwd().resolve()), self.session.session_id, args,
                    )
                    if action == "status":
                        console.print(await self.session.conversation_goal_command("status"), markup=False)
                        console.print(format_goal_driver(self.session.goal_driver_view()), markup=False, highlight=False)
                        receipt = await asyncio.to_thread(
                            goal_run_status, default_journal(), str(Path.cwd().resolve()), self.session.session_id,
                        )
                        if receipt:
                            console.print(format_goal_run_request(receipt), markup=False, highlight=False)
                console.print(format_verified_goal(view), markup=False, highlight=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False, highlight=False)
        else:
            objective = args if action not in {"start", "--"} else rest.strip()
            try:
                rounds, objective = (None, objective) if action == "--" else parse_conversation_goal_rounds(objective)
                console.print(await self.session.conversation_goal_command("start", objective, rounds=rounds), markup=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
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

    @command(
        "status", aliases=("s",), options=("attempts", "fly", "latency", "providers", "routes", "tools", "workspace"),
        help=(
            "Show session status, provider setup or recent route outcomes\n"
            "/status fly          Inspect the saved Fly checkpoint and its writer\n"
            "/status workspace    Show saved conversations and headless work in this checkout\n"
            "/status providers [INSTANCE]\n"
            "/status routes [pool:NAME|lane:NAME|TARGET]    Current llmcore router health and configured destinations\n"
            "/status attempts [INSTANCE] [--darwin] [--limit N]\n"
            "/status attempts --turn TURN_ID [--before RECEIPT] [--limit N]    Current conversation or headless turn\n"
            "/status latency [INSTANCE] [--darwin] [--limit N]    Timing and outcome counts by provider route\n"
            "/status tools [TOOL] [--limit N] [--before TURN_ID]    Outcomes and timing by local tool"
        ),
    )
    async def _cmd_status(self, args: str) -> bool:
        from wairu.repl.usage_stats import status_rows, status_title

        await self._show_statistics(status_title(args), status_rows, args)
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
        from wairu.repl.tower import is_tower_inspection, is_tower_runner, run_tower, tower_report

        try:
            if is_tower_runner(f"/tower {args}"):
                report = await run_tower(args, self.session.config_path, lambda msg: console.print(Text(msg)))
            elif is_tower_inspection(f"/tower {args}"):
                report = await asyncio.to_thread(tower_report, args)
            else:
                report = await _run_git_operation(tower_report, args)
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

    @command("btw", aliases=("side",), help=(
        "Ask a side question from the completed conversation. /btw [QUESTION]\n"
        "In AVUI, a bare /btw reopens the side pane. A question starts a fresh pane."
    ))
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

    @command(
        "permission", options=("ask", "workspace-edits", "shell"),
        help=(
            "Inspect or change tool approval for this terminal conversation\n"
            "/permission ask                 Review each gated action\n"
            "/permission workspace-edits     Allow new, revision-bound file edits inside this checkout\n"
            "/permission shell remember CMD  Approve this exact local command for one hour in this conversation\n"
            "/permission shell [list]        Show remembered shell grant IDs\n"
            "/permission shell revoke ID     Revoke one grant"
        ),
    )
    async def _cmd_permission(self, args: str) -> bool:
        from datetime import datetime, timezone

        from wairu.sessions.journal import default_journal
        from wairu.sessions.shell_grants import (
            clear_shell_grants,
            read_shell_grants,
            remember_shell_grant,
            revoke_shell_grant,
        )

        journal = default_journal()
        workspace, parent = str(Path.cwd().resolve()), self.session.session_id
        verb, _, rest = args.strip().partition(" ")
        try:
            if verb.casefold() == "shell":
                action, _, value = rest.lstrip().partition(" ")
                if action == "remember":
                    grant = await asyncio.to_thread(
                        remember_shell_grant, journal, workspace, parent, value.lstrip(), self.session.remembered_shell_profile(),
                    )
                    console.print(f"Remembered shell grant {grant['id']} for one hour.", markup=False)
                elif action == "revoke":
                    revoked = await asyncio.to_thread(revoke_shell_grant, journal, workspace, parent, value.strip())
                    console.print("Shell grant revoked." if revoked else "No active shell grant matches that ID.", markup=False)
                elif action in {"", "list"} and not value:
                    grants = await asyncio.to_thread(read_shell_grants, journal, workspace, parent)
                    if not grants:
                        console.print("No remembered shell grants.", markup=False)
                    profile = self.session.remembered_shell_profile()
                    for grant in grants:
                        expires = datetime.fromtimestamp(grant["expires_at"], timezone.utc).isoformat(timespec="seconds")
                        state = "active" if grant["profile"] == profile else "different shell profile"
                        console.print(f"{grant['id']} · {state} · expires {expires}", markup=False)
                else:
                    raise ValueError("Use /permission shell [list|remember CMD|revoke ID].")
            else:
                if args:
                    mode = args.strip().casefold()
                    if mode == "ask":
                        await asyncio.to_thread(clear_shell_grants, journal, workspace, parent)
                    self.session.set_tool_permission(mode)
                grants = await asyncio.to_thread(read_shell_grants, journal, workspace, parent)
                suffix = f" · {len(grants)} remembered shell grants" if grants else ""
                console.print(f"Tool permission · {self.session.tool_permission}{suffix}", markup=False)
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command(
        "add-dir", options=("list", "remove"),
        help=("Attach a directory for Lite file reads and searches in this conversation\n"
              "/add-dir PATH          Attach an existing directory in Lite or recorded Auto\n"
              "/add-dir [list]        Show attached paths\n"
              "/add-dir remove PATH   Remove the directory from future turns"),
    )
    async def _cmd_add_dir(self, args: str) -> bool:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.reference_dirs import change_reference_dirs, read_reference_dirs

        workspace = str(Path.cwd().resolve())
        journal = default_journal()
        verb, _, value = args.strip().partition(" ")
        mode = verb.casefold()
        try:
            if not args or (mode == "list" and not value):
                roots = await asyncio.to_thread(read_reference_dirs, journal, workspace, self.session.session_id)
            else:
                if mode == "remove" and not value.strip():
                    raise ValueError("Use /add-dir remove PATH.")
                if (mode != "remove" and self.session.active_engine != "lite"
                        and getattr(self.session, "recorded_auto", False) is not True):
                    raise ValueError("Attach reference directories in Lite or recorded Auto.")
                roots = await asyncio.to_thread(
                    change_reference_dirs, journal, workspace, self.session.session_id,
                    value.strip() if mode == "remove" else args.strip(), remove=mode == "remove",
                )
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text("Lite reference directories\n" + "\n".join(roots) if roots
                               else "No reference directories attached."))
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
        "compact", options=("audit", "cancel", "history", "show", "restore", "--preview", "--keep-recent", "--summarize",
                            "--focus", "--offload-images", "--commit"),
        help=(
            "Compact older Lite context in Lite or recorded Auto and keep the full transcript\n"
            "/compact [--keep-recent N]\n"
            "/compact FOCUS or /compact --focus 'TEXT' [--keep-recent N]\n"
            "/compact --preview [--keep-recent N]\n"
            "/compact --commit PROPOSAL [--keep-recent N]\n"
            "/compact history [--before SEQUENCE] · /compact show [SEQUENCE]\n"
            "/compact audit [SEQUENCE] [--against SEQUENCE] [--from N] [--limit N] [--text]\n"
            "/compact restore SEQUENCE\n"
            "AVUI can queue it behind a running turn. /compact cancel clears the queue.\n"
            "Use --summarize or provide a focus to request a reviewed model draft for a recorded session.\n"
            "Use --offload-images to include saved image references in a recorded session."
        ),
    )
    async def _cmd_compact(self, args: str) -> bool:
        from wairu.repl.compaction_commands import COMPACTION_ACTIONS, compaction_command

        if args.casefold() == "cancel":
            console.print("No compaction is queued.")
            return True
        try:
            if (words := args.split(maxsplit=1)) and words[0].casefold() in COMPACTION_ACTIONS:
                console.print(Text(_escape_terminal_controls(await compaction_command(self.session, args))))
                return True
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

    @command("copy", help="Copy the latest completed assistant reply to the clipboard. /copy")
    async def _cmd_copy(self, args: str) -> bool:
        from wairu.repl.transcript import copy_last_reply

        try:
            if args:
                raise ValueError("Use /copy without arguments.")
            message = await copy_last_reply(self.session.get_transcript())
        except (OSError, ValueError) as exc:
            console.print(Text(str(exc), style="yellow"))
        else:
            console.print(Text(message))
        return True

    @command("history", options=("browse", "files", "find", "older", "read"),
             help="Browse settled exchanges or find a saved file read with /history files PATH [--line N]")
    async def _cmd_history(self, args: str) -> bool:
        """Show conversation history (transcript), falling back to command history.

        On a resumed session the transcript includes turns restored from the
        llmcore session — the source of truth for transcripts (PR-2).
        """
        from rich.markup import escape

        from wairu.sessions.tool_outcomes import recorded_reply_notices

        if args.strip():
            return await self._lookup_history(args)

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
                for notice in recorded_reply_notices(turn):
                    console.print(Text(f"     {notice}", style="yellow"))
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

    async def _lookup_history(self, args: str) -> bool:
        from wairu.sessions.dialogue_lookup import (
            DialogueLookupPolicy,
            lookup_dialogue,
            lookup_dialogue_lines,
        )
        from wairu.sessions.journal import default_journal

        try:
            action, *tokens = shlex.split(args)
            if action == "files" or (action == "read" and tokens and "#" in tokens[0]):
                return await self._lookup_file_history(action, tokens)
            before = turn_id = None
            if action in {"read", "older"} and tokens:
                reference = tokens.pop(0)
                if action == "read":
                    turn_id = reference
                    if tokens and tokens[0] == "--lines":
                        if len(tokens) != 2:
                            raise ValueError("Use /history read TURN --lines FIRST-LAST.")
                        policy = DialogueLookupPolicy.from_config(self.session._wairu_config_section("history"))
                        page = await asyncio.to_thread(
                            lookup_dialogue_lines, default_journal(), str(Path.cwd().resolve()),
                            self.session.session_id, turn_id, tokens[1], client=self.session._llmcore,
                            max_bytes=policy.bytes,
                        )
                        console.print(Text(f"Council source · {page['council_source']}", style="dim"))
                        for row in page["lines"]:
                            console.print(Text(f"{row['number']}  {_escape_terminal_controls(row['text'])}"))
                        return True
                else:
                    before = reference
            elif action == "browse" and not tokens:
                pass
            elif action != "find" or not tokens:
                raise ValueError("Use /history browse, /history find PHRASE, /history read TURN [PHRASE], "
                                 "/history older TURN [PHRASE], or /history files PATH [--line N].")
            page = await asyncio.to_thread(
                lookup_dialogue, default_journal(), str(Path.cwd().resolve()), self.session.session_id,
                client=self.session._llmcore, query=" ".join(tokens), older_than=before, turn_id=turn_id,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        for exchange in page["exchanges"]:
            title = f"{exchange['engine']} · {exchange['answered_at']} · {exchange['turn_id']}"
            console.print(Text(title, style="bold"))
            if action == "read":
                console.print(Text(f"Council source · {exchange['turn_id']}@{exchange['sequence']}", style="dim"))
                if exchange["clipped"]:
                    console.print(Text(f"Read exact lines · /history read {exchange['turn_id']} --lines FIRST-LAST", style="dim"))
            for role, label in (("user", "User"), ("assistant", "Assistant")):
                safe = _escape_terminal_controls(exchange[role])
                console.print(Text(f"{label}\n{safe}"))
        if not page["exchanges"]:
            console.print(Text("No matching settled exchanges in this page.", style="dim"))
        if omitted := page["omitted_sensitive"]:
            console.print(Text(f"Credential filtering omitted {omitted} exchanges.", style="dim"))
        if cursor := page["next_before"]:
            suffix = f" {shlex.quote(' '.join(tokens))}" if tokens else ""
            console.print(Text(f"Earlier page · /history older {cursor}{suffix}", style="dim"))
        return True

    async def _lookup_file_history(self, action, tokens):
        from wairu.sessions.dialogue_file_reads import (
            find_conversation_file_reads,
            inspect_conversation_file_read,
        )
        from wairu.sessions.dialogue_lookup import DialogueLookupPolicy
        from wairu.sessions.journal import default_journal

        policy = DialogueLookupPolicy.from_config(self.session._wairu_config_section("history"))
        scope = (default_journal(), str(Path.cwd().resolve()), self.session.session_id)
        client = self.session._llmcore
        if action == "read":
            if len(tokens) != 1:
                raise ValueError("Use /history read TURN#RECEIPT[.BATCH]:FIRST-LAST.")
            page = await asyncio.to_thread(inspect_conversation_file_read, *scope, tokens[0],
                                           max_bytes=policy.bytes, client=client)
            path = _escape_terminal_controls(page["path"])
            console.print(Text(f"Saved file read · {path} · {page['engine']}", style="bold"))
            console.print(Text(f"Revision · {page['revision']}", style="dim"))
            console.print(Text(f"Council source · {page['council_source']}", style="dim"))
            for row in page["lines"]:
                console.print(Text(f"{row['number']}  {_escape_terminal_controls(row['text'])}"))
            return True
        if not tokens or len(tokens[1:]) % 2:
            raise ValueError("Use /history files PATH [--line N] [--before TURN].")
        path, *arguments = tokens
        options = dict(zip(arguments[::2], arguments[1::2], strict=True))
        if options.keys() - {"--line", "--before"} or len(options) * 2 != len(arguments):
            raise ValueError("Use /history files PATH [--line N] [--before TURN].")
        try:
            line = int(options["--line"]) if "--line" in options else None
        except ValueError:
            raise ValueError("Use --line with a positive file line number.") from None
        page = await asyncio.to_thread(find_conversation_file_reads, *scope, path, client=client, policy=policy,
                                       line=line, before=options.get("--before"))
        for match in page["matches"]:
            for extent in match["ranges"]:
                console.print(Text(f"{extent['path']} · {match['engine']} · lines {extent['first_line']}-{extent['last_line']}",
                                   style="bold"))
                console.print(Text(f"Preview · /history read {extent['council_source']}", style="dim"))
        if not page["matches"]:
            console.print(Text("No matching saved file ranges in this page.", style="dim"))
        if unavailable := page["unavailable_turns"]:
            console.print(Text(f"Could not verify saved reads in {unavailable} turns.", style="yellow"))
        if cursor := page["next_before_turn"]:
            line_option = f" --line {line}" if line is not None else ""
            console.print(Text(f"Earlier page · /history files {shlex.quote(path)}{line_option} --before {cursor}", style="dim"))
        return True

    @command("session", options=("export", "--include-images", "--redacted", "--redact-file"),
             help="Show session info or export history with /session export [--include-images | --redacted] PATH")
    async def _cmd_session(self, args: str) -> bool:
        """Show session information."""
        if args.strip():
            from llmcore.exceptions import LLMCoreError

            from wairu.sessions.portable import export_archive

            action, _, path = args.strip().partition(" ")
            if action != "export" or not path.strip():
                console.print("Use /session export [--include-images | --redacted [--redact-file FILE]] PATH")
                return True
            option, *operand = path.split(maxsplit=1)
            if option == "--redacted":
                return await self._export_redacted_session(path)
            if self.session._llmcore is None:
                console.print("The llmcore session store is unavailable")
                return True
            try:
                include_images = option == "--include-images"
                if include_images:
                    if not operand or operand[0].startswith("--"):
                        raise ValueError("Use /session export --include-images PATH")
                    path = operand[0]
                path = path.strip()
                if path.startswith(('"', "'")):
                    quoted = shlex.split(path)
                    if len(quoted) != 1:
                        raise ValueError("Supply one archive path")
                    path = quoted[0]
                result = await export_archive(self.session._llmcore, self.session.llmcore_session_id,
                                              Path.cwd().resolve(), Path(path).expanduser(),
                                              include_images=include_images, parent=self.session.session_id)
            except LLMCoreError:
                console.print("Could not read the conversation from the configured store")
            except (OSError, ValueError) as exc:
                console.print(str(exc), markup=False)
            else:
                if exchanges := result.get("dialogue_turns"):
                    images = f", and {count} saved dialogue images" if (count := result.get("dialogue_images")) else ""
                    console.print(f"Exported {result['messages']} native messages, {exchanges} settled exchanges"
                                  f"{images} to the private archive.")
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

    async def _export_redacted_session(self, args: str) -> bool:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.portable import export_redacted_archive

        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        parser.add_argument("--redacted", action="store_true")
        parser.add_argument("--redact-file", type=Path)
        parser.add_argument("path", nargs="?", type=Path)
        try:
            params, unknown = parser.parse_known_args(shlex.split(args))
            if unknown or params.path is None:
                raise ValueError("Use /session export --redacted [--redact-file FILE] PATH")
            result = await asyncio.to_thread(
                export_redacted_archive, default_journal(), str(Path.cwd().resolve()), self.session.session_id,
                params.path.expanduser(), redact_file=params.redact_file.expanduser() if params.redact_file else None,
            )
        except (OSError, ValueError, argparse.ArgumentError, sqlite3.Error) as exc:
            console.print(str(exc), markup=False)
        else:
            console.print(f"Exported {result['messages']} messages to the redacted archive.")
        return True

    @command("save", help="Save current session")
    async def _cmd_save(self, args: str) -> bool:
        """Save current session."""
        await self.session._save_session()
        console.print("[green]✓ Session saved[/green]")
        return True

    @command("schema", options=("off",), help="Show, set or clear the response schema for new turns. /schema [FILE|off]")
    async def _cmd_schema(self, args: str) -> bool:
        from wairu.sessions.response_schema import ResponseSchema

        try:
            parts = shlex.split(args)
            if len(parts) > 1:
                raise ValueError("Use /schema [FILE|off]. Quote paths containing spaces.")
            if parts == ["off"]:
                self.session.response_schema = None
            elif parts:
                if not self.session.can_admit_response_schema(self.session.active_engine):
                    raise ValueError("Choose recorded Lite or enable [wairu.darwin] repl_record_turns for Darwin.")
                self.session.response_schema = await asyncio.to_thread(ResponseSchema.read, Path(parts[0]).expanduser())
            schema = getattr(self.session, "response_schema", None)
            console.print(f"Response schema {schema.digest} for new turns" if schema else "Response schema off for new turns")
        except (OSError, ValueError) as exc:
            console.print(str(exc), markup=False)
        return True

    @command(
        "verify", options=("--tail-lines", "default", "off", "reserve", "save", "unreserve"),
        help=(
            "Choose the required shell check for new coding turns\n"
            "/verify           Show the current verifier\n"
            "/verify COMMAND   Use the exact shell command, with normal tool approval\n"
            "/verify --tail-lines N   Keep N final lines per stream, or 0 for the default preview\n"
            "/verify reserve   Keep the final tool round for this command\n"
            "/verify unreserve Use the ordinary tool budget for this command\n"
            "/verify off       Turn verification off for new turns\n"
            "/verify save      Save the current selection as this checkout's default\n"
            "/verify default   Load this checkout's saved default"
        ),
    )
    async def _cmd_verify(self, args: str) -> bool:
        try:
            check = await self.session.select_required_check(args)
            reserved = check is not None and self.session.reserve_check_round
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"), soft_wrap=True)
        else:
            if args.casefold() == "save":
                console.print("Workspace verifier saved." if check else "Workspace verifier cleared.")
            if check is None:
                console.print("Required shell check off for new turns.")
            else:
                console.print(Text(f"Required shell check for new turns\n{_escape_terminal_controls(check)}"), soft_wrap=True)
                if (lines := self.session.check_tail_lines) is not None:
                    console.print(f"Output preview · {lines:,} final lines per stream.")
                if reserved:
                    console.print("Final tool round reserved for verification.")
        return True

    @command(
        "model",
        aliases=("models",),
        options=("auto", "back", "default", "default show", "default save", "default clear", "endpoint-profile", "endpoints", "find", "forget", "pick",
                 "recent", "reset-health", "save", "saved", "show", "use"),
        help=(
            "Choose a provider, model and reasoning effort\n"
            "/model [pick [INSTANCE [QUERY]]]             Open the picker, optionally with a filter\n"
            "/model INSTANCE:                            Browse that provider's models\n"
            "/model endpoints AUTHOR/MODEL [--endpoint TAG]  Read public OpenRouter rates and limits by endpoint\n"
            "/model endpoint-profile NAME AUTHOR/MODEL --endpoint TAG [--key-env VARIABLE]  Save a named upstream route\n"
            "/model find [QUERY]                          Search local models across providers\n"
            "                                             Filters: has:tools, has:vision, has:schemas, has:reasoning\n"
            "/model recent                               Choose a previously selected route in this conversation\n"
            "/model back                                 Switch to the most recent other route\n"
            "/model reset-health TARGET                  Clear one target's llmcore health from /status routes\n"
            "/model show                                 Show the active route\n"
            "/model MODEL or /model INSTANCE:MODEL        Set the exact route\n"
            "Add --effort LEVEL to set a supported reasoning level.\n"
            "/model auto                                 Toggle configured tier routing\n"
            "/model save NAME                            Save the active route under a name\n"
            "/model saved                                List named routes\n"
            "/model use NAME                             Select a named route\n"
            "/model forget NAME                          Remove a named route\n"
            "/model default [show|save|clear]              Manage the startup route for this config profile"
        ),
    )
    async def _cmd_model(self, args: str) -> bool:
        from wairu.repl.route_picker import (
            apply_route,
            choose_route,
            current_route,
            model_picker_request,
            parse_model_reference,
        )

        args = args.strip()
        words = args.lower().split()
        if words[:1] == ["endpoint-profile"]:
            from wairu.config.provider_setup import openrouter_endpoint_command

            try:
                console.print(Text(await openrouter_endpoint_command(self.session, shlex.split(args)[1:])))
            except ValueError as exc:
                console.print(Text(str(exc), style="yellow"))
            return True
        if words[:1] == ["endpoints"]:
            from wairu.repl.model_endpoints import format_openrouter_model_endpoints, openrouter_model_endpoints

            try:
                fields = shlex.split(args)
                if len(fields) != 2 and (len(fields) != 4 or fields[2] != "--endpoint"):
                    raise ValueError("Use /model endpoints AUTHOR/MODEL [--endpoint TAG].")
                report = await openrouter_model_endpoints(fields[1], fields[3] if len(fields) == 4 else None)
                console.print(Text(format_openrouter_model_endpoints(report)), soft_wrap=True)
            except ValueError as exc:
                console.print(Text(str(exc), style="yellow"))
            return True
        if words[:1] == ["reset-health"]:
            from wairu.repl.routing_status import reset_route_health

            try:
                console.print(Text(await reset_route_health(self.session, args.split()[1:])))
            except ValueError as exc:
                console.print(Text(str(exc), style="yellow"))
            return True
        if words and words[0] in {"default", "forget", "save", "saved", "use"}:
            from wairu.repl.startup_route import named_route_command, startup_route_command

            try:
                result = (await startup_route_command(self.session, words[1:]) if words[0] == "default"
                          else await named_route_command(self.session, words))
                console.print(Text(result))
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
                self.session.listed_effort_required = False
                if isinstance(sources := getattr(self.session, "route_sources", None), dict):
                    sources.pop("effort", None)
            if remember := getattr(type(self.session), "remember_route", None):
                await remember(self.session, automatic=router.enabled)
            console.print(f"Smart routing {'enabled' if router.enabled else 'disabled'}.")
            return True
        if args.lower() == "show":
            console.print(f"Current route · {current_route(self.session)}", markup=False)
            return True
        try:
            if words[:1] == ["back"]:
                from wairu.repl.startup_route import apply_named_route, recent_route_choices

                if len(words) != 1:
                    raise ValueError("Use /model back to switch to the most recent other route.")
                routes = await recent_route_choices(self.session)
                if not routes:
                    raise ValueError("No earlier route selected in this conversation.")
                route = await apply_named_route(self.session, routes[0])
                console.print(f"Route selected · {route}", markup=False)
                return True
            recent = words[:1] == ["recent"]
            picker = model_picker_request(self.session, args)
            if picker is not None or recent:
                if recent and len(words) != 1:
                    raise ValueError("Use /model recent to choose a previously selected route.")
                provider, query = picker or (None, None)
                prompt = getattr(self.session, "_prompt_session", None)
                if getattr(self.session, "_ui", None) is not None or not prompt:
                    console.print(f"Current route · {current_route(self.session)}", markup=False)
                    console.print("Use /model INSTANCE:MODEL or open the AVUI picker.")
                    return True
                from prompt_toolkit import PromptSession

                route = await choose_route(
                    self.session, PromptSession().prompt_async, provider=provider, model_query=query,
                    recent=recent,
                )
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
            "/secondary-model INSTANCE:MODEL [--effort LEVEL]    Select an exact worker route\n"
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
                if len(parts) != 1 and (len(parts) != 3 or parts[1] != "--effort"):
                    raise ValueError("Use /secondary-model INSTANCE:MODEL [--effort LEVEL].")
                await apply_worker_route(self.session, *parse_model_reference(self.session, parts[0]),
                                         effort=parts[2] if len(parts) == 3 else "default")
            console.print(Text(worker_route_text(self.session)))
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        return True

    @command(
        "provider",
        aliases=("providers",),
        options=("add", "changes", "check", "credentials", "default", "edit", "list", "pick", "refresh", "remove"),
        help=(
            "Choose a provider, with key setup for missing credentials\n"
            "/provider [pick]      Open the provider picker\n"
            "/provider INSTANCE    Select that provider's preferred or configured route\n"
            "/provider credentials [INSTANCE]    Open key management without switching the model\n"
            "/provider list        List configured providers\n"
            "/provider list INSTANCE [QUERY]    Filter local models by name or a capability such as has:vision\n"
            "/provider default [INSTANCE [MODEL [--effort LEVEL] | --clear]]    Manage a provider's preferred route\n"
            "/provider check [INSTANCE[:MODEL]]    Test the configured model catalog\n"
            "    --chat tests text. --tools tests a native tool round trip.\n"
            "    --effort LEVEL selects reasoning effort for either probe.\n"
            "    --profile tests on-disk settings.\n"
            "/provider refresh [INSTANCE]    Fetch one provider's model list or all ready lists\n"
            "/provider changes [INSTANCE]    Show changes from the last successful refresh in this run\n"
            "/provider add                  Open guided endpoint setup\n"
            "/provider add NAME BASE_URL MODEL [--protocol openai-chat|openai-responses]\n"
            "    [--key-env VARIABLE | --no-key] [--context TOKENS]\n"
            "    Add an OpenAI-compatible endpoint\n"
            "/provider edit NAME [--url BASE_URL] [--model MODEL] [--protocol openai-chat|openai-responses]\n"
            "    [--key-env VARIABLE | --prompt-key | --no-key] [--context TOKENS | --clear-context] [--apply]\n"
            "    Update a gateway created with /provider add. --apply reopens this conversation with the changes.\n"
            "/provider remove NAME [--apply]    Remove a gateway or OpenRouter endpoint profile.\n"
            "    To clear its session or keyring key, use /auth remove NAME first."
        ),
    )
    async def _cmd_provider(self, args: str) -> bool:
        from wairu.repl.model_catalog import last_catalog_refresh, refresh_catalogs
        from wairu.repl.route_picker import apply_route, choose_route, current_route, model_catalog_rows, provider_choices

        try:
            parts = shlex.split(args)
            pick = not parts or (len(parts) == 1 and parts[0].casefold() == "pick")
            if parts and parts[0].casefold() == "default":
                from wairu.repl.startup_route import provider_default_command

                console.print(Text(await provider_default_command(self.session, parts[1:])))
            elif parts and parts[0].casefold() == "check":
                from wairu.repl.provider_check import check_provider_command, format_provider_check

                report = await check_provider_command(self.session, parts[1:])
                console.print(Text(format_provider_check(report)))
            elif parts and parts[0].casefold() == "credentials":
                if len(parts) > 2:
                    raise ValueError("Use /provider credentials [INSTANCE].")
                if getattr(self.session, "_ui", None) is not None or not getattr(self.session, "_prompt_session", None):
                    console.print(Text("Open /provider credentials in the local terminal to manage keys."))
                else:
                    from prompt_toolkit import PromptSession

                    provider = parts[1] if len(parts) == 2 else None
                    await choose_route(self.session, PromptSession().prompt_async, provider=provider, key_menu=True)
            elif parts and parts[0].casefold() in {"edit", "remove"}:
                from wairu.config.provider_setup import edit_provider, remove_provider

                change = edit_provider if parts[0].casefold() == "edit" else remove_provider
                message, reloading = await change(self.session, parts[1:])
                console.print(Text(message))
                return not reloading
            elif parts and parts[0].casefold() == "add":
                from wairu.config.provider_setup import add_provider, prompt_provider_setup

                classic = getattr(self.session, "_ui", None) is None and getattr(self.session, "_prompt_session", None)
                if len(parts) == 1 and classic:
                    if setup := await prompt_provider_setup():
                        console.print(Text(await add_provider(self.session, setup)))
                        route = await apply_route(self.session, provider=setup.name, default_model=True)
                        console.print(f"Route selected · {route}", markup=False)
                else:
                    console.print(Text(await add_provider(self.session, parts[1:])))
            elif parts and parts[0].casefold() == "refresh":
                if len(parts) > 2:
                    raise ValueError("Use /provider refresh [INSTANCE].")
                results = await refresh_catalogs(self.session, parts[1] if len(parts) == 2 else None)
                for result in results:
                    console.print(Text(result.report(), style="yellow" if result.problem else None))
            elif parts and parts[0].casefold() == "changes":
                if len(parts) > 2:
                    raise ValueError("Use /provider changes [INSTANCE].")
                provider = parts[1].lower() if len(parts) == 2 else current_route(self.session).provider
                result = last_catalog_refresh(self.session, provider)
                console.print(Text(result.report() if result else f"No successful refresh observed for {provider} in this run."))
            elif len(parts) > 1 and parts[0].casefold() == "list":
                rows = await asyncio.to_thread(model_catalog_rows, self.session, parts[1:])
                console.print(Text("\n".join(rows)))
            elif pick and getattr(self.session, "_ui", None) is None:
                from prompt_toolkit import PromptSession

                route = await choose_route(self.session, PromptSession().prompt_async, provider_only=True)
                if route is not None:
                    console.print(f"Route selected · {route}", markup=False)
            elif pick or parts[0].casefold() == "list":
                console.print(f"Current route · {current_route(self.session)}", markup=False)
                providers = await provider_choices(self.session)
                if providers:
                    for provider in providers:
                        console.print(Text(str(provider), style="dim" if provider.subdued else None))
                else:
                    console.print("No configured providers.")
                console.print("Use /model to choose a route or /auth to inspect key sources.")
            elif len(parts) == 1:
                from wairu.credentials import provider_instance_name

                provider = provider_instance_name(parts[0]) or parts[0]
                route = await apply_route(self.session, provider=provider, default_model=True)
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
        options=("list", "add", "session", "save", "remove"),
        help=(
            "Manage provider keys\n"
            "/auth [list]\n/auth add INSTANCE [--env-file FILE --env-var NAME]       Save in the system keyring\n"
            "/auth session INSTANCE [--env-file FILE --env-var NAME]   Use a key in this interactive session\n"
            "/auth save INSTANCE      Save the current session key in the system keyring\n"
            "/auth remove INSTANCE    Clear the session and vault keys\n"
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

    @command("logout", help="Clear the session and vault keys for a provider. /logout [INSTANCE]")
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
            "/engine auto     Let the F5 classifier pick Lite or Darwin per turn"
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
            recorded = (getattr(session, "darwin_recording_enabled", False) if active == "darwin"
                        else getattr(session, "_record_coding_turns", False))
            mode = "enabled" if recorded is True else ("turn-dependent" if active == "auto" else "optional")
            console.print(f"[bold]Recording:[/bold] {mode}")
            console.print(
                "[dim]lite = default tool loop · darwin = full cognitive cycle · "
                "auto = router picks per turn[/dim]\n"
            )
            return True
        switch = getattr(session, "select_engine", None)
        if not callable(switch):
            console.print("[red]Engine switching is not available in this session.[/red]")
            return True
        changed, message = await switch(args)
        if changed:
            console.print(f"[green]✓ {message}[/green]")
        else:
            console.print(f"[yellow]{message}[/yellow]")
        return True

    @command(
        "image",
        aliases=("img",),
        help=(
            "Stage an image with /image PATH or submit it with /image PATH MESSAGE.\n"
            "Use /image to list staged images, /image remove NUMBER to remove one, or /image clear. "
            "In AVUI, /image paste reads the clipboard. "
            "Queued images require a direct Lite or Darwin vision route."
        ),
    )
    async def _cmd_image(self, args: str) -> bool:
        """Stage a local image for the next turn (F12)."""
        from wairu.repl.command_input import split_path_argument

        try:
            path, inline_message = split_path_argument(args)
        except ValueError:
            console.print("Quote image paths with spaces. Use /image PATH [MESSAGE].")
            return True
        action = path.casefold() if path else "list"
        if action == "clear" and not inline_message:
            self.session.remove_staged_image(None)
            console.print("Cleared staged images.")
            return True
        if action == "list" and not inline_message:
            images = getattr(self.session, "staged_images", ())
            lines = [f"{index}. {image.get('media_type', 'saved image')}" for index, image in enumerate(images, 1)]
            console.print(Text("\n".join(lines) or "No images staged. Usage: /image PATH [MESSAGE]."))
            return True
        if action == "remove":
            try:
                if not inline_message.isascii() or not inline_message.isdecimal() or len(inline_message) > 3:
                    raise ValueError("Use /image remove NUMBER.")
                self.session.remove_staged_image(int(inline_message))
            except ValueError as exc:
                console.print(Text(str(exc)))
            return True
        if inline_message.startswith("/"):
            console.print("Give the image a prompt, or omit the message to stage it.")
            return True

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

        console.print(Text(f"Attached {path} ({info['media_type']}) for the next message."))
        if inline_message:
            await self.session.process_input(inline_message)
        return True

    @command("image-ref", options=("list",),
             help="List saved Darwin images with /image-ref list [LIMIT]. Reattach with /image-ref REF [MESSAGE].")
    async def _cmd_image_ref(self, args: str) -> bool:
        parts = args.split(maxsplit=1)
        if not parts:
            console.print("Use /image-ref list [LIMIT] or /image-ref REF [MESSAGE].")
            return True
        try:
            if parts[0] == "list":
                console.print(Text(await self.session.saved_dialogue_image_report(parts[1] if len(parts) == 2 else "")))
                return True
            if len(parts) == 2 and parts[1].startswith("/"):
                raise ValueError("Give the image a prompt, or omit the message to stage it")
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

    @command("rewind", options=("--name",), help="Open a new branch at a settled reply. /rewind [TURN] [--name NAME]")
    async def _cmd_rewind(self, args: str) -> bool:
        from uuid import uuid4

        from prompt_toolkit import PromptSession

        from wairu.repl.rewind import REWIND_EFFECTS, ConversationRewind, parse_rewind, turn_label

        try:
            turn, name = parse_rewind(args)
            rewind = ConversationRewind(self.session, name)
            if turn is None:
                if getattr(self.session, "_ui", None) is not None or not getattr(self.session, "_prompt_session", None):
                    raise ValueError("Use /rewind TURN or open the recorded turn picker in AVUI.")
                prompt = PromptSession()
                cursor = None
                while turn is None:
                    page = await rewind.page(cursor)
                    rows = list(reversed(page["turns"]))
                    for index, row in enumerate(rows, start=1):
                        console.print(f"{index}. {turn_label(row)}", markup=False)
                    console.print(REWIND_EFFECTS, markup=False)
                    older = " or o for older turns" if page["next_cursor"] else ""
                    choice = (await prompt.prompt_async(f"Branch at turn number{older} (blank cancels) > ")).strip()
                    if not choice:
                        return True
                    if choice.casefold() == "o" and page["next_cursor"]:
                        cursor = page["next_cursor"]
                    elif choice.isascii() and choice.isdecimal() and len(choice) == 1 and 1 <= int(choice) <= len(rows):
                        turn = rows[int(choice) - 1]["turn_id"]
                    else:
                        console.print("Choose a number from this page.")
            selection = await rewind.open(turn, uuid4())
        except (EOFError, KeyboardInterrupt):
            return True
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        console.print(f"Rewound to turn {turn[:8]} · branch {selection.session_id}. {REWIND_EFFECTS}", markup=False)
        return False

    @command(
        "sessions", options=("--pending", "--turns"),
        help="Browse workspace conversations with /sessions [SEARCH], /sessions --pending or /sessions --turns SEARCH",
    )
    async def _cmd_sessions(self, args: str) -> bool:
        from wairu.sessions.journal import default_journal
        from wairu.sessions.session_history import browse_sessions, session_search_args

        try:
            query, by_turn, pending_only = session_search_args(args)
            if by_turn and query is None:
                raise ValueError("Use /sessions --turns SEARCH to find matching turns.")
            page = await asyncio.to_thread(
                browse_sessions, default_journal(), str(Path.cwd().resolve()), query=query, by_turn=by_turn,
                pending_only=pending_only,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        if not page["sessions"]:
            if pending_only:
                console.print("No conversations with a pending turn in this workspace.")
                return True
            console.print("No matching recorded conversations in this workspace.")
            return True

        heading = "Pending conversations" if pending_only else "Matching turns" if by_turn else "Workspace sessions"
        table = Table(title=heading, box=None)
        table.add_column("Session ID", style="cyan")
        table.add_column("Turn ID" if by_turn else "State")
        table.add_column("Conversation")
        for row in page["sessions"]:
            title = Text(row.get("excerpt") or row["title"])
            if not by_turn and row.get("title_source") == "generated":
                title.append(" · generated", style="dim")
            table.add_row(Text(row["session_id"]), row["match_turn_id"] if by_turn else row["state"],
                          title)
        console.print(table)
        if by_turn:
            console.print("Read a match with wairu session show SESSION_ID --at-turn TURN_ID.", style="dim")
        console.print("Use /resume SESSION_ID to reopen.", style="dim")
        return True

    @command("import-sessions", options=("kimi", "deepseek"),
             help="Import settled conversation text with /import-sessions kimi|deepseek PATH")
    async def _cmd_import_sessions(self, args: str) -> bool:
        from llmcore.exceptions import LLMCoreError

        from wairu.sessions.foreign_transcript import read_foreign_session
        from wairu.sessions.journal import default_journal
        from wairu.sessions.legacy_session import import_foreign_history

        try:
            tokens = shlex.split(args)
            if len(tokens) != 2:
                raise ValueError("Use /import-sessions kimi|deepseek PATH.")
            if self.session._llmcore is None:
                raise ValueError("The session store is unavailable. Use wairu session import --from kimi|deepseek PATH.")
            transcript = await asyncio.to_thread(read_foreign_session, tokens[0], Path(tokens[1]).expanduser())
            result = await import_foreign_history(
                self.session._llmcore, default_journal(), str(Path.cwd().resolve()), transcript,
            )
        except LLMCoreError:
            console.print(Text("Could not access the configured llmcore session store.", style="yellow"))
            return True
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        action = "Found" if result["reused"] else "Imported"
        console.print(Text(f"{action} {transcript.harness} history · {result['messages']} messages. "
                           f"Open it with /resume {result['session_id']}."))
        return True

    @command(
        "resume",
        options=("--pending", "legacy"),
        help=(
            "List or reopen conversations\n"
            "/resume           Browse recorded workspace conversations or list legacy sessions\n"
            "/resume --pending Browse conversations with an unfinished turn\n"
            "/resume ID        Reopen a recorded workspace conversation by its session ID\n"
            "/resume legacy ID Copy a legacy conversation and open it in recorded Lite\n"
            "/resume N         Pick a session by index in a legacy REPL"
        ),
    )
    async def _cmd_resume(self, args: str) -> bool:
        """Reopen a recorded parent or reattach a legacy REPL."""
        parts = args.split(maxsplit=1)
        if len(parts) == 2 and parts[0] == "legacy":
            return await self._resume_legacy(parts[1])
        if parts[:1] == ["--pending"]:
            return await self._cmd_sessions(args)
        recorded = (
            getattr(self.session, "browses_recorded_conversations", False) is True
            or getattr(self.session, "_record_coding_turns", False) is True
        )
        if not args and recorded:
            return await self._cmd_sessions("")
        if args and (recorded or not args.isdigit()):
            from wairu.sessions.journal import default_journal
            from wairu.sessions.session_history import UnknownRecordedSession, select_session

            try:
                selection = await asyncio.to_thread(
                    select_session, default_journal(), str(Path.cwd().resolve()), args.strip(),
                )
                self.session.select_conversation(selection)
            except UnknownRecordedSession as exc:
                if recorded:
                    console.print(Text(str(exc), style="yellow"))
                    return True
            except (OSError, ValueError, sqlite3.Error) as exc:
                console.print(Text(str(exc), style="yellow"))
                return True
            else:
                return False
        llmcore = getattr(self.session, "_llmcore", None)
        if llmcore is None:
            console.print("[yellow]llmcore not available — cannot list sessions[/yellow]")
            return True
        if not args:
            return await self._list_resume_sessions(llmcore)
        return await self._pick_resume_session(llmcore, args.strip())

    async def _resume_legacy(self, source: str) -> bool:
        from llmcore.exceptions import LLMCoreError

        from wairu.sessions.journal import default_journal
        from wairu.sessions.legacy_session import migrate_legacy_session
        from wairu.sessions.session_history import select_session
        if (client := getattr(self.session, "_llmcore", None)) is None:
            console.print("The configured llmcore session store is unavailable.")
            return True
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        try:
            self.session.check_conversation_switch()
            imported = await migrate_legacy_session(client, journal, workspace, source.strip())
            selection = await asyncio.to_thread(select_session, journal, workspace, imported["session_id"])
            self.session.select_conversation(selection)
        except LLMCoreError:
            console.print("Could not access the legacy conversation in the configured session store.")
            return True
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        return False

    @command("recovery", options=("draft", "pick", "route", "skip-hook"),
             help="Inspect the pending turn and spending holds. /recovery pick opens actions. "
                  "/recovery route reviews a model change for a restorable first prompt. "
                  "/recovery draft TURN_ID restores the archived prompt and any saved images. "
                  "/recovery skip-hook CURSOR [--resume] keeps an interrupted hook outcome unknown.")
    async def _cmd_recovery(self, args: str) -> bool:
        return await self._run_recovery_command("recovery", args)

    @command("retry-provider", options=("--retry-read-timeout", "--resume"),
             help="Authorize one resend with /retry-provider CURSOR [--retry-read-timeout SECONDS] [--resume] from /recovery")
    async def _cmd_retry_provider(self, args: str) -> bool:
        return await self._run_recovery_command("retry-provider", args)

    @command("resolve-mcp", help="Attach an observed result. /resolve-mcp TURN_ID EFFECT CURSOR RESULT_FILE")
    async def _cmd_resolve_mcp(self, args: str) -> bool:
        return await self._run_recovery_command("resolve-mcp", args)

    @command("resolve-shell", options=("--unknown",),
             help='Settle a shell outcome. /resolve-shell TURN_ID EFFECT CURSOR [RESULT_FILE|--unknown "REASON"]')
    async def _cmd_resolve_shell(self, args: str) -> bool:
        return await self._run_recovery_command("resolve-shell", args)

    @command("resume-turn", options=("--retry-provider-at",), help="Reopen the pending recorded turn in this terminal")
    async def _cmd_resume_turn(self, args: str) -> bool:
        return await self._run_recovery_command("resume-turn", args)

    @command("archive-review", help="Review the verified prefix and effects of an interrupted turn")
    async def _cmd_archive_review(self, args: str) -> bool:
        return await self._run_recovery_command("archive-review", args)

    @command("archive", help="Continue from the verified prefix with /archive CURSOR from /archive-review")
    async def _cmd_archive(self, args: str) -> bool:
        return await self._run_recovery_command("archive", args)

    async def _run_recovery_command(self, name: str, args: str) -> bool:
        try:
            report = await self.session.turn_recovery.command(name, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        if report is None:
            return False
        console.print(Text(_escape_terminal_controls(report)))
        return True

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

    @command(
        "council",
        options=("ask", "audit", "audits", "ballots", "compare", "diff", "discuss", "history", "history --workspace", "index-search", "index-search-revoke", "inspect",
                 "list", "memo", "pause", "plan", "poll", "polls", "presets", "preview-memory", "rank",
                 "reads", "requests", "resume", "retry-ballots", "review", "roles", "roles --personas", "run", "show", "sources", "timeline",
                 "tool", "tool off", "tool on", "tool status", "usage", "watch",
                 "workgroup", "workgroups"),
        help=("Consult selected models and inspect recorded decisions. Use /council for options.\n"
              "In AVUI, press F3 to use the chat draft as the question.\n"
              "/council ask QUESTION    Start a draft in AVUI\n"
              "/council ask --question TEXT --option TEXT --option TEXT --roster-from ID|latest\n"
              "    Review a fresh vote with a saved roster. latest is scoped to this conversation.\n"
              "/council ask --question TEXT [--option TEXT ...] [--preset NAME] [--budget ID]\n"
              "  --cite SEAT=PATH:FIRST-LAST grants a file passage. --require-citations requires a verified quote.\n"
              "    Use --swarm-evidence BATCH [--member N[@GENERATION] ...] or --finding BATCH:N@GENERATION for blind evidence.\n"
              "/council ask --finding BATCH:N@GENERATION    Choose the finding before writing the question\n"
              "/council ask --worktree ID [--verification SEQ]     Review the committed diff and verifier results\n"
              "Use --question-file PATH to read a written brief.\n"
              "/council history [--workspace]    Browse sealed decisions\n"
              "/council ballots ID [SEAT] [--round N]    Inspect a sealed round's ballots\n"
              "/council retry-ballots ID --replace SEAT=INSTANCE:MODEL --preview    Review a selective ballot retry\n"
              "/council audit ID SEAT --reviewer INSTANCE:MODEL    Review one ballot against cited sources\n"
              "/council audits ID [--round N] [--seat NAME]    Find saved ballot audits\n"
              "/council compare ID[@ROUND] ID[@ROUND] [MORE...]    Compare recorded decisions\n"
              "/council rank ID    Review and rank independent first-round ballots\n"
              "/council tool on PRESET --budget ID    Let the assistant consult a named Council\n"
              "/council preview-memory PRESET 'QUESTION'    Inspect a trained seat's private lesson selection\n"
              "/council tool [status|off]    Read or revoke the current admission\n"
              "/council watch ID    Read current seat and provider activity"),
    )
    async def _cmd_council(self, args: str) -> bool:
        from wairu.cli.commands.council import council_command

        try:
            callback = getattr(self.session, "stage_next_prompt", None)
            message = await council_command(self.session, args, on_discussion=callback)
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = f"Council command failed. {exc}"
        console.print(message, markup=False, highlight=False)
        return True

    @command(
        "trace", options=("ancestry", "body", "capture", "capture on", "capture http", "capture context", "capture off", "capture default",
                          "checkpoint", "context", "context latest", "diff", "effect", "explain", "find", "generation", "http", "http latest", "inputs",
                          "latest", "loops", "metrics", "metrics --recent", "note", "notes", "open", "queries", "recent", "retention",
                          "timeline", "timing", "tools", "wire-diff", "wire-response", "wire-size", "wire-tools"),
        help=("Inspect private or shareable traces\n"
              "/trace                             Inspect the pending or newest turn from the journal\n"
              "/trace capture [on|http|context|off|default]    Configure capture for upcoming turns\n"
              "/trace timeline [--turn TURN_ID]   Open a recorded turn and its linked captures\n"
              "/trace FILE                        Show the trace\n"
              "/trace timing FILE|latest          Break down observed elapsed time\n"
              "/trace metrics FILE [FILE ...] or /trace metrics --recent [--limit N]    Compare timing and outcomes\n"
              "/trace http FILE ATTEMPT or /trace http latest [ATTEMPT]    Show HTTP exchanges\n"
              "/trace recent                      List captures for this conversation\n"
              "/trace latest                      Open the most recent capture\n"
              "/trace open CAPTURE_ID             Open a capture from the list\n"
              "/trace diff FILE LEFT RIGHT [--against OTHER_FILE]    Compare prepared inputs\n"
              "/trace wire-diff FILE ATTEMPT.EXCHANGE ATTEMPT.EXCHANGE [--against OTHER_FILE]    Compare retained requests\n"
              "/trace wire-response FILE ATTEMPT.EXCHANGE [--host]    Inspect the reply and linked host attempt\n"
              "/trace generation FILE ATTEMPT.EXCHANGE    Inspect retained OpenRouter generation evidence\n"
              "/trace wire-size FILE ATTEMPT.EXCHANGE    Measure the retained request by component\n"
              "/trace wire-tools FILE ATTEMPT.EXCHANGE    Inspect the retained catalog and tool pairs\n"
              "/trace retention FILE [ATTEMPT]    Audit private HTTP body retention\n"
              "/trace context FILE|latest         Track context and prompt size across attempts\n"
              "/trace explain FILE [CALL]                     Follow a tool call and its receipts\n"
              "/trace loops [FILE | --turn ID]     Inspect repeated tools and saved stalls\n"
              "/trace find FILE [FILE ...] --where CONDITION   Search captured attempts\n"
              "/trace find --recent [--where CONDITION]        Search this conversation's captures\n"
              "/trace find --where CONDITION --save NAME      Save a workspace predicate\n"
              "/trace queries [--forget NAME]                  List or remove predicates\n"
              "/trace tools FILE [ATTEMPT]          Inspect tool declarations and changes\n"
              "/trace inputs FILE ATTEMPT [--sources]   Inspect Council inputs and verify local admission\n"
              "/trace note FILE ATTEMPT CLAIM       Save a private note\n"
              "  --claim-file PATH  --subject TEXT  --hypothesis  --counterexample TEXT  --evidence ATTEMPT\n"
              "/trace notes FILE [ATTEMPT]          List verified notes\n"
              "/trace checkpoint FILE NOTE          Inspect a note's saved attempt"),
    )
    async def _cmd_trace(self, args: str) -> bool:
        from wairu.sessions.trace import inspect_trace_command
        from wairu.sessions.trace_capture import interactive_trace_capture
        from wairu.sessions.trace_catalog import RecordedTrace, conversation_trace

        try:
            if message := interactive_trace_capture(self.session, args):
                console.print(message, markup=False, highlight=False)
                return True
            conversation = getattr(self.session, "session_id", None)
            result = await asyncio.to_thread(
                conversation_trace, args, conversation, latest=getattr(self.session, "latest_darwin_trace", None),
            )
            if isinstance(result, RecordedTrace):
                result = await asyncio.to_thread(result.show)
            elif result is None:
                result = await asyncio.to_thread(inspect_trace_command, args, conversation=conversation)
            console.print(result, markup=False, highlight=False)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(str(exc), markup=False, highlight=False)
        return True

    @command("search", options=("--collection", "--generation", "--open-receipt", "--path", "--strategy", "--top"),
             help=("Search verified workspace code. /search QUERY [--path PATH] [--strategy STRATEGY] "
                   "[--collection NAME] [--generation ID] [--top N]\n"
                   "A path narrows live text search. Use --strategy regex for a regular expression.\n"
                   "/search --open-receipt PATH [--expect DIGEST]    Reopen a saved search receipt.\n"
                   "In AVUI, F2 browses keyword indexes and F3 saves the displayed search receipt."))
    async def _cmd_search(self, args: str) -> bool:
        from wairu.repl.code_search import format_workspace_search, search_workspace

        try:
            report = await search_workspace(self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            text = str(exc)
        else:
            text = format_workspace_search(report)
        console.print(_escape_terminal_controls(text), markup=False, highlight=False)
        return True

    @command(
        "lsp",
        options=("definition", "diagnostics", "hover", "implementation", "references", "symbols", "--expected-revision"),
        help=("Query the configured language server for a workspace file.\n"
              "/lsp {definition|references|implementation|hover} PATH LINE CHARACTER\n"
              "/lsp {symbols|diagnostics} PATH\n"
              "Positions are one-based, with UTF-16 characters. AVUI can quote a result into the draft."),
    )
    async def _cmd_lsp(self, args: str) -> bool:
        from wairu.repl.lsp_commands import format_navigation, navigate

        try:
            text = format_navigation(await navigate(self.session, args))
        except (OSError, ValueError) as exc:
            text = str(exc)
        console.print(_escape_terminal_controls(text), markup=False, highlight=False)
        return True

    @command(
        "context", options=("--route", "--text", "--track", "--recovery", "preset", "preset list", "preset save", "preset show",
                            "preset use", "preset delete"),
        help=("Show the last context, preview with /context [--route INSTANCE:MODEL ...] [--text] [--track] DRAFT, "
              "or inspect saved decisions with /context --recovery [TURN_ID]\n"
              "/context preset [list]\n"
              "/context preset save NAME PATH[#L1-L12] [PATH …]\n"
              "/context preset show NAME | use NAME [PROMPT] | delete NAME"),
    )
    async def _cmd_context(self, args: str) -> bool:
        from llmcore.exceptions import LLMCoreError

        try:
            fields = args.split(maxsplit=1)
            if fields and fields[0].casefold() == "preset":
                from wairu.repl.context_presets import PresetDraft, context_preset_command

                message = await context_preset_command(self.session, fields[1] if len(fields) > 1 else "")
                if isinstance(message, PresetDraft):
                    if not self.session.can_edit_terminal_draft:
                        raise ValueError("Open an interactive Wairu terminal to stage a context preset")
                    self.session.stage_next_prompt(message.text)
                    message = f"Context preset {message.name} added to the draft. Press Enter to send."
            else:
                message = await self.session.inspect_context(args)
        except (LLMCoreError, OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command(
        "plan", options=("accept", "off", "on", "revise", "show"),
        help=(
            "Start, review or leave a recorded session plan\n"
            "/plan on | /plan show | /plan off\n"
            "/plan accept REVISION DIGEST\n"
            "/plan revise REVISION DIGEST FEEDBACK\n"
            "Use /plan off to leave an unaccepted plan."
        ),
    )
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

    @command("index", options=("--keyword-only", "list", "list --collection", "list --limit", "list --before"),
             help=("Rebuild with /index [DIRECTORY] [--keyword-only]\n"
                   "Browse retained generations with /index list [--collection NAME] [--limit N] [--before SEQUENCE]"))
    async def _cmd_index(self, args: str) -> bool:
        import shlex

        from wairu.sessions.code_index_job import prepare_index_request, start_index_job

        try:
            paths = shlex.split(args)
            if paths and paths[0].casefold() == "list":
                from wairu.repl.code_search import list_workspace_indexes

                message = await list_workspace_indexes(self.session, paths[1:])
                console.print(message, markup=False, highlight=False)
                return True
            keyword_only = "--keyword-only" in paths
            if keyword_only:
                paths.remove("--keyword-only")
            if len(paths) > 1 or "--keyword-only" in paths:
                raise ValueError("Use /index [DIRECTORY] [--keyword-only]. Quote paths with spaces.")
            request = await asyncio.to_thread(
                prepare_index_request, self.session.config_path, paths[0] if paths else "",
                keyword_only=keyword_only,
            )
            job = await asyncio.to_thread(start_index_job, request, owner=self.session.session_id)
            message = f"Code index job {job['job_id']}. Use /jobs read {job['job_id']} for output."
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("shell", help="Open a local terminal or run one command. /shell [COMMAND] (shortcut: ![COMMAND]).")
    async def _cmd_shell(self, args: str) -> bool:
        from wairu.host.job_access import LocalJobAccess
        from wairu.sessions.journal import default_journal
        from wairu.sessions.process_jobs import ProcessJobs

        try:
            if not args.strip() and getattr(self.session, "_ui", None) is not None:
                raise ValueError("Open /shell in the AVUI or classic terminal.")
            jobs = LocalJobAccess(ProcessJobs(default_journal(), Path.cwd(), self.session.session_id))
            job = await jobs.start_shell(args, self.session._config)
            job_id = job["job_id"]
            if job.get("terminal") == "pty":
                from wairu.sessions.job_terminal import attach_terminal

                console.print(f"Interactive shell {job_id}. Use /jobs attach {job_id} to return.", markup=False)
                await attach_terminal(jobs.store, job_id)
                return True
            message = f"Started shell job {job_id}. Use /jobs read {job_id} [stdout|stderr] for output."
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("jobs", options=("attach", "detach", "read", "stop"),
             help="List jobs or use /jobs read ID [stdout|stderr] [OFFSET], /jobs attach ID [OFFSET], "
                  "/jobs stop ID or /jobs detach ID")
    async def _cmd_jobs(self, args: str) -> bool:
        from wairu.host.job_access import LocalJobAccess, run_job_command
        from wairu.sessions.journal import default_journal
        from wairu.sessions.process_jobs import ProcessJobs

        jobs = ProcessJobs(default_journal(), Path.cwd(), self.session.session_id)
        try:
            fields = args.split()
            if fields[:1] == ["attach"]:
                if len(fields) not in (2, 3):
                    raise ValueError("Use /jobs attach ID [OFFSET]")
                if os.name != "posix" or getattr(self.session, "_ui", None) is not None:
                    raise ValueError("Use /jobs attach in the AVUI or classic POSIX terminal.")
                from wairu.sessions.job_terminal import attach_terminal

                await attach_terminal(jobs, fields[1], int(fields[2]) if len(fields) == 3 else 0)
                return True
            message = await run_job_command(LocalJobAccess(jobs), fields)
        except (ValueError, OSError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("tasks", aliases=("task",), options=("reviews", "reviews --before"),
             help="Browse jobs and swarm workers. /tasks reviews [--before CURSOR] lists saved background reviews.")
    async def _cmd_tasks(self, args: str) -> bool:
        from wairu.sessions.swarm_job_notices import format_review_history, parse_review_history_args
        from wairu.sessions.tasks import ConversationTasks, format_tasks

        try:
            fields = args.casefold().split()
            before = parse_review_history_args(fields) if fields else None
            store = ConversationTasks.for_session(self.session)
            if fields:
                message = format_review_history(await asyncio.to_thread(store.jobs.review_history, before))
            else:
                message = format_tasks(await asyncio.to_thread(store.rows))
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("queue", options=("add", "edit", "list", "manage", "move", "pause", "remove", "resume"),
             help="Manage waiting follow-ups. /queue [list|manage|add TEXT|pause|resume|remove ID|move ID POSITION|edit ID [TEXT]]. "
                  "In AVUI, /queue manage opens the queue and /queue edit ID opens the editor.")
    async def _cmd_queue(self, args: str) -> bool:
        from uuid import uuid4

        from wairu.sessions.followups import format_followups, parse_queue_command

        try:
            action, identifier, value = parse_queue_command(args)
            if action == "manage":
                raise ValueError("Use /queue manage in AVUI.")
            queue = self.session.recorded_followup_queue()
            if queue is None:
                raise ValueError("Use Darwin or recorded Lite to run saved follow-ups.")
            if action == "edit" and value is None:
                raise ValueError("Use /queue edit ID TEXT here, or open the editor in AVUI.")
            if action == "add":
                images = self.session.staged_images
                entries = await asyncio.to_thread(queue.add, uuid4().hex, value, images)
                if images:
                    self.session.release_staged_images(images)
            else:
                entries = await asyncio.to_thread(queue.update, action, identifier, value)
            message = format_followups(entries, held=not entries and await asyncio.to_thread(queue.held))
        except (OSError, ValueError, sqlite3.Error) as exc:
            message = str(exc)
        console.print(message, markup=False, highlight=False)
        return True

    @command("cancel", help="Stop the active turn in the owning AVUI terminal and pause waiting follow-ups. /cancel")
    def _cmd_cancel(self, args: str) -> bool:
        console.print("Use /cancel in the owning or attached AVUI terminal while a turn runs.")
        return True

    @command("editor", options=("auto",), help="Choose the editor launched by Ctrl+G in AVUI. /editor [COMMAND|auto]")
    def _cmd_editor(self, args: str) -> bool:
        console.print("Use /editor in AVUI to choose the editor for that terminal.")
        return True

    @command("open", help="Open a workspace file in the local AVUI editor. /open PATH [LINE]")
    def _cmd_open(self, args: str) -> bool:
        console.print("Use /open PATH [LINE] in the owning AVUI terminal.")
        return True

    @command("attach", help="Stage image files and insert workspace references in AVUI. /attach PATH [PATH …]")
    def _cmd_attach(self, args: str) -> bool:
        console.print("Use /attach PATH [PATH …] in the owning AVUI terminal.")
        return True

    @command("quote", help="Stage numbered workspace lines in an unsent AVUI draft. /quote PATH FIRST [LAST]")
    def _cmd_quote(self, args: str) -> bool:
        console.print("Use /quote PATH FIRST [LAST] in the owning AVUI terminal.")
        return True

    @command("draft", options=("drop", "list", "restore", "save"),
             help=("Park a chat draft and its images locally. Alt+Z prepares the save.\n"
                   "/draft [list [QUERY]] | /draft save NAME TEXT | /draft restore NAME | /draft drop NAME\n"
                   "Use - to generate a name. Restoration edits the composer. Enter sends separately."))
    async def _cmd_draft(self, args: str) -> bool:
        from wairu.sessions.saved_drafts import SavedDraft

        if not self.session.can_edit_terminal_draft:
            console.print("Use /draft in an owning terminal.")
            return True
        try:
            result = await self.session.manage_saved_draft(args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if args.lstrip().casefold().startswith("save "):
                self.session.stage_next_prompt(f"/draft {args}")
            message = str(exc)
        else:
            message = result
            if isinstance(result, SavedDraft):
                self.session.stage_next_prompt(result.text)
                self.session.append_prepared_draft_images(result.images)
                message = f"Restored draft {result.name} · Enter sends"
        console.print(message, markup=False, highlight=False)
        return True

    @command("dictate", help="Transcribe a workspace recording into an unsent draft. /dictate PATH")
    async def _cmd_dictate(self, args: str) -> bool:
        from wairu.host.job_access import plain_output

        if not self.session.can_edit_terminal_draft:
            console.print("Use /dictate PATH in an interactive terminal.")
            return True
        try:
            draft = await self.session.prepare_dictation(args)
        except (OSError, ValueError) as exc:
            self.session.stage_next_prompt(f"/dictate {args}".rstrip())
            console.print(plain_output(str(exc)), markup=False, highlight=False)
        else:
            self.session.stage_next_prompt(draft)
            console.print("Transcript added to draft. Press Enter to send.")
        return True

    @command("steer", help="Guide a recorded turn at its next model boundary. /steer TEXT or Ctrl+S in AVUI")
    def _cmd_steer(self, args: str) -> bool:
        console.print("Use /steer TEXT in the owning or attached AVUI terminal when the turn accepts steering.")
        return True

    @command("init", help="Analyze this checkout and create or update its AGENTS.md through the normal edit review")
    async def _cmd_init(self, args: str) -> bool:
        from wairu.workspace_instructions import instruction_scope

        if args.strip():
            console.print("Use /init to analyze the current checkout.")
        elif self.session.needs_model_selection:
            console.print("Choose a model with /model before running /init.")
        else:
            root, _ = await asyncio.to_thread(instruction_scope, Path.cwd())
            prompt = self.session._require_grimoire_runtime().render(
                "wairu/repl/init_project", target=json.dumps(str(root / "AGENTS.md"), ensure_ascii=False),
            )
            await self.session._chat("/init", model_prompt=prompt)
        return True

    @command(
        "review", options=("--budget", "--change-path", "--compare-models", "--focus", "--model", "--preset",
                           "--staged", "--stream", "--unstaged", "--watch"),
        help=("Review the complete tracked Git change. AVUI opens a draft with the captured patch.\n"
              "/review [BASE|BASE..HEAD|BASE...HEAD] [--staged|--unstaged] [--change-path PATH ...] [--focus TEXT]\n"
              "Defaults to worktree changes against HEAD. BASE...HEAD compares the merge base to HEAD. "
              "Use --compare-models and repeat --model INSTANCE:MODEL "
              "to send the same patch to independent reviewers."),
    )
    async def _cmd_review(self, args: str) -> bool:
        from wairu.repl.swarm_launch import operator_swarm_command, review_launch_arguments

        try:
            report = await operator_swarm_command(self.session, "launch", review_launch_arguments(args))
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text(report))
        return True

    @command(
        "participants",
        options=("ask", "deliver", "discuss", "discussion", "discussions", "history", "invite", "leave", "list", "memory",
                 "personas", "resume", "resume-discussion", "review", "skip-discussion-slot", "stop-discussion",
                 "suspend", "use"),
        help=("Invite and address read-only personas in this conversation.\n"
              "/participants personas    List conversation personas\n"
              "/participants invite NAME persona:ID --route INSTANCE:MODEL --budget ID [--memory SPACE_ID [--share-lesson LESSON_ID@REV ...]]\n"
              "@NAME [--deliver] [--reply-to REPLY_ID] QUESTION    Ask an invited persona for advice\n"
              "@NAME --cite-dialogue TURN@SEQ[:FIRST-LAST] QUESTION    Grant exact lines from a saved exchange\n"
              "/participants history [@NAME]    Reopen attributed replies\n"
              "/participants use [--with-sources] REPLY_ID[,REPLY_ID...] QUESTION    Use advice in a read-only assistant turn\n"
              "/participants use --edit PATH [--edit PATH ...] [--with-sources] REPLY_ID[,REPLY_ID...] QUESTION    Review patches to selected files\n"
              "/participants use [--edit PATH ...] --live [--with-sources] QUESTION    Accept advice during the turn\n"
              "/participants use --consult @NAME [--consult @NAME ...] --live QUESTION    Let the assistant ask selected personas\n"
              "/participants review @NAME [--veto]    Review the pending scoped patch with a persona\n"
              "/participants deliver REPLY_ID[,REPLY_ID...]    Send saved advice to the active live turn\n"
              "/participants discuss [--deliver] @NAME,@NAME ROUNDS QUESTION    Discuss a bounded topic\n"
              "/participants discussions | discussion ID    Inspect saved discussion progress\n"
              "/participants resume-discussion ID | stop-discussion ID    Control a saved discussion\n"
              "/participants skip-discussion-slot ID REQUEST_ID    Close an uncertain discussion slot without resending it\n"
              "/participants memory help    Manage private lessons across sessions\n"
              "/participants suspend @NAME | resume @NAME    Pause or restore an invitation under its original limits\n"
              "/participants leave @NAME    Close an invitation"),
    )
    async def _cmd_participants(self, args: str) -> bool:
        from wairu.repl.participants import participants_command

        try:
            response = await participants_command(self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            if response is not None:
                console.print(Text(_escape_terminal_controls(response)))
        return True

    @command(
        "swarm",
        help=(
            "Review with parallel workers. In AVUI, /swarm opens the swarm list.\n"
            "/swarm TASK    Enable workers for one conversation turn\n"
            "/swarm launch --manifest PATH [--preset NAME]\n"
            "A manifest can assign managed worktree IDs through member_worktrees.\n"
            "/swarm launch --changes BASE[..HEAD|...HEAD] [--staged|--unstaged] [--change-path PATH ...] [--review FOCUS]\n"
            "  Add --verification ASSIGNMENT/RUN_ID to attach a recorded check to a commit-to-commit review.\n"
            "Add --together to keep the whole patch in one review assignment. /review uses this mode.\n"
            "Add --watch to follow the queued launch and open its roster in AVUI.\n"
            "Use --stream for fresh read-only reviews on direct routes without a workspace budget. "
            "In an eligible AVUI draft, F9 switches between buffered and streaming replies.\n"
            '/swarm launch --task "PROMPT" --task "PROMPT" [--model INSTANCE:MODEL ...] [--role ROLE]\n'
            '/swarm launch --template "Review {{item}}" [--item ITEM ...] [--draft]\n'
            "In AVUI, omit the items to enter them in a draft. F2 then F8 previews the assigned prompt.\n"
            "Use --worktree POSITION=ASSIGNMENT_ID to give a fresh assignment its own managed checkout. Positions start at 1.\n"
            "Repeat --require-edit-path POSITION=PATH to require a verified change to each named file in that checkout.\n"
            "A verifier profile can select a writer check by default. --draft-check POSITION=CHECK overrides it.\n"
            "Use --member-role POSITION=ROLE_ID or POSITION=persona:ID for individual workers. Coding roles require a managed worktree.\n"
            "/swarm launch [--model INSTANCE:MODEL ... | --preset NAME]    Open an AVUI assignment draft\n"
            "For checked findings, add --findings FILE with --require-workspace-read PATH:FIRST-LAST "
            "or --require-read SIDE:PATH:FIRST-LAST for captured Git changes.\n"
            "/swarm launch --reuse BATCH [--budget ID]    Open a fresh AVUI draft from a settled swarm\n"
            "In AVUI, F2 opens the worker list, F6 browses presets, and F5 reloads the selected preset. "
            "In the worker list, use F3 for roles and F4 for managed worktrees.\n"
            "All launch forms accept --member-timeout SECONDS, --budget ID, --code-index COLLECTION[@GENERATION] and --request-id UUID.\n"
            "For direct Lite workers, pass --max-output-tokens N and --reasoning-tokens N to set the request allowance.\n"
            "The AVUI draft also accepts --role ROLE.\n"
            '/swarm follow [--before CURSOR]    Browse saved reviewers\n'
            '/swarm follow WORKER "INSTRUCTION" [--engine lite|darwin] [--require-edit] '
            '[--require-edit-path PATH ...] [--finish-partial] '
            '[--draft-check NAME | --verification RUN_ID [--recheck]] [--member-timeout SECONDS] [--request-id UUID]\n'
            "/swarm retry BATCH --generation G --member N [--member N ...] [--at CURSOR] [--retry-unknown]\n"
            "    Use --restart or --restart-member N for selected background readers with buffered checkpoints.\n"
            "/swarm relaunch BATCH    Start an owned launch whose supervisor never began\n"
            "/swarm status [BATCH]\n"
            "/swarm list [--before BATCH]    List saved batches in this workspace\n"
            "/swarm watch [BATCH|history]    Open the active roster, a saved roster or workspace history in AVUI.\n"
            "F2 opens the active roster. Press m to message, c to stop, or r to retry in an owned saved roster.\n"
            "/swarm usage BATCH [--tree | [--member N] [--generation G]] [--attempts]\n"
            "/swarm timeline BATCH [--member N] [--capture FILE ...]\n"
            "/swarm lineage WORKER [--capture FILE ...] | tree BATCH [--before SEQUENCE]\n"
            "/swarm on [--preset NAME] [--fork] [--peer-messages] [--peer-group ID] [--board ID] [--accept-retries] "
            "[--accept-wakes] [--budget ID] [--guarded-stream] [--nested-reviewers N] [--nested-depth D] [--member-timeout SECONDS] "
            "[--route INSTANCE:MODEL|pool:NAME] [--role ROLE] [--require-reads] [--require-nested-reads] [--max-batches N] "
            "[--worktree ASSIGNMENT] [--worker-engine darwin] [--require-edit ASSIGNMENT] "
            "[--require-edit-path ASSIGNMENT=PATH] "
            "[--draft-check ASSIGNMENT=CHECK] [--code-index COLLECTION[@GENERATION]] | off\n"
            "/swarm pick [ON_OPTIONS]    Choose a foreground worker preset or review role\n"
            "/swarm presets [NAME] | roles [ID]\n"
            "/swarm preview-memory PRESET 'ASSIGNMENT' [--worker NAME]    Inspect private lesson selection\n"
            '/swarm launch [--task "PROMPT"] [--continue-worker WORKER "INSTRUCTION"] [--draft]\n'
            "/swarm stop MEMBER [MEMBER …] | stop all | steer MEMBER TEXT | broadcast TEXT | address WORKER\n"
            "/swarm withdraw GENERATION MEMBER SEQUENCE    Withdraw a queued instruction\n"
            "/swarm pause|continue [BATCH --generation G]    Hold or release provider dispatch\n"
            "/swarm steer-worker WORKER TARGET GENERATION TEXT | wake-worker WORKER TARGET GENERATION TEXT\n"
            "/swarm revoke-peers GENERATION | revoke-peer-group ID | revoke-peer-wake GROUP GRANT\n"
            "/swarm accept REQUEST | activate REQUEST\n"
            "/swarm resume BATCH [--member N] [--generation G] [--at CURSOR] [--retry-unknown]\n"
            "/swarm recover BATCH --generation G [--member N] [--at CURSOR] [--retry-unknown]\n"
            "    For either command, use --restart for every selected reader or --restart-member N for specific selections.\n"
            "/swarm recovery BATCH [--member N ...]    Inspect recovery options and exact commands\n"
            "/swarm settle BATCH --generation G --at SEQ [--member N ...]    Publish saved results offline\n"
            "/swarm withhold BATCH --generation G --at SEQ --member N    Keep the checkout and withhold one saved writer report\n"
            "/swarm assignment BATCH MEMBER [--page N] [--sha256 DIGEST]\n"
            "/swarm brief BATCH [--member N[@GENERATION]] [--focus QUESTION] [--read-bytes N]    Prepare a synthesis draft\n"
            "/swarm find QUERY [--batch BATCH] [--before CURSOR]    Search saved worker findings\n"
            "/swarm research-findings BATCH [--member N] [--json]    Find archived research receipts\n"
            "/swarm result BATCH MEMBER [--generation N] [--receipt SEQ] [--page N]\n"
            "/swarm diff BATCH MEMBER [--generation N] [--receipt SEQ] [--operation N] [--page N]\n"
            "/swarm compare BATCH LEFT RIGHT [--left-page N] [--right-page N]\n"
            "/swarm compare BATCH LEFT RIGHT --metrics    Compare usage and request measurements\n"
            "    Use OTHER_BATCH:MEMBER[@GENERATION] or previous for RIGHT.\n"
            "/swarm commit BATCH MEMBER [--generation N] [--receipt SEQ] [--apply DIGEST]\n"
            "Use MEMBER or MEMBER@GENERATION for each saved report."
        ),
        options=(
            "address", "assignment", "brief", "broadcast", "commit", "compare", "continue", "diff", "find", "follow",
            "launch", "lineage", "list", "off", "on", "pause", "pick", "presets", "preview-memory", "recover", "recovery",
            "relaunch", "research-findings", "result", "resume", "retry", "roles",
            "settle", "status", "steer", "stop", "task", "timeline", "tree", "usage", "watch", "withhold",
        ),
    )
    async def _cmd_swarm(self, args: str) -> bool:
        swarm = getattr(self.session, "_swarm", None)
        choice = args.strip().lower()
        fields = args.strip().split(maxsplit=1)
        if fields and fields[0].casefold() == "pick":
            from prompt_toolkit import PromptSession

            from wairu.repl.swarm_picker import inspect_swarm_choices

            try:
                choices, options = await asyncio.to_thread(
                    inspect_swarm_choices, self.session, fields[1] if len(fields) > 1 else "",
                )
                for index, worker in enumerate(choices, 1):
                    console.print(Text(f"  {index}. {worker.label}" + (" · unavailable" if worker.problem else "")))
                selection = (await PromptSession().prompt_async("Worker (Enter cancels)> ")).strip()
                if not selection:
                    return True
                if not selection.isascii() or not selection.isdecimal() or len(selection) > 6 or not 1 <= int(selection) <= len(choices):
                    raise ValueError("Choose a worker by number.")
                selected = choices[int(selection) - 1]
                arguments = selected.enable_arguments(options)
            except (EOFError, KeyboardInterrupt):
                return True
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(Text(str(exc), style="yellow"))
                return True
            return await self._cmd_swarm(arguments)
        if fields and (
            fields[0].lower() in {
                "assignment", "brief", "commit", "compare", "continue", "diff", "find",
                "launch", "list", "follow", "pause", "preview-memory", "recovery", "relaunch", "research-findings",
                "retry", "result", "settle", "withhold",
            }
            or (len(fields) == 2 and fields[0].lower() == "status")
        ):
            from wairu.repl.swarm_launch import operator_swarm_command

            try:
                text = await operator_swarm_command(self.session, fields[0].lower(), fields[1] if len(fields) == 2 else "")
                console.print(Text(text))
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(Text(str(exc), style="yellow"))
        elif choice.split()[:1] in (["timeline"], ["lineage"], ["tree"], ["usage"]):
            from wairu.sessions.swarm_lineage import (
                format_swarm_lineage,
                inspect_swarm_lineage_command,
            )
            from wairu.sessions.swarm_timeline import (
                format_swarm_timeline,
                inspect_swarm_timeline_command,
            )
            from wairu.sessions.swarm_tree import format_swarm_tree, inspect_swarm_tree_command
            from wairu.sessions.swarm_usage import format_swarm_usage, swarm_usage_command

            try:
                action = choice.split()[0]
                inspect, render = {
                    "lineage": (inspect_swarm_lineage_command, format_swarm_lineage),
                    "timeline": (inspect_swarm_timeline_command, format_swarm_timeline),
                    "tree": (inspect_swarm_tree_command, format_swarm_tree),
                    "usage": (swarm_usage_command, format_swarm_usage),
                }[action]
                report = await asyncio.to_thread(inspect, args.strip()[len(action):])
                console.print(render(report), markup=False, highlight=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] == ["watch"]:
            console.print("Use /swarm watch [BATCH|history] in AVUI or wairu swarm attach BATCH in a second terminal.")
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
                    raise ValueError("Usage: /swarm roles [ROLE_ID|persona:ID]")
                info = await asyncio.to_thread(swarm.inspect_roles, tokens[1] if len(tokens) == 2 else None)
                console.print(json.dumps(info, ensure_ascii=False, indent=2), markup=False, highlight=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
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
        elif choice.split()[:1] == ["withdraw"]:
            from wairu.sessions.swarm_inbox import parse_withdrawal

            try:
                receipt = await swarm.withdraw_active_message(*parse_withdrawal(args.split()[1:]))
                console.print(f"Withdrew message {receipt['sequence']} for member {receipt['member']}.")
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
            from wairu.sessions.swarm_control import format_members_stop, prepare_active_stop

            tokens = choice.split()[1:]
            try:
                receipt = await prepare_active_stop(swarm, tokens)
                console.print(format_members_stop(receipt), markup=False)
            except (ValueError, OSError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False)
        elif choice.split()[:1] in (["accept"], ["activate"]):
            tokens = args.split()
            operation = tokens[0].lower()
            if len(tokens) != 2:
                console.print(f"Usage: /swarm {operation} REQUEST", markup=False)
            elif self.session.active_engine != "lite" and getattr(self.session, "recorded_auto", False) is not True:
                console.print("Local review workers require Lite or recorded Auto.")
            else:
                try:
                    handler = swarm.accept_wake if operation == "activate" else self.session.accept_swarm_retry
                    result = await handler(tokens[1])
                    console.print(json.dumps(result, ensure_ascii=True), markup=False, highlight=False)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    console.print(str(exc), markup=False)
        elif choice.split()[:1] in (["resume"], ["recover"]):
            from wairu.sessions.swarm_retry import parse_retry_options

            tokens = args.split()
            recovering = tokens[0].lower() == "recover"
            automatic = getattr(self.session, "recorded_auto", False) is True
            if len(tokens) < 2:
                generation = "--generation G" if recovering else "[--generation G]"
                console.print(f"Usage: /swarm {tokens[0]} BATCH_ID {generation} [--member N] "
                              "[--at CURSOR] [--retry-unknown | --retry-unknown-member N] "
                              "[--restart | --restart-member N ...]", markup=False)
            elif (self.session.active_engine != "lite" and not automatic
                  and not (recovering and self.session._recorded_darwin_swarm())):
                console.print("Local review workers require /engine lite.")
            else:
                try:
                    options = parse_retry_options(tokens[2:], allow_cursor=True, allow_restart_members=True,
                                                  allow_unknown_members=recovering)
                    pending = None
                    darwin = recovering and self.session.active_engine == "darwin"
                    if recovering and automatic:
                        from wairu.sessions.darwin_recording import find_darwin_recording

                        pending = await self.session._pending_recorded_turn()
                        darwin = bool(pending and await asyncio.to_thread(find_darwin_recording, pending, include_interactive=True))
                    if darwin:
                        from wairu.repl.darwin_recovery import recover_recorded_darwin_swarm

                        result = await recover_recorded_darwin_swarm(self.session, tokens[1], expected_turn=pending, **options)
                        console.print(json.dumps(result, ensure_ascii=True), markup=False, highlight=False)
                    elif recovering:
                        if "generation" not in options:
                            raise ValueError("/swarm recover requires the inspected --generation G")
                        await self.session.recover_recorded_swarm(tokens[1], expected_turn=pending, **options)
                    else:
                        result = await swarm.resume(tokens[1], **options)
                        console.print(json.dumps(result, ensure_ascii=True), markup=False, highlight=False)
                        if error := result.get("error"):
                            console.print(_escape_terminal_controls(error), markup=False, highlight=False)
                        for member in result.get("members", ()):
                            if error := member.get("error"):
                                detail = _escape_terminal_controls(" ".join(error.splitlines()))
                                console.print(f"Member {member['ordinal']}: {detail}", markup=False, highlight=False)
                except (ValueError, OSError, sqlite3.Error) as exc:
                    console.print(str(exc), markup=False)
        elif (choice.split()[:1] == ["on"] and self.session.active_engine != "lite"
              and getattr(self.session, "recorded_auto", False) is not True
              and not self.session._recorded_darwin_swarm()):
            console.print("Local workers require Lite, recorded Auto, or recorded Darwin.")
        else:
            if choice.split()[:1] == ["on"]:
                from wairu.sessions.swarm_member_limits import parse_member_timeout
                from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT, swarm_batch_limit
                from wairu.sessions.swarm_required_paths import worktree_required_path_options
                from wairu.sessions.swarm_routes import canonical_worker_route

                budget_id, allow_fork, allow_peers, accept_retries = None, False, False, False
                accept_wakes = guarded_streams = False
                require_reads = require_nested_reads = False
                peer_group = board = None
                preset_selector = code_index = None
                nested_reviewers = nested_depth = None
                member_timeout = None
                max_batches = None
                worker_engine = None
                routes, roles, worktrees, required_edits = [], [], [], []
                required_path_options = []
                draft_checks = {}
                try:
                    tokens = shlex.split(args)[1:]
                    while tokens:
                        option = tokens.pop(0)
                        if option == "--fork" and not allow_fork:
                            allow_fork = True
                        elif option == "--require-reads" and not require_reads:
                            require_reads = True
                        elif option == "--require-nested-reads" and not require_nested_reads:
                            require_nested_reads = True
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
                        elif option == "--code-index" and code_index is None and tokens and not tokens[0].startswith("-"):
                            code_index = tokens.pop(0)
                        elif option == "--nested-reviewers" and nested_reviewers is None and tokens:
                            nested_reviewers = int(tokens.pop(0))
                        elif option == "--nested-depth" and nested_depth is None and tokens:
                            nested_depth = int(tokens.pop(0))
                        elif option == "--member-timeout" and member_timeout is None and tokens:
                            member_timeout = parse_member_timeout(tokens.pop(0))
                        elif option == "--max-batches" and max_batches is None and tokens:
                            max_batches = swarm_batch_limit(int(tokens.pop(0)))
                        elif option == "--worker-engine" and worker_engine is None and tokens:
                            worker_engine = tokens.pop(0)
                            if worker_engine not in {"lite", "darwin"}:
                                raise ValueError("Choose lite or darwin for --worker-engine.")
                        elif option == "--route" and tokens and not tokens[0].startswith("-"):
                            routes.append(canonical_worker_route(tokens.pop(0)))
                        elif option == "--role" and tokens and not tokens[0].startswith("-"):
                            roles.append(tokens.pop(0))
                        elif option == "--worktree" and tokens and not tokens[0].startswith("-"):
                            worktrees.append(tokens.pop(0))
                        elif option == "--require-edit" and tokens and not tokens[0].startswith("-"):
                            required_edits.append(tokens.pop(0))
                        elif option == "--require-edit-path" and tokens and not tokens[0].startswith("-"):
                            required_path_options.append(tokens.pop(0))
                        elif option.startswith("--require-edit-path="):
                            required_path_options.append(option.partition("=")[2])
                        elif option == "--draft-check" and tokens and not tokens[0].startswith("-"):
                            assignment, _, check = tokens.pop(0).partition("=")
                            if not assignment or not check or assignment in draft_checks:
                                raise ValueError("Use one --draft-check ASSIGNMENT=CHECK per managed worktree.")
                            draft_checks[assignment] = check
                        else:
                            raise ValueError("Unknown or incomplete /swarm on option. See /help swarm.")
                    darwin = self.session.active_engine == "darwin" and self.session._recorded_darwin_swarm()
                    recorded = getattr(self.session, "_record_coding_turns", False) or darwin
                    required_worktree_paths = worktree_required_path_options(required_path_options)
                    if max_batches is None:
                        profile = self.session._wairu_config_section("subagents")
                        max_batches = swarm_batch_limit(profile.get(SWARM_BATCH_LIMIT, 0))
                    if max_batches and not recorded:
                        raise ValueError("Record the parent turn to use a Swarm batch limit.")
                    if darwin and (allow_fork or board):
                        raise ValueError("Swarm history forks and specification boards use the recorded Lite parent.")
                    if (required_edits or required_worktree_paths or draft_checks) and not recorded:
                        raise ValueError("Record the parent turn to bind required edits or draft checks.")
                    if require_reads and not recorded:
                        raise ValueError("Record the parent turn to bind required source ranges.")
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

                    check_pins = None
                    if draft_checks:
                        from wairu.sessions.worktree_verifiers import pin_board_draft_checks, pin_foreground_draft_checks
                        from wairu.sessions.worktrees import Worktrees

                        if draft_checks.keys() - set(worktrees):
                            raise ValueError("Grant each managed worktree before selecting its draft check.")
                        if board and not swarm.dispatcher.supports_board_proposals():
                            raise ValueError("Board draft checks require recorded board proposal support.")
                        pin_checks = pin_board_draft_checks if board else pin_foreground_draft_checks
                        check_pins = await asyncio.to_thread(
                            lambda: pin_checks(Worktrees(swarm.journal, Path.cwd()), draft_checks),
                        )
                    secondary = getattr(self.session, "worker_route", None)
                    if preset or (routes and secondary not in routes):
                        secondary = None
                    await asyncio.to_thread(
                        swarm.set_enabled, True, allow_fork=allow_fork, budget_id=budget_id,
                        **({"max_batches_per_turn": max_batches} if max_batches else {}),
                        **({"worker_default": secondary} if secondary else {}),
                        **({"routes": routes} if routes else {}),
                        **({"roles": roles} if roles else {}),
                        **({"archive_roles": True} if recorded and (roles or preset) else {}),
                        **({"worktree_grants": worktrees} if worktrees else {}),
                        **({"allow_darwin_workers": True} if worker_engine == "darwin" else {}),
                        **({"required_edit_worktrees": required_edits} if required_edits else {}),
                        **({"required_worktree_paths": required_worktree_paths} if required_worktree_paths else {}),
                        **({"require_reads": True} if require_reads else {}),
                        **({("board_draft_checks" if board else "foreground_draft_checks"): check_pins} if check_pins else {}),
                        **({"allow_peers": True} if allow_peers else {}),
                        **({"peer_group": peer_group} if peer_group else {}),
                        **({"task_board": {"id": board, "version": BOARD_PROTOCOL}} if board else {}),
                        **({"task_proposals": PROPOSAL_PROTOCOL} if board and swarm.dispatcher.supports_board_proposals() else {}),
                        **({"accept_attached_retries": True} if accept_retries else {}),
                        **({"accept_worker_wakes": True} if accept_wakes else {}),
                        **({"guarded_streams": True} if guarded_streams else {}),
                        **({"nested_reviewers": nested_reviewers} if nested_reviewers is not None else {}),
                        **({"nested_depth": nested_depth} if nested_depth is not None else {}),
                        **({"nested_read_policy": "required"} if require_nested_reads else {}),
                        **({"member_timeout_seconds": member_timeout} if member_timeout is not None else {}),
                        **({"worker_preset": preset} if preset else {}),
                        **({"code_index": code_index} if code_index is not None else {}),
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
            if getattr(self.session, "recorded_auto", False) is True and self.session._swarm_needs_lite():
                console.print("Auto uses recorded Lite for this Swarm grant.", markup=False)
            if swarm.enabled and getattr(swarm, "guarded_streams", False) is True:
                console.print("Guarded native streaming is enabled for new worker batches.", markup=False)
            if swarm.enabled and getattr(swarm, "require_reads", False) is True:
                console.print("New read-only batches require numbered source evidence for every worker.", markup=False)
            if swarm.enabled and getattr(swarm, "nested_read_policy", None) == "required":
                console.print("Nested review assignments require numbered source ranges for every child.", markup=False)
            if swarm.enabled and getattr(swarm, "darwin_worker_policy", None):
                console.print("Darwin is available for workers with a granted worktree.")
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
            if swarm.enabled and isinstance(collection := getattr(swarm, "code_index", None), str):
                console.print(f"New review batches pin code index {collection}.", markup=False)
            if swarm.enabled and (seconds := getattr(swarm, "member_timeout_seconds", None)) is not None:
                console.print(f"Reviewer time limit {seconds:,} seconds after start.", markup=False)
            console.print(f"Local swarm {'on' if swarm.enabled else 'off'}.")
        return True

    @command("theme", options=THEME_OPTIONS, help=THEME_HELP)
    async def _cmd_theme(self, args: str) -> bool:
        try:
            is_next = getattr(self.session, "next_profile", False) is True
            names = NEXT_THEMES if is_next else THEME_NAMES
            action, persist = parse_theme_command(args, next_profile=is_next)
            path = self.session.config_path
            if persist:
                saved = await asyncio.to_thread(save_theme, path, action, next_profile=is_next)
                text = f"Theme {action} · saved to {saved}"
            elif action in {"pick", "list", "status"}:
                text = f"AVUI theme preference · {profile_theme(path, next_profile=is_next)}"
                if action != "status":
                    text += "\nThemes · " + " · ".join(names) + "\nUse /theme NAME --save to change the preference."
            else:
                text = "Use /theme NAME --save to store a theme for AVUI."
            text += f"\nOpen AVUI to apply the palette.\n{avui_launch_command(path, next_profile=is_next)}"
        except (OSError, ValueError) as exc:
            text = str(exc)
        console.print(Text(_escape_terminal_controls(text)), soft_wrap=True)
        return True

    @command("settings", options=("--disk", "--diff"),
             help="Inspect session route and effective settings. /settings [--disk|--diff] [KEY]")
    async def _cmd_settings(self, args: str) -> bool:
        from rich.text import Text

        from wairu.repl.settings import inspect_settings

        try:
            inspection, key = await inspect_settings(self.session, args)
            body = inspection.detail(key) if key else f"{inspection.overview()}\n\nSections  {inspection.sections()}"
        except ValueError as exc:
            console.print(Text(str(exc)))
        else:
            console.print(Text(f"{inspection.title}\n\n{body}"))
        return True

    @command("reload", help="Reload the profile and reopen this conversation in the same terminal")
    async def _cmd_reload(self, args: str) -> bool:
        if args.strip():
            console.print("Use /reload to apply the profile to this conversation.")
            return True
        try:
            await self.session.start_fresh_conversation(reloading=True)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(str(exc), style="yellow"))
            return True
        return False

    @command(
        "config",
        options=("reload", "snapshot", "snapshot wairu"),
        help="Apply MCP profile edits with /config reload\n/config snapshot [KEY]    Show this session's loaded file settings",
    )
    async def _cmd_config(self, args: str) -> bool:
        from rich.text import Text

        stripped = args.strip()
        if stripped == "snapshot" or stripped.startswith("snapshot "):
            key = stripped[len("snapshot"):].strip()
            snapshot = self.session._config_snapshot
            if snapshot is None:
                console.print("Active session file settings are unavailable in this session.")
                return True
            try:
                from wairu.config.snapshot import session_snapshot_text

                text = session_snapshot_text(snapshot, key)
            except ValueError as exc:
                console.print(Text(str(exc)))
                return True
            console.print(Text(text))
            return True
        if stripped != "reload":
            console.print("Usage: /config reload  or  /config snapshot [DOTTED_KEY]")
            return True
        try:
            console.print(Text(await self.session.reload_configuration()))
        except ValueError as exc:
            console.print(Text(str(exc)))
        return True

    @command("mcp", options=MCP_OPTIONS, help=MCP_HELP)
    async def _cmd_mcp(self, args: str) -> bool:
        from wairu.repl.mcp_commands import mcp_report

        try:
            report = await mcp_report(self.session, args)
        except (LookupError, OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text(_escape_terminal_controls(report)), soft_wrap=True)
        return True

    @command(
        "artifacts",
        options=("--before", "decision", "decision --before", "media", "media --before", "research", "research --before"),
        help=(
            "Browse retained decisions, media, and research in this workspace\n"
            "/artifacts [decision|media|research] [--before CURSOR]    List recent catalogs\n"
            "/artifacts KIND CATALOG [ARTIFACT [OFFSET]]    Open a catalog or read verified bytes"
        ),
    )
    async def _cmd_artifacts(self, args: str) -> bool:
        from wairu.repl.artifact_commands import artifact_command_report, parse_artifact_command

        try:
            report = await artifact_command_report(*parse_artifact_command(args))
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"), soft_wrap=True)
        else:
            console.print(Text(_escape_terminal_controls(report)), soft_wrap=True)
        return True

    @command("schedule", options=SCHEDULE_OPTIONS, help=SCHEDULE_HELP)
    async def _cmd_schedule(self, args: str) -> bool:
        from wairu.repl.schedule_commands import local_schedule_command

        try:
            report = await local_schedule_command(args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"), soft_wrap=True)
        else:
            console.print(Text(_escape_terminal_controls(report)), soft_wrap=True)
        return True

    @command(
        "findings", options=("run", "show"),
        help=("Run a source-checked review on recorded Darwin and inspect its report\n"
              "/findings run MANIFEST [--from-swarm|--no-from-swarm|--swarm-only] [--repairs N] -- PROMPT\n"
              "/findings show [TURN_ID]    Recheck the original citations and show their receipts"),
    )
    async def _cmd_findings(self, args: str) -> bool:
        from wairu.host.job_access import plain_output
        from wairu.repl.findings_commands import RUN_USAGE, SHOW_USAGE, inspect_findings, prepare_findings_request
        from wairu.sessions.session_redaction import redact_known_secrets

        parts = args.split(maxsplit=1)
        action = parts[0].casefold() if parts else "show"
        arguments = parts[1] if len(parts) == 2 else ""
        try:
            if action == "run":
                prompt, contract = await asyncio.to_thread(prepare_findings_request, self.session, arguments)
                await self.session._chat(prompt, darwin_findings=contract)
            elif action == "show":
                fields = arguments.split()
                if len(fields) > 1:
                    raise ValueError(SHOW_USAGE)
                report = await asyncio.to_thread(inspect_findings, self.session.session_id, fields[0] if fields else None)
                console.print(Text(plain_output(redact_known_secrets(report))))
            else:
                raise ValueError(f"{RUN_USAGE} {SHOW_USAGE}")
        except (ValueError, OSError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"))
        return True

    @command(
        "tools",
        options=("all", "checks", "checks pick", "explain", "limit", "limit default", "live", "output", "receipt", "saved",
                 "schema-budget", "schema-budget default", "search", "sources"),
        help=(
            "Inspect the session tool catalog and explain availability\n"
            "/tools all             Include persona-blocked tools\n"
            "/tools checks [TURN [CALL_NUMBER]]    Inspect recorded shell exits and output\n"
            "/tools checks pick [TURN]             Browse exact shell results and retained output in AVUI\n"
            "/tools explain TOOL    Show origin, exposure, and approval policy\n"
            "/tools limit [N|default]    Set the tool-round limit for new Lite turns. Zero disables tools.\n"
            "/tools live [stdout|stderr]    Follow the approved local shell command in AVUI\n"
            "/tools output [TURN [ARTIFACT [OFFSET]]]    Browse or read verified retained output\n"
            "/tools receipt NUMBER [--turn TURN_ID] [--output]    Open one exact result and its timings\n"
            "/tools saved [TURN [ATTEMPT_SEQUENCE]]    Reopen a tool inventory and provider outcomes\n"
            "/tools schema-budget [TOKENS|default]    Limit estimated tool schema tokens for new Lite turns\n"
            "/tools search TERMS    Search names, sources, and descriptions\n"
            "/tools sources [SOURCE]    Show readiness or one integration's details"
        ),
    )
    async def _cmd_tools(self, args: str) -> bool:
        from wairu.repl.tool_inventory import inventory_report

        try:
            parts = args.split(maxsplit=1)
            if parts and parts[0].casefold() == "limit":
                report = self._tool_limit_report(parts[1].strip() if len(parts) == 2 else "")
            elif parts and parts[0].casefold() == "schema-budget":
                report = self._tool_schema_budget_report(parts[1].strip() if len(parts) == 2 else "")
            elif parts and parts[0].casefold() == "live":
                raise ValueError("Use /tools live in AVUI during an approved local shell command.")
            elif parts and parts[0].casefold() == "output":
                from wairu.sessions.turn_checks import tool_output_report

                report = await tool_output_report(self.session.session_id, parts[1] if len(parts) == 2 else "")
            else:
                report = await asyncio.to_thread(inventory_report, self.session, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"), soft_wrap=True)
        else:
            console.print(Text(_escape_terminal_controls(report)), soft_wrap=True)
        return True

    def _tool_limit_report(self, value: str) -> str:
        if value.casefold() == "default":
            self.session.set_tool_round_limit(None)
        elif value:
            if not value.isdecimal():
                raise ValueError("Use /tools limit [N|default] with a non-negative integer.")
            self.session.set_tool_round_limit(int(value))
        limit = self.session.tool_round_limit
        dispatcher = self.session._tool_dispatcher
        if dispatcher is not None and not dispatcher.coding_loop:
            limit = min(limit, 1)
        return f"Tool rounds per new Lite turn · {limit}"

    def _tool_schema_budget_report(self, value: str) -> str:
        if value.casefold() == "default":
            self.session.set_tool_schema_budget(None)
        elif value:
            if not value.isdecimal():
                raise ValueError("Use /tools schema-budget [TOKENS|default] with a non-negative integer.")
            self.session.set_tool_schema_budget(int(value))
        budget = self.session.tool_schema_budget
        label = f"{budget} estimated tokens" if budget else "off"
        return f"Tool schema budget per new Lite turn · {label}"

    @command("diff", options=("workspace", "workspace --staged", "workspace --unstaged", "workspace --path",
                              "--operation", "--page"),
             help=("Review recorded edits or current Git changes.\n"
                   "/diff [TURN] [--operation N] [--page N]\n"
                   "/diff workspace [--staged|--unstaged] [--path PATH] [--operation N] [--page N]"))
    async def _cmd_diff(self, args: str) -> bool:
        from wairu.sessions.turn_diff import format_turn_diff, turn_diff_command
        from wairu.sessions.workspace_diff import format_workspace_diff, workspace_diff_command

        try:
            fields = args.split(maxsplit=1)
            if fields and fields[0].casefold() == "workspace":
                report, _ = await workspace_diff_command(fields[1] if len(fields) > 1 else "")
                text = format_workspace_diff(report)
            else:
                report = await asyncio.to_thread(turn_diff_command, self.session.session_id, args)
                text = format_turn_diff(report, Path.cwd().resolve())
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text(text), soft_wrap=True)
        return True

    @command("worktree", options=WORKTREE_OPTIONS, help=WORKTREE_HELP)
    async def _cmd_worktree(self, args: str) -> bool:
        from wairu.repl.worktree_commands import worktree_report
        from wairu.sessions.workspace_diff import format_workspace_diff, worktree_diff_command

        fields = args.split(maxsplit=1)
        try:
            if fields and fields[0].casefold() == "diff":
                report, _ = await worktree_diff_command(fields[1] if len(fields) == 2 else "")
                text = format_workspace_diff(report)
            elif fields and fields[0].casefold() in {"land", "rebase"}:
                text = await _run_git_operation(worktree_report, args)
            else:
                text = await asyncio.to_thread(worktree_report, args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
        else:
            console.print(Text(_escape_terminal_controls(text)), soft_wrap=True)
        return True

    @command(
        "undo",
        options=("--operation", "--all", "--apply"),
        help=(
            "Revert the most recent file mutation, or review recorded file edits\n"
            "/undo TURN [--all | --operation N] [--apply DIGEST]"
        ),
    )
    async def _cmd_undo(self, args: str) -> bool:
        """Revert the most recent mutating file-tool execution (F3)."""
        undo = getattr(self.session, "_undo_manager", None)
        if undo is None:
            console.print("[yellow]Undo not available — tool calling is not initialized[/yellow]")
            return True
        dispatcher = getattr(self.session, "_tool_dispatcher", None)
        if args.strip():
            from wairu.sessions.settled_turn_undo import format_settled_turn_undo
            from wairu.sessions.turn_undo import format_turn_undo, parse_turn_undo

            try:
                turn_id, options = parse_turn_undo(args)
                if dispatcher is None:
                    raise ValueError("Local patch undo is unavailable in the current session")
                report = await dispatcher.undo_patch_at(turn_id, **options)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                console.print(Text(_escape_terminal_controls(str(exc)), style="yellow"))
            else:
                format_report = format_settled_turn_undo if options.get("all_edits") else format_turn_undo
                console.print(Text(_escape_terminal_controls(format_report(report))), soft_wrap=True)
            return True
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
        options=("session", "recorded", "workspace", "run", "last", "turn", "history", "compare", "darwin", "budget", "budget list", "account", "swarm", "probes"),
        help=(
            "Show token, caching, context and cost coverage\n"
            "/usage [session|run|last]    Saved conversation, process, or latest turn\n"
            "/usage probes             Provider diagnostic requests and reported token coverage in this run\n"
            "/usage recorded           Read journaled model steps and provider tools for this conversation\n"
            "/usage workspace [--since YYYY-MM-DD] [--before YYYY-MM-DD] [--limit N]   Read checkout-wide usage\n"
            "/usage turn TURN_ID        Inspect a turn in this conversation or a headless turn in this checkout\n"
            "/usage history [--limit N] [--before TURN_ID]   Browse elapsed time, tokens and fees by turn\n"
            "/usage compare [LEFT RIGHT]   Compare two turns in this conversation, newest two by default\n"
            "/usage {last|turn TURN_ID} --attempts [--before RECEIPT] [--limit N]   Usage by model request\n"
            "/usage darwin [TURN_ID] [--before ATTEMPT] [--limit N]   Saved Darwin provider attempts\n"
            "/usage budget [BUDGET_ID|list]   Inspect workspace spending by workload and provider route\n"
            "/usage swarm BATCH [--member N] [--generation G] [--attempts]   Inspect swarm routes and spending\n"
            "/usage account [INSTANCE]  Query the provider for a balance or API key limits"
        ),
    )
    async def _cmd_usage(self, args: str) -> bool:
        from wairu.repl.usage_stats import usage_rows

        parts = args.split(maxsplit=1)
        if parts and parts[0].casefold() == "swarm":
            return await self._cmd_swarm(" ".join(["usage", *parts[1:]]))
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
        options=("explain", "forget", "recent", "scope", "search"),
        help=(
            "Inspect long-term memory (F6)\n"
            "/memory search <query>  Search stored memories\n"
            "/memory explain [query]  Inspect the latest recall or preview a query\n"
            "/memory recent          Show the most recent memories\n"
            "/memory scope           Show the current memory scope\n"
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

        if action not in ("search", "explain", "recent", "scope", "forget"):
            console.print(
                "[dim]Usage: /memory search <query> | /memory explain [query] | /memory recent | /memory scope | /memory forget <id>[/dim]"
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
            if action == "scope":
                purpose = memory.scope.purpose
                title = f"Project memory · purpose {purpose}" if purpose else "Named memory"
                console.print(Text(f"{title} · namespace {memory.namespace}"))
            elif action == "explain":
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
        "spec",
        options=("status", "detect", "list", "show", "context", "init", "run", "board", "board-complete", "sync",
                 "archive", "bulk-archive", "help"),
        help="Inspect and run OpenSpec and Spec Kit workflows.",
    )
    async def _cmd_spec(self, args: str) -> bool:
        from wairu.spec_workflows import WORKFLOWS, workflow_for
        from wairu.specflow import SpecError, SpecSettings, display_status, initialize, inspect_item, status

        try:
            fields = shlex.split(args)
            action = fields.pop(0) if fields else "status"
            settings = SpecSettings.from_config(getattr(self.session, "_config", None) or {})
            if action in {"status", "detect", "list"}:
                framework = fields.pop(0) if fields else None
                if fields:
                    raise SpecError("arguments", "Use /spec status [openspec|speckit].")
                snapshot = await asyncio.to_thread(status, Path.cwd(), settings, framework,
                                                   include_items=action != "detect")
                output = display_status(snapshot)
            elif action == "show" and 1 <= len(fields) <= 2:
                row = await asyncio.to_thread(inspect_item, Path.cwd(), settings, fields[0],
                                              fields[1] if len(fields) == 2 else None)
                output = display_status({"projects": [row]})
            elif action == "init" and len(fields) == 1:
                result = await asyncio.to_thread(initialize, Path.cwd(), settings, fields[0])
                output = f"Created {result['created'][0]}" if result["created"] else f"{fields[0]} already initialized."
            elif action in {"board", "board-complete"}:
                from wairu.cli.commands.spec import spec_board_in_session

                report = await asyncio.to_thread(spec_board_in_session, action, fields, settings,
                                                 self.session.llmcore_session_id)
                if action == "board":
                    output = "\n".join([
                        f"Spec board {report['board']} · {report['state']} · {report['sha256']}",
                        *(f"{row['id']} · {row['subject']}" for row in report["tasks"]),
                    ])
                else:
                    task = report["task"]
                    output = f"Spec board {report['board']} · {task['id']} {task['state']} · revision {task['revision']}"
            elif action in {"sync", "archive", "bulk-archive"}:
                return await self._run_spec_transaction(action, fields, settings)
            elif action in {"context", "run"} and len(fields) >= 2:
                name, operation, *rest = fields
                return await self._run_spec_workflow(workflow_for(name, operation), rest, preview=action == "context")
            elif action == "help":
                output = "\n".join([
                    "/spec board FRAMEWORK · Import open specification tasks into the conversation's Swarm board.",
                    "/spec board-complete BOARD SHA256 --revision N · Complete a task from a settled reconciliation.",
                    "/spec run FRAMEWORK ACTION --require-check COMMAND · Verify an implementation in recorded Lite.",
                    *(f"/{workflow.names[0]} · {workflow.guidance}" for workflow in WORKFLOWS),
                ])
            else:
                raise SpecError("arguments", "Use /spec help for the workflow command list.")
        except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"))
        else:
            console.print(Text(_escape_terminal_controls(output)), soft_wrap=True)
        return True

    async def _run_spec_alias(self, workflow, args: str) -> bool:
        try:
            fields = shlex.split(args)
        except ValueError as exc:
            console.print(Text(str(exc), style="red"))
            return True
        return await self._run_spec_workflow(workflow, fields, alias=True)

    async def _run_spec_workflow(self, workflow, fields, *, preview=False, alias=False) -> bool:
        from wairu.spec_workflows import prepare, workflow_prompt
        from wairu.specflow import SpecError, SpecSettings, emit_json, resolve_project

        try:
            settings = SpecSettings.from_config(getattr(self.session, "_config", None) or {})
            if alias and not settings.aliases:
                raise SpecError("disabled_alias", "Use /spec run to select a workflow.")
            if workflow.scope == "transaction" and not preview:
                return await self._run_spec_transaction(workflow.action, fields, settings)
            parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
            parser.add_argument("--item")
            parser.add_argument("--require-check")
            parser.add_argument("--check-path", action="append", default=[])
            parser.add_argument("--check-timeout", type=int)
            completion = parser.add_mutually_exclusive_group()
            completion.add_argument("--require-complete-tasks", action="store_true", dest="complete_tasks")
            completion.add_argument("--allow-incomplete-tasks", action="store_false", dest="complete_tasks")
            parser.set_defaults(complete_tasks=None)
            original_fields = fields
            options, fields = parser.parse_known_args(fields)
            if "--" in fields:
                fields.remove("--")
            selector = options.item
            if selector is None and alias and workflow.scope != "create" and fields:
                # Upstream aliases accept an explicit existing item as their first argument.
                project = await asyncio.to_thread(resolve_project, Path.cwd(), settings, workflow.framework)
                names = await asyncio.to_thread(project.item_paths)
                if fields[0] in {path.name for path in names}:
                    selector, fields = fields[0], fields[1:]
            request = " ".join(fields)
            admission = await asyncio.to_thread(
                prepare, Path.cwd(), settings, workflow, request, selector=selector,
                require_check=options.require_check, check_paths=options.check_path, check_timeout=options.check_timeout,
                require_complete_tasks=options.complete_tasks,
            )
            if preview:
                console.print(Text(emit_json(admission)), soft_wrap=True)
            else:
                runtime = getattr(self.session, "_grimoire_runtime", None)
                prompt = workflow_prompt(workflow, admission, runtime)
                display = shlex.join(original_fields) if options.require_check is not None else request
                label = f"/{workflow.names[0]}" + (f" {display}" if display else "")
                await self.session._chat(label, model_prompt=prompt, spec_workflow_scope=admission["scope"])
        except (SpecError, OSError, ValueError, argparse.ArgumentError) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"))
            if isinstance(exc, SpecError) and exc.candidates:
                console.print(Text("Choices · " + " · ".join(exc.candidates)))
        return True

    async def _run_spec_transaction(self, action, fields, settings) -> bool:
        from wairu.spec_archive import archive, bulk_archive, sync
        from wairu.specflow import SpecError, emit_json, resolve_project

        selectors, options = [], {}
        iterator = iter(fields)
        try:
            for word in iterator:
                if word in {"--apply", "--upstream"}:
                    value = next(iterator, "")
                    if not value or value.startswith("--"):
                        raise SpecError("arguments", f"Supply a value for {word}.")
                    options["apply" if word == "--apply" else "executable"] = value
                elif word == "--skip-specs" and action == "archive":
                    options["skip_specs"] = True
                elif word.startswith("--"):
                    raise SpecError("arguments", f"Unknown {action} option {word}.")
                else:
                    selectors.append(word)
            if action == "bulk-archive":
                result = await asyncio.to_thread(bulk_archive, Path.cwd(), settings, selectors, **options)
            else:
                if len(selectors) > 1:
                    raise SpecError("arguments", f"Use one change with /opsx:{action}.")
                if selectors:
                    change = selectors[0]
                else:
                    project = await asyncio.to_thread(resolve_project, Path.cwd(), settings, "openspec")
                    change = (await asyncio.to_thread(project.select_item, None)).name
                operation = archive if action == "archive" else sync
                result = await asyncio.to_thread(operation, Path.cwd(), settings, change, **options)
        except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
            console.print(Text(_escape_terminal_controls(str(exc)), style="red"))
        else:
            console.print(Text(emit_json(result)), soft_wrap=True)
        return True

    @command(
        "skills",
        options=tuple(sorted((*SKILL_PACK_ACTIONS, "pick", "run", "show", "use"))),
        help=(
            "/skills               List available skills and recipes\n"
            "/skills draft NAME SKILL...    Save selected skill text as a reviewable draft\n"
            "/skills packs         List recent workspace skill packs and drafts\n"
            "/skills pick          Browse and stage a skill in AVUI\n"
            "/skills publish DRAFT ENTRY...   Publish selected entries from an exact draft\n"
            "/skills review [DRAFT [ENTRY]]   Find overlapping skills or inspect a draft\n"
            "/skills run <ritual>  Review a recipe and render its prompt text\n"
            "/skills show <name>   Show a skill, knowledge document, or rune contract\n"
            "/skills use [--expect SHA256] <name> <request>   Apply a skill to this turn"
        ),
    )
    async def _cmd_skills(self, args: str) -> bool:
        """Discover skills and Grimoire knowledge, or select a skill or recipe."""
        parts = args.strip().split(maxsplit=1)
        action = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if action == "run":
            return await self._skills_run(rest)
        if action == "pick":
            console.print("Open /skills pick in AVUI or use /skills to list skills here.")
            return True
        if action in SKILL_PACK_ACTIONS or (action == "show" and rest.startswith("pack/")):
            try:
                report = (
                    await asyncio.to_thread(show_published_skill, rest)
                    if action == "show" else await skill_pack_command(self.session, action, rest)
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                console.print(Text(skill_text(str(exc)), style="red"), soft_wrap=True)
            else:
                console.print(Text(skill_text(report)), soft_wrap=True)
            return True
        if action == "use":
            try:
                request, selected = await select_skill(self.session, rest)
            except (OSError, sqlite3.Error, ValueError) as exc:
                console.print(Text(skill_text(str(exc))))
            else:
                await self.session._chat(request, selected_skill=selected)
            return True

        local = ()
        if action in ("", "show"):
            from wairu.agent_skills import GrimoireSkill

            catalog = await skill_catalog(self.session)
            local = catalog.visible(model=False)
            if not action and local:
                table = Table(title="Skills", box=None)
                table.add_column("Skill")
                table.add_column("Description")
                for entry in local:
                    table.add_row(Text(entry.id), Text(entry.description))
                console.print(table)
            if action == "show":
                targets = rest.split(maxsplit=1)
                name = targets[0] if targets else ""
                selection = catalog.select(name, model=False)
                if selection:
                    entry, section = selection
                    if isinstance(entry, GrimoireSkill) and not section:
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
                    console.print(Panel(Text(selected["instructions"]), title=Text(name)))
                    return True

        source = grimoire_skill_source(self.session)
        if source is None:
            if local and not action:
                return True
            console.print(
                "[yellow]Grimoire skills are disabled.[/yellow] Enable them with "
                "[cyan]enabled = true[/cyan] under [cyan]\\[wairu.grimoire.skills][/cyan]."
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
        console.print("[dim]Use /help skills for the available actions.[/dim]")
        return True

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

    async def _skills_run(self, ritual_id: str) -> bool:
        try:
            recipe = await asyncio.to_thread(prepare_recipe, self.session, ritual_id)
            console.print(Text(f"{recipe.heading}\n{recipe.describe()}"))
            if not recipe.plan.ok:
                console.print(Text("Cannot run this recipe with missing spells.", style="red"))
            elif not await self._confirm(f"Render recipe {recipe.ritual.id!r}?"):
                console.print(Text("Recipe run cancelled", style="dim"))
            else:
                report = await asyncio.to_thread(recipe.render)
                console.print(Text(report))
        except RecipeError as exc:
            console.print(Text(skill_text(str(exc)), style="red"))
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
