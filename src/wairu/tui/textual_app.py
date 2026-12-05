"""Full-screen Textual TUI for ``wairu run --tui`` (F2 "Full").

This module is imported **lazily** — only when the full-screen interface is
actually launched (see :mod:`wairu.cli.commands.run`).  It is the single place
in wairu that imports :mod:`textual`, so plain ``import wairu.*`` and the
default ``wairu run`` keep working when the optional ``textual`` package is
absent (the minimal-deps CI leg).

The app reuses an already-initialized :class:`~wairu.repl.session.REPLSession`
verbatim — its llmcore, :class:`ToolDispatcher`, cognitive cycle, slash-command
handler, engine toggle and F12 usage tally.  Instead of the terminal
``StreamRenderer`` / prompt, the session's streaming events are routed into
Textual widgets via a small :class:`_SessionUiBridge` installed with
:meth:`REPLSession.attach_ui`:

* streamed assistant tokens update a live message widget,
* ``⚒`` tool-activity lines are appended to the conversation log,
* ``requires_approval`` tool calls are rendered as a modal,
* the final message, usage footer and todo/plan state feed the log + side panel.

All LLM/tool work runs inside a Textual worker (``run_worker``) so the awaited
cognitive cycle never blocks the UI thread.
"""

from __future__ import annotations

import io
from typing import Any, ClassVar, Optional

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, Static

from wairu.tui.components import (
    create_diff_panel,
    create_todo_panel,
    format_tool_activity_line,
)


class ApprovalModal(ModalScreen[bool]):
    """Modal asking the user to approve one ``requires_approval`` tool call.

    Returns ``True`` (approve) / ``False`` (deny) via ``dismiss``.  Keyboard:
    ``y`` approves, ``n``/``escape`` denies; buttons do the same.
    """

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("y", "approve", "Approve"),
        ("n", "deny", "Deny"),
        ("escape", "deny", "Deny"),
    ]

    DEFAULT_CSS = """
    ApprovalModal {
        align: center middle;
    }
    #approval-dialog {
        width: 80%;
        max-width: 100;
        height: auto;
        max-height: 80%;
        border: thick $warning;
        background: $surface;
        padding: 1 2;
    }
    #approval-title {
        text-style: bold;
        color: $warning;
    }
    #approval-buttons {
        height: auto;
        align: center middle;
        padding-top: 1;
    }
    #approval-buttons Button {
        margin: 0 1;
    }
    """

    def __init__(
        self,
        title: str,
        body: str,
        diff_panel: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._diff_panel = diff_panel

    def compose(self) -> ComposeResult:
        with Vertical(id="approval-dialog"):
            yield Static(Text(self._title), id="approval-title")
            yield Static(Text(self._body))
            if self._diff_panel is not None:
                yield Static(self._diff_panel)
            with Horizontal(id="approval-buttons"):
                yield Button("Approve (y)", variant="success", id="approve")
                yield Button("Deny (n)", variant="error", id="deny")

    @on(Button.Pressed, "#approve")
    def _approve_btn(self, _event: Button.Pressed) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#deny")
    def _deny_btn(self, _event: Button.Pressed) -> None:
        self.dismiss(False)

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


class _SessionUiBridge:
    """Adapter installed on the session via :meth:`REPLSession.attach_ui`.

    Each method is invoked by the session on the app's event-loop thread (from
    inside the processing worker), so it delegates straight to the app's widget
    helpers.  Kept as a separate object — rather than the ``App`` itself — so
    the seam contract is explicit and the app namespace stays free of Textual's
    ``on_*`` handler-name convention.
    """

    def __init__(self, app: "WairuTuiApp") -> None:
        self._app = app

    def token(self, delta: str) -> None:
        self._app.stream_token(delta)

    def tool_activity(self, tool_name: str, arguments: dict, status: str) -> None:
        self._app.push_tool_activity(tool_name, arguments, status)

    def assistant_message(self, text: str) -> None:
        self._app.finalize_assistant(text)

    def error(self, text: str) -> None:
        self._app.system_error(text)

    def usage(self, footer: str) -> None:
        self._app.set_usage(footer)

    def todos(self, todos: list) -> None:
        self._app.set_todos(todos)

    def system(self, markup: str) -> None:
        self._app.system_markup(markup)

    async def approve(self, tool_def: Any, arguments: dict, context: Any = None) -> bool:
        return await self._app.request_approval(tool_def, arguments, context)


class WairuTuiApp(App):
    """The full-screen Textual application driving a :class:`REPLSession`."""

    CSS = """
    #body {
        height: 1fr;
    }
    #conversation {
        width: 3fr;
        padding: 0 1;
        border-right: solid $panel;
    }
    #sidebar {
        width: 1fr;
        padding: 0 1;
    }
    #plan {
        height: auto;
    }
    #status {
        height: auto;
        margin-top: 1;
    }
    #prompt {
        dock: bottom;
    }
    .user {
        color: $success;
        text-style: bold;
        margin-top: 1;
    }
    .assistant {
        margin-top: 1;
    }
    .tool {
        color: $text-muted;
    }
    .system {
        color: $text-muted;
    }
    """

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("ctrl+d", "quit", "Quit"),
    ]

    def __init__(self, session: Any) -> None:
        super().__init__()
        self._session = session
        # Live streaming state for the assistant message currently being
        # rendered token-by-token (``None`` between/at the start of turns).
        self._assistant_widget: Optional[Static] = None
        self._assistant_parts: list[str] = []
        # Plain-text mirror of everything rendered into the conversation log,
        # plus the plan/status side panels — inspected by the pilot tests.
        self._log_lines: list[str] = []
        self._plan_plain = ""
        self._status_plain = ""
        self._usage_text = ""
        # rich-console capture: slash commands (and any stray session prints)
        # render through the module-level rich consoles; while the app owns the
        # terminal those are redirected into a buffer and drained into the log
        # instead of corrupting the full-screen display.
        self._cap_buf: Optional[io.StringIO] = None
        self._cap_console: Optional[Console] = None
        self._saved_consoles: Optional[tuple[Any, Any, Any]] = None

    # ------------------------------------------------------------------
    # Composition + lifecycle
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="body"):
            yield VerticalScroll(id="conversation")
            with Vertical(id="sidebar"):
                yield Static("", id="plan")
                yield Static("", id="status")
        yield Input(placeholder="Message, or /command (try /help) …", id="prompt")
        yield Footer()

    def on_mount(self) -> None:
        info = self._session.get_session_info()
        self.title = "Wairu"
        self.sub_title = f"{info['provider']} / {info['model']}"
        self._install_capture()
        self._session.attach_ui(_SessionUiBridge(self))
        self.refresh_status()
        # Reflect any pre-existing plan/todo state up front (best-effort).
        self.run_worker(self.refresh_plan(), exclusive=False)
        self.query_one("#prompt", Input).focus()
        if getattr(self._session, "has_turn_to_resume", False):
            prompt = self.query_one("#prompt", Input)
            prompt.disabled = True
            self.run_worker(self._resume_turn(prompt), group="turn", exclusive=True)

    async def _resume_turn(self, prompt: Input) -> None:
        try:
            self._begin_assistant_turn()
            await self._session.resume_recorded_turn()
            self._flush_captured()
            self.refresh_status()
        finally:
            prompt.disabled = False
            prompt.focus()

    def on_unmount(self) -> None:
        # Detach the bridge and restore the rich consoles the app borrowed.
        try:
            self._session.attach_ui(None)
        except Exception:
            pass
        self._restore_capture()

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    @on(Input.Submitted, "#prompt")
    def _on_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        inp = self.query_one("#prompt", Input)
        inp.value = ""
        if not text:
            return
        self.run_worker(self._process_turn(text), exclusive=True, group="turn")

    async def _process_turn(self, text: str) -> None:
        """Drive one submitted line (chat or slash command) off the UI thread."""
        from wairu.repl.command_input import is_credential_command

        inp = self.query_one("#prompt", Input)
        inp.disabled = True
        self._drain_capture()  # discard any residue from before this turn
        sensitive = is_credential_command(text)
        if not sensitive:
            self.push_user(text)
        try:
            if text.startswith("/"):
                await self._run_command(text)
            else:
                from wairu.repl.participants import participant_mention

                if mention := await participant_mention(self._session, text):
                    await self._run_command(mention)
                else:
                    self._begin_assistant_turn()
                    await self._session._chat(text)
                    self._flush_captured()
            self.refresh_status()
            await self.refresh_plan()
        except Exception as e:  # never let a turn wedge the UI
            self.system_error("Credential command failed." if sensitive else f"Error: {e}")
        finally:
            inp.disabled = False
            inp.focus()

    async def _run_command(self, command_line: str) -> None:
        """Route a slash command through the existing REPLCommandHandler.

        Command output is written through the redirected rich console; it is
        captured and rendered into the conversation log.  A handler returning
        ``False`` (``/quit``) exits the app.
        """
        handler = getattr(self._session, "_command_handler", None)
        if handler is None:
            self.system_error("Commands are unavailable (session not initialized).")
            return
        should_continue = True
        try:
            should_continue = await handler.handle(command_line)
        finally:
            self._flush_captured()
        if should_continue is False:
            self.exit()

    # ------------------------------------------------------------------
    # Conversation log helpers
    # ------------------------------------------------------------------

    def _log(self) -> VerticalScroll:
        return self.query_one("#conversation", VerticalScroll)

    def _mount_line(self, widget: Static, plain: str) -> None:
        self._log().mount(widget)
        self._log_lines.append(plain)
        self._scroll_end()

    def _scroll_end(self) -> None:
        try:
            self._log().scroll_end(animate=False)
        except Exception:
            pass

    def push_user(self, text: str) -> None:
        self._mount_line(Static(Text(f"You: {text}"), classes="user"), f"You: {text}")

    def _begin_assistant_turn(self) -> None:
        """Reset the per-turn streaming state before a chat turn."""
        self._assistant_widget = None
        self._assistant_parts = []

    def stream_token(self, delta: str) -> None:
        """Append a streamed assistant delta to the live message widget."""
        if self._assistant_widget is None:
            self._assistant_parts = []
            self._assistant_widget = Static("", classes="assistant")
            self._log().mount(self._assistant_widget)
        self._assistant_parts.append(delta)
        self._assistant_widget.update(Text("".join(self._assistant_parts)))
        self._scroll_end()

    def _close_assistant_segment(self) -> None:
        """Freeze the current live assistant widget (its text is final)."""
        if self._assistant_widget is not None:
            self._log_lines.append("".join(self._assistant_parts))
            self._assistant_widget = None
            self._assistant_parts = []

    def push_tool_activity(self, tool_name: str, arguments: dict, status: str) -> None:
        # A tool call ends the current assistant text segment so ordering in the
        # log reads correctly: [assistant chunk] ⚒ tool [assistant chunk] …
        self._close_assistant_segment()
        line = format_tool_activity_line(tool_name, arguments, status)
        if line is None:
            return
        rich_line = Text.from_markup(line)
        self._mount_line(Static(rich_line, classes="tool"), rich_line.plain)

    def finalize_assistant(self, text: str) -> None:
        """Render the final assistant message for a turn.

        When tokens streamed this turn the live widget already holds the text —
        just freeze it.  Otherwise (plain-chat fallback / Darwin path) render
        the returned text fresh (as markdown when it contains code fences).
        """
        streamed = "".join(self._assistant_parts)
        self._close_assistant_segment()
        if text and streamed.strip() != text.strip():
            self._mount_line(Static(self._render_message(text), classes="assistant"), text)
        self._begin_assistant_turn()

    @staticmethod
    def _render_message(text: str) -> Any:
        if "```" in text:
            from rich.markdown import Markdown

            return Markdown(text)
        return Text(text)

    def system_markup(self, markup: str) -> None:
        try:
            renderable = Text.from_markup(str(markup))
        except Exception:
            renderable = Text(str(markup))
        self._mount_line(Static(renderable, classes="system"), renderable.plain)

    def system_error(self, text: str) -> None:
        self._close_assistant_segment()
        self._mount_line(Static(Text(str(text), style="bold red"), classes="system"), str(text))

    def system_ansi(self, ansi: str) -> None:
        renderable = Text.from_ansi(ansi)
        self._mount_line(Static(renderable, classes="system"), renderable.plain)

    # ------------------------------------------------------------------
    # Side panel: plan (todos) + status line
    # ------------------------------------------------------------------

    def set_usage(self, footer: str) -> None:
        self._usage_text = footer
        self.refresh_status()

    def set_todos(self, todos: list) -> None:
        self._plan_plain = " ".join(
            str(t.get("content", "")) if isinstance(t, dict) else str(t) for t in todos
        )
        try:
            self.query_one("#plan", Static).update(create_todo_panel(todos))
        except Exception:
            pass

    def refresh_status(self) -> None:
        info = self._session.get_session_info()
        rows = [
            ("engine", str(info.get("engine", "lite"))),
            ("provider", str(info.get("provider", "default"))),
            ("model", str(info.get("model", "default"))),
            ("turns", str(info.get("turn_count", 0))),
            ("tokens", str(info.get("tokens_used", 0))),
        ]
        body = Text()
        for i, (key, value) in enumerate(rows):
            if i:
                body.append("\n")
            body.append(f"{key}: ", style="bold")
            body.append(value)
        if self._usage_text:
            body.append("\n")
            body.append(self._usage_text, style="dim")
        self._status_plain = " | ".join(f"{k}: {v}" for k, v in rows)
        if self._usage_text:
            self._status_plain += f" | {self._usage_text}"
        try:
            self.query_one("#status", Static).update(
                Panel(body, title="Session", border_style="cyan", padding=(0, 1))
            )
        except Exception:
            pass

    async def refresh_plan(self) -> None:
        """Refresh the session's task panel (best-effort)."""
        try:
            data = await self._session.task_view()
            todos = data["todos"]
            if todos or data.get("at"):
                self.set_todos(todos)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Tool approval modal
    # ------------------------------------------------------------------

    async def request_approval(self, tool_def: Any, arguments: dict, context: Any = None) -> bool:
        self._close_assistant_segment()
        name = getattr(tool_def, "name", "?")
        risk = getattr(tool_def, "risk_level", "unknown")
        title = f"Tool '{name}' (risk={risk}) requests to run"
        body = str(getattr(context, "review_arguments", None) or arguments)
        diff_panel = None
        preview = getattr(context, "preview", None)
        if preview is not None and getattr(preview, "diff", ""):
            try:
                diff_panel = create_diff_panel(
                    preview.diff,
                    path=getattr(preview, "path", ""),
                    is_creation=bool(getattr(preview, "is_creation", False)),
                )
            except Exception:
                diff_panel = None
        result = await self.push_screen_wait(ApprovalModal(title, body, diff_panel))
        return bool(result)

    # ------------------------------------------------------------------
    # rich-console capture (slash-command output + stray prints)
    # ------------------------------------------------------------------

    def _install_capture(self) -> None:
        self._cap_buf = io.StringIO()
        self._cap_console = Console(
            file=self._cap_buf,
            force_terminal=True,
            color_system="standard",
            width=100,
            soft_wrap=False,
        )
        from wairu.repl import commands as commands_mod
        from wairu.repl import session as session_mod
        from wairu.tui import components as components_mod

        self._saved_consoles = (
            commands_mod.console,
            session_mod.console,
            components_mod.console,
        )
        commands_mod.console = self._cap_console
        session_mod.console = self._cap_console
        components_mod.console = self._cap_console

    def _restore_capture(self) -> None:
        if self._saved_consoles is None:
            return
        from wairu.repl import commands as commands_mod
        from wairu.repl import session as session_mod
        from wairu.tui import components as components_mod

        (
            commands_mod.console,
            session_mod.console,
            components_mod.console,
        ) = self._saved_consoles
        self._saved_consoles = None

    def _drain_capture(self) -> str:
        if self._cap_buf is None:
            return ""
        text = self._cap_buf.getvalue()
        self._cap_buf.seek(0)
        self._cap_buf.truncate(0)
        return text

    def _flush_captured(self) -> None:
        captured = self._drain_capture()
        if captured.strip():
            self.system_ansi(captured)


async def run_textual_app(session: Any) -> None:
    """Run the full-screen TUI against an already-initialized ``REPLSession``.

    Awaited from within the existing ``asyncio.run`` loop in
    :func:`wairu.cli.commands.run.run_command`, so it shares that loop rather
    than starting a new one.
    """
    app = WairuTuiApp(session)
    await app.run_async()
