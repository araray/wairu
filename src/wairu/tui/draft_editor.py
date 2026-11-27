"""Edit AVUI drafts and recall prompts from the current conversation."""

import asyncio
import os
import shlex
import signal
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread, main_thread

from avui import LifecycleError
from avui.runtime import RuntimeSessionError
from avui.text import ControlPolicy, SanitizeOptions, sanitize
from avui.widgets import DEFAULT_COMPOSER_PASTE_BYTES, AgentComposer, AgentComposerConfig

from wairu.repl.source_quotes import resolve_draft_path
from wairu.workspace_instructions import read_regular_prefix

_MAX_DRAFT_BYTES = DEFAULT_COMPOSER_PASTE_BYTES
_RESTORED_PROMPTS = 100
_RESTORED_PROMPT_BYTES = 1024 * 1024


def _editor_argv(command):
    if not isinstance(command, str):
        raise ValueError("The editor command must be text")
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ValueError("Check the quoting in the editor command") from exc
    if not argv or not argv[0] or "\0" in command:
        raise ValueError("Enter an editor executable and any arguments")
    return argv


async def _edit_draft(argv, draft):
    data = draft.encode("utf-8")
    if len(data) > _MAX_DRAFT_BYTES:
        raise ValueError(f"The draft exceeds the {_MAX_DRAFT_BYTES // 1024} KiB composer limit")
    with TemporaryDirectory(prefix="wairu-draft-") as temporary:
        directory = Path(temporary)
        path = directory / "draft.txt"
        path.touch(mode=0o600, exist_ok=False)
        path.write_bytes(data)
        code = await _run_editor([*argv, str(path)])
        if code:
            raise ValueError(f"The editor exited with status {code}. The original draft is still in the composer")
        try:
            saved, truncated = read_regular_prefix(directory, path.name, None, _MAX_DRAFT_BYTES)
        except (ValueError, OSError) as exc:
            raise ValueError("The editor must save a regular UTF-8 file") from exc
        if truncated:
            raise ValueError(f"The editor output exceeds the {_MAX_DRAFT_BYTES // 1024} KiB composer limit")
        # Some editors remove a recovery or scratch file when closing unsaved.
        return None if saved is None or saved == data else saved.decode("utf-8").replace("\r\n", "\n")


async def _run_editor(argv, *, directory=None):
    with ExitStack() as signals:
        if os.isatty(0) and current_thread() is main_thread():
            # The editor inherits the foreground process group. A caught
            # handler resets on exec, so terminal interrupts reach the editor.
            for signum in (signal.SIGINT, signal.SIGQUIT):
                previous = signal.getsignal(signum)
                if previous is not None:
                    signal.signal(signum, lambda *_: None)
                    signals.callback(signal.signal, signum, previous)
        try:
            editor = await asyncio.create_subprocess_exec(*argv, cwd=directory)
        except OSError as exc:
            raise ValueError("Could not start the editor. Check /editor and the executable on PATH") from exc
        try:
            return await editor.wait()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                editor.terminate()
            try:
                await asyncio.wait_for(editor.wait(), timeout=1)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    editor.kill()
                await editor.wait()
            raise


def source_open_args(args):
    usage = "Use /open PATH [LINE]. Quote a path containing spaces."
    try:
        fields = shlex.split(args)
    except ValueError:
        raise ValueError(usage) from None
    if not 1 <= len(fields) <= 2 or not fields[0] or not fields[0].isprintable():
        raise ValueError(usage)
    line = None
    if len(fields) == 2:
        position = fields[1]
        if not position.isascii() or not position.isdecimal() or len(position) > 9 or not (line := int(position)):
            raise ValueError("Choose a positive line number. " + usage)
    return Path(fields[0]), line


def source_editor_argv(argv, path, line):
    """Return direct editor arguments and whether they include a starting line."""
    executable = Path(argv[0]).name
    if line is not None:
        if executable in {"code", "code-insiders", "codium", "cursor"}:
            return [*argv, "--goto", f"{path}:{line}"], True
        if executable in {"vi", "vim", "nvim", "gvim", "nano", "emacs", "emacsclient"}:
            return [*argv, f"+{line}", str(path)], True
    return [*argv, str(path)], False


async def _edit_source(argv, source, candidate, line):
    path, label = await asyncio.to_thread(
        resolve_draft_path, source.workspace, source.directory, source.allowed_dirs, candidate,
    )
    if not path.is_file():
        raise ValueError("Choose an existing regular workspace file.")
    arguments, positioned = source_editor_argv(argv, path, line)
    code = await _run_editor(arguments, directory=source.directory)
    if code:
        raise ValueError(f"The editor exited with status {code}.")
    if positioned:
        return f"Opened {label} at line {line}"
    return f"Opened {label}" + (" · editor used its default position" if line is not None else "")


class DraftComposer(AgentComposer):
    def __init__(self, widget, *, suspend, notice, setting=None, steering=False):
        super().__init__(widget, AgentComposerConfig(
            persist_history=False, max_paste_bytes=_MAX_DRAFT_BYTES,
        ))
        self._suspend_editor = suspend
        self._editor_notice = notice
        self._editor_setting = setting
        self._editor_override = None
        self._editor_task = None
        self._editor_key = None
        self._steering_enabled = steering
        self.steering_submission = False

    def restore_prompt_history(self, transcript):
        """Seed local recall with bounded, editable text from saved user turns."""
        recent = []
        remaining = _RESTORED_PROMPT_BYTES
        options = SanitizeOptions(control=ControlPolicy.DROP, preserve_tabs=True)
        for row in reversed(transcript):
            text = row.get("content")
            if (row.get("role") != "user" or row.get("kind") is not None or not isinstance(text, str)
                    or not text.strip() or text.lstrip().startswith("/")):
                continue
            size = len(text.encode("utf-8"))
            if size > _MAX_DRAFT_BYTES or sanitize(text, options) != text:
                continue
            if size > remaining:
                break
            recent.append(text)
            remaining -= size
            if len(recent) == _RESTORED_PROMPTS:
                break
        if recent:
            self.import_history(recent[::-1])

    def on_mount(self):
        super().on_mount()
        if self.tree is not None and self.tree.router is not None:
            self._editor_key = self.tree.router.add_handler(self, "input.key.pressed", self._draft_shortcut)

    def on_unmount(self):
        if self._editor_key is not None:
            self.tree.router.remove_handler(self._editor_key)
            self._editor_key = None
        super().on_unmount()

    def _selected_editor(self):
        if self._editor_override is not None:
            return self._editor_override, "/editor"
        setting = self._editor_setting() if self._editor_setting else None
        for command, source in ((setting, "Wairu config"), (os.environ.get("VISUAL"), "$VISUAL"),
                                (os.environ.get("EDITOR"), "$EDITOR")):
            if command is not None and command != "":
                return _editor_argv(command), source
        return None, None

    def configure_editor(self, command):
        if command == "auto":
            self._editor_override = None
        elif command:
            self._editor_override = _editor_argv(command)
        _, source = self._selected_editor()
        if source is None:
            return "Set $VISUAL or $EDITOR, or use /editor COMMAND."
        return f"Editor from {source}. Press Ctrl+G to edit the current draft."

    @property
    def editor_active(self):
        return self._editor_task is not None and not self._editor_task.done()

    def _draft_shortcut(self, context):
        key = context.event.payload.get("key")
        if key != "Ctrl+G" and not (key == "Ctrl+S" and self._steering_enabled):
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
        if context.event.payload.get("repeat") or self.editor_active:
            return
        if key == "Ctrl+S":
            if self.submission_pending:
                return
            draft = self.value.strip()
            if not draft or draft.startswith(("/", "!")):
                self._editor_notice("Type a text correction in the composer to steer the active turn.")
                return
            self.steering_submission = True
            try:
                self.submit()
            finally:
                self.steering_submission = False
            return
        if self.submission_pending:
            self._editor_notice("Wait for the current submission before editing the draft.")
            return
        if self._suspend_editor is None or os.name != "posix":
            self._editor_notice("External draft editing needs AVUI terminal handoff on POSIX.")
            return
        self._editor_task = asyncio.create_task(self._open_editor(self.value))

    async def _open_editor(self, draft):
        try:
            argv, _ = self._selected_editor()
            if argv is None:
                raise ValueError("Set $VISUAL or $EDITOR, or use /editor COMMAND.")
            saved = await self._suspend_editor(lambda: _edit_draft(argv, draft))
            if saved is None or not self.mounted:
                return
            if self.value != draft or self.submission_pending:
                raise ValueError("The current draft changed while the editor was open")
            self.select_all()
            if (saved or draft) and not self.paste(saved):
                self.clear_selection()
                raise ValueError("The editor output could not be inserted")
        except (LifecycleError, RuntimeSessionError):
            if self.mounted:
                self._editor_notice("The terminal is unavailable for the editor right now.")
        except ValueError as exc:
            if self.mounted:
                self._editor_notice(str(exc))
        except OSError:
            if self.mounted:
                self._editor_notice("Could not read or write the temporary editor draft.")

    async def open_source(self, source, path, line=None):
        if self.editor_active:
            raise ValueError("Close the current editor first.")
        if self._suspend_editor is None or os.name != "posix":
            raise ValueError("Opening files needs AVUI terminal handoff on POSIX.")
        argv, _ = self._selected_editor()
        if argv is None:
            raise ValueError("Set $VISUAL or $EDITOR, or use /editor COMMAND.")
        self._editor_task = asyncio.create_task(self._suspend_editor(lambda: _edit_source(argv, source, path, line)))
        try:
            return await self._editor_task
        except (LifecycleError, RuntimeSessionError):
            raise ValueError("The terminal is unavailable for the editor right now.") from None

    async def shutdown_editor(self):
        if self.editor_active:
            self._editor_task.cancel()
            await asyncio.gather(self._editor_task, return_exceptions=True)
