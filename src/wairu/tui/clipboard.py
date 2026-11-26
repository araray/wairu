"""Access the clipboard on an explicit operator command."""

import asyncio
import os
import re
import shutil
import signal
import sys
from base64 import b64encode
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from wairu.sessions.handoff_images import DRAFT_IMAGE_TYPES, MAX_IMAGE_BYTES

_TARGET_LIMIT = 16 * 1024
_READ_TIMEOUT = 2
_OSC_COPY_LIMIT = 64 * 1024
_FILE_TYPES = ("text/uri-list", "x-special/gnome-copied-files")
_TEXT_TYPES = ("text/plain;charset=utf-8", "utf8_string", "text/plain", "string")
_DESKTOP_ENV = ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY", "HOME", "LANG", "LC_ALL", "LC_CTYPE")
_INVALID_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
MAX_PASTED_FILES = 32


@dataclass(frozen=True)
class ClipboardImage:
    data: bytes
    media_type: str


@dataclass(frozen=True)
class ClipboardFiles:
    paths: tuple[Path, ...]


def path_from_file_uri(value):
    try:
        if not value.isprintable() or _INVALID_ESCAPE.search(value) or "?" in value or "#" in value:
            raise ValueError
        uri = urlsplit(value)
        if uri.scheme != "file" or uri.netloc.casefold() not in ("", "localhost"):
            raise ValueError
        decoded = unquote(uri.path, encoding="utf-8", errors="strict")
        if not decoded.isprintable() or not Path(decoded).is_absolute():
            raise ValueError
    except ValueError as exc:
        raise ValueError("The file selection must contain valid local file paths") from exc
    return Path(decoded)


def clipboard_file_list(text, *, gnome=False):
    lines = text.replace("\r\n", "\n").split("\n")
    if gnome:
        operation, *lines = lines
        if operation not in ("copy", "cut"):
            raise ValueError("The desktop clipboard offered an invalid file selection")
    entries = [line for line in lines if line and not line.startswith("#")]
    if not entries or not all(line.casefold().startswith("file:") for line in entries):
        if gnome and entries:
            raise ValueError("Select local files in the file manager")
        return None
    if len(entries) > MAX_PASTED_FILES:
        raise ValueError(f"Paste at most {MAX_PASTED_FILES} files at a time")
    return ClipboardFiles(tuple(path_from_file_uri(line) for line in entries))


def clipboard_helpers():
    """Return the available local Linux selections in desktop precedence."""
    if sys.platform != "linux":
        return ()
    helpers = []
    if os.environ.get("WAYLAND_DISPLAY") and (command := shutil.which("wl-paste")):
        command = os.path.abspath(command)
        helpers.append(((command, "--list-types"), (command, "--no-newline", "--type")))
    if os.environ.get("DISPLAY") and (command := shutil.which("xclip")):
        read = (os.path.abspath(command), "-selection", "clipboard", "-out", "-target")
        helpers.append(((*read, "TARGETS"), read))
    return tuple(helpers)


def _desktop_environment():
    return {key: os.environ[key] for key in _DESKTOP_ENV if key in os.environ}


def _copy_helpers():
    if sys.platform == "darwin":
        if command := shutil.which("pbcopy"):
            yield (os.path.abspath(command),)
    elif sys.platform == "linux":
        if os.environ.get("WAYLAND_DISPLAY") and (command := shutil.which("wl-copy")):
            yield (os.path.abspath(command), "--type", "text/plain;charset=utf-8")
        if os.environ.get("DISPLAY") and (command := shutil.which("xclip")):
            yield (os.path.abspath(command), "-selection", "clipboard", "-in", "-target", "UTF8_STRING", "-silent")


async def copy_text(text: str, *, suspend=None) -> str:
    """Write literal UTF-8 to a desktop helper or request a terminal copy."""
    try:
        payload = text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("The saved reply is not valid UTF-8 text.") from None
    for command in _copy_helpers():
        try:
            process = await asyncio.create_subprocess_exec(
                *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL, start_new_session=True, env=_desktop_environment(),
            )
        except OSError:
            continue
        try:
            async with asyncio.timeout(_READ_TIMEOUT):
                await process.communicate(payload)
        except TimeoutError:
            raise ValueError("The desktop clipboard did not respond in time.") from None
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        if process.returncode == 0:
            return "desktop"
    if not sys.stdout.isatty():
        raise ValueError("This terminal has no clipboard connection.")
    if len(payload) > _OSC_COPY_LIMIT:
        raise ValueError("The reply exceeds the terminal copy limit. Use /export-md to save it.")

    def write_terminal():
        sys.stdout.write(f"\x1b]52;c;{b64encode(payload).decode('ascii')}\x07")
        sys.stdout.flush()

    if suspend is None:
        write_terminal()
    else:
        await suspend(write_terminal)
    return "terminal"


async def _read_output(command, limit):
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True, env=_desktop_environment(),
        )
    except FileNotFoundError:
        return None
    stdout = process.stdout
    assert stdout is not None
    try:
        async with asyncio.timeout(_READ_TIMEOUT):
            try:
                await stdout.readexactly(limit + 1)
            except asyncio.IncompleteReadError as end:
                return end.partial if await process.wait() == 0 else None
            raise ValueError("The clipboard selection exceeds the paste limit")
    except TimeoutError as exc:
        raise ValueError("The desktop clipboard did not respond in time") from exc
    finally:
        if process.returncode is None or not stdout.at_eof():
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            # After the kill, only the pipe's already buffered bytes remain.
            await process.communicate()


async def read_clipboard(helpers, *, image_only=False):
    """Choose one format from the first responding desktop selection."""
    from avui.widgets import DEFAULT_COMPOSER_PASTE_BYTES

    types = (*DRAFT_IMAGE_TYPES, *_FILE_TYPES, *(() if image_only else _TEXT_TYPES))
    for list_types, read_type in helpers:
        targets = await _read_output(list_types, _TARGET_LIMIT)
        if targets is None:
            continue
        offered = {value.casefold(): value for value in targets.decode("ascii", errors="ignore").split()}
        uri_text = None
        for name in types:
            if name not in offered:
                continue
            image = name in DRAFT_IMAGE_TYPES
            data = await _read_output(
                (*read_type, offered[name]), MAX_IMAGE_BYTES if image else DEFAULT_COMPOSER_PASTE_BYTES,
            )
            if data is None:
                raise ValueError("The clipboard selection could not be read. Copy it again")
            if image:
                return ClipboardImage(data, name)
            try:
                result = data.decode("latin-1" if name == "string" else "utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("The clipboard does not contain valid text in its advertised format") from exc
            if name in _FILE_TYPES:
                selection = clipboard_file_list(result, gnome=name == "x-special/gnome-copied-files")
                if selection is not None:
                    return selection
                if name == "text/uri-list":
                    uri_text = result
            else:
                return result
        return None if image_only else uri_text
    return None
