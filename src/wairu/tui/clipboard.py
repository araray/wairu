"""Read the local desktop selection on an explicit AVUI paste."""

import asyncio
import os
import shutil
import signal
import sys
from contextlib import suppress
from dataclasses import dataclass

from avui.widgets import DEFAULT_COMPOSER_PASTE_BYTES

from wairu.sessions.handoff_images import DRAFT_IMAGE_TYPES, MAX_IMAGE_BYTES

_TARGET_LIMIT = 16 * 1024
_READ_TIMEOUT = 2
_TEXT_TYPES = ("text/plain;charset=utf-8", "utf8_string", "text/plain", "text/uri-list", "string")
_DESKTOP_ENV = ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY", "HOME", "LANG", "LC_ALL", "LC_CTYPE")


@dataclass(frozen=True)
class ClipboardImage:
    data: bytes
    media_type: str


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


async def _read_output(command, limit):
    environment = {key: os.environ[key] for key in _DESKTOP_ENV if key in os.environ}
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True, env=environment,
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
    for list_types, read_type in helpers:
        targets = await _read_output(list_types, _TARGET_LIMIT)
        if targets is None:
            continue
        offered = {value.casefold(): value for value in targets.decode("ascii", errors="ignore").split()}
        types = DRAFT_IMAGE_TYPES if image_only else (*DRAFT_IMAGE_TYPES, *_TEXT_TYPES)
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
                return data.decode("latin-1" if name == "string" else "utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("The clipboard does not contain valid text in its advertised format") from exc
        return None
    return None
