"""Use isolated helper processes to exercise the Linux clipboard protocol."""

import os
import sys

import pytest

pytest.importorskip("avui")

from wairu.sessions.handoff_images import encode_draft_image
from wairu.tui.clipboard import (
    ClipboardFiles,
    ClipboardImage,
    _read_output,
    clipboard_file_list,
    clipboard_helpers,
    copy_text,
    read_clipboard,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop helpers")


async def test_desktop_copy_passes_exact_utf8_on_stdin_with_a_minimal_environment(tmp_path, monkeypatch):
    destination = tmp_path / "copied"
    helper = (sys.executable, "-B", "-c", "import os, sys; from pathlib import Path; "
              "assert 'OPENAI_API_KEY' not in os.environ; "
              "Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())", str(destination))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr("wairu.tui.clipboard._copy_helpers", lambda: (helper,))
    text = "Café **bold**\n    indented\n"
    assert await copy_text(text) == "desktop"
    assert destination.read_bytes() == text.encode()


def test_helpers_prefer_wayland_and_x11_uses_the_clipboard_selection(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":fixture")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-fixture")
    monkeypatch.setattr("wairu.tui.clipboard.shutil.which", lambda executable: f"/fixture/{executable}")
    assert clipboard_helpers() == (
        (("/fixture/wl-paste", "--list-types"), ("/fixture/wl-paste", "--no-newline", "--type")),
        (("/fixture/xclip", "-selection", "clipboard", "-out", "-target", "TARGETS"),
         ("/fixture/xclip", "-selection", "clipboard", "-out", "-target")),
    )


def _helper(tmp_path, targets, data, *, status=0):
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "assert sys.stdin.buffer.read() == b''\n"
        "log, targets, status, payload, mode, *rest = sys.argv[1:]\n"
        "if mode == 'targets':\n"
        "    sys.stdout.write(targets)\n"
        "    raise SystemExit(int(status))\n"
        "with Path(log).open('a') as stream:\n"
        "    stream.write(rest[0] + '\\n')\n"
        "sys.stdout.buffer.write(bytes.fromhex(payload))\n"
    )
    executable = (sys.executable, "-B", "-c", script, str(tmp_path / "targets-read"), targets, str(status), data.hex())
    return ((*executable, "targets"), (*executable, "read"))


async def test_clipboard_prefers_image_checks_its_type_and_can_fall_back_to_text(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-must-stay-in-parent")
    primary = _helper(tmp_path, "", b"", status=1)
    alternate = _helper(tmp_path, "UTF8_STRING\nimage/png\nimage/jpeg\n", b"\x89PNG\r\n\x1a\nfixture")
    result = await read_clipboard((primary, alternate))
    assert result == ClipboardImage(b"\x89PNG\r\n\x1a\nfixture", "image/png")
    assert (tmp_path / "targets-read").read_text() == "image/png\n"
    with pytest.raises(ValueError, match="do not match"):
        encode_draft_image(b"GIF89a placeholder", expected_type=result.media_type)

    text = _helper(tmp_path, "UTF8_STRING\n", "Café\nText".encode())
    assert await read_clipboard((text,), image_only=True) is None
    assert await read_clipboard((text,)) == "Café\nText"
    assert (tmp_path / "targets-read").read_text() == "image/png\nUTF8_STRING\n"


@pytest.mark.parametrize(("target", "prefix"), [
    ("text/uri-list", "# copied files\r\n"),
    ("x-special/gnome-copied-files", "cut\n"),
])
async def test_clipboard_selects_file_list_ahead_of_plain_text(tmp_path, target, prefix):
    first, second = tmp_path / "café notes #1.md", tmp_path / "snapshot.png"
    source = f"{prefix}{first.as_uri()}\r\n{second.as_uri()}\r\n"
    helper = _helper(tmp_path, f"UTF8_STRING\n{target}", source.encode())
    assert await read_clipboard((helper,)) == ClipboardFiles((first, second))
    assert await read_clipboard((helper,), image_only=True) == ClipboardFiles((first, second))
    assert (tmp_path / "targets-read").read_text() == f"{target}\n{target}\n"


@pytest.mark.parametrize("uri", [
    "file://remote.example/tmp/test.png", "file:relative.png", "file:///tmp/image%00.png",
    "file:///tmp/line%0Aend.png", "file:///tmp/image%Z0.png", "file:///tmp/image.png?sample",
])
def test_file_lists_reject_remote_paths_or_ambiguous_uri_encoding(uri):
    with pytest.raises(ValueError, match="valid local file paths"):
        clipboard_file_list(uri)


async def test_web_uri_list_preserves_text(tmp_path):
    url = "https://example.test/screenshot.png"
    helper = _helper(tmp_path, "text/uri-list", url.encode())
    assert await read_clipboard((helper,)) == url
    assert await read_clipboard((helper,), image_only=True) is None


async def test_oversized_clipboard_data_is_rejected_whole():
    with pytest.raises(ValueError, match="paste limit"):
        await _read_output((sys.executable, "-B", "-c", "print('x' * 65536)"), 64)


async def test_stalled_clipboard_helper_is_killed_and_reaped(tmp_path, monkeypatch):
    monkeypatch.setattr("wairu.tui.clipboard._READ_TIMEOUT", 0.5)
    marker = tmp_path / "clipboard-helper.pid"
    script = (
        "import os, sys, time\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(30)\n"
    )
    with pytest.raises(ValueError, match="did not respond"):
        await _read_output((sys.executable, "-B", "-c", script, str(marker)), 256)
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
