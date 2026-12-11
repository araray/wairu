"""Keep the draft private and unchanged until an editor returns usable text."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("avui")

from avui.widget import WidgetConfig

from wairu.tui.draft_editor import _MAX_DRAFT_BYTES, DraftComposer, _edit_draft

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX terminal editors")


def test_editor_priority_and_invalid_override_preserve_selection(monkeypatch):
    monkeypatch.setenv("VISUAL", "visual --wait")
    monkeypatch.setenv("EDITOR", "editor")
    settings = {"command": "configured -f"}
    composer = DraftComposer(WidgetConfig("draft"), suspend=None, notice=None, setting=lambda: settings.get("command"))
    assert composer._selected_editor() == (["configured", "-f"], "Wairu config")
    assert "Editor from /editor" in composer.configure_editor('chosen "arg with spaces"')
    with pytest.raises(ValueError, match="quoting"):
        composer.configure_editor('broken "')
    assert composer._selected_editor() == (["chosen", "arg with spaces"], "/editor")
    assert "Wairu config" in composer.configure_editor("auto")
    settings.clear()
    assert composer._selected_editor() == (["visual", "--wait"], "$VISUAL")
    monkeypatch.delenv("VISUAL")
    assert composer._selected_editor() == (["editor"], "$EDITOR")


@pytest.mark.parametrize(
    ("activity", "error"),
    [
        ("raise SystemExit(7)", "status 7"),
        ("path.write_bytes(b'x' * (limit + 1))", "composer limit"),
        ("path.write_bytes(b'\\xff')", "regular UTF-8"),
        ("path.unlink(); path.symlink_to(scratch)", "regular UTF-8"),
        ("", None),
    ],
    ids=["nonzero-exit", "oversized-save", "non-utf8", "replacement-symlink", "unchanged"],
)
async def test_editor_rejects_unusable_output_and_cleans_the_private_file(tmp_path, activity, error):
    marker = tmp_path / "draft-path"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "scratch, limit, path = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])\n"
        "scratch.write_text(str(path))\n"
        f"{activity}\n"
    )
    argv = [sys.executable, "-B", "-c", script, str(marker), str(_MAX_DRAFT_BYTES)]
    if error:
        with pytest.raises(ValueError, match=error):
            await _edit_draft(argv, "Original draft")
    else:
        assert await _edit_draft(argv, "Original draft") is None
    assert not Path(marker.read_text()).parent.exists()


async def test_cancel_reaps_the_editor_before_removing_temporary_draft(tmp_path):
    marker = tmp_path / "editor.pid"
    script = (
        "import os, signal, sys\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "Path(sys.argv[1]).write_text(f'{os.getpid()}\\n{sys.argv[2]}\\n')\n"
        "while True: signal.pause()\n"
    )
    edit = asyncio.create_task(_edit_draft([sys.executable, "-B", "-c", script, str(marker)], "Draft"))
    try:
        async with asyncio.timeout(4):
            while not marker.exists() or len(marker.read_text().splitlines()) != 2:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
    finally:
        edit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await edit
    pid, path = marker.read_text().splitlines()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)
    assert not Path(path).parent.exists()
