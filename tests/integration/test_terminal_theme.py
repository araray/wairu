"""Exercise a theme handoff from the classic REPL to the installed AVUI terminal."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_saved_classic_theme_opens_in_avui_with_the_same_profile(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    env, flags = fixture.configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.pop("NO_COLOR", None)
    env.update(TERM="xterm-256color", COLORTERM="truecolor")
    profile = tmp_path / "theme profile.toml"
    Path(flags[1]).rename(profile)
    path = Path(sys.executable).with_name("wairu")
    command = [str(path), "--config", str(profile)]
    classic = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        timeout=25,
        text=True,
        capture_output=True,
        input="/theme status\n/theme dark\n/theme light --save\n/quit\n",
    )
    assert classic.returncode == 0, classic.stderr
    assert f"wairu --config '{profile}' run --tui-backend avui" in classic.stdout
    assert "AVUI theme preference · terminal" in classic.stdout
    assert "Theme light · saved to" in classic.stdout
    assert "theme = \"light\"" in profile.read_text()

    live_log = tmp_path / "avui-theme.log"
    with Peer([*command, "run", "--tui-backend", "avui"], env, tmp_path, 40, live_log) as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/theme status\r")
        peer.terminal("Theme light · profile light".encode())
        peer.send(b"/theme dark\r")
        peer.terminal("Theme dark · this terminal".encode())
        assert "theme = \"light\"" in profile.read_text()
        peer.send(b"/theme high-contrast --save\r")
        peer.terminal("Theme high-contrast · saved".encode())
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    assert "theme = \"high-contrast\"" in profile.read_text()
    colors = live_log.read_bytes()
    assert b"48;2;243;246;249" in colors and b"48;2;20;28;36" in colors

    with profile.open("a") as stream:
        stream.write('tui = true\ntui_backend = "avui"\n')
    with Peer(command, env, tmp_path, 40, tmp_path / "avui-theme-reopened.log") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/theme status\r")
        peer.terminal("Theme high-contrast · profile high-contrast".encode())
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
