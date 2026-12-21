"""Verify NEXT startup and the normal launcher using the same installed profile."""

import sys
import tomllib
from pathlib import Path

import pytest


def test_default_next_views_and_classic_share_one_profile(tmp_path):
    pytest.importorskip("avui")
    from benchmarks.replacement import configure
    from tests.unit.test_avui_app import run_terminal_case

    env, flags = configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.pop("NO_COLOR", None)
    env.update(TERM="xterm-256color", COLORTERM="truecolor")
    profile = Path(flags[1])
    launch = [str(Path(sys.executable).with_name("wairu-next")), "--config", str(profile)]
    settings = {"cwd": tmp_path, "visible": True, "line_input": False}
    run_terminal_case(
        launch,
        env,
        [
            (("MINUANO", "Enter sends"), b"\x1bv"),
            ("FAROL", b"/theme revoada\r"),
            ("REVOADA", b"/theme motion off --save\r"),
            ("Theme motion off", b"/theme cais --save\r"),
            ("CAIS", b"/theme status\r"),
            ("Theme cais · profile cais · motion off", b"/quit\r"),
        ],
        dimensions=(36, 120),
        **settings,
    )
    saved = profile.read_bytes()
    interactive = tomllib.loads(saved.decode())["wairu"]["interactive"]
    assert interactive["next_theme"] == "cais"
    assert interactive["next_motion"] is False
    assert "theme" not in interactive
    run_terminal_case(
        launch,
        env,
        [
            ("CAIS", b"/theme\r"),
            ("Terminal theme", b"\x1b"),
            ("Enter sends", b"/quit\r"),
        ],
        dimensions=(24, 80),
        **settings,
    )
    run_terminal_case(
        [
            str(Path(sys.executable).with_name("wairu")),
            "--config",
            str(profile),
            "run",
            "--tui-backend",
            "avui",
        ],
        env,
        [
            ("Enter sends", b"/theme status\r"),
            ("Theme terminal · profile terminal", b"/quit\r"),
        ],
        dimensions=(24, 80),
        **settings,
    )
    assert profile.read_bytes() == saved
