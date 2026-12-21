"""Keep the developer tour usable without a provider account or an existing profile."""

import os
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("start", ["swarm", "council", "usage"])
def test_next_tour_in_a_disposable_terminal(tmp_path, start):
    avui = pytest.importorskip("avui")
    if start == "council":
        pytest.importorskip("openai")
        pytest.importorskip("semantiscan.indexing.passages")
    from benchmarks import replacement
    from tests.unit.test_avui_app import run_terminal_case

    root = Path(replacement.__file__).resolve().parents[1]
    env = replacement.isolated_environment(tmp_path)
    env.update(
        TERM="xterm-256color",
        PYTHONPATH=os.pathsep.join([str(root), str(Path(avui.__file__).resolve().parents[1])]),
    )
    if start == "usage":
        actions = [
            ("Preparing local turn · planner".encode(), b""),
            ("Preparing local turn · coder".encode(), b""),
            (("Press Enter to open /usage view", "Enter sends"), b"\r"),
            (("CAIS", "ROUTE TOKENS", "review:planner"), b"5"),
            (("PAGE 1", "7,225 tokens", "2,600 tokens"), b"a"),
            ("NEWEST FIRST LEFT", b"\x1b[B"),
            ("Row 2 of 2", b"c"),
            (("COMPARE / SNAPSHOT", "Full coverage only"), b"\x1b"),
            ("PAGE 1", b"\x1b"),
        ]
    elif start == "swarm":
        actions = [
            (("Press Enter to open /swarm", "Enter sends"), b"\r"),
            (("REVOADA", "1/12 settled"), b"\x1bp"),
            (("12 · Collect", "2/12 settled"), b"\x1bv"),
            ("CAIS", b"\x1b"),
        ]
    else:
        actions = [
            *(
                (f"Preparing local Council · {step}".encode(), b"")
                for step in ("run", "workgroup", "poll", "polls")
            ),
            (("Press Enter to open /polls", "Enter sends"), b"\r"),
            (("FAROL", "CLOSED"), b"b"),
            (("VOTE SHARE", "2 votes counted"), b"\x1b"),
            ("CLOSED", b"2"),
            (("WORKGROUPS", "pilot · deepseek"), b"n"),
            ("Poll name", b"review\tIs this approved?\tYes | No\r"),
            ("Poll plan", b"\x1b"),
            ("Poll name", b"\x1b"),
            (("WORKGROUPS", "pilot · deepseek"), b"\x1b"),
        ]
    run_terminal_case(
        [sys.executable, "-m", "benchmarks.next_tour", start],
        env,
        [*actions, ("Enter sends", b"/quit\r")],
        cwd=tmp_path,
        dimensions=(36, 120),
        visible=False,  # Startup prints bytes before AVUI owns the screen. Strings check VT cells.
        line_input=False,
    )
    assert not list((tmp_path / "tmp").glob("next-ferry-*"))
    assert not (tmp_path / "home/.local/share/wairu").exists()
