"""Verify NEXT startup and the normal launcher using the same installed profile."""

import json
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from threading import Lock

import pytest


def test_default_next_views_and_classic_share_one_profile(tmp_path):
    pytest.importorskip("avui")
    import wairu
    from benchmarks.replacement import configure
    from tests.unit.test_avui_app import run_terminal_case

    env, flags = configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.pop("NO_COLOR", None)
    env.update(
        TERM="xterm-256color",
        COLORTERM="truecolor",
        PYTHONPATH=str(Path(wairu.__file__).parents[1]),
    )
    profile = Path(flags[1])
    with profile.open("a") as file:
        file.write('[wairu.interactive]\ntheme = "dark"\n')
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
    assert interactive["theme"] == "dark"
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
            ("Theme dark · profile dark", b"/quit\r"),
        ],
        dimensions=(24, 80),
        **settings,
    )
    assert profile.read_bytes() == saved


def test_next_panels_in_compact_terminal(tmp_path):
    pytest.importorskip("avui")
    import wairu
    from benchmarks.replacement import configure
    from tests.unit.test_avui_app import run_terminal_case

    env, flags = configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.pop("NO_COLOR", None)
    env.update(
        TERM="xterm-256color",
        COLORTERM="truecolor",
        PYTHONPATH=str(Path(wairu.__file__).parents[1]),
    )
    launch = [str(Path(sys.executable).with_name("wairu-next")), "--config", flags[1]]
    run_terminal_case(
        launch,
        env,
        [
            ("Enter sends", b"\x1bk"),
            ("COMMAND HELP", b"council"),
            ("Consult selected models", b"\r"),
            ("Command staged", b"\x7f" * 9),
            ("Enter sends", b"\x1bu"),
            ("RUN / SNAPSHOT", b"3"),
            ("STATUS / SNAPSHOT", b"\x1bv"),
            (("FAROL", "Model route"), b"\x1b"),
            ("Enter sends", b"/usage view\r"),
            ("RUN / SNAPSHOT", b"\x1b"),
            ("Enter sends", b"/help --browse\r"),
            ("COMMAND HELP", b"\x1b"),
            ("Enter sends", b"/quit\r"),
        ],
        dimensions=(24, 80),
        cwd=tmp_path,
        visible=True,
        line_input=False,
    )


def test_both_launchers_show_a_failed_headless_check_in_the_same_workspace(tmp_path):
    pytest.importorskip("avui")
    import wairu
    from benchmarks import replacement as fixture
    from tests.unit.test_avui_app import run_terminal_case

    work = tmp_path / "project"
    work.mkdir()
    (work / "verify.py").write_text("raise ValueError('fixture failure')\n")
    check = f"{shlex.quote(sys.executable)} -B verify.py"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "verify", "run_command", {"command": check}
            assert len(self.requests) == 2
            return "The verifier reported a failure."

    normal = str(Path(sys.executable).with_name("wairu"))
    next_launcher = str(Path(sys.executable).with_name("wairu-next"))
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', "") + '\n[wairu.interactive]\ntheme="dark"\n')
        env.pop("NO_COLOR", None)
        env.update(TERM="xterm-256color", COLORTERM="truecolor", PYTHONPATH=str(Path(wairu.__file__).parents[1]))
        code, expired, out, err = fixture.invoke(
            normal, [*flags[:2], "-p", "Verify the sample.", "--engine", "lite", "--model", f"deepseek:{fixture.MODEL}",
                     "--record-turn", "--require-check", check, "--allowed-tools", "run_command",
                     "--max-tool-rounds", "2", "--output-format", "json"], env, work, 55,
        )
        assert code == 9 and not expired and not script.failures, (out, err, script.failures)
        failed = json.loads(out)
        assert failed["required_check"]["status"] == "failed"
        saved = profile.read_bytes()
        settings = {"cwd": work, "visible": True, "line_input": False, "dimensions": (24, 80)}
        run_terminal_case(
            [next_launcher, *flags[:2]], env,
            [("Enter sends", b"/status workspace view\r"), ("verification incomplete", b"\x1bv"),
             (("FAROL", "verification incomplete"), b"\x1b"), ("Enter sends", b"/quit\r")], **settings,
        )
        run_terminal_case(
            [normal, *flags[:2], "run", "--tui-backend", "avui"], env,
            [("Enter sends", b"/status workspace\r"), ("verification incomplete", b"/theme status\r"),
             ("Theme dark · profile dark", b"/quit\r")], **settings,
        )
        classic = subprocess.run(
            [normal, *flags[:2]], cwd=work, env=env, input="/status workspace\n/quit\n",
            text=True, capture_output=True, timeout=25,
        )
        assert classic.returncode == 0, classic.stderr
        assert "Latest headless turn" in classic.stdout
        assert "verification incomplete" in classic.stdout
        assert len(script.requests) == 2 and not script.failures
        assert profile.read_bytes() == saved
