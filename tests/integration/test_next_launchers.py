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


def test_both_launchers_follow_a_failed_headless_check_to_its_repair(tmp_path):
    pytest.importorskip("avui")
    import wairu
    from benchmarks import replacement as fixture
    from tests.unit.test_avui_app import run_terminal_case

    work = tmp_path / "project"
    work.mkdir()
    answer = work / "answer.txt"
    answer.write_text("old\n")
    verifier_runs = work / "verifier-runs.txt"
    (work / "verify.py").write_text(
        "from pathlib import Path\n"
        "answer = Path('answer.txt').read_text().strip()\n"
        "with Path('verifier-runs.txt').open('a') as receipt:\n"
        "    print(answer, file=receipt)\n"
        "assert answer == 'new', 'the fixture still needs a repair'\n"
    )
    check = f"{shlex.quote(sys.executable)} -B verify.py"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request in (1, 4):
                return f"verify-{request}", "run_command", {"command": check}
            if request == 3:
                return "edit", "edit_file", {"path": "answer.txt", "edits": [{"old": "old", "new": "new"}]}
            assert request in (2, 5)
            return "The verifier passed." if request == 5 else "The verifier reported a failure."

    normal = str(Path(sys.executable).with_name("wairu"))
    next_launcher = str(Path(sys.executable).with_name("wairu-next"))
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', "") + '\n[wairu.interactive]\ntheme="dark"\n')
        env.pop("NO_COLOR", None)
        env.update(TERM="xterm-256color", COLORTERM="truecolor", PYTHONPATH=str(Path(wairu.__file__).parents[1]))

        def cli(*args, expected=0, cut=None):
            executable = sys.executable if cut else normal
            command = [*(["-c", cut] if cut else []), *flags[:2], *args]
            code, expired, out, err = fixture.invoke(executable, command, env, work, 55)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return out

        scope = "edit_file,run_command"
        failed = json.loads(cli("-p", "Set answer.txt to new and verify it.", "--engine", "lite",
                                "--model", f"deepseek:{fixture.MODEL}", "--record-turn", "--require-check", check,
                                "--tool-scope", scope, "--allowed-tools", scope, "--max-tool-rounds", "2",
                                "--output-format", "json", expected=9))
        assert failed["required_check"]["status"] == "failed"
        root = failed["turn_id"]
        cut_after_edit = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == 'tool.result' and body['result']['tool_name'] == 'edit_file':
        os._exit(74)

CodingReceipts.add = add
main()
"""
        interrupted = cli("turn", "repair", root, "--output-format", "jsonl", expected=74, cut=cut_after_edit)
        [child] = [frame["turn_id"] for line in interrupted.splitlines()
                   if (frame := json.loads(line))["type"] == "turn.opened"]
        assert answer.read_text() == "new\n"
        snapshot = json.loads(cli("turn", "recovery", root, "--json"))
        followup = snapshot["repair_followup"]
        assert followup == {"turn_id": child, "through_seq": followup["through_seq"], "state": "open",
                            "attempt": 1, "limit": 1}
        child_snapshot = json.loads(cli("turn", "recovery", child, "--json"))
        assert child_snapshot["repair_attempt"] == {"attempt": 1, "limit": 1, "root_turn_id": root,
                                                   "source_turn_id": root}
        assert followup["through_seq"] == child_snapshot["through_seq"]
        saved = profile.read_bytes()
        settings = {"cwd": work, "visible": True, "line_input": False, "dimensions": (24, 80)}
        run_terminal_case(
            [next_launcher, *flags[:2]], env,
            [("Enter sends", b"/status workspace view\r"), ("Lite repair 1/1", b"\x1b[B"),
             ("Saved repair · 1 of 1 · open through", b"\x1bv"),
             (("FAROL", "Saved repair · 1 of 1"), b"\x1b"), ("Enter sends", b"/quit\r")], **settings,
        )
        run_terminal_case(
            [normal, *flags[:2], "run", "--tui-backend", "avui"], env,
            [("Enter sends", b"/status workspace\r"), ("Saved repair", b"/theme status\r"),
             ("Theme dark · profile dark", b"/quit\r")], **{**settings, "dimensions": (36, 120)},
        )
        classic = subprocess.run(
            [normal, *flags[:2]], cwd=work, env=env, input="/status workspace\n/quit\n",
            text=True, capture_output=True, timeout=25,
        )
        assert classic.returncode == 0, classic.stderr
        assert "Latest headless turn" in classic.stdout
        assert "verification incomplete" in classic.stdout
        assert "Saved repair" in classic.stdout and "1 of 1" in classic.stdout
        assert len(script.requests) == 3 and verifier_runs.read_text().splitlines() == ["old"]
        assert profile.read_bytes() == saved

        resumed = json.loads(cli("turn", "repair", root, "--output-format", "json"))
        assert resumed["turn_id"] == child and resumed["required_check"]["status"] == "passed"
        snapshot = json.loads(cli("turn", "recovery", root, "--json"))
        assert snapshot["repair_followup"]["state"] == "closed"
        assert snapshot["repair_followup"]["turn_id"] == child
        assert snapshot["repair_followup"]["required_check"] == "passed"
        text = cli("turn", "recovery", root).decode()
        assert f"Inspect saved repair · wairu turn recovery {child}" in text
        assert "inspect a new repair" not in text
        assert len(script.requests) == 5 and verifier_runs.read_text().splitlines() == ["old", "new"]
