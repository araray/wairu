"""Run the NEXT Council desk against a disposable local provider and real journal."""

import json
import os
import sys
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest


def test_next_poll_preview_and_launch_across_a_terminal(tmp_path):
    avui = pytest.importorskip("avui")
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    import wairu
    from benchmarks import replacement
    from tests.unit.test_avui_app import run_terminal_case

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    entry = Path(sys.executable).with_name("wairu-next")

    def answer(_wire):
        return json.dumps(
            {
                "choice": "A",
                "rationale": "Check the boundary first.",
                "strongest_objection": "Another order may be faster.",
                "verification": "Run both cases.",
            }
        )

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(
            TERM="xterm-256color",
            PYTHONPATH=os.pathsep.join(
                str(Path(package.__file__).resolve().parents[1]) for package in (wairu, avui)
            ),
        )
        config = ["--config", str(tmp_path / "wairu.toml")]

        def cli(*args):
            code, expired, out, err = replacement.invoke(
                entry, [*config, "council", *args], env, workspace, 35
            )
            assert not expired and code == 0, (out, err, script.failures)
            return json.loads(out)

        parent = cli(
            "run",
            "--record",
            "--question",
            "Where should we start?",
            "--option",
            "A",
            "--option",
            "B",
            "--seat",
            f"reader=deepseek:{replacement.MODEL}",
            "--seat",
            "skeptic=deepseek:deepseek-reasoner",
        )["council_id"]

        def launch():
            assert len(script.requests) == 2
            return b"\r"

        command = [
            str(entry),
            *config,
            "run",
            "--engine",
            "lite",
            "--tui-backend",
            "avui",
            "--provider",
            "deepseek",
            "--model",
            replacement.MODEL,
        ]
        run_terminal_case(
            command,
            env,
            [
                ("Enter sends", f"/council polls {parent}\r".encode()),
                ("No polls recorded", b"n"),
                ("Poll name", b"crossing\tCheck the midnight boundary?\tA | B\r"),
                (("Poll plan", "reader", "skeptic"), b"s"),
                ("--expect-plan", launch),
                ("Check the boundary first.", f"/council polls {parent}\r".encode()),
                ("CLOSED  ·  crossing", b"b"),
                (("VOTE SHARE", "2 votes counted", "■■■■■■■■■■■■■■■■"), b"\x1b"),
                ("CLOSED  ·  crossing", b"\r"),
                (("SAVED RECORD", "Check the boundary first."), b"\x1b"),
                ("CLOSED  ·  crossing", b"\x1b"),
                ("Enter sends", b"/quit\r"),
            ],
            cwd=workspace,
            dimensions=(36, 120),
            visible=True,
            line_input=False,
        )
        assert len(script.requests) == 4 and not script.failures
        [child] = cli("polls", parent)
        assert child["state"] == "closed" and child["poll"]["name"] == "crossing"
