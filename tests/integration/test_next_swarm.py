"""Drive live, receipt-backed Swarm progress through the NEXT console entry."""

import asyncio
import os
import sys
from pathlib import Path

import pytest


def test_next_progress_observes_an_external_worker_and_follows_the_cursor(tmp_path):
    avui = pytest.importorskip("avui")
    import wairu
    from benchmarks.replacement import configure
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    env, flags = configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.update(
        TERM="xterm-256color",
        PYTHONPATH=os.pathsep.join(
            str(Path(package.__file__).resolve().parents[1]) for package in (wairu, avui)
        ),
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    profile = Path(flags[1])
    with profile.open("a") as config:
        config.write('\n[wairu.interactive]\nnext_theme="revoada"\nnext_motion=false\n')
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    batch = SwarmReceipts(journal, str(workspace.resolve()), "terminal-test")

    async def begin():
        await batch.record(
            "open",
            "batch.opened",
            {
                "version": 1,
                "session_id": batch.parent,
                "description": "Port review",
                "items": [f"Check route {i}" for i in range(1, 13)],
                "member_control": 1,
            },
        )
        await batch.member_event(1, None)

    def complete():
        asyncio.run(batch.member_event(1, SubagentResult(ok=True, summary="Checked the route")))
        return b"\x1b[B"

    with batch.claim():
        asyncio.run(begin())
        run_terminal_case(
            [
                str(Path(sys.executable).with_name("wairu-next")),
                "--config",
                str(profile),
                "run",
                "--tui-backend",
                "avui",
                "--no-record-turns",
            ],
            env,
            [
                ("Enter sends", f"/swarm watch {batch.id}\r".encode()),
                (("0/12 settled", "11 queued"), complete),
                (("1/12 settled", ">1 completed"), b"\x1bp"),
                ("12 · Check route 12", b"\x1bv"),
                (("CAIS", "1/12 settled"), b"\x1b"),
                ("Enter sends", b"/quit\r"),
            ],
            cwd=workspace,
            dimensions=(36, 120),
            visible=True,
            line_input=False,
        )
