"""The elected task claim and its native feedback survive a coordinator kill."""

import json
import shlex
import sys
import threading
import time
from pathlib import Path
from subprocess import run

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_tasks import read_board

FAULT_HOST = """
import asyncio
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions import tool_dispatch

record_call = tool_dispatch.record_board_call

async def hold_after_claim(turn, step, call, definition):
    receipt = await record_call(turn, step, call, definition)
    if call['id'].startswith('claim-'):
        Path('claim-committed').touch()
        await asyncio.Event().wait()
    return receipt

tool_dispatch.record_board_call = hold_after_claim
main()
"""


def test_shared_task_claim_survives_parent_process_loss(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    journal = SessionJournal(tmp_path / "home" / ".local/share/wairu/journal")
    prompt = "Run the board assignment review."
    workers_reached_claim = threading.Barrier(2)
    rejected = []
    adopted = []

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            names = {row["function"]["name"] for row in body.get("tools", ())}
            if fixture.TITLE in json.dumps(messages) and not names:
                return "Task Board Fixture"
            if "agent_swarm" in names:
                if fixture.native_feedback(messages, "delegate-board"):
                    return "The swarm submitted its report."
                return "delegate-board", "agent_swarm", {
                    "description": "Review the board", "prompt_template": "Board member {{item}}",
                    "items": ["alpha", "beta"],
                }
            if not {"team_task_list", "team_task_update"} <= names:
                if fixture.native_feedback(messages, "delegate-board"):
                    return "The swarm submitted its report."
                raise ValueError("Expected task board tools in the enrolled worker")
            [member] = [name for name in ("alpha", "beta") if f"Board member {name}" in json.dumps(messages)]

            def reply(call):
                exchange = fixture.native_feedback(messages, call)
                return exchange[-1][1] if len(exchange) == 2 else None

            if (listing := reply(f"list-{member}")) is None:
                return f"list-{member}", "team_task_list", {}
            pending, blocked = json.loads(listing)["tasks"]
            assert pending["id"] == "research" and pending["ready"] and pending["revision"] == 1
            assert not blocked["ready"] and blocked["blocked_by"] == ["research"]
            if (claim := reply(f"claim-{member}")) is None:
                def simultaneous():
                    workers_reached_claim.wait(timeout=30)
                    return f"claim-{member}", "team_task_update", {
                        "id": "research", "expected_revision": 1, "action": "claim",
                    }

                return simultaneous
            if "Read it and retry" in claim:
                rejected.append(member)
                return "The other worker owns the claim. GOAL_COMPLETE"
            pinned = json.loads(claim)["task"]
            assert pinned["owner"]["generation"] == 1 and pinned["revision"] == 2
            if (stale := reply("old-claim-submit")) is None:
                return "old-claim-submit", "team_task_update", {
                    "id": "research", "expected_revision": 2, "action": "submit", "report": "Old generation",
                }
            assert "different worker position" in stale
            if (takeover := reply("adopt-claim")) is None:
                return "adopt-claim", "team_task_update", {"id": "research", "expected_revision": 2, "action": "adopt"}
            fresh = json.loads(takeover)["task"]
            assert fresh["revision"] == 3 and fresh["owner"]["generation"] == 2
            assert fresh["owner"]["worker_id"] == pinned["owner"]["worker_id"]
            if (submit := reply("submit-claim")) is None:
                return "submit-claim", "team_task_update", {
                    "id": "research", "expected_revision": 3, "action": "submit", "report": "Reviewed both paths.",
                }
            assert json.loads(submit)["task"]["state"] == "submitted"
            adopted.append(member)
            return "Exact report submitted. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as address:
        env, _ = fixture.configure("wairu", tmp_path, address)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = ["--config", str(tmp_path / "wairu.toml")]
        run_args = [*config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                    "--model", fixture.MODEL]

        def cli(*flags, ok=True):
            result = run([entry, *config, *flags], env=env, cwd=workspace, capture_output=True, text=True, timeout=30)
            assert (result.returncode == 0) == ok, result.stderr
            return json.loads(result.stdout) if ok else result.stderr

        parent = "owner"
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
        board = cli("swarm", "board", "create", "--parent", parent)["id"]
        options = ("--parent", parent)
        cli("swarm", "board", "add", board, "research", "Review sources", "--description", "Collect evidence.", *options)
        cli("swarm", "board", "add", board, "ship", "Decide on the report", "--description", "Consider the finding.",
            "--depends", "research", *options)
        cycle = cli("swarm", "board", "update", board, "research", "1", "dependencies", "--depends", "ship", *options, ok=False)
        assert "dependency cycle" in cycle
        assert "Unknown task board" in cli("swarm", "board", "show", board, "--parent", "other", ok=False)

        command = [sys.executable, "-c", FAULT_HOST, *run_args, "--record-turns", "--session", parent]
        with Peer(command, env, workspace, 80, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            args = shlex.join(["/swarm", "on", "--guarded-stream", "--budget", budget,
                               "--route", f"deepseek/{fixture.MODEL}", "--board", board])
            peer.send(f"{args}\r".encode())
            peer.terminal(b"Local swarm on.")
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            deadline = time.monotonic() + 55
            while True:
                batches = journal.streams(str(workspace), "swarm")
                if batches and (workspace / "claim-committed").exists():
                    roster = read_swarm(journal, str(workspace), batches[0]["id"])
                    if any(row["state"] == "completed" for row in roster["members"]):
                        break
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            peer.kill()

        [turn] = cli("turn", "list")
        prior = read_board(journal, str(workspace), parent, board)
        owner = prior["tasks"][0]["owner"]
        assert owner["generation"] == 1 and prior["tasks"][0]["revision"] == 2
        assert len(rejected) == 1 and prior["tasks"][1]["state"] == "pending"
        with Peer([entry, *run_args, "--resume-turn", turn["id"]], env, workspace, 90, tmp_path / "recovery.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {owner['batch']} --generation 1 --member {owner['member']}\r".encode())
            peer.terminal(b"The swarm submitted its report.")
            peer.send(f"/swarm board {board}\r".encode())
            peer.terminal(b"Swarm tasks")
            peer.terminal(b"r4")
            peer.terminal(b"submitted")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        final = cli("swarm", "board", "show", board, *options)
        report, dependent = final["tasks"]
        assert report["revision"] == 4 and report["state"] == "submitted"
        assert report["submission"]["report"] == "Reviewed both paths." and not dependent["ready"]
        assert len(adopted) == 1 and not script.failures
        assert report["owner"]["worker_id"] == owner["worker_id"] and report["owner"]["generation"] == 2
        result = cli("swarm", "board", "update", board, "research", "3", "accept", "--reason", "Checked.", *options, ok=False)
        assert "revision 4" in result
        cli("swarm", "board", "update", board, "research", "4", "accept", "--reason", "Checked.", *options)
        final = cli("swarm", "board", "show", board, *options)
        assert final["tasks"][1]["ready"] and final["tasks"][0]["state"] == "completed"
        timeline = cli("swarm", "timeline", owner["batch"])
        assert timeline["batch_id"] == owner["batch"]
        history = cli("swarm", "board", "history", board, "--after", "3", "--limit", "4", *options)
        assert history["next_after"] == final["at"] == 7
        assert [event["task"]["state"] for event in history["events"]] == ["claimed", "claimed", "submitted", "completed"]
        assert [event["task"]["last_worker_action"]["action"] for event in history["events"][:3]] == ["claim", "adopt", "submit"]
        assert history["events"][0]["task"]["owner"] == owner
        cli("swarm", "board", "revoke", board, *options)
        frozen = cli("swarm", "board", "history", board, "--after", "7", *options)
        assert frozen["revoked"] and [event["kind"] for event in frozen["events"]] == ["board.revoked"]
