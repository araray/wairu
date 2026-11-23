"""Use a recorded plan, a recovered coordinator draft, and the live swarm board."""

import json
import sys
import threading
import time
from pathlib import Path
from subprocess import run

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.session_plans import read_plan
from wairu.sessions.swarm_task_proposals import list_proposals

_FAULT_HOST = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import tool_dispatch

record = tool_dispatch.record_lead_call
async def hold(self, step, call, definition):
    result = await record(self, step, call, definition)
    if call['id'] == 'task-draft-original':
        Path('draft-committed').touch()
        await asyncio.Event().wait()
    return result

tool_dispatch.record_lead_call = hold
main()
"""


def test_coordinator_drafts_and_recovers_before_publishing_a_reviewed_graph(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    parent = "owner"
    journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
    criteria = [{"id": "behavior", "description": "Verify the result returns two.", "checks": ["behavior"]}]
    tasks = [
        {"id": "verify", "subject": "Check the result", "description": "Run the enrolled check.",
         "depends": ["inspect"], "criterion_id": "behavior"},
        {"id": "inspect", "subject": "Read the evidence", "description": "Inspect the scoped fixture."},
    ]
    restored = []
    worker_views = []

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.stage = "plan"

        def answer(self, body):
            messages = body["messages"]
            functions = {row["function"]["name"] for row in body.get("tools", ())}

            def reply(call):
                exchange = fixture.native_feedback(messages, call)
                return exchange[-1][1] if len(exchange) == 2 else None

            if fixture.TITLE in json.dumps(messages) and not functions:
                return "Swarm plan fixture"
            if self.stage == "plan":
                assert "submit_plan" in functions and not {
                    "team_task_board", "team_task_propose", "team_task_create", "team_task_assign",
                } & functions
                if reply("plan-draft") is None:
                    return "plan-draft", "submit_plan", {"markdown": "# Validate the change\nInspect and verify behavior.",
                                                         "criteria": criteria}
                return "Plan ready for the operator."
            if self.stage in {"original", "fresh"}:
                assert {"team_task_board", "team_task_propose"} <= functions
                key = f"board-input-{self.stage}"
                if (base := reply(key)) is None:
                    return key, "team_task_board", {}
                board = json.loads(base)
                plan = board["approved_plan"]
                assert plan["criteria"] == criteria
                arguments = {"expected_at": board["at"], "plan_at": plan["at"], "plan_digest": plan["digest"], "tasks": tasks}
                if self.stage == "original":
                    if (cycle := reply("cyclic-draft")) is None:
                        return "cyclic-draft", "team_task_propose", {**arguments, "tasks": [tasks[0], {**tasks[1], "depends": ["verify"]}]}
                    assert "dependency cycle" in cycle
                draft = f"task-draft-{self.stage}"
                if (receipt := reply(draft)) is None:
                    return draft, "team_task_propose", arguments
                record = json.loads(receipt)
                assert record["state"] == "proposed" and record["tasks"] == ["verify", "inspect"]
                restored.append(record)
                return "Original graph awaiting review." if self.stage == "original" else "Fresh graph awaiting review."
            if "team_task_create" in functions:
                assert self.stage == "direct"
                if (result := reply("direct-task")) is None:
                    return "direct-task", "team_task_create", {"expected_at": 4, "tasks": [
                        {"id": "record", "subject": "Record the results", "description": "Keep a short summary.", "depends": ["verify"]},
                    ]}
                assert json.loads(result)["state"] == "published"
            if "team_task_list" in functions:
                assert not {"team_task_propose", "team_task_create", "team_task_assign"} & functions
                search = "inspect-tasks"
                if (listing := reply(search)) is None:
                    return search, "team_task_list", {}
                view = json.loads(listing)
                current = {task["id"]: task for task in view["tasks"]}
                assert current["inspect"]["ready"] and current["verify"]["blocked_by"] == ["inspect"]
                assert current["record"]["blocked_by"] == ["verify"]
                worker_views.append(current)
                return "Saw the reviewed graph. GOAL_COMPLETE"
            if (swarm := reply("start-workers")) is None:
                return "start-workers", "agent_swarm", {"description": "Review graph", "prompt_template": "Inspect {{item}}",
                                                       "items": ["scope", "readiness"]}
            worker = json.loads(swarm)["members"][0]["agent_id"]
            assert "team_task_assign" in functions
            if (offer := reply("assign-inspection")) is None:
                return "assign-inspection", "team_task_assign", {"id": "inspect", "expected_revision": 1, "worker_id": worker}
            assert json.loads(offer)["task"]["offer"]["worker_id"] == worker
            return "The inspection was offered."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = ["--config", str(tmp_path / "wairu.toml")]
        launch = [*config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]

        def cli(*flags, ok=True):
            response = run([entry, *config, *flags], cwd=workspace, env=env, capture_output=True, text=True, timeout=35)
            assert (response.returncode == 0) == ok, response.stderr
            return json.loads(response.stdout) if ok else response.stderr

        options = ("--parent", parent)
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
        board = cli("swarm", "board", "create", *options)["id"]
        scope = journal, str(workspace), parent, board
        on = f"/swarm on --board {board} --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}\r".encode()

        with Peer([sys.executable, "-c", _FAULT_HOST, *launch, "--record-turns", "--session", parent],
                  env, workspace, 75, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(on)
            peer.terminal(b"Local swarm on.")
            peer.send(b"/plan on\r")
            peer.terminal(b"Plan mode is active.")
            peer.send(b"Plan the scoped work.\r")
            peer.terminal(b"Plan ready for the operator.")
            plan = read_plan(journal, str(workspace), parent)
            peer.send(f"/plan accept {plan['revision']} {plan['digest']}\r".encode())
            peer.terminal(b"Plan accepted.")
            script.stage = "original"
            peer.send(b"Propose the tasks from the reviewed plan.\r")
            deadline = time.monotonic() + 26
            while not (workspace / "draft-committed").exists():
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(0.04)
            peer.kill()

        [draft] = list_proposals(*scope)["proposals"]
        assert draft["eligibility"] == "ready" and not cli("swarm", "board", "show", board, *options)["tasks"]
        cli("swarm", "board", "add", board, "baseline", "Baseline", "--description", "Read the existing scope.", *options)
        stale = cli("swarm", "board", "decide-proposal", board, draft["id"], draft["digest"], "accept",
                    "--reason", "Reviewed before the change.", *options, ok=False)
        assert "board changed" in stale

        with Peer([entry, *launch, "--resume-turn", draft["source"]["turn"]], env, workspace, 100,
                  tmp_path / "review.log") as peer:
            peer.terminal(b"Original graph awaiting review.")
            assert restored[0]["id"] == draft["id"] and restored[0]["digest"] == draft["digest"]
            peer.send(on)
            peer.terminal(b"Local swarm on.")
            script.stage = "fresh"
            peer.send(b"Refresh the proposed tasks on the current board.\r")
            peer.terminal(b"Fresh graph awaiting review.")
            peer.send(f"/swarm board {board}\r".encode())
            peer.terminal(b"Swarm tasks")
            peer.send(b"p")
            peer.terminal(b"Task proposals")
            peer.send(b"\r")
            peer.terminal(b"Review task proposal")
            peer.terminal(b"Criterion behavior")
            peer.send(b"/accept Checked the proposed prerequisites.\r")
            peer.terminal(b"Proposal accepted")
            peer.send(b"\x1b")
            peer.terminal(b"Fresh graph awaiting review.")
            script.stage = "direct"
            peer.send(b"Add the reporting task and offer the inspection to a reviewer.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"The inspection was offered.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        original, refreshed = restored
        published = cli("swarm", "board", "proposal", board, refreshed["id"], *options)
        assert published["state"] == "accepted" and published["reason"] == "Checked the proposed prerequisites."
        assert original["id"] != published["id"] and [row["id"] for row in published["published"]] == ["verify", "inspect"]
        current = cli("swarm", "board", "show", board, *options)
        baseline, verify, inspect, record = current["tasks"]
        assert baseline["id"] == "baseline" and verify["blocked_by"] == [inspect["id"]]
        assert verify["criterion_plan"]["digest"] == plan["digest"] and verify["proposal"]["digest"] == published["digest"]
        assert record["coordinator"]["call_id"] == "direct-task"
        assert not inspect["ready"] and inspect["state"] == "pending" and inspect["revision"] == 2
        assert inspect["offer"]["coordinator"]["call_id"] == "assign-inspection"
        assert len(worker_views) == 2 and not script.failures
