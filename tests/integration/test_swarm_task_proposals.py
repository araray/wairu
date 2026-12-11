"""Use a recorded plan, a recovered coordinator draft, and the live swarm board."""

import json
import select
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


def test_spec_board_imports_exact_tasks_and_runs_the_native_worker_claim_loop(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    item = workspace / "openspec/changes/health"
    item.mkdir(parents=True)
    (workspace / "openspec/config.yaml").write_text("schema: spec-driven\n")
    source = item / "proposal.md"
    text = "# Health evidence\nRequire a degraded status for a timeout.\n"
    source.write_text(text)
    checklist = b"- [ ] 1.1 Inspect the health evidence.\r\n- [ ] 1.2 Review the findings.\r\n- [x] 1.3 Define the check.\r\n"
    (item / "tasks.md").write_bytes(checklist)
    parent = "spec-owner"

    class Script:
        lock = threading.Lock()
        requests, failures = [], []

        def answer(self, body):
            messages = body["messages"]
            functions = {row["function"]["name"] for row in body.get("tools", ())}

            def reply(call):
                exchange = fixture.native_feedback(messages, call)
                return json.loads(exchange[-1][1]) if len(exchange) == 2 else None

            if fixture.TITLE in json.dumps(messages) and not functions:
                return "Review spec evidence"
            if "team_task_list" in functions:
                prompt = next(msg["content"] for msg in messages if msg["role"] == "user")
                first = "Inspect evidence" in prompt
                key = "1-1" if first else "1-2"
                if (view := reply("list")) is None:
                    return "list", "team_task_list", {"id": key}
                task = view["task"]
                assert "/" in view["worker_id"]
                assert task["spec_task"]["task"]["id"] == ("1.1" if first else "1.2")
                if not first:
                    assert task["blocked_by"] == ["1-1"] and not task["ready"]
                    return "Review is waiting for the inspection. GOAL_COMPLETE"
                assert task["spec_task"]["sources"][0]["lines"] == ["Require a degraded status for a timeout."]
                if (claimed := reply("claim")) is None:
                    assert task["ready"]
                    return "claim", "team_task_update", {"id": key, "action": "claim", "expected_revision": 1}
                if reply("submit") is None:
                    assert claimed["task"]["state"] == "claimed"
                    assert claimed["task"]["owner"]["worker_id"] == view["worker_id"]
                    return "submit", "team_task_update", {"id": key, "action": "submit", "expected_revision": 2,
                                                          "report": "The proposal requires degraded status on timeout."}
                return "Inspection submitted. GOAL_COMPLETE"
            if reply("run-workers") is None:
                return "run-workers", "agent_swarm", {
                    "description": "Check imported task board evidence", "prompt_template": "{{item}}",
                    "items": ["Inspect evidence", "Check follow-up readiness"],
                }
            return "Imported spec task evidence reviewed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = flags[:2]

        def cli(*args, status=0):
            code, expired, output, error = fixture.invoke(entry, [*config, *args], env, workspace, 45)
            assert not expired and code == status and not script.failures, (output, error, script.failures)
            return json.loads(output)

        args = ["openspec", "--item", "health", "--depends", "1.2=1.1",
                "--source", "1.1=openspec/changes/health/proposal.md:2-2"]
        flags_parent = ["--parent", parent]
        report = cli("spec", "board", *args, *flags_parent, "--preview")
        board = report["board"]
        assert report["new_tasks"] == ["1-1", "1-2"] and report["board_at"] is None
        assert not script.requests
        cyclic = cli("spec", "board", *args, *flags_parent, "--depends", "1.1=1.2", status=2)
        assert "cycle" in cyclic["message"]
        source.write_text(text + "Changed source.\n")
        stale = cli("spec", "board", *args, *flags_parent, "--expect-plan", report["sha256"], status=2)
        assert stale["code"] == "plan_changed" and not script.requests
        source.write_text(text)
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
        launch = [entry, *config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider",
                  "deepseek", "--model", fixture.MODEL, "--record-turns", "--session", parent]
        with Peer(launch, env, workspace, 100, tmp_path / "spec-board.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(("/spec board " + " ".join(args) + f" --expect-plan {report['sha256']}\r").encode())
            peer.terminal(b"Spec board")
            peer.terminal(b"Inspect the health evidence.")
            peer.send(f"/swarm on --board {board} --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}\r".encode())
            peer.terminal(b"Local swarm on.")
            peer.send(b"Run the two imported requirements review assignments.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"Imported spec task evidence reviewed.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0 and not script.failures
        state = cli("swarm", "board", "show", board, *flags_parent)
        first, second = state["tasks"]
        assert first["state"] == "submitted" and first["revision"] == 3
        assert second["blocked_by"] == ["1-1"]
        accepted = cli("swarm", "board", "update", board, "1-1", "3", "accept",
                       "--reason", "Verified the cited requirement.", *flags_parent)
        assert accepted["state"] == "completed"
        state = cli("swarm", "board", "show", board, *flags_parent)
        assert state["tasks"][1]["ready"]
        retry = cli("spec", "board", *args, *flags_parent, "--expect-plan", report["sha256"])
        assert retry["board_at"] == state["at"] and retry["reused"] == ["1-1", "1-2"] and not retry["published"]
        assert (item / "tasks.md").read_bytes() == checklist


def test_coordinator_drafts_and_recovers_before_publishing_a_reviewed_graph(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer
    from wairu.sessions.coding_receipts import pending_interactive_in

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

    def drain_turn(peer):
        deadline = time.monotonic() + 18
        while True:
            with journal.transaction() as db:
                if pending_interactive_in(db, str(workspace), parent) is None:
                    return
            assert peer.process.poll() is None and time.monotonic() < deadline
            if select.select([peer.output], [], [], 0.05)[0]:
                peer.read("the recorded turn closing")

    def slash(peer, raw, marker):
        peer.send(raw)
        if peer.terminal(marker, b"Enter runs it") != marker:
            peer.send(b"\r")
            peer.terminal(marker)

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
            peer.terminal(b"Plan ready for review.")
            drain_turn(peer)
            plan = read_plan(journal, str(workspace), parent)
            peer.send(f"/plan accept {plan['revision']} {plan['digest']}\r".encode())
            deadline = time.monotonic() + 15
            kept = False
            while read_plan(journal, str(workspace), parent)["state"] != "accepted":
                assert peer.process.poll() is None and time.monotonic() < deadline
                if select.select([peer.output], [], [], 0.05)[0]:
                    peer.read("the recorded plan acceptance")
                if not kept and b"Enter runs it" in peer.buffer:
                    peer.send(b"\r")
                    kept = True
            script.stage = "original"
            peer.send(b"Propose the tasks from the reviewed plan.\r")
            deadline = time.monotonic() + 26
            while not (workspace / "draft-committed").exists():
                assert peer.process.poll() is None and time.monotonic() < deadline
                if select.select([peer.output], [], [], 0.05)[0]:
                    peer.read("the journaled coordinator draft")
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
            drain_turn(peer)
            slash(peer, on, b"Local swarm on.")
            script.stage = "fresh"
            peer.send(b"Refresh the proposed tasks on the current board.\r")
            peer.terminal(b"Fresh graph awaiting review.")
            drain_turn(peer)
            slash(peer, f"/swarm board {board}\r".encode(), b"Swarm tasks")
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
            drain_turn(peer)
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
