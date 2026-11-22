"""Exercise native nested review scope, capacity and coordinator recovery."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_timeline import inspect_swarm_timeline

PAUSE_CHILD = """
import asyncio
import os
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = SwarmReceipts.record
add = RecordedWorkerTurn.add
cut = os.environ['WAIRU_FIXTURE_NESTED_CUT']

async def stop_after_receipt():
    Path('nested-cut-recorded').touch()
    await asyncio.Future()

async def pause(self, command, kind, body, **kwargs):
    await record(self, command, kind, body, **kwargs)
    if cut == 'sealed' and kind == 'batch.closed' and body.get('coding_result'):
        [opening] = self.journal.events(self.workspace, 'swarm', self.id, limit=1)
        if opening['body'].get('parent_effect', {}).get('root_batch'):
            await stop_after_receipt()

async def pause_request(self, kind, key, **body):
    await add(self, kind, key, **body)
    if cut == 'undispatched' and self.worker.nested_parent and kind == 'attempt.started' and body['step'] == 0:
        await stop_after_receipt()

SwarmReceipts.record = pause
RecordedWorkerTurn.add = pause_request
main()
"""

START = "Cross-check the fixture with a lead and an independent reviewer."
FINAL = "Q06_NESTED_REVIEW_END"
ORIGINAL = "Original sample content."


class NestedScript:
    def __init__(self, cut):
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.lead_system = None
        self.child_sends = 0
        self.cap_refusals = 0
        self.cut = cut
        self.leaf_entered = threading.Event()
        self.release_leaf = threading.Event()
        self.original_request = None

    def answer(self, body):
        messages = body["messages"]
        query = messages[-1]["content"]
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if query == START:
            assert "agent_swarm" in tools and "delegate_review" not in tools
            return "top", "agent_swarm", {
                "description": "Review", "prompt_template": "Review {{item}}", "items": ["lead", "sibling"],
            }
        feedback = [row for row in messages if row["role"] == "tool"]
        if query.startswith("Use the tool results above"):
            report = json.loads(feedback[-1]["content"])
            assert len(report["members"]) == 2
            if self.cut == "stop":
                assert not report["ok"] and report["members"][0]["cancelled"] and report["members"][1]["ok"]
            else:
                assert report["ok"]
            return FINAL
        assert body["stream"]
        if query.endswith("Review sibling"):
            return "Independent review complete. GOAL_COMPLETE"
        if query.endswith("Review lead"):
            assert "delegate_review" in tools and "agent_swarm" not in tools
            self.lead_system = messages[0]["content"]
            return "child", "delegate_review", {
                "description": "Confirm file sample", "prompt_template": "Inspect {{item}}", "items": ["leaf"],
            }
        if query.endswith("Inspect leaf"):
            self.child_sends += 1
            assert "read_file_lines" in tools and not {"delegate_review", "agent_swarm", "run_command"} & tools
            assert messages[0]["content"] == self.lead_system
            assert "Review lead" not in json.dumps(messages)
            if self.cut in {"sent", "stop"}:
                if self.child_sends == 1:
                    self.original_request = body

                    def pause():
                        self.leaf_entered.set()
                        assert self.release_leaf.wait(25)
                        return None

                    return pause
                assert self.original_request == body
            return "read-leaf", "read_file_lines", {"path": "sample.txt"}
        last = feedback[-1]
        if last["tool_call_id"] == "read-leaf":
            self.child_sends += 1
            assert ORIGINAL in last["content"]
            return "Leaf confirmed original sample. GOAL_COMPLETE"
        if last["tool_call_id"] == "child":
            result = json.loads(last["content"])
            assert result["ok"] and result["members"][0]["summary"] == "Leaf confirmed original sample."
            return "overflow", "delegate_review", {
                "description": "Another opinion", "prompt_template": "Inspect {{item}}", "items": ["overflow leaf"],
            }
        assert last["tool_call_id"] == "overflow"
        assert "Nested reviewer capacity exhausted" in last["content"]
        self.cap_refusals += 1
        return "Lead retained the exact original review. GOAL_COMPLETE"


@pytest.mark.parametrize("cut", ["sealed", "undispatched", "sent", "stop"])
def test_recovers_one_native_nested_review_without_repeating_its_effect(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sample = workspace / "sample.txt"
    sample.write_text(ORIGINAL + "\n")
    script = NestedScript(cut)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(tmp_path / "wairu.toml")]

        def cli(*args):
            code, expired, output, error = fixture.invoke(command[0], [*command[1:], *args], env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        launch = [*command[3:], "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with Peer([sys.executable, "-c", PAUSE_CHILD, *launch, "--record-turns", "--session", "owner"],
                  {**env, "WAIRU_FIXTURE_NESTED_CUT": cut}, workspace, 40, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/swarm on --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL} "
                       "--nested-reviewers 1\r").encode())
            peer.terminal(b"Local swarm on.")
            peer.send(START.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            deadline = time.monotonic() + 25
            while not ((workspace / "nested-cut-recorded").exists() or script.leaf_entered.is_set()):
                assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                time.sleep(.025)
            [nested, root] = journal.streams(str(workspace), "swarm")
            while read_swarm(journal, str(workspace), root["id"])["members"][1]["state"] != "completed":
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)
            if cut == "stop":
                cli("swarm", "stop", root["id"], "--member", "1", "--generation", "1")
                peer.terminal(FINAL.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            else:
                peer.kill()
            script.release_leaf.set()

        report = inspect_swarm_timeline(journal, str(workspace), nested["id"])
        original = cli("swarm", "status", nested["id"])
        assert original["budget_id"] == budget and report["parent"]["root_batch"] == root["id"]
        assert report["parent"]["kind"] == "worker" and report["parent"]["member"] == 1
        root_timeline = inspect_swarm_timeline(journal, str(workspace), root["id"], 1)
        [link] = [row for row in root_timeline["worker_events"] if row.get("nested_batch")]
        assert link["nested_batch"] == nested["id"] and link["sequence"] == report["parent"]["start_sequence"]
        if cut == "stop":
            roster = cli("swarm", "status", root["id"])
            assert [item["state"] for item in roster["members"]] == ["cancelled", "completed"]
            assert original["state"] == "cancelled" and script.child_sends == 1
            assert cli("budget", "show", budget, "--attempts")["held"] > 0 and not script.failures
            return
        if cut == "sealed":
            assert original["members"][0]["result"]["summary"] == "Leaf confirmed original sample."
            assert script.child_sends == 2
            sample.write_text("Changed sample content.\n")
        else:
            assert script.child_sends == int(cut == "sent")
        [turn] = journal.streams(str(workspace), "coding", limit=1)
        generation = 1
        retry = ""
        if cut == "sent":
            with Peer([*command[:3], *launch, "--resume-turn", turn["id"]],
                      env, workspace, 35, tmp_path / "declined.log") as peer:
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {root['id']} --generation 1 --member 1\r".encode())
                peer.terminal(b"has unsettled child requests")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert script.child_sends == 1
            parked = cli("swarm", "status", nested["id"])
            assert parked["generation"] == 2
            assert parked["members"][0]["result"]["recovery_state"] == "provider_outcome_unknown"
            generation, retry = 2, " --retry-unknown"
        with Peer([*command[:3], *launch, "--resume-turn", turn["id"]],
                  env, workspace, 35, tmp_path / "recovered.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {root['id']} --generation {generation} --member 1{retry}\r".encode())
            peer.terminal(FINAL.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert script.child_sends == 2 + int(cut == "sent") and script.cap_refusals == 1 and not script.failures
        child = cli("swarm", "status", nested["id"])
        settled = inspect_swarm_timeline(journal, str(workspace), nested["id"])
        assert report["parent"] == settled["parent"]
        assert child["members"][0]["result"]["summary"] == "Leaf confirmed original sample."
        if cut == "sealed":
            assert child == original and settled == report
        elif cut == "undispatched":
            assert child["generation"] == 2
            assert sum(row["kind"] == "attempt.undispatched_retry" for row in settled["worker_events"]) == 1
        else:
            assert child["generation"] == 3
            assert sum(row["kind"] == "attempt.owner_retry" for row in settled["worker_events"]) == 1
        root_result = cli("swarm", "status", root["id"])
        assert root_result["state"] == "completed" and root_result["generation"] == generation + 1
        assert root_result["members"][0]["result"]["summary"] == "Lead retained the exact original review."
        status = cli("budget", "show", budget, "--attempts")
        states = sorted(row["state"] for row in status["attempts"])
        assert states == ["settled"] * 6 + (["started"] if cut == "sent" else [])
        assert (status["held"] > 0) == (cut == "sent")
        assert len(journal.streams(str(workspace), "swarm")) == 2
