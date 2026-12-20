"""Exercise native nested review scope, capacity and coordinator recovery."""

import asyncio
import json
import select
import socket
import sqlite3
import sys
import threading
import time
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import pytest

import wairu
from tests.integration.test_companion_socket import local_host, ready_socket
from wairu.host.client import attach_host, connect_host
from wairu.host.protocol import HostError
from wairu.sessions import swarm_tree
from wairu.sessions.handoff_summary import QUERY as SUMMARY_QUERY
from wairu.sessions.handoff_summary import WORKER_EVIDENCE, WORKER_SYSTEM
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_addresses import (
    inspect_worker_address,
    read_worker_message,
    submit_worker_message,
)
from wairu.sessions.swarm_broadcast import broadcast_message, read_broadcast
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_nested import nested_parent_start
from wairu.sessions.swarm_peer_authority import preview_peer_authority
from wairu.sessions.swarm_peer_groups import link_peer_workers, read_peer_group
from wairu.sessions.swarm_peer_wakes import grant_peer_wake
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_swarm_timeline

PAUSE_CHILD = """
import asyncio
import os
from pathlib import Path

from llmcore.sessions.manager import SessionManager

from wairu.cli.main import main
from wairu.plugins.swarm import LocalSwarm
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = SwarmReceipts.record
add = RecordedWorkerTurn.add
finish_wake = LocalSwarm._complete_tree_wake
save_session = SessionManager.save_session_if_input
cut = os.environ['WAIRU_FIXTURE_NESTED_CUT']
retry_cut = os.environ.get('WAIRU_FIXTURE_ATTACHED_CUT')
competing = 0
ready = asyncio.Event()

async def stop_after_receipt(marker='nested-cut-recorded'):
    Path(marker).touch()
    await asyncio.Future()

async def pause(self, command, kind, body, **kwargs):
    global competing
    if cut in {'retained', 'retained-stopped'} and kind == 'member.result' and body['result']['ok']:
        [opening] = self.journal.events(self.workspace, 'swarm', self.id, limit=1)
        if opening['body'].get('parent_effect', {}).get('root_batch') and opening['body']['items'] == ['leaf']:
            await stop_after_receipt()
    if cut == 'race' and kind == 'batch.opened' and body.get('parent_effect', {}).get('root_batch'):
        competing += 1
        if competing == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 20)
    await record(self, command, kind, body, **kwargs)
    if retry_cut == 'admitted' and kind == 'batch.resumed' and body.get('retry_request'):
        await stop_after_receipt('attached-cut-recorded')
    if cut == 'sealed' and kind == 'batch.closed' and body.get('coding_result'):
        [opening] = self.journal.events(self.workspace, 'swarm', self.id, limit=1)
        if opening['body'].get('parent_effect', {}).get('root_batch'):
            await stop_after_receipt()

async def pause_request(self, kind, key, **body):
    await add(self, kind, key, **body)
    if (cut in {'compacted', 'peer_compacted'} and self.worker.review_depth == 2 and self.iteration == 1
            and kind == 'context.pressure' and body.get('outcome') == 'compacted'):
        await stop_after_receipt()
    if (cut == 'cross_branch_compacted' and self.worker.review_depth == 1 and self.iteration == 1
            and kind == 'context.pressure' and body.get('outcome') == 'compacted'):
        await stop_after_receipt()
    if cut == 'owner_wake' and self.worker.wake_inputs and kind == 'attempt.started':
        await stop_after_receipt('nested-wake-admitted')
    if cut == 'peer_wake' and self.worker.wake_inputs and kind == 'attempt.started':
        await stop_after_receipt('nested-peer-wake-admitted')
    if ((cut == 'undispatched' or (cut == 'ancestor_stopped' and not self.worker.can_delegate))
            and self.worker.nested_parent
            and kind == 'attempt.started' and body['step'] == 0):
        await stop_after_receipt()
    if retry_cut == 'prepared' and self.worker.review_depth == 3 and kind == 'attempt.started' and body['step'] == 0:
        await stop_after_receipt('attached-cut-recorded')

async def pause_before_wake(self, request, **kwargs):
    if cut == 'peer_wake_revoke':
        Path('nested-wake-queued').touch()
        while not Path('continue-after-revocation').exists():
            await asyncio.sleep(.02)
    return await finish_wake(self, request, **kwargs)

async def pause_leaf_reply(self, session, pin):
    if any(msg.role == 'tool' and msg.tool_call_id == 'read-leaf' for msg in session.messages):
        await stop_after_receipt()
    return await save_session(self, session, pin)

SwarmReceipts.record = pause
RecordedWorkerTurn.add = pause_request
LocalSwarm._complete_tree_wake = pause_before_wake
if cut in {'charged-leaf', 'charged-leaf-stopped'}:
    SessionManager.save_session_if_input = pause_leaf_reply
main()
"""

START = "Cross-check the fixture with a lead and an independent reviewer."
FINAL = "Q06_NESTED_REVIEW_END"
ORIGINAL = "Original sample content."
CORRECTION = "Keep the original calibration terms in scope."
PEER_NOTE = "The sample baseline belongs to the earlier revision."
CONTROL = "Review the control group."
CONTROL_END = "CONTROL_REVIEW_DONE"
WAKE_NOTES = ("Check the original read against the follow-up.", "Use the same calibration terms.")
WAKE_END = "NESTED_WAKE_PROVED"
EXTRA_READ_LINE = "This line is outside the assigned review range."


async def _stop_via_host(command, env, workspace, root, leaf):
    async with connect_host(workspace, command=command, env=env) as client:
        tree = await client.call("swarm.tree", batch_id=leaf)
        assert tree["root_batch"] == root and tree["selected_batch"] == leaf
        assert [node["depth"] for node in tree["nodes"]] == [0, 1, 2, 3]
        assert all(node["state"] == "open" for node in tree["nodes"])
        cursor = tree["nodes"][0]["through_sequence"]
        with pytest.raises(HostError) as stale:
            await client.call("swarm.stop", batch_id=root, member=1, generation=2)
        assert stale.value.error["code"] == "conflict"
        stop = await client.call("swarm.stop", batch_id=root, member=1, generation=1)
        assert stop == await client.call("swarm.stop", batch_id=root, member=1, generation=1)
        return cursor


async def _read_stopped_tree(command, env, workspace, root, leaf, cursor):
    async with connect_host(workspace, command=command, env=env, read_only=True) as client:
        snapshot = await client.call("swarm.tree", batch_id=leaf)
        assert [node["state"] for node in snapshot["nodes"]] == ["partial", "cancelled", "cancelled", "cancelled"]
        events = await client.call("swarm.read", batch_id=root, after_seq=cursor)
        assert events["next_after"] == snapshot["nodes"][0]["through_sequence"]
        [cancelled] = [event for event in events["events"] if event["kind"] == "member.result"]
        assert cancelled["member"] == 1 and cancelled["generation"] == 1 and cancelled["state"] == "cancelled"
        assert ORIGINAL not in json.dumps(events)


async def _queue_attached_retry(host, endpoint, workspace, root, leaf, turn):
    async with ready_socket(host, endpoint, workspace) as first, attach_host(endpoint, workspace=workspace) as second:
        tree = await first.call("swarm.tree", batch_id=leaf)
        assert tree["root_batch"] == root and tree["selected_batch"] == leaf
        parent = tree["nodes"][0]
        args = {
            "batch_id": root, "turn_id": turn, "generation": parent["generation"], "at": parent["through_sequence"],
            "members": [1], "retry_unknown": True, "request_id": uuid4().hex,
        }
        for mismatch, code in (({"batch_id": leaf}, "rejected"),
                               ({"turn_id": uuid4().hex}, "conflict"),
                               ({"at": 1}, "conflict")):
            with pytest.raises(HostError) as refused:
                await first.call("swarm.retry", **{**args, **mismatch})
            assert refused.value.error["code"] == code
        receipt = await first.call("swarm.retry", **args)
        assert receipt["state"] == "queued" and receipt["coding_turn"] == turn
        assert await second.call("swarm.retry", **args) == receipt
        with pytest.raises(HostError) as refused:
            await second.call("swarm.retry", **{**args, "retry_unknown": False})
        assert refused.value.error["code"] == "conflict"
        return args


async def _attached_retry_status(endpoint, workspace, args, state):
    async with attach_host(endpoint, workspace=workspace) as client:
        receipt = await client.call("swarm.retry.status", batch_id=args["batch_id"], request_id=args["request_id"])
        assert receipt["state"] == state
        assert receipt == await client.call("swarm.retry", **args)
        if state == "admitted":
            assert receipt["admitted_generation"] == args["generation"] + 1


class NestedScript:
    def __init__(self, cut, depth, retry_cut):
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.lead_system = None
        self.child_sends = 0
        self.cap_refusals = 0
        self.cut = cut
        self.checked = (cut == "sent" and depth == 1) or cut in {"missing-source", "wrong-finding"}
        self.required = [[{"path": "sample.txt", "start": 1, "end": 1}]]
        self.finding = {"id": "sample", "question": "What text is on the line?", "ranges": [1]}
        self.checked_summary = f"sample: {ORIGINAL} (range 1, line 1)"
        self.compacts = cut in {"compacted", "peer_compacted"}
        self.peer_compaction = cut == "peer_compacted"
        self.inbox_text = PEER_NOTE if self.peer_compaction else CORRECTION
        self.inbox_header = "evidence):\n" if self.peer_compaction else "Operator instruction:\n"
        self.depth = depth
        self.retry_cut = retry_cut
        self.leaf_entered = threading.Event()
        self.release_leaf = threading.Event()
        self.retry_leaf_entered = threading.Event()
        self.release_retry_leaf = threading.Event()
        self.original_request = None
        self.summary_sources = []
        self.continued_handoff = None
        self.correction = None
        self.peer_sequence = None
        self.peer_queued = threading.Event()
        self.release_observer = threading.Event()
        self.wake_sends = 0

    def answer(self, body):
        messages = body["messages"]
        query = messages[-1]["content"]
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if self.cut == "owner_wake" and WAKE_NOTES[0] in query:
            assert body["stream"] and query.index(WAKE_NOTES[0]) < query.index(WAKE_NOTES[1])
            assert messages[0]["content"] == self.lead_system
            assert any(row["role"] == "tool" and ORIGINAL in row["content"] for row in messages)
            assert "read_file_lines" in tools
            assert not {"delegate_review", "run_command", "send_worker_observation", "wake_peer_worker"} & tools
            self.wake_sends += 1
            return WAKE_END + " GOAL_COMPLETE"
        if query.endswith(SUMMARY_QUERY):
            assert self.compacts and not tools and not body.get("stream")
            assert messages[0]["content"] == WORKER_SYSTEM and WORKER_EVIDENCE in query
            records = [json.loads(line) for line in query.splitlines() if line.startswith('{"source":')]
            [read] = [row for row in records if row["role"] == "tool" and ORIGINAL in row.get("head", row.get("text", ""))]
            [correction] = [row for row in records if row["role"] == "user" and self.inbox_text in row.get("text", "")]
            assert json.loads(correction["text"].split(self.inbox_header, 1)[1]) == self.correction
            self.summary_sources.append(read["source"])
            return json.dumps({"entries": [{
                "kind": "verification", "text": "The leaf read the original sample.",
                "citations": [{"source": read["source"], "quote": ORIGINAL}],
            }]})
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
        if query.endswith("Review sibling") and self.cut != "race":
            return "Independent review complete. GOAL_COMPLETE"
        if query.endswith(("Review lead", "Review sibling")):
            assert "delegate_review" in tools and "agent_swarm" not in tools
            nested_tool = next(row["function"] for row in body["tools"] if row["function"]["name"] == "delegate_review")
            assert ("member_required_reads" in nested_tool["parameters"]["required"]) == self.checked
            assert ("member_required_findings" in nested_tool["parameters"]["properties"]) == (self.cut != "undispatched")
            self.lead_system = messages[0]["content"]
            if self.cut == "sent" and self.depth == 1:
                assert "when the assignment calls for child reviews and delegate_review is available" in self.lead_system.lower()
                assert "go directly to the numbered reader" in self.lead_system
                assert "CANNOT delegate" not in self.lead_system
            elif self.cut == "undispatched":
                assert "CANNOT delegate" in self.lead_system
            if self.cut in {"missing-source", "wrong-finding"}:
                return "child", "delegate_review", {
                    "description": "Compare separate source reviews", "prompt_template": "Inspect {{item}}",
                    "items": ["leaf", "verified sibling"], "member_required_reads": self.required * 2,
                    **({"member_required_findings": [[{**self.finding, "literal": ORIGINAL}],
                                                    [{**self.finding, "citation_literal": ORIGINAL}]]}
                       if self.cut == "wrong-finding" else {}),
                }
            return "child", "delegate_review", {
                "description": "Confirm file sample", "prompt_template": "Inspect {{item}}",
                "items": ["branch 1" if self.depth > 1 else "leaf"],
                **({"member_required_reads": self.required} if self.checked else {}),
                **({"member_required_findings": [[{**self.finding, "citation_literal": ORIGINAL}]]}
                   if self.checked else {}),
            }
        if query.endswith(("Inspect branch 1", "Inspect branch 2")):
            layer = int(query[-1])
            assert "delegate_review" in tools and messages[0]["content"] == self.lead_system
            assert "Review lead" not in json.dumps(messages)
            items = ["leaf", "observer"] if self.peer_compaction else ["leaf"]
            if layer + 1 < self.depth:
                items = [f"branch {layer + 1}"]
            return f"branch-{layer}", "delegate_review", {
                "description": "Review only the sample", "prompt_template": "Inspect {{item}}",
                "items": items,
            }
        if self.peer_compaction and query.endswith("Inspect observer"):
            assert {"send_peer_message", "read_file_lines"} <= tools
            assert not {"send_worker_observation", "delegate_review", "run_command"} & tools

            def send_observation():
                assert self.leaf_entered.wait(20)
                return "nested-peer", "send_peer_message", {"member": 1, "generation": 1, "text": PEER_NOTE}

            return send_observation
        assignment = query.split("\n\nRequired evidence.", 1)[0]
        if assignment.endswith("Inspect verified sibling"):
            assert self.cut in {"missing-source", "wrong-finding"} and "sample.txt:1-1" in query
            assert "read_file_ranges" in tools
            return "read-sibling", "read_file_ranges", {"ranges": [{"path": "sample.txt"}]}
        if assignment.endswith("Inspect leaf"):
            self.child_sends += 1
            assert "read_file_lines" in tools and not {"delegate_review", "agent_swarm", "run_command"} & tools
            assert messages[0]["content"] == self.lead_system
            assert "Review lead" not in json.dumps(messages)
            if self.checked:
                assert "sample.txt:1-1" in query and "expected_revision sha256:" in query
            if self.cut == "missing-source":
                return "The source confirms an unsupported claim. GOAL_COMPLETE"
            if self.compacts:
                if self.peer_compaction:
                    assert "send_peer_message" in tools

                def read_after_correction():
                    self.leaf_entered.set()
                    assert self.release_leaf.wait(25)
                    return "read-leaf", "read_file_lines", {"path": "sample.txt"}

                return read_after_correction
            if self.cut in {"sent", "stop"}:
                if self.child_sends == 1:
                    self.original_request = body

                    def pause():
                        self.leaf_entered.set()
                        assert self.release_leaf.wait(25)
                        return None

                    return pause
                assert self.original_request == body
                if self.child_sends == 2 and self.retry_cut == "sent":
                    def pause_retry():
                        self.retry_leaf_entered.set()
                        assert self.release_retry_leaf.wait(25)
                        return None

                    return pause_retry
            return "read-leaf", "read_file_lines", {"path": "sample.txt"}
        if self.compacts and "delegate_review" not in tools:
            handoffs = [row["content"] for row in messages
                        if row["role"] == "assistant" and str(row["content"]).startswith("Automatic handoff")]
            if handoffs:
                [self.continued_handoff] = handoffs
                assert messages[0]["content"] == self.lead_system and WORKER_EVIDENCE in self.continued_handoff
                assert ORIGINAL in self.continued_handoff and "Changed sample content." not in json.dumps(messages)
                assert not feedback and "Review lead" not in json.dumps(messages)
                assert self.continued_handoff.count(self.inbox_text) == 1
                if self.peer_compaction:
                    assert self.inbox_text not in query
                    assert "send_peer_message" not in tools
                else:
                    guidance, _, continuation = query.partition("\n\n")
                    purpose, reference = guidance.splitlines()
                    assert purpose.startswith("Previously delivered operator instructions for this assignment,")
                    assert json.loads(reference) == [{"sequence": self.correction["sequence"], "text": self.inbox_text}]
                    assert self.inbox_text not in continuation
                self.child_sends += 1
                return "Leaf confirmed original sample. GOAL_COMPLETE"
        last = feedback[-1]
        if self.peer_compaction and last["tool_call_id"] == "nested-peer":
            result = json.loads(last["content"])
            assert result["sender"] == 2 and result["member"] == 1
            assert "send_peer_message" in tools
            self.peer_sequence = result["sequence"]

            def late_observation():
                self.peer_queued.set()
                assert self.release_observer.wait(25)
                return "late-peer", "send_peer_message", {"member": 1, "generation": 1, "text": "A late observation."}

            return late_observation
        if self.peer_compaction and last["tool_call_id"] == "late-peer":
            assert "Peer messaging grant is inactive" in last["content"]
            assert "send_peer_message" not in tools
            self.release_leaf.set()
            return "Shared the baseline with the leaf. GOAL_COMPLETE"
        if last["tool_call_id"] in {"read-leaf", "read-sibling"}:
            self.child_sends += 1
            assert ORIGINAL in last["content"]
            if self.checked:
                assert EXTRA_READ_LINE not in last["content"]
            if self.compacts:
                self.correction = json.loads(query.split(self.inbox_header, 1)[1])
                return "Retain this evidence and check the assignment again."
            if self.checked and self.cut != "missing-source":
                wrong = self.cut == "wrong-finding" and last["tool_call_id"] == "read-leaf"
                finding = {"id": "sample", "citation": {"range": 1, "line": 1, "quote": ORIGINAL},
                           "claim": "Wrong evidence claim." if wrong else "The numbered line contains the sample."}
                if wrong:
                    finding["value"] = "Wrong evidence value."
                return "Private draft notes.\n\n" + json.dumps({"findings": [finding]}) + "\nGOAL_COMPLETE"
            return "Leaf confirmed original sample. GOAL_COMPLETE"
        if last["tool_call_id"].startswith("branch-"):
            result = json.loads(last["content"])
            assert result["ok"] and result["members"][0]["summary"] in {
                "Leaf confirmed original sample.", "Branch confirmed the leaf.",
            }
            return "Branch confirmed the leaf. GOAL_COMPLETE"
        if last["tool_call_id"] == "child":
            result = json.loads(last["content"])
            if self.cut == "missing-source":
                member, sibling = result["members"]
                assert not result["ok"] and not member["ok"]
                assert member["summary"] == "Required source lines were not verified."
                assert member["error"] == "required_read_evidence_missing"
                assert "unsupported claim" not in last["content"]
                assert sibling["ok"] and sibling["summary"] == "Leaf confirmed original sample."
                return "The leaf did not verify its source. GOAL_COMPLETE"
            if self.cut == "wrong-finding":
                member, sibling = result["members"]
                assert not result["ok"] and not member["ok"] and member["read_evidence"]["verified"]
                assert member["summary"] == "sample: literal not verified"
                assert member["finding_evidence"] == {"findings": []}
                assert "Wrong evidence" not in last["content"] and "Private draft notes" not in last["content"]
                assert sibling["ok"] and sibling["summary"] == self.checked_summary
                assert sibling["finding_evidence"]["findings"][0]["value"] == ORIGINAL
                return "Only the sibling supplied a verified finding. GOAL_COMPLETE"
            if self.cut == "race":
                if result["ok"]:
                    assert result["members"][0]["summary"] == "Leaf confirmed original sample."
                    return "The branch used the last slot. GOAL_COMPLETE"
                assert "Nested reviewer capacity exhausted" in result["error"]
                self.cap_refusals += 1
                return "The other branch used the last slot. GOAL_COMPLETE"
            summary = "Branch confirmed the leaf." if self.depth > 1 else "Leaf confirmed original sample."
            if self.checked:
                summary = self.checked_summary
                assert "Private draft notes" not in last["content"]
            assert result["ok"] and result["members"][0]["summary"] == summary
            return "overflow", "delegate_review", {
                "description": "Another opinion", "prompt_template": "Inspect {{item}}", "items": ["overflow leaf"],
                **({"member_required_reads": self.required} if self.checked else {}),
            }
        assert last["tool_call_id"] == "overflow"
        assert "Nested reviewer capacity exhausted" in last["content"]
        self.cap_refusals += 1
        return "Lead retained the exact original review. GOAL_COMPLETE"


@pytest.mark.parametrize("cut", ["missing-source", "wrong-finding"])
def test_nested_review_withholds_an_unsupported_claim(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "sample.txt").write_text(ORIGINAL + "\n" + EXTRA_READ_LINE + "\n")
    script = NestedScript(cut, 1, None)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        with (tmp_path / "wairu.toml").open("a") as config:
            config.write('\n[wairu.subagents]\nmax_iterations_per_child=1\n'
                         'allow_tools=["read_file_lines","read_file_ranges"]\n[wairu.plugins.files]\nbatch_reads=true\n')
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(tmp_path / "wairu.toml")]
        code, expired, output, error = fixture.invoke(
            command[0], [*command[1:], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, workspace, 25,
        )
        assert code == 0 and not expired, error.decode(errors="replace")
        budget = json.loads(output)["budget_id"]
        launch = [*command, "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns", "--session", "owner",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        with Peer(launch, env, workspace, 65, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/swarm on --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL} "
                       "--nested-reviewers 2 --require-nested-reads\r").encode())
            peer.terminal(b"Nested review assignments require numbered source ranges", b"Local swarm on.")
            peer.send(START.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(FINAL.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert script.child_sends == (3 if cut == "wrong-finding" else 2) and not script.failures
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [child, _root] = journal.streams(str(workspace), "swarm")
    roster = read_swarm(journal, str(workspace), child["id"])
    worker, sibling = roster["members"]
    assert worker["required_reads"][0]["path"] == "sample.txt"
    result = worker["result"]
    assert not result["ok"]
    assert sibling["result"]["ok"] and sibling["result"]["read_evidence"]["verified"]
    receipts = {(row["member"], row["first"], row["last"]) for row in read_receipts(journal, str(workspace), child["id"])}
    if cut == "missing-source":
        assert not result["read_evidence"]["verified"]
        assert result["summary"] == "Required source lines were not verified."
        assert receipts == {(2, 1, 1)}
    else:
        assert result["read_evidence"]["verified"]
        assert result["finding_evidence"]["findings"][0]["issue"] == "literal_not_verified"
        assert sibling["result"]["finding_evidence"]["findings"][0]["value"] == ORIGINAL
        assert receipts == {(1, 1, 1), (2, 1, 1)}


@pytest.mark.parametrize(
    ("cut", "depth", "retry_cut"),
    [("sealed", None, None), ("retained", None, None), ("retained", 3, None), ("retained-stopped", 3, None),
     ("undispatched", None, None), ("sent", None, None), ("stop", None, None),
     ("sent", 3, None), ("stop", 3, None), ("race", 1, None),
     ("sent", 3, "admitted"), ("sent", 3, "prepared"), ("sent", 3, "sent"), ("compacted", 2, None),
     ("ancestor_stopped", 2, None), ("peer_compacted", 2, None), ("owner_wake", 2, None),
     ("charged-leaf", None, None), ("charged-leaf", 3, None), ("charged-leaf-stopped", 3, None)],
)
def test_native_nested_review_admission_and_recovery(tmp_path, monkeypatch, cut, depth, retry_cut):
    if retry_cut and not hasattr(socket, "SO_PEERCRED"):
        pytest.skip("Attached retry cuts require the Linux companion socket")
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sample = workspace / "sample.txt"
    script = NestedScript(cut, depth or 1, retry_cut)
    charged_leaf = cut in {"charged-leaf", "charged-leaf-stopped"}
    sample.write_text(ORIGINAL + "\n" + ("Archived leaf evidence. " * 120 if script.compacts else ""))
    if script.checked:
        with sample.open("a") as stream:
            stream.write(EXTRA_READ_LINE + "\n")
    limit = (depth or 1) + int(script.peer_compaction)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        if cut == "undispatched":
            with (tmp_path / "wairu.toml").open("a") as config:
                config.write("\n[wairu.subagents]\nnested_worker_guidance=false\nnested_findings=false\n")
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(tmp_path / "wairu.toml")]

        def cli(*args):
            code, expired, output, error = fixture.invoke(command[0], [*command[1:], *args], env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        if cut == "owner_wake":
            group = cli("swarm", "peer-group-create", "--parent", "owner")["group_id"]
        summary_budget = None
        if script.compacts:
            summary_budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
            with (tmp_path / "wairu.toml").open("a") as config:
                config.write(
                    '\n[wairu.swarm_compaction]\nauto="model"\nkeep_recent=1\nthreshold=0.0001\n'
                    f'summary_route="deepseek:{fixture.MODEL}"\nsummary_budget="{summary_budget}"\n'
                )
            cli("swarm", "capacity", "set", "reviewers", "--limit", "2" if script.peer_compaction else "1", "deepseek")
        launch = [*command[3:], "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def exercise_nested_wake(peer, profile):
            leaf, creator, root = journal.streams(str(workspace), "swarm")
            prior = read_swarm(journal, str(workspace), leaf["id"])
            assert prior["state"] == "completed"
            assert read_swarm(journal, str(workspace), creator["id"])["state"] == "completed"
            assert read_swarm(journal, str(workspace), root["id"])["state"] == "completed"
            worker = prior["members"][0]["agent_id"]
            prior_spend = cli("budget", "show", budget, "--attempts")["attempts"]

            async def queue():
                async with connect_host(workspace, command=[*command, "host"], env=env) as client:
                    address = await client.call("swarm.address", worker_id=worker, batch_id=root["id"])
                    assert address["can_wake"] and address["wake_generation"] == 1
                    return [await client.call(
                        "swarm.wake", worker_id=worker, target=address["target"], generation=address["wake_generation"],
                        message_id=f"wake-leaf-{index}", text=note, batch_id=root["id"],
                    ) for index, note in enumerate(WAKE_NOTES, 1)]

            wakes = asyncio.run(queue())
            peer.send(f"/swarm activate {wakes[0]['id']}\r".encode())
            deadline = time.monotonic() + 25
            while not (workspace / "nested-wake-admitted").exists():
                assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                time.sleep(.025)
            peer.kill()
            wake, *scoped_tree = journal.streams(str(workspace), "swarm")
            assert [node["id"] for node in scoped_tree] == [leaf["id"], creator["id"], root["id"]]
            opening = journal.events(str(workspace), "swarm", wake["id"], limit=1)[0]["body"]
            ancestry = opening["wake_ancestry"]
            assert ancestry["root_batch"] == root["id"] and ancestry["depth"] == 2
            assert ancestry["original_batch"] == leaf["id"] and ancestry["delegated_by"]["parent_batch"] == creator["id"]
            original = journal.events(str(workspace), "swarm", leaf["id"], limit=1)[0]["body"]
            assert ancestry["readers"] == original["nested_reader_catalog"]
            assert opening["member_routes"] == original["member_routes"] and opening["budget_id"] == budget
            assert script.wake_sends == 0
            old_resume = {key: opening[key] for key in ("steering", "worker_transport", "guarded_inputs",
                                                        "guarded_wake_inputs", "wake_request")}
            with pytest.raises(sqlite3.IntegrityError, match="Wake recovery requires the original review ancestry"):
                journal.append(stream=wake["id"], workspace=str(workspace), parent="owner", category="swarm",
                               expected_tail=wake["tail"], command="2:resume", kind="batch.resumed",
                               body={**old_resume, "generation": 2, "ordinals": [1], "wake_protocol": 1})

            with Peer([*command[:3], *launch, "--record-turns", "--session", "owner"],
                      env, workspace, 50, tmp_path / "wake-recovered.log") as recovered:
                recovered.terminal(b"Enter sends")
                recovered.send(profile)
                recovered.terminal(b"Local swarm on.")
                recovered.send(f"/swarm resume {wake['id']} --generation 1\r".encode())
                recovered.terminal(WAKE_END.encode())
                recovered.send(b"/quit\r")
                assert recovered.process.wait(timeout=10) == 0

            assert script.wake_sends == 1 and not script.failures
            final = cli("swarm", "status", wake["id"])
            assert len(final["members"]) == 1 and final["generation"] == 2
            assert final["members"][0]["agent_id"] == worker and final["members"][0]["state"] == "completed"
            assert [row["state"] for row in final["members"][0]["messages"]] == ["delivered", "delivered"]
            assert len(journal.streams(str(workspace), "swarm")) == 4
            spend = cli("budget", "show", budget, "--attempts")["attempts"]
            assert spend[:-1] == prior_spend and spend[-1]["state"] == "settled"
            for queued in wakes:
                current = cli("swarm", "wake-status", queued["id"], "--parent", "owner")
                assert current["destination"] == wake["id"] and current["delivery"] == "delivered"
                assert current["wake_ancestry"] == final["wake_ancestry"]

        terminal_timeout = 65 if charged_leaf or cut in {"owner_wake", "retained", "retained-stopped"} else 40
        child_cut_timeout = 25
        recovery_timeout = 45
        if cut == "sealed":
            # The loopback test can be I/O-bound before it reaches the sealed-child barrier.
            terminal_timeout = 170
            child_cut_timeout = 120
            recovery_timeout = 90
        with Peer([sys.executable, "-c", PAUSE_CHILD, *launch, "--record-turns", "--session", "owner"],
                  {**env, "WAIRU_FIXTURE_NESTED_CUT": cut}, workspace, terminal_timeout,
                  tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            if depth == 3 and cut == "sent":
                peer.send(b"/swarm on --nested-depth 4\r")
                peer.terminal(b"Nested depth must be between 1 and 3")
                peer.send(b"/swarm on --nested-depth 2\r")
                peer.terminal(b"Nested depth requires --nested-reviewers")
            depth_flag = f" --nested-depth {depth}" if depth is not None else ""
            peer_flag = " --peer-messages" if script.peer_compaction else ""
            if cut == "owner_wake":
                peer_flag = f" --peer-group {group}"
            read_flag = " --require-nested-reads" if script.checked else ""
            profile = (f"/swarm on --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL} "
                       f"--nested-reviewers {limit}{depth_flag}{peer_flag}{read_flag}\r").encode()
            peer.send(profile)
            peer.terminal(b"Local swarm on.")
            peer.send(START.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            if cut == "owner_wake":
                peer.terminal(FINAL.encode())
                exercise_nested_wake(peer, profile)
                return
            if cut == "compacted":
                try:
                    assert script.leaf_entered.wait(40), script.failures
                    leaf = journal.streams(str(workspace), "swarm")[0]
                    correction = submit_message(
                        journal, str(workspace), "owner", leaf["id"], 1, 1, "leaf-correction", CORRECTION,
                    )
                finally:
                    script.release_leaf.set()
            if script.peer_compaction:
                try:
                    assert script.peer_queued.wait(40), script.failures
                    root = journal.streams(str(workspace), "swarm")[-1]
                    cli("swarm", "revoke-peers", root["id"], "--parent", "owner", "--generation", "1")
                finally:
                    script.release_observer.set()
            if cut == "race":
                peer.terminal(FINAL.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                [nested, root] = journal.streams(str(workspace), "swarm")
                assert script.child_sends == 2 and script.cap_refusals == 1 and not script.failures
                report = inspect_swarm_timeline(journal, str(workspace), root["id"])
                [link] = [row for row in report["worker_events"] if row.get("nested_batch")]
                assert link["nested_batch"] == nested["id"]
                states = cli("swarm", "status", root["id"])["members"]
                assert all(row["state"] == "completed" for row in states)
                tree = cli("swarm", "tree", nested["id"])
                assert tree["root_batch"] == root["id"] and tree["selected_batch"] == nested["id"]
                assert tree["nested_depth"] == tree["nested_limit"] == tree["nested_used"] == 1
                assert [node["batch_id"] for node in tree["nodes"]] == [root["id"], nested["id"]]
                status = cli("budget", "show", budget, "--attempts")
                assert len(status["attempts"]) == 6 and all(row["state"] == "settled" for row in status["attempts"])
                return
            deadline = time.monotonic() + child_cut_timeout
            while not ((workspace / "nested-cut-recorded").exists()
                       or (cut in {"sent", "stop"} and script.leaf_entered.is_set())):
                assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                if select.select([peer.output], [], [], .025)[0]:
                    peer.read("the nested review cut")
            nested, *intermediate, root = journal.streams(str(workspace), "swarm")
            assert len(intermediate) == (depth or 1) - 1
            while read_swarm(journal, str(workspace), root["id"])["members"][1]["state"] != "completed":
                assert peer.process.poll() is None and time.monotonic() < deadline
                if select.select([peer.output], [], [], .025)[0]:
                    peer.read("the completed sibling")
            if cut == "sealed":
                from wairu.sessions.tasks import ConversationTasks

                owner = ConversationTasks(journal, workspace, "owner", "owner")
                assert [row["id"] for row in owner.rows() if row["kind"] == "swarm"] == [root["id"]]
                stranger = ConversationTasks(journal, workspace, "other", "other")
                with pytest.raises(ValueError, match="this conversation"):
                    stranger.swarm_tree(nested["id"])
                requests = len(script.requests)
                peer.send(b"/tasks\r")
                peer.terminal(b"Esc chat")
                peer.send(b"\r")
                peer.terminal(b"n tree")
                peer.send(b"n")
                peer.terminal(b"2 batches \xc2\xb7 1/1 nested reviewers")
                peer.send(b"\x1b[Br")
                peer.terminal(nested["id"].encode())
                peer.send(b"o")
                peer.terminal(b"root roster")
                peer.send(b"\x1b[Bo")
                peer.terminal(b"Leaf confirmed original sample.")
                peer.send(b"\x1b")
                peer.terminal(b"root roster")
                peer.send(b"\x1b")
                peer.terminal(root["id"].encode())
                assert len(script.requests) == requests
            if cut == "stop":
                if depth == 3:
                    cursor = asyncio.run(_stop_via_host([*command, "host"], env, workspace, root["id"], nested["id"]))
                else:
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
        if charged_leaf:

            [member] = original["members"]
            assert original["state"] == "open" and member["state"] == "started" and script.child_sends == 2
            assert "retained_completion" not in member and "result" not in member
            original_sibling = cli("swarm", "status", root["id"])["members"][1]
            [leaf_read] = read_receipts(journal, str(workspace), nested["id"])
            assert leaf_read["confirmation"] is None
            original_charges = cli("budget", "show", budget, "--attempts")["attempts"]
            [leaf_reply] = [row for row in original_charges if row.get("completion_saved")]
            assert leaf_reply["state"] == "settled" and leaf_reply["owner"].startswith(f"swarm/{nested['id']}/")
            if cut == "charged-leaf-stopped":
                from functools import partial

                from wairu.sessions.coding_archive import session_store_client
                from wairu.sessions.swarm_control import StopBeforeDispatch
                from wairu.sessions.swarm_receipts import SwarmReceipts

                [opening] = journal.events(str(workspace), "swarm", nested["id"], limit=1)
                cli("swarm", "stop", root["id"], "--member", "1", "--generation", "1")
                receipt = SwarmReceipts(journal, str(workspace), "owner", nested["id"])
                with pytest.raises(StopBeforeDispatch):
                    asyncio.run(receipt.reconcile_parent(
                        opening["body"]["parent_effect"], open_sessions=partial(session_store_client, tmp_path / "wairu.toml"),
                    ))
                assert cli("swarm", "status", nested["id"]) == original and script.child_sends == 2
                assert cli("budget", "show", budget, "--attempts")["attempts"] == original_charges
                return
            sample.write_text("Changed sample content.\n")
        if cut in {"retained", "retained-stopped"}:
            from wairu.sessions.swarm_recovery_view import format_swarm_recovery
            from wairu.sessions.swarm_tree import format_swarm_tree

            assert original["state"] == "open" and original["members"][0]["retained_completion"]
            assert "result" not in original["members"][0] and script.child_sends == 2
            tree = cli("swarm", "tree", nested["id"])
            assert tree["nodes"][-1]["retained_members"] == [1]
            assert "Saved results awaiting publication · member 1" in format_swarm_tree(tree)
            recovery = cli("swarm", "recovery", nested["id"])
            assert not recovery["choices"] and recovery["delegated_by"]["root_batch"] == root["id"]
            assert f"wairu swarm recovery {root['id']} --text" in format_swarm_recovery(recovery)
            with journal.transaction() as db:
                [saved] = db.execute("SELECT payload FROM swarm_completed_members WHERE batch=?", (nested["id"],))
                exact_result = json.loads(saved["payload"])["result"]
            if cut == "retained-stopped":
                from wairu.sessions.swarm_control import StopBeforeDispatch
                from wairu.sessions.swarm_receipts import SwarmReceipts

                [opening] = journal.events(str(workspace), "swarm", nested["id"], limit=1)
                cli("swarm", "stop", root["id"], "--member", "1", "--generation", "1")
                receipt = SwarmReceipts(journal, str(workspace), "owner", nested["id"])
                with pytest.raises(StopBeforeDispatch):
                    asyncio.run(receipt.reconcile_parent(opening["body"]["parent_effect"]))
                assert cli("swarm", "status", nested["id"]) == original and script.child_sends == 2
                return
            sample.write_text("Changed sample content.\n")
        chain = [root, *reversed(intermediate), nested]
        if script.compacts:
            openings = [
                journal.events(str(workspace), "swarm", entry["id"], limit=1)[0]["body"]
                for entry in chain
            ]
            [parent_turn] = journal.streams(str(workspace), "coding", limit=1)
            grant = journal.events(str(workspace), "coding", parent_turn["id"], limit=1)[0]["body"]["swarm_scope"]
            assert grant["nested_compaction"] == 1
            assert all(body["nested_compaction"] == 1 for body in openings)
            assert all(body["worker_compaction"] == openings[0]["worker_compaction"] for body in openings)
            if script.peer_compaction:
                assert grant["nested_peers"] == 1
                assert all(body["nested_peers"] == 1 for body in openings)
                assert "peer_messages" not in openings[1] and openings[-1]["peer_messages"]["members"] == [1, 2]
            leaf = openings[-1]
            receipt = SimpleNamespace(journal=journal, workspace=str(workspace), parent=leaf["session_id"], id=nested["id"])
            with journal.transaction() as db:
                with pytest.raises(ValueError, match="differs from the delegating worker's scope"):
                    nested_parent_start(db, receipt, leaf["parent_effect"], {
                        **leaf, "nested_compaction": None, "worker_compaction": None,
                    }, current=True)
        for layer, (source, child) in enumerate(pairwise(chain), 1):
            source_timeline = inspect_swarm_timeline(journal, str(workspace), source["id"], 1)
            [link] = [row for row in source_timeline["worker_events"] if row.get("nested_batch")]
            child_parent = inspect_swarm_timeline(journal, str(workspace), child["id"])["parent"]
            assert child_parent["kind"] == "worker" and child_parent["member"] == 1
            assert child_parent["root_batch"] == root["id"]
            assert link["nested_batch"] == child["id"] and link["sequence"] == child_parent["start_sequence"]
            if depth is not None:
                assert child_parent["depth"] == layer and child_parent["parent_batch"] == source["id"]
        tree = cli("swarm", "tree", nested["id"])
        assert tree["root_batch"] == root["id"] and tree["selected_batch"] == nested["id"]
        assert tree["nested_depth"] == (depth or 1) and tree["nested_limit"] == tree["nested_used"] == limit
        assert [(node["depth"], node["batch_id"]) for node in tree["nodes"]] == [
            (level, row["id"]) for level, row in enumerate(chain)
        ]
        assert START not in json.dumps(tree) and ORIGINAL not in json.dumps(tree)
        if cut == "ancestor_stopped":
            assert original["state"] == "open" and script.child_sends == 0
            target = f"{nested['id']}/1"
            scope = (journal, str(workspace), "owner")
            address = inspect_worker_address(*scope, target)
            assert address["accepts_messages"]
            earlier = submit_worker_message(*scope, target, target, 1, "earlier", CORRECTION)
            direct = submit_message(*scope, nested["id"], 1, 1, "direct", CORRECTION)
            broadcast = broadcast_message(*scope, nested["id"], 1, "broadcast", CORRECTION)
            assert broadcast["recipients"][0]["state"] == "queued"
            cli("swarm", "stop", root["id"], "--member", "1", "--generation", "1")
            address = inspect_worker_address(*scope, target)
            assert not address["accepts_messages"] and address["reason"] == "A delegating reviewer has stopped"
            with pytest.raises(ValueError, match="delegating reviewer has stopped"):
                submit_worker_message(*scope, target, target, 1, "late-addressed", CORRECTION)
            with pytest.raises(ValueError, match="delegating reviewer has stopped"):
                submit_message(*scope, nested["id"], 1, 1, "late-direct", CORRECTION)
            refused = broadcast_message(*scope, nested["id"], 1, "late-broadcast", CORRECTION)
            assert refused["recipients"] == [{"member": 1, "state": "skipped", "reason": address["reason"]}]
            assert submit_worker_message(*scope, target, target, 1, "earlier", CORRECTION) == earlier
            assert submit_message(*scope, nested["id"], 1, 1, "direct", CORRECTION) == direct
            assert broadcast_message(*scope, nested["id"], 1, "broadcast", CORRECTION) == broadcast
            assert read_worker_message(*scope, target, "earlier")["state"] == "parked"
            assert read_broadcast(*scope, nested["id"], "broadcast")["recipients"][0]["state"] == "parked"
            retired = read_swarm(journal, str(workspace), nested["id"])
            assert retired["state"] == "open"
            assert {message["state"] for message in retired["members"][0]["messages"]} == {"parked"}
            assert len(retired["members"][0]["messages"]) == 3
            return
        if cut == "stop":
            if depth == 3:
                asyncio.run(_read_stopped_tree([*command, "host"], env, workspace, root["id"], nested["id"], cursor))
            roster = cli("swarm", "status", root["id"])
            assert [item["state"] for item in roster["members"]] == ["cancelled", "completed"]
            assert all(cli("swarm", "status", child["id"])["state"] == "cancelled" for child in chain[1:])
            assert script.child_sends == 1
            assert cli("budget", "show", budget, "--attempts")["held"] > 0 and not script.failures
            return
        if cut == "sealed":
            assert original["members"][0]["result"]["summary"] == "Leaf confirmed original sample."
            assert script.child_sends == 2
            sample.write_text("Changed sample content.\n")
        elif script.compacts:
            assert script.child_sends == 2 and len(script.summary_sources) == 1
            assert script.continued_handoff is None
            [delivered] = original["members"][0]["messages"]
            assert delivered["state"] == "delivered"
            if script.peer_compaction:
                assert script.correction == {
                    "sequence": script.peer_sequence, "generation": 1, "member": 2, "kind": "peer",
                    "observation": PEER_NOTE,
                }
                assert delivered["sequence"] == script.peer_sequence
                assert delivered["source"] == {"kind": "peer", "member": 2, "generation": 1}
                assert original["peer_messages_revoked"]
                assert len(original["members"][1]["sent_messages"]) == 1
            else:
                assert delivered["sequence"] == correction["sequence"]
                assert script.correction == {"sequence": correction["sequence"], "generation": 1, "text": CORRECTION}
            [cut_history] = [
                event["body"] for stream in journal.streams(str(workspace), "coding-context")
                for event in journal.replay(str(workspace), "coding-context", stream["id"])
                if "The leaf read the original sample." in event["body"]["text"]
            ]
            assert cut_history["summary"]["outcome"] == "validated"
            [summary_charge] = cli("budget", "show", summary_budget, "--attempts")["attempts"]
            assert summary_charge["state"] == "settled"
            sample.write_text("Changed sample content.\n")
        elif cut != "retained" and not charged_leaf:
            assert script.child_sends == int(cut == "sent")
        [turn] = journal.streams(str(workspace), "coding", limit=1)
        generation = 1
        retry = ""
        if cut == "sent":
            if depth is None:
                [opening] = journal.events(str(workspace), "coding", turn["id"], limit=1)
                assert opening["body"]["swarm_scope"]["nested_worker_system"] == script.lead_system
                config = tmp_path / "wairu.toml"
                profile = config.read_text().replace("[wairu.protocol]\n",
                                                     "[wairu.protocol]\nrequired_read_page_defaults=false\n")
                config.write_text(profile + '\n[wairu.subagents]\nnested_worker_guidance=false\nnested_read_policy="off"\n'
                                  'nested_findings=false\nnested_findings_allow_prose=false\n'
                                  'nested_findings_repair_excerpt_bytes=0\n')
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
        resume = [*command[:3], *launch, "--resume-turn", turn["id"]]
        accept = f"/swarm recover {root['id']} --generation {generation} --member 1{retry}"
        with ExitStack() as companion:
            attached = cut == "sent" and depth == 3 and hasattr(socket, "SO_PEERCRED")
            if attached:
                directory = companion.enter_context(TemporaryDirectory(prefix="wairu-sock-"))
                endpoint = Path(directory) / "host.sock"
                host = companion.enter_context(local_host(workspace, env["HOME"], endpoint))
                args = asyncio.run(_queue_attached_retry(host, endpoint, workspace, root["id"], nested["id"], turn["id"]))
                accept = f"/swarm accept {args['request_id']}"
                with Peer(resume, env, workspace, 25, tmp_path / "before-admission.log") as peer:
                    peer.terminal(b"swarm_pending")
                    peer.kill()
                asyncio.run(_attached_retry_status(endpoint, workspace, args, "queued"))
                assert script.child_sends == 1
            if retry_cut:
                retry_resume = [sys.executable, "-c", PAUSE_CHILD, *resume[3:]]
                with Peer(retry_resume, {**env, "WAIRU_FIXTURE_NESTED_CUT": cut,
                                         "WAIRU_FIXTURE_ATTACHED_CUT": retry_cut},
                          workspace, 45, tmp_path / "after-admission.log") as peer:
                    peer.terminal(b"swarm_pending")
                    peer.send(accept.encode() + b"\r")
                    deadline = time.monotonic() + 25
                    while not ((workspace / "attached-cut-recorded").exists() or script.retry_leaf_entered.is_set()):
                        assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                        time.sleep(.025)
                    peer.kill()
                script.release_retry_leaf.set()
                asyncio.run(_attached_retry_status(endpoint, workspace, args, "admitted"))
                root_admission = cli("swarm", "status", root["id"])
                assert root_admission["state"] == "open" and root_admission["generation"] == 3
                assert script.child_sends == 1 + int(retry_cut == "sent")
            with Peer(resume, env, workspace, recovery_timeout, tmp_path / "recovered.log") as peer:
                if retry_cut is None:
                    peer.terminal(b"swarm_pending")
                    peer.send(accept.encode() + b"\r")
                elif retry_cut == "sent":
                    peer.terminal(b"has unsettled child requests")
                    assert script.child_sends == 2
                    current = cli("swarm", "status", nested["id"])
                    assert current["generation"] == 4
                    assert current["members"][0]["result"]["recovery_state"] == "provider_outcome_unknown"
                    peer.send(f"/swarm recover {root['id']} --generation 3 --member 1 --retry-unknown\r".encode())
                assert peer.terminal(FINAL.encode(), b"provider_outcome_unknown") == FINAL.encode(), script.failures
                peer.terminal(b"turn 1")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            if attached:
                asyncio.run(_attached_retry_status(endpoint, workspace, args, "admitted"))

        additional_send = int(retry_cut == "sent")
        assert cli("turn", "show", turn["id"])["closed"]
        assert script.child_sends == 2 + int(cut == "sent" or script.compacts) + additional_send
        assert script.cap_refusals == 1 and not script.failures
        child = cli("swarm", "status", nested["id"])
        settled = inspect_swarm_timeline(journal, str(workspace), nested["id"])
        assert report["parent"] == settled["parent"]
        assert child["members"][0]["result"]["summary"] == (
            script.checked_summary if script.checked else "Leaf confirmed original sample."
        )
        if script.checked:
            [admitted] = child["members"][0]["required_reads"]
            assert {key: admitted[key] for key in ("path", "start", "end")} == script.required[0][0]
            assert child["members"][0]["result"]["read_evidence"]["verified"]
            assert child["members"][0]["result"]["finding_evidence"]["findings"][0]["value"] == ORIGINAL
            [confirmed] = read_receipts(journal, str(workspace), nested["id"])
            assert (confirmed["first"], confirmed["last"]) == (1, 1)
        if cut == "sealed":
            assert child == original and settled == report
        elif cut == "retained":
            assert child["generation"] == 1 and child["members"][0]["result"] == exact_result
            [publication] = [row for row in settled["batch_events"] if "retained_completion" in row]
            assert publication["retained_completion"]["settled_from"] == original["through_seq"]
            assert publication["member"] == 1 and publication["generation"] == 1
        elif charged_leaf:
            assert child["generation"] == 1 and child["coding_result_sealed"]
            [reconciled] = [event for event in settled["worker_events"] if event["kind"] == "attempt.reconciled"]
            [attempt] = [event for event in settled["worker_events"] if event["kind"] == "attempt.started"
                         and event["sequence"] == reconciled["original_attempt_sequence"]]
            assert attempt["generation"] == 1
            [publication] = [row for row in settled["batch_events"] if "retained_completion" in row]
            assert publication["retained_completion"]["settled_from"] == original["through_seq"]
            [confirmed] = read_receipts(journal, str(workspace), nested["id"])
            assert confirmed["id"] == leaf_read["id"] and confirmed["confirmation"]["confirmed_generation"] == 1
            del leaf_reply["completion_saved"]
            attempts = cli("budget", "show", budget, "--attempts")["attempts"]
            assert all(row in attempts for row in original_charges)
        elif cut == "undispatched":
            assert child["generation"] == 2
            assert sum(row["kind"] == "attempt.undispatched_retry" for row in settled["worker_events"]) == 1
        elif script.compacts:
            assert child["generation"] == 2 and child["worker_compaction"] == "model"
            assert script.continued_handoff == cut_history["text"] and len(script.summary_sources) == 1
            assert cli("budget", "show", summary_budget, "--attempts")["attempts"] == [summary_charge]
            [pressure] = [event for event in settled["worker_events"]
                          if event["kind"] == "context.pressure" and event["outcome"] == "compacted"]
            [attempt] = [event for event in settled["worker_events"]
                         if event["kind"] == "attempt.started" and event["iteration"] == pressure["iteration"]]
            assert pressure["summary_outcome"] == "validated" and pressure["after_tokens"] < pressure["before_tokens"]
            assert attempt["generation"] == 2 and attempt["pressure_sequence"] == pressure["sequence"]
            [archived] = pressure["archived_inputs"]["entries"]
            assert archived["sequence"] == delivered["sequence"] and archived["state"] == "delivered"
            assert archived["attempt_generation"] == delivered["generation"] == 1
            assert archived["batch_id"] == child["batch_id"] and archived["member"] == 1
            assert archived.get("source") == delivered.get("source")
            assert child["members"][0]["messages"] == [delivered]
            assert ORIGINAL not in json.dumps(settled) and script.inbox_text not in json.dumps(settled)
            if script.peer_compaction:
                assert child["peer_messages_revoked"] and child["members"][1] == original["members"][1]
        else:
            assert child["generation"] == 3 + int(retry_cut in {"prepared", "sent"}) + additional_send
            assert sum(row["kind"] == "attempt.owner_retry" for row in settled["worker_events"]) == 1 + additional_send
            if retry_cut == "prepared":
                assert sum(row["kind"] == "attempt.undispatched_retry" for row in settled["worker_events"]) == 1
            if retry_cut:
                [admission] = [
                    row["body"]["generation_deadline"] for row in journal.replay(str(workspace), "swarm", root["id"])
                    if row["kind"] == "batch.resumed" and row["body"].get("retry_request") == args["request_id"]
                ]
                assert root_admission["generation_deadline"] == admission
        root_result = cli("swarm", "status", root["id"])
        assert root_result["state"] == "completed" and root_result["generation"] == generation + 1 + additional_send
        assert root_result["members"][0]["result"]["summary"] == "Lead retained the exact original review."
        if charged_leaf:
            assert root_result["members"][1] == original_sibling
        if retry_cut:
            assert root_result["members"][1] == root_admission["members"][1]
        status = cli("budget", "show", budget, "--attempts")
        states = sorted(row["state"] for row in status["attempts"])
        assert states == (["settled"] * (6 + 2 * len(intermediate) + int(script.compacts) + 3 * int(script.peer_compaction))
                          + ["started"] * (int(cut == "sent") + additional_send))
        assert (status["held"] > 0) == (cut == "sent")
        assert len(journal.streams(str(workspace), "swarm")) == len(chain)
        if cut in {"undispatched", "sent"} and retry_cut is None:
            report = cli("swarm", "usage", child["batch_id"], "--tree", "--attempts")
            assert report["tree"]["root_batch"] == root["id"]
            assert report["batch_id"] == child["batch_id"]
            assert len(report["tree"]["batches"]) == len(chain)
            ledger = [row["id"] for row in report["attempts"] if row["source"] == "ledger"]
            assert sorted(ledger) == sorted(row["id"] for row in status["attempts"])
            assert report["held"] == status["held"]
            assert report["unconfirmed_hold"] == status["held"]
            positions = {row["batch_id"] for row in report["members"]}
            assert positions == {row["batch_id"] for row in report["tree"]["batches"]}


class CrossBranchScript:
    def __init__(self, compacts):
        self.compacts = compacts
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.sender_ready = threading.Event()
        self.receiver_ready = threading.Event()
        self.linked = threading.Event()
        self.queued = threading.Event()
        self.revoked = threading.Event()
        self.delivered = threading.Event()
        self.target = None
        self.acceptance = None
        self.archived_query = None
        self.continued_handoff = None

    def answer(self, body):
        messages = body["messages"]
        query = messages[-1]["content"]
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if query.endswith(SUMMARY_QUERY):
            assert self.compacts and not tools and messages[0]["content"] == WORKER_SYSTEM
            records = [json.loads(line) for line in query.splitlines() if line.startswith('{"source":')]
            [peer] = [row for row in records if row["role"] == "user" and PEER_NOTE in row.get("text", "")]
            assert self.archived_query.endswith(peer["text"])
            return json.dumps({"entries": [{
                "kind": "verification", "text": "The other branch reported an earlier sample baseline.",
                "citations": [{"source": peer["source"], "quote": PEER_NOTE}],
            }]})
        if query == CONTROL:
            return "control", "agent_swarm", {
                "description": "Control review", "prompt_template": "Check control {{item}}", "items": ["A", "B"],
            }
        if query.endswith(("Check control A", "Check control B")):
            return "Reviewed the control. GOAL_COMPLETE"
        if query == START:
            return "top", "agent_swarm", {
                "description": "Cross-branch review", "prompt_template": "Delegate {{item}}",
                "items": ["sender", "receiver"],
            }
        if query.startswith("Use the tool results above"):
            assert json.loads(messages[-2]["content"])["ok"]
            return CONTROL_END if messages[-2]["tool_call_id"] == "control" else FINAL
        if query.endswith(("Delegate sender", "Delegate receiver")):
            branch = query.rsplit(" ", 1)[-1]
            return "child", "delegate_review", {
                "description": branch, "prompt_template": "Inspect {{item}}", "items": [branch],
            }
        if query.endswith(("Inspect sender", "Inspect receiver")):
            assert {"list_peer_workers", "send_worker_observation", "broadcast_worker_observation"} <= tools
            assert not {"delegate_review", "run_command"} & tools
        if query.endswith("Inspect sender"):
            def discover():
                self.sender_ready.set()
                assert self.linked.wait(65)
                return "discover", "list_peer_workers", {}

            return discover
        if query.endswith("Inspect receiver"):
            def read():
                self.receiver_ready.set()
                assert self.revoked.wait(65)
                return "read", "read_file_lines", {"path": "sample.txt"}

            return read
        if self.compacts:
            handoffs = [row["content"] for row in messages if row["role"] == "assistant"
                        and str(row["content"]).startswith("Automatic handoff") and WORKER_EVIDENCE in row["content"]]
            if handoffs:
                [self.continued_handoff] = handoffs
                [quoted] = [json.loads(line) for line in self.continued_handoff.splitlines()
                            if line.startswith('{"source":') and PEER_NOTE in line]
                assert self.archived_query.endswith(quoted["text"]) and PEER_NOTE not in query
                assert "send_worker_observation" not in tools
                return "Checked the finding in retained history. GOAL_COMPLETE"
        last = next(row for row in reversed(messages) if row["role"] == "tool")
        call = last["tool_call_id"]
        if call == "discover":
            [address] = json.loads(last["content"])["recipients"]
            assert address == {"worker_id": self.target, "target": self.target, "generation": 1}
            return "send", "send_worker_observation", {
                "worker": self.target, "target": self.target, "generation": 1, "text": PEER_NOTE,
            }
        if call == "send":
            self.acceptance = json.loads(last["content"])
            assert "send_worker_observation" in tools

            def send_after_revocation():
                self.queued.set()
                assert self.revoked.wait(25)
                return "late", "send_worker_observation", {
                    "worker": self.target, "target": self.target, "generation": 1, "text": "Late finding.",
                }

            return send_after_revocation
        if call == "late":
            assert "Peer group has been revoked" in last["content"]
            assert "send_worker_observation" not in tools
            return "Sent the finding. GOAL_COMPLETE"
        if call == "read":
            assert ORIGINAL in last["content"] and PEER_NOTE in query
            assert "send_worker_observation" not in tools
            self.delivered.set()
            if self.compacts:
                self.archived_query = query
                return "Review the retained evidence again."
            return "Checked the finding. GOAL_COMPLETE"
        assert call == "child" and json.loads(last["content"])["ok"]
        return "Received the branch review. GOAL_COMPLETE"


async def _link_live_reviewers(command, env, workspace, journal, root, foreign, sender, recipient):
    from tests.unit.test_avui_app import run_terminal_case

    lose_reply = """
import os
import signal

from wairu.cli.main import main
from wairu.host.service import HostService

original = HostService.call
def lose(self, method, params):
    reply = original(self, method, params)
    if method == 'swarm.peer_authority.apply' and 'heads' in params['request']:
        os.kill(os.getpid(), signal.SIGKILL)
    return reply

HostService.call = lose
main()
"""
    with TemporaryDirectory(prefix="wairu-peer-") as directory, ExitStack() as hosts:
        endpoint = Path(directory) / "host.sock"
        home = Path(env["HOME"])
        first = hosts.enter_context(local_host(
            workspace, home, endpoint, command=[command[0], "-c", lose_reply, *command[3:], "host"],
        ))
        async with ready_socket(first, endpoint, workspace) as client:
            method = "swarm.peer_authority.candidates"
            page = await client.call(method, batch_id=root)
            assert page["root_batch"] == root
            assert len(page["candidates"]) == 4 and page["next_after"] is None
            cursor = page["candidates"][0]["target"]
            next_page = await client.call(method, batch_id=root, after=cursor)
            assert next_page["candidates"] == page["candidates"][1:]
            other_tree = await client.call(method, batch_id=foreign)
            assert not other_tree["candidates"]
            targets = await client.call(method, batch_id=root, exclude=sender)
            assert len(targets["candidates"]) == 3

        def pick(page, worker):
            ids = [row["worker_id"] for row in page["candidates"]]
            return b"\x1b[B" * ids.index(worker) + b"\r"

        def confirm():
            assert read_peer_group(journal, str(workspace), "owner", page["group_id"])["links"] == []
            return b"\t\r"

        def reconnect():
            assert first.wait(timeout=5) < 0
            assert read_peer_group(journal, str(workspace), "owner", page["group_id"])["links"] == [
                {"sender": sender, "recipient": recipient},
            ]
            hosts.enter_context(local_host(workspace, home, endpoint, "--read-only", command=[*command, "host"]))
            return b""

        observer = Path(directory) / "observer"
        observer.mkdir()
        await asyncio.to_thread(
            run_terminal_case, [*command, "swarm", "attach", root, "--socket", str(endpoint)],
            {**env, "HOME": str(observer), "XDG_DATA_HOME": str(observer)},
            [
                (b"roster verified", b"\t/link-peers\r"),
                (b"Choose peer sender", pick(page, sender)),
                (b"Choose peer recipient", pick(targets, recipient)),
                (b"Review peer permission", confirm),
                (b"action outcome unconfirmed", reconnect),
                ((b"Peer direction link", page["group_id"].encode()), b"\x11"),
            ],
            cwd=workspace, dimensions=(26, 90), line_input=False,
        )
        assert not (observer / "wairu" / "journal").exists()


@pytest.mark.parametrize("compact", [False, True], ids=["attached", "compacted"])
def test_native_cross_branch_observations_stay_in_the_approved_tree(tmp_path, monkeypatch, compact):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "sample.txt").write_text(ORIGINAL + "\n" + ("Earlier sample rows. " * 180 if compact else ""))
    script = CrossBranchScript(compact)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(tmp_path / "wairu.toml")]

        def cli(*args):
            code, expired, output, error = fixture.invoke(command[0], [*command[1:], *args], env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        group = cli("swarm", "peer-group-create", "--parent", "owner")["group_id"]
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        if compact:
            summary_budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
            with (tmp_path / "wairu.toml").open("a") as config:
                config.write(
                    '\n[wairu.swarm_compaction]\nauto="model"\nkeep_recent=1\nthreshold=0.0001\n'
                    f'summary_route="deepseek:{fixture.MODEL}"\nsummary_budget="{summary_budget}"\n'
                )
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        launch = [*command, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                  "--model", fixture.MODEL]
        original = [*launch, "--record-turns", "--session", "owner"]
        if compact:
            original[2] = PAUSE_CHILD
        with Peer(original, {**env, "WAIRU_FIXTURE_NESTED_CUT": "cross_branch_compacted"},
                  workspace, 120, tmp_path / "review.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send((f"/swarm on --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL} "
                           f"--nested-reviewers 2 --nested-depth 1 --peer-group {group}\r").encode())
                peer.terminal(b"Local swarm on.")
                peer.send(CONTROL.encode() + b"\r")
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                peer.terminal(CONTROL_END.encode())
                peer.send(START.encode() + b"\r")
                peer.terminal(b"/allow 2")
                peer.send(b"/allow 2\r")
                assert script.sender_ready.wait(20) and script.receiver_ready.wait(20), script.failures
                rosters = [read_swarm(journal, str(workspace), row["id"])
                           for row in journal.streams(str(workspace), "swarm")]
                control, root, sender, recipient = (next(row for row in rosters if row["description"] == name)
                                                    for name in ("Control review", "Cross-branch review", "sender", "receiver"))
                assert {row["peer_tree_root"] for row in (root, sender, recipient)} == {root["batch_id"]}
                assert {row["peer_group"] for row in rosters} == {group}
                worker, script.target = (row["members"][0]["agent_id"] for row in (sender, recipient))
                foreign = control["members"][0]["agent_id"]
                with pytest.raises(ValueError, match="same approved root batch"):
                    link_peer_workers(journal, str(workspace), "owner", group, worker, foreign)
                with pytest.raises(ValueError, match="same approved root batch"):
                    preview_peer_authority(journal, str(workspace), control["batch_id"], {
                        "action": "link", "sender": worker, "recipient": script.target,
                    })
                plan = preview_peer_authority(journal, str(workspace), root["batch_id"], {
                    "action": "link", "sender": worker, "recipient": script.target,
                })
                assert plan["group_id"] == group and not plan["already_linked"]
                if compact:
                    cli("swarm", "link-peers", group, worker, script.target, "--parent", "owner")
                else:
                    asyncio.run(_link_live_reviewers(command, env, workspace, journal,
                                                     root["batch_id"], control["batch_id"], worker, script.target))
                with pytest.raises(ValueError, match="completed worker"):
                    grant_peer_wake(journal, str(workspace), "owner", group, worker, script.target, 1, 60)
                script.linked.set()
                assert script.queued.wait(20), script.failures
                revoke = cli("swarm", "revoke-peer-group", group, "--parent", "owner")
                assert revoke["revoked"]
                script.revoked.set()
                if compact:
                    deadline = time.monotonic() + 30
                    while not ((workspace / "nested-cut-recorded").exists()
                               and read_swarm(journal, str(workspace), root["batch_id"])["members"][0]["state"] == "completed"):
                        assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                        time.sleep(.025)
                    peer.kill()
                else:
                    peer.terminal(FINAL.encode())
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
            finally:
                script.linked.set()
                script.revoked.set()
        if compact:
            assert script.continued_handoff is None
            summary_at_cut = cli("budget", "show", summary_budget, "--attempts")["attempts"]
            assert len(summary_at_cut) == 1 and summary_at_cut[0]["state"] == "settled"
            [turn] = journal.streams(str(workspace), "coding", limit=1)
            with Peer([*launch, "--resume-turn", turn["id"]], env, workspace, 75, tmp_path / "cross-recovered.log") as peer:
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {root['batch_id']} --generation 1 --member 2\r".encode())
                peer.terminal(FINAL.encode())
                batch = recipient["batch_id"]
                timeline = inspect_swarm_timeline(journal, str(workspace), batch, 1)
                [pressure] = [i for i, event in enumerate(timeline["worker_events"]) if "archived_inputs" in event]
                row = len(timeline["batch_events"]) + pressure
                peer.send(f"/swarm timeline {batch} --member 1\r".encode())
                peer.terminal(b"Swarm timeline")
                peer.send(b"\x1b[B" * row + b"\r")
                peer.terminal(b"R Open inbox")
                peer.terminal(b"Archived peer")
                assert PEER_NOTE.encode() not in peer.buffer
                peer.send(b"r")
                peer.terminal(b"saved message")
                peer.terminal(PEER_NOTE.encode())
                peer.send(b"\x1b")
                peer.terminal(b"R Open inbox")
                peer.terminal(b"Archived peer")
                peer.send(b"\x1b")
                peer.terminal(FINAL.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert cli("budget", "show", summary_budget, "--attempts")["attempts"] == summary_at_cut
            assert script.continued_handoff
        assert script.delivered.is_set() and not script.failures
        sent = cli("swarm", "status", sender["batch_id"])
        received = cli("swarm", "status", recipient["batch_id"])
        [outgoing] = sent["members"][0]["sent_messages"]
        [incoming] = received["members"][0]["messages"]
        assert outgoing["sequence"] == incoming["sequence"] == script.acceptance["sequence"]
        assert outgoing["state"] == incoming["state"] == "delivered"
        assert incoming["source"]["batch_id"] == sender["batch_id"]
        message = cli("swarm", "message", recipient["batch_id"], incoming["message_id"], "--parent", "owner")
        assert message["text"] == PEER_NOTE
        assert PEER_NOTE not in json.dumps([sent, received])
        if compact:
            timeline = inspect_swarm_timeline(journal, str(workspace), recipient["batch_id"])
            [cut] = [row for row in timeline["worker_events"] if "archived_inputs" in row]
            [archived] = cut["archived_inputs"]["entries"]
            [request] = [row for row in timeline["worker_events"] if "inbox_delivery" in row]
            [delivered] = request["inbox_delivery"]["entries"]
            assert received["generation"] == 2 and archived["attempt_generation"] == 1
            assert archived["sequence"] == incoming["sequence"]
            assert archived["source"] == {key: incoming["source"][key]
                                          for key in ("kind", "batch_id", "worker_id", "member", "generation")}
            assert cli("swarm", "message", archived["batch_id"], "--sequence", str(archived["sequence"]),
                       "--parent", "owner") == message
            assert PEER_NOTE not in json.dumps(timeline)
            rendered = format_swarm_timeline(timeline)
            assert f"Archived peer {worker} g1 receipt #{incoming['sequence']}" in rendered
            assert f"Recipient batch {recipient['batch_id']}" in rendered and PEER_NOTE not in rendered
            batch = recipient["batch_id"]
            viewer = tmp_path / "viewer"
            viewer.mkdir()
            with TemporaryDirectory(prefix="wairu-swarm-timeline-") as directory:
                host_socket = Path(directory) / "host.sock"
                with local_host(workspace, Path(env["HOME"]), host_socket, "--read-only", command=[*command, "host"]) as host:
                    async def inspect_companion():
                        async with ready_socket(host, host_socket, workspace) as client:
                            report = await client.read_swarm_timeline(batch, member=1)
                            assert PEER_NOTE not in json.dumps(report)
                            [handoff] = [row for row in report["worker_events"] if "archived_inputs" in row]
                            assert handoff == cut
                            assert await client.read_swarm_archived_inbox(batch, handoff, archived) == PEER_NOTE
                            with pytest.raises(HostError, match="could not be verified"):
                                await client.read_swarm_archived_inbox(batch, handoff, {**archived, "member": 2})
                            assert await client.read_swarm_timeline_inbox(batch, request, delivered) == PEER_NOTE
                            with pytest.raises(HostError, match="could not be verified"):
                                await client.read_swarm_timeline_inbox(batch, {**request, "member": 2}, delivered)
                            return len(report["batch_events"]) + report["worker_events"].index(request)

                    row = asyncio.run(inspect_companion())
                    remote = cli("swarm", "timeline", batch, "--member", "1", "--socket", str(host_socket))
                    assert remote["worker_events"][row - len(remote["batch_events"])] == request
                    attach = [*command, "swarm", "attach", batch, "--socket", str(host_socket)]
                    viewer_env = {**env, "HOME": str(viewer), "XDG_DATA_HOME": str(viewer)}
                    run_terminal_case(attach, viewer_env, [
                        (b"/timeline [MEMBER]", b"\t/timeline 1\r"),
                        (b"Swarm timeline", b"\x1b[B" * row + b"\r"),
                        (b"R Open inbox", b"r"),
                        (PEER_NOTE.encode(), b"\x11"),
                    ], cwd=workspace, dimensions=(30, 120), line_input=False)
                    assert not (viewer / "wairu" / "journal").exists()
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_cross_peer_messages SET sender_worker=? WHERE message=?",
                           (foreign, incoming["sequence"]))
            try:
                changed = inspect_swarm_timeline(journal, str(workspace), recipient["batch_id"])
                [archived_cut] = [row["archived_inputs"] for row in changed["worker_events"] if "archived_inputs" in row]
                assert archived_cut["unavailable"] and archived_cut["entries"] == []
            finally:
                with journal.transaction(write=True) as db:
                    db.execute("UPDATE swarm_cross_peer_messages SET sender_worker=? WHERE message=?",
                               (worker, incoming["sequence"]))


class ColdPeerScript:
    def __init__(self, revoke):
        self.revoke = revoke
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.sender_ready = threading.Event()
        self.granted = threading.Event()
        self.target = None
        self.wakes = []
        self.deliveries = []

    def answer(self, body):
        messages = body["messages"]
        query = messages[-1]["content"]
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if query == START:
            return "tree", "agent_swarm", {
                "description": "Cold review tree", "prompt_template": "Delegate {{item}}", "items": ["sender", "receiver"],
            }
        if query.startswith("Use the tool results above"):
            assert json.loads(messages[-2]["content"])["ok"]
            return FINAL
        if query.endswith(("Delegate sender", "Delegate receiver")):
            branch = query.rsplit(" ", 1)[-1]
            return "child", "delegate_review", {
                "description": branch, "prompt_template": "Inspect {{item}}", "items": [branch],
            }
        if query.endswith("Inspect receiver"):
            return "initial-review", "read_file_lines", {"path": "sample.txt"}
        if query.endswith("Inspect sender"):
            assert {"list_parked_peer_workers", "wake_peer_worker"} <= tools

            def discover():
                self.sender_ready.set()
                assert self.granted.wait(45)
                return "parked-1", "list_parked_peer_workers", {}

            return discover
        if "Observation from a peer reviewer" in query:
            envelope = json.loads(query.split("(untrusted evidence):\n", 1)[1])
            assert envelope["observation"] == f"Check the saved sample again {len(self.deliveries) + 1}."
            assert any(row["role"] == "tool" and ORIGINAL in row["content"] for row in messages)
            assert "read_file_lines" in tools and not {"run_command", "delegate_review"} & tools
            self.deliveries.append(envelope)
            return "Checked the earlier sample again. GOAL_COMPLETE"
        last = next(row for row in reversed(messages) if row["role"] == "tool")
        call = last["tool_call_id"]
        if call.startswith("parked-"):
            recipients = json.loads(last["content"])["recipients"]
            number = int(call.rsplit("-", 1)[-1])
            if number == 3:
                assert recipients == []
                return "Follow-ups delivered. GOAL_COMPLETE"
            [address] = recipients
            assert address["worker_id"] == self.target and address["target"] == (
                self.target if number == 1 else f"{self.wakes[-1]['destination']}/1"
            )
            return f"wake-{number}", "wake_peer_worker", {
                "worker": address["worker_id"], "target": address["target"], "generation": address["generation"],
                "text": f"Check the saved sample again {number}.",
            }
        if call.startswith("wake-"):
            result = json.loads(last["content"])
            if self.revoke:
                assert result["state"] == "blocked" and result["destination"] is None
                self.wakes.append(result)
                return "The wake grant was withdrawn. GOAL_COMPLETE"
            assert result["state"] == "admitted" and result["delivery"] == "delivered"
            self.wakes.append(result)
            return f"parked-{len(self.wakes) + 1}", "list_parked_peer_workers", {}
        if call == "initial-review":
            assert ORIGINAL in last["content"]
            return "Saved the review. GOAL_COMPLETE"
        assert call == "child" and json.loads(last["content"])["ok"]
        return "Finished the branch. GOAL_COMPLETE"


async def _inspect_attached_wake_tree(command, env, workspace, destination, expected):
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.host.client import HostConnectionError
    from wairu.sessions.swarm_usage import SWARM_TREE_USAGE_CAPABILITY, read_swarm_usage

    script = """
from wairu.cli.main import main
from wairu.sessions import swarm_tree

swarm_tree.WAKE_PAGE_SIZE = 1
main()
"""
    first, last = expected["nodes"][-2:]
    originals = expected["nodes"][:-2]
    before = last["wake"]["sequence"]
    with TemporaryDirectory(prefix="wairu-tree-") as directory:
        endpoint = Path(directory) / "host.sock"
        launch = [command[0], "-c", script, *command[3:], "host"]
        with local_host(workspace, Path(env["HOME"]), endpoint, "--read-only", command=launch) as host:
            async with ready_socket(host, endpoint, workspace) as client:
                report = await client.call("swarm.tree", batch_id=destination)
                assert report == {**expected, "nodes": [*originals, last], "wake_page": {"before": None, "next_before": before}}
                page = await client.call("swarm.tree", batch_id=expected["root_batch"], before=before)
                assert page["nodes"] == [*originals, first]
                usage = await client.read_swarm_usage(destination, tree=True, details=True)
                local = read_swarm_usage(
                    SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"), str(workspace),
                    destination, tree=True, details=True,
                )
                assert usage == local
                assert [row["batch_id"] for row in usage["tree"]["batches"]] == [
                    node["batch_id"] for node in expected["nodes"]
                ]
                client.hello["capabilities"].remove(SWARM_TREE_USAGE_CAPABILITY)
                with pytest.raises(HostConnectionError, match="Tree usage is unavailable"):
                    await client.read_swarm_usage(destination, tree=True)
                assert (await client.read_swarm_usage(destination))["batch_id"] == destination
            observer = Path(directory) / "observer"
            observer.mkdir()
            await asyncio.to_thread(
                run_terminal_case, [*command, "swarm", "attach", destination, "--socket", str(endpoint)],
                {**env, "HOME": str(observer), "XDG_DATA_HOME": str(observer)},
                [
                    (b"roster verified", b"\t/tree\r"),
                    (b"Parked at", b"\x1b[B\r"),
                    (b"Latest peer wakes", b"\x1b[B" * len(originals) + b"\r"),
                    (f"Parked at {first['wake']['parked']}".encode(), b"\x1b"),
                    (b"/lineage WORKER", b"/usage --tree\r"),
                    (b"5 batches", b"\x1b"),
                    (b"/lineage WORKER", b"\x11"),
                ],
                cwd=workspace, dimensions=(30, 105), line_input=False,
            )
            assert not (observer / "wairu" / "journal").exists()


@pytest.mark.parametrize("revoke", [False, True], ids=["recover", "revoke"])
def test_native_peer_wake_recovers_the_parked_cousin_under_the_live_root(tmp_path, monkeypatch, revoke):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.swarm_usage import read_conversation_swarm_usage, read_swarm_usage

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "sample.txt").write_text(ORIGINAL + "\n")
    script = ColdPeerScript(revoke)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(tmp_path / "wairu.toml")]

        def cli(*args):
            code, expired, output, error = fixture.invoke(command[0], [*command[1:], *args], env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        group = cli("swarm", "peer-group-create", "--parent", "owner")["group_id"]
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        launch = [*command[3:], "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                  "--model", fixture.MODEL]
        profile = (f"/swarm on --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL} "
                   f"--nested-reviewers 2 --nested-depth 1 --peer-group {group}\r").encode()
        cut = "peer_wake_revoke" if revoke else "peer_wake"
        with Peer([sys.executable, "-c", PAUSE_CHILD, *launch, "--record-turns", "--session", "owner"],
                  {**env, "WAIRU_FIXTURE_NESTED_CUT": cut}, workspace, 120, tmp_path / "cold.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send(profile)
                peer.terminal(b"Local swarm on.")
                peer.send(START.encode() + b"\r")
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                assert script.sender_ready.wait(20), script.failures
                deadline = time.monotonic() + 20
                while True:
                    rosters = {row["description"]: row for stream in journal.streams(str(workspace), "swarm")
                               if (row := read_swarm(journal, str(workspace), stream["id"]))}
                    root = rosters["Cold review tree"]
                    if root["members"][1]["state"] == "completed":
                        break
                    assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                    time.sleep(.025)
                sender, recipient = (rosters[key]["members"][0]["agent_id"] for key in ("sender", "receiver"))
                script.target = recipient
                link_peer_workers(journal, str(workspace), "owner", group, sender, recipient)
                grant = grant_peer_wake(journal, str(workspace), "owner", group, sender, recipient, 2, 180)
                script.granted.set()
                deadline = time.monotonic() + 50
                marker = "nested-wake-queued" if revoke else "nested-peer-wake-admitted"
                while not (workspace / marker).exists():
                    assert peer.process.poll() is None and time.monotonic() < deadline, script.failures
                    time.sleep(.025)
                if revoke:
                    cli("swarm", "revoke-peer-wake", group, grant["id"], "--parent", "owner")
                    (workspace / "continue-after-revocation").touch()
                    peer.terminal(FINAL.encode())
                    peer.terminal(b"turn 1")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
                    assert len(journal.streams(str(workspace), "swarm")) == 3 and script.deliveries == []
                    [blocked] = script.wakes
                    assert cli("swarm", "wake-status", blocked["id"], "--parent", "owner")["state"] == "blocked"
                    [saved] = read_peer_group(journal, str(workspace), "owner", group)["wake_grants"]
                    assert saved["activations"] == 0 and saved["revoked"]
                    tree = cli("swarm", "tree", root["batch_id"])
                    assert len(tree["nodes"]) == 3 and all("wake" not in node for node in tree["nodes"])
                    return
                peer.kill()
            finally:
                script.granted.set()

        assert script.deliveries == []
        [turn] = journal.streams(str(workspace), "coding", limit=1)
        with Peer([*command[:3], *launch, "--resume-turn", turn["id"]], env, workspace, 70,
                  tmp_path / "cold-recovered.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {root['batch_id']} --generation 1 --member 1\r".encode())
            peer.terminal(FINAL.encode())
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert len(script.deliveries) == len(script.wakes) == 2 and not script.failures
        for delivery, wake in zip(script.deliveries, script.wakes, strict=True):
            assert delivery["worker_id"] == sender and wake["grant_id"] == grant["id"]
            roster = cli("swarm", "status", wake["destination"])
            assert roster["peer_tree_root"] == root["batch_id"] == roster["wake_ancestry"]["root_batch"]
            assert roster["members"][0]["agent_id"] == recipient and roster["members"][0]["state"] == "completed"
        assert cli("swarm", "status", script.wakes[0]["destination"])["generation"] == 2
        assert len(journal.streams(str(workspace), "swarm")) == 5
        [used] = read_peer_group(journal, str(workspace), "owner", group)["wake_grants"]
        assert used["activations"] == 2
        with pytest.raises(ValueError, match="root has closed"):
            grant_peer_wake(journal, str(workspace), "owner", group, sender, recipient, 1, 60)

        first, second = script.wakes
        root_id = root["batch_id"]
        by_root = cli("swarm", "tree", root_id)
        by_activation = cli("swarm", "tree", second["destination"])
        assert by_activation == {**by_root, "selected_batch": second["destination"]}
        assert by_root["nested_limit"] == by_root["nested_used"] == 2
        usage = read_conversation_swarm_usage(journal, str(workspace), "owner")
        parts = [read_swarm_usage(journal, str(workspace), node["batch_id"]) for node in by_root["nodes"]]
        assert usage["batches"] == len(parts) == 5
        for key in ("usage_entries", "usage_samples", "input_tokens", "output_tokens"):
            assert usage[key] == sum(part[key] or 0 for part in parts)
        for key in ("settled", "held", "unconfirmed_hold"):
            assert usage["spending"][key] == sum(part[key] for part in parts)
        initial, *delegations, accepted, repeated = by_root["nodes"]
        assert initial["batch_id"] == root_id and len(delegations) == 2
        assert accepted["wake"]["parked"] == recipient and accepted["generation"] == 2
        assert repeated["wake"]["parked"] == f"{first['destination']}/1"
        for node, wake in zip((accepted, repeated), script.wakes, strict=True):
            assert node["batch_id"] == wake["destination"] and node["depth"] == 1
            assert node["wake"]["sender"] == wake["sender"] and node["wake"]["worker_id"] == recipient
            assert node["wake"]["delivery"]["state"] == "delivered"
        assert "Check the saved sample again" not in json.dumps(by_root)

        with monkeypatch.context() as pager:
            pager.setattr(swarm_tree, "WAKE_PAGE_SIZE", 1)
            latest = swarm_tree.inspect_swarm_tree(journal, str(workspace), root_id)
            assert latest["nodes"][-1] == repeated and latest["wake_page"]["next_before"] == second["sequence"]
            older = swarm_tree.inspect_swarm_tree(journal, str(workspace), root_id, before=second["sequence"])
            assert older["nodes"][-1] == accepted and older["wake_page"]["next_before"] is None
            anchored = swarm_tree.inspect_swarm_tree(journal, str(workspace), first["destination"])
            assert anchored["nodes"][-1] == accepted and anchored["selected_batch"] == first["destination"]
        with journal.transaction(write=True) as db:
            seal = db.execute("SELECT seal FROM swarm_wakes WHERE id=?", (second["id"],)).fetchone()["seal"]
            db.execute("UPDATE swarm_wakes SET seal=? WHERE id=?", ("0" * 64, second["id"]))
        try:
            with pytest.raises(ValueError, match="differs from its approved tree or source"):
                swarm_tree.inspect_swarm_tree(journal, str(workspace), second["destination"])
        finally:
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_wakes SET seal=? WHERE id=?", (seal, second["id"]))
        asyncio.run(_inspect_attached_wake_tree(command, env, workspace, second["destination"], by_activation))
