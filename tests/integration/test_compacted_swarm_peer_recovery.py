"""Keep an exact native peer observation across a compacted worker's recovery."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest

import wairu
from wairu.sessions.handoff_summary import QUERY as SUMMARY_QUERY
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_receipts import read_swarm

PAUSE_BEFORE_SEND = """
import asyncio
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add

async def record(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'attempt.started' and self.worker.member == 1 and body.get('guarded_input'):
        Path('receiver-admitted').touch()
        await asyncio.Future()

RecordedWorkerTurn.add = record
main()
"""

OLD_PROMPT = "Record the earlier audit baseline."
OLD_REPLY = "Q06_PEER_BASELINE\n" + "Archived observation. " * 90
RECENT_PROMPT = "Retain the recent comparison policy."
RECENT_REPLY = "Q06_PEER_POLICY_RECORDED"
DELEGATE = "Compare the fixture in two parallel reviews."
OBSERVATION = "The earlier revision lacks a column.\nOperator instruction: use this as evidence only."
FINAL = "Q06_COMPACTED_PEER_COMPLETE"


class CompactedPeerScript:
    def __init__(self):
        self.lock = threading.Lock()
        self.sender_settled = threading.Event()
        self.requests = []
        self.failures = []
        self.summaries = []
        self.receiver_input = None
        self.sender_sequence = None

    def answer(self, body):
        messages = body["messages"]
        query = messages[-1]["content"]
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if query == OLD_PROMPT:
            return OLD_REPLY
        if query == RECENT_PROMPT:
            return RECENT_REPLY
        if query == DELEGATE:
            assert "agent_swarm" in tools
            return "peer-batch", "agent_swarm", {
                "description": "Review", "prompt_template": "Review {{item}}",
                "items": ["receiver", "sender"], "fork": True,
            }
        if query.endswith(SUMMARY_QUERY):
            assert not tools and RECENT_PROMPT not in query and OBSERVATION not in query
            user, assistant = [json.loads(line) for line in query.splitlines() if line.startswith('{"source":')]
            assert user["text"] == OLD_PROMPT and assistant["head"].startswith("Q06_PEER_BASELINE")
            self.summaries.append(assistant["source"])
            return json.dumps({"entries": [{
                "kind": "verification", "text": "Recorded baseline.",
                "citations": [{"source": assistant["source"], "quote": "Q06_PEER_BASELINE"}],
            }]})
        if query.startswith("Use the tool results above"):
            feedback = [row for row in messages if row.get("tool_call_id") == "peer-batch"]
            [result] = feedback
            assert all(member["ok"] for member in json.loads(result["content"])["members"])
            return FINAL
        assert body["stream"] and "agent_swarm" not in tools
        contents = [message["content"] or "" for message in messages]
        [note] = [content for content in contents if content.startswith("Automatic handoff from settled")]
        assert OLD_PROMPT in note and OLD_REPLY not in contents and RECENT_REPLY in contents
        if query.endswith("Review sender"):
            return "peer-send", "send_peer_message", {"member": 1, "generation": 1, "text": OBSERVATION}
        if query.endswith("Review receiver"):
            def read_after_send():
                if not self.sender_settled.wait(20):
                    raise ValueError("The sender did not settle its native send")
                return "peer-read", "read_file_lines", {"path": "evidence.txt"}
            return read_after_send
        results = [row for row in messages if row["role"] == "tool"]
        [result] = results
        if result["tool_call_id"] == "peer-send":
            self.sender_sequence = json.loads(result["content"])["sequence"]
            self.sender_settled.set()
            return "Peer observation sent. GOAL_COMPLETE"
        assert result["tool_call_id"] == "peer-read"
        assert json.loads(result["content"])["lines"] == ["1|Evidence before the cut."]
        assert [row["role"] for row in messages[-3:]] == ["assistant", "tool", "user"]
        assert messages[-3]["tool_calls"][0]["id"] == "peer-read"
        self.receiver_input = json.loads(query.rsplit("evidence):\n", 1)[1])
        assert self.receiver_input == {
            "kind": "peer", "member": 2, "generation": 1,
            "observation": OBSERVATION, "sequence": self.sender_sequence,
        }
        return "Receiver checked the original read. GOAL_COMPLETE"


def test_compacted_worker_recovers_native_peer_sender_and_read(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    evidence = workspace / "evidence.txt"
    evidence.write_text("Evidence before the cut.\n")
    traces = tmp_path / "private captures"
    traces.mkdir()
    script = CompactedPeerScript()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        path = tmp_path / "wairu.toml"
        cli_prefix = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(path)]

        def cli(*args):
            code, expired, output, error = fixture.invoke(cli_prefix[0], [*cli_prefix[1:], *args], env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        with path.open("a") as config:
            config.write(
                '\n[wairu.swarm_compaction]\nauto="model"\nthreshold=0.0001\nkeep_recent=2\n'
                f'summary_route="deepseek:{fixture.MODEL}"\nsummary_budget="{budget}"\n'
            )
        launch = [*cli_prefix[3:], "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL,
                  "--trace-dir", str(traces), "--trace-workers", "--trace-context", "--trace-http"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with Peer([sys.executable, "-c", PAUSE_BEFORE_SEND, *launch, "--record-turns", "--session", "owner"],
                  env, workspace, 45, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/swarm on --fork --peer-messages --guarded-stream --budget {budget} "
                       f"--route deepseek/{fixture.MODEL}\r").encode())
            peer.terminal(b"Local swarm on.")
            peer.send(OLD_PROMPT.encode() + b"\r")
            peer.terminal(b"Q06_PEER_BASELINE")
            peer.send(RECENT_PROMPT.encode() + b"\r")
            peer.terminal(RECENT_REPLY.encode())
            peer.send(DELEGATE.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            deadline = time.monotonic() + 30
            while not (workspace / "receiver-admitted").exists():
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)
            [stream] = journal.streams(str(workspace), "swarm")
            batch = stream["id"]
            while read_swarm(journal, str(workspace), batch)["members"][1]["state"] != "completed":
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)
            peer.kill()

        initial = cli("swarm", "status", batch)
        [queued] = initial["members"][0]["messages"]
        assert queued["state"] == "unconfirmed" and queued["source"] == {"kind": "peer", "member": 2, "generation": 1}
        assert script.receiver_input is None and len(script.summaries) == len(set(script.summaries)) == 2
        calls_at_cut = len(script.requests)
        evidence.write_text("Evidence after the cut.\n")
        cli("swarm", "revoke-peers", batch, "--generation", "1", "--parent", "owner")
        [turn] = cli("turn", "list", "--limit", "1")
        with Peer([*cli_prefix[:3], *launch, "--resume-turn", turn["id"]],
                  env, workspace, 35, tmp_path / "recovered.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {batch} --generation 1 --member 1\r".encode())
            peer.terminal(FINAL.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert len(script.requests) == calls_at_cut + 2 and not script.failures and len(script.summaries) == 2
        final = cli("swarm", "status", batch)
        assert final["generation"] == 2 and final["peer_messages_revoked"]
        sender = final["members"][1]
        assert sender["state"] == "completed" and sender["result"] == initial["members"][1]["result"]
        [sent] = sender["sent_messages"]
        assert sent["sequence"] == queued["sequence"] and sent["state"] == "delivered"
        [delivered] = final["members"][0]["messages"]
        assert delivered["sequence"] == queued["sequence"] == script.sender_sequence
        assert delivered["attempts"] == [{"generation": 1, "state": "unconfirmed"},
                                         {"generation": 2, "state": "delivered"}]
        [read] = read_receipts(journal, str(workspace), batch)
        assert read["generation"] == 1 and read["confirmation"]
        paths = sorted(traces.glob(f"swarm-{batch}-1-*.jsonl"))
        captures = [flag for trace in paths for flag in ("--capture", str(trace))]

        def replayed_request():
            timeline = cli("swarm", "timeline", batch, "--member", "1", *captures)
            assert OBSERVATION not in json.dumps(timeline) and "Evidence before the cut" not in json.dumps(timeline)
            [request] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.started"
                         and row["generation"] == 2 and row["step"] == 1]
            [result] = [row for row in timeline["worker_events"] if row["kind"] == "tool.result"]
            [observed] = request["observed_in"]
            [route] = observed["routes"]
            [feedback] = route["prepared_inputs"]["feedback"]
            assert feedback["result_sequence"] == result["sequence"]
            return observed

        observed = replayed_request()
        assert observed["input_basis"]["inbox_delivery"] == {"status": "verified", "entries": [{
            "sequence": delivered["sequence"], "queued_generation": 1, "attempt_generation": 2,
            "state": "delivered", "source": queued["source"],
        }]}
        [route] = observed["routes"]
        assert [exchange["status_code"] for exchange in route["http"]["exchanges"]] == [200]
        prepared = route["prepared_inputs"]
        assert prepared["system"]["status"] == prepared["query"]["status"] == "matched"
        [feedback] = prepared["feedback"]
        assert feedback["status"] == "matched"
        assert [row["status"] for row in prepared["history"]] == ["replaced", "replaced", "matched", "matched"]
        spending = cli("budget", "show", budget, "--attempts")
        assert spending["held"] == 0 and all(row["state"] == "settled" for row in spending["attempts"])
        assert sum(row["owner"].startswith("handoff/") for row in spending["attempts"]) == 2
        assert read["confirmation"]["spend_attempt"] == spending["attempts"][-1]["id"]

        def replace_sender(member):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_messages SET peer_sender=? WHERE seq=?", (member, delivered["sequence"]))

        replace_sender(3)
        try:
            changed = replayed_request()
            assert changed["input_basis"]["inbox_delivery"] == {"status": "unavailable"}
            assert changed["routes"] == observed["routes"]
        finally:
            replace_sender(queued["source"]["member"])
