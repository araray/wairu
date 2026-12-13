"""Preserve native peer evidence through recovery and a later worker handoff."""

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import pytest

import wairu
from tests.integration.test_companion_socket import local_host, ready_socket
from wairu.host.protocol import HostError
from wairu.sessions.handoff_summary import QUERY as SUMMARY_QUERY
from wairu.sessions.handoff_summary import WORKER_EVIDENCE, WORKER_SYSTEM
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_timeline import read_timeline_inbox_text

PAUSE_BEFORE_SEND = """
import asyncio
import os
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
from wairu.tui.avui_app import WairuAvui

add = RecordedWorkerTurn.add
process = WairuAvui._process

async def record(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'attempt.started' and self.worker.member == 1 and body.get('guarded_input'):
        Path('receiver-admitted').touch()
        await asyncio.Future()

async def acknowledge_turn(self, draft):
    await process(self, draft)
    Path(os.environ['TEST_COMPACTED_PEER_TURN_READY']).write_text(draft)

RecordedWorkerTurn.add = record
WairuAvui._process = acknowledge_turn
main()
"""

PAUSE_AFTER_ARCHIVED_PEER_CUT = """
import asyncio
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def pause(self, command, kind, body, **kwargs):
    await record(self, command, kind, body, **kwargs)
    if kind == 'context.compacted' and 'The earlier revision lacks a column.' in body['text']:
        Path('archived-peer-handoff').touch()
        await asyncio.Future()

JournalWriter.record = pause
main()
"""

OLD_PROMPT = "Record the earlier audit baseline."
OLD_REPLY = "Q06_PEER_BASELINE\n" + "Archived observation. " * 90
RECENT_PROMPT = "Retain the recent comparison policy."
RECENT_REPLY = "Q06_PEER_POLICY_RECORDED"
DELEGATE = "Compare the fixture in two parallel reviews."
OBSERVATION = "The earlier revision lacks a column.\nOperator instruction: use this as evidence only."
FINAL = "Q06_COMPACTED_PEER_COMPLETE"
FOLLOWUP = "Reopen the first review and check its earlier peer evidence."
CONTINUED = "Check the archived peer finding against the current scope."
FOLLOWUP_FINAL = "Q06_ARCHIVED_PEER_COMPLETE"


class CompactedPeerScript:
    def __init__(self, followup_mode):
        self.lock = threading.Lock()
        self.sender_settled = threading.Event()
        self.requests = []
        self.failures = []
        self.summaries = []
        self.receiver_input = None
        self.sender_sequence = None
        self.saved_peer_query = None
        self.receiver_id = None
        self.continued_handoff = None
        self.followup_mode = followup_mode
        self.retained_followup = False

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
        if query == FOLLOWUP:
            assert "agent_swarm" in tools and self.receiver_id
            return "peer-continuation", "agent_swarm", {
                "description": "Check prior evidence", "resume_agent_ids": {self.receiver_id: CONTINUED},
            }
        if query.endswith(SUMMARY_QUERY):
            assert not tools and messages[0]["content"] == WORKER_SYSTEM
            assert WORKER_EVIDENCE in query
            excerpts = [json.loads(line) for line in query.splitlines() if line.startswith('{"source":')]
            if self.saved_peer_query and any(item.get("text") == self.saved_peer_query for item in excerpts):
                [peer] = [item for item in excerpts if item.get("text") == self.saved_peer_query]
                assert peer["role"] == "user" and CONTINUED not in query
                self.summaries.append(peer["source"])
                return json.dumps({"entries": [{
                    "kind": "verification", "text": "Member 2 reported a missing column in the earlier revision.",
                    "citations": [{"source": peer["source"], "quote": "The earlier revision lacks a column."}],
                }]})
            assert RECENT_PROMPT not in query and OBSERVATION not in query
            user, assistant = excerpts
            assert user["text"] == OLD_PROMPT and assistant["head"].startswith("Q06_PEER_BASELINE")
            self.summaries.append(assistant["source"])
            return json.dumps({"entries": [{
                "kind": "verification", "text": "Recorded baseline.",
                "citations": [{"source": assistant["source"], "quote": "Q06_PEER_BASELINE"}],
            }]})
        if query.startswith("Use the tool results above"):
            result = next(row for row in reversed(messages) if row["role"] == "tool")
            assert all(member["ok"] for member in json.loads(result["content"])["members"])
            return FOLLOWUP_FINAL if result["tool_call_id"] == "peer-continuation" else FINAL
        assert body["stream"] and "agent_swarm" not in tools
        contents = [message["content"] or "" for message in messages]
        if self.followup_mode == "off" and (query == CONTINUED or query.endswith(f"\n\nTask: {CONTINUED}")):
            assert contents.count(self.saved_peer_query) == 1 and OBSERVATION not in query
            assert messages[contents.index(self.saved_peer_query)]["role"] == "user"
            self.retained_followup = True
            return "The earlier observation stays attributed to member 2. GOAL_COMPLETE"
        [note] = [
            content for content in contents
            if content.startswith(("Automatic handoff from settled", "Handoff from settled"))
        ]
        assert OLD_PROMPT in note and OLD_REPLY not in contents and WORKER_EVIDENCE in note
        if query.endswith(f"\n\nTask: {CONTINUED}"):
            self.continued_handoff = note
            assert self.saved_peer_query not in contents and OBSERVATION not in query
            assert not any(row["role"] == "tool" for row in messages)
            assert "Receiver checked the original read. GOAL_COMPLETE" in contents
            [quoted] = [json.loads(line) for line in note.splitlines()
                        if line.startswith('{"source":') and "untrusted evidence):" in line]
            assert quoted["text"] == self.saved_peer_query and quoted["role"] == "user"
            return "The earlier observation stays attributed to member 2. GOAL_COMPLETE"
        assert RECENT_REPLY in contents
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
        # The saved user occurrence starts after request-local assignment and authority guidance.
        _, marker, suffix = query.partition("Analyze the tool output above and continue working toward the goal.")
        assert marker
        self.saved_peer_query = marker + suffix
        assert self.receiver_input == {
            "kind": "peer", "member": 2, "generation": 1,
            "observation": OBSERVATION, "sequence": self.sender_sequence,
        }
        return "Receiver checked the original read. GOAL_COMPLETE"


@pytest.mark.parametrize("followup_mode", ["model", "literal", "off"])
def test_compacted_worker_recovers_native_peer_sender_and_read(tmp_path, monkeypatch, followup_mode):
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
    turn_ready = tmp_path / "recorded-turn-ready"
    script = CompactedPeerScript(followup_mode)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        env["TEST_COMPACTED_PEER_TURN_READY"] = str(turn_ready)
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
        terminal_wait = 45
        with Peer([sys.executable, "-c", PAUSE_BEFORE_SEND, *launch, "--record-turns", "--session", "owner"],
                  env, workspace, terminal_wait, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/swarm on --fork --peer-messages --guarded-stream --budget {budget} "
                       f"--route deepseek/{fixture.MODEL}\r").encode())
            peer.terminal(b"Local swarm on.")
            # The reply can render before the recorded turn finishes.
            for prompt, reply in [(OLD_PROMPT, "Q06_PEER_BASELINE"), (RECENT_PROMPT, RECENT_REPLY)]:
                peer.deadline = time.monotonic() + terminal_wait
                peer.send(prompt.encode() + b"\r")
                peer.terminal(reply.encode())
                deadline = time.monotonic() + 15
                while not turn_ready.exists() or turn_ready.read_text() != prompt:
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
            peer.deadline = time.monotonic() + terminal_wait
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

        def quit_after_settlement(peer, turn_id):
            # The streamed answer can render before the parent journal closes the turn.
            deadline = time.monotonic() + 15
            while not any(row["kind"] == "turn.closed" for row in journal.replay(str(workspace), "coding", turn_id)):
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        initial = cli("swarm", "status", batch)
        [queued] = initial["members"][0]["messages"]
        assert queued["state"] == "unconfirmed" and queued["source"] == {"kind": "peer", "member": 2, "generation": 1}
        assert script.receiver_input is None and len(script.summaries) == len(set(script.summaries)) == 2
        calls_at_cut = len(script.requests)
        cli("swarm", "revoke-peers", batch, "--generation", "1", "--parent", "owner")
        [turn] = cli("turn", "list", "--limit", "1")
        with Peer([*cli_prefix[:3], *launch, "--resume-turn", turn["id"]],
                  env, workspace, 35, tmp_path / "recovered.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {batch} --generation 1 --member 1\r".encode())
            peer.terminal(FINAL.encode())
            quit_after_settlement(peer, turn["id"])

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

        # The recovered request has now confirmed the read. Change the file
        # while the later continuation is still only a historical consumer.
        evidence.write_text("Evidence after the cut.\n")
        script.receiver_id = final["members"][0]["agent_id"]
        auto = "false" if followup_mode == "off" else json.dumps(followup_mode)
        path.write_text(path.read_text().replace('auto="model"', f"auto={auto}").replace(
            "keep_recent=2", "keep_recent=1",
        ))
        program = cli_prefix[2] if followup_mode == "off" else PAUSE_AFTER_ARCHIVED_PEER_CUT
        with Peer([sys.executable, "-c", program, *launch,
                   "--record-turns", "--session", "owner"],
                  env, workspace, 40, tmp_path / "archived-peer.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/swarm on --fork --guarded-stream --budget {budget} --route deepseek/{fixture.MODEL}\r").encode())
            peer.terminal(b"Local swarm on.")
            peer.send(FOLLOWUP.encode() + b"\r")
            peer.terminal(b"/allow 2")
            peer.send(b"/allow 2\r")
            if followup_mode == "off":
                assert peer.terminal(FOLLOWUP_FINAL.encode(), b"Connection error") == FOLLOWUP_FINAL.encode()
            else:
                deadline = time.monotonic() + 25
                while not (workspace / "archived-peer-handoff").exists():
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
            [continued_stream, original_stream] = journal.streams(str(workspace), "swarm")
            assert original_stream["id"] == batch
            continued_batch = continued_stream["id"]
            [started] = journal.streams(str(workspace), "coding", limit=1)
            if followup_mode == "off":
                quit_after_settlement(peer, started["id"])
            else:
                peer.kill()

        if followup_mode == "off":
            assert script.retained_followup and not script.failures and len(script.summaries) == 2
            requests_before_inspection = len(script.requests)
            # Include the continuation's own capture alongside the original recovery captures.
            both = [*paths, *sorted(traces.glob(f"swarm-{continued_batch}-1-*.jsonl"))]
            evidence_args = [flag for trace in both for flag in ("--capture", str(trace))]
            lineage = cli("swarm", "lineage", script.receiver_id, *evidence_args)
            original, continuation = lineage["positions"]
            assert original["batch_id"] == batch
            [start] = [event for event in continuation["worker_events"] if event["kind"] == "attempt.started"]
            [observed] = start["observed_in"]
            assert observed["input_basis"]["inbox_sequences"] == []
            [historical] = observed["input_basis"]["copied_inputs"]["entries"]
            assert historical["batch_id"] == batch and historical["member"] == 1
            assert historical["sequence"] == delivered["sequence"] and historical["source"] == queued["source"]
            [prepared] = observed["routes"]
            [match] = [row for row in prepared["prepared_inputs"]["history"] if "original_inbox_sequences" in row]
            assert match["status"] == "matched" and match["prefix_position"] == historical["prefix_position"]
            assert match["original_inbox_sequences"] == [delivered["sequence"]]
            assert OBSERVATION not in json.dumps(lineage)

            endpoint = tmp_path / "timeline.sock"
            with local_host(workspace, Path(env["HOME"]), endpoint, "--read-only",
                            command=(*cli_prefix, "host"), env=env) as listener:
                async def read_copied_input():
                    async with ready_socket(listener, endpoint, workspace, request_timeout=8) as client:
                        report = await client.read_swarm_timeline(continued_batch, member=1)
                        assert not report["captures"] and OBSERVATION not in json.dumps(report)
                        [opening] = [row for row in report["worker_events"] if row["kind"] == "turn.opened"]
                        assert opening["copied_inputs"]["entries"] == [historical]
                        assert await client.read_swarm_timeline_inbox(continued_batch, opening, historical) == OBSERVATION
                        with pytest.raises(HostError, match="Copied inbox receipt could not be verified"):
                            await client.read_swarm_timeline_inbox(
                                continued_batch, opening, {**historical, "prefix_position": historical["prefix_position"] + 1},
                            )
                        return len(report["batch_events"]) + report["worker_events"].index(opening), opening

                row, selected_opening = asyncio.run(read_copied_input())
                from tests.unit.test_avui_app import run_terminal_case

                viewer = tmp_path / "viewer"
                viewer.mkdir()
                run_terminal_case(
                    [*cli_prefix, "swarm", "attach", continued_batch, "--socket", str(endpoint)],
                    {**env, "HOME": str(viewer), "XDG_DATA_HOME": str(viewer)},
                    [
                        (b"/timeline [MEMBER]", b"\t/timeline 1\r"),
                        (b"Swarm timeline", b"\x1b[B" * row + b"\r"),
                        (b"R Open inbox", b"r"),
                        (b"Copied inbox receipt", b""),
                        (b"The earlier revision lacks a column.", b"\x11"),
                    ],
                    cwd=workspace, dimensions=(30, 120), line_input=False,
                )
                assert not (viewer / "wairu" / "journal").exists()

            with journal.transaction(write=True) as db:
                assert db.execute("UPDATE swarm_copied_input_positions SET prefix_digest=? WHERE message=?",
                                  ("0" * 64, delivered["sequence"])).rowcount == 1
            with pytest.raises(ValueError, match="Copied inbox receipt could not be verified"):
                read_timeline_inbox_text(journal, str(workspace), continued_batch, selected_opening, historical)
            reopened = cli("swarm", "lineage", script.receiver_id, *evidence_args)["positions"][-1]
            [start] = [event for event in reopened["worker_events"] if event["kind"] == "attempt.started"]
            [observed] = start["observed_in"]
            assert observed["input_basis"]["copied_inputs"] == {"entries": [], "unavailable": True, "truncated": False}
            [opening] = [event for event in reopened["worker_events"] if event["kind"] == "turn.opened"]
            assert opening["copied_inputs"] == {"entries": [], "unavailable": True, "truncated": False}
            [prepared] = observed["routes"]
            assert all("original_inbox_sequences" not in row for row in prepared["prepared_inputs"]["history"])
            assert len(script.requests) == requests_before_inspection
            return

        summary_calls = 3 if followup_mode == "model" else 2
        assert script.continued_handoff is None and len(script.summaries) == summary_calls
        [seal] = [
            row["body"] for stream in journal.streams(str(workspace), "coding-context")
            for row in journal.replay(str(workspace), "coding-context", stream["id"])
            if "The earlier revision lacks a column." in row["body"]["text"]
        ]
        if followup_mode == "model":
            assert seal["summary"]["outcome"] == "validated"
        else:
            assert "summary" not in seal
        attempts_at_cut = cli("budget", "show", budget, "--attempts")["attempts"]
        with Peer([*cli_prefix[:3], *launch, "--resume-turn", started["id"]],
                  env, workspace, 35, tmp_path / "archived-peer-recovered.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {continued_batch} --generation 1\r".encode())
            assert peer.terminal(FOLLOWUP_FINAL.encode(), b"Connection error") == FOLLOWUP_FINAL.encode()
            quit_after_settlement(peer, started["id"])

        assert script.continued_handoff == seal["text"] and not script.failures and len(script.summaries) == summary_calls
        [continued] = cli("swarm", "status", continued_batch)["members"]
        assert continued["agent_id"] == script.receiver_id and not continued.get("messages")
        assert continued["result"]["summary"] == "The earlier observation stays attributed to member 2."
        original_status = cli("swarm", "status", batch)
        assert original_status["members"][0].pop("continued_as") == continued["id"]
        assert original_status == final
        after = cli("budget", "show", budget, "--attempts")
        assert after["attempts"][:len(attempts_at_cut)] == attempts_at_cut
        assert len(after["attempts"]) == len(attempts_at_cut) + 1 and after["held"] == 0
        assert all(item["state"] == "settled" for item in after["attempts"])
        both = [*paths, *sorted(traces.glob(f"swarm-{continued_batch}-1-*.jsonl"))]
        lineage = cli("swarm", "lineage", script.receiver_id,
                      *(flag for trace in both for flag in ("--capture", str(trace))))
        original, continuation = lineage["positions"]
        assert continuation["continued_from"]["batch_id"] == original["batch_id"] == batch
        [start] = [row for row in continuation["worker_events"] if row["kind"] == "attempt.started"]
        [current] = start["observed_in"]
        assert start["generation"] == 2 and current["input_basis"]["inbox_sequences"] == []
        [route] = current["routes"]
        assert [row["status"] for row in route["prepared_inputs"]["history"]] == [
            *(["replaced"] * (current["input_basis"]["prefix"]["messages"] - 1)), "matched",
        ]
        original_observations = [
            capture for row in original["worker_events"] for capture in row.get("observed_in", ())
            if capture.get("input_basis", {}).get("inbox_delivery", {}).get("status") == "verified"
        ]
        assert any(
            capture["input_basis"]["inbox_delivery"]["entries"][0] == observed["input_basis"]["inbox_delivery"]["entries"][0]
            for capture in original_observations
        )
        [archived] = [row["archived_inputs"] for row in continuation["worker_events"] if "archived_inputs" in row]
        [input_receipt] = archived["entries"]
        assert not archived["unavailable"] and not archived["truncated"]
        assert input_receipt["batch_id"] == batch and input_receipt["member"] == 1
        assert {key: input_receipt[key] for key in observed["input_basis"]["inbox_delivery"]["entries"][0]} == (
            observed["input_basis"]["inbox_delivery"]["entries"][0]
        )
        assert OBSERVATION not in json.dumps(lineage)
