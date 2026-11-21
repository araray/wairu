"""Exercise the native AVUI parent and its batch journal across real process cuts."""

import json
import signal
import sys
import time
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal

FAULT_HOST = """
import asyncio
import os
import signal
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.swarm_receipts import SwarmReceipts

cut = os.environ.get('WAIRU_SWARM_TEST_CUT')
add = CodingReceipts.add
record = SwarmReceipts.record

async def coding(self, kind, key, **body):
    if (cut == 'partial-saved' and kind == 'attempt.settled' and self.category == 'swarm-turn'
        and self.worker.member != 1 and body['step'] == 1):
        (Path(os.environ['WAIRU_SWARM_TEST_MARKERS']) / f'worker-saved-{self.worker.member}').touch()
        await asyncio.Event().wait()
    await add(self, kind, key, **body)
    if (cut in ('slot', 'fork-slot') and kind == 'effect.started' and (body.get('proof') or {}).get('swarm')
        or cut == 'retry-authorized' and kind == 'attempt.owner_retry' and self.category == 'swarm-turn'):
        os.killpg(os.getpid(), signal.SIGKILL)

async def swarm(self, command, kind, body, **options):
    await record(self, command, kind, body, **options)
    if (cut == 'open' and kind == 'batch.opened' and 'parent_effect' in body
        or cut == 'sealed' and kind == 'batch.closed' and 'coding_result' in body):
        os.killpg(os.getpid(), signal.SIGKILL)

CodingReceipts.add = coding
SwarmReceipts.record = swarm
main()
"""


@pytest.mark.parametrize("cut", [
    "pending", "slot", "fork-slot", "open", "partial", "partial-inline", "partial-changed", "partial-authorized",
    "partial-saved", "sealed",
])
def test_recorded_swarm_survives_parent_process_loss(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import ITEMS, PROMPT, Peer, SwarmScript, finding
    from replacement_swarm_recovery import PENDING, InterruptedSwarm

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    before = fixture.snapshot(workspace)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + FAULT_HOST)
    host.chmod(0o700)
    timeout = 30
    partial = cut.startswith("partial")
    saved_replies = cut == "partial-saved"

    class ParentSwarm(SwarmScript):
        def answer_parent(self, messages, tools):
            answer = super().answer_parent(messages, tools)
            if cut == "fork-slot" and isinstance(answer, tuple) and answer[0] == "q06_delegate":
                answer[2]["fork"] = True
            return answer

    script = InterruptedSwarm("wairu", timeout) if partial and not saved_replies else ParentSwarm("wairu", timeout, "fresh")
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        run = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
               "--provider", "deepseek", "--model", fixture.MODEL]

        def tty(label, *args, fault=None):
            options = {**env, "WAIRU_SWARM_TEST_CUT": fault, "WAIRU_SWARM_TEST_MARKERS": str(tmp_path)} if fault else env
            return Peer([str(host), *run, *args], options, workspace, timeout, tmp_path / f"{label}.log")

        def cli(*args):
            status, expired, output, error = fixture.invoke(host, [*config, *args], env, workspace, timeout)
            assert status == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def reopen(*, approve=False):
            with tty("reopened", "--resume-turn", turn) as peer:
                if approve:
                    peer.terminal(b"/allow 1")
                    assert len(script.requests) == 1
                    peer.send(b"/allow 1\r")
                peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                peer.send(b"/swarm status\r")
                peer.terminal(b"Local swarm off.")

        with tty("original", "--record-turns", "--session", "owner", fault=cut) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/swarm on --fork\r" if cut == "fork-slot" else b"/swarm on\r")
            peer.terminal(b"Local swarm on.")
            peer.send(PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1
            if cut == "pending":
                peer.kill()
            else:
                peer.send(b"/allow 1\r")
                if partial:
                    deadline = time.monotonic() + timeout
                    if saved_replies:
                        while not all((tmp_path / f"worker-saved-{member}").exists() for member in (2, 3)):
                            assert time.monotonic() < deadline
                            time.sleep(0.05)
                    else:
                        assert script.ready.wait(timeout)
                    while True:
                        [entry] = cli("swarm", "list")
                        prior = cli("swarm", "status", entry["id"])["members"]
                        if [item["state"] for item in prior] == ["completed", "started", "started"]:
                            break
                        assert time.monotonic() < deadline
                    peer.kill()
                else:
                    assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        [turn_row] = cli("turn", "list")
        turn = turn_row["id"]
        [call] = cli("turn", "show", turn)["calls"]
        batch = call.get("swarm_batch")
        assert [row["id"] for row in cli("swarm", "list")] == ([] if cut in {"slot", "fork-slot", "pending"} else [batch])
        requests_at_death = len(script.requests)
        if partial:
            assert requests_at_death == 7
            if not saved_replies:
                script.retry("owner", {item["item"]: item["agent_id"] for item in prior})
        else:
            assert requests_at_death == (7 if cut == "sealed" else 1)

        inline = partial and cut != "partial"
        retry_generation = 1
        if cut == "partial-authorized":
            with tty("authorize-only", "--resume-turn", turn, fault="retry-authorized") as peer:
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {batch} --generation 1 --member 2 --retry-unknown\r".encode())
                assert peer.process.wait(timeout=timeout) == -signal.SIGKILL
            assert len(script.requests) == requests_at_death
            assert cli("swarm", "status", batch)["generation"] == 2
            retry_generation = 2
        if inline:
            if cut == "partial-changed":
                changed = workspace / PENDING[-1]
                changed.write_text(changed.read_text() + "# Changed while the host was down.\n")
                before = fixture.snapshot(workspace)
            with tty("operator-inline", "--resume-turn", turn) as peer:
                peer.terminal(b"swarm_pending")
                peer.send(b"/swarm recover 00000000000000000000000000000000 --generation 1\r")
                peer.terminal(b"Choose the batch and generation")
                stale = retry_generation + 1
                peer.send(f"/swarm recover {batch} --generation {stale} --retry-unknown\r".encode())
                peer.terminal(f"Stale generation {stale}".encode())
                peer.send(f"/swarm recover {batch} --generation {retry_generation} --member 2 --member 3\r".encode())
                peer.terminal(b"Ineligible swarm members")
                assert len(script.requests) == requests_at_death
                assert cli("swarm", "status", batch)["generation"] == retry_generation
                peer.send(f"/swarm recover {batch} --generation {retry_generation} --member 2 --member 3 --retry-unknown\r".encode())
                if cut == "partial-changed":
                    peer.terminal(b"Member 3: worker_source_changed")
                    refused = cli("swarm", "status", batch)
                    assert refused["generation"] == 2
                    assert refused["members"][2]["result"]["recovery_state"] == "worker_source_changed"
                    assert len(script.requests) == requests_at_death + 1
                    assert not cli("turn", "show", turn)["closed"]
                    peer.send(f"/swarm recover {batch} --generation 2 --member 3 --restart --retry-unknown\r".encode())
                peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                peer.send(b"/swarm status\r")
                peer.terminal(b"Local swarm off.")
        elif cut in {"open", "partial"}:
            with tty("suspended", "--resume-turn", turn) as peer:
                peer.terminal(b"swarm_pending")
            assert len(script.requests) == requests_at_death
            assert cli("swarm", "status", batch)["state"] == "open"
            with tty("operator", "--session", "owner") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/swarm on\r")
                peer.terminal(b"Local swarm on.")
                authority = " --retry-unknown" if cut == "partial" else ""
                peer.send(f"/swarm resume {batch} --generation 1{authority}\r".encode())
                peer.terminal(ITEMS[PENDING[-1]].encode())
            assert len(script.requests) == (requests_at_death + 2 if cut == "partial" else 7)
        if not inline:
            reopen(approve=cut == "pending")

        [only_batch] = cli("swarm", "list")
        if batch:
            assert only_batch["id"] == batch
        batch = only_batch["id"]
        status = cli("turn", "show", turn)
        assert status["closed"] and status["calls"][0]["swarm_batch"] == batch
        roster = cli("swarm", "status", batch)
        expected_generation = 3 if cut in {"partial-authorized", "partial-changed"} else 2 if cut == "open" or partial else 1
        assert roster["generation"] == expected_generation
        assert [member["result"]["summary"] for member in roster["members"]] == [
            finding(path, token) for path, token in ITEMS.items()
        ]
        resumed_requests = {"partial-saved": 1, "partial-changed": 4}.get(cut, 3)
        expected = requests_at_death + resumed_requests if partial else 8
        assert len(script.requests) == expected and not script.failures
        if partial:
            assert roster["members"][0] == prior[0]
            assert [item["agent_id"] for item in roster["members"]] == [item["agent_id"] for item in prior]
            if not saved_replies:
                retained = PENDING[:-1] if cut == "partial-changed" else PENDING
                assert all(script.retries[path] == {"read": "retained", "exact": True, "finished": True} for path in retained)
                if cut == "partial-changed":
                    assert script.retries[PENDING[-1]] == {"read": "repeated", "finished": True}
                    assert roster["members"][2]["stream_origin"] == 3
        feedback = fixture.native_feedback(script.requests[-1]["body"]["messages"], "q06_delegate")
        assert len(feedback) == 2
        payload = json.loads(feedback[1][1])
        assert payload["batch_id"] == batch and [m["item"] for m in payload["members"]] == list(ITEMS)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if saved_replies:
            from llmcore import LLMCore

            from wairu.sessions.swarm_reads import read_counts

            counts = read_counts(journal, str(workspace), batch)
            assert set(counts) == {(member, 1) for member in (1, 2, 3)}
            assert counts[1, 1] == {"confirmed": 1, "unconfirmed": 0}
            supported = getattr(LLMCore, "supports_saved_buffered_tool_results", False) is True
            for member in (2, 3):
                assert counts[member, 1] == {"confirmed": int(supported), "unconfirmed": int(not supported)}
        if cut in {"partial-authorized", "partial-saved"}:
            kind = "attempt.owner_retry" if cut == "partial-authorized" else "attempt.reconciled"
            for worker in journal.streams(str(workspace), "swarm-turn"):
                events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
                member = events[0]["body"]["worker"]["member"]
                assert sum(event["kind"] == kind for event in events) == (member != 1)
        [seal] = [event["body"]["coding_result"] for event in journal.replay(str(workspace), "swarm", batch)
                  if event["kind"] == "batch.closed" and "coding_result" in event["body"]]
        assert feedback[1][1] == json.dumps(seal, indent=2)
        reopen()
        assert len(script.requests) == expected
    assert fixture.snapshot(workspace) == before
