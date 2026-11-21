"""Exercise the native AVUI parent and its batch journal across real process cuts."""

import json
import signal
import sys
from pathlib import Path
from threading import Event

import pytest

import wairu
from wairu.sessions.journal import SessionJournal

FAULT_HOST = """
import os
import signal

from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.swarm_receipts import SwarmReceipts

cut = os.environ.get('WAIRU_SWARM_TEST_CUT')
add = CodingReceipts.add
record = SwarmReceipts.record

async def coding(self, kind, key, **body):
    await add(self, kind, key, **body)
    if cut in ('slot', 'fork-slot') and kind == 'effect.started' and (body.get('proof') or {}).get('swarm'):
        os.killpg(os.getpid(), signal.SIGKILL)

async def swarm(self, command, kind, body, **options):
    await record(self, command, kind, body, **options)
    if (cut == 'open' and kind == 'batch.opened' and 'parent_effect' in body
        or cut == 'partial' and kind == 'member.result' and body['ordinal'] == 1
        or cut == 'sealed' and kind == 'batch.closed' and 'coding_result' in body):
        os.killpg(os.getpid(), signal.SIGKILL)

CodingReceipts.add = coding
SwarmReceipts.record = swarm
main()
"""


@pytest.mark.parametrize("cut", ["pending", "slot", "fork-slot", "open", "partial", "partial-inline", "sealed"])
def test_recorded_swarm_survives_parent_process_loss(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import ITEMS, PROMPT, Peer, SwarmScript, finding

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
    release = Event()
    first = next(iter(ITEMS))

    class InterruptedSwarm(SwarmScript):
        def answer_parent(self, messages, tools):
            answer = super().answer_parent(messages, tools)
            if cut == "fork-slot" and isinstance(answer, tuple) and answer[0] == "q06_delegate":
                answer[2]["fork"] = True
            return answer

        def answer_worker(self, path, messages, tools):
            if cut.startswith("partial") and path != first and self.workers[path] == ["read_proposed"] and not release.is_set():
                def lost_reply():
                    # Hold sibling replies past the crash and drop their connections.
                    release.wait(timeout)
                    return None

                return lost_reply
            return super().answer_worker(path, messages, tools)

    script = InterruptedSwarm("wairu", timeout, "fresh")
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        run = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
               "--provider", "deepseek", "--model", fixture.MODEL]

        def tty(label, *args, fault=False):
            options = {**env, "WAIRU_SWARM_TEST_CUT": cut.removesuffix("-inline")} if fault else env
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

        with tty("original", "--record-turns", "--session", "owner", fault=True) as peer:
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
                assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        [turn_row] = cli("turn", "list")
        turn = turn_row["id"]
        [call] = cli("turn", "show", turn)["calls"]
        batch = call.get("swarm_batch")
        assert [row["id"] for row in cli("swarm", "list")] == ([] if cut in {"slot", "fork-slot", "pending"} else [batch])
        requests_at_death = len(script.requests)
        if cut.startswith("partial"):
            assert 5 <= requests_at_death <= 7
            prior = cli("swarm", "status", batch)["members"]
            assert [item["state"] for item in prior] == ["completed", "started", "started"]
            with script.lock:
                for path in ITEMS.keys() - {first}:
                    script.workers[path].clear()
                release.set()
        else:
            assert requests_at_death == (7 if cut == "sealed" else 1)

        if cut == "partial-inline":
            with tty("operator-inline", "--resume-turn", turn) as peer:
                peer.terminal(b"swarm_pending")
                peer.send(b"/swarm recover 00000000000000000000000000000000 --generation 1\r")
                peer.terminal(b"Choose the batch and generation")
                peer.send(f"/swarm recover {batch} --generation 2 --retry-unknown\r".encode())
                peer.terminal(b"Stale generation 2")
                peer.send(f"/swarm recover {batch} --generation 1 --member 2 --member 3\r".encode())
                peer.terminal(b"Ineligible swarm members")
                assert len(script.requests) == requests_at_death
                assert cli("swarm", "status", batch)["generation"] == 1
                peer.send(f"/swarm recover {batch} --generation 1 --member 2 --member 3 --retry-unknown\r".encode())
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
                peer.terminal(b"beta-87dc12")
            assert len(script.requests) == (requests_at_death + 4 if cut == "partial" else 7)
        if cut != "partial-inline":
            reopen(approve=cut == "pending")

        [only_batch] = cli("swarm", "list")
        if batch:
            assert only_batch["id"] == batch
        batch = only_batch["id"]
        status = cli("turn", "show", turn)
        assert status["closed"] and status["calls"][0]["swarm_batch"] == batch
        roster = cli("swarm", "status", batch)
        assert roster["generation"] == (2 if cut == "open" or cut.startswith("partial") else 1)
        assert [member["result"]["summary"] for member in roster["members"]] == [
            finding(path, token) for path, token in ITEMS.items()
        ]
        expected = requests_at_death + 5 if cut.startswith("partial") else 8
        assert len(script.requests) == expected and not script.failures
        feedback = fixture.native_feedback(script.requests[-1]["body"]["messages"], "q06_delegate")
        assert len(feedback) == 2
        payload = json.loads(feedback[1][1])
        assert payload["batch_id"] == batch and [m["item"] for m in payload["members"]] == list(ITEMS)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [seal] = [event["body"]["coding_result"] for event in journal.replay(str(workspace), "swarm", batch)
                  if event["kind"] == "batch.closed" and "coding_result" in event["body"]]
        assert feedback[1][1] == json.dumps(seal, indent=2)
        reopen()
        assert len(script.requests) == expected
    assert fixture.snapshot(workspace) == before
