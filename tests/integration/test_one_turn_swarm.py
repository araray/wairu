"""Use the AVUI composer to grant a swarm for just one turn."""

import json
import sys
import time
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal

OBSERVE_COMPLETION = """
from pathlib import Path
import sys

from wairu.cli.main import main
from wairu.repl.session import REPLSession
from wairu.tui.avui_app import WairuAvui

ready = Path(sys.argv.pop(1))
process = WairuAvui._process
resume = REPLSession.resume_recorded_turn

async def observe_input(self, draft):
    await process(self, draft)
    ready.write_text(draft)

async def observe_resume(self):
    active = self.has_turn_to_resume
    await resume(self)
    if active:
        ready.write_text('resumed')

WairuAvui._process = observe_input
REPLSession.resume_recorded_turn = observe_resume
main()
"""


@pytest.mark.parametrize("profile", ["unrecorded", "buffered", "guarded"])
def test_one_turn_swarm_releases_its_grant_and_recovers_pending_approval(tmp_path, monkeypatch, profile):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import FINAL, ITEMS, PROMPT, Peer, SwarmScript

    plain = "Check the original conclusion once more."
    reuse = "Explain which configured routes are available to the reviewer."

    class TemporarySwarm(SwarmScript):
        def answer(self, body):
            last = body["messages"][-1]["content"]
            if last == plain:
                if "agent_swarm" in {tool["function"]["name"] for tool in body.get("tools") or ()}:
                    raise ValueError("A temporary swarm leaked into an ordinary turn")
                return "NORMAL_TURN_NO_SWARM"
            if last == reuse:
                [tool] = [tool["function"] for tool in body.get("tools") or () if tool["function"]["name"] == "agent_swarm"]
                if tool["parameters"]["properties"]["model"]["enum"] != [f"deepseek/{fixture.MODEL}"]:
                    raise ValueError("The existing swarm route grant was replaced")
                return "EXISTING_SWARM_REUSED"
            return super().answer(body)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    script = TemporarySwarm("wairu", 45, "fresh")
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        ready = tmp_path / "turn-ready"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def cli(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", "from wairu.cli.main import main; main()", *config, *args], env, workspace, 30,
            )
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def tty(label, *args):
            return Peer([sys.executable, "-c", OBSERVE_COMPLETION, str(ready), *config,
                         "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                         "--model", fixture.MODEL, *args], env, workspace, 70, tmp_path / f"{label}.log")

        def wait_for_turn(peer, expected):
            deadline = time.monotonic() + 15
            while not (ready.exists() and ready.read_text() == expected):
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)

        def check_settled(peer, just_finished):
            peer.terminal(FINAL.encode())
            wait_for_turn(peer, just_finished)
            assert len(script.requests) == 8
            peer.send(b"/swarm status\r")
            peer.terminal(b"Local swarm off.")
            peer.send(plain.encode() + b"\r")
            peer.terminal(b"NORMAL_TURN_NO_SWARM")
            wait_for_turn(peer, plain)
            assert len(script.requests) == 9
            grant = f"/swarm on --route deepseek/{fixture.MODEL}"
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            wait_for_turn(peer, grant)
            task = f"/swarm task {reuse}"
            peer.send(task.encode() + b"\r")
            peer.terminal(b"EXISTING_SWARM_REUSED")
            wait_for_turn(peer, task)
            peer.send((reuse + "\r").encode())
            peer.terminal(b"EXISTING_SWARM_REUSED", b"Agent error")
            wait_for_turn(peer, reuse)
            assert len(script.requests) == 11 and not script.failures

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "768")["budget_id"] if profile == "guarded" else None
        options = [] if profile == "unrecorded" else ["--record-turns"]
        if budget:
            options.extend(("--budget", budget))
        requested = f"/swarm {PROMPT}"
        with tty("original", "--session", "owner", *options) as peer:
            peer.terminal(b"Enter sends")
            peer.send(requested.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1 and cli("swarm", "list") == []
            if profile == "unrecorded":
                peer.send(b"/allow 1\r")
                check_settled(peer, requested)
            else:
                peer.kill()

        if profile != "unrecorded":
            [turn] = cli("turn", "list")
            [opening] = journal.events(str(workspace), "coding", turn["id"], limit=1)
            scope = opening["body"]["swarm_scope"]
            assert scope["budget_id"] == budget and scope["guarded_streams"] == bool(budget)
            with tty("reopened", "--resume-turn", turn["id"]) as peer:
                peer.terminal(b"/allow 1")
                assert len(script.requests) == 1
                peer.send(b"/allow 1\r")
                check_settled(peer, "resumed")

        [batch] = cli("swarm", "list")
        roster = cli("swarm", "status", batch["id"])
        assert roster["state"] == "completed" and roster.get("budget_id") == budget
        if budget:
            spending = cli("budget", "show", budget, "--attempts")
            assert spending["held"] == 0 and len(spending["attempts"]) == len(script.requests)
            assert all(attempt["state"] == "settled" for attempt in spending["attempts"])
