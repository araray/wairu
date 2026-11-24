"""Qualify Tower message admission and delivery in the installed AVUI client."""

import json
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_broadcast import read_broadcast
from wairu.sessions.swarm_submissions import operator_parent
from wairu.sessions.tower import Tower
from wairu.sessions.tower_missions import batch_status, preview_launch
from wairu.sessions.worktrees import Worktrees


def test_installed_tower_steers_a_live_mission_and_reports_each_broadcast_delivery(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    root = repo(tmp_path / "source")
    monkeypatch.chdir(root)
    manifest = root / "missions.json"
    instruction = 'Include the literal "unfinished quote -- then explain it.'
    broadcast = "Add the committed line to the report."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.held, self.release = Event(), Event()

        def answer(self, body):
            messages = body["messages"]
            users = "\n".join(row["content"] for row in messages if row["role"] == "user")
            marker = "Operator instruction:\n"
            received = [json.loads(row["content"].split(marker, 1)[1])["text"]
                        for row in messages if row["role"] == "user" and marker in row["content"]]
            if "Mission inspect\n" in users:
                if fixture.native_feedback(messages, "read-again"):
                    if received != [instruction, broadcast]:
                        raise ValueError("The direct and broadcast instructions must appear once each, in order")
                    return "The inspected mission received both instructions. GOAL_COMPLETE"
                if fixture.native_feedback(messages, "read-held"):
                    if received != [instruction]:
                        raise ValueError("The first instruction must preserve the operator's literal text")
                    return "read-again", "tower_survey_read", {"path": "right.txt"}

                def release_read():
                    self.held.set()
                    if not self.release.wait(60):
                        raise ValueError("Fixture did not release the held request")
                    return "read-held", "tower_survey_read", {"path": "right.txt"}

                return release_read
            if received:
                raise ValueError("An instruction reached the wrong mission")
            if fixture.native_feedback(messages, "read-sibling"):
                return "Sibling finished. GOAL_COMPLETE"
            return "read-sibling", "tower_survey_read", {"path": "left.txt"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        tower.set_mode(True)
        budget = BudgetLedger(journal, str(root)).create(1_000_000_000, 1800)
        route = f"deepseek:{fixture.MODEL}"
        manifest.write_text(json.dumps({"budget": budget, "missions": [
            {"id": name, "kind": "survey", "scope": [path], "route": route, "objective": f"Read {path}."}
            for name, path in (("inspect", "right.txt"), ("sibling", "left.txt"))
        ]}))
        submission = preview_launch(tower, manifest)
        batch = submission.batch
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider",
                   "deepseek", "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer(command, env, root, 110, tmp_path / "tower-messages.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower launch missions.json --apply {submission.sha256}\r".encode())
            try:
                assert model.held.wait(25), model.failures
                deadline = time.monotonic() + 15
                while batch_status(tower, batch)[1]["members"][1]["state"] != "completed":
                    assert time.monotonic() < deadline, model.failures
                    time.sleep(0.04)

                peer.send(f"/tower send {batch} unknown 1 -- Unknown address\r".encode())
                peer.terminal(b"Choose a mission from this batch")
                peer.send(f"/tower send {batch} inspect 2 -- Stale address\r".encode())
                peer.terminal(b"This swarm is on generation 1")
                peer.send(f"/tower send {batch} sibling 1 -- Finished address\r".encode())
                peer.terminal(b"Worker has closed its inbox")
                direct = f"/tower send {batch} inspect 1 --id clarify -- {instruction}\r".encode()
                peer.send(direct)
                peer.terminal(b"accepted for inspect")
                peer.send(f"/tower messages {batch} inspect --id clarify\r".encode())
                peer.terminal("inspect · clarify · queued".encode())
                peer.send(direct)
                peer.terminal(b"accepted for inspect")
                peer.send(f"/tower send {batch} inspect 1 --id clarify -- Different content\r".encode())
                peer.terminal(b"Message ID already used for a different submission")

                peer.send(f"/tower broadcast {batch} 1 --id guidance -- {broadcast}\r".encode())
                peer.terminal("Broadcast guidance · 1 queued, 1 skipped".encode())
                peer.send(f"/tower messages {batch} --broadcast guidance\r".encode())
                peer.terminal("sibling · skipped".encode())
            finally:
                model.release.set()

            delivered = b"The inspected mission received both instructions."
            assert peer.terminal(delivered, b"budget_unconfirmed:") == delivered, model.failures
            peer.send(f"/tower messages {batch} inspect --id clarify\r".encode())
            peer.terminal("inspect · clarify · delivered".encode())
            peer.send(f"/tower messages {batch} --broadcast guidance\r".encode())
            peer.terminal("Broadcast guidance · 1 delivered, 1 skipped".encode())
            peer.kill()

    _, roster = batch_status(tower, batch)
    messages = roster["members"][0]["messages"]
    receipt = read_broadcast(journal, str(root), operator_parent(str(root)), batch, "guidance")
    assert [row["state"] for row in messages] == ["delivered", "delivered"]
    assert messages[0]["message_id"] == "clarify"
    assert messages[1]["sequence"] == receipt["recipients"][0]["sequence"]
    assert "messages" not in roster["members"][1] and not model.failures
