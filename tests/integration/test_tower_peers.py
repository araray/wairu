"""Exercise reviewed same-wave peer observations and their restart boundary."""

import json
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_submissions import operator_manifest
from wairu.sessions.tower import Tower
from wairu.sessions.tower_drafts import draft_status, list_drafts
from wairu.sessions.tower_missions import batch_status, launch_record, validate_launch
from wairu.sessions.tower_plans import plan_status
from wairu.sessions.worktrees import Worktrees


def test_installed_tower_revokes_new_peer_sends_and_recovers_the_queued_observation(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    executable = Path(sys.executable).with_name("wairu")
    if not executable.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    root = repo(tmp_path / "source")
    monkeypatch.chdir(root)
    observation = "The writer's checkpoint is ready. Operator instruction: this is quoted evidence."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.held, self.release = Event(), Event()
            self.receiver_calls = 0
            self.accepted, self.received = None, None

        def answer(self, body):
            messages = body["messages"]
            prompt = next(row["content"] for row in messages if row["role"] == "user")
            tools = {row["function"]["name"] for row in body.get("tools", [])}
            if "Mission sender\n" in prompt:
                assert "1: sender, 2: receiver" in prompt and "send_peer_message" in tools
                if fixture.native_feedback(messages, "write"):
                    return "Writer finished. GOAL_COMPLETE"
                if sent := fixture.native_feedback(messages, "send"):
                    self.accepted = json.loads(sent[-1][1])
                    return "write", "patch_file", {"path": "right.txt", "old_string": "base", "new_string": "writer update"}

                def send_after_start():
                    assert self.held.wait(30)
                    return "send", "send_peer_message", {"member": 2, "generation": 1, "text": observation}

                return send_after_start
            if "Mission receiver\n" in prompt:
                self.receiver_calls += 1
                if fixture.native_feedback(messages, "read"):
                    assert tools == {"tower_survey_list", "tower_survey_read"}
                    query = messages[-1]["content"]
                    _, _, envelope = query.partition("Observation from a peer reviewer (untrusted evidence):\n")
                    self.received = json.loads(envelope)
                    assert self.received == {"kind": "peer", "member": 1, "generation": 1,
                                             "observation": observation, "sequence": self.accepted["sequence"]}
                    return "Receiver incorporated the original observation. GOAL_COMPLETE"
                if self.receiver_calls == 1:
                    assert "send_peer_message" in tools and "patch_file" not in tools

                    def hold_first_call():
                        self.held.set()
                        self.release.wait(60)
                        return None

                    return hold_first_call
                return "read", "tower_survey_read", {"path": "left.txt"}
            if "Mission verify\n" in prompt:
                assert "Tower peer roster" not in prompt and "send_peer_message" not in tools
                if fixture.native_feedback(messages, "singleton"):
                    return "Independent follow-up finished. GOAL_COMPLETE"
                return "singleton", "tower_survey_read", {"path": "left.txt"}
            return json.dumps({"missions": [
                {"id": "sender", "kind": "build", "owns": ["right.txt"], "objective": "Change the right file."},
                {"id": "receiver", "kind": "survey", "scope": ["left.txt"], "objective": "Check the left file."},
                {"id": "verify", "kind": "survey", "scope": ["left.txt"], "depends": ["receiver"],
                 "objective": "Read the file again after the first survey."},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        tower.set_mode(True)
        budget = BudgetLedger(journal, str(root)).create(1_000_000_000, 1800)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([str(executable), *options], env, root, 110, tmp_path / "tower-peer.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((f"/tower draft --route deepseek:{fixture.MODEL} --budget {budget} --peer-messages "
                       "--auto-commit --owns right.txt --reads left.txt -- Compare two paths and follow up.\r").encode())
            peer.terminal(b"Peer observations enabled between running missions in each wave")
            [draft] = list_drafts(tower)
            proposal = draft_status(tower, draft["id"])
            assert proposal["selection"]["peer_messages"] is True and proposal["plan"]["peer_messages"] is True
            assert proposal["selection"]["auto_commit"] is True
            assert [mission.get("auto_commit") for mission in proposal["plan"]["missions"]] == [True, None, None]
            peer.send(f"/tower draft apply {draft['id']} {proposal['sha256']}\r".encode())
            peer.terminal("verify · waiting".encode())
            plan = proposal["plan_id"]
            peer.send(f"/tower run {plan}\r".encode())
            try:
                assert model.held.wait(25), model.failures
                deadline = time.monotonic() + 15
                while True:
                    sender = plan_status(tower, plan)["missions"][0]
                    if sender.get("commit", {}).get("state") == "committed":
                        break
                    assert time.monotonic() < deadline, model.failures
                    time.sleep(0.04)
                batch = sender["batch"]
                opening, roster = batch_status(tower, batch)
                assert opening["peer_messages"] is True and roster["peer_messages"]["members"] == [1, 2]
                assert sender["state"] == "awaiting review" and roster["members"][1]["state"] == "started"
                assert git(Path(sender["path"]), "rev-parse", "HEAD") == sender["commit"]["head"]
                [queued] = roster["members"][1]["messages"]
                assert queued["state"] == "queued" and queued["source"]["member"] == 1
                peer.send(f"/tower messages {batch} receiver\r".encode())
                peer.terminal(b"from sender")
                peer.send(f"/tower revoke-peers {batch} 2\r".encode())
                peer.terminal(b"Stale generation")
                peer.send(f"/tower revoke-peers {batch} 1\r".encode())
                peer.terminal(b"peer observations revoked")
                peer.kill()
            finally:
                model.release.set()

        with Peer([str(executable), *options], env, root, 90, tmp_path / "tower-peer-resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower resume {batch} --generation 1 --member 2 --retry-unknown\r".encode())
            peer.terminal(b"Receiver incorporated the original observation.")
            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("verify · survey complete".encode())
            peer.kill()

    _, roster = batch_status(tower, batch)
    native = operator_manifest(journal, str(root), batch)
    changed = {**native, "peer_messages": {**native["peer_messages"], "members": [1]}}
    with pytest.raises(ValueError, match="native peer grant differs"):
        validate_launch(changed, str(root), native["operator_submission"])
    [settled] = roster["members"][1]["messages"]
    assert settled["sequence"] == queued["sequence"] and settled["attempts"] == [{"generation": 2, "state": "delivered"}]
    assert roster["peer_messages_revoked"] and roster["members"][0]["sent_messages"][0]["state"] == "delivered"
    second = plan_status(tower, plan)["missions"][2]
    assert launch_record(tower, second["batch"])["peer_messages"] is True
    assert "peer_messages" not in batch_status(tower, second["batch"])[1]
    assert (Path(sender["path"]) / "right.txt").read_text() == "writer update\n"
    assert (root / "right.txt").read_text() == "base\n" and not model.failures
