"""Qualify automatic Tower commits and offline recovery through AVUI."""

import json
import sys
import time
from pathlib import Path
from threading import Lock

import pytest

import wairu
from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_control import set_dispatch_hold
from wairu.sessions.tower import Tower
from wairu.sessions.tower_dashboard import batch_detail, batch_page
from wairu.sessions.tower_landing import preview_artifact
from wairu.sessions.tower_missions import batch_status, preview_launch
from wairu.sessions.tower_plans import plan_status, preview_plan
from wairu.sessions.worktrees import Worktrees


@pytest.mark.parametrize(("entrypoint", "boundary"), [
    ("launch", "indexed"), ("plan", "indexed"), ("launch", "retained"), ("plan", "retained"),
    ("launch", "queued-sibling"),
])
def test_installed_tower_recovers_opted_in_commit_without_replaying_the_worker(tmp_path, monkeypatch, entrypoint, boundary):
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
    checkout = tmp_path / "deliverable"
    manifest = root / "missions.json"
    reason = "Include the baseline and the final reading."
    retained = boundary != "indexed"
    mixed = boundary == "queued-sibling"
    other_objective = "Prepare the side reading."

    class Model:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = Lock()

        def answer(self, body):
            messages = body["messages"]
            request = "\n".join(message["content"] for message in messages if message["role"] == "user")
            if other_objective in request:
                if fixture.native_feedback(messages, "side"):
                    return "Side reading ready. GOAL_COMPLETE"
                return "side", "patch_file", {"path": "right.txt", "old_string": "base", "new_string": "side reading"}
            if reason in request:
                assert fixture.native_feedback(messages, "draft")
                if fixture.native_feedback(messages, "revise"):
                    return "Revised deliverable ready. GOAL_COMPLETE"
                return "revise", "patch_file", {"path": "left.txt", "old_string": "first reading",
                                               "new_string": "first and final readings"}
            if fixture.native_feedback(messages, "draft"):
                return "Deliverable ready. GOAL_COMPLETE"
            return "draft", "patch_file", {"path": "left.txt", "old_string": "base", "new_string": "first reading"}

    cut = tmp_path / "interrupt.py"
    cut.write_text("""
import os
import runpy
import sys
from wairu.sessions import worktree_commits
from wairu.sessions.swarm_receipts import SwarmReceipts

original = worktree_commits._git
record = SwarmReceipts.record
def interrupt_after_index(cwd, *args, **options):
    outcome = original(cwd, *args, **options)
    if 'read-tree' in args:
        os._exit(73)
    return outcome

async def interrupt_before_result(self, command, kind, body, **options):
    if kind == 'member.result' and body['result']['ok']:
        os._exit(73)
    return await record(self, command, kind, body, **options)

if sys.argv[1] == 'retained':
    SwarmReceipts.record = interrupt_before_result
else:
    worktree_commits._git = interrupt_after_index
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
""")
    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        config = tmp_path / "wairu.toml"
        if mixed:
            with config.open("a") as profile:
                profile.write("\n[wairu.subagents]\nmax_parallel=1\n")
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"),
                   PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        base = tower.set_mode(True)["head"]
        budget = BudgetLedger(journal, str(root)).create(1_000_000_000, 1800)
        mission = {"id": "deliver", "kind": "artifact", "route": f"deepseek:{fixture.MODEL}",
                   "objective": "Write the readings.", "deliverables": ["left.txt"], "auto_commit": True}
        if entrypoint == "launch":
            mission["assignment"] = tower.assign(checkout, ["left.txt"])["assignment"]
        else:
            mission.update(path=str(checkout), owns=["left.txt"])
        missions = [mission]
        if mixed:
            side = tmp_path / "side"
            missions.append({**mission, "id": "side", "assignment": tower.assign(side, ["right.txt"])["assignment"],
                             "objective": other_objective, "deliverables": ["right.txt"]})
        manifest.write_text(json.dumps({"budget": budget, "missions": missions}))
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([sys.executable, str(cut), "retained" if retained else "indexed", *command],
                  env, root, 85, tmp_path / "start.log") as initial:
            initial.terminal(b"Enter sends")
            initial.send(f"/tower {entrypoint} missions.json\r".encode())
            initial.terminal(b"Automatically commit the settled worker files")
            if entrypoint == "launch":
                submission = preview_launch(tower, manifest)
                batch, assignment = submission.batch, mission["assignment"]
                start = f"/tower launch missions.json --apply {submission.sha256}"
                initial.send(f"{start}\r".encode())
            else:
                identifier, _, digest = preview_plan(tower, manifest)
                initial.send(f"/tower plan missions.json --apply {digest}\r".encode())
                initial.terminal("deliver · ready".encode())
                start = f"/tower run {identifier}"
                initial.send(f"{start}\r".encode())
            assert initial.process.wait(timeout=40) == 73, model.failures
        if entrypoint == "plan":
            settled, = plan_status(tower, identifier)["missions"]
            batch, assignment = settled["batch"], settled["assignment"]
        _, roster = batch_status(tower, batch)
        worker = roster["members"][0]
        if retained:
            assert worker["retained_completion"] and "result" not in worker and "auto_commit" not in worker
            with journal.transaction() as db:
                [recorded] = db.execute("SELECT payload FROM swarm_completed_members WHERE batch=?", (batch,))
                saved_result = json.loads(recorded["payload"])["result"]
            original_config = config.read_text()
            config.write_text(original_config.replace(f'api_key="{fixture.KEY}"\n', ""))
            [activity] = batch_page(tower)["batches"]
            assert "result saved, awaiting publication" in batch_detail(activity)
        else:
            assert worker["auto_commit"] == {"state": "pending"}
        assert git(checkout, "rev-parse", "HEAD") == base
        assert git(checkout, "diff", "--cached", "--name-only") == ("" if retained else "left.txt")
        lock = Path(git(root, "rev-parse", "--path-format=absolute", "--git-path",
                        f"refs/heads/wairu/assignments/{assignment}.lock"))
        deadline = time.monotonic() + 5
        while lock.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not lock.exists()
        calls = len(model.requests)
        assert calls == 2
        resume = f"/tower resume {batch} --generation 1 --member 1" if entrypoint == "launch" else start
        first_attempt, retry = (resume, start) if retained else (start, resume)

        with Peer(command, env, root, 90, tmp_path / "recover.log") as peer:
            peer.terminal(b"Enter sends")
            if mixed:
                assert roster["members"][1]["state"] == "queued"
                set_dispatch_hold(journal, str(root), batch, 1, pause=True)
                peer.send(f"{resume}\r".encode())
                peer.terminal(b"Dispatch is paused")
                assert batch_status(tower, batch)[1]["members"][0]["retained_completion"]
                assert git(checkout, "rev-parse", "HEAD") == base and len(model.requests) == calls
                set_dispatch_hold(journal, str(root), batch, 1, pause=False)
            other = checkout / "right.txt"
            other.write_text("local checkout change\n")
            peer.send(f"{first_attempt}\r".encode())
            peer.terminal(b"commit blocked")
            blocked = batch_status(tower, batch)[1]["members"][0]["auto_commit"]
            assert blocked["state"] == "blocked" and "files" in blocked["reason"]
            assert other.read_text() == "local checkout change\n" and len(model.requests) == calls
            other.write_text("base\n")
            peer.send(f"{retry}\r".encode())
            peer.terminal(b"commit published")
            first = git(checkout, "rev-parse", "HEAD")
            assert first != base and git(checkout, "status", "--porcelain") == ""
            final = batch_status(tower, batch)[1]
            assert final["state"] == ("open" if mixed else "completed") and final["generation"] == 1
            if retained:
                assert final["members"][0]["result"] == saved_result
                config.write_text(original_config)
            assert len(model.requests) == calls
            assert git(root, "rev-parse", "HEAD") == base

            if mixed:
                assert final["members"][1]["state"] == "queued" and git(side, "rev-parse", "HEAD") == base
                peer.send(f"/tower resume {batch} --generation 1 --member 2\r".encode())
                peer.terminal("completed · generation 2".encode())
                recovered = batch_status(tower, batch)[1]
                assert recovered["members"][0]["result"] == saved_result
                assert recovered["members"][1]["auto_commit"]["state"] == "committed"
                assert (side / "right.txt").read_text() == "side reading\n" and len(model.requests) == calls + 2
            elif entrypoint == "launch":
                _, rejected = preview_artifact(tower, assignment)
                command = f"/tower artifact {batch} 1"
                peer.send(f'{command} --changes-requested {rejected} --reason "{reason}"\r'.encode())
                peer.terminal(b"Changes requested for")
                peer.send(f"{command} --revise {rejected}\r".encode())
                peer.terminal(b"revision of batch")
                peer.terminal(b"commit published")
                assert git(checkout, "rev-parse", "HEAD^") == first
                assert (checkout / "left.txt").read_text() == "first and final readings\n"
            candidate, digest = preview_artifact(tower, assignment)
            assert candidate["head"] == git(checkout, "rev-parse", "HEAD")
            assert candidate["head"] != base and git(root, "rev-parse", "HEAD") == base
            peer.send(f"/tower artifact {batch} 1 --accept {digest}\r".encode())
            peer.terminal(b"Accepted and integrated")
            assert git(root, "rev-parse", "HEAD") == candidate["head"]
            peer.kill()
    assert not model.failures
