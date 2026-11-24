"""Qualify rework from a rejected artifact through resume and fresh acceptance."""

import json
import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_landing import preview_artifact
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.tower_plans import plan_status, preview_plan
from wairu.sessions.tower_timeline import inspect_tower_timeline
from wairu.sessions.worktrees import Worktrees


def test_installed_artifact_worker_continues_from_exact_rejected_delivery(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    origin = repo(tmp_path / "source")
    monkeypatch.chdir(origin)
    checkout = tmp_path / "deliverable"
    document = origin / "artifact-plan.json"
    reason = "Include the baseline comparison in the release report."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.admitted, self.release = Event(), Event()
            self.revisions = 0

        def answer(self, body):
            messages = body["messages"]
            queries = "\n".join(row["content"] for row in messages if row["role"] == "user")
            if "Mission baseline\n" in queries:
                if fixture.native_feedback(messages, "baseline-read"):
                    return "Baseline comparison recorded. GOAL_COMPLETE"
                return "baseline-read", "tower_survey_read", {"path": "right.txt"}
            if reason in queries:
                if not fixture.native_feedback(messages, "draft"):
                    raise ValueError("The artifact writer's previous native result is missing")
                tools = {tool["function"]["name"] for tool in body["tools"]}
                if not {"patch_file", "tower_survey_reports"} <= tools or "shell" in tools:
                    raise ValueError("The artifact revision lost its original file or evidence scope")
                if fixture.native_feedback(messages, "revise"):
                    return "Revised release report is ready. GOAL_COMPLETE"
                if not (report := fixture.native_feedback(messages, "revision-baseline")):
                    self.revisions += 1
                    if self.revisions == 1:
                        def hold():
                            self.admitted.set()
                            self.release.wait(60)
                            return None
                        return hold
                    return "revision-baseline", "tower_survey_reports", {"mission": "baseline"}
                if report[-1][0] != "reply" or "Baseline comparison recorded" not in report[-1][1]:
                    raise ValueError("The revision could not reopen its original survey report")
                return "revise", "patch_file", {"path": "left.txt", "old_string": "release draft",
                                               "new_string": "release and baseline comparison"}
            if fixture.native_feedback(messages, "draft"):
                return "Draft release report is ready. GOAL_COMPLETE"
            return "draft", "patch_file", {"path": "left.txt", "old_string": "base", "new_string": "release draft"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        base = tower.set_mode(True)["head"]
        budget = BudgetLedger(journal, str(origin)).create(1_000_000_000, 1800)
        route = f"deepseek:{fixture.MODEL}"
        document.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "baseline", "kind": "survey", "scope": ["right.txt"], "route": route,
             "objective": "Record the baseline comparison."},
            {"id": "deliver", "kind": "artifact", "path": str(checkout), "owns": ["left.txt"], "deliverables": ["left.txt"],
             "route": route, "depends": ["baseline"], "objective": "Write a release report."},
            {"id": "check", "kind": "survey", "scope": ["left.txt"], "route": route, "depends": ["deliver"],
             "objective": "Inspect the accepted report."},
        ]}))
        plan, _, plan_digest = preview_plan(tower, document)
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer(command, env, origin, 105, tmp_path / "revise.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower plan artifact-plan.json --apply {plan_digest}\r".encode())
            peer.terminal("baseline · ready".encode())
            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("deliver · ready".encode())
            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("deliver · awaiting acceptance".encode())
            baseline, first, _ = plan_status(tower, plan)["missions"]
            assert baseline["state"] == "survey complete"
            root_batch, assignment = first["batch"], first["assignment"]
            git(checkout, "add", "left.txt")
            git(checkout, "commit", "-qm", "initial report")
            before = git(checkout, "rev-parse", "HEAD")
            _, rejected = preview_artifact(tower, assignment)
            control = f"/tower artifact {root_batch} 1"
            revise = f"{control} --revise {rejected}\r".encode()
            peer.send(revise)
            peer.terminal(b"Request changes on the exact current artifact preview")
            peer.send(f'{control} --changes-requested {rejected} --reason "{reason}"\r'.encode())
            peer.terminal(b"Changes requested for")
            peer.send(revise)
            try:
                assert model.admitted.wait(25), model.failures
                _, active, dependent = plan_status(tower, plan)["missions"]
                successor = active["batch"]
                assert active["state"] == "started" and active["revised_from"] == root_batch and successor != root_batch
                assert dependent["state"] == "waiting" and git(origin, "rev-parse", "HEAD") == base
                peer.kill()
            finally:
                model.release.set()

        with Peer(command, env, origin, 85, tmp_path / "resume-revision.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower resume {successor} --generation 1 --retry-unknown\r".encode())
            peer.terminal(b"Revised release report is ready")
            _, active, dependent = plan_status(tower, plan)["missions"]
            assert active["state"] == "revision awaiting commit" and dependent["state"] == "waiting"
            git(checkout, "add", "left.txt")
            git(checkout, "commit", "-qm", "include baseline comparison")
            after = git(checkout, "rev-parse", "HEAD")
            current, digest = preview_artifact(tower, assignment)
            assert current["head"] == after and current["artifact"]["batch"] == successor and digest != rejected
            assert plan_status(tower, plan)["missions"][1]["state"] == "awaiting acceptance"
            peer.send(f"{control} --accept {rejected}\r".encode())
            peer.terminal(b"integration preview changed")
            request_count = len(model.requests)
            peer.send(revise)
            peer.terminal(b"Artifact revision of batch")
            assert len(model.requests) == request_count
            peer.send(f"{control} --accept {digest}\r".encode())
            peer.terminal(b"Accepted and integrated")
            peer.kill()

    _, roster = batch_status(tower, successor)
    assert roster["members"][0]["agent_id"] == f"{root_batch}/1"
    assert model.revisions == 2 and not model.failures
    _, finished, dependent = plan_status(tower, plan)["missions"]
    assert finished["proof"]["head"] == after and dependent["state"] == "ready"
    assert git(origin, "rev-parse", "HEAD") == after and git(origin, "rev-parse", f"{after}^") == before
    timeline = inspect_tower_timeline(tower, successor, 1)
    assert timeline["tower_events"][0]["revision_source"] == f"{root_batch}/1"
    assert reason not in json.dumps(timeline)
