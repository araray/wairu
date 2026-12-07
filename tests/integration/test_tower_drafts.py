"""Verify metered Tower drafting, process recovery, and explicit plan approval."""

import json
import os
import signal
import sys
import time
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.tower import Tower
from wairu.sessions.tower_drafts import draft_status, list_drafts
from wairu.sessions.tower_plans import list_plans, plan_status
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions import tower_drafts
from wairu.sessions.journal import JournalWriter

selection = tower_drafts._selection
async def legacy_selection(*args, **kwargs):
    request = await selection(*args, **kwargs)
    for key in ('allowed_reads', 'allowed_kinds'):
        request['context'].pop(key)
    request.pop('survey_route')
    return {**request, 'version': 1, 'schema': tower_drafts._BUILD_SCHEMA.digest,
            'instruction': tower_drafts._BUILD_INSTRUCTION}

tower_drafts._selection = legacy_selection
record = JournalWriter.record
async def after_saved_completion(self, command, kind, body, **kwargs):
    if kind == 'tower.draft_checked' and body['state'] == 'drafted':
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = after_saved_completion
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a real process cut")
@pytest.mark.parametrize("capacity", ["group", "route"])
def test_installed_avui_recovers_a_draft_and_admits_only_the_exact_reviewed_graph(tmp_path, monkeypatch, capacity):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = repo(tmp_path / "source")
    root = tmp_path / "worktrees -- reviewed"
    root.mkdir()
    (workspace / "left.txt").write_text("owner uncommitted information\n")
    (workspace / "untracked.txt").write_text("private checkout note\n")
    objective = "Fix the parser's quote handling."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.drafts = []

        def answer(self, body):
            assert body.get("stream") and not body.get("tools") and body["model"] == fixture.MODEL
            raw = next(row["content"] for row in body["messages"] if row["role"] == "user")
            brief = json.loads(raw.partition("\n\n")[0])
            evidence = brief["evidence"]
            assert evidence["allowed_paths"] == ["left.txt"]
            assert evidence["committed_paths"] == ["left.txt"]
            assert evidence["excerpts"] == [{"path": path, "text": "base\n"} for path in ("left.txt", "right.txt")]
            objective = brief["instruction"].rsplit("\n", 1)[1]
            self.drafts.append(objective)
            if "outside" in objective:
                return json.dumps({"missions": [{"id": "bad", "objective": "Edit unrelated data", "owns": ["right.txt"]}]})
            return json.dumps({"missions": [
                {"id": "parser", "objective": "Fix quoted tokens.", "owns": ["left.txt"]},
                {"id": "guide", "objective": "Describe the updated token handling.", "owns": ["left.txt"],
                 "depends": ["parser"]},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        original = tower.set_mode(True)["head"]
        ledger = BudgetLedger(journal, str(workspace.resolve()))
        budget = ledger.create(1_000_000_000, 1800)
        scheduler = RouteScheduler(journal, str(workspace.resolve()))
        if capacity == "group":
            scheduler.set_capacity("team", 1, ["deepseek", "review-alias"])
            held_route = ("review-alias", "other-model")
        else:
            scheduler.set_route_limit("deepseek", fixture.MODEL, 1)
            held_route = ("deepseek", fixture.MODEL)
        holder = JournalWriter(journal, str(workspace.resolve()), "peer", "swarm")
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        request = (f'/tower draft --route deepseek:{fixture.MODEL} --worker-route deepseek:deepseek-chat '
                   f'--root "{root}" --owns left.txt --evidence left.txt --evidence right.txt --budget {budget} -- ')
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, workspace, 55, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{request}{objective}\r".encode())
            peer.terminal(b"requesting missions")
            assert peer.process.wait(timeout=25) == -signal.SIGKILL
        [pending] = list_drafts(tower)
        identifier = pending["id"]
        assert pending["state"] == "pending" and model.drafts == [objective]
        assert draft_status(tower, identifier)["selection"]["version"] == 1
        assert list_plans(tower) == [] and not list(root.iterdir())
        assert len(ledger.status(budget, attempts=True)["attempts"]) == 1

        with Peer([str(entry), *options], env, workspace, 70, tmp_path / "resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower draft resume {identifier}\r".encode())
            peer.terminal(" · drafted".encode())
            draft = draft_status(tower, identifier)
            assert draft["recovery"] == "saved_completion" and draft["plan"]["anchor"] == original
            digest = draft["sha256"]
            assert model.drafts == [objective] and list_plans(tower) == [] and not list(root.iterdir())
            peer.send(f"/tower draft apply {identifier} {'0' * 64}\r".encode())
            peer.terminal(b"Use the reviewed digest")
            assert list_plans(tower) == []
            peer.send(f"/tower draft apply {identifier} {digest}\r".encode())
            peer.terminal("guide · waiting · needs parser".encode())
            plan = plan_status(tower, draft["plan_id"])
            assert [row["state"] for row in plan["missions"]] == ["ready", "waiting"]
            assert {row["route"] for row in plan["missions"]} == {"deepseek:deepseek-chat"}
            assert not tower.status()["assignments"] and not list(root.iterdir())

            peer.send(f"{request}Try a mission outside the selected paths.\r".encode())
            peer.terminal(b"owns paths outside the selected scope")
            assert len(list_plans(tower)) == 1 and len(list_drafts(tower)) == 2
            peer.send(f"{request}Draft again for a separate operator decision.\r".encode())
            peer.terminal(" · drafted".encode())
            [new] = [row for row in list_drafts(tower) if row["state"] == "drafted" and row["id"] != identifier]
            fresh = draft_status(tower, new["id"])
            git(workspace, "commit", "--allow-empty", "-qm", "target moves")
            peer.send(f"/tower draft apply {fresh['id']} {fresh['sha256']}\r".encode())
            peer.terminal(b"Draft against the current base")
            assert len(list_plans(tower)) == 1 and not list(root.iterdir())

            with holder.claim():
                scheduler.start_generation(holder.id, 1)
                member = scheduler.bind(holder.id, 1, 1, float("inf"))
                assert scheduler.poll("occupied", member, *held_route) == 0
                charges = ledger.status(budget, attempts=True)["attempts"]
                peer.send(f"{request}Draft with a live review in progress.\r".encode())
                deadline = time.monotonic() + 15
                with journal.transaction() as db:
                    while not db.execute(
                        "SELECT 1 FROM swarm_slots WHERE workspace=? AND provider='deepseek' AND model=? AND state='queued'",
                        (str(workspace.resolve()), fixture.MODEL),
                    ).fetchone():
                        assert peer.process.poll() is None and time.monotonic() < deadline
                        assert len(model.drafts) == len(charges), "Draft was dispatched before the slot was free"
                        time.sleep(.025)
                assert len(model.drafts) == len(charges) == 3
                assert ledger.status(budget, attempts=True)["attempts"] == charges
                git(workspace, "commit", "--allow-empty", "-qm", "target moves while drafting")
                scheduler.finish("occupied", "completed")
                peer.terminal(b"model_dispatch_refused")
                assert model.drafts[-1] == "Draft again for a separate operator decision."
                assert ledger.status(budget, attempts=True)["attempts"] == charges
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    attempts = ledger.status(budget, attempts=True)["attempts"]
    assert len(attempts) == len(model.drafts) == 3 and not model.failures
    assert all(row["owner"].startswith("tower-draft/") and row["state"] == "settled" for row in attempts)
    assert (workspace / "left.txt").read_text() == "owner uncommitted information\n"


def test_installed_avui_drafts_and_runs_a_mixed_plan_with_separate_permissions(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = repo(tmp_path / "source")
    (workspace / "right.txt").write_text("uncommitted survey input\n")
    root = tmp_path / "worktrees"
    root.mkdir()
    check = workspace / "checks.toml"
    argv = [sys.executable, "-c", "pass"]
    check.write_text(f'version=1\n[[checks]]\nname="candidate"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n')
    objective = "Inspect the fixture, fix the parser, then prepare a release guide."
    report = "The committed input has one line with the base value."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.roles = [], [], []

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")
            if "Mission inspect\n" in user:
                assert body["model"] == "deepseek-chat"
                assert {tool["function"]["name"] for tool in body["tools"]} == {"tower_survey_read", "tower_survey_list"}
                self.roles.append("survey")
                if prior := fixture.native_feedback(messages, "observe"):
                    assert json.loads(prior[-1][1])["lines"][0]["text"] == "base"
                    return report + " GOAL_COMPLETE"
                return "observe", "tower_survey_read", {"path": "right.txt"}
            assert body["model"] == fixture.MODEL and not body.get("tools")
            self.roles.append("planner")
            brief = json.loads(user.partition("\n\n")[0])
            requested = brief["instruction"].rsplit("\n", 1)[-1]
            evidence = brief["evidence"]
            if "Only survey" in requested:
                assert evidence["allowed_kinds"] == ["survey"] and evidence["allowed_paths"] == []
                assert evidence["committed_paths"] == ["right.txt"]
                return json.dumps({"missions": [{"id": "write", "kind": "build", "owns": ["left.txt"],
                                                 "objective": "Change the left file."}]})
            assert evidence["allowed_reads"] == ["right.txt"] and evidence["allowed_paths"] == ["left.txt", "reports"]
            assert evidence["allowed_kinds"] == ["build", "survey", "artifact"]
            assert evidence["committed_paths"] == ["left.txt", "right.txt"] and not evidence["excerpts"]
            survey = {"id": "inspect", "kind": "survey", "objective": "Inspect the pinned input.", "scope": ["right.txt"]}
            if "Reject read" in requested:
                return json.dumps({"missions": [{**survey, "scope": ["left.txt"]}]})
            assert requested == objective
            return json.dumps({"missions": [
                survey,
                {"id": "parser", "kind": "build", "owns": ["left.txt"], "objective": "Fix the parser.", "depends": ["inspect"]},
                {"id": "guide", "kind": "artifact", "owns": ["reports"], "deliverables": ["reports/guide.md"],
                 "objective": "Write the release guide.", "depends": ["parser"]},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        base = tower.set_mode(True)["head"]
        ledger = BudgetLedger(journal, str(workspace.resolve()))
        budget = ledger.create(1_000_000_000, 1800)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        common = (f"/tower draft --route deepseek:{fixture.MODEL} --budget {budget} "
                  f"--reads right.txt --owns left.txt --owns reports --root '{root}'")
        command = (common + f" --worker-route deepseek:{fixture.MODEL} --survey-route deepseek:deepseek-chat "
                   "--verifier-profile checks.toml -- ")
        with Peer([str(entry), *options], env, workspace, 75, tmp_path / "typed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{command}{objective}\r".encode())
            peer.terminal(b"Key deliverables reports/guide.md")
            [draft] = list_drafts(tower)
            identifier = draft["id"]
            accepted = draft_status(tower, identifier)
            assert accepted["selection"]["version"] == 2
            survey, build, artifact = accepted["plan"]["missions"]
            assert survey["scope"] == ["right.txt"] and survey["route"] == "deepseek:deepseek-chat"
            assert "path" not in survey and "verification" not in survey
            assert build["id"] == "parser" and "kind" not in build
            assert artifact["kind"] == "artifact" and artifact["deliverables"] == ["reports/guide.md"]
            assert build["verification"] == artifact["verification"]
            assert not list(root.iterdir()) and not list_plans(tower)
            peer.send(f"/tower draft apply {identifier} {accepted['sha256']}\r".encode())
            peer.terminal("guide · waiting · needs parser".encode())
            plan = accepted["plan_id"]
            assert not list(root.iterdir()) and plan_status(tower, plan)["missions"][0]["state"] == "ready"
            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("inspect · survey complete".encode())
            progress = plan_status(tower, plan)["missions"]
            assert progress[0]["proof"]["head"] == base
            assert [row["state"] for row in progress] == ["survey complete", "ready", "waiting"]
            assert not list(root.iterdir()) and tower.status()["assignments"] == []

            peer.send(f"{common} -- Reject read outside the selected scope.\r".encode())
            peer.terminal(b"survey reads paths outside the selected survey scope")
            peer.send(f"{common} --kind survey -- Only survey the selected input.\r".encode())
            peer.terminal(b"build mission outside the selected kinds")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not model.failures and model.roles == ["planner", "survey", "survey", "planner", "planner"]
    assert len(list_plans(tower)) == 1 and len(ledger.status(budget, attempts=True)["attempts"]) == len(model.roles)
