"""Exercise reviewed Tower handoffs through the installed AVUI process."""

import json
import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from tests.integration.test_tower_landing import interrupt_landing
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_drafts import draft_status, list_drafts
from wairu.sessions.tower_landing import preview_landing
from wairu.sessions.tower_missions import (
    _submission,
    batch_status,
    preview_launch,
    require_launch_admission,
)
from wairu.sessions.tower_plans import plan_status
from wairu.sessions.tower_reviewed_landing import HANDOFF_REVIEW
from wairu.sessions.tower_timeline import inspect_tower_timeline
from wairu.sessions.worktree_handoffs import WorktreeHandoffs
from wairu.sessions.worktrees import Worktrees


def _land_reviewed_build(peer, tower, root, batch, assignment, handoff, base):
    head = handoff["head"]
    plan, digest = preview_landing(tower, assignment, HANDOFF_REVIEW)
    assert plan["head"] == head and plan["handoff"]["id"] == handoff["id"]

    def open_preview():
        peer.terminal(b"l integrate")
        peer.send(b"l")
        peer.terminal(b"Check exact-candidate")
        peer.terminal(b"Council recommends approval")
        peer.terminal(b"a integrates the reviewed changes")

    peer.send(f"/worktree diff {assignment}\r".encode())
    open_preview()
    assert tower.journal.streams(tower.workspace, "tower-landing") == []
    assert git(root, "rev-parse", "HEAD") == base

    tower.worktrees.review(assignment, base, head, "owner", "changes-requested", [])
    peer.send(b"a")
    peer.terminal(b"owner requested changes")
    checks = tuple(check["seq"] for check in handoff["verification"]["checks"])
    approval = tower.worktrees.review(assignment, base, head, "owner", "approve", [], checks, handoff["council"]["id"])
    peer.send(b"a")
    peer.terminal(b"preview changed")
    peer.send(b"\x1b")
    open_preview()
    _, digest = preview_landing(tower, assignment, HANDOFF_REVIEW)

    left, right = root / "left.txt", root / "right.txt"
    right.write_text("keep the owner's staged content\n")
    git(root, "add", "right.txt")
    right.write_text("keep the owner's unstaged content\n")
    left.write_text("a new edit in the target\n")
    peer.send(b"a")
    peer.terminal(b"Target checkout differs in a reviewed path")
    assert left.read_text() == "a new edit in the target\n"
    assert tower.journal.streams(tower.workspace, "tower-landing") == []
    left.write_text("base\n")

    interrupt_landing(tower, assignment, HANDOFF_REVIEW, digest, "checkout")
    assert git(root, "rev-parse", "HEAD") == base and left.read_text() == "ready for review\n"
    assert preview_landing(tower, assignment, HANDOFF_REVIEW)[1] == digest
    peer.send(b"\x1b")
    open_preview()
    peer.send(b"a")
    peer.terminal(f"Integrated {head}".encode())
    assert git(root, "rev-parse", "HEAD") == head
    assert git(root, "show", ":right.txt") == "keep the owner's staged content"
    assert right.read_text() == "keep the owner's unstaged content\n"
    assignment_status = tower.worktrees.show(assignment)
    assert assignment_status["reviews"][-1]["seq"] == approval["seq"] and assignment_status["prepared"] == []
    timeline = inspect_tower_timeline(tower, batch, 1)
    result, = [row for row in timeline["tower_events"] if row["kind"] == "tower.land_settled"]
    assert result["decision"] == "approve" and result["handoff"] == handoff["id"]
    assert result["council"] == handoff["council"]["id"] and result["checks"][0]["seq"] == checks[0]


@pytest.mark.parametrize("mode", ["commit-and-recover", "draft-with-failing-check"])
def test_installed_tower_runs_one_exact_automatic_review(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    live = mode == "commit-and-recover"
    root = repo(tmp_path / "source")
    monkeypatch.chdir(root)
    checked = tmp_path / "verifier-invocations"
    argv = [sys.executable, "-c", "import sys; from pathlib import Path; "
            "assert Path('left.txt').read_text() == 'ready for review\\n'; "
            "open(sys.argv[1], 'a').write('checked\\n'); sys.exit(int(sys.argv[2]))", str(checked), str(int(not live))]
    (root / "checks.toml").write_text(f'version=1\n[[checks]]\nname="exact-candidate"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n')

    class Model:
        def __init__(self):
            self.requests, self.failures, self.reviews = [], [], []
            self.lock = Lock()
            self.sibling, self.release = Event(), Event()

        def answer(self, body):
            messages = body["messages"]
            users = "\n".join(row["content"] for row in messages if row["role"] == "user")
            if users.startswith("{") and (packet := json.loads(users.partition("\n\n")[0]).get("review_evidence")):
                assert live and not body.get("tools") and self.sibling.is_set() and not self.release.is_set()
                assert packet["paths"] == ["left.txt"] and "+ready for review" in packet["diff"]
                assert packet["verifications"][0]["state"] == "passed"
                self.reviews.append(packet)
                return json.dumps({"choice": "approve", "rationale": "Scoped candidate with passing checks.",
                                   "strongest_objection": "The test covers only one branch.", "verification": "Passed."})
            if "Mission sibling\n" in users:
                def hold():
                    self.sibling.set()
                    self.release.wait(60)
                    return None

                return hold
            if "Mission writer\n" in users:
                if fixture.native_feedback(messages, "write"):
                    return "The changed file is ready. GOAL_COMPLETE"
                return "write", "patch_file", {"path": "left.txt", "old_string": "base", "new_string": "ready for review"}
            return json.dumps({"missions": [{"id": "writer", "owns": ["left.txt"], "objective": "Prepare left.txt."}]})

    cut = tmp_path / "interrupt.py"
    cut.write_text("""
import os
import runpy
import sys
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def stop_before_link(self, command, kind, body, **options):
    if kind == 'handoff.reviewed':
        os._exit(73)
    return await record(self, command, kind, body, **options)
JournalWriter.record = stop_before_link
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
""")
    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        config = tmp_path / "wairu.toml"
        config.write_text(config.read_text() + ('\n[wairu.council.presets.release]\nrevision=1\n'
                         'seats=["first=deepseek/deepseek-flash","second=deepseek/deepseek-chat"]\n'))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        base = tower.set_mode(True)["head"]
        budget = BudgetLedger(journal, str(root)).create(1_000_000_000, 400)
        launch = [str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
                  "--model", fixture.MODEL, "--tui-backend", "avui"]
        command = [sys.executable, str(cut), *launch] if live else launch
        with Peer(command, env, root, 100, tmp_path / "review-start.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(("/tower assign ../profile --owns left.txt --verifier-profile checks.toml "
                       f"--reviewer-preset release --review-budget {budget}\r").encode())
            peer.terminal(b"Owns left.txt")
            assignment, = tower.status()["assignments"]
            route = f"deepseek:{fixture.MODEL}"
            if live:
                manifest = root / "missions.json"
                specification = {"budget": budget, "missions": [
                    {"id": "writer", "assignment": assignment["assignment"], "route": route,
                     "objective": "Prepare left.txt.", "auto_commit": True, "auto_review": True},
                    {"id": "sibling", "kind": "survey", "scope": ["right.txt"], "route": route,
                     "objective": "Review the right file."},
                ]}
                manifest.write_text(json.dumps(specification))
                launch_preview = preview_launch(tower, manifest)
                batch = launch_preview.batch
                grant = launch_preview.tower_plan["review_grants"]["writer"]
                forged = _submission({**launch_preview.tower_plan, "review_grants": {"writer": {
                    **grant, "reviewer_profile_sha256": "0" * 64,
                }}})
                with pytest.raises(ValueError, match="profiles differ"), journal.transaction() as db:
                    require_launch_admission(db, forged.batch, forged.record())
                peer.send(b"/tower launch missions.json\r")
                peer.terminal(b"Automatically run pinned checks and council review")
                peer.terminal(b"Checks exact-candidate")
                peer.terminal(f"Council release · budget {budget}".encode())
                assert not model.requests and not checked.exists()
                peer.send(f"/tower launch missions.json --apply {launch_preview.sha256}\r".encode())
                peer.terminal(b"Starting Tower batch")
                try:
                    assert peer.process.wait(timeout=55) == 73, model.failures
                finally:
                    model.release.set()
                plan, roster = batch_status(tower, batch)
                assert "writer" in plan["review_grants"] and roster["members"][1]["state"] == "started"
                review = roster["members"][0]["auto_review"]
                assert review["state"] == "reviewing" and len(model.reviews) == 2
            else:
                peer.send((f"/tower draft --route {route} --budget {budget} --kind build --owns left.txt "
                           f"--auto-review --auto-rebase "
                           f"--review-profile-from {assignment['assignment']} -- Prepare the left file.\r").encode())
                peer.terminal(b"Automatically run pinned checks and council review")
                peer.terminal(b"Automatically rebase committed work")
                draft = draft_status(tower, list_drafts(tower)[0]["id"])
                peer.send(f"/tower draft apply {draft['id']} {draft['sha256']}\r".encode())
                peer.terminal("writer · ready".encode())
                run = f"/tower run {draft['plan_id']}"
                peer.send(f"{run}\r".encode())
                peer.terminal(b"review awaiting commit")
                worker, = plan_status(tower, draft["plan_id"])["missions"]
                assert worker["auto_rebase"] is True
                batch = worker["batch"]
                checkout = Path(worker["path"])
                assert not checked.exists() and not model.reviews
                git(checkout, "add", "left.txt")
                git(checkout, "commit", "-qm", "manual candidate")
                peer.send(f"{run}\r".encode())
                peer.terminal(b"review verification failed")
                review = batch_status(tower, batch)[1]["members"][0]["auto_review"]
                assert review["state"] == "verification_failed" and not model.reviews
                peer.kill()

        calls = len(model.requests)
        with Peer(launch, env, root, 75, tmp_path / "review-restart.log") as restarted:
            restarted.terminal(b"Enter sends")
            restarted.send(f"/tower resume {batch} --generation 1 --member 1\r".encode())
            marker = b"review complete" if live else b"review verification failed"
            restarted.terminal(marker)
            _, roster = batch_status(tower, batch)
            state = roster["members"][0]["auto_review"]
            assert state["handoff"] == review["handoff"]
            assert state["state"] == ("reviewed" if live else "verification_failed")
            assert len(model.requests) == calls and checked.read_text() == "checked\n"
            assert git(root, "rev-parse", "HEAD") == base
            assert len(WorktreeHandoffs(tower.worktrees).list()) == 1
            timeline = inspect_tower_timeline(tower, batch, 1)
            assert any(row.get("automatic_review") == "enabled" for row in timeline["tower_events"])
            assert any(row["kind"] == "tower.reviewed_candidate" and row["head"] == state["head"]
                       for row in timeline["tower_events"])
            if live:
                handoff = WorktreeHandoffs(tower.worktrees).show(state["handoff"])
                _land_reviewed_build(restarted, tower, root, batch, handoff["assignment"], handoff, base)
                assert len(model.requests) == calls and checked.read_text() == "checked\n"
            else:
                with pytest.raises(ValueError, match="Finish the current checks"):
                    preview_landing(tower, worker["assignment"], HANDOFF_REVIEW)
                restarted.send(f"/worktree diff {worker['assignment']}\r".encode())
                restarted.terminal(b"l integrate")
                restarted.send(b"l")
                restarted.terminal(b"Finish the current checks")
                assert git(root, "rev-parse", "HEAD") == base
            restarted.kill()
        assert not model.failures
