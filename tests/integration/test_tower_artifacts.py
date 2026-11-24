"""Qualify owner acceptance of the exact Tower artifact tip through a process cut."""

import json
import os
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_landing import landing_progress, preview_artifact
from wairu.sessions.tower_plans import plan_status, preview_plan
from wairu.sessions.tower_rebase import apply_rebase, preview_rebase
from wairu.sessions.tower_timeline import inspect_tower_timeline
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal

append = SessionJournal.append
def after_publishing(self, **kwargs):
    if kwargs['kind'] == 'tower.land_settled' and kwargs['body'].get('artifact'):
        os.killpg(os.getpid(), signal.SIGKILL)
    return append(self, **kwargs)

SessionJournal.append = after_publishing
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="tests a process cut after the Git ref transaction")
def test_installed_avui_accepts_exact_artifacts_and_recovers_the_original_integration(tmp_path, monkeypatch):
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
    candidate = tmp_path / "report"
    (origin / "notes").write_text("keep untracked work\n")
    plan_file = origin / "plan.json"
    profile = origin / "artifact-check.toml"
    argv = [sys.executable, "-c", "assert 'release' in open('left.txt').read()"]
    profile.write_text(f'version=1\n[[checks]]\nname="artifact"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n')

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")
            assert "Mission report" in user and "Key deliverables: left.txt" in user
            if not fixture.native_feedback(messages, "report"):
                return "report", "patch_file", {"path": "left.txt", "old_string": "base", "new_string": "first release"}
            if not fixture.native_feedback(messages, "metrics"):
                return "metrics", "patch_file", {"path": "right.txt", "old_string": "base", "new_string": "release totals"}
            return "Artifact and metrics prepared. GOAL_COMPLETE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        base = tower.set_mode(True)["head"]
        ledger = BudgetLedger(journal, str(origin))
        budget = ledger.create(1_000_000_000, 400)
        route = f"deepseek:{fixture.MODEL}"
        plan_file.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "report", "kind": "artifact", "path": str(candidate), "owns": ["left.txt", "right.txt"],
             "deliverables": ["left.txt"], "route": route, "objective": "Write the release report and totals.",
             "verifier_profile": str(profile)},
            {"id": "check", "kind": "survey", "scope": ["left.txt"], "route": route, "depends": ["report"],
             "objective": "Read the accepted report."},
        ]}))
        identifier, _, plan_digest = preview_plan(tower, plan_file)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([str(entry), *options], env, origin, 75, tmp_path / "author.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tower plan plan.json\r")
            peer.terminal(b"Owner artifact acceptance")
            peer.send(f"/tower plan plan.json --apply {plan_digest}\r".encode())
            peer.terminal("check · waiting · needs report".encode())
            peer.send(f"/tower run {identifier}\r".encode())
            peer.terminal("report · awaiting acceptance".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        writer, dependent = plan_status(tower, identifier)["missions"]
        assignment, batch = writer["assignment"], writer["batch"]
        view = f"/tower artifact {batch} 1"
        assert dependent["state"] == "waiting" and git(origin, "rev-parse", "HEAD") == base
        with pytest.raises(ValueError, match="clean checkout"):
            preview_artifact(tower, assignment)
        git(candidate, "add", "left.txt", "right.txt")
        git(candidate, "commit", "-qm", "first report")
        first_head = git(candidate, "rev-parse", "HEAD")
        with pytest.raises(ValueError, match="exact artifact base and head"):
            preview_artifact(tower, assignment)
        assert tower.worktrees.verify_profile(assignment, base, first_head)["state"] == "passed"
        original, first_digest = preview_artifact(tower, assignment)
        assert original["artifact"]["key_paths"] == ["left.txt"] and set(original["entries"]) == {"left.txt", "right.txt"}

        with Peer([str(entry), *options], env, origin, 75, tmp_path / "decision.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{view}\r".encode())
            peer.terminal(b"1 of 2 changed paths")
            peer.send(f"{view} --manifest {first_digest}\r".encode())
            peer.terminal("modified · right.txt".encode())
            peer.send(f"{view} --show {first_digest} left.txt\r".encode())
            peer.terminal(b"first release")
            peer.send(f"/tower land {assignment} 9\r".encode())
            peer.terminal(b"to accept this deliverable")
            peer.send(f'{view} --changes-requested {first_digest} --reason "Sharpen the heading"\r'.encode())
            peer.terminal(f"Changes requested for {first_head}".encode())
            peer.send(f"{view} --accept {first_digest}\r".encode())
            peer.terminal(b"Review a revised commit")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert plan_status(tower, identifier)["missions"][0]["state"] == "changes requested"
        assert git(origin, "rev-parse", "HEAD") == base
        assert not landing_progress(tower)

        (candidate / "left.txt").write_text("revised release\n")
        git(candidate, "add", "left.txt")
        git(candidate, "commit", "-qm", "sharpen heading")
        git(origin, "commit", "--allow-empty", "-qm", "advance target")
        current_base = git(origin, "rev-parse", "HEAD")
        with pytest.raises(ValueError, match="descend from the current target"):
            preview_artifact(tower, assignment)
        proposal, pending = preview_rebase(tower, assignment)
        assert not pending and proposal["onto"] == current_base
        rebased = apply_rebase(tower, assignment, contract_digest(proposal))
        final = git(candidate, "rev-parse", "HEAD")
        assert rebased["state"] == "rebased" and rebased["head"] == final
        assert tower.worktrees.verify_profile(assignment, current_base, final)["state"] == "passed"
        _, digest = preview_artifact(tower, assignment)
        assert digest != first_digest
        accepted = f"{view} --accept {digest}\r".encode()
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, origin, 65, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{view} --accept {first_digest}\r".encode())
            peer.terminal(b"integration preview changed")
            peer.send(accepted)
            assert peer.process.wait(timeout=45) == -signal.SIGKILL
        assert git(origin, "rev-parse", "HEAD") == final
        assert landing_progress(tower)[assignment]["state"] == "pending"

        with Peer([str(entry), *options], env, origin, 75, tmp_path / "recovered.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(accepted)
            peer.terminal(f"Accepted and integrated {final}".encode())
            peer.send(f"{view} --show {digest} left.txt\r".encode())
            peer.terminal(b"revised release")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    writer, dependent = plan_status(tower, identifier)["missions"]
    assert writer["state"] == "landed" and writer["proof"]["head"] == final and dependent["state"] == "ready"
    timeline = inspect_tower_timeline(tower, batch, 1)
    rows = {row["kind"]: row for row in timeline["tower_events"]}
    assert rows["artifact.changes_requested"]["head"] == first_head
    assert rows["tower.land_settled"]["head"] == final and rows["tower.land_settled"]["review"] == "artifact"
    assert rows["tower.land_settled"]["worker_result"] == rows["tower.rebase_settled"]["worker_result"]
    assert "Sharpen the heading" not in json.dumps(timeline)
    assert (origin / "notes").read_text() == "keep untracked work\n"
    assert (origin / "right.txt").read_text() == "release totals\n"
    assert len(ledger.status(budget, attempts=True)["attempts"]) == 3 and not model.failures
