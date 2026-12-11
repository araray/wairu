"""Verify repository-wide observation and recovery from the installed terminal."""

import json
import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.repl import tower as terminal
from wairu.sessions import tower_dashboard
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_missions import preview_launch
from wairu.sessions.worktrees import Worktrees


def test_installed_dashboard_finds_interrupted_survey_from_a_linked_checkout(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    root = repo(tmp_path / "source")
    observer = tmp_path / "observer"
    git(root, "worktree", "add", "--detach", str(observer))
    monkeypatch.chdir(root)
    instruction = "Private instruction for the original survey worker."

    class Model:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = Lock()
            self.entered, self.release = Event(), Event()

        def answer(self, body):
            if not self.entered.is_set():
                def hold():
                    self.entered.set()
                    self.release.wait(60)
                    return None

                return hold
            if fixture.native_feedback(body["messages"], "survey"):
                return "Survey settled on retry. GOAL_COMPLETE"
            return "survey", "tower_survey_read", {"path": "left.txt"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        tower.set_mode(True)
        budget = BudgetLedger(journal, str(root)).create(1_000_000_000, 1800)
        roster = root / "survey.json"
        roster.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "audit", "kind": "survey", "scope": ["left.txt"], "route": f"deepseek:{fixture.MODEL}",
             "objective": "Read the baseline. This instruction is private to the worker."},
        ]}))
        submission = preview_launch(tower, roster)
        batch = submission.batch
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer(command, env, root, 100, tmp_path / "owner.log") as owner, \
                Peer(command, env, observer, 100, tmp_path / "observer.log") as viewer:
            owner.terminal(b"Enter sends")
            viewer.terminal(b"Enter sends")
            owner.send(f"/tower launch survey.json --apply {submission.sha256}\r".encode())
            try:
                assert model.entered.wait(25), model.failures
                owner.send(f"/tower send {batch} audit 1 -- {instruction}\r".encode())
                owner.terminal(b"accepted for audit")
                viewer.send(b"/tower status\r")
                viewer.terminal(b"No enrolled worktree assignments.")
                viewer.terminal(b"Tower activity")
                viewer.terminal("running · generation 1".encode())
                viewer.terminal(b"1 queued")
                viewer.terminal(b"held")
                viewer.send(b"/tower batches\r")
                viewer.terminal(b"Tower batch history")
                viewer.terminal(b"Launch checkout")
                active, = tower_dashboard.batch_page(tower)["batches"]
                assert active["state"] == "running" and active["inbox"] == {"queued": 1}
                assert active["budget"]["held"] > 0 and active["budget"]["settled"] == 0
                assert active["members"][0]["action"] == f"/tower stop {batch} 1 1"
                assert instruction not in json.dumps(active)
                owner.kill()
            finally:
                model.release.set()
            viewer.send(b"r")
            viewer.terminal(b"interrupted")
            viewer.terminal(f"resume {batch} --generation 1 --member 1".encode())
            viewer.send(b"t")
            viewer.terminal("timeline · batch through".encode())
            viewer.terminal(b"Mission admitted")
            viewer.send(b"\x1b")
            viewer.terminal(b"Enter sends")
            viewer.kill()
            assert len(model.requests) == 1 and not model.failures

        with Peer(command, env, root, 70, tmp_path / "resume.log") as resumed:
            resumed.terminal(b"Enter sends")
            resumed.send(f"/tower resume {batch} --generation 1 --member 1 --retry-unknown\r".encode())
            resumed.terminal(b"Survey settled on retry")
            resumed.kill()

    monkeypatch.setattr(terminal, "default_journal", lambda: journal)
    monkeypatch.chdir(observer)
    assert batch in terminal.tower_report("batches")
    assert f"/tower batch {batch}" in terminal.tower_report("status")
    final, = tower_dashboard.batch_page(tower)["batches"]
    assert final["generation"] == 2 and final["members"][0]["state"] == "completed"
    assert final["members"][0]["action"] == f"/tower survey {batch} 1"


def test_history_paginates_only_tower_batches_in_this_repository(tmp_path, monkeypatch):
    root, foreign = repo(tmp_path / "source"), repo(tmp_path / "foreign")
    journal = SessionJournal(tmp_path / "journal")
    tower = Tower(Worktrees(journal, root))
    other_repository = Worktrees(journal, foreign).workspace

    def seed(number, *, repository=tower.workspace, base="refs/heads/main", closed=True):
        identifier = f"{number:032x}"
        scope = {"workspace": str(root), "parent": "operator", "stream": identifier, "category": "swarm"}
        plan = {"repository": repository, "base": base}
        journal.append(**scope, expected_tail=0, command="open", kind="batch.opened",
                       body={"operator_submission": {"tower": plan}} if repository else {})
        if closed:
            journal.append(**scope, expected_tail=1, command="close", kind="batch.closed", body={})
        return identifier

    first = seed(1, closed=False)
    current_ids = [first, *(seed(n) for n in range(2, 12))]
    other_base = seed(12, base="refs/heads/feature")
    other = seed(13, repository=other_repository)
    ordinary = seed(14, repository=None)
    monkeypatch.setattr(tower_dashboard, "_batch", lambda tower, row, budgets: {"id": row["id"]})
    current = tower_dashboard.batch_page(tower, dashboard_base="refs/heads/main")
    assert [row["id"] for row in current["batches"]] == [first, *reversed(current_ids[-7:])]
    newest = tower_dashboard.batch_page(tower)
    older = tower_dashboard.batch_page(tower, before=newest["next"])
    assert [row["id"] for page in (newest, older) for row in page["batches"]] == [other_base, *reversed(current_ids)]
    assert older["next"] is None
    for outside in (other, ordinary):
        with pytest.raises(ValueError, match="this repository"):
            tower_dashboard.batch_page(tower, before=outside)
