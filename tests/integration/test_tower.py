"""Exercise the repository Tower against real managed Git worktrees."""

import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.tower import Tower
from wairu.sessions.worktrees import Worktrees


def test_tower_teardown_fences_the_review_and_reopens_a_partially_applied_plan(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    worktrees = Worktrees(journal, origin)
    tower = Tower(worktrees)
    assert tower.status()["assignments"] == []
    assert not journal.path.exists()
    (origin / "owner.txt").write_text("Keep the owner's local changes.\n")
    assert tower.set_mode(True)["base"] == "refs/heads/main"
    branch_before = git(origin, "symbolic-ref", "HEAD")

    clean = tower.assign(tmp_path / "tower clean", ["left.txt"], require_verification=True)
    adopted = worktrees.create(tmp_path / "adopted", "main", ["right.txt"])
    tower.enroll(adopted["assignment"])
    dirty = tower.assign(tmp_path / "dirty", ["left.txt"])
    unrelated = worktrees.create(tmp_path / "unrelated", "main", [])
    local_only = Path(dirty["path"]) / "untracked.txt"
    local_only.write_text("keep\n")
    assert git(origin, "symbolic-ref", "HEAD") == branch_before
    assert not (Path(clean["path"]) / "owner.txt").exists()
    from_managed = Tower(Worktrees(journal, Path(clean["path"])))
    assert from_managed.status()["base"] == "refs/heads/main"
    ineligible = {row["assignment"]: row["reason"] for row in from_managed.preview_teardown()["skipped"]}
    assert "another checkout" in ineligible[clean["assignment"]]

    # Carry a commit not present on the target through removal and a restarted coordinator.
    clean_path = Path(clean["path"])
    (clean_path / "left.txt").write_text("committed candidate\n")
    git(clean_path, "add", "left.txt")
    git(clean_path, "commit", "-qm", "candidate")
    candidate_head = git(clean_path, "rev-parse", "HEAD")
    snapshot = tower.preview_teardown()
    assert {row["assignment"] for row in snapshot["proposal"]["checkouts"]} == {
        clean["assignment"], adopted["assignment"],
    }
    assert [row["assignment"] for row in snapshot["skipped"]] == [dirty["assignment"]]
    with journal.transaction() as db:
        assert not db.execute("SELECT 1 FROM streams WHERE category='tower-teardown'").fetchone()

    late = Path(adopted["path"]) / "new.txt"
    late.write_text("added after preview\n")
    with pytest.raises(ValueError, match="preview changed"):
        tower.apply_teardown(snapshot["digest"])
    assert clean_path.exists() and late.exists()
    late.unlink()

    class Interrupted(BaseException):
        pass

    retire = worktrees.retire

    def interrupt_after_removal(assignment, at, head):
        retire(assignment, at, head)
        raise Interrupted()

    monkeypatch.setattr(worktrees, "retire", interrupt_after_removal)
    with pytest.raises(Interrupted):
        tower.apply_teardown(snapshot["digest"])

    restarted = Tower(Worktrees(journal, origin))
    result = restarted.apply_teardown(snapshot["digest"])
    assert {row["state"] for row in result["outcomes"]} == {"retired"}
    assert restarted.apply_teardown(snapshot["digest"]) == result
    for outcome in result["outcomes"]:
        assert not Path(outcome["path"]).exists()
        assert git(origin, "rev-parse", outcome["ref"]) == outcome["head"]
    assert git(origin, "rev-parse", clean["branch"]) == candidate_head
    assert local_only.read_text() == "keep\n"
    assert Path(unrelated["path"]).is_dir()
    assert (origin / "owner.txt").read_text() == "Keep the owner's local changes.\n"
    assert restarted.set_mode(False)["base"] == "refs/heads/main"
    git(origin, "branch", "release")
    assert restarted.set_mode(True, "release")["base"] == "refs/heads/release"
    assert git(origin, "symbolic-ref", "HEAD") == branch_before
    assert restarted.preview_teardown()["proposal"]["checkouts"] == []
    assert Tower(Worktrees(journal, origin)).status()["base"] == "refs/heads/release"


def test_tower_teardown_can_stop_between_checkouts_and_resume_the_same_review(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    worktrees = Worktrees(journal, origin)
    tower = Tower(worktrees)
    tower.set_mode(True)
    tower.assign(tmp_path / "first", [])
    tower.assign(tmp_path / "second", [])
    preview = tower.preview_teardown()
    checkouts = preview["proposal"]["checkouts"]
    stop = Event()

    stop.set()
    assert tower.apply_teardown(preview["digest"], stop=stop)["base"] is None
    assert all(Path(entry["path"]).is_dir() for entry in checkouts)
    with journal.transaction() as db:
        assert not db.execute("SELECT 1 FROM streams WHERE category='tower-teardown'").fetchone()
    stop.clear()

    retire = worktrees.retire

    def stop_after_one_checkout(assignment, at, head):
        result = retire(assignment, at, head)
        stop.set()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(worktrees, "retire", stop_after_one_checkout)
        partial = tower.apply_teardown(preview["digest"], stop=stop)
    assert partial["remaining"] == 1
    assert [entry["state"] for entry in partial["outcomes"]] == ["retired"]
    assert not Path(checkouts[0]["path"]).exists()
    assert Path(checkouts[1]["path"]).is_dir()

    final = tower.apply_teardown(preview["digest"])
    assert final["remaining"] == 0
    assert {entry["state"] for entry in final["outcomes"]} == {"retired"}
    assert all(not Path(entry["path"]).exists() for entry in checkouts)


def test_installed_avui_inspects_tower_during_an_approval_and_retires_from_its_preview(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = repo(tmp_path / "checkout")
    checkout = tmp_path / "assignment with spaces"
    source = workspace / "quote.py"
    source.write_text(fixture.ORIGINAL)

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "tower-edit", *fixture.tool_steps("wairu")[1]
            assert fixture.native_feedback(body["messages"], "tower-edit")[1][2] is False
            return "TOWER-MAIN-TURN-DONE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        command = [
            str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--session", "owner", "--record-turns", "--tui-backend", "avui",
        ]
        with Peer(command, env, workspace, 65, tmp_path / "tower.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tower on\r")
            peer.terminal(b"Base main")
            peer.send(f'/tower assign "{checkout}" --owns left.txt\r'.encode())
            peer.terminal(b"Owns left.txt")
            [assignment] = tower.status()["assignments"]
            assert checkout.is_dir() and not model.requests
            peer.send(b"Apply the fixture edit to quote.py.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/tower status\r")
            peer.terminal(f"Assignment {assignment['assignment']}".encode())
            peer.send(b"/tower teardown\r")
            peer.terminal(f"Eligible {assignment['assignment']}".encode())
            digest = tower.preview_teardown()["digest"]
            peer.terminal(digest.encode())
            assert checkout.is_dir() and source.read_text() == fixture.ORIGINAL and len(model.requests) == 1
            peer.send(b"/allow 1\r")
            peer.terminal(b"TOWER-MAIN-TURN-DONE")
            peer.terminal(b"turn 1")
            peer.send(f"/tower teardown --apply {digest}\r".encode())
            peer.terminal(f"Retired {assignment['assignment']}".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not model.failures and len(model.requests) == 2
    assert source.read_text() == fixture.EXPECTED and not checkout.exists()
