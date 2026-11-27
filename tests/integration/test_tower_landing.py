"""Exercise reviewed fast-forwards and their interrupted Git checkout update."""

import json
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions import tower_rebase
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.tower import Tower
from wairu.sessions.tower_landing import apply_landing, landing_progress, preview_landing
from wairu.sessions.tower_rebase import apply_rebase, preview_rebase
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
import sys
from pathlib import Path
from wairu.sessions.journal import SessionJournal
from wairu.sessions.tower import Tower
from wairu.sessions import tower_landing as land
from wairu.sessions.worktrees import Worktrees

directory, origin, assignment, review, digest, cut, scope = sys.argv[1:]
journal = SessionJournal(Path(directory))
tower = Tower(Worktrees(journal, Path(origin)))
git, append = land._git, journal.append

def process_cut():
    os.killpg(os.getpid(), signal.SIGKILL)

def after_checkout(cwd, *args, **options):
    result = git(cwd, *args, **options)
    if cut == 'checkout' and args[:3] == ('read-tree', '-m', '-u'):
        process_cut()
    return result

def before_settlement(**event):
    if cut == 'published' and event['kind'] == land._SETTLED:
        process_cut()
    return append(**event)

land._git = after_checkout
journal.append = before_settlement
land.apply_landing(tower, assignment, int(review) if review.isdecimal() else review, digest,
                   standalone=scope == 'worktree')
"""


def interrupt_landing(tower, assignment, review, digest, cut, *, standalone=False):
    origin = tower.worktrees.origin
    process = subprocess.run([sys.executable, "-B", "-c", _CUT, str(tower.journal.path.parent), str(origin),
                              assignment, str(review), digest, cut, "worktree" if standalone else "tower"],
                             start_new_session=True, timeout=30,
                             capture_output=True)
    assert process.returncode == -signal.SIGKILL, process.stderr.decode()
    deadline = time.monotonic() + 5
    head_lock = Path(git(origin, "rev-parse", "--absolute-git-dir")) / "HEAD.lock"
    while head_lock.exists():
        assert time.monotonic() < deadline, "Git did not roll back its abandoned transaction"
        time.sleep(0.02)


def prepared(tower, path, contents, *, new_file=False, standalone=False, publish=True):
    owned = ["left.txt", "new.txt"]
    assignment = tower.worktrees.create(path, None, owned) if standalone else tower.assign(path, owned)
    (path / "left.txt").write_text(contents)
    git(path, "add", "left.txt")
    if new_file:
        (path / "new.txt").write_text("approved addition\n")
        git(path, "add", "-f", "new.txt")
    git(path, "commit", "-qm", "candidate")
    head = git(path, "rev-parse", "HEAD")
    review = tower.worktrees.review(assignment["assignment"], assignment["base"], head,
                                    "reviewer", "approve", [])
    if publish:
        tower.worktrees.prepare(assignment["assignment"], review["seq"])
    return assignment["assignment"], review["seq"], head


@pytest.mark.skipif(os.name != "posix", reason="kill the coordinating process while Git keeps its command pipe")
@pytest.mark.parametrize(("standalone", "recovery"), [
    (False, "resume-checkout"), (False, "abort-checkout"), (False, "resume-published"), (False, "abandon-edited"),
    (True, "resume-checkout"), (True, "abort-checkout"), (True, "resume-published"), (True, "resume-direct"),
], ids=["tower-resume", "tower-abort", "tower-published", "tower-owner-edited",
        "worktree-resume", "worktree-abort", "worktree-published", "worktree-direct"])
def test_tower_landing_preserves_local_edits_and_recovers_the_reviewed_update(tmp_path, standalone, recovery):
    origin = repo(tmp_path / "source")
    (origin / ".gitignore").write_text("new.txt\n")
    git(origin, "add", ".gitignore")
    git(origin, "commit", "-qm", "ignore a local file")
    primary = origin
    branch = "main"
    if recovery == "resume-published":
        origin = tmp_path / "linked target"
        branch = "release"
        git(primary, "worktree", "add", "-qb", branch, str(origin))
    journal = SessionJournal(tmp_path / "journal")
    tower = Tower(Worktrees(journal, origin))
    preview = partial(preview_landing, standalone=standalone)
    apply = partial(apply_landing, standalone=standalone)
    base = tower.set_mode(True)["head"]
    mission = tmp_path / "mission"
    direct = recovery == "resume-direct"
    assignment, review, head = prepared(tower, mission, "reviewed change\n", new_file=True, standalone=standalone,
                                        publish=not direct)
    sibling, sibling_review, _ = prepared(tower, tmp_path / "sibling", "conflicting milestone\n")
    right = origin / "right.txt"
    right.write_text("owner staged content\n")
    git(origin, "add", "right.txt")
    right.write_text("owner unstaged content\n")
    (origin / "notes").write_text("owner untracked file\n")

    ignored = origin / "new.txt"
    ignored.write_text("owner ignored file\n")
    with pytest.raises(ValueError, match=r"reviewed path: 'new\.txt'"):
        preview(tower, assignment, review)
    assert ignored.read_text() == "owner ignored file\n"
    ignored.unlink()
    git(origin, "update-index", "--assume-unchanged", "left.txt")
    (origin / "left.txt").write_text("owner hidden change\n")
    with pytest.raises(ValueError, match="assume-unchanged"):
        preview(tower, assignment, review)
    assert (origin / "left.txt").read_text() == "owner hidden change\n"
    git(origin, "update-index", "--no-assume-unchanged", "left.txt")
    (origin / "left.txt").write_text("base\n")
    plan, digest = preview(tower, assignment, review)
    assert journal.streams(tower.workspace, "tower-landing") == []
    assert git(origin, "rev-parse", "HEAD") == base

    cut = "published" if recovery == "resume-published" else "checkout"
    interrupt_landing(tower, assignment, review, digest, cut, standalone=standalone)
    assert (origin / "left.txt").read_text() == "reviewed change\n"
    assert git(origin, "rev-parse", "HEAD") == (head if cut == "published" else base)
    if cut == "checkout":
        with pytest.raises(ValueError, match="integration is pending"):
            preview_landing(tower, sibling, sibling_review)
        with pytest.raises(ValueError, match=r"pending (?:worktree|Tower) integration"):
            tower.worktrees.retirement_candidate(assignment)

    restarted = Tower(Worktrees(journal, origin))
    if direct:
        assert plan["review_only"] and not restarted.worktrees.show(assignment)["prepared"]
        restarted.worktrees.prepare(assignment, review)
    assert preview(restarted, assignment, review) == (plan, digest)
    if standalone:
        with pytest.raises(ValueError, match="different assignment or review"):
            apply_landing(restarted, assignment, review, digest)
    if recovery == "abandon-edited":
        (origin / "left.txt").write_text("owner's work after interruption\n")
        result = apply(restarted, assignment, review, digest, abort=True)
        assert result["state"] == "aborted" and "reviewed path" in result["reason"]
        assert (origin / "left.txt").read_text() == "owner's work after interruption\n"
        assert git(origin, "show", ":left.txt") == "reviewed change"
        assert git(origin, "rev-parse", "HEAD") == base
        assert not any(row.get("landing") for row in restarted.status()["assignments"])
        return
    if recovery == "abort-checkout":
        assert apply(restarted, assignment, review, digest, abort=True)["state"] == "aborted"
        assert git(origin, "rev-parse", "HEAD") == base
        assert (origin / "left.txt").read_text() == "base\n" and not ignored.exists()
        assert apply(restarted, assignment, review, digest)["state"] == "aborted"
        _, next_digest = preview(restarted, assignment, review)
        assert next_digest != digest
        digest = next_digest
    if recovery == "resume-published":
        (mission / "left.txt").write_text("new assignment tip after publication\n")
        git(mission, "add", "left.txt")
        git(mission, "commit", "-qm", "assignment tip moves")
    result = apply(restarted, assignment, review, digest)
    assert result["state"] == "integrated" and result["head"] == head
    assert apply(restarted, assignment, review, digest) == result
    assert git(origin, "rev-parse", "HEAD") == git(origin, "rev-parse", result["ref"]) == head
    assert git(origin, "symbolic-ref", "HEAD") == f"refs/heads/{branch}"
    if primary != origin:
        assert git(primary, "rev-parse", "HEAD") == base
    assert git(origin, "show", ":right.txt") == "owner staged content"
    assert right.read_text() == "owner unstaged content\n"
    assert (origin / "notes").read_text() == "owner untracked file\n"
    assert ignored.read_text() == "approved addition\n"
    with pytest.raises(ValueError, match="Target advanced"):
        preview_landing(restarted, sibling, sibling_review)
    landing = landing_progress(restarted)[assignment]
    assert landing["state"] == "integrated" and landing["head"] == head
    row = restarted.worktrees.show(assignment)
    assert (row["head"] != head) == (recovery == "resume-published")


@pytest.mark.parametrize("standalone", [False, True], ids=["tower", "worktree"])
def test_parallel_missions_require_current_reviews_after_the_base_advances(tmp_path, standalone):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    tower = Tower(Worktrees(journal, origin))
    base = git(origin, "rev-parse", "HEAD") if standalone else tower.set_mode(True)["head"]
    preview_merge = partial(preview_landing, standalone=standalone)
    merge = partial(apply_landing, standalone=standalone)
    preview = partial(preview_rebase, standalone=standalone)
    rebase = partial(apply_rebase, standalone=standalone)
    first, approved, first_commit = prepared(tower, tmp_path / "left", "first mission\n", standalone=standalone)
    conflicting_path = tmp_path / "conflict"
    conflict, conflict_review, conflict_head = prepared(tower, conflicting_path, "overlapping mission\n", standalone=standalone)
    second_path = tmp_path / "right"
    second = (tower.worktrees.create(second_path, "main", ["right.txt"]) if standalone
              else tower.assign(second_path, ["right.txt"]))["assignment"]
    (second_path / "right.txt").write_text("second mission\n")
    git(second_path, "add", "right.txt")
    git(second_path, "commit", "-qm", "second mission")
    initial_head = git(second_path, "rev-parse", "HEAD")
    old = tower.worktrees.review(second, base, initial_head, "reviewer", "approve", [])
    tower.worktrees.prepare(second, old["seq"])
    _, accepted = preview_merge(tower, first, approved)
    _, stale = preview_merge(tower, second, old["seq"])
    merge(tower, first, approved, accepted)
    with pytest.raises(ValueError, match="Target advanced"):
        merge(tower, second, old["seq"], stale)
    with pytest.raises(ValueError, match="Target advanced"):
        preview_merge(tower, conflict, conflict_review)
    proposal, pending = preview(tower, conflict)
    assert not pending and proposal["onto"] == first_commit
    result = rebase(tower, conflict, contract_digest(proposal))
    assert result["state"] == "conflict" and result["paths"] == ["left.txt"]
    assert git(conflicting_path, "rev-parse", "HEAD") == conflict_head and not git(conflicting_path, "status", "--porcelain")

    proposal, pending = preview(tower, second)
    assert not pending and proposal["head"] == initial_head
    (second_path / "notes").write_text("uncommitted owner file\n")
    with pytest.raises(ValueError, match="Unretained worktree entry"):
        rebase(tower, second, contract_digest(proposal))
    (second_path / "notes").unlink()
    rebased = rebase(tower, second, contract_digest(proposal))
    assert rebased["state"] == "rebased" and git(second_path, "rev-parse", "HEAD^") == first_commit
    assert git(origin, "rev-parse", rebased["retained"]) == initial_head
    assert git(origin, "rev-parse", "HEAD") == first_commit
    assert rebase(tower, second, contract_digest(proposal)) == rebased
    with pytest.raises(ValueError, match="Assignment head changed"):
        preview_merge(tower, second, old["seq"])
    new = tower.worktrees.review(second, first_commit, rebased["head"], "reviewer", "approve", [])
    tower.worktrees.prepare(second, new["seq"])
    _, accepted = preview_merge(tower, second, new["seq"])
    assert merge(tower, second, new["seq"], accepted)["state"] == "integrated"
    assert (origin / "left.txt").read_text() == "first mission\n"
    assert (origin / "right.txt").read_text() == "second mission\n"
    assert tower.worktrees.show(conflict)["state"] == "ready"


@pytest.mark.parametrize("standalone", [False, True], ids=["tower", "worktree"])
@pytest.mark.parametrize("recovery", ["resume", "abort", "settle"])
def test_tower_rebase_recovers_the_exact_staged_checkout(tmp_path, monkeypatch, standalone, recovery):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    tower = Tower(Worktrees(journal, origin))
    if not standalone:
        tower.set_mode(True)
    preview = partial(preview_rebase, standalone=standalone)
    apply = partial(apply_rebase, standalone=standalone)
    mission = tmp_path / "mission"
    assignment, _, original = prepared(tower, mission, "ready to land\n", standalone=standalone)
    (origin / "right.txt").write_text("new target baseline\n")
    git(origin, "add", "right.txt")
    git(origin, "commit", "-qm", "advance target")
    onto = git(origin, "rev-parse", "HEAD")
    proposal, _ = preview(tower, assignment)
    digest = contract_digest(proposal)
    write_phase = tower_rebase._write_phase

    def interrupt(*args):
        write_phase(*args)
        raise RuntimeError("interrupted before ref publication")

    append = journal.append

    def interrupt_settlement(**event):
        if event["kind"] == "tower.rebase_settled":
            raise RuntimeError("interrupted after ref publication")
        return append(**event)

    with monkeypatch.context() as cut:
        if recovery == "settle":
            cut.setattr(journal, "append", interrupt_settlement)
        else:
            cut.setattr(tower_rebase, "_write_phase", interrupt)
        with pytest.raises(RuntimeError, match=r"interrupted .* ref publication"):
            apply(tower, assignment, digest)
    recorded_head = git(mission, "rev-parse", "HEAD")
    if recovery == "settle":
        assert recorded_head != original
        git(mission, "commit", "--allow-empty", "-qm", "advance the assignment after publication")
    else:
        assert recorded_head == original
    assert (mission / "right.txt").read_text() == "new target baseline\n"

    tower = Tower(Worktrees(journal, origin))
    assert preview(tower, assignment) == (proposal, True)
    if standalone:
        assert tower.worktrees.rebase(assignment)["state"] == "pending"
        with pytest.raises(ValueError, match="/worktree rebase"):
            apply_rebase(tower, assignment, digest)
    else:
        assert tower.status()["assignments"][0]["rebase_pending"]
    with pytest.raises(ValueError, match="pending Tower rebase"):
        tower.worktrees.retirement_candidate(assignment)
    result = apply(tower, assignment, digest, abort=recovery == "abort")
    assert not git(mission, "status", "--porcelain")
    assert git(origin, "rev-parse", "HEAD") == onto
    if recovery == "abort":
        assert result["state"] == "aborted"
        assert git(mission, "rev-parse", "HEAD") == original and (mission / "right.txt").read_text() == "base\n"
        renewed, _ = preview(tower, assignment)
        assert contract_digest(renewed) != digest
    else:
        assert result["state"] == "rebased" and git(mission, "rev-parse", f"{result['head']}^") == onto
        assert (mission / "right.txt").read_text() == "new target baseline\n"
        assert apply(tower, assignment, digest) == result
        if recovery == "settle":
            assert result["head"] == recorded_head and git(mission, "rev-parse", "HEAD") != recorded_head


@pytest.mark.parametrize(("standalone", "direct", "published"), [
    (False, False, False), (True, False, False), (True, True, False), (False, False, True), (True, True, True),
], ids=["tower", "worktree", "worktree-diff", "tower-published", "worktree-published"])
def test_installed_avui_lands_the_prepared_commit_without_a_model_call(tmp_path, monkeypatch, standalone, direct, published):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu-next" if direct or published else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            raise ValueError("Tower integration must use its prepared review receipt")

    model = Model()
    origin = repo(tmp_path / "target")
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        base = git(origin, "rev-parse", "HEAD") if standalone else tower.set_mode(True)["head"]
        assignment, review, head = prepared(tower, tmp_path / "candidate", "landed through AVUI\n",
                                            standalone=standalone, publish=not direct)
        namespace = "worktree" if standalone else "tower"
        if standalone:
            completed = subprocess.run([str(entry), "worktree", "land", assignment, str(review)],
                                       cwd=origin, env=env, capture_output=True, check=True, timeout=30)
            candidate = json.loads(completed.stdout)
            assert candidate["state"] == "preview" and candidate["head"] == head
            digest = candidate["digest"]
        else:
            _, digest = preview_landing(tower, assignment, review)
            with pytest.raises(ValueError, match="Use /tower land"):
                tower.worktrees.land(assignment, review)
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--provider", "deepseek", "--model", fixture.MODEL, "--tui-backend", "avui"]
        later_edit = "an owner's edit after publication\n"
        if published:
            interrupt_landing(tower, assignment, review, digest, "published", standalone=standalone)
            assert git(origin, "rev-parse", "HEAD") == head
            assert not git(origin, "diff", "HEAD", head)
            assert landing_progress(tower)[assignment]["state"] == "pending"
            (origin / "left.txt").write_text(later_edit)
            (tmp_path / "candidate" / "left.txt").write_text("a newer edit in the assignment\n")
        with Peer(command, env, origin, 55, tmp_path / "land.log") as peer:
            peer.terminal(b"Enter sends")
            uses_diff = direct or not standalone or published
            if published:
                path_filter = " --path right.txt" if standalone else ""
                peer.send(f"/worktree diff {assignment}{path_filter}\r".encode())
                peer.terminal(b"Saved worktree candidate")
                peer.terminal(b"No changes in the selected paths" if standalone else b"+landed through AVUI")
                peer.terminal(b"l integrate")
                peer.send(b"l")
                peer.terminal(b"Git published the reviewed commit")
                peer.terminal(b"a records the completed integration")
                assert landing_progress(tower)[assignment]["state"] == "pending"
                peer.send(b"a")
            elif uses_diff:
                peer.send(f"/worktree diff {assignment}\r".encode())
                peer.terminal(b"l integrate")
                peer.send(b"l")
                peer.terminal(b"a integrates the reviewed changes")
                assert git(origin, "rev-parse", "HEAD") == base
                if direct:
                    assert candidate["review_only"] and not tower.worktrees.show(assignment)["prepared"]
                    (origin / "left.txt").write_text("local owner edit\n")
                    peer.send(b"a")
                    peer.terminal(b"Target checkout differs in a reviewed path")
                    assert git(origin, "rev-parse", "HEAD") == base
                    assert (origin / "left.txt").read_text() == "local owner edit\n"
                    (origin / "left.txt").write_text("base\n")
                peer.send(b"a")
            else:
                peer.send(f"/{namespace} land {assignment} {review}\r".encode())
                peer.terminal(digest.encode())
                assert git(origin, "rev-parse", "HEAD") == base
                peer.send(f"/{namespace} land {assignment} {review} --apply {digest}\r".encode())
            peer.terminal(f"Integrated {head}".encode())
            if uses_diff:
                peer.send(b"\x1b")
                peer.terminal(b"l integrate")
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert not model.requests and not model.failures
    if standalone:
        assert not tower.status()["enabled"] and not tower.status()["assignments"]
    if direct:
        assert not tower.worktrees.show(assignment)["prepared"]
    assert git(origin, "rev-parse", "HEAD") == head
    assert landing_progress(tower)[assignment]["state"] == "integrated"
    assert (origin / "left.txt").read_text() == (later_edit if published else "landed through AVUI\n")
