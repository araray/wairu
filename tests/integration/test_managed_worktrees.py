"""Real Git worktrees, durable assignment state and isolation at the CLI boundary."""

import json
import subprocess

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import worktree as commands
from wairu.cli.main import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.worktrees import Worktrees


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args]).decode().strip()


def repo(path):
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.name", "Worktree Fixture")
    git(path, "config", "user.email", "worktree@example.invalid")
    for name in ("left.txt", "right.txt"):
        (path / name).write_text("base\n")
    git(path, "add", ".")
    git(path, "commit", "-qm", "base")
    return path


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "local-state")
    monkeypatch.setattr(commands, "default_journal", lambda: journal)
    monkeypatch.chdir(origin)
    return origin, journal


def call(*args):
    return CliRunner().invoke(app, ["worktree", *map(str, args)])


def command(*args):
    result = call(*args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_two_assignments_keep_the_dirty_origin_and_each_others_files(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    (origin / "left.txt").write_text("owner's staged change\n")
    git(origin, "add", "left.txt")
    (origin / "owner.txt").write_text("untracked\n")
    baseline = git(origin, "status", "--porcelain")
    base = git(origin, "rev-parse", "HEAD")

    assert command("list") == []
    left = command("create", tmp_path / "left branch", "--target", "main", "--owns", "left.txt")
    right = command("create", tmp_path / "right", "--target", "refs/heads/main", "--owns", "right.txt")
    assert left["base"] == right["base"] == base
    assert left["state"] == right["state"] == "ready"
    assert left["origin_dirty"] and left["origin_status_sha256"] == right["origin_status_sha256"]
    assert left["owned_paths"] == ["left.txt"] and right["owned_paths"] == ["right.txt"]
    assert left["branch"] != right["branch"]
    assert git(origin, "status", "--porcelain") == baseline
    assert git(origin, "symbolic-ref", "HEAD") == "refs/heads/main"
    first, second = tmp_path / "left branch", tmp_path / "right"
    (first / "left.txt").write_text("worker left\n")
    (second / "right.txt").write_text("worker right\n")
    assert (first / "right.txt").read_text() == (second / "left.txt").read_text() == "base\n"
    assert not (first / "owner.txt").exists()

    monkeypatch.chdir(second)
    assert command("show", left["assignment"])["dirty"]
    assert {row["assignment"] for row in command("list")} == {left["assignment"], right["assignment"]}
    assert command("retry", left["assignment"])["through_seq"] == 2


def test_reserved_assignment_retries_without_claiming_an_existing_directory(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    path = tmp_path / "reserved"
    worktrees = Worktrees(journal, origin)
    original = worktrees._provision

    def interrupt(manifest):
        real_append = worktrees._append
        with monkeypatch.context() as scoped:
            def one_interrupted_write(saved, tail, name, kind, body):
                if kind == "worktree.ready":
                    raise ValueError("interrupted before the ready record")
                return real_append(saved, tail, name, kind, body)
            scoped.setattr(worktrees, "_append", one_interrupted_write)
            original(manifest)

    monkeypatch.setattr(worktrees, "_provision", interrupt)
    with pytest.raises(ValueError, match="was reserved"):
        worktrees.create(path, "main", [])
    reserved, = command("list")
    assert reserved["state"] == "reserved" and reserved["through_seq"] == 1
    assignment = reserved["assignment"]
    (path / "owner.txt").write_text("preserve this\n")
    result = call("retry", assignment)
    assert result.exit_code != 0 and "pinned base" in result.output
    assert (path / "owner.txt").read_text() == "preserve this\n"
    (path / "owner.txt").unlink()
    assert command("retry", assignment)["state"] == "ready"
    git(origin, "worktree", "remove", str(path))
    assert command("retry", assignment)["state"] == "missing"
    assert not path.exists()


def test_repository_and_path_binding(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    other = repo(tmp_path / "another")
    path = tmp_path / "reserved"
    created = command("create", path, "--target", "main")
    for forbidden in (other, origin / "nested", path / "nested"):
        failure = call("create", forbidden, "--target", "main")
        assert failure.exit_code != 0 and "directory" in failure.output
    assert call("create", tmp_path / "outside", "--target", "main", "--owns", "../anything").exit_code != 0
    monkeypatch.chdir(other)
    assert command("list") == []
    assert "Unknown stream" in call("show", created["assignment"]).output
    monkeypatch.setenv("GIT_DIR", str(origin / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(origin))
    assert command("list") == []


def write_commit(path, filename, content):
    (path / filename).write_text(content)
    git(path, "add", filename)
    git(path, "commit", "-qm", f"edit {filename}")
    return git(path, "rev-parse", "HEAD")


def review(assignment, base, head, decision="approve"):
    return command(
        "review", assignment, "--base", base, "--head", head, "--reviewer", "separate reviewer",
        "--decision", decision, "--check", "fixture verifier passed",
    )


def test_reviewed_handoffs_integrate_two_distinct_changes_after_refresh(workspace, tmp_path):
    origin, _ = workspace
    (origin / "untracked.txt").write_text("keep\n")
    git(origin, "branch", "release")
    integration = tmp_path / "release"
    git(origin, "worktree", "add", str(integration), "release")
    left_path = tmp_path / "left"
    right_path = tmp_path / "right"
    left = command("create", left_path, "--target", "release", "--owns", "left.txt")
    right = command("create", right_path, "--target", "release", "--owns", "right.txt")
    base = left["base"]
    left_head = write_commit(left_path, "left.txt", "reviewed left\n")
    right_head = write_commit(right_path, "right.txt", "reviewed right\n")
    first = review(left["assignment"], base, left_head)
    second = review(right["assignment"], base, right_head)
    assert first["checks"] == ["fixture verifier passed"]
    assert review(left["assignment"], base, left_head) == first

    prepared = command("prepare", left["assignment"], "--review", first["seq"])
    assert prepared["head"] == left_head
    assert git(integration, "rev-parse", "HEAD") == base
    git(integration, "merge", "--ff-only", prepared["branch"])
    assert git(integration, "rev-parse", "HEAD") == left_head
    denied = call("prepare", right["assignment"], "--review", second["seq"])
    assert denied.exit_code != 0 and "Target advanced" in denied.output
    assert git(right_path, "rev-parse", "HEAD") == right_head
    assert command("prepare", left["assignment"], "--review", first["seq"]) == prepared

    git(right_path, "rebase", "release")
    new_right_head = git(right_path, "rev-parse", "HEAD")
    renewed = review(right["assignment"], left_head, new_right_head)
    handoff = command("prepare", right["assignment"], "--review", renewed["seq"])
    git(integration, "merge", "--ff-only", handoff["branch"])
    assert (integration / "left.txt").read_text() == "reviewed left\n"
    assert (integration / "right.txt").read_text() == "reviewed right\n"
    assert git(origin, "rev-parse", "HEAD") == base
    assert git(origin, "status", "--porcelain") == "?? untracked.txt"
    assert command("show", right["assignment"])["reviews"] == [second, renewed]


def test_review_fences_scope_head_and_supersession(workspace, tmp_path):
    path = tmp_path / "owned"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "first\n")
    first = review(aid, base, head)
    review(aid, base, head, "changes-requested")
    superseded = call("prepare", aid, "--review", first["seq"])
    assert superseded.exit_code != 0 and "superseded" in superseded.output
    approved = review(aid, base, head)
    next_head = write_commit(path, "right.txt", "outside the assignment\n")
    changed = call("prepare", aid, "--review", approved["seq"])
    assert changed.exit_code != 0 and "Assignment head changed" in changed.output
    escaped = call(
        "review", aid, "--base", base, "--head", next_head, "--reviewer", "reviewer",
        "--decision", "approve",
    )
    assert escaped.exit_code != 0 and "outside the assignment" in escaped.output
    reverted = write_commit(path, "right.txt", "base\n")
    assert git(path, "diff", "--name-only", base, reverted) == "left.txt"
    retained = call(
        "review", aid, "--base", base, "--head", reverted, "--reviewer", "reviewer",
        "--decision", "approve",
    )
    assert retained.exit_code != 0 and "outside the assignment" in retained.output
    assert command("show", aid)["prepared"] == []


def test_rebase_conflict_keeps_both_worktrees_and_pinned_heads(workspace, tmp_path):
    origin, _ = workspace
    path = tmp_path / "conflict"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "worker\n")
    approved = review(aid, base, head)
    current = write_commit(origin, "left.txt", "owner\n")
    rebase = subprocess.run(["git", "-C", str(path), "rebase", "main"], capture_output=True)
    assert rebase.returncode != 0 and b"CONFLICT" in rebase.stdout
    state = command("show", aid)
    assert state["state"] == "rebasing" and state["dirty"]
    assert state["base"] == base and state["target_head"] == current
    assert state["reviews"] == [approved]
    assert "<<<<<<<" in (path / "left.txt").read_text()
    assert (origin / "left.txt").read_text() == "owner\n"
    assert call("prepare", aid, "--review", approved["seq"]).exit_code != 0
    git(path, "rebase", "--abort")
    assert command("show", aid)["head"] == head


def test_prepare_checks_git_refs_atomically_and_recovers_a_committed_publication(
    workspace, tmp_path, monkeypatch,
):
    origin, journal = workspace
    path = tmp_path / "publish"
    git(origin, "branch", "target")
    assignment = command("create", path, "--target", "target")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "approved\n")
    approved = review(aid, base, head)
    worktrees = Worktrees(journal, origin)
    new_target = write_commit(origin, "right.txt", "target raced\n")
    transaction = worktrees._transaction

    def race(*commands):
        git(origin, "update-ref", "refs/heads/target", new_target, base)
        transaction(*commands)

    with monkeypatch.context() as scoped:
        scoped.setattr(worktrees, "_transaction", race)
        with pytest.raises(ValueError, match="update-ref failed"):
            worktrees.prepare(aid, approved["seq"])
    assert command("show", aid)["prepared"] == []
    assert not git(origin, "branch", "--list", "wairu/reviewed/*")
    git(origin, "update-ref", "refs/heads/target", base, new_target)

    def interrupted(*args):
        raise ValueError("interrupted before journal publication")

    with monkeypatch.context() as scoped:
        scoped.setattr(worktrees, "_append", interrupted)
        with pytest.raises(ValueError, match="interrupted before journal"):
            worktrees.prepare(aid, approved["seq"])
    git(origin, "update-ref", "refs/heads/target", new_target, base)
    monkeypatch.chdir(path)
    restored = command("prepare", aid, "--review", approved["seq"])
    assert restored["head"] == head
    assert git(origin, "rev-parse", restored["branch"]) == head
    assert git(origin, "rev-parse", "refs/heads/target") == new_target
    assert command("show", aid)["prepared"] == [restored]
