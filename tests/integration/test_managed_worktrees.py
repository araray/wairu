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
