"""The editable bootstrap can move older checkouts off the retired branch."""

import os
import shutil
import subprocess

import pytest

from scripts.install_next import checkout


@pytest.fixture
def legacy_install(tmp_path, monkeypatch):
    executable = shutil.which("git")
    if not executable:
        pytest.skip("Git is required to exercise the editable bootstrap")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture@example.invalid")

    def git(path, *args):
        return subprocess.run(
            [executable, "-C", str(path), *args], check=True, capture_output=True, text=True,
        ).stdout.strip()

    remote = tmp_path / "source"
    remote.mkdir()
    git(remote, "init", "--initial-branch=main")
    git(remote, "commit", "--allow-empty", "-m", "Original main")
    git(remote, "switch", "-c", "feature/wairu-next")
    git(remote, "commit", "--allow-empty", "-m", "The NEXT history")
    working = tmp_path / "editable checkout"
    git(remote, "clone", "--single-branch", "--branch", "feature/wairu-next", str(remote), str(working))
    url = "https://github.com/araray/wairu.git"
    git(working, "remote", "set-url", "origin", url)
    git(working, "config", f"url.{remote.as_uri()}.insteadOf", url)
    git(remote, "switch", "main")
    git(remote, "merge", "--no-ff", "-m", "Merge NEXT", "feature/wairu-next")
    git(remote, "branch", "-d", "feature/wairu-next")
    return [executable], git, working, remote


@pytest.mark.parametrize("already_has_main", [False, True])
def test_editable_bootstrap_moves_a_merged_next_checkout_to_main(legacy_install, already_has_main):
    command, git, working, remote = legacy_install
    legacy_head = git(working, "rev-parse", "HEAD")
    if already_has_main:
        git(working, "branch", "main", "HEAD^")

    checkout(command, "wairu", "main", working)

    assert git(working, "branch", "--show-current") == "main"
    assert git(working, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")
    assert git(working, "rev-parse", "feature/wairu-next") == legacy_head
    git(remote, "commit", "--allow-empty", "-m", "Follow-up work on main")
    checkout(command, "wairu", "main", working)
    assert git(working, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")


@pytest.mark.parametrize("problem", ["dirty", "next_commit", "main_commit"])
def test_editable_bootstrap_preserves_local_work_on_migration(legacy_install, problem):
    command, git, working, _ = legacy_install
    if problem == "dirty":
        (working / "local.txt").write_text("local work")
    elif problem == "next_commit":
        git(working, "commit", "--allow-empty", "-m", "Local NEXT change")
    else:
        git(working, "switch", "-c", "main", "HEAD^")
        git(working, "commit", "--allow-empty", "-m", "Local main change")
        git(working, "switch", "feature/wairu-next")
    previous_head = git(working, "rev-parse", "HEAD")
    previous_status = git(working, "status", "--porcelain")

    with pytest.raises(ValueError, match="local changes|commits outside"):
        checkout(command, "wairu", "main", working)

    assert git(working, "branch", "--show-current") == "feature/wairu-next"
    assert git(working, "rev-parse", "HEAD") == previous_head
    assert git(working, "status", "--porcelain") == previous_status
