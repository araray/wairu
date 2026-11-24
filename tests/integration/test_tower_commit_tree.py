"""Exercise exact Git tree construction with actual worktree paths and index data."""

import os

import pytest

from tests.integration.test_managed_worktrees import git
from wairu.sessions.journal import SessionJournal
from wairu.sessions.tower_commit_tree import build_tree, check_index_flags, index_matches
from wairu.sessions.worktrees import Worktrees, _check_tree_content, _checkout_content, _git


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_tower_commit_uses_literal_scoped_blobs_and_keeps_the_index(tmp_path, object_format):
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q", "-b", "main", f"--object-format={object_format}")
    git(source, "config", "user.name", "Worktree Fixture")
    git(source, "config", "user.email", "worktree@example.invalid")
    (source / ".gitignore").write_text("*.secret\n")
    (source / ".gitattributes").write_text("*.dat filter=fixture\n")
    (source / "unchanged.txt").write_text("outside scope\n")
    data = source / "data"
    data.mkdir()
    (data / "previous.txt").write_text("delete this\n")
    git(source, "add", ".")
    git(source, "commit", "-qm", "base")
    git(source, "config", "filter.fixture.clean", "exit 88")
    git(source, "config", "filter.fixture.required", "true")
    parent = git(source, "rev-parse", "HEAD")
    target = tmp_path / "writer"
    Worktrees(SessionJournal(tmp_path / "journal"), source).create(target, "refs/heads/main", ["data"])
    (target / "data" / "previous.txt").unlink()
    nested = target / "data" / "nested"
    nested.mkdir()
    payload = nested / "with spaces.dat"
    raw = bytes(range(256)) * 513
    payload.write_bytes(raw)
    payload.chmod(0o755)
    (target / "data" / "shortcut").symlink_to("nested/with spaces.dat")

    outside = target / "unchanged.txt"
    outside.write_text("changed outside scope\n")
    with pytest.raises(ValueError, match="Path outside the assignment"):
        build_tree(target, parent, ["data"], _checkout_content(target))
    outside.write_text("outside scope\n")
    ignored = nested / "ignored.secret"
    ignored.write_text("untracked local note\n")
    with pytest.raises(ValueError, match="includes an ignored path"):
        build_tree(target, parent, ["data"], _checkout_content(target))
    assert ignored.read_text() == "untracked local note\n"
    ignored.unlink()

    with pytest.raises(ValueError, match="differs from the settled worker"):
        build_tree(target, parent, ["data"], "0" * 64)
    tree, changes = build_tree(target, parent, ["data"], _checkout_content(target))
    assert changes == ["data/nested/with spaces.dat", "data/previous.txt", "data/shortcut"]
    assert _git(target, "cat-file", "blob", f"{tree}:data/nested/with spaces.dat").stdout == raw
    assert git(target, "ls-tree", tree, "data/shortcut").startswith("120000 blob ")
    assert git(target, "ls-tree", tree, "data/nested/with spaces.dat").startswith("100755 blob ")
    _check_tree_content(target, tree)
    assert git(target, "rev-parse", "HEAD") == parent
    assert index_matches(target, parent) and not index_matches(target, tree)
    git(target, "update-index", "--skip-worktree", "unchanged.txt")
    with pytest.raises(ValueError, match="skip-worktree"):
        check_index_flags(target)
    assert os.readlink(target / "data" / "shortcut") == "nested/with spaces.dat"
