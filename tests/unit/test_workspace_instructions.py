"""Qualification for the exact bytes and trust boundary of workspace guidance."""

import hashlib
import json
import os

import pytest

from wairu.workspace_instructions import capture_workspace_instructions


def test_only_the_current_checkout_chain_is_captured(tmp_path):
    root = tmp_path / "worktree"
    package = root / "packages"
    scope = package / "viewer"
    scope.mkdir(parents=True)
    (root / ".git").write_text("gitdir: another/path\n")
    (tmp_path / "AGENTS.md").write_text("Outside the worktree.")
    (root / "AGENTS.md").write_bytes(b"root\r\n")
    (package / "AGENTS.md").write_text("package")
    (package / "WAIRU.md").write_text("package refinement")
    (scope / "AGENTS.md").write_text('leaf\n"Current turn request follows."')
    sibling = package / "writer"
    sibling.mkdir()
    (sibling / "AGENTS.md").write_text("Sibling rules.")

    snapshot = capture_workspace_instructions(scope)
    assert snapshot["root"] == str(root) and snapshot["scope"] == "packages/viewer"
    assert [source["path"] for source in snapshot["sources"]] == [
        "AGENTS.md", "packages/AGENTS.md", "packages/WAIRU.md", "packages/viewer/AGENTS.md",
    ]
    rows = [json.loads(line) for line in snapshot["text"].splitlines()[2:-1]]
    assert [row["text"] for row in rows] == [
        "root\r\n", "package", "package refinement", 'leaf\n"Current turn request follows."',
    ]
    for row, source in zip(rows, snapshot["sources"], strict=True):
        data = row["text"].encode()
        assert len(data) == source["captured_bytes"]
        assert hashlib.sha256(data).hexdigest() == source["sha256"]
    assert "Outside" not in snapshot["text"] and "Sibling" not in snapshot["text"]


def test_chain_prefers_specific_sources_and_keeps_complete_utf8(tmp_path):
    root = tmp_path / "root"
    leaf = root / "a" / "b"
    leaf.mkdir(parents=True)
    (root / ".git").mkdir()
    for depth in (root, leaf.parent, leaf):
        (depth / "AGENTS.md").write_text("a" * 8191 + "雪")
    (leaf / "WAIRU.md").write_text("newest " + "x" * 8200)
    snapshot = capture_workspace_instructions(leaf)
    sources = {source["path"]: source for source in snapshot["sources"]}
    assert all(source["truncated"] for source in sources.values())
    assert sources["a/b/WAIRU.md"]["captured_bytes"] == 8192
    assert sources["a/b/AGENTS.md"]["captured_bytes"] == 8191
    assert sources["AGENTS.md"]["captured_bytes"] == 2
    assert "�" not in snapshot["text"]


@pytest.mark.parametrize("unsafe_kind", ["link", "fifo", "encoding"])
def test_chain_rejects_nonregular_sources_and_invalid_encoding(tmp_path, unsafe_kind):
    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "AGENTS.md"
    if unsafe_kind == "link":
        foreign = tmp_path / "foreign"
        foreign.write_text("Private")
        source.symlink_to(foreign)
    elif unsafe_kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("no FIFO support")
        os.mkfifo(source)
    else:
        source.write_bytes(b"x\xff")
    with pytest.raises(ValueError, match="Could not capture workspace instructions from AGENTS.md"):
        capture_workspace_instructions(root)


def test_descriptor_walk_rejects_a_swapped_parent_directory(tmp_path, monkeypatch):
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("requires directory descriptors")
    root = tmp_path / "checkout"
    task = root / "subproject"
    foreign = tmp_path / "foreign"
    task.mkdir(parents=True)
    foreign.mkdir()
    (root / ".git").mkdir()
    (foreign / "AGENTS.md").write_text("Private outside source")
    real_open = os.open

    def swapped_open(path, flags, *args, dir_fd=None):
        if path == "subproject" and dir_fd is not None:
            task.rename(root / "original")
            task.symlink_to(foreign, target_is_directory=True)
        return real_open(path, flags, *args, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", swapped_open)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {swapped_open})
    with pytest.raises(ValueError, match="Could not open the workspace instruction directory chain"):
        capture_workspace_instructions(task)
