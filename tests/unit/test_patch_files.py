from threading import Event

import pytest

from wairu.plugins import patch_files
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.batch_patch import BatchPatch, valid_patch_proof
from wairu.sessions.mutation_preview import workspace_patch_diff

TOKEN = "a" * 32


def observed(path, current, replacement):
    return {"path": str(path), "expected_revision": byte_revision(path.read_bytes()),
            "edits": [{"old": current, "new": replacement}]}


@pytest.fixture
def resolve(tmp_path):
    return lambda path, *, write: resolve_workspace_path(path, [str(tmp_path)])


def test_group_stages_existing_and_new_content_with_exact_bytes_and_modes(tmp_path, resolve):
    old = tmp_path / "script"
    new = tmp_path / "created"
    old.write_bytes(b"\xef\xbb\xbfheader\r\nreplace\r\nleave\n")
    old.chmod(0o751)
    plan = patch_files.prepare_files([
        observed(old, "replace\n", "line 1\nline 2\n"),
        {"path": str(new), "expected_revision": "absent", "content": "new\n"},
    ], resolve)
    assert old.read_bytes() == b"\xef\xbb\xbfheader\r\nreplace\r\nleave\n" and not new.exists()
    result = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert result["status"] == "applied" and [entry["state"] for entry in result["files"]] == ["after", "after"]
    assert old.read_bytes() == b"\xef\xbb\xbfheader\r\nline 1\r\nline 2\r\nleave\n"
    assert old.stat().st_mode & 0o777 == 0o751
    assert new.read_text() == "new\n"
    assert not list(tmp_path.glob(".wairu-patch-*"))


def test_all_files_must_still_match_before_the_first_install(tmp_path, resolve):
    first, second = (tmp_path / name for name in ("first", "second"))
    first.write_text("original")
    second.write_text("original")
    plan = patch_files.prepare_files([observed(p, "original", "new") for p in (first, second)], resolve)
    second.write_text("user edit")
    result = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert result["status"] == "stopped"
    assert [entry["state"] for entry in result["files"]] == ["before", "diverged"]
    assert first.read_text() == "original" and second.read_text() == "user edit"
    assert not list(tmp_path.glob(".wairu-patch-*"))


def test_group_reports_partial_install_and_keeps_changed_sibling(tmp_path, resolve, monkeypatch):
    first, second = (tmp_path / name for name in ("first", "second"))
    first.write_text("original")
    second.write_text("original")
    plan = patch_files.prepare_files([observed(p, "original", "new") for p in (first, second)], resolve)
    install = patch_files._Target.install

    def concurrent_change(self, name, edit):
        install(self, name, edit)
        if self.path == first:
            second.write_text("user edit")

    monkeypatch.setattr(patch_files._Target, "install", concurrent_change)
    result = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert result["status"] == "stopped" and [entry["state"] for entry in result["files"]] == ["after", "diverged"]
    assert first.read_text() == "new" and second.read_text() == "user edit"


def test_changed_staged_bytes_cannot_be_installed(tmp_path, resolve, monkeypatch):
    target = tmp_path / "file"
    target.write_text("original")
    plan = patch_files.prepare_files([observed(target, "original", "new")], resolve)
    stage = patch_files._Target.stage

    def changed_stage(self, name, edit, cleanup):
        stage(self, name, edit, cleanup)
        (tmp_path / name).write_text("unreviewed text")

    monkeypatch.setattr(patch_files._Target, "stage", changed_stage)
    payload = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert payload["status"] == "stopped" and "Staged patch image changed" in payload["error"]
    assert target.read_text() == "original"


def test_preflight_rejects_failed_hunks_duplicate_targets_and_aliases(tmp_path, resolve):
    first = tmp_path / "first"
    first.write_text("one one")
    alias = tmp_path / "alias"
    alias.symlink_to(first)
    one = observed(first, "one one", "two")
    with pytest.raises(ValueError, match="not unique"):
        patch_files.prepare_files([observed(first, "one", "two")], resolve)
    with pytest.raises(ValueError, match="Duplicate patch target"):
        patch_files.prepare_files([one, one], resolve)
    with pytest.raises(ValueError, match="symbolic links"):
        patch_files.prepare_files([{**one, "path": str(alias)}], resolve)
    assert first.read_text() == "one one"


async def test_unbound_native_handler_does_not_accept_a_patch():
    with pytest.raises(ValueError, match="requires the recorded workspace approval"):
        await BatchPatch(None, None).definition().handler(files=[])


def test_large_pure_move_has_a_short_review_and_binds_both_paths(tmp_path, resolve):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(b"\xef\xbb\xbf" + b"line\r\n" * 20_000)
    source.chmod(0o751)
    plan = patch_files.prepare_files([{"path": str(source), "expected_revision": byte_revision(source.read_bytes()),
                                      "move_to": str(destination)}], resolve)
    assert workspace_patch_diff(plan, tmp_path) == "Move source to destination\n"
    manifest = [edit.receipt() for edit in plan]
    assert valid_patch_proof({"token": TOKEN, "files": manifest})
    assert not valid_patch_proof({"token": TOKEN, "files": manifest[::-1]})
    assert not valid_patch_proof({"token": TOKEN, "files": [{**manifest[0], "post_mode": 0o644}, manifest[1]]})

    outcome = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert outcome["status"] == "applied" and not source.exists()
    assert destination.read_bytes() == b"\xef\xbb\xbf" + b"line\r\n" * 20_000
    assert destination.stat().st_mode & 0o777 == 0o751


@pytest.mark.parametrize("change", ["content", "mode"])
def test_move_keeps_source_if_installed_destination_changes(tmp_path, resolve, monkeypatch, change):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_text("old")
    source.chmod(0o700)
    plan = patch_files.prepare_files([{**observed(source, "old", "new"), "move_to": str(destination)}], resolve)
    install = patch_files._Target.install

    def interfere(self, staged, edit):
        install(self, staged, edit)
        if self.path == destination:
            if change == "content":
                destination.write_text("independent edit")
            else:
                destination.chmod(0o744)

    monkeypatch.setattr(patch_files._Target, "install", interfere)
    result = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert result["status"] == "stopped" and "Move destination changed" in result["error"]
    assert [row["state"] for row in result["files"]] == ["diverged", "before"]
    assert source.read_text() == "old" and destination.exists()


def test_move_destination_collision_blocks_entire_patch(tmp_path, resolve):
    source, destination, victim = (tmp_path / name for name in ("source", "destination", "victim"))
    source.write_text("old")
    victim.write_text("keep")
    operations = [
        {"path": str(victim), "expected_revision": byte_revision(b"keep"), "delete": True},
        {"path": str(source), "expected_revision": byte_revision(b"old"), "move_to": str(destination)},
    ]
    plan = patch_files.prepare_files(operations, resolve)
    destination.write_text("operator created")
    with pytest.raises(ValueError, match="Stale file revision"):
        patch_files.prepare_files(operations, resolve)
    outcome = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert outcome["status"] == "stopped" and victim.read_text() == "keep"
    assert source.read_text() == "old" and destination.read_text() == "operator created"
