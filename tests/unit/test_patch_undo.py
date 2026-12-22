"""Check grouped undo persistence, creation modes and retry after a hard cut."""

import os
import subprocess
import sys
from threading import Event
from uuid import uuid4

import pytest

from wairu.plugins.patch_files import observe_write_images, prepare_files, write_revision
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.journal import SessionJournal
from wairu.sessions.patch_undo import PatchUndo
from wairu.sessions.undo import UndoManager


@pytest.fixture
def history(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    journal = SessionJournal(tmp_path / "journal")

    def resolve(path, *, write):
        return resolve_workspace_path(path, [str(root)])

    return PatchUndo(journal, root), UndoManager(root, journal=journal), resolve


def replacement(target, old, new):
    return {"path": str(target), "expected_revision": byte_revision(target.read_bytes()),
            "edits": [{"old": old, "new": new}]}


def test_conflicting_creation_mode_blocks_group_and_preserves_mixed_undo_order(history):
    store, undo, resolve = history
    old, created, other = (undo.workspace / name for name in ("old", "new", "other"))
    old.write_bytes(b"old\r\n")
    old.chmod(0o750)
    other.write_text("zero")
    undo.record("write_file", str(other))
    other.write_text("one")
    plan = prepare_files([replacement(old, "old", "patched"),
                          {"path": str(created), "expected_revision": "absent", "content": ""}], resolve)
    assert store.apply(plan, uuid4().hex, resolve, Event())["status"] == "applied"
    undo.record("write_file", str(other))
    other.write_text("two")
    assert undo.undo_last(resolve_patch=resolve).path == str(other)
    assert other.read_text() == "one"

    original_mode = created.stat().st_mode & 0o777
    created.chmod(original_mode ^ 0o100)
    conflict = undo.undo_last(resolve_patch=resolve)
    assert not conflict.ok and "Remove empty file new" in conflict.diff
    assert created.exists() and old.read_bytes() == b"patched\r\n"
    created.chmod(original_mode)

    assert undo.undo_last(resolve_patch=resolve).ok
    assert not created.exists() and old.read_bytes() == b"old\r\n" and old.stat().st_mode & 0o777 == 0o750
    assert undo.undo_last(resolve_patch=resolve).path == str(other)
    assert other.read_text() == "zero"


def test_patch_without_durable_images_changes_no_files(history, monkeypatch):
    store, undo, resolve = history
    path = undo.workspace / "one"
    path.write_text("old")
    plan = prepare_files([replacement(path, "old", "patched")], resolve)

    def unavailable(*args, **kwargs):
        raise OSError("undo storage unavailable")

    monkeypatch.setattr(store, "record", unavailable)
    payload = store.apply(plan, uuid4().hex, resolve, Event())
    assert payload["status"] == "stopped" and "undo storage unavailable" in payload["error"]
    assert path.read_text() == "old" and not store.latest()


def test_repair_restoration_resumes_after_source_images_are_removed(history, monkeypatch):
    from wairu.plugins.patch_files import _Target
    from wairu.sessions import repair_restore

    store, undo, resolve = history
    first, second = (undo.workspace / name for name in ("first", "second"))
    first.write_bytes(b"original\r\n")
    second.write_bytes(b"other\r\n")
    untouched = undo.workspace / "untouched"
    untouched.write_text("developer work")
    token = uuid4().hex
    edits = prepare_files([replacement(first, "original", "modified"), replacement(second, "other", "later")], resolve)
    assert store.apply(edits, token, resolve, Event())["status"] == "applied"

    reference = {"turn_id": "a" * 32, "result_at": 3, "passed": 9, "failed": 1}
    source = {"turn_id": "b" * 32, "closed_at": 7, "check_result_at": 6}
    proof = {"token": token, "files": [edit.receipt() for edit in edits]}
    receipt = {"turn": source["turn_id"], "operation": 1, "effect": 4, "result": 5, "tool": "patch_files"}
    monkeypatch.setattr(repair_restore, "_recorded_restoration", lambda *args: (source, reference, [(proof, receipt)]))
    restore = lambda **options: repair_restore.restore_repair_files(store.journal, undo.workspace, source["turn_id"], **options)
    preview = restore()
    assert preview["state"] == "ready"
    install = _Target.install

    def interrupt(self, staged, edit):
        if self.path == second:
            raise OSError("interrupted publication")
        return install(self, staged, edit)

    with monkeypatch.context() as patch:
        patch.setattr(_Target, "install", interrupt)
        result = restore(expected=preview["digest"])
    assert result["state"] == "stopped" and first.read_bytes() == b"original\r\n"
    assert second.read_bytes() == b"later\r\n"
    store.discard(token)
    assert restore()["state"] == "resume" and restore()["digest"] == preview["digest"]
    assert restore(expected=preview["digest"])["state"] == "applied"
    assert second.read_bytes() == b"other\r\n" and untouched.read_text() == "developer work"
    assert restore(expected=preview["digest"])["state"] == "applied"
    assert undo.undo_last(resolve_patch=resolve).ok
    assert first.read_bytes() == b"modified\r\n" and second.read_bytes() == b"later\r\n"


def test_whole_turn_undo_refuses_an_untracked_intermediate_write(history, monkeypatch):
    from wairu.sessions import settled_turn_undo

    store, undo, resolve = history
    target = undo.workspace / "changed.txt"
    target.write_text("original")
    turn = uuid4().hex
    receipts = []
    for operation, previous, updated in ((1, "original", "first"), (2, "external edit", "last")):
        token = uuid4().hex
        plan = prepare_files([replacement(target, previous, updated)], resolve)
        assert store.apply(plan, token, resolve, Event())["status"] == "applied"
        receipts.append(({"token": token, "files": [edit.receipt() for edit in plan]},
                         {"turn": turn, "operation": operation, "effect": operation * 2,
                          "result": operation * 2 + 1, "tool": "patch_files"}))
        if operation == 1:
            target.write_text("external edit")
    monkeypatch.setattr(settled_turn_undo, "_settled_patches", lambda *_: receipts)
    with pytest.raises(ValueError, match="intervening write"):
        settled_turn_undo.undo_settled_turn(store.journal, undo.workspace, turn, expected=None,
                                          resolve_tool=lambda _: resolve)
    assert target.read_text() == "last"


def test_native_write_undo_checks_the_installed_creation_mode(history):
    store, undo, resolve = history
    path = undo.workspace / "new"
    token = uuid4().hex
    with observe_write_images(lambda image: store.record(token, (image,), tool="write_file")):
        write_revision(path, b"new\r\n", "absent")

    original_mode = path.stat().st_mode & 0o777
    path.chmod(original_mode ^ 0o100)
    assert not undo.undo_last(resolve_patch=resolve).ok

    def resolve_single(tool):
        assert tool == "write_file"
        return resolve

    assert not undo.undo_last(resolve_single=resolve_single).ok
    assert path.read_bytes() == b"new\r\n"
    path.chmod(original_mode)
    result = undo.undo_last(resolve_single=resolve_single)
    assert result.ok and result.tool == "write_file" and result.action == "deleted"
    assert not path.exists()


def test_reverses_previous_group_image_format(history):
    store, undo, resolve = history
    old = undo.workspace / "old"
    new = undo.workspace / "new"
    old.write_bytes(b"edited\r\n")
    old.chmod(0o751)
    new.write_bytes(b"")
    new.chmod(0o600)
    token = uuid4().hex
    with store.journal.transaction(write=True) as db:
        db.execute("CREATE TABLE patch_undo_groups(token TEXT PRIMARY KEY, workspace TEXT, recorded_ns INTEGER)")
        db.execute("""CREATE TABLE patch_undo_files(
            token TEXT REFERENCES patch_undo_groups(token) ON DELETE CASCADE, ordinal INTEGER,
            path TEXT, pre_image BLOB, post_image BLOB NOT NULL, post_mode INTEGER NOT NULL
        )""")
        db.execute("INSERT INTO patch_undo_groups VALUES (?, ?, 1)", (token, str(undo.workspace)))
        db.executemany("INSERT INTO patch_undo_files VALUES (?, ?, ?, ?, ?, ?)", [
            (token, 0, str(old), b"old\r\n", b"edited\r\n", 0o751),
            (token, 1, str(new), None, b"", 0o600),
        ])
    assert undo.undo_last(resolve_patch=resolve).ok and not store.latest()
    assert old.read_bytes() == b"old\r\n" and old.stat().st_mode & 0o777 == 0o751
    assert not new.exists()


def test_reverse_move_rechecks_restored_source_before_removing_destination(history, monkeypatch):
    from wairu.plugins.patch_files import _Target

    store, undo, resolve = history
    source, destination = undo.workspace / "source", undo.workspace / "dest"
    source.write_bytes(b"original\r\n")
    plan = prepare_files([{"path": str(source), "move_to": str(destination),
                          "expected_revision": byte_revision(source.read_bytes())}], resolve)
    assert store.apply(plan, uuid4().hex, resolve, Event())["status"] == "applied"

    install = _Target.install

    def edit_restored_source(self, staged, edit):
        install(self, staged, edit)
        if self.path == source:
            source.write_bytes(b"operator edit\r\n")

    monkeypatch.setattr(_Target, "install", edit_restored_source)
    result = undo.undo_last(resolve_patch=resolve)
    assert not result.ok and "Move dest to source" in result.diff
    assert source.read_bytes() == b"operator edit\r\n"
    assert destination.read_bytes() == b"original\r\n"
    source.write_bytes(b"original\r\n")
    assert undo.undo_last(resolve_patch=resolve).ok and not destination.exists()


def test_selected_undo_of_partial_move_checks_but_does_not_rewrite_source(history, monkeypatch):
    from wairu.plugins.patch_files import _Target

    store, undo, resolve = history
    source, destination = undo.workspace / "source", undo.workspace / "dest"
    source.write_bytes(b"original\r\n")
    plan = prepare_files([{"path": str(source), "move_to": str(destination),
                          "expected_revision": byte_revision(source.read_bytes())}], resolve)
    token = uuid4().hex
    install = _Target.install

    def interrupt(self, staged, edit):
        if self.path == source:
            raise OSError("stopped before deleting the source")
        return install(self, staged, edit)

    with monkeypatch.context() as patch:
        patch.setattr(_Target, "install", interrupt)
        stopped = store.apply(plan, token, resolve, Event())
    assert stopped["status"] == "stopped"
    assert [row["state"] for row in stopped["files"]] == ["after", "before"]
    inverse = store.inverse_plan(token, resolve, approved=[edit.receipt() for edit in plan], applied_paths=[str(destination)])
    source.write_bytes(b"unrelated human change\r\n")
    assert store.reverse(token, resolve, plan=inverse)[1]["status"] == "stopped"
    assert destination.read_bytes() == b"original\r\n" and source.read_bytes() == b"unrelated human change\r\n"
    source.write_bytes(b"original\r\n")
    unchanged = source.stat().st_mtime_ns
    assert store.reverse(token, resolve, plan=inverse)[1]["status"] == "applied"
    assert not destination.exists() and source.stat().st_mtime_ns == unchanged


@pytest.mark.parametrize("interrupted", [False, True], ids=["recorded-removal", "missing-removal-receipt"])
def test_absence_requires_a_publication_receipt(history, monkeypatch, interrupted):
    from wairu.plugins.patch_files import _Target
    from wairu.sessions.batch_patch import patch_execution_proof

    store, undo, resolve = history
    target = undo.workspace / "removed.txt"
    target.write_bytes(b"original")
    plan = prepare_files([{"path": str(target), "expected_revision": byte_revision(b"original"), "delete": True}], resolve)
    proof = patch_execution_proof(uuid4().hex, [edit.receipt() for edit in plan])
    install = _Target.install

    def cut_before_receipt(self, stage, edit):
        install(self, stage, edit)
        raise OSError("Stopped before recording removal")

    if interrupted:
        monkeypatch.setattr(_Target, "install", cut_before_receipt)
    outcome = store.apply(plan, proof["token"], resolve, Event())
    state = "diverged" if interrupted else "after"
    assert not target.exists() and outcome["files"][0]["state"] == state
    assert store.observe(proof, resolve)[0]["state"] == state
    store.discard(proof["token"])
    assert store.observe(proof, resolve)[0]["state"] == "diverged"


@pytest.mark.skipif(os.name != "posix", reason="exercise a hard stop on a POSIX workspace")
def test_repeat_after_process_exits_during_reverse_install(history):
    store, undo, resolve = history
    first, second = (undo.workspace / name for name in ("first", "second"))
    for path in (first, second):
        path.write_text("original")
    plan = prepare_files([replacement(path, "original", "patched") for path in (first, second)], resolve)
    assert store.apply(plan, uuid4().hex, resolve, Event())["status"] == "applied"

    cut = """
import os
import sys
from pathlib import Path
from wairu.plugins.patch_files import _Target
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.journal import SessionJournal
from wairu.sessions.undo import UndoManager

root, journal = map(Path, sys.argv[1:])
install = _Target.install
def exit_after_install(self, staged, edit):
    install(self, staged, edit)
    os._exit(47)
_Target.install = exit_after_install
UndoManager(root, journal=SessionJournal(journal)).undo_last(
    resolve_patch=lambda path, *, write: resolve_workspace_path(path, [str(root)]))
"""
    proc = subprocess.run([sys.executable, "-c", cut, str(undo.workspace), str(store.journal.path.parent)],
                          capture_output=True, timeout=15)
    assert proc.returncode == 47, proc.stderr.decode()
    assert first.read_text() == "original" and second.read_text() == "patched"
    assert len(list(undo.workspace.glob(".wairu-patch-*"))) == 1
    assert undo.undo_last(resolve_patch=resolve).ok
    assert first.read_text() == second.read_text() == "original"
    assert not list(undo.workspace.glob(".wairu-patch-*")) and not store.latest()
