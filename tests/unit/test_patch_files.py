import errno
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from wairu.plugins import patch_files
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import open_canonical_directory, resolve_workspace_path
from wairu.sessions.batch_patch import BatchPatch, valid_patch_proof
from wairu.sessions.mutation_preview import workspace_patch_diff

TOKEN = "a" * 32


def observed(path, current, replacement):
    return {"path": str(path), "expected_revision": byte_revision(path.read_bytes()),
            "edits": [{"old": current, "new": replacement}]}


@pytest.fixture
def resolve(tmp_path):
    return lambda path, *, write: resolve_workspace_path(path, [str(tmp_path)])


def test_batch_and_pinned_writer_keep_canonical_receipts_for_bare_digest(tmp_path, resolve):
    target = tmp_path / "document"
    target.write_bytes(b"old")
    before = byte_revision(b"old")
    digest = before.removeprefix("sha256:")
    operand = {**observed(target, "old", "new"), "expected_revision": digest}
    [plan] = patch_files.prepare_files([operand], resolve)
    assert plan.receipt()["before"] == before
    assert patch_files.write_revision(target, b"new", digest) == byte_revision(b"new")
    with pytest.raises(patch_files.StalePatchTarget, match="Stale file revision"):
        patch_files.write_revision(target, b"different", digest)
    assert target.read_bytes() == b"new"


def test_revisioned_line_patch_uses_numbered_preimage_and_preserves_boundaries(tmp_path, resolve):
    target = tmp_path / "mixed.txt"
    original = "\ufeffalpha\r\nrepeat\r\nspacer\u2028repeat\nomega".encode()
    target.write_bytes(original)
    spec = {"path": str(target), "expected_revision": byte_revision(original), "line_edits": [
        {"start_line": 4, "end_line": 4, "lines": ["only this occurrence", "added"]},
        {"start_line": 1, "end_line": 1, "lines": ["heading"]},
        {"start_line": 3, "end_line": 3, "lines": []},
        {"start_line": 5, "end_line": 5, "lines": ["tail", "unterminated"]},
    ]}
    [edit] = patch_files.prepare_files([spec], resolve, line_edits=True)
    expected = "\ufeffheading\r\nrepeat\r\nonly this occurrence\nadded\ntail\nunterminated".encode()
    assert edit.before == original and edit.after == expected
    assert edit.receipt()["after"] == byte_revision(expected)
    assert target.read_bytes() == original


@pytest.mark.parametrize(("problem", "reason"), [
    ("disabled", "Patch entry requires"), ("overlap", "ranges overlap"),
    ("missing revision", "exact expected_revision"), ("stale", "Stale file revision"),
    ("mixed", "Use either edits or line_edits"), ("invalid separator", "without a line separator"),
    ("out of bounds", "inclusive range"), ("boolean line", "inclusive range"),
])
def test_revisioned_line_patch_refuses_invalid_groups_before_any_change(tmp_path, resolve, problem, reason):
    first, target = tmp_path / "first", tmp_path / "target"
    first.write_bytes(b"unchanged\n")
    original = b"one\nrepeat\nthree\n"
    target.write_bytes(original)
    line_edit = {"start_line": 2, "end_line": 2, "lines": ["changed"]}
    spec = {"path": str(target), "expected_revision": byte_revision(original), "line_edits": [line_edit]}
    if problem == "overlap":
        spec["line_edits"].append({"start_line": 2, "end_line": 3, "lines": ["other"]})
    elif problem == "missing revision":
        del spec["expected_revision"]
    elif problem == "stale":
        spec["expected_revision"] = byte_revision(b"previous revision\n")
    elif problem == "mixed":
        spec["edits"] = [{"old": "one", "new": "other"}]
    elif problem == "invalid separator":
        line_edit["lines"] = ["one\u2028two"]
    elif problem == "out of bounds":
        line_edit["end_line"] = 4
    elif problem == "boolean line":
        line_edit["start_line"] = True
    with pytest.raises(ValueError, match=reason):
        patch_files.prepare_files([observed(first, "unchanged", "candidate"), spec], resolve,
                                  line_edits=problem != "disabled")
    assert first.read_bytes() == b"unchanged\n"
    assert target.read_bytes() == original


def test_pinned_write_replaces_complete_image_and_preserves_metadata(tmp_path):
    target = tmp_path / "document"
    original = b"old\n" * (patch_files.MAX_BYTES // 4 + 1)
    target.write_bytes(original)
    target.chmod(0o640)
    previous = target.stat()
    has_attribute = False
    if hasattr(os, "setxattr"):
        try:
            os.setxattr(target, "user.wairu_test", b"keep")
            has_attribute = True
        except OSError as exc:
            if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise

    with target.open("rb") as reader:
        actual = patch_files.write_revision(target, b"new\n", byte_revision(original))
        assert reader.read() == original
    assert actual == byte_revision(b"new\n")
    assert target.read_bytes() == b"new\n"
    current = target.stat()
    assert (current.st_mode, current.st_uid, current.st_gid) == (
        previous.st_mode, previous.st_uid, previous.st_gid,
    )
    if has_attribute:
        assert os.getxattr(target, "user.wairu_test") == b"keep"
    assert not list(tmp_path.glob(".wairu-patch-*"))


def test_pinned_write_keeps_external_change_made_while_staging(tmp_path, monkeypatch):
    target = tmp_path / "document"
    target.write_bytes(b"original")
    stage = patch_files._Target.stage_bytes

    def stage_with_edit(self, *args, **kwargs):
        mode = stage(self, *args, **kwargs)
        target.write_bytes(b"new user content")
        return mode

    monkeypatch.setattr(patch_files._Target, "stage_bytes", stage_with_edit)
    with pytest.raises(ValueError, match="file changed"):
        patch_files.write_revision(target, b"proposed", byte_revision(b"original"))
    assert target.read_bytes() == b"new user content"
    assert not list(tmp_path.glob(".wairu-patch-*"))


def test_pinned_creation_does_not_overwrite_a_competing_file(tmp_path, monkeypatch):
    target = tmp_path / "new-directory" / "nested" / "document"
    publish = patch_files._Target.publish

    def publish_with_competitor(self, staged, *, create):
        target.write_bytes(b"competing content")
        publish(self, staged, create=create)

    monkeypatch.setattr(patch_files._Target, "publish", publish_with_competitor)
    with pytest.raises(ValueError, match="Stale file revision"):
        patch_files.write_revision(target, b"proposed", "absent", create_parents=True)
    assert target.read_bytes() == b"competing content"
    assert not list(target.parent.glob(".wairu-patch-*"))


def test_single_file_creation_checks_admission_before_creating_parents(tmp_path):
    path = tmp_path / "new" / "nested" / "document"

    def refuse_stage():
        raise InterruptedError("Owner stopped the file effect")

    with patch_files.admit_file_stage(refuse_stage), pytest.raises(InterruptedError, match="Owner stopped"):
        patch_files.write_revision(path, b"proposed", "absent", create_parents=True)
    assert not (tmp_path / "new").exists()


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="Requires directory descriptors")
def test_pinned_write_flushes_new_directory_entries_and_each_publication(tmp_path, monkeypatch):
    path = tmp_path / "new" / "nested" / "document"
    sync = os.fsync
    flushed = []

    def record_sync(fd):
        descriptor = os.fstat(fd)
        for directory in (tmp_path, path.parent.parent, path.parent):
            if directory.exists() and os.path.samestat(descriptor, directory.stat()):
                flushed.append((directory, path.read_bytes() if path.exists() else None))
        sync(fd)

    monkeypatch.setattr(os, "fsync", record_sync)
    before = patch_files.write_revision(path, b"first", "absent", create_parents=True)
    patch_files.write_revision(path, b"second", before)
    assert flushed == [(tmp_path, None), (path.parent.parent, None), (path.parent, b"first"),
                       (path.parent, b"second")]


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="Requires directory descriptors")
@pytest.mark.parametrize("interrupted", [False, True])
def test_grouped_move_flushes_destination_before_removing_source(tmp_path, resolve, monkeypatch, interrupted):
    origin, destination = tmp_path / "origin", tmp_path / "destination"
    origin.mkdir()
    destination.mkdir()
    source, target = origin / "document", destination / "document"
    source.write_bytes(b"data")
    plan = patch_files.prepare_files([
        {"path": str(source), "move_to": str(target), "expected_revision": byte_revision(b"data")},
    ], resolve)
    sync = os.fsync
    flushed = []

    def record_sync(fd):
        descriptor = os.fstat(fd)
        if os.path.samestat(descriptor, destination.stat()):
            assert target.read_bytes() == b"data" and source.exists()
            flushed.append(destination)
            if interrupted:
                raise OSError(errno.EIO, "Destination flush failed")
        elif os.path.samestat(descriptor, origin.stat()):
            assert not source.exists()
            flushed.append(origin)
        sync(fd)

    monkeypatch.setattr(os, "fsync", record_sync)
    result = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    if interrupted:
        assert result["status"] == "stopped" and "Destination flush failed" in result["error"]
        assert source.read_bytes() == target.read_bytes() == b"data"
        assert flushed == [destination]
        with pytest.raises(OSError, match="Destination flush failed"):
            patch_files.inspect_patch_files([item.receipt() for item in plan], TOKEN, resolve)
    else:
        assert result["status"] == "applied" and not source.exists()
        assert flushed == [destination, origin]


def test_batch_creates_missing_parents_after_admission(tmp_path, resolve):
    target = tmp_path / "new" / "nested" / "report.md"
    sibling = target.parent.with_name("other") / "report.md"
    plan = patch_files.prepare_files([
        {"path": str(path), "expected_revision": "absent", "content": "report\n"}
        for path in (target, sibling)
    ], resolve)
    manifest = [edit.receipt() for edit in plan]

    def denied():
        assert not (tmp_path / "new").exists()
        raise InterruptedError("Not admitted")

    with patch_files.admit_file_stage(denied):
        stopped = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert stopped["status"] == "stopped"
    assert [row["state"] for row in stopped["files"]] == ["before", "before"]
    assert not (tmp_path / "new").exists()
    assert [row["state"] for row in patch_files.inspect_patch_files(manifest, TOKEN, resolve)] == ["before", "before"]

    installed = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
    assert installed["status"] == "applied"
    assert target.read_bytes() == sibling.read_bytes() == b"report\n"
    assert not list(tmp_path.rglob(".wairu-patch-*"))


def test_batch_does_not_create_parents_after_another_preimage_changes(tmp_path, resolve):
    current = tmp_path / "current.txt"
    current.write_text("original")
    new = tmp_path / "nested" / "new.txt"
    plan = patch_files.prepare_files([
        {"path": str(new), "expected_revision": "absent", "content": "new"},
        observed(current, "original", "revised"),
    ], resolve)
    current.write_text("operator change")

    stopped = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())

    assert stopped["status"] == "stopped" and stopped["error_code"] == "stale_target"
    assert [row["state"] for row in stopped["files"]] == ["before", "diverged"]
    assert not new.parent.exists() and current.read_text() == "operator change"


def test_batch_reports_each_unconfirmed_preimage_including_a_move_destination(tmp_path, resolve):
    moved, destination = tmp_path / "move.txt", tmp_path / "destination.txt"
    permissions, unchanged = tmp_path / "mode.txt", tmp_path / "unchanged.txt"
    for path in (moved, permissions, unchanged):
        path.write_text("original")
        path.chmod(0o600)
    batch = BatchPatch(SimpleNamespace(_resolve=resolve, allowed_dirs=[str(tmp_path)]), tmp_path)
    _, review = batch.prepare({"files": [
        {"path": str(moved), "expected_revision": byte_revision(b"original"), "move_to": str(destination)},
        observed(permissions, "original", "updated"),
        observed(unchanged, "original", "updated"),
    ]})
    assert batch.unconfirmed_preimages(review.files) == ()

    destination.write_text("operator creation")
    permissions.chmod(0o640)

    assert batch.unconfirmed_preimages(review.files) == ("destination.txt", "mode.txt")
    assert moved.read_text() == unchanged.read_text() == "original"
    assert destination.read_text() == "operator creation" and not list(tmp_path.glob(".wairu-patch-*"))


def test_batch_rejects_an_absent_file_that_is_also_a_parent(tmp_path, resolve):
    parent = tmp_path / "new"
    with pytest.raises(ValueError, match="cannot also be a parent directory"):
        patch_files.prepare_files([
            {"path": str(path), "expected_revision": "absent", "content": "text"}
            for path in (parent, parent / "nested" / "child")
        ], resolve)
    assert not parent.exists()


def test_pinned_write_refuses_to_replace_a_readonly_file(tmp_path):
    target = tmp_path / "document"
    target.write_text("original")
    target.chmod(0o440)
    if os.access(target, os.W_OK):
        pytest.skip("The effective user can write read-only files")
    with pytest.raises(PermissionError):
        patch_files.write_revision(target, b"proposed", byte_revision(b"original"))
    assert target.read_text() == "original"
    assert not list(tmp_path.glob(".wairu-patch-*"))


def test_pinned_write_refuses_a_parent_replaced_during_staging(tmp_path, monkeypatch):
    workspace, moved, foreign = (tmp_path / name for name in ("workspace", "moved", "foreign"))
    workspace.mkdir()
    foreign.mkdir()
    target = workspace / "document"
    target.write_text("original")
    outside = foreign / target.name
    outside.write_text("original")
    stage = patch_files._Target.stage_bytes

    def stage_with_moved_parent(self, *args, **kwargs):
        mode = stage(self, *args, **kwargs)
        workspace.rename(moved)
        workspace.symlink_to(foreign, target_is_directory=True)
        return mode

    monkeypatch.setattr(patch_files._Target, "stage_bytes", stage_with_moved_parent)
    with pytest.raises(ValueError, match="parent changed"):
        patch_files.write_revision(target, b"proposed", byte_revision(b"original"))
    assert outside.read_text() == (moved / target.name).read_text() == "original"
    assert not list(moved.glob(".wairu-patch-*"))


def test_pinned_writer_and_batch_respect_a_competing_directory_lock(tmp_path, resolve):
    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "document"
    target.write_text("original")
    operand = observed(target, "original", "proposed")
    plan = patch_files.prepare_files([operand], resolve)

    with open_canonical_directory(tmp_path) as fd:
        if fd is None:
            pytest.skip("The platform does not expose directory descriptors")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                pytest.skip("The filesystem does not support directory locks")
            raise
        with pytest.raises(patch_files.PatchDirectoryBusy, match="Another writer"):
            patch_files.write_revision(target, b"proposed", operand["expected_revision"])
        batch = patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())
        assert batch["status"] == "stopped" and "Another writer" in batch["error"]
        assert batch["error_code"] == "directory_busy" and batch["files"][0]["state"] == "before"
        assert target.read_text() == "original"

    patch_files.write_revision(target, b"proposed", operand["expected_revision"])
    assert target.read_text() == "proposed"


@pytest.mark.parametrize("peer", ["write", "batch", "inspect"])
def test_disjoint_directory_makes_progress_while_a_writer_is_staged(tmp_path, resolve, monkeypatch, peer):
    slow = tmp_path / "slow" / "answer.py"
    fast = tmp_path / "fast" / "answer.py"
    for path in (slow, fast):
        path.parent.mkdir()
        path.write_bytes(b"original")
    before = byte_revision(b"original")
    plan = patch_files.prepare_files([observed(fast, "original", "changed")], resolve)
    entered, release = Event(), Event()
    stage = patch_files._Target.stage_bytes

    def pause(target, *args, **kwargs):
        info = stage(target, *args, **kwargs)
        if target.path == slow:
            entered.set()
            assert release.wait(5)
        return info

    def run_peer():
        if peer == "write":
            return patch_files.write_revision(fast, b"changed", before)
        if peer == "batch":
            return patch_files.apply_prepared_files(plan, TOKEN, resolve, Event())["status"]
        return patch_files.inspect_patch_files([plan[0].receipt()], None, resolve)[0]["state"]

    monkeypatch.setattr(patch_files._Target, "stage_bytes", pause)
    with ThreadPoolExecutor(max_workers=2) as workers:
        owner = workers.submit(patch_files.write_revision, slow, b"changed", before)
        try:
            assert entered.wait(2)
            independent = workers.submit(run_peer)
            expected = {"write": byte_revision(b"changed"), "batch": "applied", "inspect": "before"}
            assert independent.result(timeout=2) == expected[peer]
            assert not owner.done() and slow.read_bytes() == b"original"
        finally:
            release.set()
        assert owner.result(timeout=2) == byte_revision(b"changed")


def test_contended_batch_releases_its_other_directory_without_staging(tmp_path, resolve, monkeypatch):
    free = tmp_path / "a-free" / "answer.py"
    busy = tmp_path / "z-busy" / "answer.py"
    for path in (free, busy):
        path.parent.mkdir()
        path.write_bytes(b"original")
    plan = patch_files.prepare_files([observed(path, "original", "batch") for path in (free, busy)], resolve)
    before = byte_revision(b"original")
    entered, release = Event(), Event()
    stage = patch_files._Target.stage_bytes

    def pause(target, *args, **kwargs):
        info = stage(target, *args, **kwargs)
        if target.path == busy:
            entered.set()
            assert release.wait(5)
        return info

    monkeypatch.setattr(patch_files._Target, "stage_bytes", pause)
    with ThreadPoolExecutor(max_workers=2) as workers:
        owner = workers.submit(patch_files.write_revision, busy, b"changed", before)
        try:
            assert entered.wait(2)
            batch = workers.submit(patch_files.apply_prepared_files, plan, TOKEN, resolve, Event())
            result = batch.result(timeout=2)
            assert result["status"] == "stopped" and result["error_code"] == "directory_busy"
            assert [file["state"] for file in result["files"]] == ["before", "before"]
            assert set(tmp_path.rglob(".wairu-patch-*")) == set(busy.parent.glob(".wairu-patch-*"))
            independent = workers.submit(patch_files.write_revision, free, b"changed", before)
            assert independent.result(timeout=2) == byte_revision(b"changed")
        finally:
            release.set()
        assert owner.result(timeout=2) == byte_revision(b"changed")


@pytest.mark.parametrize("cancelled", [True, False], ids=["cancel-during-wait", "admission-revoked"])
async def test_unavailable_operator_admission_prevents_a_waiting_write(tmp_path, monkeypatch, cancelled):
    import asyncio

    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "document"
    target.write_bytes(b"original")
    waiting = asyncio.Event()
    wait = patch_files.wait_for_directory_retry

    async def note_wait(deadline):
        waiting.set()
        return await wait(deadline)

    monkeypatch.setattr(patch_files, "wait_for_directory_retry", note_wait)
    with open_canonical_directory(tmp_path) as fd:
        if fd is None:
            pytest.skip("The platform does not expose directory descriptors")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                pytest.skip("The filesystem does not support directory locks")
            raise
        with patch_files.guard_directory_retry(lambda: False):
            task = asyncio.create_task(patch_files.write_revision_when_ready(target, b"changed", byte_revision(b"original")))
        await asyncio.wait_for(waiting.wait(), 2)
        if cancelled:
            task.cancel()
        fcntl.flock(fd, fcntl.LOCK_UN)
        with pytest.raises(asyncio.CancelledError if cancelled else patch_files.PatchDirectoryBusy):
            await task
    assert target.read_bytes() == b"original"


async def test_repeated_cancellation_drains_the_native_file_worker():
    import asyncio

    entered, release, stop = Event(), Event(), Event()

    def worker():
        entered.set()
        assert release.wait(3)
        assert stop.is_set()

    task = asyncio.create_task(patch_files.run_file_worker(worker, stop))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        assert await asyncio.to_thread(stop.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("pinned", [False, True])
async def test_single_file_write_waits_off_loop_and_drains_on_cancel(tmp_path, monkeypatch, pinned):
    import asyncio

    target = tmp_path / "document"
    target.write_bytes(b"original")
    expected = byte_revision(b"original") if pinned else ""
    loop = asyncio.get_running_loop()
    owner = get_ident()
    entered = loop.create_future()
    release = Event()
    write = patch_files.write_revision

    def blocked_write(path, data, revision, *, create_parents=False, stop=None):
        loop.call_soon_threadsafe(entered.set_result, (get_ident(), stop))
        if get_ident() != owner:
            assert release.wait(3)
        return write(path, data, revision, create_parents=create_parents, stop=stop)

    monkeypatch.setattr(patch_files, "write_revision", blocked_write)
    task = asyncio.create_task(patch_files.write_revision_when_ready(target, b"replacement", expected))
    try:
        thread, stop = await asyncio.wait_for(entered, 2)
        assert thread != owner and stop is not None
        task.cancel()
        assert await asyncio.to_thread(stop.wait, 2)
        assert not task.done()
        assert target.read_bytes() == b"original"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled() and target.read_bytes() == b"original"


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


def test_invalid_revision_identifies_only_an_existing_patch_source(tmp_path, resolve, monkeypatch):
    first, absent = tmp_path / "first", tmp_path / "absent"
    first.write_text("before")
    edits = [{"old": "before", "new": "after"}]

    def refuse_full_read(*args):
        pytest.fail("An unpinned patch must reject before reading the source bytes")

    monkeypatch.setattr(patch_files._Target, "read", refuse_full_read)
    for operation, recoverable in (
        ({"path": str(first), "edits": edits}, str(first)),
        ({"path": str(first), "delete": True, "expected_revision": "invalid"}, str(first)),
        ({"path": str(absent), "edits": edits}, None),
        ({"path": str(absent), "content": "after"}, None),
    ):
        with pytest.raises(patch_files.PatchRevisionRequired) as caught:
            patch_files.prepare_files([operation], resolve)
        assert caught.value.read_path == recoverable
    assert first.read_text() == "before" and not absent.exists()


def test_batch_preflight_collects_missing_and_stale_source_revisions_within_limit(tmp_path, resolve):
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    for path in (first, second, third):
        path.write_text("before")
    missing = {key: value for key, value in observed(first, "before", "after").items() if key != "expected_revision"}
    stale = {**observed(second, "before", "after"), "expected_revision": byte_revision(b"outdated")}
    with pytest.raises(patch_files.PatchSourceRevisions) as collected:
        patch_files.prepare_files([missing, stale], resolve, revision_read_limit=2)
    assert collected.value.paths == (str(first), str(second))
    with pytest.raises(patch_files.PatchRevisionRequired) as limited:
        patch_files.prepare_files([missing, stale, {**missing, "path": str(third)}], resolve, revision_read_limit=2)
    assert limited.value.read_path == str(first)
    assert all(path.read_text() == "before" for path in (first, second, third))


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
