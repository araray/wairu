"""Prepare and install bounded revision-pinned workspace edits."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import re
import stat
from collections.abc import Set
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from uuid import uuid4
from weakref import WeakValueDictionary

from wairu.plugins.text_edits import (
    EditReadLocation,
    StaleProposalRevision,
    apply_line_edits,
    apply_text_edits,
    byte_revision,
    canonical_file_revision,
    decode_editable,
    rejected_edit_locations,
)
from wairu.plugins.workspace import open_canonical_directory

PATCH_FILES = "patch_files"
DIRECTORY_BUSY = "directory_busy"
DIRECTORY_WAIT_SECONDS = 0.5
_DIRECTORY_RETRY_INTERVAL = 0.05
MAX_FILES = 16
MAX_BYTES = 4 * 1024 * 1024
MAX_DIFF_BYTES = 64 * 1024
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_REVISION_REQUIRED = "Each patch file requires its exact expected_revision or absent"
_DIRECTORY_LOCKS = WeakValueDictionary()
_DIRECTORY_LOCKS_GUARD = Lock()
_WRITE_IMAGES = ContextVar("wairu_write_images", default=None)
_FILE_PUBLICATION = ContextVar("wairu_file_publication", default=None)
_DIRECTORY_RETRY_GUARD = ContextVar("wairu_directory_retry_guard", default=None)
_FILE_STAGE_GATE = ContextVar("wairu_file_stage_gate", default=None)
_STAGED_POSTIMAGES = ContextVar("wairu_staged_postimages", default=None)
_FILE_INSTALL_GUARD = ContextVar("wairu_file_install_guard", default=None)


class PatchAnchorMismatch(ValueError):
    """A prepared batch has a missing or ambiguous literal replacement."""

    def __init__(self, detail: str, read_path: str, path: Path, revision: str,
                 locations: tuple[EditReadLocation, ...]):
        super().__init__(f"{path}: {detail}")
        self.detail = detail
        self.read_path = read_path
        self.path = path
        self.revision = revision
        self.locations = locations


class PatchRevisionRequired(ValueError):
    """A patch source was proposed without a usable revision."""

    def __init__(self, read_path: str | None):
        super().__init__(_REVISION_REQUIRED)
        self.read_path = read_path


class PatchSourceRevisions(ValueError):
    """Several existing patch sources need fresh revisions before approval."""

    def __init__(self, paths: tuple[str, ...]):
        super().__init__("Several patch sources require their current revisions")
        self.paths = paths


class PatchDirectoryBusy(ValueError):
    """Another writer holds a required directory before file installation."""

    def __init__(self, path: Path):
        super().__init__(
            f"Another writer holds the patch directory: {path}. "
            "Wait for that writer to finish, then re-read the target before proposing another edit."
        )

    def tool_result(self) -> dict[str, str]:
        return {"error": str(self), "error_code": DIRECTORY_BUSY}


class StalePatchTarget(ValueError):
    """The approved pre-image or target identity did not survive to installation."""

    def tool_result(self) -> dict[str, str]:
        return {"error": f"{self}. Re-read the target and propose a new edit for review.", "error_code": "stale_target"}


@dataclass(frozen=True)
class PreparedFile:
    path: Path
    before: bytes | None
    after: bytes | None
    mode: int | None
    installed_mode: int | None = None
    move_to: Path | None = None
    create_parents: bool = False
    staged_identity: tuple[int, int, int, int] | None = None

    @property
    def post_mode(self) -> int | None:
        return self.mode if self.installed_mode is None else self.installed_mode

    def receipt(self) -> dict:
        return {
            "path": str(self.path),
            "before": "absent" if self.before is None else byte_revision(self.before),
            "after": "absent" if self.after is None else byte_revision(self.after),
            "mode": self.mode,
            **({"post_mode": self.installed_mode} if self.installed_mode is not None else {}),
            **({"move_to": str(self.move_to)} if self.move_to is not None else {}),
        }


class _Target:
    def __init__(self, path: Path, parent: int | None, *, stop: Event | None = None):
        self.path = path
        self.parent = parent
        self.stop = stop

    def name(self, name: str):
        return str(self.path.parent / name) if self.parent is None else name

    def check_parent(self):
        parent = self.path.parent
        if parent.resolve(strict=True) != parent or (
            self.parent is not None and not os.path.samestat(os.fstat(self.parent), parent.stat(follow_symlinks=False))
        ):
            raise ValueError(f"Patch parent changed: {parent}")

    @contextmanager
    def open_file(self, name: str | None = None):
        """Read a regular file through the opened parent and validate its identity."""
        name = name or self.path.name
        self.check_parent()
        args = {"dir_fd": self.parent} if self.parent is not None else {}
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        target = self.name(name)
        try:
            observed = os.stat(target, follow_symlinks=False, **args)
            if not stat.S_ISREG(observed.st_mode):
                raise ValueError(f"Expected a regular patch file: {self.path}")
            fd = os.open(target, flags, **args)
        except FileNotFoundError:
            yield None, None
            return
        with os.fdopen(fd, "rb") as stream:
            initial = os.fstat(stream.fileno())
            if not os.path.samestat(initial, observed) or _stamp(initial) != _stamp(observed):
                raise ValueError(f"Patch file changed during open: {self.path}")
            yield stream, initial
            final = os.fstat(stream.fileno())
            observed = os.stat(target, follow_symlinks=False, **args)
            if (not os.path.samestat(initial, observed) or _stamp(initial) != _stamp(observed)
                    or _stamp(initial) != _stamp(final)):
                raise ValueError(f"Patch file changed during read: {self.path}")

    def read(self, name: str | None = None, *, max_bytes: int = MAX_BYTES) -> tuple[bytes | None, int | None]:
        data, info = self.snapshot(name, max_bytes=max_bytes)
        return data, stat.S_IMODE(info.st_mode) if info is not None else None

    def snapshot(self, name: str | None = None, *, max_bytes: int = MAX_BYTES):
        with self.open_file(name) as (stream, info):
            if stream is None:
                return None, None
            if info.st_size > max_bytes:
                raise ValueError(f"Patch file exceeds its byte limit: {self.path}")
            data = stream.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"Patch file exceeds its byte limit: {self.path}")
        return data, info

    def stage(self, name: str, edit: PreparedFile, cleanup: ExitStack):
        return self.stage_bytes(name, edit.after, edit.post_mode, cleanup)

    def stage_bytes(self, name: str, data: bytes, mode: int | None, cleanup: ExitStack, *, source=None):
        self.check_parent()
        args = {"dir_fd": self.parent} if self.parent is not None else {}
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(self.name(name), flags, 0o666 if mode is None else 0o600, **args)
        with os.fdopen(fd, "wb") as stream:
            cleanup.callback(self.remove_stage, name, os.fstat(stream.fileno()))
            stream.write(data)
            stream.flush()
            if source is not None:
                _copy_file_metadata(source.fileno(), fd)
            if mode is not None:
                if hasattr(os, "fchmod"):
                    os.fchmod(stream.fileno(), mode)
                else:
                    os.chmod(self.name(name), mode)
            os.fsync(stream.fileno())
            return os.fstat(stream.fileno())

    def install(self, staged: str, edit: PreparedFile):
        if edit.after is None:
            self.require_before(edit)
            args = {"dir_fd": self.parent} if self.parent is not None else {}
            with _fenced_file_install(self.stop):
                os.unlink(self.name(self.path.name), **args)
            self.sync_parent()
            return
        data, info = self.snapshot(staged)
        if (data != edit.after or (edit.post_mode is not None and stat.S_IMODE(info.st_mode) != edit.post_mode)
                or (edit.staged_identity is not None and _publication_identity(info) != edit.staged_identity)):
            raise ValueError(f"Staged patch image changed: {edit.path}")
        self.require_before(edit)
        self.publish(staged, create=edit.before is None)

    def publish(self, staged: str, *, create: bool) -> None:
        args = {"src_dir_fd": self.parent, "dst_dir_fd": self.parent} if self.parent is not None else {}
        if create:
            stat_args = {"dir_fd": self.parent} if self.parent is not None else {}
            identity = os.stat(self.name(staged), follow_symlinks=False, **stat_args)
            with _fenced_file_install(self.stop):
                os.link(self.name(staged), self.name(self.path.name), follow_symlinks=False, **args)
            self.remove_stage(staged, identity)
        else:
            with _fenced_file_install(self.stop):
                os.replace(self.name(staged), self.name(self.path.name), **args)
        self.sync_parent()

    def sync_parent(self):
        if self.parent is not None:
            os.fsync(self.parent)

    def remove_stage(self, name: str, opened=None):
        args = {"dir_fd": self.parent} if self.parent is not None else {}
        try:
            if opened is not None and not os.path.samestat(opened, os.stat(self.name(name), follow_symlinks=False, **args)):
                return
            os.unlink(self.name(name), **args)
        except OSError:
            pass

    def require_before(self, edit: PreparedFile):
        if self.read() != (edit.before, edit.mode):
            raise StalePatchTarget(f"Stale file revision or mode: {self.path}")

    def require_writable(self, info: os.stat_result) -> None:
        # Rename checks directory permissions. Also require write access to
        # the file itself, as the in-place writer did.
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        args = {"dir_fd": self.parent} if self.parent is not None else {}
        fd = os.open(self.name(self.path.name), flags, **args)
        try:
            if not os.path.samestat(info, os.fstat(fd)):
                raise StalePatchTarget(f"Stale file revision: {self.path}")
        finally:
            os.close(fd)


def _stamp(value):
    return value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _copy_file_metadata(source: int, destination: int) -> None:
    before = os.fstat(source)
    after = os.fstat(destination)
    if before.st_mode & (stat.S_ISUID | stat.S_ISGID):
        raise PermissionError("Cannot stage a revision-pinned edit to a set-ID file")
    if (before.st_uid, before.st_gid) != (after.st_uid, after.st_gid):
        if not hasattr(os, "fchown"):
            raise PermissionError("Cannot preserve the file's owner and group")
        os.fchown(destination, before.st_uid, before.st_gid)
    if not hasattr(os, "listxattr"):
        return
    try:
        source_attrs = set(os.listxattr(source))
        staged_attrs = set(os.listxattr(destination))
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            return
        raise
    if "security.capability" in source_attrs:
        raise PermissionError("Cannot stage a revision-pinned edit to a file with executable capabilities")
    for name in staged_attrs - source_attrs:
        os.removexattr(destination, name)
    for name in source_attrs:
        value = os.getxattr(source, name)
        if name not in staged_attrs or os.getxattr(destination, name) != value:
            os.setxattr(destination, name, value)


def _stream_revision(stream, *, size: int | None = None) -> str:
    if stream is None:
        return "absent"
    if size is None:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    digest = hashlib.sha256()
    while size:
        data = stream.read(min(size, 128 * 1024))
        if not data:
            raise ValueError("Patch file changed during read")
        digest.update(data)
        size -= len(data)
    return "sha256:" + digest.hexdigest()


@contextmanager
def _patch_directories(paths: Set[Path], *, wait: bool = False):
    """Coordinate writers and observers that share a target directory in this process."""
    with _DIRECTORY_LOCKS_GUARD:
        locks = []
        for path in sorted(paths):
            lock = _DIRECTORY_LOCKS.get(path)
            if lock is None:
                lock = Lock()
                _DIRECTORY_LOCKS[path] = lock
            locks.append((path, lock))
    with ExitStack() as leases:
        for path, lock in locks:
            if not lock.acquire(blocking=wait):
                raise PatchDirectoryBusy(path)
            leases.callback(lock.release)
        yield


def _open_write_parents(paths: set[Path], cleanup: ExitStack, *, create: bool = False,
                        allow_missing: Set[Path] = frozenset()) -> dict[Path, int | None]:
    parents = {}
    for path in sorted(paths):
        try:
            parents[path] = cleanup.enter_context(open_canonical_directory(path, create=create))
        except FileNotFoundError:
            if path not in allow_missing:
                raise
    try:
        import fcntl
    except ImportError:
        return parents

    distinct = {}
    for path, fd in parents.items():
        if fd is not None:
            identity = os.fstat(fd)
            distinct.setdefault((identity.st_dev, identity.st_ino), (path, fd))
    for path, fd in (distinct[key] for key in sorted(distinct)):
        try:
            # The opened descriptor holds the lock until ExitStack closes it.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PatchDirectoryBusy(path) from exc
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
    return parents


@contextmanager
def observe_write_images(observer):
    """Expose one guarded native write's original and staged images before publish."""
    token = _WRITE_IMAGES.set(observer)
    try:
        yield
    finally:
        _WRITE_IMAGES.reset(token)


@contextmanager
def observe_file_publication(publication):
    token = _FILE_PUBLICATION.set(publication)
    try:
        yield
    finally:
        _FILE_PUBLICATION.reset(token)


@contextmanager
def guard_directory_retry(check):
    token = _DIRECTORY_RETRY_GUARD.set(check)
    try:
        yield
    finally:
        _DIRECTORY_RETRY_GUARD.reset(token)


@contextmanager
def admit_file_stage(gate):
    token = _FILE_STAGE_GATE.set(gate)
    try:
        yield
    finally:
        _FILE_STAGE_GATE.reset(token)


@contextmanager
def observe_staged_postimages(observer):
    """Run a recorder after staging and before the native writer installs any file."""
    token = _STAGED_POSTIMAGES.set(observer)
    try:
        yield
    finally:
        _STAGED_POSTIMAGES.reset(token)


@contextmanager
def guard_file_install(guard):
    token = _FILE_INSTALL_GUARD.set(guard)
    try:
        yield
    finally:
        _FILE_INSTALL_GUARD.reset(token)


@contextmanager
def _fenced_file_install(stop):
    guard = _FILE_INSTALL_GUARD.get()
    with guard() if guard is not None else nullcontext():
        _check_file_stop(stop)
        yield


def _check_file_stop(stop: Event | None):
    if stop is not None and stop.is_set():
        raise InterruptedError("Patch stopped")


def _enter_file_stage(stop: Event | None):
    _check_file_stop(stop)
    if gate := _FILE_STAGE_GATE.get():
        gate()
        _check_file_stop(stop)


async def run_file_worker(function, stop: Event, /, *args, **kwargs):
    """Drain a cancelled filesystem worker before its owner releases the lease."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            stop.set()
        except Exception:
            if not cancelled:
                raise
    if cancelled:
        with suppress(Exception):
            task.result()
        raise asyncio.CancelledError
    return task.result()


async def wait_for_directory_retry(deadline: float) -> bool:
    """Yield without holding a writer lock and check admission before trying again."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        return False
    await asyncio.sleep(min(_DIRECTORY_RETRY_INTERVAL, remaining))
    if monotonic() >= deadline:
        return False
    check = _DIRECTORY_RETRY_GUARD.get()
    if check is not None and not await asyncio.to_thread(check):
        return False
    return monotonic() < deadline


async def write_revision_when_ready(path: Path, data: bytes, expected: str, *, create_parents: bool = False) -> str:
    """Publish off the session loop, retrying locks with the same bytes and revision."""
    deadline = None
    stop = Event()
    while True:
        try:
            return await run_file_worker(
                write_revision, stop, path, data, expected, create_parents=create_parents, stop=stop,
            )
        except PatchDirectoryBusy:
            if deadline is None:
                deadline = monotonic() + DIRECTORY_WAIT_SECONDS
            if not await wait_for_directory_retry(deadline):
                raise


def write_revision(path: Path, data: bytes, expected: str, *, create_parents: bool = False, stop: Event | None = None) -> str:
    """Write a file, staging and rechecking revision-bound updates before publication."""
    if not expected:
        if any(scope.get() is not None for scope in (_FILE_STAGE_GATE, _FILE_PUBLICATION, _STAGED_POSTIMAGES, _FILE_INSTALL_GUARD)):
            raise ValueError("The approved file write requires its original revision")
        with _patch_directories({_absolute_patch_path(path).parent}):
            _check_file_stop(stop)
            if create_parents:
                path.parent.mkdir(parents=True, exist_ok=True)
            _check_file_stop(stop)
            path.write_bytes(data)
        return byte_revision(data)

    expected = canonical_file_revision(expected)
    create = expected == "absent"
    with _patch_directories({_absolute_patch_path(path).parent}), ExitStack() as cleanup:
        _check_file_stop(stop)
        directories = {path.parent}
        parents = _open_write_parents(
            directories, cleanup, allow_missing=directories if create and create_parents else frozenset(),
        )
        missing_parent = not parents
        if missing_parent:
            _enter_file_stage(stop)
            with _fenced_file_install(stop):
                parents = _open_write_parents(directories, cleanup, create=True)
        revision = byte_revision(data)
        target = _Target(path, parents[path.parent], stop=stop)
        publication = _FILE_PUBLICATION.get()
        staged = _stage_name(publication.token if publication is not None else uuid4().hex, 0)
        with target.open_file() as (source, before):
            if _stream_revision(source) != expected:
                raise StalePatchTarget(f"Stale file revision: {path}")
            mode = stat.S_IMODE(before.st_mode) if before is not None else None
            if before is not None:
                target.require_writable(before)
            if not missing_parent:
                _enter_file_stage(stop)
            staged_mode = stat.S_IMODE(target.stage_bytes(staged, data, mode, cleanup, source=source).st_mode)
            with target.open_file(staged) as (image, staged_info):
                if _stream_revision(image) != revision or stat.S_IMODE(staged_info.st_mode) != staged_mode:
                    raise ValueError(f"Staged patch image changed: {path}")
            if publication is not None:
                publication.record(path, expected, revision, _publication_identity(staged_info),
                                   before_bytes=before.st_size if before is not None else None,
                                   after_bytes=staged_info.st_size)
            if retain := _STAGED_POSTIMAGES.get():
                retain(((path, staged_mode, data),))
            observer = _WRITE_IMAGES.get()
            remaining = MAX_BYTES - len(data)
            if observer is not None and expected != revision and remaining >= (before.st_size if before else 0):
                original = None
                if source is not None:
                    source.seek(0)
                    original = source.read(remaining + 1)
                    if len(original) > remaining or byte_revision(original) != expected:
                        raise StalePatchTarget(f"Stale file revision: {path}")
                observer(PreparedFile(path, original, data, mode, installed_mode=staged_mode if create else None))

        with target.open_file(staged) as (image, current_stage):
            if (image is None or not os.path.samestat(staged_info, current_stage)
                    or _stamp(staged_info) != _stamp(current_stage)):
                raise ValueError(f"Staged patch image changed: {path}")

        with target.open_file() as (current, observed):
            if _stream_revision(current) != expected or (
                before is not None and (
                    not os.path.samestat(before, observed) or _stamp(before) != _stamp(observed)
                )
            ):
                raise StalePatchTarget(f"Stale file revision: {path}")
        target.check_parent()
        _check_file_stop(stop)
        try:
            target.publish(staged, create=create)
        except FileExistsError as exc:
            raise StalePatchTarget(f"Stale file revision: {path} now exists") from exc
    return revision


def _absolute_patch_path(raw: str | Path) -> Path:
    return Path(os.path.abspath(Path(raw).expanduser()))


def _path(resolve, raw: str) -> Path:
    target = _absolute_patch_path(raw)
    if target != resolve(raw, write=True) or target.is_symlink():
        raise ValueError(f"Patch requires a path without symbolic links: {raw}")
    return target


@contextmanager
def _open_target(path: Path, *, allow_missing_parent: bool = False):
    with ExitStack() as stack:
        try:
            parent = stack.enter_context(open_canonical_directory(path.parent))
        except FileNotFoundError:
            if not allow_missing_parent:
                raise
            yield None
        else:
            yield _Target(path, parent)


def _read_operand(raw, expected, resolve, seen, root, *, allow_missing_parent=False, reread_source=True):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("A patch file requires a path")
    path = _path(resolve, str(root / Path(raw).expanduser()) if root is not None else raw)
    if path in seen:
        raise ValueError(f"Duplicate patch target: {path}")
    if any(path.is_relative_to(prior) or prior.is_relative_to(path) for prior in seen):
        raise ValueError(f"A patch file cannot also be a parent directory: {path}")
    seen.add(path)
    with _open_target(path, allow_missing_parent=allow_missing_parent) as target:
        if expected is None:
            with target.open_file() as (source, _):
                exists = source is not None
            raise PatchRevisionRequired(raw if exists else None)
        data, mode = (None, None) if target is None else target.read()
    if expected != ("absent" if data is None else byte_revision(data)):
        raise StaleProposalRevision(f"Stale file revision: {path}", raw if data is not None and reread_source else None)
    return path, data, mode


def _edit_bytes(before, edits, path, read_path, *, by_line=False):
    if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_FILES:
        raise ValueError(f"Provide between 1 and {MAX_FILES} replacements per file")
    original = decode_editable(before)
    if by_line:
        return apply_line_edits(original, edits).encode("utf-8")
    rejected = []
    content, _, errors = apply_text_edits(original, edits, rejected_anchors=rejected)
    if errors:
        if rejected:
            raise PatchAnchorMismatch(errors[0], read_path, path, byte_revision(before),
                                      rejected_edit_locations(original, rejected))
        raise ValueError(f"{path}: {errors[0]}")
    return content.encode("utf-8")


def prepare_files(
    files: list[dict], resolve, *, legacy: bool = False, root: Path | None = None, revision_read_limit: int = 1,
    line_edits: bool = False,
) -> tuple[PreparedFile, ...]:
    """Resolve every revision and edit before publishing a preview."""
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"Provide between 1 and {MAX_FILES} files")
    prepared = []
    seen: set[Path] = set()
    revision_errors: list[StaleProposalRevision | PatchRevisionRequired] = []
    size = 0
    existing_actions = ({"edits"},) if legacy else ({"edits"}, {"delete"}, {"move_to"}, {"move_to", "edits"})
    if line_edits and not legacy:
        existing_actions += ({"line_edits"}, {"move_to", "line_edits"})
    for spec in files:
        if not isinstance(spec, dict):
            raise ValueError("A patch file requires a path")
        requested = spec.get("expected_revision")
        revision = canonical_file_revision(requested) if isinstance(requested, str) else ""
        fields = set(spec) - {"path", "expected_revision"}
        if line_edits and {"edits", "line_edits"} <= fields:
            raise ValueError("Use either edits or line_edits for one file's replacements")
        if revision != "absent" and not _REVISION.fullmatch(revision):
            if legacy or fields not in existing_actions:
                raise PatchRevisionRequired(None)
            revision = None
        allowed = ({"content"},) if revision == "absent" else existing_actions
        if fields not in allowed:
            raise ValueError("Patch entry requires a creation, replacements, a deletion, or a move with optional replacements")
        create_parents = revision == "absent"
        try:
            path, before, mode = _read_operand(spec.get("path"), revision, resolve, seen, root,
                                               allow_missing_parent=create_parents)
        except (StaleProposalRevision, PatchRevisionRequired) as exc:
            if revision_read_limit < 2 or exc.read_path is None:
                raise
            revision_errors.append(exc)
            if len(revision_errors) > revision_read_limit:
                raise revision_errors[0] from None
            continue
        move_to = None
        edit_field = "line_edits" if "line_edits" in spec else "edits"
        if "move_to" in spec:
            move_to, _, _ = _read_operand(spec["move_to"], "absent", resolve, seen, root, reread_source=False)
            if edit_field in spec:
                moved = _edit_bytes(before, spec[edit_field], path, spec["path"], by_line=edit_field == "line_edits")
            else:
                decode_editable(before)
                moved = before
            if b"\0" in moved:
                raise ValueError(f"Patch must produce UTF-8 text: {move_to}")
            prepared.append(PreparedFile(move_to, None, moved, None, installed_mode=mode))
            size += len(moved)
            after = None
        elif "delete" in spec:
            if spec["delete"] is not True:
                raise ValueError("A deletion requires delete=true")
            decode_editable(before)
            after = None
        elif before is None:
            content = spec["content"]
            if not isinstance(content, str):
                raise ValueError("New file content must be text")
            after = content.encode("utf-8")
        else:
            after = _edit_bytes(before, spec[edit_field], path, spec["path"], by_line=edit_field == "line_edits")
        if (after is not None and b"\0" in after) or before == after:
            raise ValueError(f"Patch must produce changed UTF-8 text: {path}")
        size += len(before or b"") + len(after or b"")
        if len(seen) > MAX_FILES:
            raise ValueError(f"Patch affects more than {MAX_FILES} paths")
        if size > MAX_BYTES:
            raise ValueError("Patch exceeds the combined 4 MiB byte limit")
        prepared.append(PreparedFile(path, before, after, mode, move_to=move_to, create_parents=create_parents))
    if len(revision_errors) == 1:
        raise revision_errors[0]
    if revision_errors:
        raise PatchSourceRevisions(tuple(error.read_path for error in revision_errors))
    return tuple(prepared)


def _stage_name(token: str, index: int) -> str:
    return f".wairu-patch-{token}-{index}"


def _publication_identity(info: os.stat_result | None) -> tuple[int, int, int, int] | None:
    if info is None or info.st_ino <= 0:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, stat.S_IMODE(info.st_mode)


def inspect_single_publication(path: Path, revision: str, token: str, identity, *,
                               before: str | None = None, before_bytes: int | None = None,
                               after_bytes: int | None = None, cleanup_stages: bool = True):
    """Inspect an interrupted single-file publication through stable file handles."""
    with _patch_directories({_absolute_patch_path(path).parent}, wait=True), _open_target(
        path, allow_missing_parent=True,
    ) as target:
        if target is None:
            return "before" if before == "absent" else None
        target.check_parent()
        with target.open_file() as (file, info):
            size = info.st_size if info is not None else None
            observed = None
            within_limit = after_bytes is None and (cleanup_stages or size is None or size <= MAX_BYTES)
            if file is None or within_limit or size in (before_bytes, after_bytes):
                observed = _stream_revision(file, size=size)
            state = None
            if observed == revision:
                state = "confirmed" if identity is not None and identity == _publication_identity(info) else "unconfirmed"
            elif before is not None and observed == before:
                state = "before"
        if not cleanup_stages:
            target.check_parent()
            return state
        stage = _stage_name(token, 0)
        with target.open_file(stage) as (file, info):
            cleanup = (file is not None and (identity is None or identity == _publication_identity(info))
                       and after_bytes in (None, info.st_size) and _stream_revision(file, size=info.st_size) == revision)
        target.check_parent()
        if cleanup:
            target.remove_stage(stage, info)
        if state == "confirmed":
            target.sync_parent()
        return state


def inspect_patch_files(manifest: list[dict], token: str | None, resolve, *, size_limits=None, publications=None) -> list[dict]:
    """Classify observed images. A token also allows cleanup of matching stages."""
    directories = set()
    for row in manifest:
        with suppress(OSError, ValueError, RuntimeError):
            directories.add(_absolute_patch_path(row["path"]).parent)
    with _patch_directories(directories, wait=True):
        return _inspect_targets(
            manifest, token, resolve, size_limits=size_limits, publications=publications,
            sync_postimages=token is not None,
        )


def _inspect_targets(manifest: list[dict], token: str | None, resolve, *, size_limits=None, publications=None,
                     sync_postimages=False) -> list[dict]:
    rows = []
    for index, receipt in enumerate(manifest):
        state = "diverged"
        with ExitStack() as stack:
            target = None
            try:
                path = _path(resolve, receipt["path"])
                target = stack.enter_context(_open_target(path, allow_missing_parent=receipt["before"] == "absent"))
                limit = size_limits.get(receipt["path"], MAX_BYTES) if size_limits else MAX_BYTES
                data, info = (None, None) if target is None else target.snapshot(max_bytes=limit)
                mode = stat.S_IMODE(info.st_mode) if info is not None else None
                revision = "absent" if data is None else byte_revision(data)
                publication = True if publications is None else publications.get(index)
                published = publication is True or (publication is not None and publication == _publication_identity(info))
                if revision == receipt["after"] and (
                    data is None or (expected_mode := receipt.get("post_mode", receipt["mode"])) is None or mode == expected_mode
                ):
                    state = "after" if published else "diverged"
                elif revision == receipt["before"] and (data is None or receipt["mode"] is None or mode == receipt["mode"]):
                    state = "before"
                if token is not None and target is not None:
                    staged = _stage_name(token, index)
                    candidate, staged_info = target.snapshot(staged)
                    if candidate is not None and byte_revision(candidate) == receipt["after"]:
                        if not isinstance(publication, tuple) or publication == _publication_identity(staged_info):
                            target.remove_stage(staged, staged_info)
            except (OSError, ValueError, RuntimeError):
                pass
            if sync_postimages and state == "after" and target is not None:
                # The interrupted writer may have changed the entry before flushing it.
                target.sync_parent()
        rows.append({**receipt, "state": state})
    return rows


def apply_prepared_files(
    plan: tuple[PreparedFile, ...], token: str, resolve, stop: Event, *, on_staged=None,
    record_removal=None, resume=False,
) -> dict:
    """Stage all images, then install individually with last-moment checks."""
    manifest = [edit.receipt() for edit in plan]
    failure = None
    installed = {} if record_removal is not None else None
    with ExitStack() as leases:
        directories = {_absolute_patch_path(edit.path).parent for edit in plan}
        try:
            leases.enter_context(_patch_directories(directories))
        except PatchDirectoryBusy as exc:
            return {"files": _inspect_targets(manifest, None, resolve), "status": "stopped", **exc.tool_result()}
        if resume:
            _inspect_targets(manifest, token, resolve)
        try:
            with ExitStack() as stack:
                if stop.is_set():
                    raise InterruptedError("Patch stopped")
                paths = [_path(resolve, str(edit.path)) for edit in plan]
                directories = {path.parent for path in paths}
                creatable = {edit.path.parent for edit in plan if edit.create_parents}
                parents = _open_write_parents(directories, stack, allow_missing=creatable)
                missing = directories - parents.keys()
                if missing:
                    for edit in plan:
                        if edit.path.parent not in missing:
                            _Target(edit.path, parents[edit.path.parent]).require_before(edit)
                        elif not edit.create_parents:
                            raise StalePatchTarget(f"Patch parent disappeared: {edit.path.parent}")
                    _enter_file_stage(stop)
                    for edit in plan:
                        if edit.path.parent in missing:
                            _check_file_stop(stop)
                            _path(resolve, str(edit.path))
                    with _fenced_file_install(stop):
                        parents.update(_open_write_parents(missing, stack, create=True))
                targets = []
                for edit, path in zip(plan, paths, strict=True):
                    if stop.is_set():
                        raise InterruptedError("Patch stopped")
                    target = _Target(path, parents[path.parent], stop=stop)
                    unchanged = resume and target.read() == (edit.after, edit.post_mode if edit.after is not None else None)
                    if not unchanged:
                        target.require_before(edit)
                    targets.append((target, edit, unchanged))
                if not missing:
                    _enter_file_stage(stop)
                for index, (target, edit, unchanged) in enumerate(targets):
                    _check_file_stop(stop)
                    if not unchanged and edit.after is not None:
                        info = target.stage(_stage_name(token, index), edit, stack)
                        edit = replace(edit, staged_identity=_publication_identity(info))
                        if edit.post_mode is None:
                            edit = replace(edit, installed_mode=stat.S_IMODE(info.st_mode))
                        targets[index] = (target, edit, unchanged)
                for target, edit, unchanged in targets:
                    if unchanged:
                        desired_mode = edit.post_mode if edit.after is not None else None
                        if target.read() != (edit.after, desired_mode):
                            raise ValueError(f"Restored patch target changed: {edit.path}")
                    else:
                        target.require_before(edit)
                if on_staged is not None:
                    on_staged(tuple(edit for _, edit, _ in targets))
                if retain := _STAGED_POSTIMAGES.get():
                    retain(tuple((edit.path, edit.post_mode if edit.after is not None else None, edit.after)
                                 for _, edit, _ in targets))
                installed_targets = {}
                for index, (target, edit, unchanged) in enumerate(targets):
                    if stop.is_set():
                        raise InterruptedError("Patch stopped")
                    if not unchanged:
                        _path(resolve, str(edit.path))
                        if edit.move_to is not None:
                            _path(resolve, str(edit.move_to))
                            destination, post = installed_targets[edit.move_to]
                            data, info = destination.snapshot()
                            if (data != post.after or stat.S_IMODE(info.st_mode) != post.post_mode
                                    or (post.staged_identity is not None and _publication_identity(info) != post.staged_identity)):
                                raise ValueError(f"Move destination changed before removing {edit.path}: {edit.move_to}")
                        target.install(_stage_name(token, index), edit)
                        if installed is not None:
                            installed[index] = edit.staged_identity or True
                        if record_removal is not None and edit.after is None:
                            record_removal(index)
                    else:
                        target.sync_parent()
                    installed_targets[edit.path] = target, edit
        except (PatchDirectoryBusy, StalePatchTarget) as exc:
            failure = exc.tool_result()
        except (OSError, ValueError, RuntimeError) as exc:
            failure = {"error": str(exc)}
        observed = _inspect_targets(manifest, token, resolve, publications=installed)
    if failure is None and all(row["state"] == "after" for row in observed):
        return {"files": observed, "status": "applied"}
    if not failure or not failure["error"]:
        failure = {"error": "Patch targets changed during installation"}
    return {"files": observed, "status": "stopped", **failure}
