"""Manage operator-owned Git worktree assignments in the session journal."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from wairu.git_environment import repository_environment
from wairu.sessions.journal import JournalWriter, SessionJournal, UninitializedJournal

_CATEGORY = "worktree"
_ASSIGNMENT_BRANCHES = "refs/heads/wairu/assignments/"
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_ASSIGNMENT_ID = re.compile(r"[0-9a-f]{32}")


def _git(
    cwd: Path,
    *args: str,
    input_data: bytes | None = None,
    allowed: tuple[int, ...] = (0,),
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(cwd), *args],
            input=input_data,
            capture_output=True,
            timeout=90,
            env=repository_environment(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Git {args[0]} did not complete in the selected worktree") from exc
    if result.returncode not in allowed:
        detail = os.fsdecode(result.stderr).strip()
        raise ValueError(f"Git {args[0]} failed: {detail or result.returncode}")
    return result


def _git_path(cwd: Path, arg: str) -> Path:
    path = _git(cwd, "rev-parse", "--path-format=absolute", arg).stdout.removesuffix(b"\n")
    return Path(os.fsdecode(path)).resolve()


def _exact_oid(raw: bytes) -> str:
    oid = raw.strip().decode("ascii")
    if not _OID.fullmatch(oid):
        raise ValueError("Expected one Git object ID")
    return oid


def _tree_status(cwd: Path) -> bytes:
    return _git(
        cwd, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=none",
    ).stdout


def _owned_path(raw: str) -> str:
    path = PurePosixPath(raw)
    if not raw or path.is_absolute() or ".." in path.parts or "\x00" in raw or "\\" in raw:
        raise ValueError("Owned paths must be literal repository-relative Git paths")
    return path.as_posix()


class Worktrees:
    """An assignment is scoped to one Git common directory and one registered path."""

    def __init__(self, journal: SessionJournal, cwd: Path) -> None:
        self.journal = journal
        self.origin = _git_path(cwd, "--show-toplevel")
        self.common = _git_path(cwd, "--git-common-dir")
        self.workspace = str(self.common)
        lease_id = uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:worktrees:{self.common}")
        self.coordinator = JournalWriter(journal, self.workspace, "", _CATEGORY, lease_id.hex)

    def _events(self, assignment: str) -> list[dict[str, Any]]:
        if not _ASSIGNMENT_ID.fullmatch(assignment):
            raise ValueError("Expected a Wairu worktree assignment ID")
        try:
            events = list(self.journal.replay(self.workspace, _CATEGORY, assignment))
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise ValueError("Unknown worktree assignment in this repository") from exc
        if not events or events[0]["kind"] != "worktree.reserved":
            raise ValueError("Missing worktree assignment manifest")
        return events

    def _append(
        self, manifest: dict[str, Any], tail: int, command: str, kind: str, body: dict[str, Any]
    ) -> int:
        return self.journal.append(
            stream=manifest["assignment"], workspace=self.workspace, parent=manifest["target"],
            category=_CATEGORY, expected_tail=tail, command=command, kind=kind, body=body,
        )

    def _registered(self) -> list[dict[str, bytes]]:
        raw = _git(self.origin, "worktree", "list", "--porcelain", "-z").stdout
        rows = []
        for entry in raw.removesuffix(b"\0\0").split(b"\0\0"):
            fields = {}
            for field in entry.split(b"\0"):
                key, _, value = field.partition(b" ")
                fields[key.decode("ascii")] = value
            rows.append(fields)
        return rows

    def _ref(self, ref: str) -> str | None:
        result = _git(
            self.origin, "rev-parse", "--verify", "--quiet", "--end-of-options", ref,
            allowed=(0, 1),
        )
        return _exact_oid(result.stdout) if result.returncode == 0 else None

    def _transaction(self, *commands: str) -> None:
        # Every ref and object ID passed here is either generated or Git-validated.
        script = "\n".join(("start", *commands, "prepare", "commit", ""))
        _git(self.origin, "update-ref", "--stdin", input_data=script.encode("utf-8"))

    def _check_destination(self, path: Path) -> None:
        if path.exists() or path.is_symlink() or not path.parent.is_dir():
            raise ValueError("Choose an unused worktree directory with an existing parent")
        for row in self._registered():
            registered = Path(os.fsdecode(row["worktree"])).resolve()
            if path.is_relative_to(registered):
                raise ValueError("Choose a directory outside existing worktrees")

    def _live_tree(self, manifest: dict[str, Any]) -> tuple[str, str | None, bytes]:
        path = Path(manifest["path"])
        for row in self._registered():
            if Path(os.fsdecode(row["worktree"])) != path:
                continue
            if row.get("branch") != manifest["branch"].encode() or "prunable" in row:
                return "mismatch", None, b""
            if path.is_symlink() or not path.is_dir():
                return "missing", None, b""
            try:
                if _git_path(path, "--show-toplevel") != path:
                    return "mismatch", None, b""
                if _git_path(path, "--git-common-dir") != self.common:
                    return "mismatch", None, b""
                head = _exact_oid(_git(path, "rev-parse", "--verify", "HEAD").stdout)
                branch = _git(path, "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1))
                if branch.stdout.removesuffix(b"\n") != manifest["branch"].encode():
                    return "mismatch", None, b""
                return "ready", head, _tree_status(path)
            except ValueError:
                return "mismatch", None, b""
        return "missing", None, b""

    def _provision(self, manifest: dict[str, Any]) -> None:
        assignment = manifest["assignment"]
        path = Path(manifest["path"])
        base = manifest["base"]
        branch = manifest["branch"]
        allocation = f"refs/wairu/worktrees/{assignment}/base"
        state, head, dirty = self._live_tree(manifest)
        allocated = self._ref(allocation)
        if state == "missing" and allocated in (None, base):
            self._check_destination(path)
            if allocated is None:
                self._transaction(f"create {branch} {base}", f"create {allocation} {base}")
            elif self._ref(branch) != base:
                raise ValueError("The reserved assignment branch changed")
            _git(self.origin, "worktree", "add", "--", str(path), branch.removeprefix("refs/heads/"))
            state, head, dirty = self._live_tree(manifest)
        if self._ref(allocation) != base or state != "ready" or head != base or dirty:
            raise ValueError("The reserved worktree does not match its clean checkout at the pinned base")
        self._append(manifest, 1, "ready", "worktree.ready", {})

    def create(self, path: Path, target: str, owned_paths: list[str]) -> dict[str, Any]:
        target = target if target.startswith("refs/heads/") else f"refs/heads/{target}"
        _git(self.origin, "check-ref-format", target)
        owned = sorted({_owned_path(raw) for raw in owned_paths}) or ["."]
        if path.is_symlink():
            raise ValueError("Choose an unused worktree directory")
        path = path.resolve()
        with self.coordinator.claim():
            self._check_destination(path)
            base = self._ref(target)
            if base is None:
                raise ValueError("Choose an existing local target branch")
            _git(self.origin, "cat-file", "-e", f"{base}^{{commit}}")
            assignment = uuid.uuid4().hex
            baseline = _tree_status(self.origin)
            manifest = {
                "version": 1,
                "assignment": assignment,
                "origin": str(self.origin),
                "path": str(path),
                "target": target,
                "branch": _ASSIGNMENT_BRANCHES + assignment,
                "base": base,
                "owned_paths": owned,
                "origin_head": _exact_oid(_git(self.origin, "rev-parse", "--verify", "HEAD").stdout),
                "origin_dirty": bool(baseline),
                "origin_status_sha256": hashlib.sha256(baseline).hexdigest(),
            }
            self._append(manifest, 0, "reserve", "worktree.reserved", manifest)
            try:
                self._provision(manifest)
            except ValueError as exc:
                raise ValueError(f"Worktree assignment {assignment} was reserved. {exc}") from exc
            return self.show(assignment)

    def retry(self, assignment: str) -> dict[str, Any]:
        with self.coordinator.claim():
            events = self._events(assignment)
            if len(events) == 1:
                self._provision(events[0]["body"])
            return self.show(assignment)

    def show(self, assignment: str) -> dict[str, Any]:
        events = self._events(assignment)
        manifest = events[0]["body"]
        state, head, dirty = self._live_tree(manifest)
        return {
            **manifest,
            "provisioned": len(events) > 1,
            "state": state if len(events) > 1 else "reserved",
            "head": head,
            "dirty": bool(dirty) if state == "ready" else None,
            "target_head": self._ref(manifest["target"]),
            "through_seq": events[-1]["seq"],
        }

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        try:
            rows = self.journal.streams(self.workspace, _CATEGORY, limit=limit)
        except (FileNotFoundError, UninitializedJournal):
            return []
        return [self.show(row["id"]) for row in rows]
