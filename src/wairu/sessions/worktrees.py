"""Manage operator-owned Git worktree assignments in the session journal."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from wairu.git_environment import repository_environment
from wairu.sessions.git_worktree_listing import registered_worktrees
from wairu.sessions.journal import (
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.worktree_advice import (
    DEFAULT_PIN_WAIT_SECONDS,
    DEFAULT_REVIEW_CONTEXT_LINES,
    MIN_REVIEW_CONTEXT_LINES,
    WorktreeReviewSize,
    council_advice,
    focus_review_packet,
    pinned_council_id,
    review_packet,
    review_patch,
    review_paths,
    with_recovered_draft,
    worktree_review_context_lines,
    worktree_review_limits,
    worktree_review_pin_wait,
)
from wairu.sessions.worktree_retirement import (
    CANCELLED,
    REQUESTED,
    RETIRED,
    install_fence,
    require_active_assignment,
    require_idle,
    retirement_state,
    worktree_owner,
)
from wairu.sessions.worktree_verifiers import (
    DEFAULT_DIAGNOSTIC_BYTES,
    PROFILED_WORKTREE_CATEGORY,
    ROUND_STARTED,
    VERIFIER_EXIT_FAILURES,
    VERIFIER_FAILURE_STATES,
    VERIFIER_FINISHED,
    VERIFIER_PREVIEW_LIMIT,
    VERIFIER_STARTED,
    collect_verifier_counters,
    check_profile_receipts,
    failed_check,
    failure_pin,
    profile_has_draft_check,
    profile_rounds,
    round_summary,
    run_verifier_command,
    unconfirmed_verifier_pipeline,
    validate_profile,
    verifier_diagnostic_preview,
    verifier_environment,
    verifier_exit_outcome,
    verifier_test_evidence,
    verifier_runs,
)

_CATEGORY = "worktree"
VERIFIED_WORKTREE_CATEGORY = "worktree-verified"
REVIEWER_WORKTREE_CATEGORY = "worktree-profiled-review"
BOUND_REVIEWER_WORKTREE_CATEGORY = "worktree-destination-review"
WORKTREE_CATEGORIES = (
    _CATEGORY, VERIFIED_WORKTREE_CATEGORY, PROFILED_WORKTREE_CATEGORY,
    REVIEWER_WORKTREE_CATEGORY, BOUND_REVIEWER_WORKTREE_CATEGORY,
)
_ASSIGNMENT_BRANCHES = "refs/heads/wairu/assignments/"
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_ASSIGNMENT_ID = re.compile(r"[0-9a-f]{32}")
UNCHECKED_REPAIR = "awaiting_verification"
_PATH_DIFF = (
    "--name-only", "-z", "--no-renames", "--no-relative", "--no-ext-diff", "--no-textconv",
    "--ignore-submodules=none",
)


def recovered_draft_ref(provenance):
    category = "repair-candidates" if provenance["state"] == UNCHECKED_REPAIR else "draft-checks"
    return f"refs/wairu/worktrees/{provenance['assignment']}/{category}/{provenance['run']}"


def _valid_recovered_draft(provenance):
    identifiers = {"batch_id", "assignment", "turn_id", "run"}
    positions = {"member", "generation", "stream_origin", "edit_receipt"}
    commits = {"review_base", "draft_commit"}
    return (isinstance(provenance, dict)
            and provenance.keys() == identifiers | positions | commits | {"workspace", "evidence_sha256", "state", "check"}
            and isinstance(workspace := provenance["workspace"], str) and "\0" not in workspace and Path(workspace).is_absolute()
            and all(isinstance(value := provenance[key], str) and _ASSIGNMENT_ID.fullmatch(value)
                    for key in identifiers)
            and all(type(provenance[key]) is int and provenance[key] > 0 for key in positions)
            and provenance["stream_origin"] <= provenance["generation"]
            and all(isinstance(value := provenance[key], str) and _OID.fullmatch(value) for key in commits)
            and isinstance(digest := provenance["evidence_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            and isinstance(provenance["state"], str)
            and provenance["state"] in {"passed", "unconfirmed", "unavailable", UNCHECKED_REPAIR, *VERIFIER_FAILURE_STATES}
            and isinstance(provenance["check"], str) and bool(provenance["check"]))


def _git(
    cwd: Path,
    *args: str,
    input_data: bytes | None = None,
    input_file: BinaryIO | None = None,
    allowed: tuple[int, ...] = (0,),
    independent: bool = False,
    isolated_config: bool = False,
    c_locale: bool = False,
) -> subprocess.CompletedProcess:
    env = repository_environment()
    if isolated_config:
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1",
                   GIT_ALLOW_PROTOCOL="file")
    if c_locale:
        env["LC_ALL"] = "C"
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(cwd), *args],
            input=input_data,
            stdin=input_file,
            capture_output=True,
            timeout=90,
            env=env,
            start_new_session=independent and os.name == "posix",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Git {args[0]} did not complete in the selected worktree") from exc
    if result.returncode not in allowed:
        detail = os.fsdecode(result.stderr).strip()
        raise ValueError(f"Git {args[0]} failed: {detail or result.returncode}")
    return result


def _git_path(cwd: Path, *args: str) -> Path:
    path = _git(cwd, "rev-parse", "--path-format=absolute", *args).stdout.removesuffix(b"\n")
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


def _file_identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _physical_entries(path: Path, *, skip_nested_git: bool):
    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(path, onerror=walk_error, followlinks=False):
        current = Path(directory)
        if current.resolve() != current:
            raise ValueError("A worktree directory changed during inspection")

        def included(name, *, root_level=current == path):
            if skip_nested_git:
                return name.lower() != ".git"
            return not root_level or name != ".git"

        dirs[:] = sorted(name for name in dirs if included(name))
        for name in sorted([*dirs, *files]):
            if not included(name):
                continue
            file = current / name
            before = file.lstat()
            if stat.S_ISLNK(before.st_mode) and name in dirs:
                dirs.remove(name)
            yield file, before
            if _file_identity(file.lstat()) != _file_identity(before):
                raise ValueError("A worktree entry changed during inspection")


def _hash_file(file: Path, before, digest) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(file, flags), "rb") as source:
        if _file_identity(os.fstat(source.fileno())) != _file_identity(before):
            raise ValueError("A worktree file changed during inspection")
        return hashlib.file_digest(source, lambda: digest).hexdigest()


def _checkout_entry(file, before):
    if stat.S_ISLNK(before.st_mode):
        content = os.readlink(file)
    elif stat.S_ISDIR(before.st_mode):
        content = None
    elif stat.S_ISREG(before.st_mode):
        content = _hash_file(file, before, hashlib.sha256())
    else:
        raise ValueError("Cannot seal a checkout with a special file")
    return before.st_mode, content


def _checkout_line(name, entry):
    return json.dumps([name, *entry], separators=(",", ":")).encode("ascii") + b"\n"


def _checkout_digests(path: Path, source_revisions: dict[str, str]) -> tuple[str, str]:
    """Hash the physical checkout without reading through a symbolic link."""
    digest, restored = hashlib.sha256(), hashlib.sha256()
    remaining = dict(source_revisions)
    for file, before in _physical_entries(path, skip_nested_git=True):
        name = file.relative_to(path).as_posix()
        mode, content = _checkout_entry(file, before)
        actual = _checkout_line(name, (mode, content))
        digest.update(actual)
        if revision := remaining.pop(name, None):
            if not stat.S_ISREG(mode) or before.st_nlink != 1 or not revision.startswith("sha256:"):
                raise ValueError("The reviewed source is no longer a regular worktree file")
            restored.update(_checkout_line(name, (mode, revision.removeprefix("sha256:"))))
        elif source_revisions:
            restored.update(actual)
    if remaining:
        raise ValueError("The reviewed source is missing from the worktree")
    return digest.hexdigest(), (restored if source_revisions else digest).hexdigest()


def _checkout_content(path: Path) -> str:
    return _checkout_digests(path, {})[0]


def _check_checkout_pointer(path: Path) -> None:
    pointer = (path / ".git").lstat()
    if not stat.S_ISREG(pointer.st_mode) or pointer.st_nlink != 1:
        raise ValueError("The linked checkout's Git pointer changed")
    for operation in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_START",
                      "rebase-apply", "rebase-merge", "sequencer", "index.lock"):
        if _git_path(path, "--git-path", operation).exists():
            raise ValueError("Finish the outstanding Git operation before inspecting the committed checkout")


def _tree_entries(path: Path, revision: str, *, paths: tuple[str, ...] = ()) -> dict[str, tuple[str, str]]:
    entries = {}
    scope = ("--full-tree", revision, "--", *paths) if paths else ("-r", "-t", revision)
    for row in _git(path, "ls-tree", "-z", *scope).stdout.split(b"\0"):
        if row:
            entry, name = row.split(b"\t", 1)
            mode, _, oid = entry.decode("ascii").split()
            if mode == "160000":
                raise ValueError("Cannot verify physical contents of a checkout containing submodules")
            entries[os.fsdecode(name)] = mode, oid
    return entries


def _check_tree_content(path: Path, revision: str) -> None:
    # Git status can hide ignored files, index flags and checkout filters.
    entries = _tree_entries(path, revision)
    root = path.lstat()
    for file, info in _physical_entries(path, skip_nested_git=False):
        relative = file.relative_to(path).as_posix()
        if relative not in entries:
            raise ValueError(f"Unretained worktree entry: {relative!r}")
        mode, oid = entries.pop(relative)
        if info.st_dev != root.st_dev:
            raise ValueError(f"Worktree entry crosses a filesystem boundary: {relative!r}")
        if mode == "040000" and stat.S_ISDIR(info.st_mode):
            continue
        digest = hashlib.new("sha1" if len(oid) == 40 else "sha256", usedforsecurity=False)
        if mode == "120000" and stat.S_ISLNK(info.st_mode):
            target = os.fsencode(os.readlink(file))
            digest.update(f"blob {len(target)}\0".encode("ascii") + target)
            actual = digest.hexdigest()
        elif stat.S_ISREG(info.st_mode) and mode == ("100755" if info.st_mode & stat.S_IXUSR else "100644"):
            digest.update(f"blob {info.st_size}\0".encode("ascii"))
            actual = _hash_file(file, info, digest)
        else:
            actual = None
        if actual != oid:
            raise ValueError(f"Worktree entry differs from the retained commit: {relative!r}")
    if entries or _file_identity(path.lstat()) != _file_identity(root):
        raise ValueError("The worktree is incomplete or changed during inspection")


def _check_committed_content(path: Path, head: str) -> None:
    _check_checkout_pointer(path)
    if _git(path, "diff", "--cached", *_PATH_DIFF, head, "--").stdout:
        raise ValueError("The checkout contains staged changes")
    _check_tree_content(path, head)


def _check_owned_paths(scopes, paths) -> None:
    owned = [PurePosixPath(scope) for scope in scopes]
    for path in paths:
        if not any(PurePosixPath(path).is_relative_to(scope) for scope in owned):
            raise ValueError(f"Path outside the assignment: {path!r}")


def _owned_path(raw: str) -> str:
    path = PurePosixPath(raw)
    if not raw or path.is_absolute() or ".." in path.parts or "\x00" in raw or "\\" in raw:
        raise ValueError("Owned paths must be literal repository-relative Git paths")
    return path.as_posix()


def _check_verifiers(events, base, head, sequences, *, required, approving=True):
    if any(type(seq) is not int or seq < 1 for seq in sequences) or len(set(sequences)) != len(sequences):
        raise ValueError("Choose distinct verification receipt sequences")
    if profile := events[0]["body"].get("verification_profile"):
        return check_profile_receipts(events, profile, base, head, sequences, approving=approving, required=required)
    if required and not sequences:
        if approving:
            raise ValueError("Approval requires a passing verification receipt")
        raise ValueError("Select a finished worktree verification receipt")
    if not sequences:
        return []
    runs = verifier_runs(events)
    latest = {}
    for run in runs.values():
        if (run["base"], run["head"]) == (base, head):
            latest[tuple(run["argv"])] = run
    eligible = {
        run["seq"]: run for run in latest.values() if "seq" in run and (not approving or run["state"] == "passed")
    }
    if not set(sequences) <= eligible.keys():
        requirement = "passing" if approving else "finished"
        raise ValueError(f"Verification is stale or lacks a {requirement} receipt for the exact base and head")
    return [eligible[seq] for seq in sorted(sequences)]


def _profile_verification(events, profile, base, head):
    latest = next((entry for entry in reversed(profile_rounds(events))
                   if (entry["base"], entry["head"]) == (base, head)), None)
    if latest is None:
        return {"base": base, "head": head, "state": "pending",
                "checks": [{"name": check["name"], "state": "pending"} for check in profile["checks"]]}
    summary = round_summary(profile, latest, verifier_runs(events))
    passing = [check["seq"] for check in summary["checks"] if check["state"] == "passed"]
    if passing:
        runs = check_profile_receipts(
            events, profile, base, head, passing, approving=True, required=summary["state"] == "passed",
        )
        expected = {check["name"]: check for check in profile["checks"]}
        if any(run["argv"] != expected[run["check"]]["argv"]
               or run["timeout_seconds"] != expected[run["check"]]["timeout_seconds"]
               or run.get("test_summaries") != expected[run["check"]].get("test_summaries")
               or run.get("unavailable_exit_codes") != expected[run["check"]].get("unavailable_exit_codes")
               or run["returncode"] != 0 or run["timed_out"] is not False for run in runs):
            raise ValueError("The verifier receipts differ from the pinned checks")
    return summary


class WorkerCheckoutChanged(ValueError):
    """The current file image differs from the worker's continuation checkpoint."""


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
            with self.journal.transaction() as db:
                row = db.execute(
                    "SELECT category FROM streams WHERE id=? AND workspace=? AND category IN (?, ?, ?, ?, ?)",
                    (assignment, self.workspace, *WORKTREE_CATEGORIES),
                ).fetchone()
            if not row:
                raise ValueError("Unknown stream in this workspace")
            events = list(self.journal.replay(self.workspace, row["category"], assignment))
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise ValueError("Unknown worktree assignment in this repository") from exc
        if not events or events[0]["kind"] != "worktree.reserved":
            raise ValueError("Missing worktree assignment manifest")
        manifest = events[0]["body"]
        version = WORKTREE_CATEGORIES.index(row["category"]) + 1
        if (
            manifest["version"] != version
            or bool(manifest.get("require_verification")) != (version >= 2)
            or ("verification_profile" in manifest) != (version >= 3)
            or ("reviewer_profile" in manifest) != (version >= 4)
        ):
            raise ValueError("Unsupported worktree assignment policy")
        if version >= 3:
            validate_profile(manifest["verification_profile"])
        if "recovered_draft" in manifest:
            recovered = manifest["recovered_draft"]
            if (version < 3 or not _valid_recovered_draft(recovered) or recovered["draft_commit"] != manifest["base"]
                    or recovered["assignment"] == assignment
                    or not profile_has_draft_check(manifest["verification_profile"], recovered["check"])):
                raise ValueError("Invalid recovered worktree draft provenance")
        if version >= 4:
            policy = manifest["reviewer_profile"]
            if policy.get("version") != version - 3 or policy.get("sha256") != contract_digest({
                key: value for key, value in policy.items() if key != "sha256"
            }):
                raise ValueError("Recorded reviewer profile digest changed")
        return events

    def _append(
        self, manifest: dict[str, Any], tail: int, command: str, kind: str, body: dict[str, Any],
        *, before_insert=None,
    ) -> int:
        return self.journal.append(
            stream=manifest["assignment"], workspace=self.workspace, parent=manifest["target"],
            category=WORKTREE_CATEGORIES[manifest["version"] - 1],
            expected_tail=tail, command=command, kind=kind, body=body,
            before_insert=before_insert,
        )

    def _registered(self) -> list[dict[str, bytes]]:
        # Newer Git lists worktrees NUL-separated, so no byte sequence in a
        # registered path can forge another field or row.
        result = _git(self.origin, "worktree", "list", "--porcelain", "-z", allowed=(0, 129))
        if not result.returncode:
            rows = []
            for entry in result.stdout.removesuffix(b"\0\0").split(b"\0\0"):
                fields = {}
                for field in entry.split(b"\0"):
                    key, _, value = field.partition(b" ")
                    fields[key.decode("ascii")] = value
                rows.append(fields)
            return rows
        # Older Git (e.g. 2.34) rejects -z, and its line-delimited output
        # prints raw paths, so reconstruct the same records from Git's own
        # administrative files instead of parsing untrusted text.
        return registered_worktrees(_git, self.origin, self.common)

    def _ref(self, ref: str) -> str | None:
        rows = _git(
            self.origin, "for-each-ref", "--format=%(refname)%00%(objectname)%00%(symref)", "--", ref,
        ).stdout
        for row in rows.split(b"\n"):
            name, _, rest = row.partition(b"\0")
            if name == ref.encode():
                oid, _, symref = rest.partition(b"\0")
                if symref:
                    raise ValueError(f"Expected a direct Git ref: {ref}")
                return _exact_oid(oid)
        return None

    def target_branch(self, target: str | None = None) -> tuple[str, str]:
        """Resolve an existing local branch without changing the checkout."""
        if target is None:
            result = _git(self.origin, "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1))
            if result.returncode:
                raise ValueError("HEAD is detached. Choose an existing local branch.")
            target = os.fsdecode(result.stdout.removesuffix(b"\n"))
        target = target if target.startswith("refs/heads/") else f"refs/heads/{target}"
        _git(self.origin, "check-ref-format", target)
        base = self._ref(target)
        if base is None:
            raise ValueError("Choose an existing local target branch")
        _git(self.origin, "cat-file", "-e", f"{base}^{{commit}}")
        return target, base

    def _transaction(self, *commands: str) -> None:
        # Every ref and object ID passed here is either generated or Git-validated.
        updates = "".join(f"option no-deref\n{command}\n" for command in commands)
        script = f"start\n{updates}prepare\ncommit\n"
        _git(self.origin, "update-ref", "--stdin", input_data=script.encode("utf-8"))

    def _check_destination(self, path: Path) -> None:
        if path.exists() or path.is_symlink() or not path.parent.is_dir():
            raise ValueError("Choose an unused worktree directory with an existing parent")
        for row in self._registered():
            registered = Path(os.fsdecode(row["worktree"])).resolve()
            if path.is_relative_to(registered):
                raise ValueError("Choose a directory outside existing worktrees")

    def _live_tree(self, manifest: dict[str, Any], *, status: bool = True) -> tuple[str, str | None, bytes]:
        path = Path(manifest["path"])
        for row in self._registered():
            if Path(os.fsdecode(row["worktree"])) != path:
                continue
            if path.is_symlink() or not path.is_dir():
                return "missing", None, b""
            if "prunable" in row:
                return "mismatch", None, b""
            try:
                if _git_path(path, "--show-toplevel") != path:
                    return "mismatch", None, b""
                if _git_path(path, "--git-common-dir") != self.common:
                    return "mismatch", None, b""
                head = _exact_oid(_git(path, "rev-parse", "--verify", "HEAD").stdout)
                branch = _git(path, "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1))
                expected = manifest["branch"].encode()
                if row.get("branch") == expected and branch.stdout.removesuffix(b"\n") == expected:
                    return "ready", head, _tree_status(path) if status else b""
                if "detached" in row and branch.returncode == 1:
                    for operation in ("rebase-merge", "rebase-apply"):
                        head_name = _git_path(path, "--git-path", f"{operation}/head-name")
                        if head_name.is_file() and head_name.read_bytes().strip() == expected:
                            return "rebasing", head, _tree_status(path) if status else b""
                return "mismatch", None, b""
            except (OSError, ValueError):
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
                commands = [f"create {branch} {base}", f"create {allocation} {base}"]
                if recovered := manifest.get("recovered_draft"):
                    ref = recovered_draft_ref(recovered)
                    if self._ref(ref) != base:
                        raise ValueError("The source draft ref changed before provisioning")
                    commands.append(f"verify {ref} {base}")
                self._transaction(*commands)
            elif self._ref(branch) != base:
                raise ValueError("The reserved assignment branch changed")
            _git(self.origin, "worktree", "add", "--", str(path), branch.removeprefix("refs/heads/"))
            state, head, dirty = self._live_tree(manifest)
        if self._ref(allocation) != base or state != "ready" or head != base or dirty:
            raise ValueError("The reserved worktree does not match its clean checkout at the pinned base")
        if "recovered_draft" in manifest:
            _check_committed_content(path, base)
        self._append(manifest, 1, "ready", "worktree.ready", {})

    def _reserve(self, assignment, path, target, base, owned, version, **policy):
        baseline = _tree_status(self.origin)
        manifest = {
            **policy, "version": version, "assignment": assignment, "origin": str(self.origin),
            "path": str(path), "target": target, "branch": _ASSIGNMENT_BRANCHES + assignment,
            "base": base, "owned_paths": owned,
            "origin_head": _exact_oid(_git(self.origin, "rev-parse", "--verify", "HEAD").stdout),
            "origin_dirty": bool(baseline), "origin_status_sha256": hashlib.sha256(baseline).hexdigest(),
        }
        self._append(manifest, 0, "reserve", "worktree.reserved", manifest)
        self._provision_reserved(manifest)
        return self.show(assignment)

    def _provision_reserved(self, manifest):
        try:
            self._provision(manifest)
        except ValueError as exc:
            raise ValueError(f"Worktree assignment {manifest['assignment']} was reserved. {exc}") from exc

    def create(
        self, path: Path, target: str | None, owned_paths: list[str], require_verification: bool = False,
        verification_profile: dict | None = None,
        reviewer_profile: dict | None = None,
        *, tower_id: str | None = None,
        reservation: tuple[str, str] | None = None,
        review_limits: dict | None = None,
        review_pin_wait_seconds: int | float | None = None,
        review_context_lines: int = DEFAULT_REVIEW_CONTEXT_LINES,
    ) -> dict[str, Any]:
        review_context_lines = worktree_review_context_lines(review_context_lines)
        if review_limits is not None:
            review_limits = worktree_review_limits(review_limits)
        if review_pin_wait_seconds is not None:
            review_pin_wait_seconds = worktree_review_pin_wait(review_pin_wait_seconds)
        version = 2 if require_verification else 1
        if verification_profile is not None:
            validate_profile(verification_profile)
            require_verification = True
            version = 3
        if reviewer_profile is not None:
            if verification_profile is None:
                raise ValueError("A reviewer profile requires a pinned verifier profile")
            version = 5 if reviewer_profile["version"] == 2 else 4
        if tower_id is not None and not _ASSIGNMENT_ID.fullmatch(tower_id):
            raise ValueError("Invalid Tower identifier")
        if reservation is not None and (not _ASSIGNMENT_ID.fullmatch(reservation[0]) or not _OID.fullmatch(reservation[1])):
            raise ValueError("Invalid planned assignment or base commit")
        owned = sorted({_owned_path(raw) for raw in owned_paths}) or ["."]
        if path.is_symlink():
            raise ValueError("Choose an unused worktree directory")
        path = path.resolve()
        with self.coordinator.claim():
            self._check_destination(path)
            target, base = self.target_branch(target)
            if reservation is not None and base != reservation[1]:
                raise ValueError("The local target advanced before provisioning the planned assignment")
            assignment = reservation[0] if reservation else uuid.uuid4().hex
            return self._reserve(assignment, path, target, base, owned, version,
                **({"require_verification": True} if require_verification else {}),
                **({"verification_profile": verification_profile} if verification_profile is not None else {}),
                **({"reviewer_profile": reviewer_profile} if reviewer_profile is not None else {}),
                **({"review_limits": review_limits} if review_limits is not None else {}),
                **({"review_pin_wait_seconds": review_pin_wait_seconds} if review_pin_wait_seconds is not None else {}),
                review_context_lines=review_context_lines,
                **({"tower_id": tower_id} if tower_id is not None else {}),
            )

    def recover_draft(self, path: Path, provenance: dict, *, verification_profile: dict | None = None) -> dict:
        """Provision a clean assignment from retained draft evidence."""
        if not _valid_recovered_draft(provenance) or path.is_symlink():
            raise ValueError("Choose an unused worktree directory and a valid checked draft")
        needs_replacement = provenance["state"] == "unconfirmed"
        unavailable = provenance["state"] == "unavailable"
        if needs_replacement and verification_profile is None:
            raise ValueError("Use a replacement verifier profile that preserves the test runner's exit")
        if verification_profile is not None:
            if provenance["state"] not in {"timed_out", "unavailable", "unconfirmed"}:
                raise ValueError("A replacement verifier profile requires an unavailable check, timeout, or unconfirmed test exit")
            validate_profile(verification_profile)
            if not profile_has_draft_check(verification_profile, provenance["check"]):
                raise ValueError("The replacement profile must include the original draft check")
        path = path.resolve()
        source_id = provenance["assignment"]
        assignment = uuid.uuid5(uuid.NAMESPACE_URL,
                                f"wairu:recovered-worktree:{self.common}:{source_id}:{provenance['run']}:{path}").hex
        with self.coordinator.claim():
            source = self._events(source_id)[0]["body"]
            policy = {key: source[key] for key in ("require_verification", "verification_profile", "reviewer_profile",
                                                   "review_limits", "review_pin_wait_seconds", "review_context_lines")
                      if key in source}
            if not profile_has_draft_check(policy.get("verification_profile"), provenance["check"]):
                raise ValueError("The source verifier is not in the original assignment's pinned profile")
            if needs_replacement or unavailable or provenance["state"] == UNCHECKED_REPAIR:
                from wairu.sessions.swarm_draft_recovery import recovered_draft_feedback_in

                if needs_replacement and verification_profile["sha256"] == policy["verification_profile"]["sha256"]:
                    raise ValueError("Use a different verifier profile that preserves the test runner's exit")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    feedback = recovered_draft_feedback_in(db, self.journal, provenance)
                    if needs_replacement and not unconfirmed_verifier_pipeline(feedback):
                        raise ValueError("The selected draft has no settled test pipeline result")
            if verification_profile is not None:
                policy["verification_profile"] = verification_profile
            base = provenance["draft_commit"]
            review_base = source.get("recovered_draft", {}).get("review_base", source["base"])
            if provenance["review_base"] != review_base:
                raise ValueError("The recovery review base differs from the original assignment")
            with self.journal.transaction() as db:
                exists = db.execute("SELECT 1 FROM streams WHERE id=?", (assignment,)).fetchone()
            if exists:
                events = self._events(assignment)
                prior = events[0]["body"]
                if prior.get("recovered_draft") != provenance or prior["path"] != str(path):
                    raise ValueError("The existing recovered assignment differs from the requested draft")
                if prior["verification_profile"] != policy["verification_profile"]:
                    raise ValueError("The existing recovered assignment uses a different verifier profile")
                if len(events) == 1:
                    self._provision_reserved(prior)
                return self.show(assignment)
            self._check_destination(path)
            target, target_head = self.target_branch(source["target"])
            self._check_ancestry(source, review_base, target_head)
            self._check_ancestry(source, source["base"], base)
            self._changed_paths(source, review_base, base)
            return self._reserve(assignment, path, target, base, source["owned_paths"], source["version"],
                                 **policy, recovered_draft=provenance)

    def retry(self, assignment: str) -> dict[str, Any]:
        with self.coordinator.claim():
            events = self._events(assignment)
            if len(events) == 1:
                self._provision(events[0]["body"])
            return self.show(assignment)

    def show(self, assignment: str) -> dict[str, Any]:
        events = self._events(assignment)
        manifest = events[0]["body"]
        retirement = retirement_state(events)
        if retirement and retirement["state"] == "retired":
            state, head, dirty = "retired", retirement["head"], None
        else:
            state, head, dirty = self._live_tree(manifest)
            dirty = bool(dirty) if head is not None else None
            if retirement and retirement["state"] == "retire_pending":
                state = "retire_pending"
        verifications = verifier_runs(events)
        rounds = profile_rounds(events)
        current_rounds = {(entry["base"], entry["head"]): entry["round"] for entry in rounds}
        return {
            **manifest,
            "provisioned": len(events) > 1,
            "state": state if len(events) > 1 else "reserved",
            "head": head,
            "dirty": dirty,
            **({"retirement": {key: value for key, value in retirement.items() if key != "location"}}
               if retirement else {}),
            "target_head": self._ref(manifest["target"]),
            "reviews": [
                {"seq": event["seq"], **event["body"]}
                for event in events if event["kind"] == "worktree.reviewed"
            ],
            "prepared": [
                {"seq": event["seq"], **event["body"]}
                for event in events if event["kind"] == "worktree.prepared"
            ],
            **({"verifications": [
                {key: value for key, value in run.items() if key not in {"stdout", "stderr"}}
                for run in verifications.values()
            ]} if verifications else {}),
            **({"verification_rounds": [
                round_summary(manifest["verification_profile"], entry, verifications,
                              superseded=current_rounds[entry["base"], entry["head"]] != entry["round"])
                for entry in rounds
            ]} if rounds else {}),
            "through_seq": events[-1]["seq"],
        }

    def _retirement_checkout(self, manifest, head, *, location=None, allow_absent=False) -> list[int] | None:
        path = Path(manifest["path"])
        if self.origin.is_relative_to(path):
            raise ValueError("Run retirement from another checkout in the same repository")
        if path.resolve() != path:
            raise ValueError("The worktree path no longer matches its recorded location")
        row = next((row for row in self._registered() if os.fsdecode(row["worktree"]) == str(path)), None)
        if row is None and allow_absent and not path.exists() and not path.is_symlink():
            return None
        if row is None or "locked" in row or row.get("branch") != manifest["branch"].encode():
            raise ValueError("The original unlocked worktree is required for retirement")
        if row["HEAD"] != head.encode():
            raise ValueError("The worktree no longer points to the selected commit")
        state, current, _ = self._live_tree(manifest, status=False)
        if state != "ready" or current != head:
            raise ValueError("The original worktree no longer points to the selected commit")
        info = path.lstat()
        identity = [info.st_dev, info.st_ino]
        if location is not None and identity != location:
            raise ValueError("The worktree directory was replaced after retirement was requested")
        _check_committed_content(path, head)
        return identity

    def _retirement_leases(self, stack, assignment, events, owner):
        ids = [uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:{scope}:{self.workspace}:{assignment}").hex
               for scope in ("verify-profile", "worktree-handoff-worker")]
        ids.extend(uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:verify:{self.workspace}:{assignment}:{run}").hex
                   for run, receipt in verifier_runs(events).items() if receipt["state"] == "unconfirmed")
        if owner:
            ids.append(owner[0])
        for id_ in ids:
            stack.enter_context(JournalWriter(self.journal, self.workspace, "", _CATEGORY, id_).claim())

    def _retirement_owner(self, manifest, events, request_seq):
        assignment = manifest["assignment"]
        published = {event["body"]["review_seq"] for event in events if event["kind"] == "worktree.prepared"}
        for event in events:
            seq = event["seq"]
            if (event["kind"] == "worktree.reviewed" and event["body"]["decision"] == "approve"
                and seq not in published and self._ref(f"refs/wairu/worktrees/{assignment}/prepared/{seq}") is not None):
                if request_seq is not None:
                    raise ValueError(f"Cancel retirement request {request_seq} before recovering the interrupted publication")
                raise ValueError(f"Recover the interrupted publication with wairu worktree prepare {assignment} --review {seq}")
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            owner = worktree_owner(db, assignment)
            require_idle(db, self.workspace, assignment, owner)
        return owner

    def retirement_candidate(self, assignment: str) -> dict[str, Any]:
        """Read the exact retirement input, checking feasibility without reserving it."""
        events = self._events(assignment)
        manifest = events[0]["body"]
        if len(events) == 1:
            raise ValueError("Worktree provisioning is incomplete")
        previous = retirement_state(events)
        if previous and previous["state"] == "retired":
            raise ValueError("The checkout is already retired")
        if previous and previous["state"] == "retire_pending":
            at, head = previous["at"], previous["head"]
            request_seq, location = previous["request_seq"], previous["location"]
            retained = self._ref(previous["ref"])
            if retained is not None and retained != head:
                raise ValueError("The retained worktree commit ref changed")
        else:
            state, head, _ = self._live_tree(manifest, status=False)
            if state != "ready" or head is None:
                raise ValueError(f"The worktree is {state}")
            at, request_seq, location, retained = events[-1]["seq"], None, None, None
        self._retirement_owner(manifest, events, request_seq)
        self._retirement_checkout(manifest, head, location=location, allow_absent=retained == head)
        return {"assignment": assignment, "at": at, "head": head, "path": manifest["path"]}

    def retire(self, assignment: str, at: int, head: str) -> dict[str, Any]:
        """Remove only the approved checkout and keep its commit and receipts."""
        if type(at) is not int or at < 1 or not _OID.fullmatch(head):
            raise ValueError("Retirement requires the observed journal sequence and exact head object ID")
        with self.coordinator.claim(), ExitStack() as stack:
            events = self._events(assignment)
            manifest, tail = events[0]["body"], events[-1]["seq"]
            pin = f"refs/wairu/worktrees/{assignment}/retired/{at}"
            previous = retirement_state(events)
            request = {"at": at, "head": head, "ref": pin}
            if previous and previous["state"] != "cancelled":
                if any(previous[key] != value for key, value in request.items()):
                    raise ValueError("Use the exact retirement sequence and commit already recorded")
                if previous["state"] == "retired":
                    if self._ref(pin) != head:
                        raise ValueError("The retained worktree commit ref changed")
                    return self.show(assignment)
                request_seq = previous["request_seq"]
                location = previous["location"]
            else:
                if tail != at or len(events) == 1:
                    raise ValueError("Retirement requires the current provisioned worktree sequence")
                request_seq = None
            owner = self._retirement_owner(manifest, events, request_seq)
            self._retirement_leases(stack, assignment, events, owner)
            if request_seq is None:
                location = self._retirement_checkout(manifest, head)

                def admit(db):
                    require_idle(db, self.workspace, assignment, owner)
                    install_fence(db)

                request_seq = tail = self._append(
                    manifest, tail, f"retire:{at}", REQUESTED, {**request, "location": location}, before_insert=admit,
                )
            retained = self._ref(pin)
            if retained is None:
                if previous and previous["state"] == "retire_pending":
                    self._retirement_checkout(manifest, head, location=location)
                self._transaction(f"verify {manifest['branch']} {head}", f"create {pin} {head}")
            elif retained != head:
                raise ValueError("The retained worktree commit ref changed")
            path = Path(manifest["path"])
            if self._retirement_checkout(manifest, head, location=location, allow_absent=True) is not None:
                _git(self.origin, "worktree", "remove", "--", str(path))
            if (self._retirement_checkout(manifest, head, location=location, allow_absent=True) is not None
                    or self._ref(pin) != head):
                raise ValueError("The worktree removal or retained commit could not be confirmed")
            self._append(manifest, tail, f"retired:{at}", RETIRED, {"request_seq": request_seq})
            return self.show(assignment)

    def cancel_retirement(self, assignment: str, at: int) -> dict[str, Any]:
        """Release the reservation while the original checkout still exists."""
        with self.coordinator.claim():
            events = self._events(assignment)
            previous = retirement_state(events)
            if type(at) is not int or not previous or previous["request_seq"] != at or previous["state"] == "retired":
                raise ValueError("Choose the exact pending retirement request sequence")
            if previous["state"] != "cancelled":
                manifest = events[0]["body"]
                if self._live_tree(manifest, status=False)[0] != "ready":
                    raise ValueError("The original registered checkout must still exist to cancel retirement")
                info = Path(manifest["path"]).lstat()
                if [info.st_dev, info.st_ino] != previous["location"]:
                    raise ValueError("The worktree directory was replaced after retirement was requested")
                self._append(manifest, events[-1]["seq"], f"retire-cancel:{at}", CANCELLED, {"request_seq": at})
            return self.show(assignment)

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        try:
            rows = [
                row for category in WORKTREE_CATEGORIES
                for row in self.journal.streams(self.workspace, category, limit=limit)
            ]
        except (FileNotFoundError, UninitializedJournal):
            return []
        rows.sort(key=lambda row: row["id"])
        rows.sort(key=lambda row: row["created"], reverse=True)
        return [self.show(row["id"]) for row in rows[:limit]]

    def bind_worker(self, assignment: str, *, target: tuple[str, str] | None = None) -> dict[str, Any]:
        current = self.show(assignment)
        if current["state"] != "ready" or current["dirty"] or current["head"] != current["base"]:
            raise ValueError("A new worker needs a clean assignment at its original base")
        if target is not None:
            branch, head = target
            if current["target"] != branch or current["base"] != head or current["target_head"] != head:
                raise ValueError("A new Tower mission needs an assignment created at the current Tower base")
        return {
            key: current[key] for key in ("assignment", "path", "branch", "base", "owned_paths")
        } | {"common": str(self.common)}

    def check_worker_checkout(self, binding: dict) -> None:
        with self.journal.transaction() as db:
            require_active_assignment(db, binding["assignment"])
        state, head, _ = self._live_tree(binding, status=False)
        expected = binding.get("checkpoint", {}).get("head", binding["base"])
        if binding["common"] != str(self.common) or state != "ready" or head != expected:
            raise WorkerCheckoutChanged("The worker's registered checkout or base changed")

    def worker_checkpoint(self, binding: dict, *, advance: bool = False) -> dict:
        return self._worker_checkpoint(binding, advance=advance)[0]

    def verify_review_drift(self, binding: dict, original: dict, sources: dict[str, str]) -> dict:
        checkpoint, original_content = self._worker_checkpoint(binding, sources=sources)
        if {**checkpoint, "content_sha256": original_content} != original:
            raise ValueError("The checkout changed outside the reviewed sources")
        return checkpoint

    def _worker_checkpoint(self, binding, *, advance=False, sources=None):
        with self.journal.transaction() as db:
            require_active_assignment(db, binding["assignment"])
        state, head, _ = self._live_tree(binding, status=False)
        expected = binding.get("checkpoint", {}).get("head", binding["base"])
        if binding["common"] != str(self.common) or state != "ready" or (head != expected and not advance):
            raise WorkerCheckoutChanged("The worker's registered checkout or base changed")
        if head != expected:
            self._check_ancestry(binding, expected, head)
            self._changed_paths(binding, expected, head, require_changes=False)
        path = Path(binding["path"])
        index_check = ("diff", "--cached", *_PATH_DIFF, head, "--")
        if _git(path, *index_check).stdout:
            raise WorkerCheckoutChanged("A writable continuation requires an unstaged or committed checkout")
        content, restored = _checkout_digests(path, sources or {})
        if self._live_tree(binding, status=False)[:2] != (state, head) or _git(path, *index_check).stdout:
            raise WorkerCheckoutChanged("The worktree changed during inspection")
        return {"version": 1, "head": head, "content_sha256": content}, restored

    def _writer_rebase_checkpoint(self, assignment, source, previous, head):
        if source is None or head is None or head == previous["head"]:
            return None
        from wairu.sessions.tower_rebase import standalone_writer_rebase

        with self.journal.transaction() as db:
            db.execute("BEGIN")
            replay = standalone_writer_rebase(db, self.workspace, assignment, source, previous, head)
        if replay is None:
            return None
        checkpoint, refs = replay
        if any(self._ref(ref) != revision for ref, revision in refs):
            raise ValueError("The writer's recorded rebase proof changed")
        return checkpoint

    def continue_worker(self, binding: dict, previous: dict, *, source=None) -> dict:
        if source is not None:
            _, head, _ = self._live_tree(binding, status=False)
            rebased = self._writer_rebase_checkpoint(binding["assignment"], source, previous, head)
            if rebased is not None:
                current = {**binding, "checkpoint": rebased}
                if self.worker_checkpoint(current) != rebased:
                    raise WorkerCheckoutChanged("The checkout differs from the writer's rebased files")
                return current
        checkpoint = self.worker_checkpoint(binding, advance=True)
        if checkpoint["content_sha256"] != previous["content_sha256"]:
            raise WorkerCheckoutChanged("The checkout differs from the settled worker's files")
        return {**binding, "checkpoint": checkpoint}

    def _check_revisions(self, manifest: dict[str, Any], base: str, head: str) -> None:
        with self.journal.transaction() as db:
            require_active_assignment(db, manifest["assignment"])
        state, worktree_head, dirty = self._live_tree(manifest)
        if state != "ready" or dirty:
            raise ValueError("The assignment is not a clean checkout")
        if worktree_head != head:
            raise ValueError("Assignment head changed. Review the new commit")
        if self._ref(manifest["target"]) != base:
            raise ValueError("Target advanced. Rebase in the assignment and review against the new base")

    def _check_ancestry(self, manifest, base, head):
        review_base = manifest.get("recovered_draft", {}).get("review_base", manifest["base"])
        for ancestor, descendant in ((review_base, base), (base, head)):
            if _git(self.origin, "merge-base", "--is-ancestor", ancestor, descendant, allowed=(0, 1)).returncode:
                raise ValueError("The assignment must descend from the current target and original base")

    def verification(self, assignment: str, run: str) -> dict[str, Any]:
        runs = verifier_runs(self._events(assignment))
        if run not in runs:
            raise ValueError("Unknown verifier run for this assignment")
        return runs[run]

    def review_verifications(self, assignment: str, base: str, head: str, run_ids: tuple[str, ...]) -> list[dict]:
        """Read current completed checks for an exact committed review."""
        with self.coordinator.claim(wait_seconds=10):
            events = self._events(assignment)
            manifest = events[0]["body"]
            self._check_revisions(manifest, base, head)
            runs = verifier_runs(events)
            selected = [runs.get(run, {}) for run in run_ids]
            if any(run.get("state") not in {"passed", *VERIFIER_EXIT_FAILURES} or "seq" not in run for run in selected):
                raise ValueError("Choose a finished passing or failing verifier run for this assignment")
            return _check_verifiers(events, base, head, [run["seq"] for run in selected], required=False, approving=False)

    def failed_writer_check(self, assignment, checkpoint, run_id, *, source=None):
        """Prove that a failed check applies to the settled, committed writer result."""
        [check] = self.failed_writer_checks(assignment, checkpoint, run_id=run_id, source=source)
        return check

    def failed_writer_checks(self, assignment, checkpoint, *, run_id=None, source=None):
        with self.coordinator.claim(wait_seconds=10):
            events = self._events(assignment)
            manifest = events[0]["body"]
            if not (profile := manifest.get("verification_profile")):
                raise ValueError("Verifier feedback requires a pinned profile for the writer's worktree")
            base, head, _, _ = self._committed_submission(manifest, checkpoint, source=source)
            run_ids = [run_id] if run_id is not None else [
                check["run"] for check in _profile_verification(events, profile, base, head)["checks"]
                if check["state"] in VERIFIER_FAILURE_STATES
            ]
            return [(failure_pin(assignment, run), run) for run in (
                failed_check(events, profile, base, head, selected) for selected in run_ids
            )]

    def seal_task_submission(self, binding):
        assignment = binding["assignment"]
        manifest = self._events(assignment)[0]["body"]
        return {
            "assignment": assignment, "checkpoint": self.worker_checkpoint(binding),
            "required": bool(manifest.get("require_verification")),
        }

    def _committed_submission(self, manifest, checkpoint, *, source=None):
        base = self._ref(manifest["target"])
        _, head, _ = self._live_tree(manifest, status=False)
        if not base or not head:
            raise ValueError("The assignment or its target has no current commit")
        self._check_revisions(manifest, base, head)
        self._check_ancestry(manifest, base, head)
        paths, touched = self._changed_paths(manifest, base, head)
        checkpoint = self._writer_rebase_checkpoint(manifest["assignment"], source, checkpoint, head) or checkpoint
        current = self.worker_checkpoint({**manifest, "common": self.workspace, "checkpoint": checkpoint}, advance=True)
        if current["head"] != head or current["content_sha256"] != checkpoint["content_sha256"]:
            raise ValueError("The current checkout differs from the submitted files")
        _check_committed_content(Path(manifest["path"]), head)
        return base, head, paths, touched

    @contextmanager
    def task_verification(self, submission):
        """Inspect check receipts for the exact contents sealed when the worker submitted."""
        assignment = submission["assignment"]
        with self.coordinator.claim(wait_seconds=10):
            events = self._events(assignment)
            manifest = events[0]["body"]
            info = {"assignment": assignment, "required": bool(manifest.get("require_verification"))}
            if submission["required"] != info["required"]:
                raise ValueError("The submitted worktree verification policy changed")
            try:
                base, head, _, _ = self._committed_submission(manifest, submission["checkpoint"])
                self._transaction(f"verify {manifest['branch']} {head}", f"verify {manifest['target']} {base}")
            except (ValueError, OSError) as exc:
                yield {**info, "state": "unavailable", "reason": str(exc), "checks": []}
                return
            if profile := manifest.get("verification_profile"):
                summary = _profile_verification(events, profile, base, head)
            else:
                latest = {tuple(run["argv"]): run for run in verifier_runs(events).values()
                          if (run["base"], run["head"]) == (base, head)}
                checks = [{**{key: run[key] for key in ("run", "state", "seq") if key in run},
                           **verifier_test_evidence(run)}
                          for run in latest.values()]
                passing = [check["seq"] for check in checks if check["state"] == "passed"]
                if passing:
                    _check_verifiers(events, base, head, passing, required=True)
                state = "passed" if passing else "pending" if not checks else "unconfirmed" if any(
                    check["state"] == "unconfirmed" for check in checks
                ) else "failed"
                summary = {"base": base, "head": head, "state": state, "checks": checks}
            yield {**info, **summary}

    @contextmanager
    def current_verification(self, assignment: str, base: str, head: str, profile_sha256: str):
        """Hold the workspace coordinator while a caller adopts the latest exact verifier round."""
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("Verification requires the exact base and head object IDs")
        with self.coordinator.claim(wait_seconds=10):
            events = self._events(assignment)
            manifest = events[0]["body"]
            profile = manifest.get("verification_profile")
            if profile is None or profile["sha256"] != profile_sha256:
                raise ValueError("The assignment differs from the goal's pinned verifier profile")
            self._check_revisions(manifest, base, head)
            self._check_ancestry(manifest, base, head)
            self._changed_paths(manifest, base, head)
            yield _profile_verification(events, profile, base, head)

    def verify(
        self, assignment: str, base: str, head: str, argv: list[str], timeout: int, run: str | None = None,
    ) -> dict[str, Any]:
        run = uuid.uuid4().hex if run is None else run
        return self._verify(assignment, base, head, argv, timeout, run)

    def verify_profile(self, assignment, base, head, round_id=None):
        """Run or reopen one ordered round of the operator's pinned verifier."""
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("Verification requires the exact base and head object IDs")
        lease_id = uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:verify-profile:{self.workspace}:{assignment}")
        lease = JournalWriter(self.journal, self.workspace, "", _CATEGORY, lease_id.hex)
        with lease.claim():
            with self.coordinator.claim(wait_seconds=10):
                events = self._events(assignment)
                manifest = events[0]["body"]
                if not (profile := manifest.get("verification_profile")):
                    raise ValueError("The assignment has no pinned verifier profile")
                digest = profile["sha256"]
                if round_id is None:
                    round_id = uuid.uuid5(lease_id, f"{base}:{head}:{digest}").hex
                if not _ASSIGNMENT_ID.fullmatch(round_id):
                    raise ValueError("A verifier round ID must be 32 lowercase hexadecimal characters")
                round_request = {"round": round_id, "base": base, "head": head, "profile_sha256": digest}
                rounds = profile_rounds(events)
                if previous := next((entry for entry in rounds if entry["round"] == round_id), None):
                    if any(previous[key] != value for key, value in round_request.items()):
                        raise ValueError("Verifier round ID already belongs to different inputs")
                    latest = next(entry for entry in reversed(rounds) if (entry["base"], entry["head"]) == (base, head))
                    if latest["round"] != round_id:
                        return round_summary(profile, previous, verifier_runs(events), superseded=True)
                    admission = previous
                else:
                    self._check_revisions(manifest, base, head)
                    self._check_ancestry(manifest, base, head)
                    self._changed_paths(manifest, base, head)
                    seq = self._append(manifest, events[-1]["seq"], f"verify-round:{round_id}", ROUND_STARTED,
                                       round_request)
                    admission = {**round_request, "admitted_seq": seq}
            for check in profile["checks"]:
                name = check["name"]
                run = uuid.uuid5(uuid.UUID(round_id), name).hex
                self._verify(
                    assignment, base, head, check["argv"], check["timeout_seconds"], run,
                    profile_fields={"round": round_id, "profile_sha256": digest, "check": name},
                    report=check.get("report"), diagnostic_head_bytes=check.get("diagnostic_head_bytes"),
                    diagnostic_bytes=check.get("diagnostic_bytes"), test_summaries=check.get("test_summaries"),
                    unavailable_exit_codes=check.get("unavailable_exit_codes"),
                )
            return round_summary(profile, admission, verifier_runs(self._events(assignment)))

    def _verify(
        self, assignment, base, head, argv, timeout, run, *,
        profile_fields=None, report=None, diagnostic_head_bytes=None, diagnostic_bytes=None, test_summaries=None,
        unavailable_exit_codes=None,
    ):
        if not _ASSIGNMENT_ID.fullmatch(run):
            raise ValueError("A verifier run ID must be 32 lowercase hexadecimal characters")
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("Verification requires the exact base and head object IDs")
        if not argv or not argv[0] or any("\x00" in arg for arg in argv) or not 1 <= timeout <= 3600:
            raise ValueError("Choose verifier arguments and a timeout of 1 to 3600 seconds")
        options = {key: value for key, value in (
            ("report", report), ("diagnostic_head_bytes", diagnostic_head_bytes), ("diagnostic_bytes", diagnostic_bytes),
            ("test_summaries", test_summaries),
            ("unavailable_exit_codes", unavailable_exit_codes),
        ) if value is not None}
        request = {"run": run, "base": base, "head": head, "argv": argv, "timeout_seconds": timeout,
                   **(profile_fields or {}), **options}
        lease_id = uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:verify:{self.workspace}:{assignment}:{run}")
        lease = JournalWriter(self.journal, self.workspace, "", _CATEGORY, lease_id.hex)
        with lease.claim():
            with self.coordinator.claim(wait_seconds=10):
                events = self._events(assignment)
                manifest = events[0]["body"]
                if manifest.get("verification_profile") and profile_fields is None:
                    raise ValueError("Use verify-profile for an assignment with a pinned profile")
                if previous := verifier_runs(events).get(run):
                    if any(previous[key] != value for key, value in request.items()):
                        raise ValueError("Verifier run ID already belongs to different inputs")
                    return previous
                self._check_revisions(manifest, base, head)
                self._check_ancestry(manifest, base, head)
                pin = f"refs/wairu/worktrees/{assignment}/verifiers/{run}"
                pin_head = self._ref(pin)
                self._transaction(
                    f"verify {manifest['branch']} {head}", f"verify {manifest['target']} {base}",
                    f"create {pin} {head}" if pin_head is None else f"verify {pin} {head}",
                )
                admitted = self._append(
                    manifest, events[-1]["seq"], f"verify:{run}", VERIFIER_STARTED, request,
                )
            result = self._execute_verifier(head, argv, timeout, **options)
            with self.coordinator.claim(wait_seconds=10):
                tail = self._events(assignment)[-1]["seq"]
                seq = self._append(
                    manifest, tail, f"verify:{run}:result", VERIFIER_FINISHED, {"run": run, **result},
                )
        return {**request, "admitted_seq": admitted, "seq": seq, **result}

    def _checkout_verifier_snapshot(self, checkout: Path, hooks: Path, head: str) -> Path:
        try:
            _git(self.origin, "clone", "--quiet", "--shared", "--no-checkout", "--no-tags", "--",
                 str(self.common), str(checkout), c_locale=True)
            _git(checkout, "-c", f"core.hooksPath={hooks}", "checkout", "--quiet", "--detach", head, c_locale=True)
        except ValueError as exc:
            if "ignoring alternate object stores, nesting too deep" not in str(exc):
                raise
            # The verifier clone added one edge to an otherwise readable object store.
            checkout = checkout.with_name("standalone-checkout")
            object_format = "sha256" if len(head) == 64 else "sha1"
            _git(checkout.parent, "init", "--quiet", "--template=", f"--object-format={object_format}",
                 str(checkout), isolated_config=True)
            _git(checkout, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "--",
                 str(self.common), head, isolated_config=True)
            _git(checkout, "-c", f"core.hooksPath={hooks}", "checkout", "--quiet", "--detach", head)
        return checkout

    def _execute_verifier(
        self, head: str, argv: list[str], timeout: int, *, report=None, failure_source=None,
        diagnostic_head_bytes=None, diagnostic_bytes=DEFAULT_DIAGNOSTIC_BYTES, test_summaries=True,
        unavailable_exit_codes=(),
    ) -> dict[str, Any]:
        empty = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False}
        with tempfile.TemporaryDirectory(prefix="wairu-verify-", ignore_cleanup_errors=True) as storage:
            checkout = (Path(storage).resolve() if failure_source is not None else Path(storage)) / "checkout"
            hooks = Path(storage) / "hooks"
            hooks.mkdir()
            env, report_path = verifier_environment(Path(storage), report)

            def unchanged() -> bool:
                current = _exact_oid(_git(checkout, "rev-parse", "--verify", "HEAD").stdout)
                status = _git(checkout, "status", "--porcelain=v1", "-z", "--untracked-files=no",
                              "--ignore-submodules=none").stdout
                return current == head and not status

            try:
                checkout = self._checkout_verifier_snapshot(checkout, hooks, head)
                if not unchanged():
                    raise ValueError("The verifier could not get the exact tracked snapshot")
                result = asyncio.run(run_verifier_command(
                    argv, timeout=timeout, cwd=checkout, env=env, test_summaries=test_summaries,
                ))
            except (OSError, ValueError) as exc:
                result = {**empty, "state": "unavailable", "stderr": str(exc)[:VERIFIER_PREVIEW_LIMIT]}
                result["diagnostic_preview"] = verifier_diagnostic_preview(
                    result, diagnostic_head_bytes, diagnostic_bytes=diagnostic_bytes,
                )
                return result
            try:
                preserved = unchanged()
            except ValueError:
                preserved = False
            verdict = verifier_exit_outcome(
                result, test_summaries=test_summaries, argv=argv, unavailable_exit_codes=unavailable_exit_codes,
            )
            if not preserved and result["returncode"] == 0 and not result["timed_out"]:
                verdict = {"state": "snapshot_changed"}
            result.update(verdict)
            result["diagnostic_preview"] = verifier_diagnostic_preview(
                result, diagnostic_head_bytes, diagnostic_bytes=diagnostic_bytes,
            )
            if preserved:
                collect_verifier_counters(result, report_path)
                if result["state"] in VERIFIER_FAILURE_STATES and failure_source is not None:
                    result["source_excerpts"] = failure_source(checkout, result)
            return result

    def _changed_paths(self, manifest, base, head, *, require_changes=True):
        changed = _git(self.origin, "diff", *_PATH_DIFF, base, head, "--").stdout
        paths = [os.fsdecode(path) for path in changed.split(b"\0") if path]
        if require_changes and not paths:
            raise ValueError("The selected commits have no net changes")
        history = _git(
            self.origin, "log", *_PATH_DIFF, "--format=", "--full-history",
            "--diff-merges=first-parent", f"{base}..{head}", "--",
        ).stdout
        touched = sorted({os.fsdecode(path) for path in history.split(b"\0") if path} | set(paths))
        _check_owned_paths(manifest["owned_paths"], touched)
        return paths, touched

    def reviewer_profile(self, assignment: str) -> dict | None:
        return self._events(assignment)[0]["body"].get("reviewer_profile")

    @staticmethod
    def _handoff_pins(manifest, base, head):
        reviewers = manifest.get("reviewer_profile")
        if not reviewers or reviewers["version"] != 2:
            raise ValueError("Handoff requires destination-bound reviewers and a pinned verifier profile")
        return {
            "assignment": manifest["assignment"], "base": base, "head": head,
            "verifier_profile_sha256": manifest["verification_profile"]["sha256"],
            "reviewer_profile_sha256": reviewers["sha256"],
        }

    @contextmanager
    def handoff_submission(self, assignment, checkpoint):
        """Hold the assignment coordinator while selecting one committed worker result."""
        with self.coordinator.claim(wait_seconds=10):
            manifest = self._events(assignment)[0]["body"]
            base, head, paths, touched = self._committed_submission(manifest, checkpoint)
            pins = self._handoff_pins(manifest, base, head)
            profile, reviewers = manifest["verification_profile"], manifest["reviewer_profile"]
            yield pins, {
                "target": manifest["target"], "paths": paths, "touched_paths": touched,
                "checks": [check["name"] for check in profile["checks"]],
                "preset": reviewers["preset"]["name"], "budget": reviewers["budget"],
            }

    def handoff_inputs(self, assignment: str, base: str, head: str) -> dict:
        """Validate a scheduled candidate without starting either verifier or council."""
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("A handoff requires the exact base and head object IDs")
        with self.coordinator.claim(wait_seconds=10):
            events = self._events(assignment)
            manifest = events[0]["body"]
            if len(events) == 1:
                raise ValueError("The assignment has not finished provisioning")
            pins = self._handoff_pins(manifest, base, head)
            self._check_revisions(manifest, base, head)
            self._check_ancestry(manifest, base, head)
            self._changed_paths(manifest, base, head)
            return pins

    def council_packet(self, assignment: str, base: str, head: str, verifications: list[int], *,
                       pin: bool = True, expected: str | None = None,
                       focus: dict[str, list[str]] | None = None) -> dict:
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("Worktree review requires the exact base and head object IDs")
        events = self._events(assignment)
        manifest = events[0]["body"]
        if len(events) == 1:
            raise ValueError("The assignment has not finished provisioning")
        self._check_revisions(manifest, base, head)
        self._check_ancestry(manifest, base, head)
        profile = manifest.get("reviewer_profile")
        if focus and profile:
            raise ValueError("The pinned reviewer profile requires the complete worktree patch")
        verify_options = {"required": bool(manifest.get("require_verification")), "approving": bool(profile)}
        runs = _check_verifiers(events, base, head, verifications, **verify_options)
        paths, touched = self._changed_paths(manifest, base, head)
        packet = self._council_evidence(manifest, base, head, paths, touched, runs, focus)
        if expected is not None and packet["sha256"] != expected:
            raise ValueError("The worktree patch or verifier receipts changed.")
        if pin:
            wait = worktree_review_pin_wait(manifest.get("review_pin_wait_seconds", DEFAULT_PIN_WAIT_SECONDS))
            with self.coordinator.claim(wait_seconds=wait):
                # The diff uses immutable commits. Recheck mutable checkout and verifier
                # state after waiting for another repository operation to finish.
                self._check_revisions(manifest, base, head)
                current = _check_verifiers(self._events(assignment), base, head, verifications, **verify_options)
                if current != runs:
                    raise ValueError("The worktree verifier receipts changed before the review was pinned")
                ref = f"refs/wairu/worktrees/{assignment}/advice/{packet['sha256']}"
                self._transaction(
                    f"verify {manifest['branch']} {head}", f"verify {manifest['target']} {base}",
                    f"create {ref} {head}" if self._ref(ref) is None else f"verify {ref} {head}",
                )
        return packet

    def _council_evidence(self, manifest, base, head, paths, touched, runs, focus=None):
        limits = manifest.get("review_limits")
        preferred = worktree_review_context_lines(manifest.get("review_context_lines", MIN_REVIEW_CONTEXT_LINES))
        profile = manifest.get("reviewer_profile")

        def prepare(context_lines):
            patch = review_patch(self.origin, base, head, limits=limits, context_lines=context_lines)
            packet = review_packet(manifest["assignment"], base, head, patch, paths, touched, runs, profile,
                                   limits=limits, verifier_profile=manifest.get("verification_profile"),
                                   context_lines=context_lines)
            packet = self._with_recovered_draft(manifest, packet, profile)
            return focus_review_packet(self.origin, packet, focus) if focus else packet

        try:
            return prepare(preferred)
        except WorktreeReviewSize:
            if preferred == MIN_REVIEW_CONTEXT_LINES:
                raise
        return prepare(MIN_REVIEW_CONTEXT_LINES)

    def _with_recovered_draft(self, manifest, packet, profile):
        recovery = manifest.get("recovered_draft")
        if recovery is None:
            return packet
        from wairu.sessions.swarm_draft_recovery import recovered_draft_feedback_in

        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if profile is not None and db.execute(
                "SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='council'",
                (pinned_council_id(packet), profile["workspace"]),
            ).fetchone():
                # Preserve the admitted packet and request identity of a pinned council already under way.
                return packet
            original = recovered_draft_feedback_in(db, self.journal, recovery)
        return with_recovered_draft(packet, recovery, original["exit_code"])

    def _swarm_review_base(self, assignment, base, head, run, failed_check):
        manifest = self._events(assignment)[0]["body"]
        ref = f"refs/wairu/worktrees/{assignment}/draft-checks/{run}"
        if manifest["base"] != base or self._ref(ref) != head:
            raise ValueError("The exact verified draft is no longer retained.")
        if failed_check is not None:
            base = failed_check["draft_commit"]
            failed_ref = f"refs/wairu/worktrees/{assignment}/draft-checks/{failed_check['run']}"
            if self._ref(failed_ref) != base:
                raise ValueError("The exact failed draft is no longer retained.")
        return base, manifest.get("review_limits")

    def review_swarm_draft(self, assignment: str, base: str, head: str, run: str, *, failed_check: dict | None = None) -> str:
        """Read the recorded draft object under this assignment's diff limit."""
        start, limits = self._swarm_review_base(assignment, base, head, run, failed_check)
        return review_patch(self.origin, start, head, limits=limits)

    def swarm_draft_review_paths(self, assignment, base, head, run, *, failed_check=None):
        start, limits = self._swarm_review_base(assignment, base, head, run, failed_check)
        return review_paths(self.origin, start, head, limits=limits)

    def review_swarm_draft_files(self, assignment, base, head, run, paths, *, failed_check=None):
        start, limits = self._swarm_review_base(assignment, base, head, run, failed_check)
        changed = review_paths(self.origin, start, head, limits=limits)
        chosen = set(paths)
        if not chosen or len(chosen) != len(paths):
            raise ValueError("Choose distinct changed files for the draft review.")
        if missing := chosen.difference(changed):
            raise ValueError(f"Draft path {min(missing)!r} is absent from the selected comparison.")
        selected = tuple(path for path in changed if path in chosen)
        omitted = [path for path in changed if path not in chosen]
        if any(parent.as_posix() in chosen for path in omitted for parent in PurePosixPath(path).parents):
            raise ValueError("Select all affected paths under a selected file-to-directory transition.")
        diff = review_patch(self.origin, start, head, limits=limits, paths=selected)
        return diff, {"selected": list(selected), "omitted": omitted}

    def review(
        self,
        assignment: str,
        base: str,
        head: str,
        reviewer: str,
        decision: str,
        checks: list[str],
        verifications: tuple[int, ...] = (),
        council_id: str | None = None,
        council_seat: str | None = None,
    ) -> dict[str, Any]:
        if not _OID.fullmatch(base) or not _OID.fullmatch(head):
            raise ValueError("Review requires the exact base and head object IDs")
        if not reviewer.strip() or decision not in {"approve", "changes-requested"}:
            raise ValueError("Supply a reviewer and choose approve or changes-requested")
        if council_seat is not None and council_id is None:
            raise ValueError("A council seat requires a council ID")
        with self.coordinator.claim():
            events = self._events(assignment)
            manifest = events[0]["body"]
            if len(events) == 1:
                raise ValueError("The assignment has not finished provisioning")
            self._check_revisions(manifest, base, head)
            self._check_ancestry(manifest, base, head)
            approving = decision == "approve"
            profile = manifest.get("reviewer_profile")
            if profile and approving and council_id is None:
                raise ValueError("Approval requires a closed council from the pinned reviewer profile")
            require_receipts = manifest.get("require_verification") and (
                approving or (council_id is not None and manifest.get("verification_profile"))
            )
            runs = _check_verifiers(events, base, head, verifications, required=bool(require_receipts),
                                    approving=approving)
            paths, touched = self._changed_paths(manifest, base, head)
            advice = None
            if council_id is not None:
                evidence = self._council_evidence(manifest, base, head, paths, touched, runs)
                advice = council_advice(self.journal, council_id, council_seat, evidence, decision, profile)
            result = {
                "base": base, "head": head, "reviewer": reviewer.strip(), "decision": decision,
                "checks": checks, "paths": paths, "touched_paths": touched,
                **({"verifications": [run["seq"] for run in runs]} if runs else {}),
                **({"verification_round": runs[0]["round"], "profile_sha256": runs[0]["profile_sha256"]}
                   if runs and "round" in runs[0] else {}),
                **({"council": advice} if advice else {}),
            }
            reviews = [event for event in events if event["kind"] == "worktree.reviewed"]
            if reviews and reviews[-1]["body"] == result:
                return {"seq": reviews[-1]["seq"], **result}
            pin = f"refs/wairu/worktrees/{assignment}/reviews/{head}"
            pin_command = f"create {pin} {head}" if self._ref(pin) is None else f"verify {pin} {head}"
            self._transaction(
                f"verify {manifest['branch']} {head}", f"verify {manifest['target']} {base}", pin_command,
            )
            tail = events[-1]["seq"]
            seq = self._append(manifest, tail, f"review:{tail + 1}", "worktree.reviewed", result)
            return {"seq": seq, **result}

    def prepare(self, assignment: str, review_seq: int) -> dict[str, Any]:
        with self.coordinator.claim():
            events = self._events(assignment)
            manifest = events[0]["body"]
            for event in events:
                if event["kind"] == "worktree.prepared" and event["body"]["review_seq"] == review_seq:
                    return {"seq": event["seq"], **event["body"]}
            reviews = [event for event in events if event["kind"] == "worktree.reviewed"]
            reviewed = next((event for event in reviews if event["seq"] == review_seq), None)
            if reviewed is None or reviewed["body"]["decision"] != "approve":
                raise ValueError("Choose the sequence of an approved review")
            base, head = reviewed["body"]["base"], reviewed["body"]["head"]
            branch = f"refs/heads/wairu/reviewed/{assignment}/{review_seq}"
            marker = f"refs/wairu/worktrees/{assignment}/prepared/{review_seq}"
            pin = f"refs/wairu/worktrees/{assignment}/reviews/{head}"
            published = self._ref(marker)
            if published is None:
                if reviews[-1]["seq"] != review_seq:
                    raise ValueError("The requested review was superseded")
                self._check_revisions(manifest, base, head)
                _check_verifiers(events, base, head, reviewed["body"].get("verifications", ()),
                                 required=bool(manifest.get("require_verification")))
                self._transaction(
                    f"verify {manifest['branch']} {head}", f"verify {manifest['target']} {base}",
                    f"verify {pin} {head}", f"create {branch} {head}", f"create {marker} {head}",
                )
            elif published != head or self._ref(branch) != head:
                raise ValueError("The published branch no longer matches the interrupted preparation")
            result = {
                "review_seq": review_seq, "target": manifest["target"], "base": base,
                "head": head, "branch": branch,
                **({"verifications": reviewed["body"]["verifications"]} if reviewed["body"].get("verifications") else {}),
                **{key: reviewed["body"][key] for key in ("verification_round", "profile_sha256")
                   if key in reviewed["body"]},
                **({"council": reviewed["body"]["council"]} if "council" in reviewed["body"] else {}),
            }
            seq = self._append(
                manifest, events[-1]["seq"], f"prepare:{review_seq}", "worktree.prepared", result,
            )
            return {"seq": seq, **result}

    def prepared_landing(self, assignment: str, review_seq: int, *, publication: bool | None = True) -> dict[str, Any]:
        """Verify the candidate and pins. None prefers a publication, False uses only the review."""
        events = self._events(assignment)
        manifest = events[0]["body"]
        reviews = [event for event in events if event["kind"] == "worktree.reviewed"]
        if not reviews or reviews[-1]["seq"] != review_seq or reviews[-1]["body"]["decision"] != "approve":
            raise ValueError("Select the latest approved worktree review")
        published = next((event["body"] for event in events if event["kind"] == "worktree.prepared"
                          and event["body"]["review_seq"] == review_seq), None) if publication is not False else None
        if publication is True and published is None:
            raise ValueError(f"Prepare the approved review with wairu worktree prepare {assignment} --review {review_seq}")
        reviewed = reviews[-1]["body"]
        base, head = reviewed["base"], reviewed["head"]
        if published is not None and (published["target"], published["base"], published["head"]) != (manifest["target"], base, head):
            raise ValueError("The publication differs from the latest review")
        self._check_revisions(manifest, base, head)
        self._check_ancestry(manifest, base, head)
        paths, _ = self._changed_paths(manifest, base, head)
        _check_verifiers(events, base, head, reviewed.get("verifications", ()),
                         required=bool(manifest.get("require_verification")))
        review_ref = f"refs/wairu/worktrees/{assignment}/reviews/{head}"
        if published is not None:
            pins = [manifest["branch"], published["branch"], review_ref,
                    f"refs/wairu/worktrees/{assignment}/prepared/{review_seq}"]
        else:
            pins = [manifest["branch"], review_ref]
        if any(self._ref(ref) != head for ref in pins):
            raise ValueError("A Git reference for the reviewed candidate changed")
        return {"assignment": assignment, "review": review_seq, "target": manifest["target"],
                "base": base, "head": head, "pins": pins, "paths": paths,
                **({"review_only": True} if published is None else {})}

    def land(self, assignment, review, digest=None, abort=False, *, stop=None):
        """Preview, apply or abort integration of one approved worktree review."""
        from wairu.sessions.tower import Tower
        from wairu.sessions.tower_landing import apply_landing, describe_landing_preview, preview_landing

        if type(review) is not int or review < 1:
            raise ValueError("Choose a positive worktree review sequence")
        tower = Tower(self)
        if digest is None and not abort:
            plan, observed = preview_landing(tower, assignment, review, standalone=True)
            return describe_landing_preview(tower, plan, observed)
        return apply_landing(tower, assignment, review, digest, abort=abort, stop=stop, standalone=True)

    def rebase(self, assignment, digest=None, abort=False):
        """Preview or recover a replay of an ordinary committed assignment."""
        from wairu.sessions.tower import Tower
        from wairu.sessions.tower_rebase import apply_rebase, preview_rebase

        tower = Tower(self)
        if digest is None and not abort:
            proposal, pending = preview_rebase(tower, assignment, standalone=True)
            return {"state": "pending" if pending else "preview", "proposal": proposal,
                    "digest": contract_digest(proposal)}
        return apply_rebase(tower, assignment, digest, abort=abort, standalone=True)
