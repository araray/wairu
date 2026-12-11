"""Fast-forward a checked-out target to an exact reviewed candidate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from uuid import NAMESPACE_URL, uuid5

from wairu.git_environment import repository_environment
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.tower_artifacts import (
    ARTIFACT_REVIEW,
    artifact_candidate,
    artifact_origin,
    bind_manifest,
    changes_requested,
)
from wairu.sessions.tower_reviewed_landing import HANDOFF_REVIEW, reviewed_candidate
from wairu.sessions.worktrees import _PATH_DIFF, _git, _git_path, _hash_file, _physical_entries

_CATEGORY = "tower-landing"
_ADMITTED = "tower.land_admitted"
_STARTED = "tower.land_checkout_started"
_SETTLED = "tower.land_settled"
_ABORTED = "tower.land_aborted"


def _entries(origin, base, head):
    raw = _git(origin, "diff", "--raw", "--no-abbrev", "-z", "--no-renames", "--no-relative",
               "--ignore-submodules=none", base, head, "--").stdout
    if not raw:
        return {}
    records = iter(raw.removesuffix(b"\0").split(b"\0"))
    result = {}
    for metadata, name in zip(records, records, strict=True):
        old_mode, new_mode, old_oid, new_oid, _ = metadata[1:].decode("ascii").split()
        if {old_mode, new_mode} - {"000000", "100644", "100755", "120000"}:
            raise ValueError("A reviewed path has a Git type Wairu cannot safely fast-forward")
        try:
            path = name.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Worktree integration requires UTF-8 Git paths") from exc
        result[path] = {"base": [old_mode, old_oid], "head": [new_mode, new_oid]}
    return result


def _parents(paths):
    return {parent.as_posix() for path in paths for parent in PurePosixPath(path).parents}


def _related(paths, affected):
    return bool(paths and (paths & affected or paths & _parents(affected) or affected & _parents(paths)))


def _require_target(checkout, target):
    current = _git(checkout, "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1)).stdout.removesuffix(b"\n")
    if current != os.fsencode(target):
        raise ValueError("Run integration from a checkout on the reviewed target branch")
    admin = _git_path(checkout, "--absolute-git-dir")
    for name in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_START", "rebase-apply",
                 "rebase-merge", "sequencer", "index.lock"):
        if os.path.lexists(admin / name):
            raise ValueError("Finish the outstanding Git operation in the target checkout")


def _checkout_paths(checkout, entries, phase):
    present = {path for path, values in entries.items() if values[phase][0] != "000000"}
    directories = _parents(present)
    for relative, values in entries.items():
        path = checkout / relative
        mode, oid = values[phase]
        try:
            parents = {parent.as_posix() for parent in PurePosixPath(relative).parents}
            if mode == "000000" and parents & present:
                continue  # The recorded file or symlink at that ancestor is checked separately.
            if path.parent.resolve() != path.parent:
                raise ValueError
            try:
                info = path.lstat()
            except FileNotFoundError:
                if mode == "000000":
                    continue
                raise ValueError from None
            if mode == "000000" and stat.S_ISDIR(info.st_mode) and relative in directories:
                if os.path.lexists(path / ".git"):
                    raise ValueError
                for child, _ in _physical_entries(path, skip_nested_git=False):
                    name = child.relative_to(checkout).as_posix()
                    if name not in present and name not in directories:
                        raise ValueError
                continue
            digest = hashlib.new("sha1" if len(oid) == 40 else "sha256", usedforsecurity=False)
            if mode == "120000" and stat.S_ISLNK(info.st_mode):
                data = os.fsencode(os.readlink(path))
                digest.update(f"blob {len(data)}\0".encode("ascii") + data)
                actual = digest.hexdigest()
            elif stat.S_ISREG(info.st_mode) and mode == ("100755" if info.st_mode & stat.S_IXUSR else "100644"):
                digest.update(f"blob {info.st_size}\0".encode("ascii"))
                actual = _hash_file(path, info, digest)
                if actual != oid:
                    filtered = _git(checkout, "cat-file", "--filters", f"--path={relative}", oid).stdout
                    expected = hashlib.new(digest.name, usedforsecurity=False)
                    expected.update(f"blob {len(filtered)}\0".encode("ascii") + filtered)
                    oid = expected.hexdigest()
            else:
                raise ValueError
            if actual != oid:
                raise ValueError
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Target checkout differs in a reviewed path: {relative!r}") from exc


def _checkout_phase(checkout, plan, *, started):
    _require_target(checkout, plan["target"])
    affected = set(plan["entries"])
    sparse = _git(checkout, "config", "--bool", "--get", "core.sparseCheckout", allowed=(0, 1)).stdout.strip()
    if sparse == b"true":
        paths = {os.fsencode(path) for path in affected}
        included = _git(checkout, "sparse-checkout", "check-rules", "-z", input_data=b"\0".join(sorted(paths)) + b"\0")
        if set(included.stdout.removesuffix(b"\0").split(b"\0")) != paths:
            raise ValueError("Expand the sparse checkout to include the reviewed target paths")
    flags = _git(checkout, "ls-files", "-v", "-z").stdout.split(b"\0")
    hidden = {os.fsdecode(row[2:]) for row in flags if row and (row[:1] == b"S" or row[:1].islower())}
    if _related(hidden, affected):
        raise ValueError("Clear assume-unchanged or sparse-index flags on the reviewed target paths")
    for phase in ("base", "head") if started else ("base",):
        raw = _git(checkout, "diff", "--cached", *_PATH_DIFF, plan[phase], "--").stdout
        staged = {os.fsdecode(path) for path in raw.split(b"\0") if path}
        if not _related(staged, affected):
            _checkout_paths(checkout, plan["entries"], phase)
            return phase
    raise ValueError("The target index contains staged changes in reviewed paths")


def _write_phase(checkout, plan, before, after):
    # Git's two-tree checkout uses index stat data even for byte-identical reverted files.
    _git(checkout, "update-index", "-q", "--refresh", allowed=(0, 1), independent=True)
    _checkout_paths(checkout, plan["entries"], before)
    _git(checkout, "read-tree", "-m", "-u", plan[before], plan[after], independent=True)
    if _checkout_phase(checkout, plan, started=True) != after:
        raise ValueError("Git did not stage the intended checkout state")


def _plan(tower, assignment, review, *, standalone, review_only=False):
    state, members = tower._snapshot()
    artifact = None
    if standalone:
        if assignment in members:
            raise ValueError("Use /tower land for an enrolled worktree assignment")
        candidate = tower.worktrees.prepared_landing(assignment, review, publication=False if review_only else None)
    else:
        if assignment not in members:
            raise ValueError("Select an enrolled Tower worktree assignment")
        artifact = artifact_origin(tower, assignment)
        if artifact:
            if review != ARTIFACT_REVIEW:
                raise ValueError(f"Use /tower artifact {artifact[0]} {artifact[1]} to accept this deliverable")
            candidate = artifact_candidate(tower, assignment, artifact)
        elif review == ARTIFACT_REVIEW:
            raise ValueError("Choose a settled Tower artifact assignment")
        elif review == HANDOFF_REVIEW:
            candidate = reviewed_candidate(tower, assignment, members[assignment])
        else:
            candidate = tower.worktrees.prepared_landing(assignment, review)
        if candidate["target"] != state["base"]:
            raise ValueError("Select the assignment's branch as the Tower base before integration")
    path = tower.worktrees.origin
    entries = _entries(path, candidate["base"], candidate["head"])
    if set(entries) != set(candidate["paths"]):
        raise ValueError("The publication's changed paths could not be verified")
    if artifact:
        bind_manifest(candidate, entries)
    with tower.journal.transaction() as db:
        aborted, = db.execute("""SELECT count(*) FROM streams s
            JOIN events first ON first.stream=s.id AND first.seq=1
            JOIN events last ON last.stream=s.id AND last.seq=s.tail
            WHERE s.workspace=? AND s.category=? AND s.parent=? AND last.kind=?
            AND json_extract(first.body,'$.review')=?""",
            (tower.workspace, _CATEGORY, assignment, _ABORTED, review)).fetchone()
    return {"version": 1, "tower": tower.coordinator.id, "checkout": str(path),
            **({"scope": "worktree"} if standalone else {}),
            **candidate, "entries": entries, "attempt": aborted + 1}


def _require_idle_target(tower, target):
    with tower.journal.transaction() as db:
        row = db.execute("""SELECT first.body FROM streams s
            JOIN events first ON first.stream=s.id AND first.seq=1
            JOIN events last ON last.stream=s.id AND last.seq=s.tail
            WHERE s.workspace=? AND s.category=? AND last.kind IN (?,?)
            AND json_extract(first.body,'$.target')=? LIMIT 1""",
            (tower.workspace, _CATEGORY, _ADMITTED, _STARTED, target)).fetchone()
    if row:
        plan = json.loads(row["body"])
        digest = contract_digest(plan)
        raise ValueError(f"An integration is pending. Use {integration_command(plan, digest)} "
                         "or use --abort with that digest.")


def integration_command(plan, digest):
    if artifact := plan.get("artifact"):
        return f"/tower artifact {artifact['batch']} {artifact['member']} --accept {digest}"
    if plan["review"] == HANDOFF_REVIEW:
        return f"/tower land {plan['assignment']} --apply {digest}"
    command = "/worktree" if plan.get("scope") == "worktree" else "/tower"
    return f"{command} land {plan['assignment']} {plan['review']} --apply {digest}"


def preview_landing(tower, assignment, review, *, standalone=False):
    with tower.coordinator.claim(), tower.worktrees.coordinator.claim():
        pending = landing_progress(tower, assignment=assignment).get(assignment, {})
        if ((pending.get("review"), pending.get("state")) == (review, "pending")
                and (pending.get("scope") == "worktree") == standalone):
            digest = pending["digest"]
            [opening, *_] = _stream_events(tower, _stream_id(tower, digest))
            return opening["body"], digest
        plan = _plan(tower, assignment, review, standalone=standalone)
        _require_idle_target(tower, plan["target"])
        checkout = Path(plan["checkout"])
        _checkout_phase(checkout, plan, started=False)
        return plan, contract_digest(plan)


def _stream_id(tower, digest):
    return uuid5(NAMESPACE_URL, f"wairu:tower-land:{tower.coordinator.id}:{digest}").hex


def _landing_ref(assignment, digest):
    return f"refs/wairu/worktrees/{assignment}/landed/{digest}"


def describe_landing_preview(tower, plan, digest):
    publication = tower.worktrees._ref(_landing_ref(plan["assignment"], digest))
    if publication is not None and publication != plan["head"]:
        raise ValueError("The integration proof ref changed")
    return {**plan, "state": "preview", "digest": digest,
            **({"publication_confirmed": True} if publication else {})}


def preview_artifact(tower, assignment, digest=None):
    if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Use the digest from an artifact preview")
    with tower.coordinator.claim(), tower.worktrees.coordinator.claim():
        events = _stream_events(tower, _stream_id(tower, digest)) if digest else []
        plan = events[0]["body"] if events else _plan(tower, assignment, ARTIFACT_REVIEW, standalone=False)
        observed = contract_digest(plan)
        if (plan["assignment"], plan["review"]) != (assignment, ARTIFACT_REVIEW) or (digest and digest != observed):
            raise ValueError("The artifact preview changed")
        return plan, observed


@contextmanager
def _prepared_refs(checkout, target, base, head, verifies, marker=None, *, expect=(), delete=(),
                   reason="integrate reviewed worktree"):
    commands = [f"verify {ref} {head}" for ref in verifies]
    commands.extend(f"verify {ref} {oid}" for ref, oid in expect)
    commands.extend(f"delete {ref} {oid}" for ref, oid in delete)
    commands.append(f"update {target} {head} {base}")
    if marker:
        commands.append(f"create {marker} {head}")
    setup = "start\n" + "".join(f"option no-deref\n{command}\n" for command in commands) + "prepare\n"
    argv = ["git", "--no-replace-objects", "-C", str(checkout), "-c", f"core.hooksPath={os.devnull}",
            "update-ref", "-m", f"wairu: {reason}", "--stdin"]
    # On a process cut Git rolls back the prepared refs when its input pipe closes.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=repository_environment(),
        start_new_session=os.name == "posix",
    ) as process, ThreadPoolExecutor(max_workers=1) as reader:
        def wait():
            try:
                return process.wait(timeout=90)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise ValueError("Git timed out finalizing the ref transaction") from None

        def diagnostic():
            errors.seek(0)
            return os.fsdecode(errors.read(8192)).strip()

        try:
            process.stdin.write(setup.encode("utf-8"))
            process.stdin.flush()
            response = reader.submit(lambda: (process.stdout.readline(), process.stdout.readline()))
            try:
                ready = response.result(timeout=90) == (b"start: ok\n", b"prepare: ok\n")
            except TimeoutError:
                process.kill()
                process.wait()
                raise ValueError("Git timed out locking the reviewed refs") from None
            if not ready:
                process.stdin.close()
                wait()
                raise ValueError(diagnostic() or "Git could not lock the reviewed refs")
            yield
            process.stdin.write(b"commit\n")
            process.stdin.close()
            if wait() != 0 or process.stdout.readline() != b"commit: ok\n":
                raise ValueError(diagnostic() or "Git did not confirm the reviewed ref update")
        finally:
            if not process.stdin.closed:
                with suppress(BrokenPipeError):
                    process.stdin.close()
            wait()


def _stream_events(tower, stream):
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                      (stream, tower.workspace, _CATEGORY)).fetchone():
            return list(tower.journal.replay_in(db, tower.workspace, _CATEGORY, stream))
    return []


def _abort_checkout(checkout, plan, *, started, current):
    result = {"state": "aborted", **plan}
    try:
        base = plan["base"]
        if current != base:
            raise ValueError("The target branch advanced externally")
        if started:
            # A no-op ref update locks the base while its reviewed paths are restored.
            with _prepared_refs(checkout, plan["target"], base, base, ()):
                if _checkout_phase(checkout, plan, started=True) == "head":
                    _write_phase(checkout, plan, "head", "base")
    except (OSError, ValueError) as exc:
        return {**result, "reason": str(exc)}
    return result


def apply_landing(tower, assignment, review, digest, *, abort=False, stop=None, standalone=False):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Use the exact digest from the integration preview")
    stream = _stream_id(tower, digest)
    marker = _landing_ref(assignment, digest)
    worktrees = tower.worktrees

    def record(tail, kind, body):
        def verify(db):
            from wairu.sessions.tower_reviews import _check_source

            _check_source(db, assignment, body["handoff"]["source"])

        return tower.journal.append(stream=stream, workspace=tower.workspace, parent=assignment, category=_CATEGORY,
                                    expected_tail=tail, command=kind, kind=kind, body=body,
                                    before_insert=verify if kind == _ADMITTED and "handoff" in body else None)

    with tower.coordinator.claim(), worktrees.coordinator.claim():
        if stop is not None and stop.is_set():
            raise ValueError("Integration cancelled before changing the checkout")
        events = _stream_events(tower, stream)
        tail = len(events)
        if events:
            plan = events[0]["body"]
            if ((plan["assignment"], plan["review"]) != (assignment, review) or contract_digest(plan) != digest
                    or (plan.get("scope") == "worktree") != standalone):
                raise ValueError("The saved integration belongs to a different assignment or review")
            if events[-1]["kind"] in {_SETTLED, _ABORTED}:
                return events[-1]["body"]
        else:
            if abort:
                raise ValueError("There is no admitted integration to abort")
            plan = _plan(tower, assignment, review, standalone=standalone)
            if contract_digest(plan) != digest:
                raise ValueError("The integration preview changed")
            if "artifact" in plan and changes_requested(tower, assignment, plan["head"]):
                raise ValueError("Changes were requested for this artifact commit. Review a revised commit.")
            _require_idle_target(tower, plan["target"])
            _checkout_phase(worktrees.origin, plan, started=False)
            tail = record(0, _ADMITTED, plan)

        checkout = Path(plan["checkout"])
        if worktrees.origin != checkout:
            raise ValueError(f"Recover this integration from {checkout}")
        target, base, head = (plan[key] for key in ("target", "base", "head"))
        if applied := worktrees._ref(marker):
            if applied != head:
                raise ValueError("The integration proof ref changed")
        else:
            current = worktrees._ref(target)
            started = any(event["kind"] == _STARTED for event in events)
            if abort:
                result = _abort_checkout(checkout, plan, started=started, current=current)
                record(tail, _ABORTED, result)
                return result
            if current != base:
                raise ValueError("The target advanced while integration was pending. Release it with --abort and the same digest.")
            if _plan(tower, assignment, review, standalone=standalone, review_only=plan.get("review_only", False)) != plan:
                raise ValueError("The reviewed worktree changed before integration")
            with _prepared_refs(checkout, target, base, head, plan["pins"], marker):
                if stop is not None and stop.is_set():
                    raise ValueError("Integration paused before changing the checkout. Reuse the same digest to resume.")
                if _checkout_phase(checkout, plan, started=started) == "base":
                    if not started:
                        tail = record(tail, _STARTED, {})
                    _write_phase(checkout, plan, "base", "head")
            if worktrees._ref(marker) != head:
                raise ValueError("Git did not retain an integration proof")
        result = {"state": "integrated", **plan, "ref": marker}
        record(tail, _SETTLED, result)
        return result


def landing_progress(tower, *, assignment=None):
    progress = {}
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        for row in db.execute("""SELECT s.parent, first.body AS plan, last.kind FROM streams s
            JOIN events first ON first.stream=s.id AND first.seq=1
            JOIN events last ON last.stream=s.id AND last.seq=s.tail
            WHERE s.workspace=? AND s.category=? AND (? IS NULL OR s.parent=?)
            ORDER BY s.created, s.id""", (tower.workspace, _CATEGORY, assignment, assignment)):
            plan = json.loads(row["plan"])
            if plan["tower"] == tower.coordinator.id and row["kind"] != _ABORTED:
                progress[row["parent"]] = {"state": "integrated" if row["kind"] == _SETTLED else "pending",
                                           "assignment": row["parent"], "base": plan["base"], "head": plan["head"],
                                           "review": plan["review"], "digest": contract_digest(plan),
                                           **({"scope": plan["scope"]} if "scope" in plan else {})}
                if artifact := plan.get("artifact"):
                    progress[row["parent"]]["artifact"] = {key: artifact[key] for key in ("batch", "member")}
    return progress


def settled_landing(tower, assignment, digest=None):
    """Read and verify a published landing, including its immutable path images."""
    if digest is None:
        digest = landing_progress(tower, assignment=assignment).get(assignment, {}).get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Select a settled Wairu landing for the assignment.")
    events = _stream_events(tower, _stream_id(tower, digest))
    if not events or events[0]["kind"] != _ADMITTED or events[-1]["kind"] != _SETTLED:
        raise ValueError("Select a settled Wairu landing for the assignment.")
    plan = events[0]["body"]
    marker = _landing_ref(assignment, digest)
    if (plan["assignment"] != assignment or contract_digest(plan) != digest
            or events[-1]["body"] != {"state": "integrated", **plan, "ref": marker}
            or tower.worktrees._ref(marker) != plan["head"]):
        raise ValueError("The saved landing does not match its retained Git reference.")
    return {**plan, "digest": digest, "receipt": events[-1]["seq"]}


def require_landed_paths(worktrees, checkout: Path, plan, *, reconciled_path=None):
    """Require the live target to still contain the integrated path images."""
    if str(checkout) != plan["checkout"]:
        raise ValueError("Reconcile from the target checkout that received the landing.")
    _require_target(checkout, plan["target"])
    current = worktrees._ref(plan["target"])
    if current is None or _git(checkout, "merge-base", "--is-ancestor", plan["head"], current, allowed=(0, 1)).returncode:
        raise ValueError("The current target no longer contains the landed commit.")
    working = plan
    if reconciled_path in plan["entries"]:
        working = {**plan, "entries": {path: value for path, value in plan["entries"].items() if path != reconciled_path}}
    if working["entries"] and _checkout_phase(checkout, working, started=True) != "head":
        raise ValueError("The landed paths no longer match the target checkout.")
    paths = [f":(literal){path}" for path in sorted(plan["entries"])]
    if _git(checkout, "diff", "--quiet", "--no-ext-diff", "--ignore-submodules=none",
            plan["head"], current, "--", *paths, allowed=(0, 1)).returncode:
        raise ValueError("The target changed a landed path after integration.")
    return current


def require_matching_landed_draft(worktrees, landing, base, draft, run):
    """Compare the draft's changed path images with the applied landing."""
    ref = f"refs/wairu/worktrees/{landing['assignment']}/draft-checks/{run}"
    if (worktrees._ref(ref) != draft or not landing["entries"]
            or _entries(worktrees.origin, base, draft) != landing["entries"]):
        raise ValueError("The landing differs from the verified draft's changed paths.")


@contextmanager
def guard_landed_paths(worktrees, checkout: Path, landing, *, reconciled_path=None):
    head = require_landed_paths(worktrees, checkout, landing, reconciled_path=reconciled_path)
    with _prepared_refs(checkout, landing["target"], head, head, ()):
        if require_landed_paths(worktrees, checkout, landing, reconciled_path=reconciled_path) != head:
            raise ValueError("The target advanced before task reconciliation.")
        yield head
