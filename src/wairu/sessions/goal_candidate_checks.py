"""Run enrolled checks against the exact bytes of a settled goal writer."""

import asyncio
import os
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path
from uuid import UUID, uuid5

from wairu.git_environment import repository_environment
from wairu.plugins.builtin.shell import run_local_command
from wairu.sessions.goal_rounds import GoalDeadlineReached, deadline_reached
from wairu.sessions.journal import JournalConflict, JournalWriter
from wairu.sessions.swarm_worktrees import member_worktrees, worker_settlement
from wairu.sessions.verified_goals import GoalRevisionChanged, _goal_in, _require_plan
from wairu.sessions.worktree_retirement import require_active_assignment
from wairu.sessions.worktrees import (
    _VERIFIER_PREVIEW_LIMIT,
    Worktrees,
    _checkout_content,
    _checkout_entry,
    _exact_oid,
    _file_identity,
    _git,
    _physical_entries,
)

_CATEGORY = "goal-candidate-checks"


class CandidateChanged(ValueError):
    """The live candidate differs from the admitted writer's bytes or Git target."""


def _basis(journal, workspace, goal, sealed):
    worktrees = Worktrees(journal, Path(workspace))
    (opening,) = journal.events(workspace, "swarm", sealed["batch_id"], limit=1)
    (binding,) = member_worktrees(opening["body"])
    (worker,) = sealed["members"]
    checkpoint = worker_settlement(binding, worker)
    manifest = worktrees._events(goal["assignment"])[0]["body"]
    profile = manifest["verification_profile"]
    if binding["assignment"] != goal["assignment"] or profile["sha256"] != goal["profile_sha256"]:
        raise JournalConflict("The writer or verifier profile differs from the tracked goal")
    base = worktrees._ref(manifest["target"])
    proof = {"version": 1, "batch": sealed["batch_id"], "assignment": goal["assignment"], "base": base,
             "head": checkpoint["head"], "content_sha256": checkpoint["content_sha256"],
             "profile_sha256": profile["sha256"]}
    return worktrees, binding, manifest, checkpoint, proof


def _require_candidate(worktrees, binding, manifest, checkpoint, base):
    try:
        if not base or worktrees._ref(manifest["target"]) != base or worktrees.worker_checkpoint(binding) != checkpoint:
            raise ValueError
        worktrees._check_ancestry(manifest, base, checkpoint["head"])
    except (OSError, ValueError) as exc:
        raise CandidateChanged("The assignment or target changed after the writer settled") from exc


def _copy_inputs(original, checkout):
    directories, links = [], []
    for file, info in _physical_entries(original, skip_nested_git=True):
        copied = checkout / file.relative_to(original)
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o7000:
            raise ValueError("Candidate checks require ordinary file and directory permissions")
        if stat.S_ISDIR(info.st_mode):
            copied.mkdir()
            directories.append((copied, mode))
        elif stat.S_ISLNK(info.st_mode):
            link = os.readlink(file)
            if Path(link).is_absolute():
                raise ValueError("Candidate checks require checkout-relative symbolic links")
            copied.symlink_to(link)
            links.append(copied)
        elif stat.S_ISREG(info.st_mode):
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(file, flags), "rb") as source, copied.open("xb") as target:
                if _file_identity(os.fstat(source.fileno())) != _file_identity(info):
                    raise CandidateChanged("A file changed during candidate capture")
                shutil.copyfileobj(source, target)
            copied.chmod(mode)
        else:
            raise ValueError("Candidate checks require ordinary checkout files")
    for link in links:
        relative = link.resolve().relative_to(checkout)
        if ".git" in {part.lower() for part in relative.parts}:
            raise ValueError("A candidate link reaches Git metadata")
    for directory, mode in reversed(directories):
        directory.chmod(mode)


def _capture(worktrees, binding, manifest, checkpoint, base, checkout):
    _require_candidate(worktrees, binding, manifest, checkpoint, base)
    head = checkpoint["head"]
    _git(worktrees.origin, "-c", f"core.hooksPath={os.devnull}", "clone",
         "--quiet", "--shared", "--no-checkout", "--no-tags", "--",
         str(worktrees.common), str(checkout))
    _git(checkout, "-c", f"core.hooksPath={os.devnull}", "update-ref", "--no-deref", "HEAD", head)
    _git(checkout, "read-tree", head)
    _copy_inputs(Path(binding["path"]), checkout)
    if _checkout_content(checkout) != checkpoint["content_sha256"]:
        raise CandidateChanged("The copied candidate differs from the settled writer")
    _require_candidate(worktrees, binding, manifest, checkpoint, base)
    return {file.relative_to(checkout): _checkout_entry(file, info)
            for file, info in _physical_entries(checkout, skip_nested_git=True)}


def _preserved(checkout, head, inputs):
    try:
        if _exact_oid(_git(checkout, "rev-parse", "--verify", "HEAD").stdout) != head:
            return False
        observed = {}
        for file, info in _physical_entries(checkout, skip_nested_git=True):
            name = file.relative_to(checkout)
            if name in inputs:
                observed[name] = _checkout_entry(file, info)
        return observed == inputs
    except (OSError, RuntimeError, ValueError):
        return False


async def _inspect(function, *args):
    # The scratch directory must outlive a capture that is already in a thread.
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def _authorize(db, workspace, session, goal, *, check_deadline=False):
    if _goal_in(db, workspace, session) != goal:
        raise GoalRevisionChanged("The goal changed before the candidate check could be admitted")
    if check_deadline and deadline_reached(goal["execution"]):
        raise GoalDeadlineReached("The goal execution deadline elapsed")
    require_active_assignment(db, goal["assignment"])
    pin = goal["plan"]
    _require_plan(db, workspace, session, pin["revision"], pin["digest"], at=pin["at"])


async def _run_check(writer, goal, check, context):
    worktrees, binding, manifest, checkpoint, proof = context
    name = check["name"]
    admission = {"name": name}
    if deadline_reached(goal["execution"]):
        return "deadline_reached", None
    deadline = goal["execution"].get("deadline")
    with tempfile.TemporaryDirectory(prefix="wairu-goal-check-", ignore_cleanup_errors=True) as directory:
        checkout = Path(directory) / "candidate"
        try:
            inputs = await _inspect(_capture, worktrees, binding, manifest, checkpoint, proof["base"], checkout)
        except CandidateChanged:
            return "candidate_changed", None
        except (OSError, RuntimeError, ValueError):
            return "unavailable", None
        try:
            await writer.record(f"start/{name}", "candidate.check.started", admission, before_insert=lambda db: _authorize(
                db, writer.workspace, writer.parent, goal, check_deadline=True,
            ))
        except GoalDeadlineReached:
            return "deadline_reached", None
        timeout = check["timeout_seconds"]
        remaining = deadline - time.time() if deadline is not None else timeout
        try:
            if remaining <= 0:
                raise GoalDeadlineReached("The goal execution deadline elapsed before the verifier started")
            result = await run_local_command(check["argv"], timeout_seconds=min(timeout, remaining),
                                             output_limit=_VERIFIER_PREVIEW_LIMIT, cwd=checkout,
                                             env=repository_environment())
        except GoalDeadlineReached:
            result = {"state": "deadline_reached"}
        except (OSError, ValueError) as exc:
            result = {"state": "unavailable", "stderr": str(exc)[:_VERIFIER_PREVIEW_LIMIT]}
        else:
            if result["timed_out"]:
                result["state"] = "deadline_reached" if remaining < timeout else "timed_out"
            elif not await _inspect(_preserved, checkout, checkpoint["head"], inputs):
                result["state"] = "snapshot_changed"
            else:
                result["state"] = "passed" if result["returncode"] == 0 else "failed"
        seq = await writer.record(f"finish/{name}", "candidate.check.finished", {**admission, **result})
    return result["state"], seq


async def verify_worker_candidate(journal, workspace, session, goal, sealed):
    """Adopt settled checks after restart and preserve uncertain local effects."""
    context = await asyncio.to_thread(_basis, journal, workspace, goal, sealed)
    worktrees, binding, manifest, checkpoint, proof = context
    identifier = uuid5(UUID(proof["batch"]), "candidate-checks/v1").hex
    writer = JournalWriter(journal, workspace, session, _CATEGORY, identifier)
    rows = await asyncio.to_thread(_read_checks, writer)
    if rows:
        opening = rows[0]
        if opening["kind"] != "candidate.opened":
            raise JournalConflict("The candidate verification has no recorded opening")
        if opening["body"] != proof:
            return {"id": identifier, **opening["body"], "state": "candidate_changed", "checks": []}
        writer.tail = rows[-1]["seq"]
    else:
        await writer.record("open", "candidate.opened", proof,
                            before_insert=lambda db: _authorize(db, workspace, session, goal))
    previous = goal["execution"]["round"].get("feedback")
    if previous and all(previous[key] == proof[key] for key in ("base", "head", "content_sha256")):
        try:
            await asyncio.to_thread(_require_candidate, worktrees, binding, manifest, checkpoint, proof["base"])
        except CandidateChanged:
            status = "candidate_changed"
        else:
            status = "candidate_unchanged"
        return {"id": identifier, **proof, "state": status, "checks": [], "previous": previous["id"]}
    checks = []
    check_rows = {row["body"]["name"]: row for row in rows[1:]}
    for check in manifest["verification_profile"]["checks"]:
        name = check["name"]
        if previous := check_rows.get(name):
            seq = previous["seq"]
            status = previous["body"]["state"] if previous["kind"] == "candidate.check.finished" else "unconfirmed"
        else:
            status, seq = await _run_check(writer, goal, check, context)
        checks.append({"name": name, "state": status, **({"seq": seq} if seq is not None else {})})
        if status not in {"passed", "failed"}:
            return {"id": identifier, **proof, "state": status, "checks": checks}
    try:
        await asyncio.to_thread(_require_candidate, worktrees, binding, manifest, checkpoint, proof["base"])
    except CandidateChanged:
        status = "candidate_changed"
    else:
        status = "failed" if any(check["state"] == "failed" for check in checks) else "passed"
    return {"id": identifier, **proof, "state": status, "checks": checks}


def _read_checks(writer):
    with writer.journal.transaction() as db:
        if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
                      (writer.id, writer.workspace, writer.parent, writer.category)).fetchone():
            return list(writer.journal.replay_in(db, writer.workspace, writer.category, writer.id))
    return []


def read_candidate_check(journal, workspace, session, identifier, name):
    """Read one check's bounded diagnostic receipt for the local operator."""
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ValueError("Choose the candidate verification ID shown by goal status or history")
    writer = JournalWriter(journal, workspace, session, _CATEGORY, identifier)
    rows = _read_checks(writer)
    for row in reversed(rows[1:]):
        if row["body"]["name"] == name:
            return {"verification": identifier, "seq": row["seq"], "state": "unconfirmed", **row["body"]}
    raise ValueError("This candidate check has no receipt in the selected session")
