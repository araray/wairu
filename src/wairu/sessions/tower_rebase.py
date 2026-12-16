"""Replay a committed assignment on an exact target and retain its provenance."""

import json
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_worktrees import worker_settlement
from wairu.sessions.tower_landing import (
    _abort_checkout,
    _checkout_phase,
    _entries,
    _prepared_refs,
    _require_idle_target,
    _write_phase,
)
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.worktree_retirement import (
    install_rebase_fence,
    require_active_assignment,
    require_idle,
    worktree_owner,
)
from wairu.sessions.worktrees import _check_committed_content, _checkout_content, _exact_oid, _git

_CATEGORY = "tower-rebase"
_ADMITTED = "tower.rebase_admitted"
_STARTED = "tower.rebase_started"
_STAGED = "tower.rebase_staged"
_SETTLED = "tower.rebase_settled"
_CONFLICT = "tower.rebase_conflict"
_ABORTED = "tower.rebase_aborted"


def _stream(tower, digest):
    return uuid5(NAMESPACE_URL, f"wairu:tower-rebase:{tower.coordinator.id}:{digest}").hex


def _events(tower, assignment, digest):
    stream = _stream(tower, digest)
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=? AND parent=?",
                      (stream, tower.workspace, _CATEGORY, assignment)).fetchone():
            events = list(tower.journal.replay_in(db, tower.workspace, _CATEGORY, stream))
            if contract_digest(events[0]["body"]["proposal"]) != digest:
                raise ValueError("The saved Tower rebase preview changed")
            return events
    return []


def _source(tower, owner):
    if owner is None:
        return None
    batch, member = owner
    launch, roster = batch_status(tower, batch)
    row = roster["members"][member - 1]
    if row["state"] != "completed" or row.get("continued_as"):
        raise ValueError("Rebase after the original Tower writer completes")
    if launch["missions"][member - 1].get("kind") == "artifact":
        # Artifact acceptance independently examines the exact owner-edited tip.
        return None
    return {"batch": batch, "member": member, "generation": row.get("generation", 1), "workspace": launch["workspace"],
            "checkpoint": worker_settlement(launch["worktrees"][member - 1], row["result"])}


def _receipts(tower, assignment, kind):
    with tower.journal.transaction() as db:
        rows = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=? ORDER BY s.created DESC, s.id DESC""",
            (tower.workspace, assignment, _CATEGORY, kind)).fetchall()
    return [json.loads(row["body"]) for row in rows]


def pending_rebases(tower, *, assignment=None):
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        return {row["parent"]: json.loads(row["body"])["proposal"] for row in db.execute("""SELECT s.parent,e.body
            FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
            WHERE s.workspace=? AND s.category=? AND (? IS NULL OR s.parent=?) AND e.kind IN (?,?,?)""",
            (tower.workspace, _CATEGORY, assignment, assignment, _ADMITTED, _STARTED, _STAGED))}
    return {}


def automatic_rebase_status(tower, assignment, grant, tip, target, *, diverged):
    """Project the receipt for this plan and the current pair of Git tips."""
    with tower.journal.transaction() as db:
        rows = db.execute("""SELECT tail.kind, tail.body, json_extract(first.body, '$.proposal') AS proposal
            FROM streams s JOIN events first ON first.stream=s.id AND first.seq=1
            JOIN events tail ON tail.stream=s.id AND tail.seq=s.tail
            WHERE s.workspace=? AND s.parent=? AND s.category=? ORDER BY s.created DESC, s.id DESC""",
            (tower.workspace, assignment, _CATEGORY)).fetchall()
    for row in rows:
        proposal = json.loads(row["proposal"])
        ours = proposal.get("automatic") == grant
        if row["kind"] in {_ADMITTED, _STARTED, _STAGED}:
            digest = contract_digest(proposal)
            if not ours:
                return {"state": "manual", "digest": digest}
            marker = f"refs/wairu/worktrees/{assignment}/rebased/{digest}"
            current = (proposal["head"], proposal["onto"]) == (tip, target) or tower.worktrees._ref(marker)
            state = "pending" if current else "stale"
            return {"state": state, "digest": digest, "before": proposal["head"], "onto": proposal["onto"]}
        if not ours:
            continue
        if diverged and (proposal["head"], proposal["onto"]) == (tip, target):
            if row["kind"] == _CONFLICT:
                return {"state": "conflict", "paths": json.loads(row["body"])["paths"]}
            if row["kind"] == _ABORTED:
                return {"state": "aborted"}
        if row["kind"] == _SETTLED:
            result = json.loads(row["body"])
            if result["head"] == tip and not diverged and tower.worktrees._ref(result["ref"]) == tip:
                return {key: result[key] for key in ("state", "head", "before", "onto", "ref")}
    return {"state": "ready", "before": tip, "onto": target} if diverged else None


def rebased_submission(tower, assignment, source):
    """Resolve a successor checkpoint only for the current tip and original worker result."""
    branch = tower.worktrees._events(assignment)[0]["body"]["branch"]
    head = tower.worktrees._ref(branch)
    for result in _receipts(tower, assignment, _SETTLED):
        if (result["head"] == head and result["source"] == source
                and tower.worktrees._ref(result["ref"]) == head
                and tower.worktrees._ref(result["retained"]) == result["before"]):
            return result
    return None


def standalone_writer_rebase(db, common, assignment, source, checkpoint, head):
    """Link a writer's exact published result to a later standalone rebase."""
    batch, member = member_ref(source["source_id"])
    generation = source["generation"]
    result = db.execute(
        """SELECT e.seq, s.workspace FROM events e JOIN streams s ON s.id=e.stream
           WHERE s.id=? AND s.category='swarm' AND e.command=? AND e.kind='member.result'""",
        (batch, f"{generation}:result-{member}"),
    ).fetchone()
    if not result:
        return None
    receipt = result["seq"]
    stream = uuid5(NAMESPACE_URL, f"wairu:swarm-commit:{batch}:{member}:{generation}:{receipt}").hex
    commit = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-commit'
             AND e.kind='swarm.commit_settled'""",
        (stream, common, assignment),
    ).fetchone()
    if not commit:
        return None
    operation = json.loads(commit["body"])
    writer = {"batch": batch, "member": member, "generation": generation}
    if operation["source"] != {
        **writer, "workspace": result["workspace"], "receipt": receipt, "checkpoint": checkpoint,
    }:
        return None
    rows = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
             AND json_extract(e.body, '$.proposal.scope')='worktree'
             AND json_extract(e.body, '$.proposal.writer.batch')=?
             AND json_extract(e.body, '$.proposal.writer.member')=?
             AND json_extract(e.body, '$.proposal.writer.generation')=?""",
        (common, assignment, _CATEGORY, _SETTLED, batch, member, generation),
    )
    rebases = (json.loads(row["body"]) for row in rows)
    by_head = {rebase["head"]: rebase for rebase in rebases}
    if head not in by_head:
        return None
    rebased = by_head[head]["checkpoint"]
    refs = [(operation["ref"], operation["head"])]
    visited = set()
    while head != operation["head"]:
        if head in visited or head not in by_head:
            return None
        visited.add(head)
        rebase = by_head[head]
        refs.extend(((rebase["ref"], head), (rebase["retained"], rebase["before"])))
        head = rebase["before"]
    return rebased, refs


def _idle_writer(db, tower, assignment, owner):
    generation = require_idle(db, tower.workspace, assignment, owner, operation="rebase")
    return {"batch": owner[0], "member": owner[1], "generation": generation} if owner else None


def _plan(tower, assignment, manifest, owner, *, automatic=None, standalone=False):
    worktrees = tower.worktrees
    if automatic and owner != (automatic["batch"], automatic["member"]):
        raise ValueError("The planned Tower writer changed before rebasing")
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        require_active_assignment(db, assignment)
        writer = _idle_writer(db, tower, assignment, owner)
    checkout = Path(manifest["path"])
    status, head, _ = worktrees._live_tree(manifest, status=False)
    if status != "ready" or head is None or checkout.resolve() != checkout:
        raise ValueError("Use the original registered assignment checkout on its own branch")
    _check_committed_content(checkout, head)
    target, onto = worktrees.target_branch(manifest["target"])
    _require_idle_target(tower, target)
    if automatic:
        from wairu.sessions.tower_artifacts import changes_requested

        if changes_requested(tower, assignment, head):
            raise ValueError("Resolve the requested artifact changes before rebasing")
    bases = _git(worktrees.origin, "merge-base", "--all", head, onto).stdout.splitlines()
    if len(bases) != 1:
        raise ValueError("Rebase requires a unique common base")
    base = _exact_oid(bases[0])
    worktrees._check_ancestry(manifest, base, head)
    if base == onto or base == head:
        raise ValueError("The committed assignment has no changes to replay onto this target")
    if _git(worktrees.origin, "rev-list", "--merges", f"{base}..{head}").stdout:
        raise ValueError("Rebase requires a linear sequence of assignment commits")
    paths, _ = worktrees._changed_paths(manifest, base, head, require_changes=False)
    source = None if standalone else _source(tower, owner)
    if source:
        if source["generation"] != writer["generation"]:
            raise ValueError("The Tower writer changed during the rebase preview")
        previous = rebased_submission(tower, assignment, source)
        checkpoint = previous["checkpoint"] if previous else source["checkpoint"]
        current = worktrees.worker_checkpoint({**manifest, "common": tower.workspace, "checkpoint": checkpoint},
                                              advance=True)
        if current["head"] != head or current["content_sha256"] != checkpoint["content_sha256"]:
            raise ValueError("Commit the settled worker's exact files before rebasing its submission")
    info = checkout.lstat()
    attempts = sum((item["before"], item["onto"]) == (head, onto) for item in _receipts(tower, assignment, _ABORTED))
    return {"version": 1, "tower": tower.coordinator.id, "assignment": assignment, "checkout": str(checkout),
            "location": [info.st_dev, info.st_ino], "branch": manifest["branch"], "target": target,
            "base": base, "head": head, "onto": onto, "paths": paths, "source": source, "attempt": attempts + 1,
            **({"writer": writer} if writer else {}), **({"automatic": automatic} if automatic else {}),
            **({"scope": "worktree"} if standalone else {})}


def _assignment(tower, assignment, *, existing=False, automatic=False, standalone=False):
    state, owners = tower._snapshot()
    if standalone:
        if assignment in owners and not existing:
            raise ValueError("Use /tower rebase for an enrolled worktree assignment")
        manifest = tower.worktrees._events(assignment)[0]["body"]
        with tower.journal.transaction() as db:
            return manifest, worktree_owner(db, assignment)
    if assignment not in owners:
        raise ValueError("Choose an enrolled Tower assignment")
    manifest = tower.worktrees._events(assignment)[0]["body"]
    if automatic and (not state["enabled"] or state["base"] != manifest["target"]):
        raise ValueError("Enable Tower on the approved plan target to continue automatic rebase")
    if not existing and state["base"] != manifest["target"]:
        raise ValueError("Select the assignment's target as the Tower base first")
    return manifest, owners[assignment]


def preview_rebase(tower, assignment, *, automatic=None, standalone=False):
    with tower.coordinator.claim(), tower.worktrees.coordinator.claim():
        if proposal := pending_rebases(tower, assignment=assignment).get(assignment):
            if (proposal.get("scope") == "worktree") != standalone:
                raise ValueError(f"Recover the pending rebase with {rebase_command(proposal)}")
            return proposal, True
        manifest, owner = _assignment(tower, assignment, automatic=bool(automatic), standalone=standalone)
        return _plan(tower, assignment, manifest, owner, automatic=automatic, standalone=standalone), False


def rebase_command(proposal):
    command = "/worktree" if proposal.get("scope") == "worktree" else "/tower"
    return f"{command} rebase {proposal['assignment']}"


def _replay(tower, proposal, manifest):
    origin = tower.worktrees.origin
    identity = _git(Path(proposal["checkout"]), "var", "GIT_COMMITTER_IDENT").stdout.strip()
    match = re.fullmatch(rb"(.+) <([^<>]+)> \d+ [+-]\d{4}", identity)
    if match is None:
        raise ValueError("Set a Git committer name and email before rebasing")
    name, email = map(os.fsdecode, match.groups())
    config = ("-c", f"core.hooksPath={os.devnull}", "-c", "gc.auto=0", "-c", "maintenance.auto=false")
    with tempfile.TemporaryDirectory(prefix="wairu-rebase-") as directory:
        clone = Path(directory) / "replay"
        _git(origin, *config, "clone", "--quiet", "--shared", "--no-checkout", "--no-tags", "--",
             str(tower.worktrees.common), str(clone), isolated_config=True)
        _git(clone, *config, "checkout", "--quiet", "--detach", proposal["head"], isolated_config=True)
        # Older Git rejects --no-update-refs. Disable branch updates through configuration.
        result = _git(clone, *config, "-c", f"user.name={name}", "-c", f"user.email={email}",
                      "-c", "rebase.updateRefs=false", "rebase", "--merge", "--no-autostash", "--no-gpg-sign", "--no-fork-point",
                      "--reapply-cherry-picks", "--empty=keep", "--onto", proposal["onto"], proposal["base"],
                      allowed=(0, 1), isolated_config=True)
        if result.returncode:
            unmerged = _git(clone, "diff", "--name-only", "--diff-filter=U", "-z", isolated_config=True).stdout
            if unmerged:
                return {"state": "conflict", "paths": [os.fsdecode(path) for path in unmerged.split(b"\0") if path]}
            raise ValueError(f"Git could not replay the assignment: {os.fsdecode(result.stderr).strip()[:1000]}")
        head = _exact_oid(_git(clone, "rev-parse", "HEAD", isolated_config=True).stdout)
        _git(origin, *config, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "--no-recurse-submodules",
             "--", str(clone), head, isolated_config=True)
    tower.worktrees._check_ancestry(manifest, proposal["onto"], head)
    tower.worktrees._changed_paths(manifest, proposal["onto"], head, require_changes=False)
    return {"checkout": proposal["checkout"], "target": proposal["branch"], "base": proposal["head"], "head": head,
            "entries": _entries(origin, proposal["head"], head)}


def apply_rebase(tower, assignment, digest, *, abort=False, stop=None, automatic=None, standalone=False):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Use the digest from the rebase preview")
    worktrees = tower.worktrees
    stream = _stream(tower, digest)
    prefix = f"refs/wairu/worktrees/{assignment}"
    marker = f"{prefix}/rebased/{digest}"

    def record(tail, kind, body, *, before_insert=None):
        return tower.journal.append(stream=stream, workspace=tower.workspace, parent=assignment, category=_CATEGORY,
                                    expected_tail=tail, command=kind, kind=kind, body=body, before_insert=before_insert)

    with tower.coordinator.claim(), worktrees.coordinator.claim():
        events = _events(tower, assignment, digest)
        tail = len(events)
        if events:
            saved = events[0]["body"]["proposal"]
            if (saved.get("scope") == "worktree") != standalone:
                raise ValueError(f"Recover this rebase with {rebase_command(saved)}")
            if automatic and saved.get("automatic") != automatic:
                raise ValueError("The pending rebase belongs to another operator")
        if events and events[-1]["kind"] in {_SETTLED, _CONFLICT, _ABORTED}:
            return events[-1]["body"]
        manifest, owner = _assignment(tower, assignment, existing=bool(events), automatic=bool(automatic),
                                      standalone=standalone)
        published = worktrees._ref(marker)

        def require_writer(db):
            writer = _idle_writer(db, tower, assignment, owner)
            expected = proposal.get("writer")
            if expected is None and (source := proposal.get("source")):
                expected = {key: source[key] for key in ("batch", "member", "generation")}
            if (standalone or expected is not None) and writer != expected:
                raise ValueError("The original writer changed after the rebase preview")

        def admit(db):
            require_active_assignment(db, assignment)
            require_writer(db)
            install_rebase_fence(db)

        if not events:
            if abort:
                raise ValueError("There is no admitted rebase to abort")
            if pending := pending_rebases(tower, assignment=assignment).get(assignment):
                raise ValueError(f"Finish or abort the pending rebase with {rebase_command(pending)}")
            proposal = _plan(tower, assignment, manifest, owner, automatic=automatic, standalone=standalone)
            if contract_digest(proposal) != digest:
                raise ValueError("The rebase preview changed. Preview the current assignment again.")
            if stop is not None and stop.is_set():
                raise ValueError("Rebase cancelled before replay")
            publication = _replay(tower, proposal, manifest)
            if publication.get("state") == "conflict":
                result = {**publication, "proposal": proposal}
                record(0, _CONFLICT, result, before_insert=admit)
                return result
            _check_committed_content(Path(proposal["checkout"]), proposal["head"])
            tail = record(0, _ADMITTED, {"proposal": proposal, "publication": publication}, before_insert=admit)
        else:
            proposal = events[0]["body"]["proposal"]
            publication = events[0]["body"]["publication"]
            if not abort and published is None:
                with tower.journal.transaction(write=True) as db:
                    require_writer(db)
                    install_rebase_fence(db)
        checkout = Path(proposal["checkout"])
        current = worktrees._ref(proposal["branch"])
        started = any(event["kind"] == _STARTED for event in events)
        checkpoint = next((event["body"]["checkpoint"] for event in events if event["kind"] == _STAGED), None)
        before, onto, head = proposal["head"], proposal["onto"], publication["head"]
        retained = f"{prefix}/rebase-input/{digest}"
        candidate = f"{prefix}/rebase-candidate/{digest}"
        if published is None:
            location_problem = "The assignment checkout location changed"
            try:
                info = checkout.lstat()
            except FileNotFoundError:
                original_checkout = False
            else:
                original_checkout = checkout.resolve() == checkout and [info.st_dev, info.st_ino] == proposal["location"]
            if abort:
                outcome = (_abort_checkout(checkout, publication, started=started, current=current)
                           if original_checkout else {"reason": location_problem})
                if not outcome.get("reason") and worktrees._ref(candidate) == head:
                    worktrees._transaction(f"delete {candidate} {head}")
                result = {"state": "aborted", "before": before, "onto": onto, **({"reason": outcome["reason"]}
                          if outcome.get("reason") else {})}
                record(tail, _ABORTED, result)
                return result
            if not original_checkout:
                raise ValueError(location_problem)
            if current != before or worktrees._ref(proposal["target"]) != onto:
                raise ValueError("The assignment or target advanced. Abort the pending rebase and preview again.")
            _require_idle_target(tower, proposal["target"])
            if stop is not None and stop.is_set():
                raise ValueError("Rebase paused. Reuse the digest to resume.")
            refs = ((retained, before), (candidate, head))
            worktrees._transaction(*(f"verify {ref} {oid}" if worktrees._ref(ref) is not None
                                     else f"create {ref} {oid}" for ref, oid in refs))
            with _prepared_refs(checkout, proposal["branch"], before, head, (), marker, delete=((candidate, head),),
                                expect=((proposal["target"], onto), (retained, before)), reason="rebase assignment"):
                if _checkout_phase(checkout, publication, started=started) == "base":
                    if not started:
                        tail = record(tail, _STARTED, {"proposal": proposal})
                    if publication["entries"]:
                        _write_phase(checkout, publication, "base", "head")
                _check_committed_content(checkout, head)
                sealed = {"version": 1, "head": head, "content_sha256": _checkout_content(checkout)}
                if checkpoint is None:
                    checkpoint = sealed
                    tail = record(tail, _STAGED, {"proposal": proposal, "checkpoint": checkpoint})
                elif sealed != checkpoint:
                    raise ValueError("The staged replay no longer matches its receipt")
                if stop is not None and stop.is_set():
                    raise ValueError("Rebase paused before publication. Reuse the digest to resume.")
        if worktrees._ref(marker) != head or worktrees._ref(retained) != before or checkpoint is None:
            raise ValueError("The published rebase is missing its exact checkout or Git receipt")
        result = {"state": "rebased", "proposal": proposal, "source": proposal["source"], "before": before,
                  "onto": onto, "head": head, "ref": marker, "retained": retained, "checkpoint": checkpoint}
        record(tail, _SETTLED, result)
        return result
