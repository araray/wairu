"""Retain an approved Swarm repair separately from a changed checkout."""

from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.worktree_commits import WorkerCommit
from wairu.sessions.worktrees import (
    UNCHECKED_REPAIR,
    _check_owned_paths,
    _exact_oid,
    _git,
    recovered_draft_ref,
)

_CATEGORY = "swarm-repair-candidate"


def _stream_id(run):
    return uuid5(NAMESPACE_URL, f"wairu:swarm-repair-candidate:{run}").hex


def approved_checkout_entries(checkout, expected):
    """Read just the admitted targets when the complete checkout cannot be snapshotted."""
    from wairu.plugins.patch_files import _open_target, _stream_revision
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_draft_checks import _blob_revision, _git_file_mode
    from wairu.sessions.swarm_retry import WORKER_DRAFT_SNAPSHOT_CHANGED

    root = checkout.worktrees.origin
    checkout.worktrees.check_worker_checkout(checkout.binding)
    entries = {}
    for name, image in expected.items():
        try:
            path = checkout.resolve(name, [], write=True, inspect_entry=True)
            with _open_target(path, allow_missing_parent=image[0] == "absent") as target:
                if target is None:
                    entries[name] = None
                    continue
                with target.open_file() as (stream, info):
                    if (_stream_revision(stream), _git_file_mode(info.st_mode) if info else None) != image:
                        raise ValueError("The approved postimage changed")
                    entry = None
                    if stream is not None:
                        stream.seek(0)
                        oid = _exact_oid(_git(root, "hash-object", "-w", "--no-filters", "--stdin", input_file=stream).stdout)
                        entry = (image[1], oid)
            if _blob_revision(root, name, entry) != image:
                raise ValueError("The stored postimage changed")
            entries[name] = entry
        except (OSError, ValueError) as exc:
            raise UnsettledTurn(WORKER_DRAFT_SNAPSHOT_CHANGED,
                                f"The verifier candidate differs from the approved edit at {name!r}") from exc
    return entries


def retained_repair_entries(turn, step, calls, expected):
    """Recover staged bytes and fall back to the live file for older, unretained calls."""
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_draft_checks import _git_file_mode
    from wairu.sessions.swarm_repair_postimages import saved_repair_postimages
    from wairu.sessions.swarm_retry import WORKER_DRAFT_SNAPSHOT_CHANGED

    checkout = turn.worker.checkout
    root = checkout.worktrees.origin
    saved = saved_repair_postimages(turn, step, calls)
    entries = {}
    for name, (mode, data) in saved.items():
        if data is None:
            actual = ("absent", None)
        elif isinstance(data, bytes) and type(mode) is int and 0 <= mode <= 0o7777:
            actual = (byte_revision(data), _git_file_mode(mode))
        else:
            actual = None
        if actual is None or actual != expected.get(name):
            raise UnsettledTurn(WORKER_DRAFT_SNAPSHOT_CHANGED, f"The saved repair bytes no longer match the approval at {name!r}")
        entries[name] = None if data is None else (actual[1], _exact_oid(_git(
            root, "hash-object", "-w", "--no-filters", "--stdin", input_data=data,
        ).stdout))
    missing = {name: image for name, image in expected.items() if name not in entries}
    if missing:
        entries.update(approved_checkout_entries(checkout, missing))
    return entries


def retain_repair_candidate(turn, run, step, calls, previous, parent, entries, authorize):
    """Pin the checked predecessor plus only the approved postimages as a new candidate."""
    from wairu.sessions.tower_commit_tree import replace_tree_entries

    worker = turn.worker
    manager, binding = worker.checkout.worktrees, worker.checkout.binding
    _check_owned_paths(binding["owned_paths"], entries)
    tree = replace_tree_entries(manager.origin, previous["draft_commit"], entries)
    assignment = binding["assignment"]
    ref = recovered_draft_ref({"assignment": assignment, "run": run, "state": UNCHECKED_REPAIR})
    stream = _stream_id(run)
    head = manager._ref(ref)
    if head is None:
        head = _exact_oid(_git(
            manager.origin, "-c", "user.name=Wairu", "-c", "user.email=wairu@localhost",
            "-c", "commit.gpgSign=false", "commit-tree", tree, "-p", parent,
            "-m", f"Wairu approved Swarm repair {run}",
        ).stdout)
        manager._transaction(f"verify {binding['branch']} {parent}", f"create {ref} {head}")
    elif not WorkerCommit._matches_candidate(manager.origin, head, parent, tree):
        raise ValueError("The retained repair candidate differs from the approved edits")
    records = [turn.result_sequences[turn.call_key(step, call)] for call in calls]
    with worker.journal.transaction(write=True) as db:
        if db.execute("SELECT 1 FROM streams WHERE id=?", (stream,)).fetchone():
            saved = read_repair_candidate_in(db, turn, run)
            if saved is None or (saved["head"], saved["receipts"], saved["previous_run"]) != (
                head, records, previous["run"],
            ):
                raise ValueError("The retained repair receipt differs from the approved edits")
            return
        authorize(db)
        worker.journal.append_in_transaction(
            db, stream=stream, workspace=worker.workspace, parent=turn.id, category=_CATEGORY,
            expected_tail=0, command="retain", kind="repair_candidate.retained",
            body={"run": run, "step": step, "head": head, "parent": parent, "assignment": assignment,
                  "generation": worker.generation, "receipts": records, "previous_run": previous["run"],
                  "previous_head": previous["draft_commit"], "paths": sorted(entries)},
        )


def read_repair_candidate_in(db, turn, run=None):
    """Resolve a dedicated retention receipt and its exact saved native call group."""
    stream = _stream_id(run) if run is not None else None
    rows = db.execute("""SELECT id FROM streams
        WHERE workspace=? AND parent=? AND category=? AND (? IS NULL OR id=?)""",
        (turn.worker.workspace, turn.id, _CATEGORY, stream, stream)).fetchall()
    records = []
    for row in rows:
        [event] = turn.worker.journal.replay_in(db, turn.worker.workspace, _CATEGORY, row["id"])
        record = event["body"]
        if event["kind"] != "repair_candidate.retained" or _stream_id(record["run"]) != row["id"]:
            raise ValueError("Invalid repair candidate receipt")
        records.append(record)
    if not records:
        return None
    record = max(records, key=lambda entry: entry["receipts"][-1])
    from wairu.sessions.swarm_draft_checks import _run_id, settled_draft_edit_calls

    keys = [turn.call_key(record["step"], call) for call in settled_draft_edit_calls(turn, record["step"])]
    if (_run_id(turn.id, record["step"]) != record["run"] or not keys
            or [turn.result_sequences[key] for key in keys] != record["receipts"]
            or turn.worker.checkout.binding["assignment"] != record["assignment"]):
        raise ValueError("The retained repair no longer matches its native tool receipts")
    return record
