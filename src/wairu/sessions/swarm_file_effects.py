"""Observe native file effects that a stopped worker could not report."""

import sqlite3
from collections import defaultdict
from pathlib import Path

from wairu.sessions.file_publication import FilePublication
from wairu.sessions.patch_undo import PatchUndo, single_edit_undo_token
from wairu.sessions.swarm_timeline import (
    replay_worker_turn,
    swarm_batch_events,
    swarm_generation_events_in,
    swarm_reader,
    swarm_worker_turns,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout, member_worktrees
from wairu.sessions.worktrees import Worktrees


def stopped_file_effects(journal, workspace: str, batch: str, cursor: int, members: dict[int, int]) -> dict[int, list[dict]]:
    """Read pending effects from the stopped generations shown in recovery."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        owner = swarm_reader(journal, db, workspace, batch)
        events, manifest, _, starts = swarm_batch_events(db, owner, None)
        if events[-1]["seq"] != cursor:
            return {}
        bindings = member_worktrees(manifest)
        if not bindings:
            return {}
        turns = [
            item for item in swarm_worker_turns(journal, db, owner, manifest, starts, None, {})
            if item[0] in members and bindings[item[0] - 1]
        ]
        loaded = {}
        pending = []
        for worker, iteration, generation, _, body, sequence in swarm_generation_events_in(
            db, batch, turns, worker_kinds=("effect.started",),
        ):
            if worker is None or generation != members[worker.member]:
                continue
            proof = body.get("proof") or {}
            patch = proof.get("patch_files") or {}
            if patch.get("publication") != 1 and proof.get("publication") is not True:
                continue
            stream = worker.turn_id(iteration)
            if stream not in loaded:
                turn = replay_worker_turn(worker, iteration, manifest, generation)
                turn.load_in(db)
                loaded[stream] = turn
            turn = loaded[stream]
            step, call_id = body["step"], body["call_id"]
            if turn.call_key(step, call_id) in turn.results:
                continue
            tool = next(call["name"] for call in turn.steps[step]["calls"] if call["id"] == call_id)
            pending.append((worker.member, stream, sequence, tool, step, call_id, proof))

    observations = defaultdict(list)
    for member, stream, sequence, tool, step, call_id, proof in pending:
        binding = bindings[member - 1]
        files = _observe(journal, workspace, binding, stream, step, call_id, proof)
        observations[member].append({"turn_id": stream, "sequence": sequence, "tool": tool, "files": files})
    return observations


def _observe(journal, workspace, binding, stream, step, call_id, proof):
    patch = proof.get("patch_files")
    paths = [image["path"] for image in patch["files"]] if patch else [proof["path"]]
    try:
        checkout = WorkerCheckout(Worktrees(journal, Path(workspace)), binding)
        checkout.worktrees.check_worker_checkout(binding)
        if patch:
            def resolve(path, *, write):
                return checkout.resolve(path, [], write=write, inspect_entry=True)

            images = PatchUndo(journal, checkout.root).observe(patch, resolve, cleanup_stages=False)
            states = [{"before": "before", "after": "installed"}.get(image["state"], "unconfirmed")
                      for image in images]
        else:
            checkout.resolve(proof["path"], [], write=True, inspect_entry=True)
            token = single_edit_undo_token(stream, step, call_id)
            observed = FilePublication(journal, workspace, stream, token, proof).inspect(cleanup_stages=False)
            states = [{"before": "before", "confirmed": "installed"}.get(observed, "unconfirmed")]
    except (OSError, ValueError, sqlite3.Error):
        states = ["unavailable"] * len(paths)
    root = Path(binding["path"])
    return [{"path": Path(path).relative_to(root).as_posix(), "state": state}
            for path, state in zip(paths, states, strict=True)]
