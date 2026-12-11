"""Mark a stock task from an exact verified and landed Swarm result."""

import re
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.patch_files import write_revision
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.council_spec_draft import draft_metadata, read_spec_draft
from wairu.sessions.council_swarm_draft import parse_draft_selector
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.tower import Tower
from wairu.sessions.tower_landing import (
    guard_landed_paths, require_landed_paths, require_matching_landed_draft, settled_landing,
)
from wairu.sessions.worktrees import Worktrees
from wairu.specflow import TASK_MARK, SpecError, resolve_project, task_entries

_CATEGORY = "spec-task-reconciliation"
_PREPARED = "spec.task_reconciliation_prepared"
_SETTLED = "spec.task_reconciliation_settled"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _read_task_context(cwd, settings, assignment):
    project = resolve_project(cwd, settings, assignment["framework"])
    item = Path(assignment["item"])
    selector = item.name if assignment["framework"] == "openspec" else item.as_posix()
    if project.root != cwd or project.select_item(selector) != item:
        raise SpecError("task_changed", "Reconcile from the project root for the assigned item.")
    inventory = project.inventory(item)
    if inventory["issues"] or inventory["unsupported"]:
        raise SpecError("task_changed", "Resolve the selected item's artifact diagnostics before reconciling it.")
    artifacts = {row["path"]: row["sha256"] for row in inventory["artifacts"]}
    for source in assignment["sources"]:
        data = project.read(Path(source["path"])) if artifacts.get(source["path"]) == source["sha256"] else None
        if (data is None or sha256(data).hexdigest() != source["sha256"]
                or data.decode("utf-8").splitlines()[source["first"] - 1:source["last"]] != source["lines"]):
            raise SpecError("source_changed", f"The assigned requirement evidence changed in {source['path']}.")
    path = item / "tasks.md"
    task = assignment["task"]
    if task["checked"]:
        raise SpecError("task_changed", "The original writer assignment did not select an open task.")
    if task["path"] != path.as_posix() or (raw := project.read(path)) is None:
        raise SpecError("task_changed", "The assigned task file is unavailable.")
    text = raw.decode("utf-8")
    selected = [(line, checked, label) for line, checked, label in task_entries(text)
                if label.split(maxsplit=1)[:1] == [task["id"]]]
    if len(selected) != 1 or selected[0][2] != task["label"]:
        raise SpecError("task_changed", "The assigned task row was removed, renamed, changed or duplicated.")
    line, checked, _ = selected[0]
    if checked:
        return path, raw, None
    lines = text.splitlines(keepends=True)
    offset = TASK_MARK.match(lines[line - 1]).start(1)
    lines[line - 1] = lines[line - 1][:offset] + "x" + lines[line - 1][offset + 1:]
    return path, raw, "".join(lines).encode("utf-8")


def _events(journal, workspace, stream):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                          (stream, workspace, _CATEGORY)).fetchone():
                return list(journal.replay_in(db, workspace, _CATEGORY, stream))
    except (FileNotFoundError, UninitializedJournal):
        pass
    return []


def _stream_for_digest(digest: str):
    if not _DIGEST.fullmatch(digest):
        raise SpecError("invalid_reconciliation", "Use the exact SHA-256 from the reconciliation preview.")
    return uuid5(NAMESPACE_URL, f"wairu:spec-task-reconcile:{digest}").hex


def read_task_reconciliation(journal, workspace, digest):
    """Load a settled checkbox change by its exact plan digest."""
    saved = _events(journal, workspace, _stream_for_digest(digest))
    if (len(saved) != 2 or saved[0]["kind"] != _PREPARED or saved[1]["kind"] != _SETTLED
            or contract_digest(saved[0]["body"]) != digest or saved[1]["body"].get("state") != "reconciled"):
        raise SpecError("invalid_reconciliation", "Select a settled spec reconciliation in this workspace.")
    return {**saved[0]["body"], **saved[1]["body"], "sha256": digest}


@contextmanager
def guard_reconciled_task(journal, cwd, settings, receipt):
    """Reopen the original requirement and protect its current landed images."""
    workspace = str(cwd)
    source = receipt["source"]
    selector = f"{source['batch']}/{source['member']}@{source['generation']}#{source['receipt']}"
    worktrees = Worktrees(journal, cwd)
    with worktrees.coordinator.claim():
        evidence, _ = read_spec_draft(selector, journal=journal, workspace=workspace)
        draft = evidence["draft"]
        landing = settled_landing(Tower(worktrees), draft["worktree"], receipt["landing"]["digest"])
        require_matching_landed_draft(worktrees, landing, draft["base"], draft["head"], draft["verification"]["run"])
        reconciled_path = receipt["tasks_path"]
        with guard_landed_paths(worktrees, cwd, landing, reconciled_path=reconciled_path) as head:
            path, raw, updated = _read_task_context(cwd, settings, draft["assignment"])
            if path.as_posix() != reconciled_path or updated is not None:
                raise SpecError("task_changed", "The reconciled specification task is no longer checked.")
            if reconciled_path in landing["entries"] and byte_revision(raw) != receipt["after"]:
                raise SpecError("task_changed", "The landed checklist changed after reconciliation.")
            yield draft["assignment"], head


def reconcile_task(journal, cwd: Path, settings, selector, *, landing_digest=None, apply=None):
    cwd = cwd.resolve()
    workspace = str(cwd)
    batch, member, generation, result_seq = parse_draft_selector(selector)
    stream = _stream_for_digest(apply) if apply is not None else None
    worktrees = Worktrees(journal, cwd)
    with worktrees.coordinator.claim():
        saved = _events(journal, workspace, stream) if stream else []
        pending = saved[0]["body"] if saved else None
        if pending:
            source = pending["source"]
            if (saved[0]["kind"] != _PREPARED or contract_digest(pending) != apply
                    or (source["batch"], source["member"], source["generation"]) != (batch, member, generation)
                    or result_seq not in (None, source["receipt"])
                    or landing_digest not in (None, pending["landing"]["digest"])):
                raise SpecError("invalid_reconciliation", "This preview belongs to another task or landing.")
            if len(saved) == 2 and saved[-1]["kind"] == _SETTLED:
                return {**pending, **saved[-1]["body"], "sha256": apply}
            if len(saved) != 1:
                raise SpecError("invalid_reconciliation", "The recorded reconciliation has an invalid state.")
            landing_digest = pending["landing"]["digest"]

        evidence, _ = read_spec_draft(selector, journal=journal, workspace=workspace)
        draft = evidence["draft"]
        landing = settled_landing(Tower(worktrees), draft["worktree"], landing_digest)
        require_matching_landed_draft(worktrees, landing, draft["base"], draft["head"], draft["verification"]["run"])
        path, raw, updated = _read_task_context(cwd, settings, draft["assignment"])
        before = byte_revision(raw)
        reconciled_path = path.as_posix() if pending and before == pending["after"] else None
        require_landed_paths(worktrees, cwd, landing, reconciled_path=reconciled_path)
        if pending is None and updated is None:
            raise SpecError("task_already_checked", "The task is already checked. Reopen its saved reconciliation with --apply if available.")
        if pending is None:
            plan = {
                "schema": "wairu.spec.reconcile/v1", "root": workspace,
                "source": {"batch": batch, **draft_metadata(draft)},
                "landing": {key: landing[key] for key in ("digest", "receipt", "review", "base", "head", "target")},
                "tasks_path": path.as_posix(), "before": before, "after": byte_revision(updated),
            }
        else:
            plan = pending
            if path.as_posix() != plan["tasks_path"] or before not in (plan["before"], plan["after"]):
                raise SpecError("task_changed", "The task file changed after reconciliation was admitted.")
            if before == plan["before"] and (updated is None or byte_revision(updated) != plan["after"]):
                raise SpecError("task_changed", "The checkbox edit no longer matches the admitted image.")
        digest = contract_digest(plan)
        if apply is None:
            return {**plan, "state": "preview", "sha256": digest}
        if apply != digest:
            raise SpecError("plan_changed", "The reconciliation changed. Inspect the current preview and retry.")

        def record(sequence, kind, body):
            return journal.append(stream=stream, workspace=workspace, parent=path.parent.as_posix(),
                                  category=_CATEGORY, expected_tail=sequence, command=kind, kind=kind, body=body)

        with guard_landed_paths(worktrees, cwd, landing, reconciled_path=reconciled_path) as target_head:
            if pending is None:
                record(0, _PREPARED, plan)
            if before == plan["before"]:
                write_revision(cwd / path, updated, before)
            _, observed, _ = _read_task_context(cwd, settings, draft["assignment"])
            if byte_revision(observed) != plan["after"]:
                raise SpecError("task_changed", "The reconciled task bytes changed before recording the receipt.")
            require_landed_paths(worktrees, cwd, landing, reconciled_path=path.as_posix())
            settlement = {"state": "reconciled", "target_head": target_head}
            record(1, _SETTLED, settlement)
        return {**plan, **settlement, "sha256": digest}
