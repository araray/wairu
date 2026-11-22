"""Assignment-scoped file access and durable exclusive swarm ownership."""

from __future__ import annotations

import json
import re
from pathlib import Path

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.journal import contract_digest
from wairu.sessions.worktree_handoffs import handoff_progress
from wairu.sessions.worktree_verifiers import (
    PROFILED_WORKTREE_CATEGORY,
    ROUND_STARTED,
    VERIFIER_FINISHED,
    VERIFIER_STARTED,
    profile_rounds,
    round_summary,
    verifier_runs,
)
from wairu.sessions.worktrees import (
    BOUND_REVIEWER_WORKTREE_CATEGORY,
    REVIEWER_WORKTREE_CATEGORY,
    WORKTREE_CATEGORIES,
)

ASSIGNMENT_ID = re.compile(r"[0-9a-f]{32}")
WORKTREE_READS = frozenset({"read_file_lines"})
WORKTREE_EDITS = frozenset({"patch_file", "edit_file"})


def member_worktrees(manifest):
    bindings = manifest.get("member_worktrees")
    if bindings is None:
        if "worktree_binding" in manifest:
            raise ValueError("Missing worktree assignments")
        return []
    if (
        not isinstance(bindings, list) or len(bindings) != len(manifest["items"])
        or not any(bindings)
        or not isinstance(manifest.get("worktree_system"), str) or not manifest["worktree_system"]
        or not isinstance(manifest.get("worktree_catalog"), list) or not manifest["worktree_catalog"]
        or manifest.get("worktree_binding") != contract_digest({
            "members": bindings, "catalog": manifest["worktree_catalog"], "system": manifest["worktree_system"],
        })
        or not (manifest.get("worker_transport") or manifest.get("worker_checkpoint"))
    ):
        raise ValueError("Invalid recorded swarm worktree binding")
    seen = set()
    for binding in bindings:
        if binding is None:
            continue
        if (
            not isinstance(binding, dict)
            or set(binding) != {"assignment", "path", "branch", "base", "owned_paths", "common"}
            or not all(isinstance(binding[key], str) for key in ("assignment", "path", "branch", "base", "common"))
            or not ASSIGNMENT_ID.fullmatch(binding["assignment"])
            or binding["assignment"] in seen
            or binding["branch"] != f"refs/heads/wairu/assignments/{binding['assignment']}"
            or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", binding["base"])
            or not all(Path(binding[key]).is_absolute() for key in ("path", "common"))
            or not isinstance(binding["owned_paths"], list) or not binding["owned_paths"]
            or any(not isinstance(path, str) or not path for path in binding["owned_paths"])
        ):
            raise ValueError("Invalid or repeated worktree assignment")
        seen.add(binding["assignment"])
    return bindings


def reserve_worktrees(db, batch, bindings):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_worktree_owners (
        assignment TEXT PRIMARY KEY, batch TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL
    )""")
    for member, binding in enumerate(bindings, 1):
        if binding and not db.execute(
            "INSERT INTO swarm_worktree_owners VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (binding["assignment"], batch, member),
        ).rowcount:
            raise ValueError(f"Worktree {binding['assignment']} already has a swarm assignment")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_worktree_binding BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
          AND kind='batch.opened' AND json_extract(body,'$.worktree_binding') IS NOT NULL
          AND json_extract(body,'$.worktree_binding') IS NOT json_extract(NEW.body,'$.worktree_binding'))
        BEGIN SELECT RAISE(ABORT,'This batch requires its original worktree binding'); END""")


def worktree_progress(journal, bindings):
    """Summarize a worktree's checks, latest verdict and publication from one snapshot."""
    scopes = {binding["assignment"]: binding["common"] for binding in bindings if binding}
    placeholders = ",".join("?" for _ in scopes)
    with journal.transaction() as db:
        db.execute("BEGIN")
        handoffs = handoff_progress(db, scopes)
        rows = db.execute(f"""SELECT e.stream, s.workspace, e.kind, e.seq,
                   CASE WHEN e.kind=? THEN json_remove(e.body, '$.stdout', '$.stderr') ELSE e.body END AS body
            FROM events e
            JOIN streams s ON s.id=e.stream
            WHERE s.category IN (?, ?, ?, ?, ?) AND e.stream IN ({placeholders}) AND (
              (e.kind IN ('worktree.reviewed','worktree.prepared')
                AND e.seq=(SELECT max(latest.seq) FROM events latest
                           WHERE latest.stream=e.stream AND latest.kind=e.kind))
              OR (s.category IN (?, ?, ?) AND e.kind IN ('worktree.reserved', ?, ?, ?)))
            ORDER BY e.seq""", (VERIFIER_FINISHED, *WORKTREE_CATEGORIES, *scopes, PROFILED_WORKTREE_CATEGORY,
                               REVIEWER_WORKTREE_CATEGORY, BOUND_REVIEWER_WORKTREE_CATEGORY,
                               ROUND_STARTED, VERIFIER_STARTED, VERIFIER_FINISHED)).fetchall()
    progress = {assignment: {"handoff": state} for assignment, state in handoffs.items()}
    published, verification_events = {}, {}
    for row in rows:
        assignment = row["stream"]
        if row["workspace"] != scopes[assignment]:
            continue
        body = json.loads(row["body"])
        if row["kind"] == "worktree.reviewed":
            progress.setdefault(assignment, {})["review"] = {
                "seq": row["seq"], "decision": body["decision"], "base": body["base"], "head": body["head"],
                **{key: body[key] for key in ("verifications", "council", "verification_round") if key in body},
            }
        elif row["kind"] == "worktree.prepared":
            published[assignment] = {"review_seq": body["review_seq"], "branch": body["branch"]}
        else:
            verification_events.setdefault(assignment, []).append({"kind": row["kind"], "seq": row["seq"], "body": body})
    for assignment, events in verification_events.items():
        if policy := events[0]["body"].get("reviewer_profile"):
            progress.setdefault(assignment, {})["reviewer_profile"] = {
                "name": policy["preset"]["name"], "sha256": policy["sha256"],
            }
        if rounds := profile_rounds(events):
            profile = events[0]["body"]["verification_profile"]
            progress.setdefault(assignment, {})["verification_round"] = round_summary(
                profile, rounds[-1], verifier_runs(events),
            )
    for assignment, record in progress.items():
        review = record.get("review")
        if review and (branch := published.get(assignment)) and branch["review_seq"] == review["seq"]:
            review["published_branch"] = branch["branch"]
    return progress


class WorkerCheckout:
    """Resolve tools within the original assignment without changing process cwd."""

    def __init__(self, worktrees, binding):
        self.worktrees = worktrees
        self.binding = binding
        self.root = Path(binding["path"])
        self.owned = [Path(path) for path in binding["owned_paths"]]

    def resolve(self, path: str, allowed_dirs: list[str], *, write: bool = False) -> Path:
        try:
            self.worktrees.check_worker_checkout(self.binding)
            requested = self.root / path
            resolved = resolve_workspace_path(str(requested), allowed_dirs)
            relative = resolved.relative_to(self.root)
            lexical = requested.relative_to(self.root)
            if any(part.lower() == ".git" for part in (*lexical.parts, *relative.parts)):
                raise ValueError
            if write and (lexical != relative or not any(relative.is_relative_to(scope) for scope in self.owned)):
                raise ValueError
        except (OSError, ValueError, RuntimeError) as exc:
            raise PermissionError("Path is outside the admitted worktree scope or the checkout changed") from exc
        return resolved
