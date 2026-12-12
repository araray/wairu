"""Repository-level coordination over the managed worktree journal."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import suppress
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest
from wairu.sessions.worktree_retirement import worktree_owner
from wairu.sessions.worktrees import WORKTREE_CATEGORIES, Worktrees

_CATEGORY = "tower"
_TEARDOWN = "tower-teardown"


def tower_identity(repository: str) -> str:
    return uuid5(NAMESPACE_URL, f"wairu:tower:{repository}").hex


def tower_configuration(db, repository: str, identity: str, *, include_members=True):
    state = {"enabled": False, "base": None, "anchored_head": None, "through_seq": 0}
    members = set()
    for event in db.execute("""SELECT e.seq,e.kind,e.body FROM streams s JOIN events e ON e.stream=s.id
        WHERE s.id=? AND s.workspace=? AND s.category=? ORDER BY e.seq""", (identity, repository, _CATEGORY)):
        body = json.loads(event["body"])
        if event["kind"] == "tower.mode":
            state.update(body)
        elif include_members and event["kind"] == "tower.enrolled":
            members.add(body["assignment"])
        state["through_seq"] = event["seq"]
    if not include_members:
        return state, members
    categories = ",".join("?" for _ in WORKTREE_CATEGORIES)
    members.update(row["id"] for row in db.execute(f"""SELECT s.id FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='worktree.reserved'
        WHERE s.workspace=? AND s.category IN ({categories}) AND json_extract(e.body,'$.tower_id')=?""",
        (repository, *WORKTREE_CATEGORIES, identity)))
    return state, members


class Tower:
    def __init__(self, worktrees: Worktrees) -> None:
        self.worktrees = worktrees
        self.workspace = worktrees.workspace
        self.journal = worktrees.journal
        identity = tower_identity(self.workspace)
        self.coordinator = JournalWriter(self.journal, self.workspace, "", _CATEGORY, identity)

    def _snapshot(self, *, include_owners=True):
        state = {"enabled": False, "base": None, "anchored_head": None, "through_seq": 0}
        owners = {}
        with suppress(FileNotFoundError, UninitializedJournal), self.journal.transaction() as db:
            db.execute("BEGIN")
            state, members = tower_configuration(db, self.workspace, self.coordinator.id, include_members=include_owners)
            owners = {member: worktree_owner(db, member) for member in members}
        return state, owners

    def _append(self, state, command, kind, body):
        return self.journal.append(
            stream=self.coordinator.id, workspace=self.workspace, parent="", category=_CATEGORY,
            expected_tail=state["through_seq"], command=command, kind=kind, body=body,
        )

    def _assignments(self, owners):
        rows = []
        for member, owner in sorted(owners.items()):
            try:
                row = self.worktrees.show(member)
            except (ValueError, OSError, sqlite3.Error) as exc:
                row = {"assignment": member, "state": "unavailable", "reason": str(exc)}
            rows.append({**row, "owner": {"batch": owner[0], "member": owner[1]} if owner else None})
        return rows

    def status(self):
        from wairu.sessions.tower_landing import landing_progress
        from wairu.sessions.tower_rebase import pending_rebases

        state, owners = self._snapshot()
        base = state["base"]
        head = self.worktrees._ref(base) if base else None
        assignments = self._assignments(owners)
        if assignments:
            progress = landing_progress(self)
            rebases = pending_rebases(self)
            for row in assignments:
                if row["assignment"] in progress:
                    row["landing"] = progress[row["assignment"]]
                if row["assignment"] in rebases:
                    row["rebase_pending"] = True
        return {**state, "head": head, "assignments": assignments}

    def set_mode(self, enabled: bool, branch: str | None = None):
        with self.coordinator.claim():
            state, _ = self._snapshot()
            if enabled:
                base, head = self.worktrees.target_branch(branch or state["base"])
                anchored = head if branch or not state["base"] else state["anchored_head"]
            else:
                base, anchored = state["base"], state["anchored_head"]
            body = {"enabled": enabled, "base": base, "anchored_head": anchored}
            if any(state[key] != value for key, value in body.items()):
                self._append(state, f"mode:{state['through_seq']}", "tower.mode", body)
            return self.status()

    def _active_base(self, state) -> str:
        if not state["enabled"]:
            raise ValueError("Enable Tower with /tower on before adding an assignment")
        return state["base"]

    def assign(self, path: Path, owned: list[str], *, require_verification=False, profile=None, reviewer=None):
        with self.coordinator.claim():
            state, _ = self._snapshot()
            return self.worktrees.create(path, self._active_base(state), owned, require_verification,
                                         profile, reviewer, tower_id=self.coordinator.id)

    def enroll(self, assignment: str):
        with self.coordinator.claim():
            state, members = self._snapshot()
            base = self._active_base(state)
            row = self.worktrees.show(assignment)
            if row["target"] != base:
                raise ValueError("The assignment targets a different branch. Select that local base first.")
            if assignment not in members:
                self._append(state, f"enroll:{assignment}", "tower.enrolled", {"assignment": assignment})
            return row

    def preview_teardown(self):
        from wairu.sessions.tower_plans import plan_retirement_blockers

        state, owners = self._snapshot()
        base = state["base"]
        if not base:
            raise ValueError("Choose a Tower base with /tower on first")
        head = self.worktrees._ref(base)
        rows = self._assignments(owners)
        assignments = {row["assignment"] for row in rows if row.get("target") == base and row["state"] != "retired"}
        blockers = plan_retirement_blockers(self, base, head, assignments)
        candidates, skipped = [], []
        for row in rows:
            if row["state"] == "unavailable":
                skipped.append({"assignment": row["assignment"], "reason": row["reason"]})
                continue
            assignment = row["assignment"]
            if assignment not in assignments:
                continue
            if reason := blockers.get(assignment):
                skipped.append({"assignment": assignment, "path": row["path"], "reason": reason})
                continue
            try:
                candidates.append(self.worktrees.retirement_candidate(assignment))
            except (ValueError, OSError, sqlite3.Error) as exc:
                skipped.append({"assignment": assignment, "path": row["path"], "reason": str(exc)})
        proposal = {
            "version": 1, "tower": self.coordinator.id, "base": base, "base_head": head,
            "at": state["through_seq"], "checkouts": candidates,
        }
        return {"proposal": proposal, "digest": contract_digest(proposal) if candidates else None, "skipped": skipped}

    def apply_teardown(self, digest: str, *, stop=None):
        from wairu.sessions.tower_plans import plan_retirement_blockers

        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Use the exact digest from /tower teardown")
        stream = uuid5(NAMESPACE_URL, f"{self.coordinator.id}:{digest}").hex
        with self.coordinator.claim():
            if stop is not None and stop.is_set():
                return {"base": None, "digest": digest, "outcomes": [], "remaining": None}
            proposal = None
            with suppress(FileNotFoundError, UninitializedJournal), self.journal.transaction() as db:
                record = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                    WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=? AND e.kind='tower.teardown'""",
                    (stream, self.workspace, _TEARDOWN, self.coordinator.id)).fetchone()
                if record:
                    proposal = json.loads(record["body"])
            if proposal is None:
                preview = self.preview_teardown()
                if stop is not None and stop.is_set():
                    return {"base": None, "digest": digest, "outcomes": [], "remaining": None}
                if preview["digest"] != digest:
                    raise ValueError("The teardown preview changed. Run /tower teardown to see the current checkouts.")
                proposal = preview["proposal"]
                self.journal.append(
                    stream=stream, workspace=self.workspace, parent=self.coordinator.id, category=_TEARDOWN,
                    expected_tail=0, command="apply", kind="tower.teardown", body=proposal,
                )
            if contract_digest(proposal) != digest:
                raise ValueError("The recorded teardown digest changed")
            base = proposal["base"]
            blockers = plan_retirement_blockers(
                self, base, self.worktrees._ref(base), {item["assignment"] for item in proposal["checkouts"]},
            )
            outcomes = []
            for entry in proposal["checkouts"]:
                if stop is not None and stop.is_set():
                    break
                assignment = entry["assignment"]
                try:
                    if assignment in blockers and self.worktrees.show(assignment)["state"] != "retired":
                        raise ValueError(blockers[assignment])
                    retired = self.worktrees.retire(assignment, entry["at"], entry["head"])
                except (ValueError, OSError, sqlite3.Error) as exc:
                    outcomes.append({**entry, "state": "retained", "reason": str(exc)})
                else:
                    outcomes.append({**entry, "state": "retired", "ref": retired["retirement"]["ref"]})
            return {"base": base, "digest": digest, "outcomes": outcomes,
                    "remaining": len(proposal["checkouts"]) - len(outcomes)}
