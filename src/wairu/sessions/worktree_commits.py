"""Publish exact settled worker files through a recoverable Git ref transaction."""

import json
import os
from contextlib import suppress
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.tower_commit_tree import build_tree, check_index_flags, index_matches
from wairu.sessions.tower_landing import _prepared_refs
from wairu.sessions.worktree_retirement import require_active_assignment, worktree_owner
from wairu.sessions.worktrees import _check_checkout_pointer, _checkout_content, _exact_oid, _git


def check_commit_source(db, assignment, source):
    batch, member, generation = (source[key] for key in ("batch", "member", "generation"))
    require_active_assignment(db, assignment)
    if worktree_owner(db, assignment) != (batch, member):
        raise ValueError("The worktree now belongs to another worker")
    event = db.execute("""SELECT e.seq,e.body FROM events e JOIN streams s ON s.id=e.stream
        WHERE e.stream=? AND s.workspace=? AND s.category='swarm' AND e.kind='member.result' AND e.command=?""",
        (batch, source["workspace"], f"{generation}:result-{member}")).fetchone()
    receipt = json.loads(event["body"]) if event else {}
    if ((receipt.get("generation"), receipt.get("ordinal")) != (generation, member)
            or receipt.get("result", {}).get("worktree_checkpoint") != source["checkpoint"]
            or ("receipt" in source and event["seq"] != source["receipt"])):
        raise ValueError("The writer's settled checkout receipt changed")
    if "receipt" in source and db.execute("""SELECT 1
        FROM events e JOIN json_each(e.body, '$.ordinals') AS selected
        WHERE e.stream=? AND e.kind='batch.resumed' AND e.seq>? AND selected.value=? LIMIT 1""",
        (batch, event["seq"], member)).fetchone():
        raise ValueError("The worker advanced to another generation after this result")


class WorkerCommit:
    def __init__(self, worktrees, stream, scope):
        self.worktrees, self.stream = worktrees, stream
        self.category = f"{scope}-commit"
        self.admitted = f"{scope}.commit_admitted"
        self.settled = f"{scope}.commit_settled"

    def saved(self, batch, member, *, reconcile=False):
        """Return an admission and whether its Git transaction reached publication."""
        journal, workspace = self.worktrees.journal, self.worktrees.workspace
        events = []
        with suppress(FileNotFoundError, UninitializedJournal), journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                          (self.stream, workspace, self.category)).fetchone():
                events = list(journal.replay_in(db, workspace, self.category, self.stream))
        if not events:
            return None, False
        operation = events[0]["body"]
        source = operation["source"]
        if (source["batch"], source["member"]) != (batch, member):
            raise ValueError("The saved commit belongs to another worker")
        proof = self.worktrees._ref(operation["ref"])
        if proof is not None:
            if proof != operation["head"]:
                raise ValueError("The worker commit proof ref changed")
            if reconcile and events[-1]["kind"] != self.settled:
                with journal.transaction(write=True) as db:
                    self._record(db, operation)
            return operation, True
        if events[-1]["kind"] == self.settled:
            raise ValueError("The settled worker commit proof ref is missing")
        return operation, False

    def _require_parent(self, binding, parent):
        if self.worktrees._live_tree(binding, status=False)[:2] != ("ready", parent):
            raise ValueError("The assignment branch differs from the settled worker's parent commit")
        _check_checkout_pointer(Path(binding["path"]))

    def candidate(self, binding, source, *, preview=False):
        checkout = Path(binding["path"])
        checkpoint = source["checkpoint"]
        parent = checkpoint["head"]
        self._require_parent(binding, parent)
        check_index_flags(checkout)
        if not index_matches(checkout, parent):
            raise ValueError("The assignment index contains staged changes")
        return build_tree(checkout, parent, binding["owned_paths"], checkpoint["content_sha256"], preview=preview)

    def _pin_pending(self, checkout, ref, head):
        retained = self.worktrees._ref(ref)
        if retained is None:
            _git(checkout, "-c", f"core.hooksPath={os.devnull}", "update-ref", "--no-deref",
                 ref, head, "0" * len(head))
        elif retained != head:
            raise ValueError("The pending worker commit ref changed")

    @staticmethod
    def _matches_candidate(checkout, head, parent, tree):
        values = _git(checkout, "rev-list", "--parents", "-n", "1", head, "--").stdout.decode("ascii").split()
        return values == [head, parent] and _exact_oid(
            _git(checkout, "rev-parse", "--verify", f"{head}^{{tree}}").stdout
        ) == tree

    def prepare(self, binding, source, message, *, stop=None, preview=None):
        tree, paths = self.candidate(binding, source)
        if preview is not None and paths != preview["paths"]:
            raise ValueError("The files changed after the commit preview")
        if stop is not None and stop.is_set():
            raise ValueError("Worker commit cancelled before publication")
        assignment, checkout = binding["assignment"], Path(binding["path"])
        parent = source["checkpoint"]["head"]
        ref = f"refs/wairu/worktrees/{assignment}/commits/{self.stream}"
        pending = f"{ref}-pending"
        message_bytes = (message + "\n").encode()
        head = self.worktrees._ref(pending)
        if head is None:
            head = _exact_oid(_git(checkout, "-c", "commit.gpgSign=false", "commit-tree", tree, "-p", parent,
                                   "-F", "-", input_data=message_bytes).stdout)
        elif (not self._matches_candidate(checkout, head, parent, tree)
              or _git(checkout, "cat-file", "commit", head).stdout.partition(b"\n\n")[2] != message_bytes):
            raise ValueError("The pending worker commit differs from the reviewed candidate")
        # Retain the object before any durable receipt can refer to it.
        self._pin_pending(checkout, pending, head)
        operation = {
            "assignment": assignment, "source": source, "checkout": str(checkout), "branch": binding["branch"],
            "before": parent, "tree": tree, "head": head, "paths": paths, "ref": ref,
            **({"preview": preview} if preview is not None else {}),
        }
        self.worktrees.journal.append(
            stream=self.stream, workspace=self.worktrees.workspace, parent=assignment, category=self.category,
            expected_tail=0, command="admit", kind=self.admitted, body=operation,
            before_insert=lambda db: check_commit_source(db, assignment, source),
        )
        return operation

    def _record(self, db, operation):
        self.worktrees.journal.append_in_transaction(
            db, stream=self.stream, workspace=self.worktrees.workspace, parent=operation["assignment"],
            category=self.category, expected_tail=1, command="settle", kind=self.settled, body=operation,
        )

    def publish(self, binding, source, operation, *, stop=None):
        if (operation["source"], operation["assignment"], operation["checkout"], operation["branch"]) != (
            source, binding["assignment"], binding["path"], binding["branch"],
        ):
            raise ValueError("The prepared commit differs from the current worker result")
        checkout = Path(binding["path"])
        parent, head, marker = (operation[key] for key in ("before", "head", "ref"))
        self._require_parent(binding, parent)
        if _checkout_content(checkout) != source["checkpoint"]["content_sha256"]:
            raise ValueError("The checkout differs from the settled worker's files")
        if not self._matches_candidate(checkout, head, parent, operation["tree"]):
            raise ValueError("The candidate Git object differs from the admitted worker commit")
        pending = f"{marker}-pending"
        # An admission from an older client may not have retained its candidate yet.
        self._pin_pending(checkout, pending, head)

        with self.worktrees.journal.transaction(write=True) as db:
            check_commit_source(db, binding["assignment"], source)
            with _prepared_refs(checkout, binding["branch"], parent, head, (), marker, delete=((pending, head),),
                                reason="commit settled worker files"):
                if stop is not None and stop.is_set():
                    raise ValueError("Worker commit paused. Repeat the command to publish the prepared commit.")
                check_index_flags(checkout)
                if index_matches(checkout, parent):
                    _git(checkout, "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
                         "read-tree", "-i", "-m", parent, head, independent=True)
                if not index_matches(checkout, head):
                    raise ValueError("The index differs from both the parent and the candidate commit")
                if self.worktrees._live_tree(binding, status=False)[:2] != ("ready", parent):
                    raise ValueError("The registered assignment changed before committing the worker files")
                if _checkout_content(checkout) != source["checkpoint"]["content_sha256"]:
                    raise ValueError("The checkout changed before publishing the worker commit")
            if self.worktrees._ref(marker) != head:
                raise ValueError("Git did not retain the worker commit proof")
            self._record(db, operation)
