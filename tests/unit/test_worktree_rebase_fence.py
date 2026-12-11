"""Fence the replaying assignment while admitting work for its siblings."""

import sqlite3

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_worktrees import reserve_worktrees
from wairu.sessions.worktree_retirement import install_rebase_fence, require_idle


def test_pending_rebase_fences_selected_assignments_without_fencing_the_batch(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)

    def append(stream, category, kind, body, *, parent="", at=0, command=None, before_insert=None):
        return journal.append(stream=stream, workspace=workspace, parent=parent, category=category,
                              expected_tail=at, command=command or kind, kind=kind, body=body,
                              before_insert=before_insert)

    bindings = [{"assignment": assignment} for assignment in ("left", "right")]
    for binding in bindings:
        append(binding["assignment"], "worktree", "worktree.reserved", binding)
    append("batch", "swarm", "batch.opened", {"member_worktrees": bindings, "generation": 1},
           before_insert=lambda db: reserve_worktrees(db, "batch", bindings, []))
    append("batch", "swarm", "member.result", {"ordinal": 1, "generation": 1, "result": {"ok": True}},
           at=1, command="1:result-1")
    append("rebase", "tower-rebase", "tower.rebase_admitted", {}, parent="left", before_insert=install_rebase_fence)

    def resume(member, generation, at):
        return append("batch", "swarm", "batch.resumed", {"generation": generation, "ordinals": [member]},
                      at=at, command=f"{generation}:resume")

    with pytest.raises(sqlite3.IntegrityError, match="pending Tower rebase"):
        resume(1, 2, 2)
    with pytest.raises(sqlite3.IntegrityError, match="pending Tower rebase"):
        append("transfer", "swarm", "batch.opened", {"member_worktrees": bindings[:1], "generation": 1})
    with pytest.raises(sqlite3.IntegrityError, match="pending Tower rebase"):
        append("review-left", "worktree-handoff", "handoff.opened", {}, parent="left")
    append("review-right", "worktree-handoff", "handoff.opened", {}, parent="right")
    assert resume(2, 2, 2) == 3
    with journal.transaction() as db:
        assert require_idle(db, workspace, "left", ("batch", 1), operation="rebase") == 1
        with pytest.raises(ValueError, match="no settled swarm result"):
            require_idle(db, workspace, "right", ("batch", 2), operation="rebase")

    append("rebase", "tower-rebase", "tower.rebase_aborted", {}, parent="left", at=1)
    append("review-left", "worktree-handoff", "handoff.opened", {}, parent="left")
