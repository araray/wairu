"""Roster projection through the AVUI graph with full-sized batches and missed updates."""

from copy import deepcopy

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend
from avui.widgets import AgentTaskState

from wairu.sessions.journal import SessionJournal
from wairu.tui.swarm_inspector import SwarmInspector


def test_full_batch_keeps_selected_worker_across_generation_change_and_history_rollover(tmp_path):
    inspector = SwarmInspector(
        SessionJournal(tmp_path), "workspace", "batch", backend=HeadlessBackend()
    )
    roster = {
        "description": "Review modules",
        "state": "open",
        "generation": 1,
        "member_control": 1,
        "through_seq": 2,
        "members": [
            {"id": f"batch/{n}", "ordinal": n, "item": f"module {n}", "state": "queued"}
            for n in range(1, 129)
        ],
    }
    roster["generation"] = 2
    roster["members"][0].update(
        state="failed", generation=2, history=[{"generation": 1, "state": "started"}]
    )
    roster["members"][0]["file_reads"] = {"confirmed": 2, "unconfirmed": 1}
    inspector.show(roster)
    detail = inspector.graph.model.node("batch/1").detail
    assert "2 confirmed · 1 unconfirmed" in detail
    assert "/council reads batch --member 1 --generation 2" in detail
    assert inspector.graph.tree_view.move_cursor(110)
    assert inspector.graph.selected_node.task_id == "batch/110"

    resumed = deepcopy(roster)
    resumed.update(generation=7, through_seq=40)
    resumed["members"][0].update(
        generation=7,
        state="completed",
        messages=[{"source": {"kind": "peer", "member": 5, "generation": 7}, "message_id": "peer:abc",
                   "sequence": 3, "state": "delivered", "attempts": [{"generation": 7, "state": "delivered"}]}],
        agent_id="origin/7", source_id="previous/3", source_generation=4, continued_as="successor/1",
        role={"id": "reviews/cursor", "name": "Cursor", "version": "1.2.0", "layer": "user",
              "sha256": "a" * 64, "system_sha256": "b" * 64},
        requested_route={"grant": "local/fast", "provider": "adapter"},
        result={"summary": "Verified 履歴", "last_service": {
            "provider": "adapter", "model": "fast", "reported_model": "fast-2026"
        }},
        history=[{"generation": n, "state": "failed"} for n in range(1, 7)],
    )
    resumed["members"][109].update(generation=7, state="started")
    inspector.show(resumed)
    assert inspector.graph.selected_node.task_id == "batch/110"
    assert inspector.eligible == {"batch/110": (110, 7)}
    model = inspector.graph.model
    assert model.node("batch/1").state == AgentTaskState.SUCCEEDED
    detail = model.node("batch/1").detail
    assert "Role reviews/cursor · Cursor 1.2.0 · user" in detail
    assert "Role SHA256 " + "a" * 64 in detail and "System SHA256 " + "b" * 64 in detail
    assert "Message 3 · from member 5" in detail
    for text in ("Verified 履歴", "Requested local/fast", "Last service adapter/fast", "Provider reported fast-2026"):
        assert text in detail
    assert all(line in detail for line in ("Agent origin/7", "Continues previous/3 · generation 4", "Continued in successor/1"))
    assert model.node("batch/1/generation/1") is None
    assert model.node("batch/1/generation/2") is not None
    assert len(model) == 134

    # The stop action accepts only a single visible target.
    assert inspector.graph.tree_view.toggle_selection()
    assert inspector.graph.tree_view.move_cursor(1)
    assert inspector.graph.tree_view.toggle_selection()
    assert not inspector.can_cancel(model.node("batch/110"), None)
