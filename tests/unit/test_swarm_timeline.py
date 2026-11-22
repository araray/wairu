"""Scope and disclosure regressions for the swarm receipt timeline."""

import json

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_streams import RecordedWorker
from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_swarm_timeline


def test_worker_receipts_require_workspace_parent_and_deterministic_identity(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    batch = "b" * 32
    scope = {"workspace": "/local", "parent": "private-session"}
    worker = RecordedWorker(journal, scope["workspace"], scope["parent"], batch, 1, 1, 1, None, None)
    journal.append(**scope, stream=batch, category="swarm", expected_tail=0, command="open", kind="batch.opened",
                   body={"version": 1, "items": ["private assignment"]})
    journal.append(**scope, stream=batch, category="swarm", expected_tail=1, command="start", kind="member.started",
                   body={"ordinal": 1, "stream_origin": 1})
    opening = {
        "worker": {"batch": batch, "member": 1, "origin": 1, "iteration": 0, "route": None},
        "llmcore_session_id": worker.session,
        "prompt": "private worker input",
    }
    journal.append(workspace="/foreign", parent=scope["parent"], stream=worker.turn(0).id, category="swarm-turn",
                   expected_tail=0, command="open", kind="turn.opened", body=opening)
    journal.append(workspace=scope["workspace"], parent="other-parent", stream="o" * 32, category="swarm-turn",
                   expected_tail=0, command="open", kind="turn.opened", body=opening)

    with pytest.raises(ValueError, match="Unknown swarm in this workspace"):
        inspect_swarm_timeline(journal, "/foreign", batch)
    with pytest.raises(ValueError, match="Unknown member"):
        inspect_swarm_timeline(journal, "/local", batch, 2)
    report = inspect_swarm_timeline(journal, "/local", batch, 1)
    assert report["worker_events"] == []
    assert "No recorded worker turn receipts" in format_swarm_timeline(report)
    assert "private" not in json.dumps(report)

    journal.append(**scope, stream="f" * 32, category="swarm-turn", expected_tail=0,
                   command="open", kind="turn.opened", body=opening)
    with pytest.raises(ValueError, match="differs from its recorded identity"):
        inspect_swarm_timeline(journal, "/local", batch, 1)
