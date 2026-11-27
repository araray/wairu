"""Swarm synthesis keeps evidence tied to exact worker generations."""

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.swarm import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_brief import read_swarm_brief, swarm_brief_command
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_view import WorkerResultRef
from wairu.subagents import SubagentResult


async def test_swarm_brief_includes_failed_and_pending_workers_without_reusing_old_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.swarm_brief.default_journal", lambda: journal)
    batch = SwarmReceipts(journal, workspace, "reviewer")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Cross-file review",
        "items": ["Parser", "Storage", "Recovery"],
    })
    await batch.member_event(1, SubagentResult(ok=True, summary="Check the old parsing rule."))
    await batch.member_event(2, SubagentResult(ok=True, summary="Storage keeps the row.", last_service={
        "provider": "deepseek", "configured_instance": "alternate", "model": "alternate-model",
    }))
    await batch.member_event(3, SubagentResult(ok=False, summary="Recovery is unverified.", error="Timed out."))
    await batch.record("close", "batch.closed", {"state": "partial"})
    batch.generation = 2
    await batch.record("resume", "batch.resumed", {"ordinals": [1]})
    await batch.member_event(1, None)

    brief = read_swarm_brief(journal, workspace, batch.id)
    assert "through event #7" in brief
    assert "Member 1 · generation 2 · started · no saved report" in brief
    assert "old parsing rule" not in brief
    assert "Member 2 · generation 1 · completed · receipt #3" in brief
    assert "served by alternate:alternate-model" in brief
    assert "> Storage keeps the row." in brief
    assert "Member 3 · generation 1 · failed · receipt #4" in brief
    assert "> Recovery is unverified." in brief and "> Timed out." in brief

    result = CliRunner().invoke(app, ["brief", batch.id, "--member", "1@1", "--focus", "What can ship?"])
    assert result.exit_code == 0, result.output
    assert result.output == swarm_brief_command(f'{batch.id} --member 1@1 --focus "What can ship?"') + "\n"
    assert "Focus · What can ship?" in result.output
    assert "Member 1 · generation 1 · completed · receipt #2" in result.output
    assert "> Check the old parsing rule." in result.output
    assert "Storage" not in result.output
    assert len(journal.events(workspace, "swarm", batch.id)) == 7

    reviewed = read_swarm_brief(journal, workspace, batch.id, refs=(WorkerResultRef(batch.id, 1, 1, 2),))
    assert "> Check the old parsing rule." in reviewed and "Storage" not in reviewed
    with pytest.raises(ValueError, match="selected report has changed"):
        read_swarm_brief(journal, workspace, batch.id, refs=(WorkerResultRef(batch.id, 1, 1, 3),))
    with pytest.raises(ValueError, match="Choose saved reports"):
        read_swarm_brief(journal, workspace, batch.id, refs=())

    with pytest.raises(ValueError, match="Choose each member generation once"):
        read_swarm_brief(journal, workspace, batch.id, ["2", "2@1"])
    with pytest.raises(ValueError, match="no saved reports"):
        read_swarm_brief(journal, workspace, batch.id, ["1"])


async def test_large_swarm_brief_gives_every_worker_an_excerpt(tmp_path):
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    batch = SwarmReceipts(journal, workspace, "reviewer")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Full roster", "items": ["A" * 200] * 128,
    })
    for number in range(1, 129):
        await batch.member_event(number, SubagentResult(ok=True, summary=f"Finding {number}\n" + "é" * 2000))

    brief = read_swarm_brief(journal, workspace, batch.id)
    assert len(brief.encode()) < 48 * 1024
    assert all(f"Member {number} · generation 1 · completed · receipt #{number + 1}" in brief
               and f"> Finding {number}\n" in brief for number in range(1, 129))
    assert "page 1/2" in brief and "�" not in brief
