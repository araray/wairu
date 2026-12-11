"""Search settled worker output without losing its report or generation coordinates."""

import json

from typer.testing import CliRunner

from wairu.cli.commands.swarm import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_finding_search import FINDING_PAGE_SIZE, search_swarm_findings
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_view import read_worker_result_page, swarm_batch_report
from wairu.subagents import SubagentResult


async def test_find_saved_worker_preserves_scope_page_and_receipt_after_retry(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.cli.commands.swarm.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.sessions.swarm_view.default_journal", lambda: journal)

    async def open_batch(directory, items):
        batch = SwarmReceipts(journal, directory, "owner")
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": "owner", "description": "Search fixture", "items": items,
        })
        return batch

    batch = await open_batch(workspace, ["Review"] * (FINDING_PAGE_SIZE + 2))
    await batch.member_event(1, SubagentResult(ok=True, summary=("Read.\x1b\r\n" * 320) + "Ação concluída."))
    for member in range(2, FINDING_PAGE_SIZE + 2):
        await batch.member_event(member, SubagentResult(ok=True, summary="Ação concluída."))
    await batch.member_event(FINDING_PAGE_SIZE + 2, SubagentResult(ok=False, summary="Ação concluída."))
    foreign = await open_batch(str(tmp_path / "other"), ["Review"])
    await foreign.member_event(1, SubagentResult(ok=True, summary="Ação concluída em outro repositório."))

    first = search_swarm_findings(journal, workspace, "AÇÃO CONCLUÍDA")
    assert len(first.hits) == FINDING_PAGE_SIZE and first.hits[0].ref.ordinal == FINDING_PAGE_SIZE + 1
    assert first.next_before is not None
    await batch.record("close", "batch.closed", {"state": "partial"})
    batch.generation = 2
    await batch.record("resume", "batch.resumed", {"ordinals": [1]})
    journal.append(stream=batch.id, workspace=workspace, parent=batch.parent, category="swarm",
                   expected_tail=batch.tail, command="legacy-result", kind="member.result", body={
                       "ordinal": 1, "result": {"ok": True, "summary": "Ação concluída na segunda revisão."},
                   })

    older = search_swarm_findings(journal, workspace, first.query, before=first.next_before)
    [hit] = older.hits
    assert older.next_before is None and hit.ref.generation == 1 and hit.page == 2
    report = read_worker_result_page(journal, workspace, hit.ref, hit.page)
    assert "Ação concluída." in report.text and "\x1b" not in report.text
    shown = swarm_batch_report("find", f"ação concluída --batch {batch.id} --before {first.next_before}")
    assert hit.ref.command(2, "/swarm") in shown

    shell = CliRunner().invoke(app, ["find", "ação concluída", "--batch", batch.id, "--json"])
    assert shell.exit_code == 0, shell.output
    payload = json.loads(shell.output)
    assert payload["hits"][0]["generation"] == 2
    assert payload["hits"][0]["batch_id"] == batch.id
    assert "outro repositório" not in shell.output
