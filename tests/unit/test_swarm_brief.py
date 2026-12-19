"""Swarm synthesis keeps evidence tied to exact worker generations."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.swarm import app
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_brief import read_swarm_brief, swarm_brief_command
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_reads import (
    READ_PAGE_SIZE,
    confirm_reads,
    inspect_read_evidence,
    page_swarm_read_quotes,
    prepare_reads,
    read_receipts,
    worker_read_quote,
)
from wairu.sessions.swarm_view import WorkerResultRef
from wairu.subagents import SubagentResult


def save_read(root, batch, member, name, text, *, delivered=True):
    path = root / name
    path.write_text(text + "\n")
    inbox = SimpleNamespace(journal=batch.journal, workspace=batch.workspace, batch=batch.id, parent=batch.parent,
                            member=member, generation=batch.generation)
    page = {"path": str(path), "offset": 1, "lines": [f"1|{text}"], "revision": byte_revision(path.read_bytes())}
    result = {"tool_name": "read_file_lines", "success": True, "call_id": name, "result": page}
    message = SimpleNamespace(id=name, content=json.dumps(page))
    proof = prepare_reads(inbox, "session", "request", [result], [message])
    [receipt] = proof[name]
    if delivered:
        observed = SimpleNamespace(message_id=name, request_id="request", call_id=name,
                                   content_sha256=receipt["feedback_sha256"])
        confirm_reads(inbox, proof, [observed], "response", {"provider": "test", "model": "reviewer"})
    return receipt["id"]


def test_archived_private_worker_read_remains_inspectable_without_a_quote(tmp_path, monkeypatch):
    from wairu.sessions import council_sources

    monkeypatch.chdir(tmp_path)
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(council_sources, "default_journal", lambda: journal)
    batch = SwarmReceipts(journal, workspace, "reviewer")
    scope = {"stream": batch.id, "workspace": workspace, "parent": batch.parent, "category": "swarm"}
    journal.append(**scope, expected_tail=0, command="open", kind="batch.opened",
                   body={"member_memory": {"1": []}, "generation": 1, "steering": 1})
    for member in (1, 2):
        journal.append(**scope, expected_tail=member, command=f"1:start-{member}", kind="member.started", body={})
    private = save_read(tmp_path, batch, 1, "private.md", "Private worker source")
    public = save_read(tmp_path, batch, 2, "public.md", "Public worker source")

    report = inspect_read_evidence(journal, workspace, batch.id, private)
    assert report["status"] == "verified" and report["results_audience"] == "owner"
    assert report["lines"] == ["1|Private worker source"]
    with pytest.raises(ValueError, match="Owner-only worker reads"):
        worker_read_quote(report)
    with pytest.raises(ValueError, match="Owner-only worker reads"):
        council_sources._checked_read(batch.id, private)
    [receipt] = read_receipts(journal, workspace, batch.id, identifier=private)
    assert receipt["id"] == private
    assert council_sources._checked_read(batch.id, public)["id"] == public
    assert "> 1|Public worker source" in worker_read_quote(inspect_read_evidence(journal, workspace, batch.id, public))


async def test_confirmed_source_cursor_continues_across_page_limit_and_large_unicode_read(tmp_path):
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    batch = SwarmReceipts(journal, workspace, "reviewer")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Deployment review",
        "items": ["Release check", "Sibling"], "steering": 1,
    })
    await batch.member_event(1, None)
    await batch.member_event(2, None)
    sibling = save_read(tmp_path, batch, 2, "sibling.md", "Sibling evidence")
    expected = [save_read(tmp_path, batch, 1, f"case-{n}.md", f"Release criterion {n}")
                for n in range(READ_PAGE_SIZE + 2)]
    body = "🧪" * 4700 + " Final archived criterion."
    oversized = save_read(tmp_path, batch, 1, "wide.md", body)
    pending = save_read(tmp_path, batch, 1, "pending.md", "Unknown delivery", delivered=False)
    await batch.member_event(1, SubagentResult(ok=True, summary="Report with confirmed source reads."))
    await batch.member_event(2, SubagentResult(ok=True, summary="Sibling report."))
    await batch.record("close", "batch.closed", {"state": "completed"})
    ref = WorkerResultRef(batch.id, 1, 1, 4)
    (tmp_path / "wide.md").write_text("New working copy\n")

    first = page_swarm_read_quotes(journal, workspace, ref, "start", 16_384)
    assert len(first["quotes"]) == READ_PAGE_SIZE
    second = page_swarm_read_quotes(journal, workspace, ref, first["next_cursor"], 16_384)
    quotes = first["quotes"] + second["quotes"]
    assert len(quotes) == len(expected)
    assert all(identifier in quote for identifier, quote in zip(expected, quotes, strict=True))
    assert all(sibling not in quote and pending not in quote for quote in quotes)

    cursor = second["next_cursor"]
    with pytest.raises(ValueError, match="for this worker result"):
        page_swarm_read_quotes(journal, workspace, WorkerResultRef(batch.id, 1, 1, 5), cursor, 4096)
    tiny = page_swarm_read_quotes(journal, workspace, ref, cursor, 10)
    assert tiny["next_cursor"] == cursor and not tiny["quotes"] and tiny["minimum_read_bytes"] > 10

    fragments = []
    while cursor is not None:
        page = page_swarm_read_quotes(journal, workspace, ref, cursor, 4096)
        [quote] = page["quotes"]
        assert len(quote.encode("utf-8")) + 2 <= 4096
        assert oversized in quote and "New working copy" not in quote
        text = quote.split("\n\n", 1)[1]
        fragments.append(text if not fragments else text.removeprefix("> "))
        assert page["next_cursor"] != cursor
        cursor = page["next_cursor"]
    assert "".join(fragments) == f"> 1|{body}"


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


async def test_swarm_brief_attaches_only_confirmed_reads_from_the_selected_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.swarm_brief.default_journal", lambda: journal)
    batch = SwarmReceipts(journal, workspace, "reviewer")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Deployment review",
        "items": ["Release check", "Sibling"], "steering": 1,
    })

    await batch.member_event(1, None)
    await batch.member_event(2, None)
    save_read(tmp_path, batch, 1, "old.md", "Old evidence")
    save_read(tmp_path, batch, 2, "sibling.md", "Sibling evidence")
    await batch.member_event(1, SubagentResult(ok=False, summary="Original report."))
    await batch.member_event(2, SubagentResult(ok=True, summary="Sibling report."))
    await batch.record("close", "batch.closed", {"state": "partial"})

    batch.generation = 2
    await batch.record("resume", "batch.resumed", {"ordinals": [1], "steering": 1})
    await batch.member_event(1, None)
    save_read(tmp_path, batch, 1, "staged.md", "Undelivered evidence", delivered=False)
    save_read(tmp_path, batch, 1, "recovered.md", "Revised gate: déjà vu")
    await batch.member_event(1, SubagentResult(ok=True, summary="Recovered report."))
    await batch.record("close", "batch.closed", {"state": "completed"})
    (tmp_path / "recovered.md").write_text("Changed working copy\n")

    without_sources = read_swarm_brief(journal, workspace, batch.id, ["1@2"])
    assert "Revised gate" not in without_sources
    arguments = f'{batch.id} --member 1@2 --read-bytes 4096 --focus "Review the gate"'
    brief = swarm_brief_command(arguments)
    assert "> Recovered report." in brief and "> 1|Revised gate: déjà vu" in brief
    assert all(text not in brief for text in ("Old evidence", "Sibling evidence", "Undelivered evidence", "Changed working copy"))
    assert "Read ID " in brief and "File revision sha256:" in brief
    old_brief = read_swarm_brief(journal, workspace, batch.id, ["1@1"], read_bytes=4096)
    assert "> 1|Old evidence" in old_brief and "Revised gate" not in old_brief
    too_small = read_swarm_brief(journal, workspace, batch.id, ["1@2"], read_bytes=10)
    assert "exceed the selected byte budget" in too_small and "Revised gate" not in too_small
    result = CliRunner().invoke(app, ["brief", batch.id, "--member", "1@2", "--read-bytes", "4096", "--focus", "Review the gate"])
    assert result.exit_code == 0 and result.output == brief + "\n"
    with pytest.raises(ValueError, match="0 to 16384"):
        swarm_brief_command(f"{batch.id} --read-bytes 16385")
