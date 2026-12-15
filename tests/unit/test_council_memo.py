"""Portable council decisions keep the sealed vote history and its privacy boundary."""

import asyncio
import json
from pathlib import Path

import pytest

from wairu.sessions.council_memo import format_council_discussion, format_council_memo, read_council_ballots, read_council_memo
from wairu.sessions.council_round_diff import read_council_round_diff
from wairu.sessions.journal import JournalWriter, SessionJournal, contract_digest


def decision(question, revision, *, carry=None):
    choice = "defer-private"
    first = {
        "seat": "reviewer-private", "status": "voted", "resolved": "provider-private:model-private",
        "response": "raw-private-response",
        "ballot": {
            "choice": choice,
            "rationale": "Watch <img src=remote> and [open](https://invalid.example)",
            "strongest_objection": "private objection",
            "verification": "private verifier",
        },
        "source_citations": [
            {"field": "strongest_objection", "entry_id": "private-path", "start": 9, "end": 18,
             "quote_sha256": "a" * 64},
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3},
    }
    if carry:
        first["carried_from"] = {"round": carry}
    return {
        "question": question, "brief_revision": revision, "options": ["ship-private", choice],
        "recommendation": "ship-private", "status": "advisory",
        "votes": {"ship-private": 2, choice: 1}, "seats": [
            first,
            {"seat": "author-private", "status": "voted",
             "ballot": {**first["ballot"], "choice": "ship-private"}},
            {"seat": "maintainer-private", "status": "voted",
             "ballot": {**first["ballot"], "choice": "ship-private"}},
        ],
    }


async def test_sealed_council_history_pages_by_completion_within_its_scope(tmp_path):
    from wairu.sessions.council_history import (
        COUNCIL_DECISION_PAGE_SIZE,
        read_council_decision_page,
        read_council_history,
    )

    journal, workspace = SessionJournal(tmp_path), "/fixture"
    older = []
    for number in range(COUNCIL_DECISION_PAGE_SIZE + 1):
        writer = JournalWriter(journal, workspace, "owner", "council")
        await writer.record("open", "council.opened", {"question": f"Question {number}", "conversation_id": "owner"})
        older.append(writer)
    foreign = JournalWriter(journal, workspace, "other", "council")
    await foreign.record("open", "council.opened", {"question": "Another conversation", "conversation_id": "other"})
    pending = JournalWriter(journal, workspace, "owner", "council")
    await pending.record("open", "council.opened", {"question": "Open vote", "conversation_id": "owner"})
    for writer in (*reversed(older), foreign):
        await writer.record("close", "council.closed", {"status": "unresolved"})

    first = read_council_decision_page(journal, workspace, parent="owner")
    assert [row["id"] for row in first["decisions"]] == [writer.id for writer in older[:-1]]
    last = read_council_decision_page(journal, workspace, parent="owner", before=first["next_before"])
    assert [row["id"] for row in last["decisions"]] == [older[-1].id]
    assert last["next_before"] is None
    assert read_council_decision_page(journal, workspace, parent=None)["decisions"][0]["id"] == foreign.id
    assert "cursor" not in read_council_history(journal, workspace, parent="owner")[0]


async def test_private_and_shareable_memos_use_the_same_closed_roster(tmp_path):
    from wairu.cli.commands.council import council_ballots_command, council_discussion_command, council_memo_command
    from wairu.repl.artifact_commands import parse_artifact_command
    from wairu.sessions.produced_artifacts import produced_catalog_page

    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    earlier = decision("Original private question", 1)
    revised = decision("Revised private question", 2, carry=1)
    earlier["seats"][0]["usage"]["reasoning_tokens"] = 0
    earlier["seats"][1]["usage"] = {"prompt_tokens": 9, "completion_tokens": 3, "reasoning_tokens": 2}
    earlier["seats"][2]["usage"] = {"prompt_tokens": 9, "completion_tokens": 3, "reasoning_tokens": 4}
    await writer.record("open", "council.opened", {"voter_system": "private instructions"})
    await writer.record("seal1", "round.sealed", {"round": 1, "decision": earlier})
    await writer.record("seal2", "round.sealed", {"round": 2, "decision": revised})
    closed = {**revised, "council_id": writer.id, "rounds": [earlier, revised]}
    await writer.record("memo", "council.closed", closed)

    private = read_council_memo(journal, workspace, writer.id)
    assert private["rounds"][0]["recommendation_sensitivity"] == {"status": "unavailable"}
    assert private["source"] == {"id": writer.id, "memo_seq": 4, "memo_sha256": contract_digest(closed)}
    assert private["known_usage"] == {"input_tokens": 27, "output_tokens": 9, "usage_samples": 3}
    assert [entry["seal_seq"] for entry in private["rounds"]] == [2, 3]
    assert private["rounds"][0]["seats"][0]["citations"][0]["entry_id"] == "private-path"
    assert [vote["usage"] for vote in private["rounds"][0]["seats"]] == [
        {"prompt_tokens": 9, "completion_tokens": 3, "reasoning_tokens": 0},
        {"prompt_tokens": 9, "completion_tokens": 3, "reasoning_tokens": 2},
        {"prompt_tokens": 9, "completion_tokens": 3},
    ]
    latest = json.loads(await council_ballots_command(f"{writer.id} reviewer-private --json", journal, workspace))
    assert latest["round"] == 2 and latest["seal_seq"] == 3 and latest["votes"] == [2, 1]
    assert latest["seats"] == [private["rounds"][1]["seats"][0]]
    assert "reasoning_tokens" not in latest["seats"][0]["usage"]
    text = await council_ballots_command(f"{writer.id} 1 --round 1", journal, workspace)
    assert "seal #2" in text and "private objection" in text and "Claim 1 → passage 1" in text
    assert "3 out · including 0 reasoning" in text
    assert "maintainer-private" not in text and "raw-private-response" not in text
    with pytest.raises(ValueError, match="Choose a named or numbered seat"):
        await council_ballots_command(f"{writer.id} absent", journal, workspace)
    markdown = format_council_memo(private)
    assert "Original private question" in markdown and "Revised private question" in markdown
    assert "private objection" in markdown and "private verifier" in markdown
    assert "<img" not in markdown and "[open](" not in markdown
    assert "&lt;img" in markdown and "raw-private-response" not in json.dumps(private)
    assert read_council_memo(journal, workspace, "latest", conversation="owner") == private
    with pytest.raises(ValueError, match="belongs to this conversation"):
        read_council_memo(journal, workspace, "latest", conversation="someone-else")
    draft = format_council_discussion(private, "Inspect the recorded case.")
    assert draft.startswith("Inspect the recorded case.\n\n> Saved council ")
    assert "> Dissent · reviewer-private · defer-private" in draft
    assert "> Last sealed round 2 · brief 2 · receipt #3" in draft
    assert "raw-private-response" not in draft and "private-path" not in draft
    assert "<img" not in draft and "[open](" not in draft
    assert await council_discussion_command('--focus "Inspect the recorded case."', journal, workspace, "owner") == draft
    with pytest.raises(ValueError, match="chat prompt"):
        format_council_discussion(private, "/quit")

    portable = read_council_memo(journal, workspace, writer.id, shareable=True)
    assert portable["recommendation"] == 1 and portable["profile"] == "shareable"
    assert [entry["votes"] for entry in portable["rounds"]] == [[2, 1], [2, 1]]
    first, carried = [entry["seats"][0] for entry in portable["rounds"]]
    assert first == {"seat": 1, "status": "voted", "choice": 2, "dissent": True,
                     "citations": [{"claim": 1, "field": "strongest_objection", "passage": 1}]}
    assert carried == {**first, "carried_from_round": 1}
    encoded = json.dumps(portable) + format_council_memo(portable)
    assert "private" not in encoded and writer.id not in encoded and "a" * 64 not in encoded
    assert portable["sha256"] == contract_digest({k: v for k, v in portable.items() if k != "sha256"})
    assert await council_memo_command(writer.id, journal, workspace) == markdown
    assert not produced_catalog_page(journal, workspace)["catalogs"]
    notice = await council_memo_command(f"{writer.id} --shareable --retain-artifacts", journal, workspace)
    kind, _, catalog, _, _ = parse_artifact_command(notice.split("/artifacts ", 1)[1])
    [retained] = produced_catalog_page(journal, workspace, kind=kind)["catalogs"]
    assert retained["catalog_id"] == catalog and retained["count"] == 2
    assert portable["sha256"][:8] in retained["label"] and writer.id not in retained["label"]
    assert (await asyncio.to_thread(journal.events, workspace, "council", writer.id))[-1]["seq"] == 4


async def test_export_requires_a_matching_closed_memo(tmp_path):
    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    original = decision("Sealed question", 1)
    await writer.record("open", "council.opened", {})
    with pytest.raises(ValueError, match="no sealed rounds"):
        read_council_ballots(journal, workspace, writer.id)
    await writer.record("seal", "round.sealed", {"round": 1, "decision": original})
    open_round = read_council_ballots(journal, workspace, writer.id, seat="reviewer-private")
    assert open_round["source"] == {"id": writer.id, "through_seq": 2}
    assert open_round["seal_seq"] == 2 and "receipt" not in open_round["seats"][0]
    with pytest.raises(ValueError, match="requires a closed council"):
        read_council_memo(journal, workspace, writer.id)
    changed = decision("Substituted question", 1)
    await writer.record("memo", "council.closed", {**changed, "council_id": writer.id, "rounds": [changed]})
    with pytest.raises(ValueError, match="differs from its sealed rounds"):
        read_council_memo(journal, workspace, writer.id)
    with pytest.raises(ValueError, match="differs from its sealed rounds"):
        read_council_ballots(journal, workspace, writer.id)
    with pytest.raises(ValueError, match="in this workspace"):
        read_council_memo(journal, "/other-workspace", writer.id)


async def test_compare_sealed_rounds_with_redirect_and_frozen_evidence_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from wairu.cli.commands.council import app, council_command
    from wairu.sessions.council_sources import _packet

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.cli.commands.council.default_journal", lambda: journal)
    writer = JournalWriter(journal, workspace, "owner", "council")
    reviewer = "reviewer-private"

    def packet(label, *passages):
        order = [entry for entry, _ in passages]
        return _packet(label, order, {entry: {"content_sha256": digest, "source": "private-repository-path"}
                                     for entry, digest in passages}, {reviewer: order})

    initial = packet("original", ("original", "a"), ("moved", "b"), ("withdrawn", "c"))
    second = packet("second", ("replacement", "r"), ("new-address", "b"), ("added", "d"))
    third = packet("third", ("final", "s"), ("new-address", "b"), ("added", "d"))
    earlier = {**decision("Original question", 1), "source_packet_sha256": initial["sha256"]}
    revised = {**decision("Can we recover?", 2), "source_packet_sha256": second["sha256"]}
    after = {**decision("Can we recover?", 2), "source_packet_sha256": third["sha256"]}
    after["seats"][0]["ballot"].update(choice="ship-private", strongest_objection="Rollback now verified")
    after["seats"][0]["source_citations"] = []
    after["seats"][1]["carried_from"] = {"round": 2}
    after["votes"] = {"ship-private": 3, "defer-private": 0}
    await writer.record("open", "council.opened", {"source_packet": initial})
    await writer.record("seal1", "round.sealed", {"round": 1, "decision": earlier})
    await writer.record("redirect", "owner.decided", {"action": "redirect", "reason": "Release window changed"})
    await writer.record("refresh1", "owner.decided", {"action": "refresh", "applied_sources": {
        "packet": second, "mapping": {"original": "replacement", "moved": "new-address"},
    }})
    await writer.record("seal2", "round.sealed", {"round": 2, "decision": revised})
    await writer.record("refresh2", "owner.decided", {"action": "refresh", "applied_sources": {
        "packet": third, "mapping": {"replacement": "final", "new-address": "new-address", "added": "added"},
    }})
    await writer.record("seal3", "round.sealed", {"round": 3, "decision": after})
    report = read_council_round_diff(journal, workspace, writer.id, 1, 3)
    assert report["brief_changed"] and report["packet_changed"]
    assert (report["before"]["seal_sequence"], report["after"]["seal_sequence"]) == (2, 7)
    assert [row["action"] for row in report["owner_actions"]] == ["redirect", "refresh", "refresh"]
    first = report["seats"][0]
    assert first["before"]["dissent"] and not first["after"]["dissent"]
    assert first["before"]["citations"] and not first["after"]["citations"]
    assert first["evidence"] == {"before_count": 3, "after_count": 3, "removed": ["withdrawn"], "added": ["added"],
                                "replaced": [{"from": "original", "to": "final", "content_changed": True},
                                             {"from": "moved", "to": "new-address", "content_changed": False}]}
    assert report["seats"][1]["after"]["carried_from_round"] == 2
    assert "private-repository-path" not in json.dumps(report) and "raw-private-response" not in json.dumps(report)
    result = CliRunner().invoke(app, ["diff", writer.id, "1", "3", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == report
    default = await council_command(SimpleNamespace(), f"diff {writer.id}")
    assert "Council rounds 2 → 3" in default and "Rollback now verified" in default and "carried from round 2" in default
    with pytest.raises(ValueError, match="chronological order"):
        read_council_round_diff(journal, workspace, writer.id, 3, 2)
    with pytest.raises(ValueError, match="Unknown stream in this workspace"):
        read_council_round_diff(journal, "/elsewhere", writer.id)


async def test_compare_legacy_seals_uses_validated_closed_memo(tmp_path):
    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    first, second = decision("Earlier version", 1), decision("Later version", 2)
    await writer.record("open", "council.opened", {})
    await writer.record("seal1", "round.sealed", {"round": 1})
    await writer.record("seal2", "round.sealed", {"round": 2})
    with pytest.raises(ValueError, match="needs its closed memo"):
        read_council_round_diff(journal, workspace, writer.id)
    await writer.record("memo", "council.closed", {**second, "council_id": writer.id, "rounds": [first, second]})
    report = read_council_round_diff(journal, workspace, writer.id)
    assert report["brief_changed"] and not report["packet_changed"]
    assert report["before"]["question"] == "Earlier version" and report["after"]["question"] == "Later version"


async def test_avui_compares_sealed_council_rounds_during_a_pending_approval(tmp_path):
    import os
    import sys

    from tests.unit.test_avui_app import run_terminal_case

    data_home = tmp_path / ".local/share"
    journal, workspace = SessionJournal(data_home / "wairu/journal"), str(tmp_path)
    writer = JournalWriter(journal, workspace, "owner", "council")
    await writer.record("open", "council.opened", {})
    await writer.record("seal1", "round.sealed", {"round": 1, "decision": decision("Earlier question", 1)})
    await writer.record("seal2", "round.sealed", {"round": 2, "decision": decision("Revised question", 2)})
    program = f"""import asyncio
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui
asyncio.run(WairuAvui(ReviewSession()).run())
"""
    await asyncio.to_thread(
        run_terminal_case, [sys.executable, "-c", program],
        {**os.environ, "TERM": "xterm-256color", "HOME": workspace, "XDG_DATA_HOME": str(data_home)},
        [(b"Enter sends", b"review edit\r"), (b"/allow 1", f"/council diff {writer.id}\r".encode()),
         (b"Council rounds 1", b"/deny 1\r"), (b"Denied.", b"/quit\r")],
        cwd=workspace, line_input=False,
    )


async def test_avui_compares_council_decisions_selected_from_history(tmp_path):
    import os
    import sys

    from tests.unit.test_avui_app import run_terminal_case

    data_home = tmp_path / ".local/share"
    journal, workspace = SessionJournal(data_home / "wairu/journal"), str(tmp_path)
    for question in ("Should we expand first?", "Should we validate the rollback?"):
        writer = JournalWriter(journal, workspace, "owner", "council")
        saved = decision(question, 1)
        await writer.record("open", "council.opened", {"question": question, "conversation_id": "owner"})
        await writer.record("seal", "round.sealed", {"round": 1, "decision": saved})
        await writer.record("close", "council.closed", {**saved, "council_id": writer.id, "rounds": [saved]})
    program = f"""import asyncio
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

class Session(ReviewSession):
    session_id = "owner"

asyncio.run(WairuAvui(Session()).run())
"""
    await asyncio.to_thread(
        run_terminal_case, [sys.executable, "-B", "-c", program],
        {**os.environ, "TERM": "xterm-256color", "HOME": workspace, "XDG_DATA_HOME": str(data_home)},
        [(b"Enter sends", b"/council history\r"), (b"Space marks", b" "), (b"1 marked", b"\x1b[B "),
         (b"[x] Advisory \xc2\xb7 Should we expand first?", b"d"),
         ((b"Compare council decisions", b"Question", b"different", b"private objection"), b"\x1b"),
         (b"2 marked", b"\x1b"), (b"Enter sends", b"/quit\r")],
        cwd=workspace, line_input=False,
    )


async def test_ended_council_shows_unconfirmed_requests_without_inventing_votes(tmp_path):
    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    await writer.record("open", "council.opened", {})
    await writer.record("memo", "council.closed", {
        "council_id": writer.id, "status": "ended", "question": "Private interrupted question",
        "options": ["A", "B"], "rounds": [], "recommendation": None,
        "interrupted_round": {"round": 1, "unconfirmed": [{"seat": "private-seat"}]},
    })
    report = read_council_memo(journal, workspace, writer.id, shareable=True)
    assert report["rounds"] == [] and report["recommendation"] is None
    assert report["interrupted_round"] == {"round": 1, "unconfirmed": 1}
    assert "Round 1 ended before seal" in format_council_memo(report)
    assert "private-seat" not in json.dumps(report)
