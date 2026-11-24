"""Portable council decisions keep the sealed vote history and its privacy boundary."""

import asyncio
import json

import pytest

from wairu.sessions.council_memo import format_council_memo, read_council_memo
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


async def test_private_and_shareable_memos_use_the_same_closed_roster(tmp_path):
    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    earlier = decision("Original private question", 1)
    revised = decision("Revised private question", 2, carry=1)
    await writer.record("open", "council.opened", {"voter_system": "private instructions"})
    await writer.record("seal1", "round.sealed", {"round": 1, "decision": earlier})
    await writer.record("seal2", "round.sealed", {"round": 2, "decision": revised})
    closed = {**revised, "council_id": writer.id, "rounds": [earlier, revised]}
    await writer.record("memo", "council.closed", closed)

    private = read_council_memo(journal, workspace, writer.id)
    assert private["source"] == {"id": writer.id, "memo_seq": 4, "memo_sha256": contract_digest(closed)}
    assert private["known_usage"] == {"input_tokens": 9, "output_tokens": 3, "usage_samples": 1}
    assert [entry["seal_seq"] for entry in private["rounds"]] == [2, 3]
    assert private["rounds"][0]["seats"][0]["citations"][0]["entry_id"] == "private-path"
    markdown = format_council_memo(private)
    assert "Original private question" in markdown and "Revised private question" in markdown
    assert "private objection" in markdown and "private verifier" in markdown
    assert "<img" not in markdown and "[open](" not in markdown
    assert "&lt;img" in markdown and "raw-private-response" not in json.dumps(private)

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
    assert (await asyncio.to_thread(journal.events, workspace, "council", writer.id))[-1]["seq"] == 4


async def test_export_requires_a_matching_closed_memo(tmp_path):
    journal, workspace = SessionJournal(tmp_path), "/fixture"
    writer = JournalWriter(journal, workspace, "owner", "council")
    original = decision("Sealed question", 1)
    await writer.record("open", "council.opened", {})
    await writer.record("seal", "round.sealed", {"round": 1, "decision": original})
    with pytest.raises(ValueError, match="requires a closed council"):
        read_council_memo(journal, workspace, writer.id)
    changed = decision("Substituted question", 1)
    await writer.record("memo", "council.closed", {**changed, "council_id": writer.id, "rounds": [changed]})
    with pytest.raises(ValueError, match="differs from its sealed rounds"):
        read_council_memo(journal, workspace, writer.id)
    with pytest.raises(ValueError, match="in this workspace"):
        read_council_memo(journal, "/other-workspace", writer.id)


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
