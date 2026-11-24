"""Verify scoped financial evidence independently of ballot outcomes."""

from uuid import uuid4

import pytest
from llmcore.routing.reservations import SpendQuote

from wairu.sessions.council_usage import council_budget_snapshot, read_council_usage
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


def append(journal, workspace, council, tail, kind, body):
    return journal.append(stream=council, workspace=workspace, parent="local-cli", category="council",
                          expected_tail=tail, command=f"test/{tail}", kind=kind, body=body)


def test_budget_scope_separates_liability_and_keeps_the_close_snapshot(tmp_path):
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    ledger = BudgetLedger(journal, workspace)
    budget, council = ledger.create(10_000, 5), uuid4().hex
    assert append(journal, workspace, council, 0, "council.opened", {"budget_id": budget}) == 1
    prefix = f"council/{council}/"
    parent = f"{prefix}round/1/seat/legacy"
    round_two = f"{prefix}revision/2/round/2"
    facilitator = f"{round_two}/facilitator"
    unknown = f"{round_two}/seat/critic"
    retry = f"{unknown}/attempt/2"
    released = f"{round_two}/seat/reader"
    other = f"council/{council}extra/round/1/seat/bystander"
    quote = SpendQuote("fixture", "text", "price", 10, 5, 2, 3, "direct")
    for identifier, owner, dispatched in (
        ("legacy", parent, True), ("facilitator", facilitator, False), ("unknown", unknown, True),
        ("retry", retry, True), ("released", released, False), ("other", other, True),
    ):
        ledger.reserve(budget, owner, identifier, quote, dispatch=dispatched)
    ledger.finish(budget, parent, "legacy", {"prompt_tokens": 5, "completion_tokens": 3}, "text")
    ledger.finish(budget, other, "other", {"prompt_tokens": 9, "completion_tokens": 5}, "text")
    ledger.finish(budget, unknown, "unknown", None, None)
    ledger.transition_reserved(budget, released, "released", release=True)

    snapshot = council_budget_snapshot(ledger, budget, council)
    amount = quote.ceiling_nusd
    spend = snapshot["spend"]
    assert spend["settled"] == 19 and snapshot["budget"]["settled"] == 52
    assert spend["held"] == 3 * amount and spend["unconfirmed_hold"] == 2 * amount
    assert spend["states"] == {"settled": 1, "reserved": 1, "unknown": 1, "started": 1, "released": 1}
    assert [row["role"] for row in spend["participants"]] == ["seat", "facilitator", "seat", "seat"]
    assert append(journal, workspace, council, 1, "council.closed", snapshot) == 2

    ledger.finish(budget, retry, "retry", {"prompt_tokens": 2, "completion_tokens": 7}, "text")
    usage = read_council_usage(journal, workspace, council, number=2, details=True)
    assert usage["closed"] and usage["through_seq"] == 2
    assert usage["states"] == {"reserved": 1, "unknown": 1, "overrun": 1, "released": 1}
    assert usage["settled"] == 25 and usage["held"] == 2 * amount and usage["unconfirmed_hold"] == amount
    assert (usage["input_tokens"], usage["output_tokens"], usage["usage_samples"]) == (2, 7, 1)
    assert [row["request_attempt"] for row in usage["attempts"] if row["seat"] == "critic"] == [1, 2]
    assert all(row["brief_revision"] == 2 and row["instance"] == "direct" for row in usage["attempts"])
    assert journal.events(workspace, "council", council)[-1]["body"] == snapshot
    with pytest.raises(ValueError, match="Unknown council in this workspace"):
        read_council_usage(journal, str(tmp_path / "other"), council, details=True)


def test_unmetered_history_counts_returned_usage_without_pricing_or_carries(tmp_path):
    workspace, council = str(tmp_path), uuid4().hex
    journal = SessionJournal(tmp_path / "journal")
    ballot = {"seat": "analyst", "status": "voted", "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    events = [
        ("council.opened", {}),
        ("seat.returned", {"round": 1, "record": ballot}),
        ("seat.carried", {"round": 2, "record": ballot}),
        ("facilitator.returned", {"for_round": 2, "status": "timed_out", "usage": None}),
        ("council.closed", {}),
    ]
    for pos, (kind, body) in enumerate(events):
        append(journal, workspace, council, pos, kind, body)
    report = read_council_usage(journal, workspace, council, details=True)
    assert not report["metered"] and report["settled"] is report["held"] is None
    assert [row["sequence"] for row in report["observations"]] == [2, 4]
    assert (report["input_tokens"], report["output_tokens"], report["usage_samples"]) == (11, 3, 1)
