"""Verify scoped financial evidence independently of ballot outcomes."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from llmcore.routing.reservations import SpendQuote

from wairu.sessions.council_usage import (
    CouncilUsageObservation,
    council_budget_snapshot,
    format_council_usage,
    measured_output_overrun,
    read_conversation_council_usage,
    read_council_usage,
)
from wairu.sessions.journal import SessionJournal
from wairu.sessions.recorded_provider import _record
from wairu.sessions.spending import BudgetLedger


@pytest.mark.parametrize(
    ("total", "reasoning", "source", "overrun"),
    [
        (180, 80, "provider", None),
        (120, 25, "provider", None),
        (120, 0, "provider", {"component": "answer", "reported_tokens": 120, "limit": 100}),
        (120, 81, "provider", {"component": "reasoning", "reported_tokens": 81, "limit": 80}),
        (181, None, "provider", {"component": "total", "reported_tokens": 181, "limit": 180}),
        (120, None, "provider", None),
        (181, 80, "estimate", None),
        (None, None, "provider", None),
    ],
)
def test_separate_council_budget_checks_only_measured_token_counts(total, reasoning, source, overrun):
    usage = {"token_source": source, "completion_tokens": total, "reasoning_tokens": reasoning}
    generation = {"reasoning": "separate", "max_output_tokens": 180, "reasoning_tokens": 80,
                  "answer_token_allowance": 100}
    assert measured_output_overrun(usage, generation) == overrun


def test_partial_provider_usage_can_prove_the_serving_seat_overran():
    observed = CouncilUsageObservation()
    observed.terminal = {"provider": "gpuai", "configured_instance": "review", "model": "fixture",
                         "completion_tokens": 21}
    route = SimpleNamespace(configured_instance="review", model="fixture")
    generation = {"reasoning": "shared", "max_output_tokens": 20}
    assert observed.output_overrun(route, "gpuai", generation) == {
        "component": "total", "reported_tokens": 21, "limit": 20,
    }
    assert observed.counts(route, "gpuai", guarded=False) == {}
    assert observed.output_overrun(route, "another-adapter", generation) is None


def append(journal, workspace, council, tail, kind, body, *, parent="local-cli"):
    return journal.append(stream=council, workspace=workspace, parent=parent, category="council",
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
    fallback = SpendQuote("secondary", "org/text:stable", "price", 10, 5, 2, 3, "relay")
    for identifier, owner, dispatched in (
        ("legacy", parent, True), ("facilitator", facilitator, False), ("unknown", unknown, True),
        ("retry", retry, True), ("released", released, False), ("other", other, True),
    ):
        ledger.reserve(budget, owner, identifier, fallback if identifier == "retry" else quote, dispatch=dispatched)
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

    ledger.finish(budget, retry, "retry", {"prompt_tokens": 2, "completion_tokens": 7}, fallback.model)
    usage = read_council_usage(journal, workspace, council, number=2, details=True)
    assert usage["closed"] and usage["through_seq"] == 2
    assert usage["states"] == {"reserved": 1, "unknown": 1, "overrun": 1, "released": 1}
    assert usage["settled"] == 25 and usage["held"] == 2 * amount and usage["unconfirmed_hold"] == amount
    assert (usage["input_tokens"], usage["output_tokens"], usage["usage_samples"]) == (2, 7, 1)
    assert [row["request_attempt"] for row in usage["attempts"] if row["seat"] == "critic"] == [1, 2]
    assert all(row["brief_revision"] == 2 for row in usage["attempts"])
    by_route = {route["instance"]: route for route in usage["routes"]}
    assert by_route["direct"]["held"] == 2 * amount
    assert by_route["direct"]["unconfirmed_hold"] == amount
    assert by_route["direct"]["usage_entries"] == 3 and by_route["direct"]["usage_samples"] == 0
    assert by_route["relay"]["settled"] == 25 and by_route["relay"]["held"] == 0
    assert by_route["relay"]["route_source"] == "ledger_quote" and by_route["relay"]["model"] == fallback.model
    critic = next(row for row in usage["participants"] if row["seat"] == "critic")
    assert [(r["instance"], r["states"]) for r in critic["routes"]] == [
        ("direct", {"unknown": 1}), ("relay", {"overrun": 1}),
    ]
    assert "relay:org/text:stable via secondary · 1 overrun · 2 in / 7 out" in format_council_usage(usage)
    assert journal.events(workspace, "council", council)[-1]["body"] == snapshot
    with pytest.raises(ValueError, match="Unknown council in this workspace"):
        read_council_usage(journal, str(tmp_path / "other"), council, details=True)


def test_metered_details_follow_an_exact_charge_or_one_unambiguous_legacy_seat(tmp_path):
    workspace, council = str(tmp_path), uuid4().hex
    journal = SessionJournal(tmp_path / "journal")
    ledger = BudgetLedger(journal, workspace)
    budget = ledger.create(10_000, 20)
    tail = append(journal, workspace, council, 0, "council.opened", {"budget_id": budget})
    quote = SpendQuote("relay", "text", "price", 20, 20, 2, 3, "relay")
    totals = {"prompt_tokens": 10, "completion_tokens": 8}

    for seat, charge_ids, reference, instance, reasoning in (
        ("legacy", ("legacy",), None, "relay", 0),
        ("exact", ("first", "winner"), "winner", "relay", 5),
        ("ambiguous", ("earlier", "later"), None, "relay", 6),
        ("wrong-seat", ("own",), "winner", "relay", 4),
        ("wrong-route", ("wrong-route",), "wrong-route", "another", 3),
        ("wrong-total", ("wrong-total",), "wrong-total", "relay", 2),
    ):
        owner = f"council/{council}/revision/2/round/2/seat/{seat}/attempt/2"
        for charge in charge_ids:
            ledger.reserve(budget, owner, charge, quote, dispatch=True)
            ledger.finish(budget, owner, charge, totals, "text")
        scope = {"round": 2, "brief_revision": 2, "attempt": 2}
        tail = append(journal, workspace, council, tail, "seat.started", {**scope, "seat": seat})
        record = {"seat": seat, "status": "voted", "resolved": "vllm:text", "configured_instance": instance,
                  "usage": {**totals, "token_source": "provider", "reasoning_tokens": reasoning,
                            "cached_tokens": 3 if seat == "exact" else 0}}
        if seat == "wrong-total":
            record["usage"]["completion_tokens"] = 7
        if reference:
            record["spend_attempt"] = reference
        tail = append(journal, workspace, council, tail, "seat.returned", {**scope, "record": record})

    report = read_council_usage(journal, workspace, council, number=2, details=True)
    assert report["usage_samples"] == 8 and report["token_sources"] == {"ledger": 8}
    assert (report["input_tokens"], report["output_tokens"], report["settled"]) == (80, 64, 352)
    assert (report["reasoning_tokens"], report["reasoning_samples"]) == (5, 2)
    assert (report["cached_input_tokens"], report["cached_input_samples"]) == (3, 2)
    assert {row["id"]: row["usage"]["reasoning_tokens"] for row in report["attempts"]
            if "reasoning_tokens" in row["usage"]} == {"legacy": 0, "winner": 5}
    [route] = report["routes"]
    assert route["reasoning_tokens"] == 5 and route["reasoning_samples"] == 2
    assert "Provider reasoning · 5 output tokens · 2 records" in format_council_usage(report)
    snapshot = council_budget_snapshot(ledger, budget, council)["spend"]
    assert snapshot["reasoning_tokens"] == 5 and snapshot["token_sources"] == {"ledger": 8}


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
    assert report["token_sources"] == {"recorded": 1}
    assert "provider_latency" not in report


def test_council_timing_counts_hosted_calls_and_carries_scoped_observations(tmp_path):
    workspace, council = str(tmp_path), uuid4().hex
    journal = SessionJournal(tmp_path / "journal")
    events = [
        ("council.opened", {}),
        ("seat.started", {"round": 1, "seat": "direct"}),
        ("seat.started", {"round": 2, "seat": "hosted", "engine": "darwin"}),
        ("seat.phase_started", {"round": 2, "seat": "hosted", "model_call": 1, "started_seq": 3}),
        ("seat.phase_started", {"round": 2, "seat": "hosted", "model_call": 2, "started_seq": 3}),
        ("facilitator.started", {"for_round": 2, "brief_revision": 2}),
        ("seat.carried", {"round": 2, "record": {"seat": "direct"}}),
    ]
    for pos, (kind, body) in enumerate(events):
        append(journal, workspace, council, pos, kind, body)
    route = {"instance": "lab", "model": "text", "outcome": "unconfirmed", "phases": [
        {"phase": "resolved", "elapsed_ns": 0}, {"phase": "adapter_entered", "elapsed_ns": 12_000},
    ]}
    for at in (2, 4, 6):
        _record(journal, workspace, council, at, {
            "attempt_sequence": at, "step": int(at != 2), "observed_routes": 1, "routes": [route],
        }, category="council", start_kind=events[at - 1][0])
    report = read_council_usage(journal, workspace, council, number=2)
    timing = report["provider_latency"]
    assert (timing["coverage"]["requests"], timing["coverage"]["requests_with_routes"]) == (3, 2)
    [rollup] = timing["by_route"]
    assert rollup["coverage"]["requests"] == 2 and rollup["route_outcomes"] == {"unconfirmed": 2}
    longest = rollup["stages"]["resolution_to_adapter"]["longest"]
    assert (longest["round"], longest["model_call"], longest["request_sequence"]) == (2, 1, 4)
    assert "Provider timing coverage · 2/3 requests with routes" in format_council_usage(report)
    assert read_council_usage(journal, workspace, council)["provider_latency"]["coverage"]["requests"] == 4


def test_unmetered_usage_keeps_unconfirmed_starts_when_a_revised_brief_returns(tmp_path, monkeypatch):
    from wairu.repl.usage_stats import _saved_council_rows

    workspace, council = str(tmp_path), uuid4().hex
    journal = SessionJournal(tmp_path / "journal")
    start = {"round": 1, "seat": "analyst", "requested": "fixture:original"}
    ballot = {"seat": "analyst", "status": "voted", "resolved": "fixture:team/model:tag",
              "configured_instance": "lab", "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    events = [
        ("council.opened", {"conversation_id": "owner"}),
        ("seat.started", start),
        ("seat.started", {**start, "brief_revision": 2}),
        ("seat.returned", {"round": 1, "brief_revision": 2, "record": ballot}),
        ("council.closed", {}),
    ]
    for pos, (kind, body) in enumerate(events):
        append(journal, workspace, council, pos, kind, body)

    report = read_council_usage(journal, workspace, council, details=True)
    original, revised = report["observations"]
    assert (original["sequence"], original["started_sequence"], original["state"]) == (2, 2, "unconfirmed")
    assert original["usage"] is None and "provider" not in original
    assert (revised["sequence"], revised["started_sequence"], revised["brief_revision"]) == (4, 3, 2)
    assert revised["model"] == "team/model:tag"
    unknown, observed = report["routes"]
    assert unknown["route_source"] == "unavailable" and unknown["usage_samples"] == 0
    assert observed["route_source"] == "recorded_reply" and observed["model"] == "team/model:tag"
    assert observed["usage_samples"] == 1 and observed["settled"] is None
    text = format_council_usage(report)
    assert "requested fixture:original · journal #2 · unconfirmed" in text
    assert "lab/team/model:tag · journal #4 · voted" in text

    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    rows = dict(_saved_council_rows(workspace, "owner"))
    assert rows["Saved councils"] == "1 council · 11 in / 3 out · 1/2 records"
    assert rows["Saved councils unresolved"] == "1 record"
    assert rows["Saved councils · Serving route unavailable"] == "Tokens unavailable · 1 record"
    assert rows["Saved councils · lab:team/model:tag"] == "11 in / 3 out · 1/1 records · 1 from stored counts"
    assert _saved_council_rows(workspace, "other") == []


def test_conversation_usage_joins_legacy_history_and_uses_one_source_per_council(tmp_path):
    from wairu.sessions.usage import UsageRoute

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")

    def bind(parent, history, archive=None):
        scope = {"stream": uuid4().hex, "workspace": workspace, "parent": parent, "category": "coding"}
        journal.append(**scope, expected_tail=0, command="open", kind="turn.opened",
                       body={"parent_session": parent, "llmcore_session_id": history})
        if archive:
            journal.append(**scope, expected_tail=1, command="archive", kind="turn.archived",
                           body={"destination_session": archive})

    bind("owner", "old-history", archive="archived-history")
    bind("owner", "shared-history")
    bind("other", "shared-history")
    ledger = BudgetLedger(journal, workspace)
    budget, current, legacy = ledger.create(10_000, 8), uuid4().hex, uuid4().hex
    ballot = {"seat": "analyst", "status": "voted", "resolved": "fixture:team/model", "configured_instance": "lab",
              "usage": {"prompt_tokens": 11, "completion_tokens": 3, "token_source": "provider", "cached_tokens": 4}}
    append(journal, workspace, current, 0, "council.opened", {"conversation_id": "owner", "budget_id": budget},
           parent="session/live-history")
    append(journal, workspace, current, 1, "seat.returned", {"round": 1, "record": ballot}, parent="session/live-history")
    append(journal, workspace, legacy, 0, "council.opened", {}, parent="session/archived-history")
    append(journal, workspace, legacy, 1, "seat.returned", {"round": 1, "record": ballot}, parent="session/archived-history")
    append(journal, workspace, legacy, 2, "seat.carried", {"round": 2, "record": ballot}, parent="session/archived-history")
    for where, parent, metadata in (
        (workspace, "owner", {"conversation_id": "other"}),
        (workspace, "owner", {"workflow": {"workflow": "unrelated"}}),
        (workspace, "owner", {"owner_parent": "other"}),
        (workspace, "session/shared-history", {}),
        (workspace, "operator", {}),
        (str(tmp_path / "other"), "owner", {"conversation_id": "owner"}),
    ):
        decoy = uuid4().hex
        append(journal, where, decoy, 0, "council.opened", metadata, parent=parent)
        append(journal, where, decoy, 1, "seat.returned", {"round": 1, "record": ballot}, parent=parent)

    quote = SpendQuote("fixture", "text", "price", 10, 8, 2, 3, "direct")
    first = f"council/{current}/round/1/seat/analyst"
    retry = f"{first}/attempt/2"
    ledger.reserve(budget, first, "first", quote, dispatch=True)
    ledger.finish(budget, first, "first", {"prompt_tokens": 5, "completion_tokens": 3}, "text")
    ledger.reserve(budget, retry, "retry", quote, dispatch=True)
    ledger.finish(budget, retry, "retry", None, None)

    usage = read_conversation_council_usage(journal, workspace, "owner")
    assert usage["councils"] == 2 and usage["usage_entries"] == 3
    assert (usage["input_tokens"], usage["output_tokens"], usage["usage_samples"]) == (16, 6, 2)
    assert usage["states"] == {"settled": 1, "unknown": 1, "voted": 1}
    assert usage["token_sources"] == {"ledger": 1, "provider": 1}
    assert usage["cached_input_tokens"] == 4 and usage["cached_input_samples"] == 1
    assert usage["spending"]["settled"] == 19
    assert usage["spending"]["held"] == usage["spending"]["unconfirmed_hold"] == quote.ceiling_nusd
    assert set(usage["routes"]) == {UsageRoute("fixture", "text", "direct"), UsageRoute("fixture", "team/model", "lab")}
