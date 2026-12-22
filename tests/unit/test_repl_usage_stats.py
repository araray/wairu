import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from wairu.repl.usage_stats import TerminalActivity, status_rows, usage_rows
from wairu.sessions.journal import SessionJournal
from wairu.sessions.recorded_provider import _record, conversation_provider_attempts
from wairu.sessions.usage import UsageRoute, UsageTally


async def test_fly_status_uses_the_selected_checkpoint_without_opening_a_session(tmp_path, monkeypatch):
    from wairu.repl.usage_stats import status_title

    monkeypatch.chdir(tmp_path)
    profile = tmp_path / "profile.toml"
    profile.write_text('[autonomous.state]\npath = "fly.json"\n')
    state = tmp_path / "fly.json"
    session = SimpleNamespace(config_path=str(profile))
    assert status_title("fly") == "Fly Checkpoint"
    assert dict(await status_rows(session, "fly")) == {"Fly": "No Fly checkpoint yet", "Checkpoint writer": "idle"}
    assert {path.name for path in tmp_path.iterdir()} == {"profile.toml"}
    state.write_text("null")
    assert dict(await status_rows(session, "fly"))["Fly"] == "Could not validate the Fly checkpoint"
    state.write_text(json.dumps({"session_id": "old-session", "iteration": 7, "goal_snapshot": {"description": "Private"}}))
    assert dict(await status_rows(session, "fly")) == {
        "Fly": "Legacy checkpoint without a verified workspace", "Checkpoint writer": "idle",
    }
    state.write_text(json.dumps({
        "session_id": "old-session", "iteration": 7, "phase": "stopped", "total_cost_usd": 0.02,
        "extra": {
            "execution_engine": "darwin", "stop_reason": "cost_limit",
            "darwin_model_attempts": {
                "version": 1, "workspace": str(tmp_path.resolve()), "session": "old-session",
                "started": 2, "unmetered": 1, "recent": [
                    {"number": 1, "outcome": "completed", "cost": 0.001, "reported_cost_usd": 0.02},
                    {"number": 2, "outcome": "started", "provider": "openrouter", "model": "team/model"},
                ],
            },
        },
    }))
    before = state.read_bytes()
    rows = dict(await status_rows(session, "fly"))
    assert rows["Latest model attempt"] == "#2 · unconfirmed · openrouter:team/model"
    assert rows["Saved budget usage"] == "$0.020000000 USD"
    assert rows["Recent provider fees"] == "$0.020000 USD · 1/2 reported"
    assert rows["Recent catalog estimates"] == "$0.001000 USD · 1/2 priced"
    assert state.read_bytes() == before
    with pytest.raises(ValueError, match="Use /status fly"):
        await status_rows(session, "fly extra")


async def test_route_status_hides_provider_errors_and_only_resets_one_idle_key():
    from unittest.mock import AsyncMock

    from wairu.repl.routing_status import reset_route_health

    target = "reviewer:team/model:tag"
    record = {
        "available": False, "unusable": True, "in_flight": 1, "failures": 2,
        "last_error": "credential bytes must never be reported",
    }
    routing = SimpleNamespace(
        health=lambda: {target: record},
        pools=lambda: {"review": ["openrouter:team/model:tag#reviewer?effort=high&private=fixture-value"]},
        lanes=lambda: {},
        clear_health=AsyncMock(),
    )
    session = SimpleNamespace(_llmcore=SimpleNamespace(routing=routing))
    rows = dict(await status_rows(session, "routes pool:review"))
    assert rows["pool:review"] == f"{target} (effort high)"
    assert rows[target] == "Disabled for this client · 2 failed · 1 in flight"
    assert all("credential bytes" not in value and "fixture-value" not in value for value in rows.values())

    with pytest.raises(ValueError, match="in-flight"):
        await reset_route_health(session, [target])
    with pytest.raises(ValueError, match="exact target"):
        await reset_route_health(session, ["openrouter:team/model:tag"])
    routing.clear_health.assert_not_called()
    record["in_flight"] = 0
    await reset_route_health(session, [target])
    routing.clear_health.assert_awaited_once_with(target)


class StoredUsage:
    def __init__(self, chat=None, darwin=None, context=None):
        self.sessions = {"attached": chat, "repl-darwin-owner": darwin}
        self.context = context
        self.session_reads = []
        self.price_checks = []

    async def get_session(self, session_id):
        self.session_reads.append(session_id)
        return self.sessions[session_id]

    def get_last_interaction_context_info(self, session_id):
        assert session_id == "attached"
        return self.context

    def estimate_cost(self, **counts):
        self.price_checks.append(counts)
        rates = {"alpha": 0.001, "beta": 0.002}
        rate = rates.get(counts["provider_name"])
        source = "model_card" if rate is not None else "unavailable"
        price = (rate or 0) * (counts["prompt_tokens"] - counts["cached_tokens"] + counts["completion_tokens"])
        return SimpleNamespace(pricing_source=source, total_cost=price, currency="USD")


def assistant(timestamp=None, **metadata):
    return SimpleNamespace(role="assistant", timestamp=timestamp, metadata=metadata, content="private body")


def session(client=None, *, tally=None, intent=None, **state):
    info = {"session_id": "owner", "engine": "lite", "turn_count": 3, "provider": "next", "model": "choice"}
    info.update(intent or {})
    return SimpleNamespace(
        _llmcore=client, _tool_dispatcher=SimpleNamespace(session_id="attached", usage_tally=tally),
        llmcore_session_id="older", get_session_info=lambda: info, **state,
    )


def test_saved_provider_history_filters_across_requests_without_leaving_conversation(tmp_path):
    journal = SessionJournal(tmp_path)
    primary = {"instance": "primary", "model": "model", "outcome": "failed", "status_code": 429}
    backup = {"instance": "backup", "model": "model", "outcome": "returned"}

    def append(workspace, parent, turn, routes, count=None):
        bound = {"stream": turn, "workspace": workspace, "parent": parent, "category": "coding"}
        journal.append(**bound, expected_tail=0, command="open", kind="turn.opened", body={"parent_session": parent})
        journal.append(**bound, expected_tail=1, command="start", kind="attempt.started", body={"step": 0})
        _record(journal, workspace, turn, 2, {
            "step": 0, "attempt_sequence": 2, "observed_routes": count or len(routes), "routes": routes,
        })

    append("workspace", "owner", "first", [primary, *([backup] * 7)], count=9)
    append("workspace", "owner", "second", [backup])
    _record(journal, "workspace", "second", 2, {
        "step": 0, "attempt_sequence": 2, "observed_routes": 1, "routes": [primary], "capture_open": True,
    })
    append("workspace", "neighbor", "other-parent", [primary])
    append("other-workspace", "owner", "other-workspace", [primary])
    latest = conversation_provider_attempts(journal, "workspace", "owner", limit=2)
    assert [(item.turn_id, item.route) for item in latest] == [("second", backup), ("first", backup)]
    [matched] = conversation_provider_attempts(journal, "workspace", "owner", instance="primary", limit=1)
    assert (matched.turn_id, matched.request_sequence, matched.route, matched.omitted_routes) == ("first", 2, primary, 1)
    assert not conversation_provider_attempts(journal, "workspace", "unknown", limit=2)


@pytest.mark.asyncio
async def test_status_tracks_native_attempts_through_failover_and_clears_when_scope_exits():
    from wairu.repl.provider_attempt import LastProviderAttempt

    attempts = LastProviderAttempt()
    current = session(_provider_attempts=attempts)

    def chat(*, attempt_observer=None):
        pass

    with attempts.tracking():
        observe = attempts.options(chat)["attempt_observer"]

        def emit(instance, ordinal, sequence, phase, **detail):
            observe(SimpleNamespace(
                request_id="a" * 32, attempt_id=str(ordinal) * 32, ordinal=ordinal, sequence=sequence,
                elapsed_ns=sequence * 100, phase=phase, provider="adapter", configured_instance=instance,
                model="model", streaming=True, dropped_before=0, private_body="fixture-private-body", **detail,
            ))

        emit("first", 1, 1, "resolved")
        emit("first", 1, 2, "adapter_entered")
        assert dict(await status_rows(current))["Current provider attempt"].startswith(
            "first:model · Provider adapter running · "
        )
        emit("first", 1, 3, "native_input_prepared", native_input=SimpleNamespace(
            version=1, exchange=1, input_tokens=25, input_bytes=100,
        ))
        assert dict(await status_rows(current, "attempts first"))["Current provider attempt"].startswith(
            "first:model · Native request prepared · "
        )
        emit("first", 1, 4, "finished", outcome="failed", status_code=429)
        assert "Current provider attempt" not in dict(await status_rows(current))
        emit("backup", 2, 5, "resolved")
        emit("backup", 2, 6, "stream_consumed")
        report = dict(await status_rows(current))
        assert report["Current provider attempt"].startswith("backup:model · Reading response stream · ")
        assert report["Last provider attempt · this session"].startswith("first:model · failed · HTTP 429")
        assert "fixture-private-body" not in str(report)
        assert dict(await status_rows(current, "latency first"))["This process · first:model"] == (
            "0/1 returned · 1 failed · no timed returns"
        )

    assert "Current provider attempt" not in dict(await status_rows(current))
    assert attempts.latest.instance == "first"


@pytest.mark.asyncio
async def test_status_latency_attributes_process_local_first_text_to_a_sole_direct_stream_return():
    from wairu.repl.provider_attempt import LastProviderAttempt

    attempts = LastProviderAttempt()
    current = session(_provider_attempts=attempts)

    def chat(*, attempt_observer=None):
        pass

    def emit(observe, instance, ordinal, sequence, phase, **detail):
        observe(SimpleNamespace(
            request_id="a" * 32, attempt_id=str(ordinal) * 32, ordinal=ordinal, sequence=sequence,
            elapsed_ns=sequence * 100, phase=phase, provider="adapter", configured_instance=instance,
            model="model", streaming=True, dropped_before=0, private_body="fixture-private-body", **detail,
        ))

    def run_request(settle_streamed=True, sample=True, emit_extra=None):
        with attempts.tracking():
            observe = attempts.options(chat)["attempt_observer"]
            attempts.note_dispatch()
            emit(observe, "first", 1, 1, "resolved")
            emit(observe, "first", 1, 2, "stream_opened")
            if sample:
                attempts.note_first_text()
            emit(observe, "first", 1, 3, "stream_consumed")
            if emit_extra is not None:
                emit_extra(observe)
            emit(observe, "first", 1, 4, "finished", outcome="returned")
            attempts.settle_first_text(streamed=settle_streamed)

    label = "First streamed text \u00b7 this process \u00b7 first:model"

    # Two distinct direct streaming returns: each attributable return is measured once.
    run_request()
    rows = dict(await status_rows(current, "latency first"))
    assert rows["This process \u00b7 first:model"].startswith("1/1 returned")
    assert rows[label].endswith("1/1 returns measured from dispatch")
    history = dict(await status_rows(current, "attempts first"))
    assert "first streamed text" in history["This process"] and "from dispatch" in history["This process"]

    run_request()
    rows = dict(await status_rows(current, "latency first"))
    assert rows[label].endswith("2/2 returns measured from dispatch")

    # A buffered response, a silent stream, and a failed terminal scope measure nothing.
    run_request(settle_streamed=False)
    run_request(sample=False)

    def failover(observe):
        emit(observe, "gateway", 1, 5, "resolved")
        emit(observe, "gateway", 1, 6, "finished", outcome="failed", status_code=429)
        emit(observe, "backup", 2, 7, "resolved")
        emit(observe, "backup", 2, 8, "stream_consumed")
        emit(observe, "backup", 2, 9, "finished", outcome="returned")

    # Fallback plus a later streaming return: more than one observed route, nothing attributed.
    with attempts.tracking():
        observe = attempts.options(chat)["attempt_observer"]
        attempts.note_dispatch()
        emit(observe, "gateway", 1, 1, "resolved")
        emit(observe, "gateway", 1, 2, "finished", outcome="failed", status_code=429)
        emit(observe, "backup", 2, 3, "resolved")
        emit(observe, "backup", 2, 4, "stream_consumed")
        attempts.note_first_text()
        emit(observe, "backup", 2, 5, "finished", outcome="returned")
        attempts.settle_first_text(streamed=True)

    def failure(observe):
        emit(observe, "first", 1, 5, "finished", outcome="closed")

    run_request(emit_extra=failure)

    rows = dict(await status_rows(current, "latency"))
    assert rows["This process \u00b7 first:model"].startswith("5/6 returned")
    assert rows[label].endswith("2/5 returns measured from dispatch")
    assert "First streamed text \u00b7 this process \u00b7 backup:model" not in rows
    assert "First streamed text \u00b7 this process \u00b7 gateway:model" not in rows
    assert "fixture-private-body" not in str(rows)

    # Concurrent tracking scopes never touch each other's samples or rows.
    async def concurrent():
        with attempts.tracking():
            observe = attempts.options(chat)["attempt_observer"]
            attempts.note_dispatch()
            await asyncio.sleep(0)
            emit(observe, "first", 1, 1, "resolved")
            emit(observe, "first", 1, 2, "stream_opened")
            attempts.note_first_text()
            emit(observe, "first", 1, 3, "finished", outcome="returned")
            attempts.settle_first_text(streamed=True)

    await asyncio.gather(concurrent(), concurrent())
    rows = dict(await status_rows(current, "latency first"))
    assert rows[label].endswith("4/7 returns measured from dispatch")

    with attempts.tracking():
        assert attempts.options(chat)["attempt_observer"] is not None
        attempts.settle_first_text(streamed=True)
    assert rows[label].endswith("4/7 returns measured from dispatch")


@pytest.mark.asyncio
async def test_status_latency_reports_timed_returns_and_retained_outcomes(tmp_path, monkeypatch):
    from wairu.sessions import journal as journal_module
    from wairu.sessions.recorded_provider import _record_first_stream_text

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(journal_module, "default_journal", lambda: journal)
    primary = {"instance": "gateway", "model": "team/chat:2026", "outcome": "returned"}
    routes = [
        {**primary, "duration_ns": 1_000_000_000},
        {**primary, "duration_ns": 4_000_000_000},
        primary,
        {**primary, "outcome": "failed", "duration_ns": 200_000_000_000, "status_code": 429},
        {**primary, "outcome": "budget_denied"},
        *[{**primary, "instance": "other", "duration_ns": 200_000_000_000}] * 3,
    ]
    bound = {"stream": "latency-turn", "workspace": str(tmp_path), "parent": "owner", "category": "coding"}
    journal.append(**bound, expected_tail=0, command="open", kind="turn.opened", body={"parent_session": "owner"})
    journal.append(**bound, expected_tail=1, command="start", kind="attempt.started", body={"step": 0})
    _record(journal, str(tmp_path), "latency-turn", 2, {
        "step": 0, "attempt_sequence": 2, "observed_routes": 10, "routes": routes,
    })
    current = session(_record_coding_turns=True)
    label = "Journaled conversation · gateway:team/chat:2026"
    report = dict(await status_rows(current, "latency gateway"))
    assert report["Sample"].startswith("5 outcomes · up to 50 recent")
    assert report[label] == "3/5 returned · 1 budget denied · 1 failed · p50 1.000s · p95 4.000s · 2/3 returns timed"
    assert report["Retention"].startswith("2 earlier route outcomes omitted")
    assert not any("other" in row for row in report)
    clipped = dict(await status_rows(current, "latency gateway --limit 2"))
    assert clipped[label] == "0/2 returned · 1 budget denied · 1 failed · no timed returns"
    with pytest.raises(ValueError, match=r"/status latency"):
        await status_rows(current, "latency --limit 0")

    # The earlier request includes fallbacks and clipped evidence. Its timing cannot identify a route.
    _record_first_stream_text(journal, str(tmp_path), "latency-turn", 2, 10_000_000, category="coding")
    for seq, first in ((3, 250_000_000), (4, 700_000_000)):
        journal.append(**bound, expected_tail=seq - 1, command=f"start-{seq}", kind="attempt.started", body={"step": 0})
        _record(journal, str(tmp_path), "latency-turn", seq, {
            "step": 0, "attempt_sequence": seq, "observed_routes": 1, "routes": [routes[0]],
        })
        _record_first_stream_text(journal, str(tmp_path), "latency-turn", seq, first, category="coding")
    first_text_label = "First streamed text · gateway:team/chat:2026"
    first_text = dict(await status_rows(current, "latency gateway"))
    assert first_text[first_text_label] == "p50 0.250s · p95 0.700s · 2/5 returns measured from dispatch"
    latest = dict(await status_rows(current, "latency gateway --limit 1"))
    assert latest[first_text_label] == "p50 0.700s · p95 0.700s · 1/1 returns measured from dispatch"
    history = dict(await status_rows(current, "attempts gateway"))
    assert "first streamed text 0.700s from dispatch" in history["Turn latency-turn · step 1 · request #4"]
    assert "first streamed text" not in history["Turn latency-turn · step 1 · request #2"]

    journal.append(**bound, expected_tail=4, command="start-5", kind="attempt.started", body={"step": 0})
    _record(journal, str(tmp_path), "latency-turn", 5, {
        "step": 0, "attempt_sequence": 5, "observed_routes": 1, "routes": [routes[0]], "capture_open": True,
    })
    _record_first_stream_text(journal, str(tmp_path), "latency-turn", 5, 20_000_000, category="coding")
    assert first_text_label not in dict(await status_rows(current, "latency gateway --limit 1"))


@pytest.mark.asyncio
async def test_saved_usage_prices_each_serving_route_and_reports_cache_coverage_after_resume():
    chat = SimpleNamespace(messages=[
        assistant("2026-08-01T12:00:00Z", provider="alpha", configured_instance="office", model="same",
                  prompt_tokens=120, completion_tokens=20, cached_tokens=80, cache_write_tokens=5,
                  token_usage_source="provider"),
        assistant("2026-08-01T12:01:05Z", provider="beta", model="same", prompt_tokens=110, completion_tokens=30),
        assistant(provider="local", model="unpriced", prompt_tokens=5, completion_tokens=0),
        assistant(provider="broken", model="partial", prompt_tokens=10, completion_tokens=True, cached_tokens=80),
        assistant(),
    ])
    client = StoredUsage(chat)
    rows = dict(await usage_rows(session(client), "session"))
    assert rows["Saved conversation"] == "4 records · 2 locally estimated, 1 provider-reported, 1 incomplete"
    assert rows["Recorded input / output"] == "245 / 50 tokens · 295 total"
    assert rows["Provider-reported subtotal"] == "140 tokens"
    assert rows["Recorded cache read"] == "80 tokens · 1/4 records · 66.7% of input where known"
    assert rows["Recorded cache write"] == "5 tokens · 1/4 records"
    assert rows["Model-card estimate"].startswith("$0.3400 USD · 2/4 priced")
    assert rows["Recorded interaction span"] == "1m 5s · 2/4 timestamped"
    assert rows["office:same"] == "1 record · 120 in / 20 out · 1 provider-reported · Estimate $0.0600 USD · 1/1 priced"
    assert rows["beta:same"] == "1 record · 110 in / 30 out · 1 locally estimated · Estimate $0.2800 USD · 1/1 priced"
    assert rows["broken:partial"] == "1 record · 10 in / unknown out · 1 incomplete · Estimate Unavailable"
    assert rows["Provider quota"] == "Unavailable in local usage"
    assert "private body" not in str(rows)
    assert client.price_checks[0]["cache_write_tokens"] == 5
    assert client.session_reads == ["attached", "repl-darwin-owner"]


@pytest.mark.asyncio
async def test_provider_receipt_overrides_estimates_and_distinguishes_reported_fees():
    chat = SimpleNamespace(messages=[
        assistant(provider="alpha", model="cache", prompt_tokens=15, completion_tokens=2,
                  llmcore_provider_usage={"version": 1, "prompt_tokens": 120, "completion_tokens": 20,
                                          "cached_tokens": 80, "cache_write_tokens": 10,
                                          "cache_write_in_prompt": True, "reported_cost_usd": 0.15,
                                          "provider": "ignored"}),
        assistant(provider="alpha", model="cache", prompt_tokens=7, completion_tokens=1,
                  llmcore_provider_usage={"version": 1, "prompt_tokens": 80, "completion_tokens": 10,
                                          "cache_write_tokens": 15}),
        assistant(provider="alpha", model="cache", prompt_tokens=3, completion_tokens=1,
                  llmcore_provider_usage={"version": 2, "prompt_tokens": 500, "completion_tokens": 500}),
    ])
    client = StoredUsage(chat)
    rows = dict(await usage_rows(session(client), "session"))
    assert rows["Saved conversation"] == "3 records · 1 locally estimated, 2 provider-reported"
    assert rows["Recorded input / output"] == "203 / 31 tokens · 234 total"
    assert rows["Provider-reported subtotal"] == "230 tokens"
    assert rows["Provider-reported fees"] == "$0.150000 USD · 1/3 reported"
    assert rows["alpha:cache"] == (
        "3 records · 203 in / 31 out · 1 locally estimated, 2 provider-reported · "
        "Estimate $0.0540 USD · 2/3 priced · Provider fees $0.150000 USD · 1/3 reported"
    )
    assert rows["Model-card estimate"].startswith("$0.0540 USD · 2/3 priced")
    assert client.price_checks[0]["provider_name"] == "alpha"
    assert client.price_checks[0]["prompt_tokens"] == 110
    assert client.price_checks[0]["cache_write_tokens"] == 10


async def test_saved_and_live_cache_write_samples_use_the_same_pricing_inputs():
    from wairu.sessions.tool_dispatch import ToolDispatcher

    measured = {"version": 1, "prompt_tokens": 120, "completion_tokens": 20, "cached_tokens": 80,
                "cache_write_tokens": 30, "cache_write_12h_tokens": 24, "cache_write_in_prompt": True}
    chat = SimpleNamespace(messages=[assistant(provider="alpha", model="cache", llmcore_provider_usage=measured)])
    client = StoredUsage(chat)
    dispatcher = ToolDispatcher(client, "attached", provider="alpha", model="cache")
    dispatcher._record_usage(SimpleNamespace(provider="alpha", model="cache", provider_usage=measured))
    rows = dict(await usage_rows(session(client, tally=dispatcher.usage_tally), "session"))
    assert rows["Recorded 12-hour cache writes"] == "24 tokens · 1/1 records"
    assert client.price_checks == [dict(provider_name="alpha", model_name="cache", prompt_tokens=90,
                                        completion_tokens=20, cached_tokens=80, cache_write_tokens=30,
                                        cache_write_12h_tokens=24)] * 2


async def test_saved_tool_costs_are_attributed_by_tool_and_serving_route(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    identity = {"workspace": str(tmp_path), "parent": "owner", "category": "coding", "stream": "tool-usage"}
    journal.append(**identity, expected_tail=0, command="open", kind="turn.opened", body={"parent_session": "owner"})
    main = {"provider": "alpha", "configured_instance": "project", "model": "org/model"}
    for tail, (tool, calls) in enumerate([
        ("search_code", [
            {**main, "prompt_tokens": 5, "completion_tokens": 2, "reported_cost_usd": 0.01},
            {**main, "prompt_tokens": 0},
            {"provider": "other", "model": "org/model", "prompt_tokens": 6, "reported_cost_usd": 0},
        ]),
        ("get_context", [{**main, "prompt_tokens": 3}]),
        ("generate_image", [{"reported_cost_usd": 0.02}]),
    ], start=1):
        journal.append(**identity, expected_tail=tail, command=f"tool/{tail}", kind="tool.result", body={
            "executed": True, "result": {"tool_name": tool}, "provider_tool_usage": {"version": 1, "calls": calls},
        })
    client = StoredUsage()
    rows = dict(await usage_rows(session(client), "session"))
    assert rows["Saved provider tools"] == "generate_image 1 · get_context 1 · search_code 3"
    assert rows["Saved provider tool tokens"] == "14 in / 2 out · 1/5 complete"
    assert rows["Saved provider tool estimate"] == "$0.0070 USD · 1/5 priced"
    assert rows["Saved provider tool fees"] == "$0.030000 USD · 3/5 reported"
    assert rows["Saved provider tools · search_code · project:org/model"] == (
        "5 in / 2 out · 1/2 complete · Estimate $0.0070 USD · 1/2 priced · Provider fees $0.010000 USD · 1/2 reported"
    )
    assert rows["Saved provider tools · search_code · other:org/model"] == (
        "6 in / unknown out · 0/1 complete · Estimate Unavailable · Provider fees $0.000000 USD · 1/1 reported"
    )
    assert rows["Saved provider tools · get_context · project:org/model"] == "3 in / unknown out · 0/1 complete · Estimate Unavailable"
    assert rows["Saved provider tools · generate_image · Serving route unavailable"] == (
        "Tokens unavailable · 0/1 complete · Estimate Unavailable · Provider fees $0.020000 USD · 1/1 reported"
    )
    assert len(client.price_checks) == 2  # Instance lookup and its adapter fallback, once for the complete sample.
    assert not any(label.startswith("Saved provider tool") for label, _ in await usage_rows(
        session(client, intent={"session_id": "other"}), "session",
    ))


async def test_saved_usage_uses_the_serving_instance_tariff_and_reasoning_coverage():
    class InstanceCards(StoredUsage):
        def get_model_card(self, namespace, model):
            if namespace in {"office", "unpriced", "foreign"}:
                return object()
            return None

        def estimate_cost(self, **counts):
            self.price_checks.append(counts)
            namespace = counts["provider_name"]
            if namespace == "unpriced":
                return SimpleNamespace(pricing_source="unavailable")
            if namespace == "foreign":
                return SimpleNamespace(pricing_source="model_card", total_cost=9, currency="CNY")
            assert namespace in ("office", "alpha")
            return SimpleNamespace(pricing_source="model_card", total_cost=0.12 if namespace == "office" else 0.03,
                                   currency="USD")

    chat = SimpleNamespace(messages=[
        assistant(provider="alpha", model="same", configured_instance="office",
                  llmcore_provider_usage={"version": 1, "prompt_tokens": 10, "completion_tokens": 7,
                                          "reasoning_tokens": 5, "cached_tokens": 3}),
        assistant(provider="alpha", model="same", configured_instance="default-card", prompt_tokens=2,
                  completion_tokens=3, reasoning_tokens=10),
        assistant(provider="alpha", model="same", configured_instance="unpriced", prompt_tokens=10, completion_tokens=2),
        assistant(provider="alpha", model="same", configured_instance="foreign", prompt_tokens=10, completion_tokens=2),
    ])
    client = InstanceCards(chat)
    rows = dict(await usage_rows(session(client), "session"))
    assert rows["Recorded input / output"] == "32 / 14 tokens · 46 total"
    assert rows["Recorded reasoning output"] == "5 tokens within output · 1/4 records"
    assert rows["Model-card estimate"].startswith("$0.1500 USD · 2/4 priced")
    assert rows["office:same"].endswith("$0.1200 USD · 1/1 priced")
    assert rows["default-card:same"].endswith("$0.0300 USD · 1/1 priced")
    assert rows["unpriced:same"].endswith("Unavailable") and rows["foreign:same"].endswith("Unavailable")
    assert [row["provider_name"] for row in client.price_checks] == ["office", "alpha", "unpriced", "foreign"]
    assert client.price_checks[0]["reasoning_tokens"] == 5 and "reasoning_tokens" not in client.price_checks[1]


async def test_live_route_coverage_uses_served_usage_and_keeps_child_charges_out_of_the_turn():
    from wairu.sessions.tool_dispatch import ToolDispatcher

    class InstanceCost(StoredUsage):
        def get_model_card(self, namespace, model):
            return object() if namespace == "served" else None

        def estimate_cost(self, **counts):
            self.price_checks.append(counts)
            assert counts["provider_name"] == "served"
            return SimpleNamespace(pricing_source="model_card", total_cost=0.05, currency="USD")

    client = InstanceCost()
    dispatcher = ToolDispatcher(client, "attached", provider="requested", model="not-served")
    tally = dispatcher.usage_tally
    tally.begin_turn()
    route = {"provider": "alpha", "model": "working", "configured_instance": "served"}
    dispatcher._record_usage(SimpleNamespace(**route, prompt_tokens=100, completion_tokens=20), source="estimate")
    tally.record_reported_fee(0, route=UsageRoute("alpha", "working", "served"))
    dispatcher._record_usage(SimpleNamespace(**route, prompt_tokens=12))
    dispatcher._record_usage(
        SimpleNamespace(**route, reported_cost_usd=0.005, cache_write_tokens=0, cached_tokens=50),
        provider_tool="generate_speech",
    )
    dispatcher._record_usage(SimpleNamespace(prompt_tokens=6, completion_tokens=1))
    worker = UsageTally()
    worker_route = UsageRoute("beta", "worker")
    worker.record_call(40, 5, route=worker_route, source="provider")
    worker.record_token_details({"prompt_tokens": 40, "cached_tokens": 10, "completion_tokens": 5,
                                 "reasoning_tokens": 6}, route=worker_route)
    worker.record_reported_fee(0.0125, route=worker_route)
    tally.merge_session(worker)

    owner = session(client, tally=tally)
    run = dict(await usage_rows(owner, "run"))
    assert run["This run · input / output"] == "158 / 26 tokens"
    assert run["This run · token sources"] == "1 provider-reported · 1 locally estimated · 2 source unverified"
    assert run["This run · served:working"].startswith("2 (+1 unmetered) calls · 1 partial · 112 in / 20 out · $0.0500")
    assert run["This run · beta:worker"].startswith("1 calls · 40 in / 5 out · Unavailable")
    assert run["This run · serving route coverage"] == "4/5 calls"
    assert run["This run · token coverage"] == "1/5 calls have only one token count"
    assert run["This run · cache read"] == "10 tokens · 1/5 calls · 25.0% of input where known"
    assert run["This run · cache write"] == "0 tokens · 1/5 calls"
    assert "This run · reasoning output" not in run
    assert run["This run · provider-reported fees"] == "$0.017500 USD · 3/5 reported"
    assert run["This run · beta:worker"].endswith("Provider fees $0.012500 USD · 1/1 reported")
    status = dict(await status_rows(owner))
    assert status["This run · provider-reported fees"] == run["This run · provider-reported fees"]
    assert status["This run · token sources"] == run["This run · token sources"]
    assert len(client.price_checks) == 1

    last = dict(await usage_rows(owner, "last"))
    assert last["Last turn · token sources"] == "1 locally estimated · 2 source unverified"
    assert last["Last turn · serving route coverage"] == "3/4 calls"
    assert last["Last turn · cache write"] == "0 tokens · 1/4 calls"
    assert "Last turn · cache read" not in last
    assert "1/3 priced · cache included where known" in last["Last turn · served:working"]
    assert last["Last turn · provider-reported fees"] == "$0.005000 USD · 2/4 reported"
    assert last["Last turn · served:working"].endswith("Provider fees $0.005000 USD · 2/3 reported")
    assert "beta:worker" not in str(last) and "requested" not in str(last)

    tally.begin_turn()
    assert "Last turn · served:working" not in dict(await usage_rows(owner, "last"))
    assert "Last turn · provider-reported fees" not in dict(await usage_rows(owner, "last"))
    assert "Last turn · cache write" not in dict(await usage_rows(owner, "last"))
    assert "This run · served:working" in dict(await usage_rows(owner, "run"))


@pytest.mark.asyncio
async def test_usage_scopes_keep_live_worker_tally_out_of_saved_history():
    chat = SimpleNamespace(messages=[assistant(provider="alpha", model="a", prompt_tokens=16, completion_tokens=4)])
    client = StoredUsage(chat)
    tally = UsageTally()
    tally.begin_turn()
    tally.record_call(16, 4, cost_usd=0.002)
    tally.record_unmetered()
    worker = UsageTally()
    worker.record_call(7, 3)
    tally.merge_session(worker)

    current = session(client, tally=tally)
    rows = dict(await usage_rows(current, "run"))
    assert not client.session_reads
    assert rows["This run · Lite calls"] == "2 (+1 unmetered)"
    assert rows["This run · input / output"] == "23 / 7 tokens"
    assert "1/3 priced" in rows["This run · estimate"]
    assert rows["This run · serving route coverage"] == "0/3 calls"
    assert "Last turn · Lite" not in rows

    last = dict(await usage_rows(current, "last"))
    assert not client.session_reads
    assert last["Last turn · Lite"].startswith("in 16 / out 4")
    assert "1/2 priced" in last["Last turn · estimate"]
    assert "This run · Lite calls" not in last

    default = dict(await usage_rows(current))
    assert default["Recorded input / output"] == "16 / 4 tokens · 20 total"
    assert default["This run · input / output"] == "23 / 7 tokens"
    assert (await usage_rows(session(client), "last"))[0][1] == "No live usage in this process"


async def test_saved_swarm_usage_is_visible_after_reopen_beside_chat_usage(tmp_path, monkeypatch):
    from wairu.sessions import swarm_usage

    scope = []

    def read_workers(_journal, workspace, parent):
        scope.append((workspace, parent))
        usage = {"input_tokens": 40, "output_tokens": 10, "usage_samples": 2, "usage_entries": 3, "partial_entries": 0,
                 "reported_fees_usd": 0, "fee_calls": 1, "cached_input_tokens": 4, "cached_input_samples": 2,
                 "reasoning_tokens": 3, "reasoning_samples": 1}
        return {
            "batches": 2, **usage, "states": {"settled": 2, "unknown": 1},
            "routes": {UsageRoute("alpha", "worker", "lab"): usage},
            "spending": {"settled": 1_000_000, "held": 3_000_000, "unconfirmed_hold": 2_000_000},
        }

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(swarm_usage, "read_conversation_swarm_usage", read_workers)
    chat = SimpleNamespace(messages=[assistant(provider="alpha", model="parent", prompt_tokens=16, completion_tokens=4)])
    current = session(StoredUsage(chat), _record_coding_turns=True)
    rows = dict(await usage_rows(current, "session"))

    assert scope == [(str(tmp_path.resolve()), "owner")]
    assert rows["Recorded input / output"] == "16 / 4 tokens · 20 total"
    assert rows["Saved swarm"] == "2 batches · 40 in / 10 out · 2/3 records"
    assert rows["Saved swarm cache read"] == "4 tokens · 2/3 records"
    assert rows["Saved swarm reasoning"] == "3 tokens · 1/3 records"
    assert rows["Saved swarm provider-reported fees"] == "$0.000000 USD · 1/3 reported"
    assert rows["Saved swarm · lab:worker"] == "40 in / 10 out · 2/3 records · Provider fees $0.000000 USD · 1/3 reported"
    assert rows["Saved swarm unresolved"] == "1 record"
    assert rows["Saved swarm spending · USD"] == "$0.001 settled · $0.003 held ($0.002 unconfirmed)"
    assert "Saved swarm" not in dict(await usage_rows(current, "run"))
    assert len(scope) == 1


async def test_saved_swarm_usage_checks_background_job_bindings_and_counts_ledger_attempts_once(tmp_path, monkeypatch):
    from llmcore.routing.reservations import SpendQuote

    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.sessions.swarm_routes import MemberRoute
    from wairu.sessions.swarm_streams import GUARDED_WORKER_TRANSPORT
    from wairu.sessions.swarm_submissions import operator_parent

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal, workspace = default_journal(), str(tmp_path.resolve())
    ledger = BudgetLedger(journal, workspace)
    budget = ledger.create(150_000_000, 10)
    route = MemberRoute("review-account/review-model", "deepseek", "review-account", "a" * 64)
    quote = SpendQuote("deepseek", "review-model", "fixture", 20, 10, 1_000_000, 2_000_000,
                       configured_instance="review-account")

    def unavailable(*_args, **_kwargs):
        raise OSError("fixture supervisor unavailable")

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", unavailable)
    owner, foreign = (ProcessJobs(journal, workspace, name) for name in ("owner", "another"))
    for jobs, seal, usage in ((owner, "b" * 64, {"prompt_tokens": 5, "completion_tokens": 2}),
                              (foreign, "c" * 64, {"prompt_tokens": 12, "completion_tokens": 4})):
        batch = SwarmReceipts(journal, workspace, operator_parent(workspace))
        await batch.record("open", "batch.opened", {
            "version": 2, "session_id": batch.parent, "description": "Review", "items": ["known", "unknown"],
            "budget_id": budget, "member_routes": [route.record()] * 2, "worker_transport": GUARDED_WORKER_TRANSPORT,
            "route_schedule": 1, "member_control": 1, "operator_submission": {"version": 1, "sha256": seal},
        })
        binding = {"batch": batch.id, "sha256": seal}
        jobs.start(["/bin/true"], swarm_review=binding)
        if jobs is owner:
            owner.start(["/bin/true"], swarm_review=binding)
        else:
            owner.start(["/bin/true"], swarm_review={**binding, "sha256": "d" * 64})
        for ordinal, tokens in ((1, usage), (2, None)):
            await batch.member_event(ordinal, None)
            attempt_owner = f"swarm/{batch.id}/generation/1/member/{ordinal}"
            key = f"{batch.id}/{ordinal}"
            ledger.reserve(budget, attempt_owner, key, quote, dispatch=True)
            ledger.finish(budget, attempt_owner, key, tokens, route.model)

    before = ledger.status(budget, attempts=True)
    current = session()
    rows = dict(await usage_rows(current, "session"))
    assert rows["Saved swarm"] == "1 batch (1 background) · 5 in / 2 out · 1/2 records"
    assert rows["Saved swarm assignments"] == "2 started without result"
    assert rows["Saved swarm · review-account:review-model"] == (
        "5 in / 2 out · 1/2 records · 1 from spending receipts"
        " · $0.009 settled · $0.04 held ($0.04 unconfirmed) · 2 ledger records"
    )
    assert rows["Saved swarm token sources"] == "1 from spending receipts"
    assert rows["Saved swarm unresolved"] == "1 record"
    assert rows["Saved swarm spending · USD"] == "$0.009 settled · $0.04 held ($0.04 unconfirmed)"
    other = dict(await usage_rows(session(intent={"session_id": "another"}), "session"))
    assert other["Saved swarm"] == "1 batch (1 background) · 12 in / 4 out · 1/2 records"
    assert ledger.status(budget, attempts=True) == before


async def test_workspace_budget_usage_reconciles_workloads_without_a_provider(tmp_path, monkeypatch):
    from dataclasses import replace

    from llmcore.routing.reservations import SpendQuote
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    ledger = BudgetLedger(journal, str(tmp_path.resolve()))
    budget = ledger.create(1_000_000_000, 10)
    foreign = BudgetLedger(journal, str(tmp_path / "different-checkout")).create(1_000_000_000, 10)
    quote = SpendQuote("deepseek", "review-model", "fixture", 20, 10, 1_000_000, 2_000_000)
    for owner, tokens in (("coding/turn", 5), ("council/panel/seat/a", 3)):
        tariff = replace(quote, configured_instance="fallback") if owner.startswith("council/") else quote
        ledger.reserve(budget, owner, owner, tariff, dispatch=True)
        ledger.finish(budget, owner, owner, {"prompt_tokens": tokens, "completion_tokens": 2}, quote.model)
    swarm = "swarm/batch/generation/1/member/2"
    ledger.reserve(budget, swarm, "waiting", quote, dispatch=True)
    ledger.reserve(budget, swarm, "reserved", quote)
    ledger.reserve(budget, swarm, "unknown", quote, dispatch=True)
    ledger.finish(budget, swarm, "unknown", None, quote.model)
    ledger.reserve(budget, "fixture", "released", quote)
    ledger.transition_reserved(budget, "fixture", "released", release=True)

    client = StoredUsage()
    current = session(client, _recorded_budget=budget)
    rows = dict(await usage_rows(current, "budget"))
    assert rows["Workspace budget"] == budget
    assert rows["Workspace spending · USD"] == "$0.864 available · $0.12 held · $0.016 settled"
    assert rows["Coding turns"] == "$0.009 settled · $0 held · 1 attempt"
    assert rows["Councils"] == "$0.007 settled · $0 held · 1 attempt"
    assert rows["Swarm workers"] == "$0 settled · $0.12 held · 3 attempts"
    assert rows["Swarm workers · Reserved before dispatch"] == "$0.04 held · 1 attempt"
    assert rows["Swarm workers · Dispatched, awaiting receipt"] == "$0.04 held · 1 attempt"
    assert rows["Swarm workers · Outcome unknown"] == "$0.04 held · 1 attempt"
    assert rows["Other attempts"] == "$0 settled · $0 held · 1 attempt"
    old_route = "Route · deepseek:review-model (instance unrecorded)"
    assert rows[old_route] == "$0.009 settled · $0.12 held · 5 in / 2 out · 1/5 with token receipts"
    assert rows[f"{old_route} · Outcome unknown"] == "$0.04 held · 1 attempt"
    assert rows["Route · fallback:review-model (deepseek)"] == (
        "$0.007 settled · $0 held · 3 in / 2 out · 1/1 with token receipts"
    )
    assert dict(await usage_rows(session(), f"budget {budget}")) == rows
    inventory = dict(await usage_rows(session(), "budget list"))
    assert budget in inventory and foreign not in inventory
    complete = REPLCommandHandler(current).registry.complete
    for stem, separator in (("/usage budget", " "), ("/swarm launch --budget", " "), ("/council run --budget", "=")):
        assert complete(f"{stem}{separator}{budget[:8]}") == [
            (f"{stem}{separator}{budget}", "Workspace budget · $1 cap"),
        ]
        assert complete(f"{stem}{separator}{foreign}") == []
    with pytest.raises(ValueError, match="Unknown budget in this workspace"):
        await usage_rows(current, f"budget {foreign}")
    assert not client.session_reads and not client.price_checks

    listed = CliRunner().invoke(app, ["budget", "show", budget, "--by-workload", "--by-route", "--attempts"])
    assert listed.exit_code == 0, listed.output
    report = json.loads(listed.stdout)
    groups = report.pop("workloads")
    routes = report.pop("routes")
    assert report == ledger.status(budget, attempts=True)
    assert sum(group["attempts"] for group in groups.values()) == len(report["attempts"])
    for key in ("settled", "held"):
        assert sum(group[key] for group in groups.values()) == report[key]
        assert sum(route[key] for route in routes) == report[key]
    assert sum(route["attempts"] for route in routes) == len(report["attempts"])
    assert [(row["configured_instance"], row["usage_receipts"], row["prompt_tokens"]) for row in routes] == [
        (None, 1, 5), ("fallback", 1, 3),
    ]


async def test_usage_last_attributes_legacy_steps_to_the_bound_storage_and_current_conversation(tmp_path, monkeypatch):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    older = CodingReceipts(journal, str(tmp_path), parent="owner")
    await older.open_interactive(
        llmcore_session_id="older-history", provider="gateway", model="org/older:1",
        options={"manual_route": True, "provider": "gateway", "model": "org/older:1", "effort": "high"},
    )
    await older.add("turn.closed", "", response="Done")
    turn = CodingReceipts(journal, str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="original-history")
    await turn.add("attempt.started", "0", step=0)
    await turn.add("attempt.not_sent", "0", step=0, required_input_tokens=100, available_input_tokens=80)
    await turn.add("attempt.started", "0/1", step=0)
    await turn.add("attempt.settled", "0", step=0, text="", request_id="known-reply",
                   calls=[{"id": "wire", "name": "read_file", "arguments": {"path": "source.py"}}])
    foreign = CodingReceipts(journal, str(tmp_path), parent="other")
    await foreign.open_interactive(llmcore_session_id="foreign-history")

    message = assistant(provider="alpha", model="legacy", prompt_tokens=16, completion_tokens=4)
    message.id = "known-reply"
    unrelated = assistant(provider="alpha", model="elsewhere", prompt_tokens=400, completion_tokens=50)
    unrelated.id = "unrelated-reply"
    client = StoredUsage(chat=SimpleNamespace(messages=[unrelated]))
    client.sessions["original-history"] = SimpleNamespace(messages=[unrelated, message])
    rows = dict(await usage_rows(session(client, _record_coding_turns=True), "last"))
    assert client.session_reads == ["original-history"]
    assert turn.id in rows["Last recorded turn"] and foreign.id not in rows["Last recorded turn"]
    assert rows["Recorded input / output"] == "16 / 4 tokens · 20 total"
    assert rows["Saved model steps"] == "1 record · 1 locally estimated"
    assert rows["Model requests"] == "2 recorded · 1 settled · 1 not sent"
    historical = dict(await usage_rows(session(client), f"turn {older.id}"))
    assert older.id in historical["Recorded turn"]
    assert historical["Recorded route"] == "gateway:org/older:1 · effort high"
    assert historical["Saved model steps"] == "No settled model usage observed yet"
    selected = dict(await usage_rows(session(client), f"turn {turn.id}"))
    assert selected["Recorded input / output"] == rows["Recorded input / output"]
    with pytest.raises(ValueError, match="in this conversation"):
        await usage_rows(session(client), f"turn {foreign.id}")
    current = session(client, _record_coding_turns=True)
    active = dict(await usage_rows(current, "last", activity=TerminalActivity("Resuming", False, turn.id)))
    assert active["Current recorded turn"] == rows["Last recorded turn"]
    assert active["Recorded input / output"] == rows["Recorded input / output"]
    unrelated_turn = dict(await usage_rows(current, "last", activity=TerminalActivity("Resuming", False, foreign.id)))
    assert unrelated_turn == {"Activity": "Resuming", "Current recorded turn": "Recorded usage could not be verified"}
    client.sessions.pop("original-history")
    unavailable = dict(await usage_rows(session(client, _record_coding_turns=True), "last"))
    assert unavailable["Saved model steps"] == "1 record · 1 incomplete"
    assert "Recorded input / output" not in unavailable


async def test_last_turn_counts_local_tools_and_measures_completed_receipt_intervals(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.commands.turn import app
    from wairu.repl.tool_inventory import inventory_report
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import default_journal
    from wairu.sessions.tool_inventory_receipts import read_tool_receipt

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    turn = CodingReceipts(journal, str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    await turn.add("attempt.started", "0", step=0)
    await turn.add("attempt.not_sent", "0", step=0, required_input_tokens=100, available_input_tokens=80)
    await turn.add("attempt.started", "0/1", step=0)
    tools = {"read": "read_file_lines", "check": "run_command", "edit": "patch_file", "lost": "run_command"}
    await turn.add("attempt.settled", "0", step=0, text="", calls=[
        {"id": call, "name": tool, "arguments": {"private": "fixture-argument"}} for call, tool in tools.items()
    ])
    for call in ("read", "check"):
        await turn.add_call("effect.started", 0, call, call_id=call, proof=None)

    async def finish(call, *, executed, success, result):
        await turn.add_call("tool.result", 0, call, executed=executed, result={
            "tool_name": tools[call], "call_id": call, "success": success, "result": result,
        })

    token = "sk-fixture_PRIVATEkey1234"
    environment_token = 'fixture "quoted" \\ token'
    monkeypatch.setenv("WAIRU_RECEIPT_FIXTURE_TOKEN", environment_token)
    await finish("read", executed=True, success=True, result={
        "content": f"fixture-source {token}\napi_key={token}\nNext line",
        "nested": [{"api_key": "unprefixed-credential", "line": environment_token}],
    })
    await finish("check", executed=True, success=True, result={
        "returncode": 2, "stdout": "fixture-source\n= 1 failed, 2 passed in 0.1s =\n",
    })
    await turn.add("approval.requested", "0/edit", step=0, call_id="edit", tool="patch_file", request_id="fixture", file=None)
    await turn.approval("edit", False, None)
    await finish("edit", executed=False, success=False, result={})
    await turn.add_call("effect.started", 0, "lost", call_id="lost", proof=None)
    with journal.transaction(write=True) as db:
        db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
            (f"2026-11-26T12:00:{offset}+00:00", turn.id, sequence)
            for sequence, offset in enumerate(("00", "01", "00", "02", "03", "04", "04.5", "05",
                                               "06.5", "07", "09", "09.25", "10"), 1)
        ])

    rows = dict(await usage_rows(session(_record_coding_turns=True), "last"))
    assert rows["Model requests"] == "2 recorded · 1 settled · 1 not sent"
    assert rows["Local tool calls"] == "4 recorded · 1 denied · 1 failed · 1 outcome unconfirmed · 1 succeeded"
    assert rows["Tool · run_command"] == "2 recorded · 1 failed · 1 outcome unconfirmed"
    assert rows["Turn journal span"] == "10.00 s"
    assert rows["Request to receipt"] == "1/2 intervals measured · 1.00 s summed · 1.00 s longest"
    assert rows["Approval wait"] == "1/1 intervals measured · 2.00 s summed · 2.00 s longest"
    assert rows["Effect to result"] == "2/2 intervals measured · 3.00 s summed · 2.00 s longest"
    assert rows["Journal wall time"] == "5.50 s covered once · 4.50 s outside measured windows"
    assert rows["Wall time by category"] == "requests 1.00 s · approvals 2.00 s · tool effects 2.50 s"
    assert rows["Wall timing gaps"] == "1 without an end receipt · 1 with unmeasurable bounds"
    assert rows["Turn opening to first request"] == "1/1 intervals measured · 1.00 s summed · longest #1 → #2 1.00 s"
    assert rows["Model receipt to next request"] == "0/1 intervals measured"
    assert rows["Model receipt to first tool receipt"] == "1/1 intervals measured · 1.00 s summed · longest #5 → #6 1.00 s"

    rendered = await asyncio.to_thread(CliRunner().invoke, app, ["usage", turn.id, "--json"])
    assert rendered.exit_code == 0, rendered.output
    assert "fixture-argument" not in rendered.output and "fixture-source" not in rendered.output
    report = json.loads(rendered.output)
    assert report["journal_span_us"] == 10_000_000
    assert report["wall_timing"] == {
        "clock": "journal_utc", "covered_us": 5_500_000, "outside_measured_windows_us": 4_500_000,
        "cross_category_overlap_us": 0,
        "categories": {
            "model_request": {"measured": 1, "unmeasured": 1, "open": 0, "wall_us": 1_000_000},
            "approval_wait": {"measured": 1, "unmeasured": 0, "open": 0, "wall_us": 2_000_000},
            "effect_to_result": {"measured": 2, "unmeasured": 0, "open": 1, "wall_us": 2_500_000},
        },
    }
    assert report["tool_activity"]["by_tool"]["patch_file"] == {"denied": 1}
    assert report["tool_activity"]["timings"]["effect_to_result_us"] == {
        "boundaries": 2, "measured": 2, "sum_us": 3_000_000, "longest_us": 2_000_000,
    }
    read_sequence = turn.result_sequences[turn.call_key(0, "read")]
    result = inventory_report(SimpleNamespace(session_id="owner"), f"receipt #{read_sequence}")
    assert f"Tool result receipt #{read_sequence} · turn {turn.id}" in result
    assert "read_file_lines · succeeded" in result and "Effect to result · 1.00 s" in result
    assert "fixture-argument" not in result and "fixture-source" not in result
    shell = read_tool_receipt(journal, str(tmp_path), turn.result_sequences[turn.call_key(0, "check")], turn_id=turn.id)
    assert shell["state"] == "failed" and shell["exit_code"] == 2
    assert shell["pytest_output"] == {"streams": {"stdout": {"failed": 1, "passed": 2}}, "shell_exit_conflict": False}
    detail = inventory_report(SimpleNamespace(session_id="owner"), f"receipt #{shell['receipt']}")
    assert "Pytest summary in stdout · 1 failed · 2 passed" in detail and "fixture-source" not in detail
    cli = await asyncio.to_thread(CliRunner().invoke, app, ["receipt", turn.id[:8], str(read_sequence), "--json"])
    assert cli.exit_code == 0, cli.output
    meta = json.loads(cli.output)
    assert meta["receipt"] == read_sequence and meta["proposal_sequence"] == turn.step_sequences[0]
    assert meta["tool_call"] == 1 and "output" not in meta and "fixture-argument" not in cli.output
    first = read_tool_receipt(journal, str(tmp_path), read_sequence, turn_id=turn.id, output=True, limit=40)["output"]
    second = read_tool_receipt(journal, str(tmp_path), read_sequence, turn_id=turn.id, output=True,
                               offset=first["next_offset"])["output"]
    payload = first["text"] + second["text"]
    assert "fixture-source [REDACTED]" in payload and token not in payload and "fixture-argument" not in payload
    assert first["text_sha256"] == second["text_sha256"] and second["next_offset"] is None
    assert json.loads(payload)["result"] == {
        "content": "fixture-source [REDACTED]\napi_key=[REDACTED]\nNext line",
        "nested": [{"api_key": "[REDACTED]", "line": "[REDACTED]"}],
    }
    with pytest.raises(ValueError, match="in this conversation"):
        inventory_report(SimpleNamespace(session_id="other"), f"receipt {read_sequence} --turn {turn.id[:8]}")
    with pytest.raises(ValueError, match="not a tool result"):
        read_tool_receipt(journal, str(tmp_path), turn.step_sequences[0], turn_id=turn.id)
    with journal.transaction(write=True) as db:
        db.execute("UPDATE events SET digest=? WHERE stream=? AND seq=?", ("0" * 64, turn.id, read_sequence))
    with pytest.raises(ValueError, match="verification"):
        read_tool_receipt(journal, str(tmp_path), read_sequence, turn_id=turn.id)


def test_wall_time_counts_shared_windows_once():
    from wairu.sessions.turn_timing import covered_turn_timing

    stamps = {seq: f"2026-11-26T12:00:{seq:02}+00:00" for seq in range(1, 12)}
    timing = covered_turn_timing(stamps, 11, {
        "model_request": [(2, 9)],
        "approval_wait": [(3, 7), (5, 8)],
        "effect_to_result": [(4, 6), (10, None)],
    })
    assert timing["covered_us"] == 7_000_000
    assert timing["cross_category_overlap_us"] == 5_000_000
    assert timing["outside_measured_windows_us"] == 3_000_000
    assert timing["categories"]["approval_wait"]["wall_us"] == 5_000_000
    assert timing["categories"]["effect_to_result"]["open"] == 1


def test_request_transitions_attribute_only_bounded_handoffs():
    from wairu.sessions.turn_timing import request_transition_timing

    stamps = {seq: f"2026-11-26T12:00:{offset:02}+00:00"
              for seq, offset in enumerate((0, 1, 3, 4, 5, 6, 7, 8, 11, 12, 16, 18, 20, 22, 23, 25, 26), 1)}
    requests = [
        {"request_sequence": 2, "boundary_sequence": 3},
        {"request_sequence": 10, "boundary_sequence": 11},
        {"request_sequence": 12},  # An interrupted send has no known boundary.
        {"request_sequence": 13, "boundary_sequence": 14},
    ]
    timing = request_transition_timing(
        stamps, requests, tools=[(4, 6), (5, 7), (15, 16)], close=17, pauses=[(8, 9)],
    )
    assert timing["pauses"] == {
        "boundaries": 1, "measured": 1, "sum_us": 3_000_000, "longest_us": 3_000_000, "open": 0,
    }
    stages = timing["stages"]
    assert stages["model_to_tool"]["sum_us"] == 2_000_000
    assert stages["tool_to_request"]["longest"] == {
        "from_sequence": 7, "to_sequence": 10, "elapsed_us": 5_000_000, "paused_us": 3_000_000,
    }
    assert stages["model_to_request"]["measured"] == 1 and stages["model_to_request"]["boundaries"] == 2
    assert stages["model_to_request"]["sum_us"] == 2_000_000
    assert stages["tool_to_close"]["longest"] == {
        "from_sequence": 16, "to_sequence": 17, "elapsed_us": 1_000_000, "paused_us": 0,
    }
    pending = request_transition_timing(
        stamps, requests[:1], tools=[(4, 6)], close=None, pauses=[(8, None)],
    )
    assert pending["pauses"]["open"] == 1 and pending["pauses"]["sum_us"] is None
    assert set(pending["stages"]) == {"opening_to_request", "model_to_tool"}


def test_request_transitions_keep_unfinished_tools_and_verifier_handoffs_distinct():
    from wairu.sessions.turn_timing import request_transition_timing

    stamps = {seq: f"2026-12-16T12:00:{seq:02}+00:00" for seq in range(1, 19)}
    requests = [{"request_sequence": 2, "boundary_sequence": 3}, {"request_sequence": 9, "boundary_sequence": 10}]
    timing = request_transition_timing(
        stamps, requests, tools=[(4, 5), (7, None), (11, 12)], verifiers=[(14, 16)], close=18, pauses=[(15, 16)],
    )
    stages = timing["stages"]
    assert stages["tool_to_request"]["boundaries"] == 1
    assert stages["tool_to_request"]["measured"] == 0 and stages["tool_to_request"]["sum_us"] is None
    assert stages["tool_to_verifier"]["longest"] == {
        "from_sequence": 12, "to_sequence": 14, "elapsed_us": 2_000_000, "paused_us": 0,
    }
    assert stages["verification"]["longest"] == {
        "from_sequence": 14, "to_sequence": 16, "elapsed_us": 2_000_000, "paused_us": 1_000_000,
    }
    assert stages["verifier_to_close"]["longest"] == {
        "from_sequence": 16, "to_sequence": 18, "elapsed_us": 2_000_000, "paused_us": 0,
    }
    assert "tool_to_close" not in stages


async def test_turn_comparison_compares_exact_receipts_and_marks_partial_samples(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.commands.session import app as session_app
    from wairu.cli.commands.turn import app
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_comparison import read_turn_comparison, read_turn_usage_history

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.turn.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.session.default_journal", lambda: journal)

    async def add(route, offsets, *, source="provider-reported", state="closed", parent="owner", directory=workspace):
        turn = CodingReceipts(journal, directory, parent=parent)
        await turn.open_interactive(llmcore_session_id=parent, display_prompt="fixture-private-question",
                                    provider="deepseek", model=route)
        await turn.add("attempt.started", "0", step=0)
        if state == "closed":
            await turn.add("attempt.settled", "0", step=0, text="fixture-private-answer", calls=[], model_usage={
                "version": 1, "source": source, "fields": {
                    "provider": "deepseek", "configured_instance": "review", "model": route,
                    "prompt_tokens": offsets[2] * 10, "completion_tokens": 5,
                    "reported_cost_usd": offsets[2] * .001,
                },
            })
            await turn.add("turn.closed", "", response="fixture-private-answer")
        with journal.transaction(write=True) as db:
            db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
                (f"2026-11-26T12:00:{second:02}+00:00", turn.id, sequence)
                for sequence, second in enumerate(offsets, 1)
            ])
        return turn.id

    left = await add("model-a", (0, 1, 2, 4))
    right = await add("model-b", (0, 1, 4, 5))
    other = await add("other-session", (0, 2, 3, 4), parent="neighbor")
    far = await add("other-workspace", (0, 2, 3, 4), directory="/another-checkout")
    compare = read_turn_comparison(journal, workspace, parent="owner")
    assert (compare["left"]["turn_id"], compare["right"]["turn_id"]) == (left, right)
    assert compare["deltas"]["journal_span_us"] == 1_000_000
    assert compare["deltas"]["request_wall_us"] == 2_000_000
    assert compare["deltas"]["provider_input_tokens"] == 20
    assert compare["deltas"]["peak_provider_input_tokens"] == 20
    assert compare["deltas"]["reported_fees_usd"] == pytest.approx(.002)
    assert "provider_cache_read_tokens" not in compare["deltas"] and "first_text_p50_ns" not in compare["deltas"]
    assert compare["right"]["serving_routes"] == [
        {"instance": "review", "model": "model-b", "reported_model": None, "steps": 1},
    ]

    client = StoredUsage()
    rows = dict(await usage_rows(session(client, _record_coding_turns=True), "compare"))
    assert rows["Provider input tokens"] == "20 (1/1) → 40 (1/1) · +20"
    assert rows["Journal span"] == "4.00 s (1/1) → 5.00 s (1/1) · +1.00 s"
    assert not client.session_reads and not client.price_checks
    cli = await asyncio.to_thread(CliRunner().invoke, app, ["compare", left, right, "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.output) == compare and "fixture-private" not in cli.output
    estimate = await add("estimate", (0, 1, 3, 5), source="locally estimated")
    known = read_turn_comparison(journal, workspace, (right, estimate), parent="owner")
    assert known["right"]["usage_sources"] == {"locally estimated": 1}
    assert known["right"]["metrics"]["provider_input_tokens"] == {"value": None, "measured": 0, "possible": 1}
    assert "provider_input_tokens" not in known["deltas"]
    pending = await add("model-c", (0, 3), state="pending")
    partial = read_turn_comparison(journal, workspace, (left, pending), parent="owner")
    assert partial["right"]["metrics"]["request_wall_us"] == {"value": None, "measured": 0, "possible": 1}
    assert partial["right"]["model_requests"] == {"unconfirmed": 1} and partial["deltas"] == {}
    assert read_turn_comparison(journal, workspace, parent="owner")["right"]["turn_id"] == estimate
    with pytest.raises(ValueError, match="belong to this conversation"):
        await usage_rows(session(), f"compare {right} {other}")
    with pytest.raises(ValueError, match="belong to this workspace"):
        read_turn_comparison(journal, workspace, (right, far))
    assert read_turn_comparison(journal, workspace, (left, other))["right"]["turn_id"] == other

    history = read_turn_usage_history(journal, workspace, "owner", limit=2)
    assert [turn["turn_id"] for turn in history["turns"]] == [estimate, right]
    assert history["next_before"] == right
    older = read_turn_usage_history(journal, workspace, "owner", before=right)
    assert older["turns"] == [compare["left"]] and older["next_before"] is None
    rows = dict(await usage_rows(session(client), f"history --before {right} --limit 1"))
    assert "deepseek:model-a" in rows[left] and "elapsed 4.00 s (1/1)" in rows[left]
    assert "input 20 (1/1)" in rows[left] and "provider fees $0.002000 (1/1)" in rows[left]
    assert not client.session_reads and not client.price_checks
    cli = await asyncio.to_thread(CliRunner().invoke, session_app, ["usage-history", "owner", "--limit", "2"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.output) == history and "fixture-private" not in cli.output
    for cursor in (pending, other, far):
        with pytest.raises(ValueError, match="closed turn from this conversation"):
            await usage_rows(session(), f"history --before {cursor}")
    with pytest.raises(ValueError, match="between 1 and 20"):
        await usage_rows(session(), "history --limit 100")
    with pytest.raises(ValueError, match="Use /usage history"):
        await usage_rows(session(), "history --limit 1 --limit 2")


async def test_mixed_usage_compares_closed_turns_with_matching_measurements(tmp_path, monkeypatch):
    from wairu.repl.commands import REPLCommandHandler
    from wairu.repl.usage_stats import recorded_conversation_usage_json
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS, save_darwin_attempt
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.turn_comparison import read_turn_comparison, read_turn_usage_history
    from wairu.sessions.turn_usage import read_recorded_conversation_usage

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    client = StoredUsage()
    owner = session(client, _record_coding_turns=True)

    def stamp(turn_id, *offsets):
        with journal.transaction(write=True) as db:
            db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
                (f"2026-11-26T12:00:{second:02}+00:00", turn_id, sequence)
                for sequence, second in enumerate(offsets, 1)
            ])

    async def add_darwin(parent, state="completed", *, partial=False):
        category = INTERACTIVE_DARWIN_RECORDING if parent else DARWIN_RECORDING
        writer = JournalWriter(journal, workspace, parent, category)
        turn = DarwinRecording(writer)
        route = FlyDarwinRoute("deepseek", "review-darwin", "0" * 64)
        await turn.open({"prompt": "private fixture", "display_prompt": "private fixture"}, route, None)
        attempts = turn.model_attempts()
        number = await attempts.begin("deepseek", route.model, instance="deepseek", phase="think")
        if state == "pending":
            return writer.id
        await attempts.finish(number, {"outcome": "completed", "prompt_tokens": 26, "reported_cost_usd": .001,
                                       **({} if partial else {"completion_tokens": 0, "cost": .002})})
        if state == "abandoned":
            await turn.abandon(turn.cursor)
        else:
            await turn.complete({"response": "private fixture"})
        stamp(writer.id, 0, 1, 4, 6)
        return writer.id

    lite = CodingReceipts(journal, workspace, parent="owner")
    await lite.open_interactive(llmcore_session_id="owner", provider="deepseek", model="review-lite")
    await lite.add("attempt.started", "0", step=0)
    await lite.add("attempt.settled", "0", step=0, text="private fixture", calls=[], model_usage={
        "version": 1, "source": "provider-reported", "fields": {
            "provider": "deepseek", "model": "review-lite", "prompt_tokens": 20, "completion_tokens": 5,
            "reported_cost_usd": .001,
        },
    })
    await lite.add("turn.closed", "", response="private fixture")
    stamp(lite.id, 0, 1, 3, 4)
    darwin = await add_darwin("owner")
    headless = await add_darwin("")
    foreign = await add_darwin("neighbor")
    abandoned = await add_darwin("owner", "abandoned")
    partial = await add_darwin("owner", partial=True)
    pending = await add_darwin("owner", "pending")

    report = read_turn_comparison(journal, workspace, (lite.id, darwin), parent="owner")
    assert (report["left"]["engine"], report["right"]["engine"]) == ("lite", "darwin")
    assert report["deltas"] == {"journal_span_us": 2_000_000, "request_wall_us": 1_000_000, "covered_wall_us": 1_000_000,
                               "provider_input_tokens": 6, "peak_provider_input_tokens": 6,
                               "provider_output_tokens": -5, "provider_total_tokens": 1, "reported_fees_usd": 0}
    assert report["right"]["metrics"]["provider_output_tokens"] == {"value": 0, "measured": 1, "possible": 1}
    assert report["right"]["model_requests"] == {"settled": 1}
    rows = dict(await usage_rows(owner, f"compare {lite.id} {darwin}"))
    assert "Darwin" in rows["Right turn"] and rows["Provider input tokens"] == "20 (1/1) → 26 (1/1) · +6"
    assert "private fixture" not in str(report) and not client.session_reads and not client.price_checks

    newest = read_turn_comparison(journal, workspace, parent="owner")
    assert newest["left"]["turn_id"] == darwin and newest["right"]["turn_id"] == partial
    assert newest["right"]["metrics"]["provider_output_tokens"] == {"value": None, "measured": 0, "possible": 1}
    assert "provider_output_tokens" not in newest["deltas"] and "provider_total_tokens" not in newest["deltas"]
    for unfinished in (pending, abandoned):
        assert read_turn_comparison(journal, workspace, (lite.id, unfinished))["deltas"] == {}
    for elsewhere in (headless, foreign):
        assert read_turn_comparison(journal, workspace, (lite.id, elsewhere))["right"]["turn_id"] == elsewhere
        with pytest.raises(ValueError, match="belong to this conversation"):
            read_turn_comparison(journal, workspace, (lite.id, elsewhere), parent="owner")

    history = read_turn_usage_history(journal, workspace, "owner", limit=2)
    assert [row["turn_id"] for row in history["turns"]] == [partial, darwin] and history["next_before"] == darwin
    older = read_turn_usage_history(journal, workspace, "owner", before=darwin)
    assert older["turns"] == [report["left"]] and older["next_before"] is None
    complete = REPLCommandHandler(owner).registry.complete
    assert complete(f"/usage compare {lite.id} {darwin[:16]}") == [
        (f"/usage compare {lite.id} {darwin}", "Recorded Darwin conversation turn"),
    ]
    assert complete(f"/usage compare {lite.id} {lite.id[:16]}") == []
    assert complete(f"/usage compare {headless[:16]}") == []
    assert complete(f"/usage history --before {pending[:16]}") == []
    assert complete(f"/usage history --before {darwin[:16]}") == [
        (f"/usage history --before {darwin}", "Recorded Darwin conversation turn"),
    ]

    mirror = JournalWriter(journal, workspace, "owner", DARWIN_ATTEMPTS)
    await save_darwin_attempt(mirror, 1, {"provider": "deepseek", "model": "review-darwin", "prompt_tokens": 26,
                                         "completion_tokens": 0, "reported_cost_usd": .001})
    rollup = recorded_conversation_usage_json(read_recorded_conversation_usage(journal, workspace, "owner"))
    assert rollup["turns"] == 5 and rollup["turns_by_engine"] == {"lite": 1, "darwin": 4}
    assert rollup["model_requests"] == {"settled": 4, "unconfirmed": 1}
    totals = rollup["model_steps"]
    assert totals["steps"] == 5 and totals["incomplete_steps"] == 2
    assert (totals["input_tokens"], totals["input_coverage"]) == (98, 4)
    assert (totals["output_tokens"], totals["output_coverage"]) == (5, 3)
    assert (totals["total_tokens"], totals["total_coverage"]) == (77, 3)
    assert (totals["estimated_cost_usd"], totals["estimate_coverage"]) == (.004, 2)
    assert (totals["reported_fees_usd"], totals["fee_coverage"]) == (.004, 4)
    assert "private fixture" not in str(rollup)
    for scope in ("recorded", "session"):
        rendered = dict(await usage_rows(owner, scope))
        assert rendered["Recorded turns by engine"] == "1 Lite · 4 Darwin"
        assert rendered["Recorded input / output"] == "98 / 5 tokens"
        assert rendered["Recorded total"] == "77 tokens · 3/5 records"
        assert rendered["Recorded token coverage"] == "Input 4/5 · Output 3/5"
        assert "Saved Darwin attempts" not in rendered
    assert not client.session_reads

    total_only = DarwinRecording(JournalWriter(journal, workspace, "separate", INTERACTIVE_DARWIN_RECORDING))
    await total_only.open({"prompt": "Check a total-only receipt"}, FlyDarwinRoute("deepseek", "review-darwin", "0" * 64), None)
    attempts = total_only.model_attempts()
    number = await attempts.begin("deepseek", "review-darwin", instance="deepseek", phase="think")
    await attempts.finish(number, {"outcome": "completed", "total_tokens": 0})
    await total_only.complete({"response": "Done"})
    report = recorded_conversation_usage_json(read_recorded_conversation_usage(journal, workspace, "separate"))
    usage = report["model_steps"]
    assert usage["input_tokens"] is None and usage["output_tokens"] is None
    assert usage["total_tokens"] == usage["provider_reported_tokens"] == 0
    assert usage["total_coverage"] == usage["provider_reported_total_coverage"] == 1


async def test_recorded_statistics_keep_one_turn_across_engine_switches(tmp_path, monkeypatch):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    stale = SimpleNamespace(provider="old", model="chat", max_context_length=200, final_token_count=80,
                            tool_schema_tokens=5)
    client = StoredUsage(chat=SimpleNamespace(messages=[assistant(provider="old", model="chat")]), context=stale)
    owner = session(client, intent={"engine": "auto"}, _record_coding_turns=True)

    first_lite = CodingReceipts(journal, workspace, parent="owner")
    await first_lite.open_interactive(llmcore_session_id="attached", provider="deepseek", model="fixture-lite")
    await first_lite.add("attempt.started", "0", step=0)
    await first_lite.add("attempt.settled", "0", step=0, text="Confirmed", calls=[], context_observation={
        "provider": "deepseek", "model": "fixture-lite", "max_context_length": 1000, "final_token_count": 20,
        "tool_schema_tokens": 5, "reserved_response_tokens": 40, "safety_margin_tokens": 0,
        "context_truncation_applied": False,
    })
    await first_lite.add("turn.closed", "", response="Confirmed")
    status = dict(await status_rows(owner))
    assert status["Inspected turn"] == f"Lite · settled · {first_lite.id}"
    assert status["Last context"] == "25/1,000 tokens (2%) · recorded estimate · deepseek:fixture-lite"

    writer = JournalWriter(journal, workspace, "owner", INTERACTIVE_DARWIN_RECORDING)
    darwin = DarwinRecording(writer)
    route = FlyDarwinRoute("review", "fixture-darwin", "0" * 64)
    await darwin.open({"prompt": "Private task"}, route, None)
    preparing = TerminalActivity("Preparing", False)
    assert dict(await status_rows(owner, activity=preparing))["Last context"] == "Waiting for this turn's first recorded request"
    attempts = darwin.model_attempts()
    first = await attempts.begin("deepseek", route.model, instance=route.provider, phase="plan")
    await attempts.finish(first, {"outcome": "completed", "prompt_tokens": 20, "completion_tokens": 0,
                                  "native_input": {"version": 1, "exchange": 1, "input_tokens": 23, "input_bytes": 92}})
    second = await attempts.begin("deepseek", route.model, instance=route.provider, phase="think")

    live = TerminalActivity("Waiting for model", False, writer.id)
    status = dict(await status_rows(owner, activity=live))
    assert status["Inspected turn"] == f"Darwin · pending · {writer.id}"
    assert status["Recorded turn route"] == "review:fixture-darwin"
    assert status["Last context"] == "Darwin · 1/2 attempts measured"
    assert status["Prepared wire input"].startswith("review:fixture-darwin · request #1 · 92 B · 23 tokens")
    assert status["Unconfirmed request"].startswith("#2")
    assert "fixture-lite" not in str(status) and "Private task" not in str(status)

    for activity in (None, live):
        last = dict(await usage_rows(owner, "last", activity=activity))
        assert last["Darwin · recorded turn"].startswith(writer.id)
        assert last["Darwin · output"] == "0 tokens · 1/2 attempts observed"
        page = dict(await usage_rows(owner, "last --attempts --limit 1", activity=activity))
        assert page["Darwin · recorded turn"].startswith(writer.id) and "#2" in page
        assert page["Older attempts"] == f"/usage turn {writer.id} --attempts --before 2"

    await attempts.finish(second, {"outcome": "completed", "prompt_tokens": 25, "completion_tokens": 4})
    await darwin.complete({"response": "Done"})
    latest = CodingReceipts(journal, workspace, parent="owner")
    await latest.open_interactive(llmcore_session_id="attached", provider="deepseek", model="fixture-lite")
    await latest.add("attempt.started", "0", step=0)
    await latest.add("attempt.settled", "0", step=0, text="Final", calls=[])
    await latest.add("turn.closed", "", response="Final")

    views = [dict(await status_rows(owner)), dict(await usage_rows(owner, "session"))]
    for view in views:
        assert view["Inspected turn"] == f"Lite · settled · {latest.id}"
        assert view["Last context"] == "No prepared context measurement was saved for this turn"
        assert "Prepared wire input" not in view
    assert dict(await usage_rows(owner, "last"))["Last recorded turn"].startswith(latest.id)
    assert dict(await usage_rows(owner, "last --attempts"))["Recorded turn"].startswith(latest.id)
    older = dict(await usage_rows(owner, f"turn {writer.id} --attempts --before 2"))
    assert "#1" in older and "#2" not in older
    assert dict(await status_rows(owner, f"attempts --turn {writer.id} --before 2")) == older


async def test_reopened_darwin_usage_keeps_each_token_field_and_fee_coverage(tmp_path):
    from wairu.repl.usage_stats import format_reopened_darwin_usage
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "usage", INTERACTIVE_DARWIN_RECORDING)
    turn = DarwinRecording(writer)
    route = FlyDarwinRoute("deepseek", "fixture", "0" * 64)
    await turn.open({"prompt": "private fixture"}, route, None)
    assert format_reopened_darwin_usage(turn) is None
    attempts = turn.model_attempts()
    for result in (
        {"outcome": "completed", "prompt_tokens": 0, "completion_tokens": 5, "cost": .001},
        {"outcome": "completed", "total_tokens": 17, "reported_cost_usd": 0},
        {"outcome": "completed", "prompt_tokens": 2},
        {"outcome": "interrupted"},
    ):
        number = await attempts.begin(route.provider, route.model, instance=route.provider, phase="think")
        await attempts.finish(number, result)
    await turn.complete({"response": "Done"})
    reopened = DarwinRecording(writer)
    reopened.load()
    before = reopened.writer.tail
    line = format_reopened_darwin_usage(reopened)
    assert "in 2 (2/4 observed) / out 5 (1/4 observed)" in line
    assert "total 22 (2/4 observed)" in line
    assert "Estimate $0.001000 USD · 1/4 priced" in line
    assert "Provider fees $0.000000 USD · 1/4 reported" in line
    assert "private fixture" not in line
    assert format_reopened_darwin_usage(reopened) == line and reopened.writer.tail == before


async def test_darwin_native_timing_reopens_with_coverage_and_keeps_visible_text_separate(tmp_path, monkeypatch):
    from wairu.sessions.darwin_native_timing import NATIVE_STREAM_TIMING, valid_native_stream_timing
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.turn_comparison import read_turn_comparison

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    route = FlyDarwinRoute("deepseek", "fixture", "0" * 64)

    async def record(include_interruption):
        writer = JournalWriter(journal, workspace, "owner", INTERACTIVE_DARWIN_RECORDING)
        recording = DarwinRecording(writer)
        await recording.open({"prompt": "private fixture"}, route, None)
        attempts = recording.model_attempts()
        first = await attempts.begin("deepseek", route.model, instance="deepseek", phase="think")
        await attempts.finish(first, {"outcome": "completed", "elapsed_ns": 100_000_000, NATIVE_STREAM_TIMING: {
            "version": 1, "confirmed": True, "first_tool_fragment_ns": 20_000_000,
        }})
        second = await attempts.begin("deepseek", route.model, instance="deepseek", phase="think")
        await attempts.finish(second, {"outcome": "completed", "elapsed_ns": 100_000_000, NATIVE_STREAM_TIMING: {
            "version": 1, "confirmed": True, "first_text_ns": 80_000_000,
        }})
        if include_interruption:
            third = await attempts.begin("deepseek", route.model, instance="deepseek", phase="think")
            await attempts.finish(third, {"outcome": "interrupted", "elapsed_ns": 100_000_000,
                                          NATIVE_STREAM_TIMING: {"version": 1, "confirmed": False}})
        await recording.complete({"response": "private fixture"})
        return writer.id

    full, partial = await record(False), await record(True)
    report = read_darwin_turn_usage(journal, workspace, partial)
    timing = report["native_stream_timing"]
    assert timing["streams"] == 3 and timing["confirmed"] == 2
    assert timing["first_content"] == {"measured": 2, "p50_ns": 20_000_000, "p95_ns": 80_000_000}
    assert timing["first_text"]["measured"] == timing["first_tool_fragment"]["measured"] == 1
    requests = read_darwin_turn_usage(journal, workspace, partial, attempts=True)["requests"]
    for request in requests:
        sample = request["native_stream_timing"]
        assert sample["attempt"] == request["number"] and sample["sequence"] > request["request_sequence"]
    assert not requests[0]["native_stream_timing"]["confirmed"]
    assert "first_tool_fragment_ns" not in requests[0]["native_stream_timing"]
    assert not valid_native_stream_timing(
        {"version": 1, "attempt": 1, "confirmed": True, "first_text_ns": 100_000_001}, requests[-1],
    )
    rows = dict(await usage_rows(session(), f"turn {partial}"))
    assert rows["First native decision payload"] == "p50 20.0 ms · p95 80.0 ms · 2/3 measured"
    assert "First streamed text" not in rows and "private fixture" not in json.dumps(report)
    compare = read_turn_comparison(journal, workspace, (full, partial))
    assert compare["right"]["metrics"]["first_text_p50_ns"] == {"value": None, "measured": 0, "possible": 0}
    assert compare["right"]["metrics"]["native_first_content_p50_ns"] == {
        "value": 20_000_000, "measured": 2, "possible": 3,
    }
    assert "native_first_content_p50_ns" not in compare["deltas"]


async def test_tool_profile_reports_closed_turns_and_links_slowest_receipt(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.commands.session import app
    from wairu.sessions.coding_receipts import CodingReceipts

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.session.default_journal", lambda: journal)

    async def record(seconds, exit_code, parent="owner"):
        turn = CodingReceipts(journal, workspace, parent=parent)
        await turn.open_interactive(llmcore_session_id=parent)
        await turn.add("attempt.started", "0", step=0)
        await turn.add("attempt.settled", "0", step=0, text="", calls=[
            {"id": "check", "name": "run_command", "arguments": {"command": "fixture-private"}},
        ])
        await turn.add("approval.requested", "0/check", step=0, call_id="check", tool="run_command",
                       request_id="fixture", file=None)
        await turn.approval("check", True, None)
        await turn.add_call("effect.started", 0, "check", call_id="check", proof=None)
        await turn.add_call("tool.result", 0, "check", executed=True, result={
            "tool_name": "run_command", "call_id": "check", "success": True,
            "result": {"returncode": exit_code, "stdout": "fixture-private"},
        })
        await turn.add("attempt.started", "1", step=1)
        await turn.add("attempt.settled", "1", step=1, text="fixture-private", calls=[])
        await turn.add("turn.closed", "", response="fixture-private")
        key = turn.call_key(0, "check")
        result = turn.result_sequences[key]
        with journal.transaction(write=True) as db:
            db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
                (f"2026-11-26T12:00:{offset:02}+00:00", turn.id, sequence)
                for offset, sequence in ((0, turn.requests[key]["sequence"]), (2, turn.approval_sequences[key]),
                                         (4, turn.effect_sequences[key]), (4 + seconds, result))
            ])
        return turn.id, result

    fast, _ = await record(1, 0)
    slow, receipt = await record(8, 2)
    foreign, _ = await record(20, 0, parent="neighbor")
    terminal = session()
    rows = dict(await status_rows(terminal, "tools run_command"))
    assert rows["run_command"] == "2 calls · 1 failed · 1 succeeded"
    assert rows["Effect to result"] == "2/2 measured · p50 1.00 s · p95 8.00 s · 9.00 s summed"
    assert rows["Approval wait"] == "2/2 measured · p50 2.00 s · p95 2.00 s · 4.00 s summed"
    assert rows["Approval · unattributed"] == "2 approved · 0 denied · 2/2 waits measured · 4.00 s summed"
    assert rows["Slowest call"] == f"8.00 s · /tools receipt {receipt} --turn {slow}"
    page = dict(await status_rows(terminal, "tools run_command --limit 1"))
    assert page["Older turns"] == f"/status tools run_command --limit 1 --before {slow}"
    with pytest.raises(ValueError, match="closed turn from this conversation"):
        await status_rows(terminal, f"tools --before {foreign}")

    cli = await asyncio.to_thread(CliRunner().invoke, app, ["tool-profile", "owner", "--before", slow])
    assert cli.exit_code == 0, cli.output
    assert "fixture-private" not in cli.output
    report = json.loads(cli.output)
    assert report["turns"] == [fast] and report["next_before"] is None
    assert report["tools"][0]["effect_to_result"]["p95_us"] == 1_000_000
    assert report["tools"][0]["approvals"] == {
        "unanswered_requests": 0,
        "by_source": {"unattributed": {
            "approved": 1, "denied": 0, "without_request": 0,
            "wait_us": {"boundaries": 1, "measured": 1, "sum_us": 2_000_000, "longest_us": 2_000_000},
        }},
    }


async def test_tool_profile_darwin_reopens_the_original_effect_and_distinguishes_recovery(tmp_path, monkeypatch):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter, contract_digest
    from wairu.sessions.tool_inventory_receipts import format_tool_receipt, read_tool_receipt
    from wairu.sessions.turn_comparison import read_tool_profile, read_turn_comparison, read_turn_usage_history

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    lite = CodingReceipts(journal, workspace, parent="owner")
    await lite.open_interactive(llmcore_session_id="owner")
    await lite.add("attempt.started", "0", step=0)
    await lite.add("attempt.settled", "0", step=0, calls=[
        {"id": "edit", "name": "patch_file", "arguments": {}},
    ])
    await lite.add("approval.requested", "0/edit", step=0, call_id="edit", tool="patch_file",
                   request_id="fixture", file=None)
    await lite.approval("edit", True, None)
    await lite.add_call("effect.started", 0, "edit", call_id="edit", proof=None)
    await lite.add_call("tool.result", 0, "edit", executed=True, result={
        "tool_name": "patch_file", "call_id": "edit", "success": True, "result": {},
    })
    await lite.add("turn.closed", "", response="Lite finished.")
    writer = JournalWriter(journal, workspace, "owner", INTERACTIVE_DARWIN_RECORDING)
    turn = DarwinRecording(writer)
    route = FlyDarwinRoute("deepseek", "review-darwin", "0" * 64)
    await turn.open({"prompt": "fixture-private", "darwin_config": {}}, route, None)

    async def checkpoint(**fields):
        await turn.checkpoint(session_id=turn.session_id, extra=fields)
        return writer.tail

    arguments = {"path": "fixture-private", "old_string": "old", "new_string": "fixture-private"}

    def review(decision, iteration):
        return {"act": {"action": {"name": "patch_file", "arguments": arguments}, "iteration": iteration},
                "decision": decision}

    def effect(identity, state):
        return {"id": identity * 32, "state": state, "tool": "patch_file", "version": 1,
                "signature": contract_digest({"tool": "patch_file", "arguments": arguments}),
                "workspace": workspace, "session": turn.session_id}

    requests = turn.model_attempts()
    number = await requests.begin("deepseek", route.model, instance="deepseek", phase="think")
    request = await checkpoint(pending_approval=review("waiting", 1))
    decision = await checkpoint(pending_approval=review("approved", 1))
    start = await checkpoint(pending_approval=None, darwin_effect=effect("a", "started"))
    original = await checkpoint(darwin_effect={**effect("a", "succeeded"), "evidence": {"text": "fixture-private"}})
    await requests.finish(number, {"outcome": "completed", "total_tokens": 0})
    await checkpoint(darwin_effect=effect("b", "started"))
    await checkpoint(darwin_effect=effect("b", "unknown"))
    copies = [effect("a", "succeeded"), effect("b", "failed")]
    recovered = await checkpoint(darwin_effect=None, darwin_recovered_effects=copies)
    repeated = await checkpoint(darwin_effect=None, darwin_recovered_effects=copies)
    await checkpoint(pending_approval=review("waiting", 2))
    await checkpoint(pending_approval=review("denied", 2))
    await checkpoint(pending_approval=None, darwin_model_attempts=None)
    await turn.complete({"response": "fixture-private"})
    with journal.transaction(write=True) as db:
        db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
            (f"2026-12-16T12:00:{seq:02}+00:00", writer.id, seq) for seq in range(1, writer.tail + 1)
        ])
        db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
            (f"2026-12-16T12:00:{offset:02}+00:00", lite.id, seq)
            for seq, offset in enumerate((0, 1, 3, 4, 7, 8, 12, 13), 1)
        ])

    report = read_tool_profile(journal, workspace, "owner", tool="patch_file", limit=1)
    assert report["turns"] == [writer.id] and report["turns_by_engine"] == {"darwin": 1}
    assert not report["unavailable_turns"]
    summary, = report["tools"]
    assert summary["calls"] == 3 and summary["outcomes"] == {"succeeded": 1, "failed": 1, "denied": 1}
    assert summary["approval_wait"]["measured"] == 2
    timing = summary["effect_to_result"]
    assert timing["paired"] == 2 and timing["measured"] == 1 and timing["sum_us"] == 1_000_000
    assert timing["slowest"] == {"elapsed_us": 1_000_000, "turn_id": writer.id, "receipt": original}
    rows = dict(await status_rows(session(), "tools patch_file --limit 1"))
    assert rows["Scope"] == "1 closed Darwin turn in this conversation"
    assert rows["Slowest call"] == f"1.00 s · /tools receipt {original} --turn {writer.id}"
    assert read_tool_profile(journal, workspace, "owner", before=writer.id)["turns"] == [lite.id]

    receipt = read_tool_receipt(journal, workspace, original, turn_id=writer.id[:8], parent="owner")
    assert read_tool_receipt(journal, workspace, original, parent="owner") == receipt
    assert receipt["receipts"] == {"approval_request": request, "approval_decision": decision,
                                    "effect_start": start, "result": original}
    assert receipt["effect"] == "a" * 32 and receipt["recovered"] is False and receipt["approval_granted"] is True
    assert "fixture-private" not in json.dumps(receipt) + json.dumps(report)
    assert "patch_file · succeeded · Darwin" in format_tool_receipt(receipt)
    recovered_receipt = read_tool_receipt(journal, workspace, recovered, turn_id=writer.id)
    assert recovered_receipt["state"] == "failed" and recovered_receipt["recovered"] is True
    assert "effect_to_result_us" not in recovered_receipt
    for boundary in (start, repeated):
        with pytest.raises(ValueError, match="not a tool result"):
            read_tool_receipt(journal, workspace, boundary, turn_id=writer.id)
    with pytest.raises(ValueError, match="No matching recorded turn"):
        read_tool_receipt(journal, workspace, original, turn_id=writer.id, parent="neighbor")
    with pytest.raises(ValueError, match="metadata only"):
        read_tool_receipt(journal, workspace, original, turn_id=writer.id, output=True)

    turn_usage = read_darwin_turn_usage(journal, workspace, writer.id)
    wall = turn_usage["wall_timing"]
    assert wall["covered_us"] == 6_000_000 and wall["cross_category_overlap_us"] == 2_000_000
    assert wall["categories"] == {
        "model_request": {"measured": 1, "unmeasured": 0, "open": 0, "wall_us": 5_000_000},
        "approval_wait": {"measured": 2, "unmeasured": 0, "open": 0, "wall_us": 2_000_000},
        "effect_to_result": {"measured": 1, "unmeasured": 1, "open": 0, "wall_us": 1_000_000},
    }
    history = read_turn_usage_history(journal, workspace, "owner")
    compare = read_turn_comparison(journal, workspace, (lite.id, writer.id), parent="owner")
    assert history["turns"] == [compare["right"], compare["left"]]
    metrics = compare["right"]["metrics"]
    assert metrics["covered_wall_us"] == {"value": 6_000_000, "measured": 4, "possible": 5}
    assert metrics["tool_wall_us"] == {"value": 1_000_000, "measured": 1, "possible": 2}
    assert compare["deltas"]["approval_wall_us"] == -1_000_000
    assert "covered_wall_us" not in compare["deltas"] and "tool_wall_us" not in compare["deltas"]
    rows = dict(await usage_rows(session(), "history"))
    assert "approvals 2.00 s (2/2)" in rows[writer.id] and "tool effects 1.00 s (1/2)" in rows[writer.id]
    rows = dict(await usage_rows(session(), f"compare {lite.id} {writer.id}"))
    assert rows["Approval wait wall time"] == "3.00 s (1/1) → 2.00 s (2/2) · -1.00 s"
    assert rows["Tool effect wall time"] == "4.00 s (1/1) → 1.00 s (1/2)"
    rows = dict(await usage_rows(session(), f"turn {writer.id}"))
    assert rows["Wall time by category"] == "requests 5.00 s · approvals 2.00 s · tool effects 1.00 s"
    assert rows["Wall timing gaps"] == "0 without an end receipt · 1 with unmeasurable bounds"


def test_approval_summary_preserves_unanswered_unmeasured_and_unattributed_decisions():
    from wairu.sessions.tool_inventory_receipts import approval_activity, approval_activity_rows

    grouped = approval_activity([
        {"receipts": {"approval_request": 1, "approval_decision": 2}, "approval_granted": True,
         "approval_source": "remembered-shell", "approval_wait_us": 20_000},
        {"receipts": {"approval_request": 3, "approval_decision": 4}, "approval_granted": False},
        {"receipts": {"approval_decision": 5}, "approval_granted": True},
        {"receipts": {"approval_request": 6}},
    ])
    assert grouped["by_source"]["unattributed"] == {
        "approved": 1, "denied": 1, "without_request": 1,
        "wait_us": {"boundaries": 1, "measured": 0, "sum_us": None, "longest_us": None},
    }
    assert dict(approval_activity_rows(grouped)) == {
        "Approval · remembered shell": "1 approved · 0 denied · 1/1 waits measured · 20.0 ms summed",
        "Approval · unattributed": "1 approved · 1 denied · 1 without a request receipt · 0/1 waits measured",
        "Unanswered approval requests": "1",
    }


async def test_recorded_usage_groups_requested_effort_on_the_same_serving_route(tmp_path, monkeypatch):
    from wairu.repl.usage_stats import format_attached_conversation_usage, recorded_conversation_usage_json
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_usage import read_recorded_conversation_usage

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)

    turns = {}
    for effort, output in [("high", 4), ("max", 12), (None, 3)]:
        turn = CodingReceipts(journal, workspace, parent="owner")
        turns[effort] = turn.id
        choice = {"provider": "gateway", "model": "org/model"}
        options = {**choice, "manual_route": True, "effort": effort} if effort else {}
        await turn.open_interactive(llmcore_session_id="attached", display_prompt="Review this", **choice, options=options)
        await turn.add("attempt.started", "0", step=0)
        await turn.add("attempt.settled", "0", step=0, text="Done", calls=[], model_usage={
            "version": 1, "source": "provider-reported", "fields": {
                "provider": "alpha", "configured_instance": "gateway", "model": "org/model", "prompt_tokens": 10,
                "completion_tokens": output, "reasoning_tokens": output - 1,
            },
        })
        await turn.add("turn.closed", "", response="Done")

    terminal = session(client=None, _record_coding_turns=True)
    rows = dict(await usage_rows(terminal, "recorded"))
    assert rows["Requested reasoning effort"] == "2/3 records with a pinned setting"
    assert rows["gateway:org/model"].startswith("3 records · 30 in / 19 out")
    assert rows["gateway:org/model · requested high"].startswith("1 record · 10 in / 4 out")
    assert rows["gateway:org/model · requested max"].startswith("1 record · 10 in / 12 out")
    assert "11 reasoning tokens (1/1 observed)" in rows["gateway:org/model · requested max"]
    assert rows["gateway:org/model · effort unrecorded"].startswith("1 record · 10 in / 3 out")
    assert dict(await usage_rows(terminal, "session"))["Requested reasoning effort"] == rows["Requested reasoning effort"]
    exact = dict(await usage_rows(terminal, f"turn {turns['max']}"))
    assert exact["gateway:org/model · requested max"] == rows["gateway:org/model · requested max"]

    report = recorded_conversation_usage_json(read_recorded_conversation_usage(journal, workspace, "owner"))
    [route] = report["routes"]
    assert route["output_tokens"] == report["model_steps"]["output_tokens"] == 19
    assert [(row["requested_effort"], row["output_tokens"], row["reasoning_tokens"])
            for row in report["requested_effort_routes"]] == [("high", 4, 3), ("max", 12, 11), (None, 3, 2)]
    assert "gateway:org/model · requested max · 10 in / 12 out" in format_attached_conversation_usage(report)

    damaged_store = journal.path.parent / "process-jobs" / "sessions.sqlite3"
    damaged_store.parent.mkdir()
    damaged_store.write_bytes(b"unreadable review store")
    unavailable = recorded_conversation_usage_json(read_recorded_conversation_usage(journal, workspace, "owner"))
    assert unavailable == {**report, "swarm_unavailable": True}


async def test_recorded_conversation_usage_survives_missing_store_and_route_switch(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.commands.session import app
    from wairu.cli.commands.turn import app as turn_app
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.recorded_provider import record_first_stream_text, record_provider_outcomes

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.session.default_journal", lambda: journal)
    monkeypatch.setattr("wairu.cli.commands.turn.default_journal", lambda: journal)

    async def add(parent, usage=None, *, directory=workspace, retry=False):
        turn = CodingReceipts(journal, directory, parent=parent)
        await turn.open_interactive(llmcore_session_id="original" if retry else "another", display_prompt="prompt")
        await turn.add("attempt.started", "0", step=0)
        if retry:
            await turn.add("attempt.not_sent", "0", step=0, required_input_tokens=100, available_input_tokens=80)
            await turn.add("attempt.started", "0/1", step=0)
        await turn.add("attempt.settled", "0", step=0, text="Done", calls=[],
                       **({"model_usage": usage} if usage is not None else {}))
        await turn.add("turn.closed", "", response="Done")
        return turn.id

    measured = {"version": 1, "source": "provider-reported", "fields": {
        "provider": "alpha", "model": "org/model", "configured_instance": "gateway", "prompt_tokens": 20,
        "completion_tokens": 4, "cached_tokens": 8, "reasoning_tokens": 0, "reported_cost_usd": 0.0,
    }}
    estimate = {"version": 1, "source": "locally estimated", "fields": {
        "provider": "beta", "model": "routed", "prompt_tokens": 7, "completion_tokens": 3, "reported_cost_usd": 0.01,
    }}
    retried = await add("owner", measured, retry=True)
    await add("owner", estimate)
    await add("owner")
    neighbor = await add("other", measured)
    await add("owner", measured, directory="/another-checkout")

    offline = dict(await usage_rows(session(client=None, _record_coding_turns=True), "session"))
    assert offline["Journaled conversation"] == "3/3 recorded coding turns verified in this workspace"
    assert offline["Model requests"] == "4 recorded · 3 settled · 1 not sent"
    assert offline["Recorded input / output"] == "27 / 7 tokens · 34 total"
    assert offline["Provider-reported subtotal"] == "24 tokens"
    assert offline["Journaled model steps"] == "3 records · 1 locally estimated, 1 provider-reported, 1 incomplete"
    assert offline["Provider-reported fees"] == "$0.010000 USD · 2/3 reported"
    assert "8 tokens · 1/3 records · 40.0%" in offline["Recorded cache read"]
    assert "Unavailable" in offline["Model-card estimate"]
    online = StoredUsage(chat=SimpleNamespace(messages=[assistant(provider="alpha", model="unbound-copy",
                                                                 prompt_tokens=300, completion_tokens=90)]))
    recorded = dict(await usage_rows(session(online), "recorded"))
    assert recorded["Recorded input / output"] == offline["Recorded input / output"] and online.session_reads == []
    saved = dict(await usage_rows(session(online), "session"))
    assert saved["Recorded input / output"] == "300 / 90 tokens · 390 total"

    result = CliRunner().invoke(app, ["usage", "owner"])
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)
    assert stats["model_requests"] == {"settled": 3, "not sent": 1}
    assert stats["model_steps"]["cache_read_known_input_tokens"] == 20
    assert stats["model_steps"]["incomplete_steps"] == 1
    by_route = {row["route"]: row for row in stats["routes"]}
    assert by_route["gateway/org/model"]["reported_fees_usd"] == 0
    assert by_route["Serving route unavailable"]["input_tokens"] is None

    routes = [{"instance": "gateway", "model": "org/model", "outcome": "returned", "status_code": 200}]
    _record(journal, workspace, retried, 4, {"step": 0, "attempt_sequence": 4, "observed_routes": 1, "routes": routes})
    ticks = iter((1_000_000_000, 1_600_000_000))
    monkeypatch.setattr("wairu.sessions.recorded_provider.monotonic_ns", lambda: next(ticks))
    writer = CodingReceipts(journal, workspace, retried, parent="owner")
    async with record_provider_outcomes(writer, 0, 4):
        record_first_stream_text()
        record_first_stream_text()
    cli = CliRunner().invoke(turn_app, ["attempts", retried, "--json", "--limit", "1"])
    assert cli.exit_code == 0, cli.output
    page = json.loads(cli.output)
    [latest] = page["requests"]
    assert page["through_seq"] == 6 and page["next_before"] == latest["request_sequence"] == 4
    assert latest["state"] == "settled" and latest["boundary_sequence"] == 5
    assert latest["provider_outcome"]["routes"] == routes
    rows = dict(await status_rows(session(client=None), f"attempts --turn {retried} --before {page['next_before']}"))
    assert rows["Step 1 · request #2"].startswith("not sent · receipt #3 · ")
    assert rows["Step 1 · request #2"].endswith(" to receipt")
    assert rows["Provider route"] == "No saved transport observation"
    command = f"turn {retried} --attempts"
    details = await usage_rows(session(client=None), f"{command} --limit 1")
    assert ("First streamed text", "600.0 ms from dispatch") in details
    assert ("Model usage", "20 in / 4 out · provider-reported · gateway:org/model") in details
    assert ("Cache read", "8 tokens") in details
    assert ("Reasoning", "0 tokens") in details
    assert ("Reported fee", "$0 USD") in details
    assert ("Older requests", "--before 4") in details
    previous = dict(await usage_rows(session(client=None), f"{command} --before 4"))
    assert previous["Step 1 · request #2"].startswith("not sent")
    assert previous["Model usage"] == "Unavailable" and "Reported fee" not in previous
    assert previous["First streamed text"] == "Unavailable"
    last = dict(await usage_rows(session(client=None), "last --attempts"))
    assert last["Model usage"] == "Unavailable"
    assert last["Recorded turn"].split()[0] != retried
    cli = CliRunner().invoke(turn_app, ["usage", retried, "--attempts", "--json"])
    assert cli.exit_code == 0, cli.output
    newest, oldest = json.loads(cli.output)["requests"]
    assert newest["usage"] == measured and newest["provider_outcome"]["routes"] == routes
    assert newest["first_stream_text_ns"] == 600_000_000 and oldest["first_stream_text_ns"] is None
    assert oldest["usage"] is None
    assert "usage" not in latest
    summary = await asyncio.to_thread(CliRunner().invoke, turn_app, ["usage", retried, "--json"])
    assert summary.exit_code == 0, summary.output
    assert json.loads(summary.stdout)["first_stream_text_timing"] == {
        "requests": 2, "measured": 1, "p50_ns": 600_000_000, "p95_ns": 600_000_000,
    }
    rows = dict(await usage_rows(session(client=None), f"turn {retried}"))
    assert rows["First streamed text"] == "p50 600.0 ms · p95 600.0 ms · 1/2 requests measured from dispatch"
    with pytest.raises(ValueError, match="Unknown recorded turn in this conversation"):
        await status_rows(session(client=None), f"attempts --turn {neighbor}")
    with pytest.raises(ValueError, match="Unknown recorded turn in this conversation"):
        await usage_rows(session(client=None), f"turn {neighbor} --attempts")


async def test_explicit_headless_inspection_and_completion_remain_scoped_to_the_checkout(tmp_path, monkeypatch):
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.recorded_provider import read_turn_attempts

    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)

    async def interactive(parent):
        turn = CodingReceipts(journal, workspace, parent=parent)
        await turn.open_interactive(llmcore_session_id=parent, display_prompt="Private interactive prompt",
                                    provider="deepseek", model="frontend")
        return turn

    current = await interactive("owner")
    other = await interactive("neighbor")
    foreign = CodingReceipts(journal, str(tmp_path / "other"))
    await foreign.add("turn.opened", "", version=2, prompt="Private foreign prompt")
    headless = CodingReceipts(journal, workspace)
    await headless.add("turn.opened", "", version=2, prompt="Private headless prompt")
    await headless.add("attempt.started", "0", step=0)
    await headless.add("attempt.settled", "0", step=0, text="Private result", calls=[], model_usage={
        "version": 1, "source": "provider-reported", "fields": {"provider": "openrouter", "model": "team/model",
                                                                  "prompt_tokens": 7, "completion_tokens": 3},
    })
    await headless.add("turn.closed", "", response="Private result")
    darwin = JournalWriter(journal, workspace, "owner", INTERACTIVE_DARWIN_RECORDING)
    await darwin.record("", "darwin.opened", {})
    headless_darwin = JournalWriter(journal, workspace, "", DARWIN_RECORDING)
    await headless_darwin.record("", "darwin.opened", {})
    hidden_darwin = JournalWriter(journal, workspace, "neighbor", INTERACTIVE_DARWIN_RECORDING)
    await hidden_darwin.record("", "darwin.opened", {})

    active = session(_record_coding_turns=True)
    summary = dict(await usage_rows(active, f"turn {headless.id}"))
    assert summary["Recorded headless turn"].startswith(headless.id)
    assert summary["Recorded input / output"] == "7 / 3 tokens · 10 total"
    assert "Private" not in str(summary)
    attempts = dict(await usage_rows(active, f"turn {headless.id} --attempts"))
    assert attempts["Model usage"] == "7 in / 3 out · provider-reported · openrouter:team/model"
    assert dict(await status_rows(active, f"attempts --turn {headless.id}"))["Recorded turn"].startswith(headless.id)
    assert dict(await usage_rows(active, "last"))["Last recorded turn"].startswith(current.id)

    complete = REPLCommandHandler(active).registry.complete
    assert complete("/usage turn ") == [
        (f"/usage turn {headless_darwin.id}", "Recorded Darwin headless turn"),
        (f"/usage turn {darwin.id}", "Recorded Darwin conversation turn"),
        (f"/usage turn {headless.id}", "Recorded headless turn"),
        (f"/usage turn {current.id}", "Recorded conversation turn"),
    ]
    assert complete(f"/status attempts --turn {darwin.id}") == []
    assert complete(f"/status attempts --turn {headless.id[:12]}") == [
        (f"/status attempts --turn {headless.id}", "Recorded headless turn"),
    ]
    unselected = SimpleNamespace(get_session_info=lambda: {})
    assert dict(await usage_rows(unselected, f"turn {headless.id}")) == summary
    with pytest.raises(ValueError, match="Unknown recorded turn in this conversation"):
        read_turn_attempts(journal, workspace, headless.id, parent="owner")
    for hidden in (other, foreign):
        for reader, args in ((usage_rows, f"turn {hidden.id}"), (status_rows, f"attempts --turn {hidden.id}")):
            with pytest.raises(ValueError, match="in this conversation or the workspace's headless journal"):
                await reader(active, args)


async def test_usage_keeps_the_live_slice_and_context_identity_when_storage_yields():
    tally = UsageTally()
    tally.begin_turn()
    tally.record_call(16, 4)
    current = session(tally=tally)

    class AdvancingStore(StoredUsage):
        async def get_session(self, session_id):
            if session_id == "attached":
                current._tool_dispatcher.session_id = "newly-attached"
                tally.begin_turn()
                tally.record_call(62, 12)
            return await super().get_session(session_id)

    current._llmcore = AdvancingStore(context=SimpleNamespace(
        provider="alpha", model="a", max_context_length=100, final_token_count=20,
    ))
    rows = dict(await usage_rows(current, activity=TerminalActivity("Working on a turn", True)))
    assert rows["Current turn · Lite"] == "in 16 / out 4 · 1 calls"
    assert rows["This run · input / output"] == "16 / 4 tokens"
    assert rows["Last context"] == "20/100 tokens (20%) · local estimate · alpha:a"


async def test_side_questions_contribute_to_run_totals_and_keep_main_turn_usage_intact():
    main = UsageTally()
    main.begin_turn()
    main.record_call(16, 4, cost_usd=0.001, route=UsageRoute("alpha", "main"))
    side = UsageTally()
    side.record_call(8, 2, cost_usd=0.003, route=UsageRoute("alpha", "side"))
    side.record_unmetered()
    saved = SimpleNamespace(messages=[assistant(provider="alpha", model="main", prompt_tokens=16, completion_tokens=4)])
    current = session(StoredUsage(saved), tally=main, _side_usage=side)

    run = dict(await usage_rows(current, "run"))
    assert run["This run · Lite calls"] == "2 (+1 unmetered)"
    assert run["This run · side questions"] == "10 tokens · 1 (+1 unmetered) calls"
    assert run["This run · input / output"] == "24 / 6 tokens"
    assert run["This run · estimate"].startswith("$0.0040 USD · 2/3 priced")
    assert "This run · alpha:side" in run
    assert run["This run · serving route coverage"] == "2/3 calls"
    assert not current._llmcore.session_reads

    last = dict(await usage_rows(current, "last"))
    assert last["Last turn · Lite"] == "in 16 / out 4 · 1 calls"
    assert "side" not in str(last)
    history = dict(await usage_rows(current, "session"))
    assert history["Recorded input / output"] == "16 / 4 tokens · 20 total"
    assert "This run · side questions" not in history
    status = dict(await status_rows(current))
    assert status["This run · Lite"] == "30 tokens · 2 (+1 unmetered) calls"
    assert status["This run · side questions"] == run["This run · side questions"]
    assert main.total_tokens == 20 and main.calls == main.turn_calls == 1


@pytest.mark.asyncio
async def test_status_shows_selected_and_saved_served_routes_and_recorded_runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chat = SimpleNamespace(messages=[assistant(provider="beta", configured_instance="fallback", model="known",
                                              reported_model="known-2026\x1b[test]")])
    details = SimpleNamespace(provider="beta", model="known", max_context_length=800, final_token_count=200,
                              tool_schema_tokens=40)

    async def pending():
        return "turn-42"

    async def plan():
        return {"state": "active"}

    current = session(StoredUsage(chat, context=details), intent={"effort": "high"}, _record_coding_turns=True,
                      _pending_recorded_turn=pending, _session_plan=plan, _recorded_budget="budget-1",
                      accepts_attached_prompts=True, active_persona=SimpleNamespace(name="review"),
                      _swarm=SimpleNamespace(enabled=True))
    current._tool_dispatcher.coding_loop = True
    current._tool_dispatcher.max_tool_rounds = 9
    rows = dict(await status_rows(current))
    assert rows["Wairu"]
    assert rows["Tool rounds per new turn"] == "9"
    assert rows["Workspace"] == str(tmp_path)
    assert rows["Model route"] == "next:choice"
    assert rows["Last saved chat route"] == "fallback:known · reported as known-2026�[test]"
    assert rows["Reasoning effort"] == "high"
    assert rows["Recorded turns"] == "On"
    assert rows["Attached conversation"] == "attached"
    assert rows["Plan"] == "active"
    assert rows["Swarm"] == "On"
    assert rows["Spending budget"] == "budget-1"
    assert rows["Pending recorded turn"] == "turn-42"
    assert rows["Last context"] == "240/800 tokens (30%) · local estimate · beta:known"


@pytest.mark.asyncio
async def test_status_and_run_usage_keep_swarm_and_conversation_balances_separate(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    ledger = BudgetLedger(default_journal(), str(tmp_path))
    conversation = ledger.create(1_000_000, 250)
    review = ledger.create(2_000_000, 250)
    swarm = SimpleNamespace(enabled=True, budget_id=review)
    current = session(_swarm=swarm, _recorded_budget=conversation)

    for report in (await status_rows(current), await usage_rows(current, "run")):
        rows = dict(report)
        assert rows["Background swarm budget"] == review
        assert rows["Workspace spending · USD"].startswith("$0.001 available")
        assert rows["Swarm workspace spending · USD"].startswith("$0.002 available")

    swarm.budget_id = conversation
    assert "Swarm workspace spending · USD" not in dict(await usage_rows(current, "run"))
    swarm.budget_id = review
    swarm.enabled = False
    assert "Background swarm budget" not in dict(await status_rows(current))


@pytest.mark.asyncio
async def test_stats_are_safe_without_live_or_saved_usage():
    current = session()
    rows = dict(await usage_rows(current))
    assert rows["Saved conversation"] == "No persisted call usage available"
    assert rows["Last context"] == "Unavailable in this process"
    assert not any("USD" in value for value in rows.values())
    with pytest.raises(ValueError, match=r"/usage .*session\|run\|last"):
        await usage_rows(current, "--world")
    with pytest.raises(ValueError, match=r"/status"):
        await status_rows(current, "extra")


async def test_probe_usage_keeps_reported_directional_counts_across_interruption():
    from wairu.repl.provider_check import ProviderProbeUsage

    usage = ProviderProbeUsage()
    chat = UsageTally()
    chat.begin_turn()
    chat.record_call(100, 20)
    current = session(tally=chat, _provider_probe_usage=usage)
    entered = asyncio.Event()

    async def reply(messages, **options):
        if messages == "feedback":
            entered.set()
            await asyncio.Event().wait()
        if messages == "proposal":
            return {"usage": {"prompt_tokens": 0, "total_tokens": 9}}
        return {"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}

    instance = SimpleNamespace(chat_completion=reply)
    tariff = SimpleNamespace(estimate_cost=lambda **_: SimpleNamespace(
        pricing_source="model_card", currency="USD", total_cost=0.01,
    ))
    route = UsageRoute("openai", "org/tools", "gateway")
    other = UsageRoute("openai", "org/chat", "gateway")
    await usage.request(instance, route, tariff, "proposal")
    feedback = asyncio.create_task(usage.request(instance, route, tariff, "feedback"))
    await entered.wait()
    feedback.cancel()
    with pytest.raises(asyncio.CancelledError):
        await feedback
    await usage.request(instance, other, tariff, "chat")

    rows = dict(await usage_rows(current, "run"))
    assert rows["This run · input / output"] == "100 / 20 tokens"
    assert rows["This run · provider probes"] == "3 requests attempted · 2 returned · 1 interrupted"
    assert rows["This run · provider probes · tokens"] == (
        "input 20 (2/3 reported) · output 5 (1/3 reported) · total 34 (2/3 reported)"
    )
    assert rows["Probe · gateway:org/tools"] == (
        "input 0 (1/2 reported) · output unavailable (0/2 reported) · total 9 (1/2 reported) · Unavailable"
    )
    assert "$0.01" in rows["This run · provider probes · estimate"]
    assert "1/3 priced" in rows["This run · provider probes · estimate"]
    assert not any("probe" in label for label, _ in await usage_rows(current, "last"))
    assert not any("probe" in label for label, _ in await usage_rows(current, "session"))


@pytest.mark.asyncio
async def test_saved_context_is_bound_to_the_current_conversation_and_its_history(tmp_path, monkeypatch):
    from wairu.sessions.context_observation import context_observation
    from wairu.sessions.journal import default_journal

    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    journal = default_journal()
    details = SimpleNamespace(
        provider="adapter", model="org/model", max_context_length=800, final_token_count=200,
        tool_schema_tokens=40, reserved_response_tokens=100, safety_margin_tokens=10,
        context_truncation_applied=True, prepared_messages=["private"],
    )
    observation = context_observation(
        details, {"provider": "adapter", "model": "org/model", "configured_instance": "desk"},
    )
    assert "private" not in str(observation)

    def record(stream, *, parent="owner", saved_id="attached", location=workspace, archived=False, count=200):
        scope = {"stream": stream, "workspace": str(location), "parent": parent, "category": "coding"}
        journal.append(**scope, expected_tail=0, command="open", kind="turn.opened",
                       body={"parent_session": parent, "llmcore_session_id": saved_id})
        journal.append(**scope, expected_tail=1, command="settled", kind="attempt.settled",
                       body={"context_observation": {**observation, "final_token_count": count}})
        if archived:
            journal.append(**scope, expected_tail=2, command="archive", kind="turn.archived", body={})

    record("older", count=100)
    record("correct")
    record("different-owner", parent="someone-else", count=300)
    record("different-history", saved_id="discarded", count=350)
    record("different-workspace", location=tmp_path, count=400)
    record("archived", archived=True, count=450)

    current = session(StoredUsage())
    for rows in (await status_rows(current), await usage_rows(current, "session")):
        assert dict(rows)["Last context"] == "240/800 tokens (30%) · recorded estimate · desk:org/model"


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_repl_darwin_turn_persists_phase_usage_for_session_view(tmp_path, monkeypatch, interrupted):
    from wairu.repl.session import REPLSession
    from wairu.sessions import darwin_stream

    class Agents(StoredUsage):
        async def record_agent_usage(self, session_id, records):
            self.recorded = records
            self.sessions[session_id] = SimpleNamespace(metadata={
                "interactions": [{**record, "source": "darwin"} for record in records],
            })

    async def drive(*args, agent_state, **kwargs):
        phase = SimpleNamespace(provider="alpha", model="a", prompt_tokens=40, completion_tokens=5,
                                cached_tokens=20, cache_write_tokens=8)
        agent_state.iterations.append(SimpleNamespace(
            think_output=SimpleNamespace(usage=phase), completed_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        ))
        if interrupted:
            raise RuntimeError("stream lost after a billed phase")
        agent_state.final_answer = "settled"
        yield {"is_final": True}

    monkeypatch.setattr(darwin_stream, "stream_cognitive_updates", drive)
    monkeypatch.setattr("wairu.repl.session.format_darwin_stream_line", lambda update: "")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    instance = REPLSession(session_id="owner", engine="darwin", enable_tui=False)
    client = instance._llmcore = Agents()
    reply = await instance._run_darwin_turn("work", object())
    assert reply == (darwin_stream.DARWIN_INTERRUPTED_MESSAGE if interrupted else "settled")
    assert client.recorded[0]["timestamp"] == "2026-08-01T00:00:00+00:00"
    rows = dict(await usage_rows(session(client), "session"))
    assert rows["Saved Darwin attempts"] == "1 record · 1 Darwin phase"
    assert rows["Recorded cache read"] == "20 tokens · 1/1 records · 50.0% of input where known"
    assert rows["Recorded cache write"] == "8 tokens · 1/1 records"
    last = dict(await usage_rows(instance, "last"))
    assert "in 40 / out 5" in last["Last turn · Darwin"]
    assert "20 tokens" in last["Last turn · cache read"]
    assert "45 tokens · 1 attempts" in dict(await status_rows(instance))["This run · Darwin"]
    assert "phase usage" in dict(await usage_rows(instance, "last --attempts"))["#1"]
    assert "Last turn · Lite" not in last
    client.sessions["repl-darwin-owner"].metadata["interactions"].append(
        {"source": "darwin", "provider": "alpha", "model": "a",
         "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )
    retry = dict(await usage_rows(instance, "session"))
    assert retry["Saved Darwin attempts"] == "2 records · 1 Darwin phase, 1 incomplete"
    assert retry["Recorded input / output"] == rows["Recorded input / output"]
    client.sessions["repl-darwin-owner"].metadata["interactions"][0]["reported_cost_usd"] = 0.003
    fees = dict(await usage_rows(instance, "session"))["Provider-reported fees"]
    assert fees == "$0.003000 USD · 1/2 reported"


async def test_darwin_attempt_usage_pages_failures_and_keeps_serving_instance(tmp_path, monkeypatch):
    from wairu.repl.session import REPLSession
    from wairu.sessions import darwin_stream
    from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS, save_darwin_attempt
    from wairu.sessions.journal import JournalWriter, default_journal

    async def drive(*args, agent_state, usage, **kwargs):
        usage.observe("deepseek", "deepseek-v4-flash", None, instance="desk", phase="think",
                      failure=TimeoutError("private transport diagnostics"), elapsed_ns=120_000_000)
        usage.observe("deepseek", "deepseek-v4-flash", {"usage": {
            "prompt_tokens": 11, "completion_tokens": 3, "cost": 0.003, "currency": "USD",
        }}, instance="desk", phase="think", elapsed_ns=50_000_000)
        agent_state.final_answer = "settled"
        yield {"is_final": True}

    monkeypatch.setattr(darwin_stream, "stream_cognitive_updates", drive)
    monkeypatch.setattr("wairu.repl.session.format_darwin_stream_line", lambda update: "")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    instance = REPLSession(session_id="owner", engine="darwin", enable_tui=False)
    assert await instance._run_darwin_turn("work", object()) == "settled"
    first = dict(await usage_rows(instance, "last --attempts --limit 1"))
    assert "desk:deepseek-v4-flash · THINK · completed" in first["#2"]
    assert "11 in / 3 out" in first["#2"]
    assert "USD provider fee" in first["#2"]
    assert "#1" not in first
    second = dict(await usage_rows(instance, first["Older attempts"].removeprefix("/usage ")))
    assert "desk:deepseek-v4-flash · THINK · failed" in second["#1"]
    assert "120.0 ms" in second["#1"] and "usage unavailable" in second["#1"]
    assert "Model request timed out" in second["#1"] and "private transport diagnostics" not in second["#1"]
    run = dict(await usage_rows(instance, "run"))
    assert "1 (+1 unmetered)" in run["This run · Darwin attempts"]
    assert "11 in / 3 out" in run["This run · Darwin · desk:deepseek-v4-flash"]
    reopened = REPLSession(session_id="owner", engine="darwin", enable_tui=False)
    saved = dict(await usage_rows(reopened, "last --attempts --limit 1"))
    assert saved["#2"] == first["#2"]
    turn_id = saved["Darwin · saved turn"].split()[0]
    older = dict(await usage_rows(reopened, saved["Older attempts"].removeprefix("/usage ")))
    assert older["#1"] == second["#1"]

    assert dict(await status_rows(reopened))["Last saved Darwin attempt"] == first["#2"]
    workspace = dict(await usage_rows(reopened, "workspace"))
    assert "$0.003000 USD" in workspace["Workspace Darwin fees"]
    later = JournalWriter(default_journal(), str(tmp_path), "owner", DARWIN_ATTEMPTS)
    await save_darwin_attempt(later, 1, {
        "provider": "deepseek", "configured_instance": "desk", "model": "deepseek-v4-flash",
        "outcome": "completed", "elapsed_ns": 90_000_000,
    })
    await save_darwin_attempt(later, 2, {
        "provider": "deepseek", "configured_instance": "alternate", "model": "deepseek-v4-flash",
        "outcome": "interrupted",
    })
    lite = REPLSession(session_id="owner", engine="lite", enable_tui=False)
    attempts = dict(await status_rows(lite, "attempts DESK --darwin --limit 2"))
    assert list(attempts) == [f"Darwin {later.id} · attempt #1", f"Darwin {turn_id} · attempt #2"]
    assert attempts[f"Darwin {turn_id} · attempt #2"].startswith(first["#2"] + " · recorded ")
    latency = dict(await status_rows(reopened, "latency desk"))
    assert "provider call duration" in latency["Sample"]
    assert latency["Saved Darwin · desk:deepseek-v4-flash"] == (
        "2/3 returned · 1 failed · p50 0.050s · p95 0.090s · 2/2 returns timed"
    )
    wrong_parent = REPLSession(session_id="different", engine="darwin", enable_tui=False)
    assert "No observed outcomes" in dict(await status_rows(wrong_parent, "attempts"))["Saved Darwin history"]

    foreign = tmp_path / "different-workspace"
    foreign.mkdir()
    monkeypatch.chdir(foreign)
    with pytest.raises(ValueError, match="Unknown saved Darwin turn"):
        await usage_rows(reopened, f"darwin {turn_id}")
    assert "No observed outcomes" in dict(await status_rows(reopened, "attempts"))["Saved Darwin history"]
