"""Read the fee for a trace-bound generation without making a model request."""

import json
import zlib
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.integration.test_repl_account_balance import intercept_requests
from tests.integration.test_shared_spending import cli
from wairu.cli.main import app
from wairu.sessions.trace import TraceRecorder, inspect_trace_command
from wairu.sessions.trace_generation import _generation_from_body


def _event(identifier):
    return ("data: " + json.dumps({"id": identifier, "object": "chat.completion.chunk",
                                   "choices": [{"delta": {"content": "private response text"}}]}) + "\n\n").encode()


def _write_capture(path, data):
    recorder = TraceRecorder(path, provider_attempts=True, trace_http_bodies=5)
    scope = {"attempt": 1, "provider_request": "a" * 32, "provider_attempt": "b" * 32}
    provider = {**scope, "route_ordinal": 1, "streaming": True, "dropped_before": 0,
                "provider": "openrouter", "configured_instance": "router-lab", "model": "team/model"}
    try:
        recorder._event("provider.observation", **provider, phase="adapter_entered", observation_sequence=1,
                        observed_ns=0, http_observation="enabled")
        for ordinal, (exchange, phase, fields) in enumerate((
            (1, "request", {"endpoint": "chat_completions", "byte_count": 128, "fragments": 1}),
            (1, "headers", {"status_code": 200, "response_mode": "raw_stream"}),
            (1, "end", {"outcome": "closed", "byte_count": len(data), "fragments": 1}),
            (2, "request", {"endpoint": "chat_completions", "byte_count": 128, "fragments": 1}),
        ), 1):
            recorder._event("provider.transport", **scope, **fields, exchange=exchange, http_phase=phase,
                            http_sequence=ordinal, http_elapsed_ns=ordinal, http_dropped_before=0)
        fragments = recorder._http_bodies
        for offset, chunk, outcome in ((0, data, None), (len(data), None, "closed")):
            fragments.submit(SimpleNamespace(attempt_id=scope["provider_attempt"], exchange=1,
                                             direction="response", offset=offset, data=chunk, outcome=outcome))
        recorder._event("provider.observation", **provider, phase="finished", observation_sequence=2, observed_ns=5,
                        outcome="cancelled")
    finally:
        recorder.close(130)
    # The lookup tests need a published body. Closing the recorder only waits a bounded time.
    fragments._thread.join(timeout=15)
    assert not fragments._thread.is_alive()


@pytest.fixture
def write_capture(monkeypatch):
    monkeypatch.setattr("wairu.sessions.trace_body_reaper.ensure_reaper", lambda _root: None)
    return _write_capture


def test_generation_lookup_reads_only_the_fee_for_one_retained_exchange(tmp_path, monkeypatch, write_capture):
    pytest.importorskip("llmcore.providers.openrouter_generation")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    key = "fixture-only-account-key"
    monkeypatch.setenv("WAIRU_FIXTURE_GENERATION_KEY", key)
    identifier = "gen-fixture-123"
    profile_text = '[providers.router-lab]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_GENERATION_KEY"\n'
    profile = tmp_path / "profile.toml"
    profile.write_text(profile_text)
    path = tmp_path / "private trace.jsonl"
    write_capture(path, _event(identifier) + b'data: {"id":"partial-tail')
    requests = []
    status = 200

    def respond(request):
        requests.append((request.method, str(request.url), request.headers.get("Authorization")))
        return status, {"data": {"id": identifier, "model": "team/model-dated", "provider_name": "Fixture host",
                                 "total_cost": 0.0001234567, "native_tokens_prompt": 80, "native_tokens_completion": 0,
                                 "is_byok": False, "cancelled": True, "private": "unrelated account data"}}

    intercept_requests(monkeypatch, respond)
    command = ["--config", str(profile), "trace", "generation", str(path)]
    local = cli([*command, "1.1"])
    assert (local["state"], local["body_state"], local["instance"]) == ("generation_observed", "prefix", "router-lab")
    assert "generation observed" in inspect_trace_command(f'generation "{path}" 1.1')
    assert cli([*command, "1.2", "router-lab"])["state"] == "unsealed"
    assert CliRunner().invoke(app, [*command, "1.1", "other"]).exit_code == 2
    profile.write_text(profile_text + 'base_url="https://gateway.invalid/v1"\n')
    assert CliRunner().invoke(app, [*command, "1.1", "router-lab"]).exit_code == 2
    assert requests == []

    profile.write_text(profile_text)
    reported = cli([*command, "1.1", "router-lab"])
    assert reported["state"] == "reported"
    assert reported["usage"] == {"model": "team/model-dated", "serving_provider": "Fixture host", "fee_usd": "0.0001234567",
                                 "native_input_tokens": 80, "native_output_tokens": 0, "byok": False, "cancelled": True}
    assert requests == [("GET", f"https://openrouter.ai/api/v1/generation?id={identifier}", f"Bearer {key}")]
    assert all(private not in json.dumps(reported) + json.dumps(local)
               for private in (identifier, key, "private response text", "unrelated account data"))
    status = 404
    missing = cli([*command, "1.1", "router-lab"])
    assert missing["state"] == "generation_unavailable" and "usage" not in missing
    moments = iter([local["expires_at"] - 1, local["expires_at"]])
    monkeypatch.setattr("wairu.sessions.trace_generation.time", SimpleNamespace(time=lambda: next(moments)))
    assert cli([*command, "1.1", "router-lab"])["state"] == "expired"
    assert len(requests) == 2


@pytest.mark.parametrize(("body", "expected"), [
    (_event("gen-original") + _event("gen-conflict"), "ambiguous_generation"),
    (b'data: {"object":"chat.completion.chunk","id":"gen-truncated"}', "generation_unobserved"),
    (b'data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"gen-nested"}}]}\n\n',
     "generation_unobserved"),
])
def test_generation_identity_requires_a_consistent_complete_protocol_frame(body, expected):
    pytest.importorskip("llmcore.providers.openrouter_generation")
    assert _generation_from_body({"state": "prefix"}, body) == (expected, None)


def test_generation_identity_recovers_from_complete_events_in_a_gzip_prefix():
    pytest.importorskip("llmcore.providers.openrouter_generation")
    compressor = zlib.compressobj(wbits=31)
    data = compressor.compress(_event("gen-original") + b'data: {"id":"gen-unsent')
    data += compressor.flush(zlib.Z_SYNC_FLUSH)
    assert _generation_from_body({"state": "prefix", "content_encoding": "gzip"}, data) == (
        "generation_observed", "gen-original",
    )
    assert _generation_from_body({"state": "complete", "content_encoding": "gzip"}, data) == (
        "unreadable_response", None,
    )


def test_buffered_generation_identity_requires_a_complete_chat_completion():
    pytest.importorskip("llmcore.providers.openrouter_generation")
    body = b'{"object":"chat.completion","id":"gen-buffered","choices":[]}'
    assert _generation_from_body({"state": "complete"}, body) == ("generation_observed", "gen-buffered")
    assert _generation_from_body({"state": "prefix"}, body) == ("generation_unobserved", None)


def test_reconcile_a_historical_hold_from_a_retained_exchange(tmp_path, monkeypatch, write_capture):
    from decimal import Decimal

    from llmcore.providers.openrouter_endpoint_prices import OpenRouterEndpointPrice
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote

    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAIRU_FIXTURE_GENERATION_KEY", "fixture-only-account-key")
    profile = tmp_path / "profile.toml"
    profile.write_text('[providers.router-lab]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_GENERATION_KEY"\n')
    journal = default_journal()
    ledger = BudgetLedger(journal, str(tmp_path))
    budget = ledger.create(100_000, 16)
    endpoint = OpenRouterEndpointPrice(
        "team/model", "fixture/fp4", "Fixture", 256, 32, ("max_tokens",),
        (("prompt", Decimal("0.0000000356")), ("completion", Decimal("0.0000000815"))),
    )
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 16, configured_instance="router-lab")
    attempt, owner, generation = "fixture-attempt", "council/fixture", "gen-legacy-paid"
    ledger.reserve(budget, owner, attempt, quote, dispatch=True)
    ledger.bind_openrouter_generation(budget, owner, attempt, generation)
    with journal.transaction(write=True) as db:
        db.execute("DROP TABLE openrouter_pending_charges")

    path, mismatch = tmp_path / "retained.jsonl", tmp_path / "wrong.jsonl"
    write_capture(path, _event(generation))
    write_capture(mismatch, _event("gen-different"))
    requests = []

    def respond(request):
        requests.append((request.method, request.url.path))
        assert request.method == "GET" and request.url.params["id"] == generation
        return 200, {"data": {"id": generation, "model": endpoint.model, "provider_name": "Fixture",
                             "total_cost": 0.0000003564, "is_byok": False, "cancelled": False,
                             "native_tokens_prompt": 10, "native_tokens_completion": 3}}

    intercept_requests(monkeypatch, respond)
    command = ["--config", str(profile), "budget", "reconcile", budget, attempt]
    assert CliRunner().invoke(app, command).exit_code == 2
    rejected = CliRunner().invoke(app, [*command, "--capture", str(mismatch), "--exchange", "1.1"])
    assert rejected.exit_code == 2 and requests == []
    assert ledger.status(budget)["held"] == quote.ceiling_nusd
    result = cli([*command, "--capture", str(path), "--exchange", "1.1"])
    assert result["attempt"]["settled"] == 357 and generation not in json.dumps(result)
    assert requests == [("GET", "/api/v1/generation")] and ledger.status(budget)["held"] == 0


def test_reconcile_budget_checks_each_bound_hold_once_and_preserves_other_holds(tmp_path, monkeypatch):
    from decimal import Decimal

    from llmcore.providers.openrouter_endpoint_prices import OpenRouterEndpointPrice
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote

    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    key = "fixture-only-account-key"
    monkeypatch.setenv("WAIRU_FIXTURE_GENERATION_KEY", key)
    profile = tmp_path / "profile.toml"
    profile.write_text('[providers.router-lab]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_GENERATION_KEY"\n')
    journal = default_journal()
    ledger = BudgetLedger(journal, str(tmp_path))
    budget = ledger.create(100_000, 16)
    endpoint = OpenRouterEndpointPrice(
        "team/model", "fixture/fp4", "Fixture", 256, 32, ("max_tokens",),
        (("prompt", Decimal("0.0000000356")), ("completion", Decimal("0.0000000815"))),
    )
    quote = OpenRouterTextQuote.from_catalog([endpoint], endpoint.model, endpoint.tag, 16, configured_instance="router-lab")
    owner = "coding/fixture"
    generation_ids = {"pending": "gen-still-private", "ready": "gen-already-published", "legacy": "gen-trace-only"}
    for attempt in ("pending", "ready", "legacy", "unbound", "in-flight"):
        ledger.reserve(budget, owner, attempt, quote, dispatch=True)
        if generation := generation_ids.get(attempt):
            ledger.bind_openrouter_generation(budget, owner, attempt, generation)
        elif attempt == "unbound":
            ledger.finish(budget, owner, attempt, None, None)
    with journal.transaction(write=True) as db:
        db.execute("DELETE FROM openrouter_pending_charges WHERE budget=? AND attempt='legacy'", (budget,))

    requests = []
    pending_status = 404

    def respond(request):
        generation = request.url.params["id"]
        requests.append(generation)
        assert request.method == "GET" and request.url.path == "/api/v1/generation"
        if generation == generation_ids["pending"] and pending_status != 200:
            return pending_status, {"error": {"message": "not published"}}
        return 200, {"data": {"id": generation, "model": endpoint.model, "provider_name": "Fixture",
                             "total_cost": 0.0000003564, "is_byok": False, "cancelled": False,
                             "native_tokens_prompt": 10, "native_tokens_completion": 3}}

    intercept_requests(monkeypatch, respond)
    command = ["--config", str(profile), "budget", "reconcile", budget]
    assert CliRunner().invoke(app, [*command, "--capture", str(profile), "--exchange", "1.1"]).exit_code == 2
    result = cli(command)
    assert {row["id"]: row["outcome"] for row in result["attempts"]} == {
        "pending": "pending", "ready": "settled", "legacy": "trace_required", "unbound": "unbound",
    }
    assert result["held"] == 4 * quote.ceiling_nusd and result["settled"] == 357
    assert requests == [generation_ids["pending"], generation_ids["ready"]]
    assert all(private not in json.dumps(result) for private in (key, *generation_ids.values()))

    pending_status = 200
    resumed = cli(command)
    assert resumed["held"] == 3 * quote.ceiling_nusd and resumed["settled"] == 714
    assert all(row["id"] != "ready" for row in resumed["attempts"])
    assert requests == [generation_ids["pending"], generation_ids["ready"], generation_ids["pending"]]
