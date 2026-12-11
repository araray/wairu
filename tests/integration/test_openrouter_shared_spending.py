"""Exercise public quotes and managed generation receipts through Wairu's budget ledger."""

import json

import pytest
from typer.testing import CliRunner

from tests.integration.test_repl_account_balance import intercept_requests
from wairu.cli.main import app
from wairu.credentials import open_provider_instance
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger

MODEL, ENDPOINT, PROVIDER = "vendor/model", "vendor/fp4", "Vendor FP4"


@pytest.fixture
def managed(tmp_path, monkeypatch):
    pytest.importorskip("llmcore.providers.openrouter_spending")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAIRU_FIXTURE_MANAGED_KEY", "synthetic-account-key")
    requests = []
    generation_data = {"model": MODEL, "provider_name": PROVIDER, "total_cost": 0.0000003564,
                       "is_byok": False, "cancelled": False, "native_tokens_prompt": 10, "native_tokens_completion": 3}
    endpoint_data = {"tag": ENDPOINT, "model_id": MODEL, "provider_name": PROVIDER, "context_length": 256,
                     "max_completion_tokens": 32, "supported_parameters": ["max_tokens"],
                     "pricing": {"prompt": "0.0000000356", "completion": "0.0000000815"}}

    def respond(request):
        requests.append(str(request.url))
        assert request.method == "GET" and request.content == b""
        if request.url.path == f"/api/v1/model/{MODEL}":
            assert "Authorization" not in request.headers
            return 200, {"data": {"id": MODEL, "canonical_slug": f"{MODEL}-20260826"}}
        if request.url.path == f"/api/v1/models/{MODEL}/endpoints":
            assert "Authorization" not in request.headers
            return 200, {"data": {"id": MODEL, "endpoints": [endpoint_data]}}
        assert request.url.path == "/api/v1/generation"
        assert request.headers["Authorization"] == "Bearer synthetic-account-key"
        return 200, {"data": {**generation_data, "id": request.url.params["id"]}}

    intercept_requests(monkeypatch, respond)
    return requests, generation_data, endpoint_data


def test_budget_quote_can_check_one_endpoint_without_admitting_spend(managed):
    requests, _, endpoint = managed
    runner = CliRunner()
    created = runner.invoke(app, ["budget", "create", "--usd", "0.00001", "--max-output-tokens", "16"])
    budget = json.loads(created.output)["budget_id"]
    command = ["budget", "quote", budget, f"openrouter:{MODEL}", "--endpoint", ENDPOINT]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["quote_source"] == "openrouter_public_catalog" and not report["fits_available_funds"]
    assert report["quote"]["endpoint"] == ENDPOINT and report["ceiling"] == 10_528
    assert report["quote"]["canonical_model"] == f"{MODEL}-20260826"
    assert report["quote"]["input_nusd"] == 36 and report["quote"]["output_nusd"] == 82
    endpoint["pricing"]["request"] = "0.001"
    rejected = runner.invoke(app, command)
    diagnostic = " ".join(rejected.output.replace("│", " ").split())
    assert rejected.exit_code == 2 and "unsupported request or reasoning fee" in diagnostic
    status = runner.invoke(app, ["budget", "show", budget, "--attempts"])
    assert json.loads(status.output)["attempts"] == [] and len(requests) == 4


def test_budget_quote_uses_the_selected_openrouter_instances_native_tool_endpoint(tmp_path, managed):
    requests, _, endpoint = managed
    config = tmp_path / "quote.toml"
    config.write_text(f'[providers.router-fixture]\ntype="openrouter"\nguarded_endpoint="{ENDPOINT}"\n')
    runner = CliRunner()
    created = runner.invoke(app, ["budget", "create", "--usd", "0.01", "--max-output-tokens", "16"])
    budget = json.loads(created.output)["budget_id"]
    command = ["--config", str(config), "budget", "quote", budget]
    endpoint["supported_parameters"].append("tools")
    for selector in (f"router-fixture:{MODEL}", f"router-fixture/{MODEL}"):
        result = runner.invoke(app, [*command, selector])
        assert result.exit_code == 0, result.output
        quote = json.loads(result.stdout)["quote"]
        assert (quote["configured_instance"], quote["model"], quote["endpoint"]) == ("router-fixture", MODEL, ENDPOINT)
        assert quote["local_tools"] is True

    endpoint["supported_parameters"].remove("tools")
    rejected = runner.invoke(app, [*command, f"router-fixture:{MODEL}"])
    assert rejected.exit_code == 2
    assert "does not advertise local function tools" in " ".join(rejected.output.replace("│", "").split())
    status = runner.invoke(app, ["budget", "show", budget, "--attempts"])
    assert json.loads(status.stdout)["attempts"] == [] and len(requests) == 6


async def test_managed_generation_settlement_reopens_the_bound_attempt(tmp_path, managed):
    from llmcore.providers.openrouter_endpoint_prices import read_endpoint_prices
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote

    requests, data, _ = managed
    journal = tmp_path / "journal"
    ledger = BudgetLedger(SessionJournal(journal), str(tmp_path))
    budget = ledger.create(100_000, 16)
    owner = "council/fixture"
    quote = OpenRouterTextQuote.from_catalog(await read_endpoint_prices(MODEL), MODEL, ENDPOINT, 16,
                                            configured_instance="router-fixture")
    guard = ledger.bind(budget, owner)
    await guard.admit("vote", quote)
    generation = await guard.bind_openrouter_generation("vote", "gen-fixture-vote")
    ledger = BudgetLedger(SessionJournal(journal), str(tmp_path))
    guard = ledger.bind(budget, owner)
    assert ledger.status(budget)["holds"]["unknown"]["ceiling"] == 10_528
    assert await guard.bind_openrouter_generation("vote", "gen-fixture-vote") == generation
    with pytest.raises(ValueError, match="different recorded generation"):
        await guard.bind_openrouter_generation("vote", "gen-other")
    with pytest.raises(ValueError, match="requires its verified charge"):
        await guard.finish("vote", usage={"prompt_tokens": 10, "completion_tokens": 3}, model=MODEL)
    await guard.finish("vote", usage=None, model=None)
    assert ledger.status(budget)["held"] == quote.ceiling_nusd

    await guard.admit("second", quote)
    with pytest.raises(ValueError, match="belongs to another"):
        await guard.bind_openrouter_generation("second", "gen-fixture-vote")
    settings = {"type": "openrouter", "api_key_env_var": "WAIRU_FIXTURE_MANAGED_KEY"}
    async with open_provider_instance("router-fixture", settings) as client:
        data["is_byok"] = True
        byok = await client.get_generation_usage("gen-fixture-vote")
        with pytest.raises(ValueError, match="did not confirm"):
            await guard.finish("vote", usage=None, model=None, charge=byok)
        data["is_byok"] = False
        wrong = await client.get_generation_usage("gen-other")
        with pytest.raises(ValueError, match="did not confirm"):
            await guard.finish("vote", usage=None, model=None, charge=wrong)
        charge = await client.get_generation_usage("gen-fixture-vote")
        for _ in range(2):
            await guard.finish("vote", usage=None, model=None, charge=charge)
        balance = ledger.status(budget, attempts=True)
        assert balance["settled"] == 357 and balance["held"] == 10_528
        receipt = balance["attempts"][0]["receipt"]
        assert receipt["reported_fee_usd"] == "0.0000003564" and receipt["openrouter_generation_sha256"] == generation
        assert "gen-fixture-vote" not in json.dumps(balance)
        proof = {"attempt": "vote", "model": MODEL, "prompt_tokens": 10, "completion_tokens": 3, "quote": quote.record()}
        with pytest.raises(ValueError, match="no matching managed generation"):
            await guard.require_settled(**proof)
        await guard.require_settled(**proof, generation_sha256=generation)

        await guard.bind_openrouter_generation("second", "gen-second")
        data["total_cost"] = 0
        zero_charge = await client.get_generation_usage("gen-second")
        await guard.finish("second", usage=None, model=None, charge=zero_charge)
        assert ledger.status(budget)["settled"] == 357 and ledger.status(budget)["held"] == 0

        await guard.admit("third", quote)
        await guard.bind_openrouter_generation("third", "gen-third")
        data["total_cost"] = 0.00002
        overage = await client.get_generation_usage("gen-third")
        await guard.finish("third", usage=None, model=None, charge=overage)
        balance = ledger.status(budget)
        assert balance["settled"] == 20_357 and balance["quote_breached"] and balance["available"] == 0
        with pytest.raises(ValueError, match="earlier charge exceeded its quote"):
            await guard.admit("refused", quote)
    assert len(requests) == 6
