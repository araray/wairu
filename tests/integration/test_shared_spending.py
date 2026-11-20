"""Exercise budget admission from Wairu commands through the real llmcore SDK adapters."""

import asyncio
import importlib.util
import inspect
import socket
import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.print_cmd import _create_llmcore
from wairu.cli.main import app
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.tool_dispatch import ToolDispatcher


@pytest.fixture
def routes(tmp_path, monkeypatch):
    from llmcore.api import LLMCore

    if "spend_guard" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore shared spending")
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from llmcore.model_cards.schema import ModelCard
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.providers.manager import ProviderManager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    calls = []

    async def transport(_transport, request):
        payload = json.loads(await request.aread()) if request.method == "POST" else {}
        calls.append((request.url.path, payload))
        assert request.url.path == "/v1/chat/completions", request.url.path
        model = payload["model"]
        assert payload.get("max_tokens", payload.get("max_completion_tokens")) == 25
        text = payload["messages"][-1]["content"]
        message = {"role": "assistant", "content": "Checked. GOAL_COMPLETE"}
        usage = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
        if text in {"redirect", "temporarily offline"}:
            response = response_types[type(request)]
            if text == "redirect":
                return response(307, headers={"location": "/v1/chat/completions"})
            return response(503, json={"error": {"message": "busy"}})
        if text == "negotiate" and "presence_penalty" in payload:
            return response_types[type(request)](
                400,
                json={
                    "error": {
                        "message": "invalid presence_penalty: only 0 is allowed for this model"
                    }
                },
            )
        if text.startswith("{"):
            if "unmetered ballot" in text and model == "kimi-fixture":
                usage = None
            message["content"] = json.dumps(
                dict(
                    choice="A",
                    rationale="Reader verified.",
                    strongest_objection="Cost.",
                    verification="Run checks.",
                )
            )
        elif text.endswith("unknown"):
            usage = None
            message["content"] = "Awaiting evidence. NEEDS_ESCALATION"
        elif "request a file" in text:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "read",
                        "type": "function",
                        "function": {
                            "name": "read_file_lines",
                            "arguments": json.dumps({"path": "example.py"}),
                        },
                    }
                ],
            }
            usage = None
        return response_types[type(request)](
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    }
                ],
                **({"usage": usage} if usage is not None else {}),
            },
        )

    response_types = {httpx.Request: httpx.Response}
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    if importlib.util.find_spec("httpx2") is not None:
        import httpx2

        response_types[httpx2.Request] = httpx2.Response
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", transport)

    def offline(*args, **kwargs):
        raise AssertionError("Only in-process HTTP transports may be used")

    monkeypatch.setattr(socket, "getaddrinfo", offline)

    def register(manager):
        for name, factory in [("kimi", KimiProvider), ("deepseek", DeepSeekProvider)]:
            manager._providers[name] = factory(
                {
                    "api_key": "offline-fixture",
                    "base_url": "https://offline.invalid/v1",
                    "default_model": name + "-fixture",
                    "thinking": "disabled",
                }
            )
        manager._default_provider_name = "deepseek"

    def card(_self, provider, model):
        return ModelCard(
            provider=provider,
            model_type="chat",
            model_id=model,
            context={"max_input_tokens": 8192, "max_output_tokens": 100},
            pricing={"per_million_tokens": {"input": 0.001, "output": 0.001}},
        )

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", register)
    monkeypatch.setattr(LLMCore, "get_model_card", card)
    config = tmp_path / "local.toml"
    config.write_text(
        '[llmcore]\ndefault_provider="deepseek"\n[storage.vector]\ntype=""\n'
        '[storage.session]\ntype="json"\n'
        f"path={json.dumps(str(tmp_path / 'sessions'))}\n[embedding]\nenabled=false\n"
    )
    return config, calls


def cli(args, expected=0):
    result = CliRunner().invoke(app, args)
    assert result.exit_code == expected, (result.output, result.exception)
    return json.loads(result.stdout)


def create(limit):
    return cli(["budget", "create", "--usd", limit, "--max-output-tokens", "25"])["budget_id"]


def council(config, budget, expected=0, question="Which change?"):
    brief = config.parent / "question.md"
    brief.write_text(question)
    return cli(
        [
            "--config",
            str(config),
            "council",
            "run",
            "--budget",
            budget,
            "--question-file",
            str(brief),
            "--option",
            "A",
            "--option",
            "B",
            "--seat",
            "reader=kimi/kimi-fixture",
            "--seat",
            "reviewer=deepseek/deepseek-fixture",
            "--max-rounds",
            "2",
            "--record",
        ],
        expected,
    )


async def run_swarm(config, budget, items):
    client = await _create_llmcore(config, "deepseek", "deepseek-fixture")
    try:
        files = FilesPlugin({"allowed_dirs": [str(config.parent)]})
        await files.initialize()
        plugin = SubagentsPlugin({"max_parallel": 2})
        await plugin.initialize()
        plugin.set_llmcore(client)
        parent = ToolDispatcher(client, "parent", tools=files.get_tools())
        plugin.configure_parent(dispatcher=parent, provider="deepseek", model="deepseek-fixture")
        swarm = LocalSwarm(parent, plugin)
        repl = REPLCommandHandler(SimpleNamespace(_swarm=swarm, active_engine="lite"))
        await repl.handle("/swarm on --budget " + budget)
        result = await swarm.execute(
            "agent_swarm", dict(description="review", prompt_template="Check {{item}}", items=items)
        )
        assert (
            read_swarm(default_journal(), str(config.parent), result["batch_id"])["budget_id"]
            == budget
        )
        await repl.handle("/swarm on")
        resumed = await swarm.resume(result["batch_id"])
        return result, resumed
    finally:
        await client.close()


def test_same_budget_survives_swarm_retry_and_denies_council(routes):
    config, calls = routes
    budget = create("0.000016434")
    batch, retry = asyncio.run(run_swarm(config, budget, ["known", "unknown"]))
    assert [m["ok"] for m in batch["members"]] == [True, False], batch
    assert batch["members"][1]["usage"]["unmetered_calls"] == 1
    assert batch["members"][1]["usage"]["metered_calls"] == 0
    assert "budget_denied" in retry["members"][0]["error"], retry
    assert [m["ordinal"] for m in retry["members"]] == [2]
    report = council(config, budget, expected=1)
    assert all(s["status"] == "budget_denied" for r in report["rounds"] for s in r["seats"]), report
    saved = cli(["budget", "show", budget, "--attempts"])
    assert saved["available"] == 8206 and saved["held"] == 8217 and saved["settled"] == 11
    assert {a["state"] for a in saved["attempts"]} == {"settled", "unknown"}
    assert {a["owner"] for a in saved["attempts"]} == {
        f"swarm/{batch['batch_id']}/generation/1/member/{n}" for n in (1, 2)
    }
    assert len(calls) == 2, calls


def test_two_rounds_and_providers_return_metered_ballots(routes):
    config, calls = routes
    budget = create("0.0001")
    report = council(config, budget)
    assert report["recommendation"] == "A" and len(calls) == 4
    assert report["budget"]["settled"] == 44 and report["budget"]["held"] == 0
    saved = cli(["budget", "show", budget, "--attempts"])
    assert len({a["id"] for a in saved["attempts"]}) == 4
    assert {a["owner"] for a in saved["attempts"]} == {
        f"council/{report['council_id']}/round/{n}/seat/{s}"
        for n in (1, 2)
        for s in ("reader", "reviewer")
    }
    assert {a["quote"]["provider"] for a in saved["attempts"]} == {"kimi", "deepseek"}


def test_followup_after_local_tool_obeys_remaining_budget(routes):
    config, calls = routes
    (config.parent / "example.py").write_text("a = 1")
    budget = create("0.000008217")
    batch, retry = asyncio.run(
        run_swarm(config, budget, ["request a file one", "request a file two"])
    )
    assert all("budget_denied" in m["error"] for m in batch["members"]), batch
    assert not retry["ok"] and len(calls) == 1
    assert cli(["budget", "show", budget])["held"] == 8217


@pytest.mark.parametrize("message", ["redirect", "temporarily offline", "negotiate"])
def test_one_reservation_per_paid_http_attempt(routes, message):
    from llmcore.providers.kimi_provider import KimiProvider
    from wairu.sessions.spending import BudgetLedger

    config, calls = routes
    budget = create("0.0001")
    ledger = BudgetLedger(default_journal(), str(config.parent))
    guard = ledger.bind(budget, "fixture")

    async def send():
        client = await _create_llmcore(config, "kimi", "kimi-fixture")
        try:
            request = client.chat_with_usage(
                message,
                provider_name="kimi",
                model_name="kimi-fixture",
                enable_rag=False,
                spend_guard=guard,
                presence_penalty=0.2,
            )
            if message == "negotiate":
                await request
            else:
                from llmcore.exceptions import ProviderError

                with pytest.raises(ProviderError):
                    await request
        finally:
            await client.close()

    try:
        asyncio.run(send())
    finally:
        KimiProvider._REJECTED_PARAMS.pop("kimi-fixture", None)
    records = ledger.status(budget, attempts=True)["attempts"]
    assert len(calls) == len(records)
    assert [r["state"] for r in records] == (
        ["unknown", "settled"] if message == "negotiate" else ["unknown"]
    )


def test_offline_quote_uses_real_bundled_card_and_moves_no_money(tmp_path, monkeypatch):
    pytest.importorskip("llmcore.routing.reservations")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    budget = create("0.000000001")
    for route in ("deepseek/deepseek-v4-flash", "kimi/moonshot-v1-8k"):
        quoted = cli(["budget", "quote", budget, route])
        assert quoted["ceiling"] > 1 and not quoted["fits_available_funds"]
        assert quoted["quote"]["model"] == route.partition("/")[2]
        assert quoted["quote"]["output_limit"] == 25
        assert len(quoted["quote"]["price_revision"]) == 64
    result = CliRunner().invoke(app, ["budget", "quote", budget, "kimi/missing-card"])
    assert result.exit_code != 0 and "USD text tariff" in result.output
    assert cli(["budget", "show", budget, "--attempts"])["attempts"] == []


def test_uncertain_counts_stay_unknown_in_the_published_vote(routes):
    config, calls = routes
    budget = create("0.0001")
    report = council(config, budget, question="Consider the unmetered ballot")
    assert len(calls) == 4
    assert report["budget"]["held"] == 2 * 8217
    for round_ in report["rounds"]:
        reader = next(seat for seat in round_["seats"] if seat["seat"] == "reader")
        assert reader["status"] == "voted" and reader["resolved"] == "kimi:kimi-fixture"
        assert reader["usage"] == {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
