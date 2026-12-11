"""Exercise Wairu account and usage views with the installed provider SDKs."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import httpx
import pytest
from llmcore.api import LLMCore
from openai import _base_client

from wairu.credentials import open_provider_instance
from wairu.repl.commands import REPLCommandHandler
from wairu.repl.usage_stats import status_rows, usage_rows


def intercept_requests(monkeypatch, respond):
    def transport(module):
        async def intercept(self, request):
            status, payload, *headers = respond(request)
            body = {"content": payload} if isinstance(payload, bytes) else {"json": payload}
            return module.Response(status, request=request, headers=headers[0] if headers else None, **body)

        return intercept

    for module in (httpx, getattr(_base_client, "httpx2", httpx)):
        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", transport(module))


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for kind in ("deepseek", "gpuai", "moonshot", "poe"):
        monkeypatch.setenv(f"WAIRU_TEST_{kind.upper()}_KEY", f"fixture-only-{kind}")
    path = tmp_path / "wairu.toml"
    path.write_text(
        '[providers.deepseek-lab]\ntype = "deepseek"\napi_key_env_var = "WAIRU_TEST_DEEPSEEK_KEY"\n'
        'base_url = "http://127.0.0.1:18027"\n'
        '[providers.gpuai-lab]\ntype = "gpuai"\napi_key_env_var = "WAIRU_TEST_GPUAI_KEY"\n'
        'base_url = "http://127.0.0.1:18027/staging/v1"\n'
        '[providers.moonshot-lab]\ntype = "moonshot"\napi_key_env_var = "WAIRU_TEST_MOONSHOT_KEY"\n'
        '[providers.poe-lab]\ntype = "poe"\napi_key_env_var = "WAIRU_TEST_POE_KEY"\n'
        '[providers.proxied-poe]\ntype = "poe"\nbase_url = "https://proxy.example/v1"\n'
        '[providers.kimi-code]\ntype = "kimi"\nbase_url = "https://api.kimi.com/coding/v1"\n'
        '[providers.openai]\ntype = "openai"\n',
    )
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.path == "/user/balance":
            payload = {
                "is_available": True,
                "balance_infos": [
                    {"currency": "USD", "total_balance": "12.30", "granted_balance": "0.00"},
                    {"currency": "CNY", "total_balance": "0.00", "topped_up_balance": "0.00"},
                    {"currency": "UNEXPECTED\x1b[2J", "total_balance": "42.00"},
                ],
            }
        elif request.url.path == "/v1/users/me/balance":
            payload = {"data": {"available_balance": 0, "cash_balance": -0.25, "voucher_balance": 0.0}}
        elif request.url.path == "/usage/current_balance":
            payload = {"current_point_balance": 1234}
        elif request.url.path == "/staging/v1/billing/balance":
            payload = {"balance_cents": 464, "burn_cents_per_hour": None, "auto_pay_enabled": False}
        else:
            raise AssertionError(f"Unexpected request {request.method} {request.url.path}")
        return 200, {**payload, "private_data": "DO-NOT-DISPLAY"}

    intercept_requests(monkeypatch, respond)
    session = SimpleNamespace(config_path=path, _llmcore=None, get_session_info=lambda: {"provider": "deepseek-lab"})
    return session, requests


@pytest.mark.parametrize(
    "args, name, path, headers, expected",
    [
        ("account", "deepseek-lab", "/user/balance", "deepseek",
         {"Available balance · USD": "12.30", "Available balance · CNY": "0.00", "Balance sufficient for API calls": "Yes"}),
        ("account MOONSHOT-LAB", "moonshot-lab", "/v1/users/me/balance", "moonshot",
         {"Available balance · USD": "0", "Cash · USD": "-0.25"}),
        ("account poe-lab", "poe-lab", "/usage/current_balance", "poe", {"Available points": "1,234"}),
        ("account gpuai-lab", "gpuai-lab", "/staging/v1/billing/balance", "gpuai",
         {"Wallet balance · USD": "4.64", "GPU rental burn rate · USD/h": "Unknown", "Auto-pay": "Off"}),
    ],
)
async def test_balance_command_uses_exact_instance_without_a_running_client(accounts, args, name, path, headers, expected):
    session, requests = accounts
    handler = REPLCommandHandler(session)
    rows = dict(await usage_rows(session, args))

    assert rows["Provider account"] == name
    assert rows["Observed at"].endswith("+00:00")
    assert {key: rows[key] for key in expected} == expected
    [request] = requests
    assert request.method == "GET" and request.url.path == path and request.content == b""
    assert request.headers["Authorization"] == f"Bearer fixture-only-{headers}"
    assert session._llmcore is None and session.get_session_info()["provider"] == "deepseek-lab"
    assert "DO-NOT-DISPLAY" not in str(rows) and "fixture-only" not in str(rows) and "UNEXPECTED" not in str(rows)
    assert any(candidate == "/usage account" for candidate, _ in handler.registry.complete("/usage acc"))


@pytest.mark.parametrize(("name", "credit"), [("deepseek-lab", "12.30"), ("gpuai-lab", "4.64")])
async def test_account_uses_active_client_and_classic_command(accounts, capsys, name, credit):
    session, requests = accounts
    scope = LLMCore.load_config(str(session.config_path))
    session.get_session_info = lambda: {"provider": name}
    async with open_provider_instance(name, scope.get("providers")[name]) as provider:
        # The active client has already resolved its own credential.
        session._llmcore = SimpleNamespace(
            config=scope,
            get_available_providers=lambda: [name],
            get_provider=lambda selected: provider if selected == name else pytest.fail("Wrong provider"),
        )
        handler = REPLCommandHandler(session)
        assert await handler.handle("/usage account")
        assert await handler.handle("/usage")
        assert await handler.handle("/status")
    assert len(requests) == 1
    output = capsys.readouterr().out
    assert credit in output and name in output
    assert "fixture-only" not in output and "DO-NOT-DISPLAY" not in output


async def test_local_and_unsupported_requests_do_not_contact_providers(accounts):
    session, requests = accounts
    await usage_rows(session)
    await status_rows(session)
    for args, message in (
        ("account fake", "Unknown configured provider"),
        ("account openai", "no provider balance lookup"),
        ("account proxied-poe", "requires an instance configured for api.poe.com"),
        ("account kimi-code", "Kimi Code plan quotas"),
        ("account moonshot-lab extra", r"Use /usage account \[INSTANCE\]"),
    ):
        with pytest.raises(ValueError, match=message):
            await usage_rows(session, args)
    session._router = SimpleNamespace(enabled=True)
    with pytest.raises(ValueError, match="Choose an exact instance"):
        await usage_rows(session, "account")
    assert requests == []


@pytest.mark.parametrize("name", ["deepseek-lab", "gpuai-lab"])
async def test_balance_errors_hide_the_provider_response(accounts, monkeypatch, name):
    session, _ = accounts

    intercept_requests(monkeypatch, lambda request: (401, {"error": {"message": "SECRET-FIXTURE-BODY"}}))
    with pytest.raises(ValueError, match="rejected the balance lookup") as exc:
        await usage_rows(session, f"account {name}")
    assert "SECRET-FIXTURE-BODY" not in str(exc.value)


async def test_gpuai_wallet_preserves_reported_zeroes(accounts, monkeypatch):
    session, _ = accounts
    intercept_requests(monkeypatch, lambda _request: (200, {"balance_cents": 0, "burn_cents_per_hour": 0}))
    rows = dict(await usage_rows(session, "account gpuai-lab"))
    assert rows["Wallet balance · USD"] == rows["GPU rental burn rate · USD/h"] == "0.00"
    assert "Auto-pay" not in rows


def test_installed_openrouter_key_usage_works_without_a_chat_client(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    received = []
    key = "fixture-private-openrouter-key"

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            received.append((self.command, self.path, self.headers.get("Authorization")))
            if self.path != "/operator/api/v1/key" or self.headers.get("Authorization") != f"Bearer {key}":
                self.send_error(401)
                return
            payload = b'''{"data":{"label":"private-label", "creator_user_id":"private-user",
                "limit":null,"usage":1.78654321,"usage_daily":0,"byok_usage":0.227,
                "effective_budget":{"remaining_usd":6.25,"spend_usd":3.75,"limit_usd":10,
                "scope":"member","reset_interval":"weekly","include_byok":false,
                "resets_at":"2026-12-07T00:00:00Z","guardrail_id":"private-guardrail"},
                "free_model_daily_requests":{"used":50,"limit":50,"remaining":0}}}'''
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            received.append((self.command, self.path, None))
            self.send_error(404)

    env = {name: os.environ[name] for name in (
        "PATH", "LC_ALL", "TMPDIR", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "TIKTOKEN_CACHE_DIR",
    ) if name in os.environ}
    env.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "config"), XDG_DATA_HOME=str(tmp_path / "data"),
               TERM="xterm-256color", NO_PROXY="127.0.0.1", WAIRU_FIXTURE_OPENROUTER_KEY=key)
    profile = tmp_path / "profile.toml"
    launcher = [str(entry), "--config", str(profile)]
    with ThreadingHTTPServer(("127.0.0.1", 0), Gateway) as gateway:
        port = gateway.server_address[1]
        profile.write_text(
            '[llmcore]\ndefault_provider="offline-startup"\n'
            '[providers.offline-startup]\ntype="openai"\napi_key_env_var="WAIRU_FIXTURE_MISSING_KEY"\n'
            '[providers.router-lab]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_OPENROUTER_KEY"\n'
            f'base_url="http://127.0.0.1:{port}/operator/api/v1"\ndefault_model="fixture/text"\n'
            '[embedding]\nenabled=false\n[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n'
        )
        thread = Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        try:
            offline = subprocess.run([*launcher, "status", "--provider", "router-lab", "--json"],
                                     cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
            assert offline.returncode == 0 and received == []
            response = subprocess.run([*launcher, "status", "--account", "router-lab", "--json"],
                                      cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
            assert response.returncode == 0, response.stderr
            report = json.loads(response.stdout)
            assert (report["schema"], report["instance"], report["scope"]) == (
                "wairu.provider_account.v1", "router-lab", "api_key",
            )
            metrics = {item["label"]: item["value"] for item in report["metrics"]}
            assert metrics["Key spending limit"] == "No key cap"
            assert metrics["Effective budget remaining · USD"] == "6.25"
            assert metrics["Effective budget scope"] == "member"
            assert metrics["Reported key spend · USD"] == "1.78654321"
            assert metrics["Free-model daily requests remaining"] == "0"
            assert metrics["Effective budget resets at"] == "2026-12-07T00:00:00+00:00"

            pt = tmp_path / "usage-terminal.log"
            command = [*launcher, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "offline-startup"]
            with Peer(command, env, tmp_path, 45, pt) as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/usage account router-lab\r")
                peer.terminal(b"Provider API key")
                peer.terminal(b"6.25")
                peer.terminal(b"Free-model daily requests remaining")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            visible = response.stdout + response.stderr + pt.read_text(errors="replace")
            assert all(marker not in visible for marker in (key, "private-label", "private-user", "private-guardrail"))
            assert received == [("GET", "/operator/api/v1/key", f"Bearer {key}")] * 2
        finally:
            gateway.shutdown()
            thread.join(5)


async def test_model_switch_prices_live_and_reopened_usage_on_the_actual_instance(accounts, tmp_path, monkeypatch):
    from llmcore.model_cards.registry import ModelCardRegistry
    from llmcore.usage import ChatUsage

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.tool_dispatch import ToolDispatcher

    monkeypatch.setattr(ModelCardRegistry, "_instance", None)
    cards = tmp_path / "cards"
    cards.mkdir()
    config = accounts[0].config_path
    config.write_text(
        '[llmcore]\ndefault_provider="deepseek-lab"\ndefault_model="usage-fixture"\n'
        '[embedding]\nenabled=false\n[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
        f'path={json.dumps(str(tmp_path / "sessions"))}\n'
        f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
        + "".join(
            f'[providers.{instance}]\ntype="deepseek"\napi_key_env_var="WAIRU_TEST_DEEPSEEK_KEY"\n'
            f'base_url="http://127.0.0.1:{port}/v1"\ndefault_model="usage-fixture"\nthinking="disabled"\n'
            for instance, port in (("deepseek-lab", 18027), ("deepseek-alt", 18028))
        )
    )
    for instance, rate in (("deepseek-lab", 10), ("deepseek-alt", 30)):
        (cards / f"{instance}.json").write_text(json.dumps({
            "provider": instance, "model_id": "usage-fixture", "model_type": "chat",
            "context": {"max_input_tokens": 8192, "max_output_tokens": 1000},
            "pricing": {"currency": "USD", "per_million_tokens": {"input": rate, "output": rate, "cached_input": rate * 0.4}},
        }))
    ModelCardRegistry.get_instance().load(user_path=cards)

    completions, requests = [], []

    def respond(request):
        requests.append(request)
        if request.url.path != "/v1/chat/completions":
            return 404, {"error": {"message": "Completion endpoint only"}}
        completions.append(request.url.port)
        return 200, {
            "id": f"call-{len(completions)}", "object": "chat.completion", "model": "usage-fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Fixture reply"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_cache_hit_tokens": 50},
        }

    intercept_requests(monkeypatch, respond)

    def info():
        return {"session_id": "owner", "provider": "deepseek-alt", "model": "usage-fixture", "engine": "lite"}

    client = await _create_llmcore(config, "deepseek-lab", "usage-fixture")
    try:
        dispatcher = ToolDispatcher(client, "two-instances", provider="deepseek-lab", model="usage-fixture")
        for instance in ("deepseek-lab", "deepseek-alt"):
            result = await dispatcher.run_turn("Finish the fixture reply", "Reply briefly.", provider=instance,
                                               model="usage-fixture", manual_route=True)
            assert result.response_text == "Fixture reply"
        assert completions == [18027, 18028]
        before = list(requests)
        active = SimpleNamespace(_llmcore=client, _tool_dispatcher=dispatcher, get_session_info=info)
        run = dict(await usage_rows(active, "run"))
        totals = {route.instance or route.provider: usage for route, usage in dispatcher.usage_tally.routes.items()}
        assert set(totals) == {"deepseek-lab", "deepseek-alt"}
        for instance, rate in (("deepseek-lab", 10), ("deepseek-alt", 30)):
            usage = totals[instance]
            row = run[f"This run · {instance}:usage-fixture"]
            if hasattr(ChatUsage, "provider_usage"):
                assert (usage.input_tokens, usage.output_tokens) == (100, 20)
                assert usage.token_details.tokens["cached_tokens"] == 50
                expected_price = (50 * rate + 50 * rate * 0.4 + 20 * rate) / 1_000_000
                assert usage.cost_usd == pytest.approx(expected_price)
                assert row.endswith("1/1 priced · cache included where known · 1 provider-reported")
            else:
                assert usage.cost_usd == pytest.approx((usage.input_tokens + usage.output_tokens) * rate / 1_000_000)
                assert row.endswith("1/1 priced · cache included where known · 1 source unverified")
        last = dict(await usage_rows(active, "last"))
        assert "Last turn · deepseek-alt:usage-fixture" in last
        assert "Last turn · deepseek-lab:usage-fixture" not in last
        if hasattr(ChatUsage, "provider_usage"):
            assert run["This run · estimate"] == "$0.0036 USD · 2/2 priced · cache included where known"
            assert last["Last turn · estimate"] == "$0.0027 USD · 1/1 priced · cache included where known"
    finally:
        await client.close()

    reopened = await _create_llmcore(config, "deepseek-alt", "usage-fixture")
    try:
        resumed = SimpleNamespace(_llmcore=reopened, llmcore_session_id="two-instances", get_session_info=info)
        rows = dict(await usage_rows(resumed, "session"))
        assert rows["Saved conversation"] == "2 records · 2 provider-reported"
        assert rows["Model-card estimate"].startswith("$0.0036 USD · 2/2 priced")
        assert rows["deepseek-lab:usage-fixture"].endswith("$0.0009 USD · 1/1 priced")
        assert rows["deepseek-alt:usage-fixture"].endswith("$0.0027 USD · 1/1 priced")
        assert requests == before
    finally:
        await reopened.close()
