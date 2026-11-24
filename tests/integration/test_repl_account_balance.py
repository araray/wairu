"""Exercise the Wairu account command with the installed provider SDKs."""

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
            status, payload = respond(request)
            return module.Response(status, json=payload, request=request)

        return intercept

    for module in (httpx, getattr(_base_client, "httpx2", httpx)):
        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", transport(module))


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for kind in ("deepseek", "moonshot", "poe"):
        monkeypatch.setenv(f"WAIRU_TEST_{kind.upper()}_KEY", f"fixture-only-{kind}")
    path = tmp_path / "wairu.toml"
    path.write_text(
        '[providers.deepseek-lab]\ntype = "deepseek"\napi_key_env_var = "WAIRU_TEST_DEEPSEEK_KEY"\n'
        'base_url = "http://127.0.0.1:18027"\n'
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


async def test_account_uses_active_client_and_classic_command(accounts, capsys):
    session, requests = accounts
    scope = LLMCore.load_config(str(session.config_path))
    async with open_provider_instance("deepseek-lab", scope.get("providers")["deepseek-lab"]) as provider:
        # The active client has already resolved its own credential.
        session._llmcore = SimpleNamespace(
            config=scope,
            get_available_providers=lambda: ["deepseek-lab"],
            get_provider=lambda name: provider if name == "deepseek-lab" else pytest.fail("Wrong provider"),
        )
        handler = REPLCommandHandler(session)
        assert await handler.handle("/usage account")
        assert await handler.handle("/usage")
        assert await handler.handle("/status")
    assert len(requests) == 1
    output = capsys.readouterr().out
    assert "12.30" in output and "deepseek-lab" in output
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
        ("account moonshot-lab extra", "Usage: /usage"),
    ):
        with pytest.raises(ValueError, match=message):
            await usage_rows(session, args)
    session._router = SimpleNamespace(enabled=True)
    with pytest.raises(ValueError, match="Choose an exact instance"):
        await usage_rows(session, "account")
    assert requests == []


async def test_balance_errors_hide_the_provider_response(accounts, monkeypatch):
    session, _ = accounts

    intercept_requests(monkeypatch, lambda request: (401, {"error": {"message": "SECRET-FIXTURE-BODY"}}))
    with pytest.raises(ValueError, match="rejected the balance lookup") as exc:
        await usage_rows(session, "account")
    assert "SECRET-FIXTURE-BODY" not in str(exc.value)
