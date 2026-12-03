"""Exercise the public OpenRouter endpoint reader through Wairu's command surfaces."""

import json
import tomllib
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.integration.test_repl_account_balance import intercept_requests
from wairu.cli.main import app
from wairu.repl.commands import REPLCommandHandler


@pytest.fixture
def catalog(monkeypatch):
    reader = pytest.importorskip("llmcore.providers.openrouter_endpoint_prices")
    if not hasattr(reader, "read_endpoint_prices"):
        pytest.skip("Requires the public endpoint reader")
    rows = [
        {"model_id": "vendor/model", "tag": tag, "provider_name": name, "context_length": context,
         "max_completion_tokens": output, "supported_parameters": ["max_tokens", "reasoning"],
         "pricing": {"prompt": rate, "completion": "0.00000081", "input_cache_read": "0",
                     "request": "0.000125", "future_fee": "0.000000000001"}}
        for tag, name, context, output, rate in (
            ("vendor/flex", "Vendor Flex", 131072, None, "0.0000000356"),
            ("engine/fp4", "Engine FP4", 32768, 4096, "0.00000004"),
        )
    ]
    requests = []

    def respond(request):
        requests.append(request)
        assert request.method == "GET" and request.content == b""
        assert str(request.url) == "https://openrouter.ai/api/v1/models/vendor/model/endpoints"
        assert "authorization" not in request.headers
        return 200, {"data": {"id": "vendor/model", "endpoints": rows, "unrelated": "private response field"}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key-that-must-not-be-read")
    intercept_requests(monkeypatch, respond)
    return rows, requests


def test_model_endpoints_preserves_exact_prices_and_endpoint_identity(catalog):
    rows, requests = catalog
    runner = CliRunner()
    command = ["model", "endpoints", "openrouter:vendor/model", "--json"]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["model"] == "vendor/model" and report["observed_at"].endswith("+00:00")
    engine, flex = report["endpoints"]
    assert engine["tag"] == "engine/fp4" and engine["max_completion_tokens"] == 4096
    assert flex["tag"] == "vendor/flex" and flex["max_completion_tokens"] is None
    assert flex["full_window_prompt_usd"] == "0.0046661632"
    assert flex["pricing"] == {"prompt": "0.0000000356", "completion": "0.00000081", "input_cache_read": "0",
                               "request": "0.000125", "future_fee": "0.000000000001"}
    assert "fixture-key" not in result.output and "private response field" not in result.output

    selected = runner.invoke(app, [*command, "--endpoint", "engine/fp4"])
    assert selected.exit_code == 0 and json.loads(selected.output)["endpoints"] == [engine]
    missing = runner.invoke(app, [*command, "--endpoint", "vendor/unknown"])
    assert missing.exit_code == 2 and "absent" in missing.output
    rows.append(rows[0])
    ambiguous = runner.invoke(app, [*command, "--endpoint", "vendor/flex"])
    assert ambiguous.exit_code == 2 and "multiple rows" in ambiguous.output
    invalid = runner.invoke(app, ["model", "endpoints", "vendor/../invalid"])
    assert invalid.exit_code == 2 and "exact OpenRouter" in invalid.output
    assert len(requests) == 4


async def test_model_endpoints_slash_command_keeps_the_current_route(catalog, capsys):
    _, requests = catalog
    session = SimpleNamespace(provider="offline", model="fixture", _llmcore=None)
    handler = REPLCommandHandler(session)
    assert any(label == "/model endpoints" for label, _ in handler.registry.complete("/model end"))
    assert await handler.handle("/model endpoints vendor/model --endpoint vendor/flex")
    output = capsys.readouterr().out
    assert "vendor/flex" in output and "full window at input rate" in output
    assert "cache read 0" in output and "future_fee 0.000000000001" in output
    assert "engine/fp4" not in output
    assert (session.provider, session.model, session._llmcore) == ("offline", "fixture", None)
    assert len(requests) == 1


def test_endpoint_profile_saves_public_routing_settings_without_a_key(catalog, tmp_path):
    rows, requests = catalog
    profile = tmp_path / "wairu.toml"
    profile.write_text('[wairu]\ndefault_provider = "other"\n')
    runner = CliRunner()
    args = ["--config", str(profile), "model", "endpoint-profile", "pinned", "vendor/model", "--key-env", "CUSTOM_KEY"]
    missing = runner.invoke(app, [*args, "--endpoint", "engine"])
    assert missing.exit_code == 2 and "one exact OpenRouter endpoint" in missing.output
    assert "providers" not in tomllib.loads(profile.read_text())
    result = runner.invoke(app, [*args, "--endpoint", "engine/fp4"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads(profile.read_text())
    assert config["wairu"]["default_provider"] == "other"
    assert config["providers"]["pinned"] == {
        "type": "openrouter", "base_url": "https://openrouter.ai/api/v1", "backend": "openai",
        "responses_api": "never", "api_key_env_var": "CUSTOM_KEY", "default_model": "vendor/model",
        "guarded_endpoint": "engine/fp4",
        "provider_preferences": {"only": ["engine/fp4"], "allow_fallbacks": False, "require_parameters": True},
    }
    assert "fixture-key" not in profile.read_text()
    collision = runner.invoke(app, [*args, "--endpoint", "vendor/flex"])
    assert collision.exit_code == 2 and "already exists" in collision.output
    assert tomllib.loads(profile.read_text()) == config
    rows.append({**rows[0], "tag": "engine"})
    assert runner.invoke(app, [*args, "--endpoint", "engine"]).exit_code == 2
    assert len(requests) == 4


async def test_endpoint_profile_can_be_added_and_removed_from_slash_commands(catalog, tmp_path, capsys):
    from wairu.credentials import configured_providers

    profile = tmp_path / "wairu.toml"
    profile.write_text("[wairu]\n")
    session = SimpleNamespace(provider="offline", model="fixture", _llmcore=None, config_path=profile)
    handler = REPLCommandHandler(session)
    assert await handler.handle("/model endpoint-profile pinned vendor/model --endpoint engine/fp4")
    assert "Added pinned:vendor/model" in capsys.readouterr().out
    assert configured_providers(session)["pinned"]["upstream_endpoint"] == "engine/fp4"
    assert await handler.handle("/provider remove pinned")
    assert "Removed provider pinned" in capsys.readouterr().out
    assert "pinned" not in tomllib.loads(profile.read_text()).get("providers", {})
    assert (session.provider, session.model) == ("offline", "fixture")
