"""Provider onboarding handles credential values only on the private input and store path."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu import credentials


class FakeKeyring:
    def __init__(self):
        self.keys = {}
        self.reads = []
        self.unavailable = False

    def persistent_collection(self):
        if self.unavailable:
            raise credentials.CredentialError("System keyring unavailable.")
        return "/org/freedesktop/secrets/collection/login"

    def status(self, binding):
        return "saved" if binding.fingerprint in self.keys else "missing"

    def lookup(self, binding):
        self.reads.append(binding)
        return self.keys.get(binding.fingerprint)

    def put(self, binding, key):
        self.keys[binding.fingerprint] = key

    def remove(self, binding):
        return self.keys.pop(binding.fingerprint, None) is not None


@pytest.fixture
def vault(monkeypatch):
    vault = FakeKeyring()
    monkeypatch.setattr(credentials, "SecretServiceKeyring", lambda: vault)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "KIMI_API_KEY", "MOONSHOT_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return vault


@pytest.fixture
def session(monkeypatch):
    settings = {"openai": {"type": "openai"}, "kimi": {"type": "kimi"}, "local": {"type": "ollama"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _session: settings)
    return SimpleNamespace(
        _ui=SimpleNamespace(prompt_provider_secret=AsyncMock(return_value="sample-keyring-value")),
        _llmcore=SimpleNamespace(get_available_providers=lambda: ["openai"]),
        _ensure_provider_ready=AsyncMock(return_value=True),
    )


@pytest.mark.asyncio
async def test_register_list_remove_without_echoing_or_reading_values(vault, session):
    prompt = session._ui.prompt_provider_secret
    assert "Saved" in await credentials.handle_credentials(session, "add openai")
    prompt.assert_awaited_once_with("Enter key for openai (https://api.openai.com): ")
    [key] = vault.keys.values()
    assert key == "sample-keyring-value"
    text = await credentials.handle_credentials(session, "list")
    assert "openai · saved" in text and "kimi · missing" in text and "local · local" in text
    assert "sample-keyring-value" not in text
    assert not vault.reads
    assert "Removed" in await credentials.handle_credentials(session, "remove openai")
    assert not vault.keys


@pytest.mark.asyncio
async def test_missing_key_populates_live_client_after_registration(vault, session):
    assert "select this provider" in await credentials.handle_credentials(session, "add kimi")
    session._ensure_provider_ready.assert_awaited_once_with("kimi")


@pytest.mark.asyncio
async def test_initial_key_remedies_unavailable_startup_client(vault, session, monkeypatch):
    from wairu.repl import route_picker

    session._llmcore = None
    apply = AsyncMock(return_value=SimpleNamespace(provider="openai", model="sample-model"))
    monkeypatch.setattr(route_picker, "apply_route", apply)
    text = await credentials.handle_credentials(session, "add openai")
    assert "Using openai/sample-model" in text
    apply.assert_awaited_once_with(session, provider="openai", default_model=True)


@pytest.mark.asyncio
async def test_keys_in_command_arguments_are_never_echoed_or_used(vault, session):
    prompt = session._ui.prompt_provider_secret
    for args in ("add openai sample-leaked-token", "add SAMPLE_LEAKED_TOKEN", "remove sample-leaked-token"):
        assert "leaked" not in (await credentials.handle_credentials(session, args)).lower()
    prompt.assert_not_awaited()
    assert not vault.keys


@pytest.mark.asyncio
async def test_unavailable_keyring_refuses_to_prompt_or_save(vault, session):
    vault.unavailable = True
    assert "unavailable" in await credentials.handle_credentials(session, "add openai")
    assert credentials.credential_states(session)["openai"] == "missing"
    session._ui.prompt_provider_secret.assert_not_awaited()
    assert not vault.keys


def test_resolver_preserves_environment_and_rejects_changed_destination(vault, monkeypatch):
    def create(*, provider_api_key_resolver=None):
        raise AssertionError("Only the credential callback is being tested")

    resolve = credentials.llmcore_credential_options(create)["provider_api_key_resolver"]
    binding = credentials._binding("openai", "openai", {})
    vault.put(binding, "sample-keyring-value")
    assert resolve("openai", "openai", {}) == "sample-keyring-value"
    assert resolve("openai", "openai", {"base_url": "https://changed.example/v1"}) is None
    assert resolve("openai", "openai", {"base_url": "https://api.openai.com/v2"}) is None
    assert resolve("openai", "openai", {"base_url": "http://changed.example/v1"}) is None
    monkeypatch.setenv("OPENAI_BASE_URL", "https://changed.example/v1")
    assert resolve("openai", "openai", {}) is None
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert resolve("openai", "deepseek", {}) is None
    monkeypatch.setenv("OPENAI_API_KEY", "sample-environment-value")
    reads = len(vault.reads)
    assert resolve("openai", "openai", {}) is None
    assert len(vault.reads) == reads


def test_secret_tool_uses_only_stdin_for_key(monkeypatch):
    from subprocess import CompletedProcess

    captured = []
    monkeypatch.setattr(credentials.shutil, "which", lambda exe: f"/usr/bin/{exe}")

    def run(args, **kwargs):
        captured.append((args, kwargs))
        return CompletedProcess(args, 0, stdout='{"data":["/org/freedesktop/secrets/collection/login"]}')

    monkeypatch.setattr(credentials.subprocess, "run", run)
    vault = credentials.SecretServiceKeyring()
    vault.put(credentials._binding("openai", "openai", {}), "sample-keyring-value")
    assert all("sample-keyring-value" not in repr(args) for args, _ in captured)
    assert captured[-1][1]["input"] == "sample-keyring-value"


def test_provider_inventory_uses_wairu_user_layer_and_explicit_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    user = tmp_path / ".config/wairu/config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[providers.work]\ntype = "openai"\ndefault_model = "user-model"\n')
    explicit = tmp_path / "explicit.toml"
    explicit.write_text('[providers.work]\ntype = "openai"\ndefault_model = "explicit-model"\n')
    assert credentials.configured_providers(SimpleNamespace(config_path=None))["work"] == {
        "type": "openai", "default_model": "user-model",
    }
    assert credentials.configured_providers(SimpleNamespace(config_path=explicit))["work"]["default_model"] == "explicit-model"
