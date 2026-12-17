"""Provider onboarding handles credential values only on the private input and store path."""

import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from typer.testing import CliRunner

from wairu import credentials


class FakeKeyring:
    def __init__(self):
        self.keys = {}
        self.reads = []
        self.checked = []
        self.unavailable = False

    def persistent_collection(self):
        if self.unavailable:
            raise credentials.CredentialError("System keyring unavailable.")
        return "/org/freedesktop/secrets/collection/login"

    def status(self, binding):
        self.checked.append(binding.instance)
        return "saved" if binding.fingerprint in self.keys else "missing"

    def lookup(self, binding):
        self.reads.append(binding)
        return self.keys.get(binding.fingerprint)

    def put(self, binding, key):
        self.keys[binding.fingerprint] = key

    def remove(self, binding):
        self.persistent_collection()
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
        _llmcore=SimpleNamespace(
            get_available_providers=lambda: ["openai"],
            get_provider=lambda _instance: SimpleNamespace(config={}, api_key="fixture-key"),
        ),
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


def test_startup_failure_routes_configured_credentials_to_provider_diagnostics(vault, monkeypatch):
    monkeypatch.setattr(credentials, "_load_provider_config", lambda session: {
        "providers": {"openai": {"type": "openai"}},
    })
    session = SimpleNamespace()
    missing = credentials.provider_startup_error(session, "openai")
    assert missing.requirement == {"provider": "openai", "environment_variable": "OPENAI_API_KEY"}
    assert "wairu auth add openai" in str(missing)

    monkeypatch.setenv("OPENAI_API_KEY", "test-startup-secret")
    configured = credentials.provider_startup_error(session, "openai")
    assert configured.requirement is None
    assert "--debug" in str(configured)
    assert "test-startup-secret" not in str(configured)


@pytest.mark.parametrize("standalone", [True, False], ids=["standalone", "legacy"])
def test_provider_profile_loader_respects_isolated_launch(tmp_path, monkeypatch, standalone):
    from llmcore import config

    configured = {"providers": {"review": {"type": "deepseek"}}}
    profile = tmp_path / "profile.toml"
    session = SimpleNamespace(config_path=profile, _session_provider_keys=credentials.SessionProviderKeys(
        isolated_launch=True,
    ))

    def read(path, *, load_dotenv_file=True, probe_vector_backend=True):
        assert path == str(profile)
        assert load_dotenv_file is False
        assert probe_vector_backend is not standalone
        return configured

    if standalone:
        monkeypatch.setattr(config, "load_config", read, raising=False)
    else:
        from llmcore.api import LLMCore

        monkeypatch.delattr(config, "load_config", raising=False)
        monkeypatch.setattr(LLMCore, "load_config", staticmethod(read))

    assert credentials._load_provider_config(session) is configured


async def test_selecting_an_environment_provider_skips_unrelated_keyring_entries(vault, session, monkeypatch):
    from wairu.repl.route_picker import ensure_provider_credential

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-environment-key")
    await ensure_provider_credential(session, "openai")
    assert not vault.checked and not vault.reads
    session._ui.prompt_provider_secret.assert_not_awaited()


async def test_picker_cannot_register_a_key_for_an_endpoint_pending_reload(vault, session):
    active = {"providers": {"openai": {"type": "openai", "base_url": "https://old.example/v1"}}}
    saved, message = await credentials.register_provider_credential(
        session, "openai", allow_session=True, active_config=active,
    )
    assert not saved and "Use /reload" in message
    session._ui.prompt_provider_secret.assert_not_awaited()
    assert not vault.checked and not vault.keys


@pytest.mark.asyncio
@pytest.mark.parametrize("current_provider", [None, "openai"])
async def test_initial_key_remedies_unavailable_startup_client(vault, session, monkeypatch, current_provider):
    from wairu.repl import route_picker

    session._llmcore = None
    session.provider = current_provider
    apply = AsyncMock(return_value=route_picker.RouteChoice("openai", "sample-model"))
    monkeypatch.setattr(route_picker, "apply_route", apply)
    text = await credentials.handle_credentials(session, "add openai")
    assert "Using openai:sample-model" in text
    apply.assert_awaited_once_with(session, provider="openai", default_model=current_provider != "openai")


@pytest.mark.asyncio
async def test_auth_preserves_saved_route_when_the_provider_destination_changed(vault, session, monkeypatch):
    from wairu.repl import route_picker, startup_route

    session._llmcore = None
    session.get_session_info = lambda: {"provider": "openai", "model": "sample-model"}
    session._unavailable_saved_route = startup_route.StartupRoute(
        route_picker.RouteChoice("openai", "sample-model", "high"), "a" * 64, listed_effort=True,
    )
    monkeypatch.setattr(route_picker, "session_provider_scope", lambda *_: "b" * 64)

    report = await credentials.handle_credentials(session, "add openai")

    assert "Saved" in report and "saved provider configuration changed" in report
    assert session._llmcore is None
    assert vault.keys


@pytest.mark.asyncio
async def test_keys_in_command_arguments_are_never_echoed_or_used(vault, session):
    prompt = session._ui.prompt_provider_secret
    for args in (
        "add openai sample-leaked-token", "add SAMPLE_LEAKED_TOKEN",
        "session kimi sample-leaked-token", "remove sample-leaked-token",
    ):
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


def test_an_openai_compatible_gateway_keeps_its_own_credential(vault, monkeypatch):
    def create(*, provider_api_key_resolver=None):
        raise AssertionError("Only the credential callback is being tested")

    settings = {"base_url": "https://gateway.example/v1"}
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-openai")
    binding = credentials._binding("work", "openai", settings)
    vault.put(binding, "fixture-gateway")
    resolve = credentials.llmcore_credential_options(create)["provider_api_key_resolver"]
    assert resolve("work", "openai", settings) == "fixture-gateway"
    assert resolve("work", "openai", {**settings, "api_key_env_var": "OPENAI_API_KEY"}) is None


@pytest.mark.parametrize("port, can_use_openai_key", [(None, True), (443, True), (8443, False), (0, False)])
def test_openai_alias_uses_the_credential_for_the_official_origin_only(port, can_use_openai_key):
    origin = "https://api.openai.com" + (f":{port}" if port is not None else "")
    binding = credentials._binding("work", "openai", {"base_url": f"{origin}/v1"})
    assert ("OPENAI_API_KEY" in binding.env_names) is can_use_openai_key


@pytest.mark.parametrize(("base_url", "env_name"), [
    ("https://api.kimi.com/coding/v1", "KIMI_API_KEY"),
    ("https://API.KIMI.COM:443/coding/v1", "KIMI_API_KEY"),
    ("https://api.kimi.com:8443/coding/v1", "MOONSHOT_API_KEY"),
    ("https://gateway.example/upstreams/api.kimi.com/v1", "MOONSHOT_API_KEY"),
    ("https://worker.api.kimi.com/v1", "MOONSHOT_API_KEY"),
])
def test_kimi_code_environment_key_requires_the_official_https_origin(base_url, env_name):
    binding = credentials._binding("kimi", "kimi", {"base_url": base_url})
    assert binding.env_names == (env_name,)


def test_typed_compatible_alias_uses_the_vendors_default_destination(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-openai")
    alias = credentials._binding("fast", "groq", {})
    assert alias == credentials._binding("fast", "groq", {"base_url": "https://api.groq.com/openai/v1"})
    assert alias.env_names == ("FAST_API_KEY", "GROQ_API_KEY")
    assert credentials._binding("openai", "groq", {}).env_names == ("GROQ_API_KEY",)
    assert credentials._binding("fast", "groq", {"api_key_env_var": "GROQ_WORK_KEY"}).env_names == ("GROQ_WORK_KEY",)


@pytest.mark.parametrize("startup_fails", [False, True])
async def test_terminal_key_store_is_shared_until_the_launcher_exits(monkeypatch, startup_fails):
    from wairu.cli.commands import run
    from wairu.sessions.session_history import SessionSelection

    binding = credentials._binding("openai", "openai", {})
    seen = []

    async def open_conversation(*, provider_keys, **options):
        seen.append(provider_keys)
        if len(seen) == 1:
            assert not provider_keys.has(binding)
            provider_keys.put(binding, "fixture-key")
            return SessionSelection("second", "saved-turn")
        assert provider_keys is seen[0] and provider_keys.has(binding)
        assert options["session_id"] == "second" and options["resume_turn"] == "saved-turn"
        if startup_fails:
            raise RuntimeError("Fixture startup failed")

    monkeypatch.setattr(run, "_run_interactive", open_conversation)
    if startup_fails:
        with pytest.raises(RuntimeError, match="Fixture startup failed"):
            await run._run_conversations()
    else:
        await run._run_conversations()
    assert len(seen) == 2 and not seen[0].has(binding)


async def test_cancelled_profile_reload_discards_only_the_candidate(monkeypatch):
    import asyncio

    from wairu.cli.commands import run
    from wairu.repl import config_reload

    checking = asyncio.Event()
    live = SimpleNamespace(cleanup=AsyncMock())
    candidate = SimpleNamespace(cleanup=AsyncMock())
    selection = SimpleNamespace(target_session="owner", persona=None)

    async def check(active, staged, persona):
        assert active is live and staged is candidate and persona is None
        checking.set()
        await asyncio.Future()

    async def terminal(*, prepare_reload, **options):
        assert options["prepared"] is None
        reload = asyncio.create_task(prepare_reload(live, selection))
        try:
            await asyncio.wait_for(checking.wait(), timeout=5)
        finally:
            reload.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reload
        live.cleanup.assert_not_awaited()

    monkeypatch.setattr(run, "_run_interactive", terminal)
    monkeypatch.setattr(run, "_prepare_interactive", AsyncMock(return_value=SimpleNamespace(session=candidate)))
    monkeypatch.setattr(run, "_load_config_early", lambda _: {})
    monkeypatch.setattr(config_reload, "check_prepared_reload", check)

    await run._run_conversations(config=None)

    candidate.cleanup.assert_awaited_once_with(discard=True)


@pytest.mark.asyncio
async def test_session_key_is_destination_bound_and_visible_without_vault_access(vault, session, monkeypatch):
    session._session_provider_keys = credentials.SessionProviderKeys()
    vault.unavailable = True
    result = await credentials.handle_credentials(session, "session kimi")
    assert "interactive session" in result
    session._ui.prompt_provider_secret.assert_awaited_once_with(
        "Enter session-only key for kimi (https://api.moonshot.ai): ",
    )
    assert credentials.credential_states(session)["kimi"] == "session key"
    assert "sample-keyring-value" not in (await credentials.handle_credentials(session, "list"))
    assert not vault.keys and not vault.reads

    def create(*, provider_api_key_resolver=None):
        raise AssertionError("Only the resolver is needed")

    resolve = credentials.llmcore_credential_options(
        create, session_keys=session._session_provider_keys,
    )["provider_api_key_resolver"]
    assert resolve("openai", "openai", {}) is None
    assert resolve("kimi", "kimi", {}) == "sample-keyring-value"
    assert resolve("kimi", "kimi", {"base_url": "https://different.example/v1"}) is None
    monkeypatch.setenv("MOONSHOT_API_KEY", "environment-fixture")
    assert resolve("kimi", "kimi", {}) is None
    assert credentials.credential_states(session)["kimi"] == "environment"
    monkeypatch.delenv("MOONSHOT_API_KEY")
    session._session_provider_keys.clear()
    assert resolve("kimi", "kimi", {}) is None


async def test_named_session_key_rechecks_destination_after_reading_file(tmp_path, monkeypatch, vault, session):
    instance = "openrouter"
    settings = {"type": "openrouter", "base_url": "https://original.example/v1"}
    binding = credentials._binding(instance, "openrouter", settings)
    session._session_provider_keys = credentials.SessionProviderKeys()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    source = tmp_path / "named keys.env"
    source.write_text("CHOSEN=fixture-selected-key\n")

    def provider_settings(_session, *, load_dotenv_file):
        assert not load_dotenv_file
        return {instance: settings.copy()}

    original_read = credentials._read_dotenv_key

    def redirected(path, variable):
        value = original_read(path, variable)
        settings["base_url"] = "https://changed.example/v1"
        return value

    monkeypatch.setattr(credentials, "_provider_settings", provider_settings)
    monkeypatch.setattr(credentials, "_read_dotenv_key", redirected)
    result = await credentials.handle_credentials(session, f'session {instance} --env-var CHOSEN --env-file "{source}"')
    assert "Provider settings changed" in result and "fixture-selected-key" not in result
    assert not session._session_provider_keys.has(binding)
    assert not session._session_provider_keys.has(credentials._binding(instance, "openrouter", settings))
    session._ui.prompt_provider_secret.assert_not_awaited()
    session._ensure_provider_ready.assert_not_awaited()
    assert not vault.keys and not vault.reads


async def test_remove_forgets_launch_key_when_the_keyring_is_unavailable(vault, session, monkeypatch):
    binding = credentials._binding("openai", "openai", {})
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(binding, "sample-temporary-secret")
    vault.unavailable = True
    session._model_catalogs = {"openai": object(), "kimi": object()}

    message = await credentials.handle_credentials(session, "remove OPENAI")
    assert "Removed the session key for openai" in message and "Vault removal could not be confirmed" in message
    assert "Reopen Wairu" in message and "sample-temporary-secret" not in message
    assert not keys.has(binding) and list(session._model_catalogs) == ["kimi"]
    assert credentials.credential_states(session)["openai"] == "missing"
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-external-key")
    assert credentials.credential_states(session)["openai"] == "environment"


async def test_remove_clears_launch_key_and_only_the_current_vault_destination(vault, session, monkeypatch):
    current = {"type": "openai", "base_url": "https://current.example/v1"}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _: {"openai": current})
    old = credentials._binding("openai", "openai", {})
    new = credentials._binding("openai", "openai", current)
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(old, "previous-destination-memory-key")
    vault.put(old, "previous-destination-vault-key")
    vault.put(new, "current-destination-vault-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-external-key")

    message = await credentials.handle_credentials(session, "remove openai")
    assert "Removed the session key" in message and "Removed the saved credential" in message
    assert "The environment credential remains available" in message
    assert not keys.has(old)
    assert vault.status(old) == "saved" and vault.status(new) == "missing"


async def test_saving_a_vault_key_supersedes_a_matching_launch_key(vault, session):
    binding = credentials._binding("openai", "openai", {})
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(binding, "previous-session-secret")

    message = await credentials.handle_credentials(session, "add openai")
    assert "Saved the credential" in message and "Reopen Wairu" in message
    assert not keys.has(binding) and vault.lookup(binding) == "sample-keyring-value"
    assert credentials.credential_states(session)["openai"] == "saved"


@pytest.mark.parametrize("vault_state", ["missing", "same", "different", "unavailable", "unverified"])
async def test_save_moves_the_current_session_key_only_after_verifying_the_vault(vault, session, monkeypatch, vault_state):
    binding = credentials._binding("openai", "openai", {})
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    key = "fixture-save-session-key"
    keys.put(binding, key)
    if vault_state == "same":
        vault.put(binding, key)
    elif vault_state == "different":
        vault.put(binding, "fixture-existing-vault-key")
    elif vault_state == "unavailable":
        vault.unavailable = True
    elif vault_state == "unverified":
        monkeypatch.setattr(vault, "lookup", lambda binding: None)

    message = await credentials.handle_credentials(session, "save openai")
    session._ui.prompt_provider_secret.assert_not_awaited()
    assert key not in message and "fixture-existing-vault-key" not in message
    if vault_state in {"missing", "same"}:
        assert "Saved the session key for openai" in message
        assert not keys.has(binding) and vault.keys[binding.fingerprint] == key
        assert credentials.credential_states(session)["openai"] == "saved"
    else:
        assert "Saved the session key" not in message
        assert keys.lookup(binding) == key
        if vault_state == "different":
            assert "/auth add openai" in message and vault.keys[binding.fingerprint] == "fixture-existing-vault-key"


@pytest.mark.parametrize("route", ["direct", "manifest", "pool", "pool-offline", "preset"])
async def test_background_launch_refuses_session_only_routes_until_the_key_is_saved(vault, session, tmp_path, monkeypatch, route):
    from wairu.repl.swarm_launch import OperatorSwarmLaunch
    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    binding = credentials._binding("openai", "openai", {})
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    key = "fixture-worker-session-key"
    keys.put(binding, key)
    session.session_id = "owner"
    session.config_path = None
    session.get_session_info = lambda: {"provider": "openai", "model": "gpt-4.1-mini"}
    args = '--task "Inspect first file" --task "Inspect second file"'
    if route == "manifest":
        manifest = tmp_path / "reviews.json"
        manifest.write_text(json.dumps({"description": "Review", "prompt_template": "Inspect {{item}}",
                                        "items": ["first file", "second file"], "model": "openai:gpt-4.1-mini"}))
        args = "--manifest reviews.json"
    elif route in {"pool", "pool-offline"}:
        session.config_path = tmp_path / "wairu.toml"
        session.config_path.write_text('[routing.pools.review]\ntargets=["openai:gpt-4.1-mini#openai"]\n')
        if route == "pool-offline":
            session._llmcore = None
        else:
            session._llmcore.routing = SimpleNamespace(pools=lambda: {"review": ["kimi:kimi-k2.5"]})
        budget = BudgetLedger(default_journal(), str(tmp_path)).create(cap=1_000_000, output_limit=200)
        args += f" --model pool:review --budget {budget}"
    elif route == "preset":
        session.config_path = tmp_path / "wairu.toml"
        session.config_path.write_text('[wairu.swarm.presets.review.workers.reader]\nroute="openai/gpt-4.1-mini"\n')
        session._grimoire_runtime = object()
        args += " --preset review"

    calls = []

    def start(jobs, argv, **options):
        calls.append((argv, options))
        return {"job_id": options["job_id"]}

    monkeypatch.setattr(ProcessJobs, "start", start)
    launch = OperatorSwarmLaunch.for_session(session, args)
    with pytest.raises(ValueError, match=r"session-only keys for openai.* /auth save openai"):
        launch.queue()
    assert calls == [] and vault.reads == [] and vault.keys == {}

    assert "Saved the session key" in await credentials.handle_credentials(session, "save openai")
    assert "Background swarm" in launch.queue()
    assert len(calls) == 1 and key not in repr(calls)


def test_background_recovery_checks_saved_pool_instances(vault, session, monkeypatch, tmp_path):
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.operator_swarm_jobs import require_detached_credentials

    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(credentials._binding("openai", "openai", {}), "fixture-session-key")
    session.config_path = tmp_path / "wairu.toml"
    session.config_path.write_text('[routing.pools.review]\ntargets=["kimi:kimi-k2.5"]\n')
    saved = CodingPool("review", [{"provider": "openai", "instance": "openai"}], "admitted")

    require_detached_credentials(session, lambda: ["pool:review"])
    with pytest.raises(ValueError, match="/auth save openai"):
        require_detached_credentials(session, lambda: [saved])
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-exported-key")
    require_detached_credentials(session, lambda: [saved])
    assert vault.reads == []


async def test_detached_model_picker_requires_a_keyring_or_environment_source(vault, session, monkeypatch):
    from wairu.repl.route_picker import ensure_provider_credential

    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(credentials._binding("openai", "openai", {}), "fixture-session-key")
    with pytest.raises(ValueError, match="/auth save openai"):
        await ensure_provider_credential(session, "openai", detached=True)
    session._ui.prompt_provider_secret.assert_not_awaited()
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-exported-key")
    await ensure_provider_credential(session, "openai", detached=True)


def test_background_review_recovery_reuses_receipt_before_checking_credentials(vault, session, tmp_path, monkeypatch):
    import sys
    from uuid import uuid4

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.operator_swarm_jobs import require_detached_credentials
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_job_launch import ReviewLaunch
    from wairu.sessions.swarm_routes import MemberRoute

    binding = credentials._binding("openai", "openai", {})
    keys = session._session_provider_keys = credentials.SessionProviderKeys()
    keys.put(binding, "fixture-session-key")
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    grant = "openai/gpt-4.1-mini"
    route = MemberRoute(grant, "openai", "openai", "1" * 64)
    launch = ReviewLaunch(jobs.workspace, uuid4().hex, 1, uuid4().hex, {
        "manifest": {"description": "Review", "prompt_template": "Check {{item}}",
                     "items": ["first", "second"], "model": grant},
        "budget": None, "reader_roots": {"list_dir": [jobs.workspace]}, "routes": {grant: route.record()},
        "config": None, "interpreter": sys.executable, "timeout_seconds": 60,
    })
    starts = []
    checks = []

    def spawn(argv, **_options):
        starts.append(argv)
        return SimpleNamespace(wait=lambda: None)

    def check(routes):
        checks.extend(routes)
        require_detached_credentials(session, lambda: routes)

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", spawn)
    with pytest.raises(credentials.DetachedReviewCredentialsError, match="/auth save openai"):
        launch.start(jobs, credential_check=check)
    assert checks == [route] and starts == [] and jobs.list() == []

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-exported-key")
    admitted = launch.start(jobs, credential_check=check)
    monkeypatch.delenv("OPENAI_API_KEY")
    assert launch.start(jobs, credential_check=check) == admitted
    assert checks == [route, route] and len(starts) == 1 and vault.reads == []


@pytest.mark.parametrize("storage", ["session", "vault", None])
async def test_picker_can_choose_storage_or_cancel_with_keyring_available(vault, session, storage):
    session._session_provider_keys = credentials.SessionProviderKeys()
    choose = session._ui.prompt_provider_key_storage = AsyncMock(return_value=storage)
    saved, message = await credentials.register_provider_credential(session, "kimi", allow_session=True)
    choose.assert_awaited_once_with("kimi")
    if storage is None:
        assert not saved and message == "Credential setup cancelled."
        session._ui.prompt_provider_secret.assert_not_awaited()
    else:
        assert saved
        session._ui.prompt_provider_secret.assert_awaited_once()
    assert bool(vault.keys) is (storage == "vault")
    source = {"session": "session key", "vault": "saved", None: "missing"}
    assert credentials.credential_states(session)["kimi"] == source[storage]
    assert "sample-keyring-value" not in message


async def test_picker_import_rechecks_destination_before_reading_file(tmp_path, vault, session, monkeypatch):
    settings = {"kimi": {"type": "kimi", "base_url": "https://original.example/v1"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _, **_kwargs: settings)
    session._session_provider_keys = credentials.SessionProviderKeys()
    session._ui.prompt_provider_key_storage = AsyncMock(return_value="file-vault")
    read = AsyncMock()
    monkeypatch.setattr(credentials, "_read_dotenv_key", read)

    async def source(prompt):
        if prompt.startswith("Dotenv file path"):
            return str(tmp_path / "keys.env")
        settings["kimi"]["base_url"] = "https://changed.example/v1"
        return "KIMI_API_KEY"

    session._ui.prompt_provider_secret = source
    saved, message = await credentials.register_provider_credential(session, "kimi", allow_session=True)
    assert not saved and "destination changed" in message
    read.assert_not_called()
    assert not vault.keys


async def test_keyring_write_rejects_a_destination_change_during_entry(vault, session, monkeypatch):
    settings = {"kimi": {"type": "kimi"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _: settings)

    async def read(_prompt):
        settings["kimi"]["base_url"] = "https://different.example/v1"
        return "sample-keyring-value"

    session._ui.prompt_provider_secret = read
    saved, message = await credentials.register_provider_credential(session, "kimi")
    assert not saved and "Provider settings changed" in message
    assert not vault.keys


async def test_key_menu_adds_and_rotates_credentials_without_selecting_a_route(vault, session, monkeypatch):
    session._session_provider_keys = credentials.SessionProviderKeys()
    prompt = session._ui.prompt_provider_secret
    missing = credentials.provider_key_menu(session, "kimi")
    assert missing.source == "missing" and set(missing.actions()) == {"session", "add", "file-session", "file-vault"}
    assert "Destination · https://api.moonshot.ai" in missing.details()
    assert "interactive session" in await credentials.apply_provider_key_action(session, missing, "session")
    temporary = credentials.provider_key_menu(session, "kimi")
    assert temporary.source == "session key" and "save" in temporary.actions()
    assert "Saved the session key" in await credentials.apply_provider_key_action(session, temporary, "save")
    saved = credentials.provider_key_menu(session, "kimi")
    assert saved.source == "saved" and prompt.await_count == 1
    prompt.return_value = "sample-replacement-key"
    message = await credentials.apply_provider_key_action(session, saved, "add")
    assert "Saved the credential" in message and prompt.await_count == 2
    assert "sample-" not in message
    session._ensure_provider_ready.assert_not_awaited()
    monkeypatch.setenv("MOONSHOT_API_KEY", "sample-environment-key")
    env = credentials.provider_key_menu(session, "kimi")
    assert env.source == "environment" and env.environment == "MOONSHOT_API_KEY" and not env.actions()
    with pytest.raises(credentials.CredentialError, match="source or destination changed"):
        await credentials.apply_provider_key_action(session, saved, "remove")
    assert list(vault.keys.values()) == ["sample-replacement-key"]


async def test_key_menu_imports_without_switching_the_active_route(tmp_path, vault, session, monkeypatch):
    settings = {"kimi": {"type": "kimi"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _, **_kwargs: settings)
    session.provider = "openai"
    session._session_provider_keys = credentials.SessionProviderKeys()
    source = tmp_path / "local keys.env"
    source.write_text("FIRST=unused-key\nOTHER_KIMI_KEY=selected-key\n")
    session._ui.prompt_provider_secret = AsyncMock(side_effect=[str(source), "OTHER_KIMI_KEY"])
    menu = credentials.provider_key_menu(session, "kimi")
    message = await credentials.apply_provider_key_action(session, menu, "file-session")
    assert "this interactive session" in message and "selected-key" not in message
    assert session._session_provider_keys.lookup(menu.binding) == "selected-key"
    assert session.provider == "openai" and not vault.keys
    session._ensure_provider_ready.assert_not_awaited()


async def test_key_menu_rejects_removal_after_the_destination_changed(vault, session, monkeypatch):
    settings = {"kimi": {"type": "kimi", "base_url": "https://first.example/v1"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _: settings)
    first = credentials._binding("kimi", "kimi", settings["kimi"])
    vault.put(first, "first-key")
    menu = credentials.provider_key_menu(session, "kimi")
    settings["kimi"]["base_url"] = "https://second.example/v1"
    second = credentials._binding("kimi", "kimi", settings["kimi"])
    vault.put(second, "second-key")
    with pytest.raises(credentials.CredentialError, match="source or destination changed"):
        await credentials.apply_provider_key_action(session, menu, "remove")
    assert set(vault.keys.values()) == {"first-key", "second-key"}
    assert "Removed" in await credentials.apply_provider_key_action(
        session, credentials.provider_key_menu(session, "kimi"), "remove",
    )
    assert list(vault.keys.values()) == ["first-key"]


def test_provider_process_filters_keys_and_retains_unrelated_environment(monkeypatch):
    selector = "LLMCORE_PROVIDERS__GATEWAY__API_KEY_ENV_VAR"
    protected = {
        "OPENROUTER_API_KEY": "default",
        "OPENROUTER_API_KEY_NEW": "alternate",
        "CHAT_SERVICE_PRIVATE": "profile",
        "EMBEDDING_SERVICE_PRIVATE": "embedding",
        "SEARCH_SERVICE_PRIVATE": "search",
        "RUNTIME_GATEWAY_PRIVATE": "selected",
        "LLMCORE_SEARCH_PROVIDERS__SERPER__API_KEY": "inline",
        selector: "RUNTIME_GATEWAY_PRIVATE",
    }
    for key, value in protected.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("WAIRU_TEST_PUBLIC_ENV", "visible")
    config = {
        "providers": {"gateway": {"api_key_env_var": "CHAT_SERVICE_PRIVATE"}},
        "embedding": {"openai": {"api_key_env_var": "EMBEDDING_SERVICE_PRIVATE"}},
        "search_providers": {"serper": {"api_key_env_var": "SEARCH_SERVICE_PRIVATE"}},
    }
    client = SimpleNamespace(config=config)
    filtered = credentials.provider_command_environment(client)
    assert not protected.keys() & filtered.keys()
    assert filtered["WAIRU_TEST_PUBLIC_ENV"] == "visible"
    assert {key: os.environ[key] for key in protected} == protected


def test_secret_tool_uses_only_stdin_for_key(monkeypatch):
    from subprocess import CompletedProcess

    captured = []
    monkeypatch.setattr(credentials.shutil, "which", lambda exe: f"/usr/bin/{exe}")

    def run(args, **kwargs):
        captured.append((args, kwargs))
        data = [[], []] if "SearchItems" in args else ["/org/freedesktop/secrets/collection/login"]
        return CompletedProcess(args, 0, stdout=json.dumps({"data": data}))

    monkeypatch.setattr(credentials.subprocess, "run", run)
    vault = credentials.SecretServiceKeyring()
    vault.put(credentials._binding("openai", "openai", {}), "sample-keyring-value")
    assert all("sample-keyring-value" not in repr(args) for args, _ in captured)
    assert captured[-1][1]["input"] == "sample-keyring-value"


def test_vault_removal_does_not_delete_a_matching_item_from_another_collection(monkeypatch):
    from subprocess import CompletedProcess

    monkeypatch.setattr(credentials.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    collection = "/org/freedesktop/secrets/collection/login"
    owned, other = f"{collection}/1", "/org/freedesktop/secrets/collection/session/2"
    items = [owned, other]
    removed = []

    def run(args, **kwargs):
        if "ReadAlias" in args:
            data = [collection]
        elif "SearchItems" in args:
            data = [items, []]
        elif "Delete" in args:
            item = args[6]
            removed.append(item)
            items.remove(item)
            data = ["/"]
        else:
            raise AssertionError("A global secret-tool operation was attempted for ambiguous keys")
        return CompletedProcess(args, 0, stdout=json.dumps({"data": data}))

    monkeypatch.setattr(credentials.subprocess, "run", run)
    vault = credentials.SecretServiceKeyring()
    binding = credentials._binding("openai", "openai", {})
    assert vault.lookup(binding) is None
    assert vault.status(binding) in credentials.NEEDS_PROVIDER_KEY
    with pytest.raises(credentials.CredentialError, match="Matching keys exist"):
        vault.put(binding, "fixture-secret")
    assert vault.remove(binding) and removed == [owned] and items == [other]
    assert not vault.remove(binding) and vault.lookup(binding) is None


def test_vault_lookup_discards_a_result_when_the_matching_item_changed(monkeypatch):
    from subprocess import CompletedProcess

    monkeypatch.setattr(credentials.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    collection = "/org/freedesktop/secrets/collection/login"
    item = f"{collection}/1"

    def run(args, **kwargs):
        nonlocal item
        if "lookup" in args:
            item = f"{collection}/2"
            return CompletedProcess(args, 0, stdout="fixture-vault-value\n")
        data = [[item], []] if "SearchItems" in args else [collection]
        return CompletedProcess(args, 0, stdout=json.dumps({"data": data}))

    monkeypatch.setattr(credentials.subprocess, "run", run)
    vault = credentials.SecretServiceKeyring()
    assert vault.lookup(credentials._binding("openai", "openai", {})) is None
    assert item == f"{collection}/2"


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


def test_cli_auth_uses_the_selected_profile_without_opening_a_provider(tmp_path, monkeypatch, vault):
    from llmcore.api import LLMCore

    from wairu.cli.main import app
    from wairu.repl.catalog_cache import SavedCatalog, cache_profile, read_saved_catalogs, write_saved_catalog

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("CHOICE_KEY", raising=False)
    initialize = AsyncMock(side_effect=AssertionError("auth must not initialize a model"))
    monkeypatch.setattr(LLMCore, "create", initialize)
    profile = tmp_path / "profile.toml"
    profile.write_text(
        '[providers.gateway]\ntype = "openrouter"\nbase_url = "https://gateway.example/v2"\n'
        'api_key_env_var = "CHOICE_KEY"\n'
    )
    previous = credentials._binding("gateway", "openrouter", {"base_url": "https://gateway.example/v1"})
    vault.put(previous, "old-gateway-key")
    scope = cache_profile(profile)
    assert write_saved_catalog(scope, "gateway", 1, SavedCatalog("gateway", 1, ("before/rotation",)))
    assert "gateway" in read_saved_catalogs(scope, {"gateway": "gateway"})
    runner = CliRunner()

    def auth(*args, **kwargs):
        return runner.invoke(app, ["--config", str(profile), "auth", *args], **kwargs)

    listing = auth("list", "gateway", "--json")
    assert listing.exit_code == 0, listing.output
    assert json.loads(listing.stdout) == {"providers": [{
        "instance": "gateway", "adapter": "openrouter", "source": "missing",
        "destination": "https://gateway.example", "environment_variable": "CHOICE_KEY",
    }]}
    pasted = auth("add", "gateway", input="unsafe-pipe-secret\n")
    assert pasted.exit_code == 1 and "interactive terminal" in pasted.stderr
    assert "unsafe-pipe-secret" not in pasted.output and len(vault.keys) == 1

    prompt = AsyncMock(return_value="new-gateway-key")
    monkeypatch.setattr(credentials, "read_provider_secret", prompt)
    added = auth("add", "gateway")
    assert added.exit_code == 0 and "Saved the credential" in added.stdout
    prompt.assert_awaited_once_with("Enter key for gateway (https://gateway.example): ")
    assert "gateway" not in read_saved_catalogs(scope, {"gateway": "gateway"})
    saved = auth("list", "gateway", "--json")
    assert json.loads(saved.stdout)["providers"][0]["source"] == "saved"
    monkeypatch.setenv("CHOICE_KEY", "fixture-shell-key")
    removed = auth("remove", "gateway")
    assert removed.exit_code == 0 and "environment credential remains available" in removed.stdout
    repeat = auth("remove", "gateway")
    assert repeat.exit_code == 0 and "No saved credential" in repeat.stdout
    assert vault.keys == {previous.fingerprint: "old-gateway-key"} and not vault.reads
    assert all(secret not in result.output for result in (listing, added, saved, removed, repeat)
               for secret in ("old-gateway-key", "new-gateway-key", "fixture-shell-key"))
    initialize.assert_not_called()


def test_cli_auth_imports_one_dotenv_key_into_the_exact_destination(tmp_path, monkeypatch, vault):
    from llmcore.api import LLMCore

    from wairu.cli.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    variable = "OPENROUTER_API_KEY_NEW"
    for name in ("OPENROUTER_API_KEY", "GATEWAY_API_KEY", variable, "LLMCORE_PROVIDERS__GATEWAY__BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DOTENV_FIXTURE_LITERAL", "would-be-expanded")
    prompt = AsyncMock(side_effect=AssertionError("Named import must not prompt"))
    monkeypatch.setattr(credentials, "read_provider_secret", prompt)
    monkeypatch.setattr(LLMCore, "create", AsyncMock(side_effect=AssertionError("Import must stay offline")))
    profile = tmp_path / "profile.toml"
    profile.write_text('[providers.gateway]\ntype="openrouter"\nbase_url="https://intended.example/v1"\n')
    source = tmp_path / ".env"
    selected = "fixture-${DOTENV_FIXTURE_LITERAL}"
    source.write_text(
        f'OPENROUTER_API_KEY="old-fixture-value"\nexport {variable}=\'{selected}\'\n'
        'LLMCORE_PROVIDERS__GATEWAY__BASE_URL=https://ambient.example/v1\n'
        'EMPTY_VALUE=\nINVALID_VALUE="fixture key with spaces"\n',
    )
    binding = credentials._binding("gateway", "openrouter", {"base_url": "https://intended.example/v1"})
    vault.put(binding, "previous-value")
    runner = CliRunner()

    def add(*flags):
        return runner.invoke(app, ["--config", str(profile), "auth", "add", "gateway", *flags])

    assert add("--env-file", str(source)).exit_code == 2
    assert add("--env-var", variable).exit_code == 2
    for rejected in ("missing", "EMPTY_VALUE", "INVALID_VALUE", "INVALID VALUE"):
        result = add("--env-file", str(source), "--env-var", rejected)
        assert result.exit_code == 1, result.output
        assert vault.keys == {binding.fingerprint: "previous-value"}
    assert add("--env-file", str(tmp_path), "--env-var", variable).exit_code == 1
    added = add("--env-file", str(source), "--env-var", variable)
    assert added.exit_code == 0
    assert added.stdout.strip() == "Saved the credential for gateway (https://intended.example) in the system keyring."
    assert vault.keys == {binding.fingerprint: selected} and not vault.reads
    assert "ambient.example" not in added.output and selected not in added.output
    assert "would-be-expanded" not in added.output and "old-fixture-value" not in added.output
    assert selected not in profile.read_text()
    assert variable not in os.environ and "OPENROUTER_API_KEY" not in os.environ
    assert "LLMCORE_PROVIDERS__GATEWAY__BASE_URL" not in os.environ
    prompt.assert_not_called()


def test_cli_auth_rechecks_destination_before_storing_the_import(tmp_path, monkeypatch, vault):
    from wairu.cli.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LLMCORE_PROVIDERS__GATEWAY__BASE_URL", raising=False)
    profile = tmp_path / "profile.toml"
    original = '[providers.gateway]\ntype="openrouter"\nbase_url="https://original.example/v1"\n'
    profile.write_text(original)
    source = tmp_path / "keys.env"
    source.write_text("CHOSEN_KEY=fixture-import-only\n")
    read = credentials._read_dotenv_key

    def redirected(path, variable):
        key = read(path, variable)
        profile.write_text(original.replace("original.example", "changed-destination.example"))
        return key

    monkeypatch.setattr(credentials, "_read_dotenv_key", redirected)
    result = CliRunner().invoke(app, ["--config", str(profile), "auth", "add", "gateway",
                                     "--env-file", str(source), "--env-var", "CHOSEN_KEY"])
    assert result.exit_code == 1 and "Provider settings changed during credential setup" in result.stderr
    assert "fixture-import-only" not in result.output and not vault.keys


def test_cli_auth_reports_keyring_failures_and_rejects_unknown_instances(tmp_path, monkeypatch, vault):
    from wairu.cli.main import app

    monkeypatch.setenv("HOME", str(tmp_path))
    vault.unavailable = True
    runner = CliRunner()
    failure = runner.invoke(app, ["auth", "remove", "openai"])
    assert failure.exit_code == 1 and "keyring unavailable" in failure.stderr
    for arguments in (["list", "unknown-instance", "--json"], ["add", "unknown-instance"]):
        failure = runner.invoke(app, ["auth", *arguments])
        assert failure.exit_code == 1 and "Unknown provider instance" in failure.stderr
        assert "unknown-instance" not in failure.output


async def test_status_distinguishes_keys_clients_and_cards_without_fetching_secrets(tmp_path, monkeypatch, vault):
    from wairu.provider_status import provider_status
    from wairu.repl.usage_stats import status_rows

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "environment-secret-fixture")
    profile = tmp_path / "profile.toml"
    profile.write_text(
        '[wairu]\ndefault_provider = "gateway"\n'
        '[providers.gateway]\ntype = "openrouter"\n'
        'base_url = "https://gateway.example/private-endpoint/v1"\ndefault_model = "team/team-chat"\n'
        '[providers.unknown]\ntype = "unknown-adapter"\napi_key = "configured-secret-fixture"\n'
    )
    vault.put(credentials._binding("gateway", "openrouter", {
        "base_url": "https://gateway.example/private-endpoint/v1",
    }), "keyring-secret-fixture")
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    live = SimpleNamespace(
        config_path=profile,
        _llmcore=SimpleNamespace(get_available_providers=lambda: ["openai"]),
        get_session_info=lambda: {"provider": "openai", "model": "gpt-4o"},
    )
    view = provider_status(session=live)
    rows = {row["instance"]: row for row in view["providers"]}
    assert view["configured_default"] == {"provider": "gateway", "model": "team/team-chat"}
    assert view["selected_route"] == {"provider": "openai", "model": "gpt-4o"}
    assert view["backend"] == "untested"
    assert rows["gateway"]["credential"] == "saved" and rows["gateway"]["loaded"] is False
    assert rows["gateway"]["model_card"] is None
    assert rows["openai"]["credential"] == "environment" and rows["openai"]["loaded"] is True
    assert rows["openai"]["model_card"]["tool_calling"] is True
    assert rows["unknown"]["configured"] and not rows["unknown"]["adapter_registered"]
    assert rows["unknown"]["credential"] is None
    assert "secret-fixture" not in json.dumps(view) and "private-endpoint" not in json.dumps(view)
    report = dict(await status_rows(live, "providers gateway"))
    assert report["Configured default"] == "gateway:team/team-chat"
    assert "credentials: saved" in report["gateway"] and "client not loaded" in report["gateway"]
    assert "openai" not in report and not vault.reads


@pytest.mark.parametrize("legacy", [False, True])
def test_status_uses_instance_card_before_the_registered_namespace(tmp_path, monkeypatch, vault, legacy):
    from llmcore import model_cards
    from llmcore.providers import manager
    from wairu.provider_status import provider_status

    class CustomAdapter:
        model_card_provider = "custom-cards"

    monkeypatch.setitem(vars(manager), "PROVIDER_MAP", {"extension": CustomAdapter})
    if legacy:
        monkeypatch.delattr(manager, "provider_model_card_namespace", raising=False)
        monkeypatch.delattr(manager, "get_provider_type", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / "profile.toml"
    profile.write_text(
        '[providers.office]\ntype = "extension"\ndefault_model = "office-model"\n'
        '[providers.lab]\ntype = "extension"\ndefault_model = "shared-model"\n'
        '[providers.unknown]\ntype = "absent"\ndefault_model = "office-model"\n'
    )
    card = SimpleNamespace(
        capabilities=SimpleNamespace(function_calling=True, reasoning=False),
        context=SimpleNamespace(max_input_tokens=4096),
    )
    cards = {
        ("office", "office-model"): card,
        ("custom-cards", "office-model"): card,
        ("custom-cards", "shared-model"): card,
        ("unknown", "office-model"): card,
    }
    registry = SimpleNamespace(get=lambda namespace, model: cards.get((namespace, model)))
    monkeypatch.setattr(model_cards, "get_model_card_registry", lambda: registry)

    rows = {row["instance"]: row for row in provider_status(profile)["providers"]}
    assert rows["office"]["adapter_registered"] and rows["office"]["model_card"]["namespace"] == "office"
    assert rows["lab"]["adapter_registered"] and rows["lab"]["model_card"]["namespace"] == "custom-cards"
    assert rows["unknown"]["adapter_registered"] is False
    assert rows["unknown"]["model_card"] is None


@pytest.mark.parametrize("destination", ["session", "vault"])
async def test_recovery_set_key_from_file_aborts_on_a_stale_review(tmp_path, monkeypatch, vault, session, destination):
    from wairu.repl.recovery import RecoveryReview, TurnRecovery

    instance = "kimi"
    settings = {instance: {"type": "kimi"}}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _session, **_kwargs: settings)
    monkeypatch.setattr(credentials, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True)))
    source = tmp_path / "keys.env"
    source.write_text("KIMI_API_KEY=fixture-dotenv-secret\n")
    session._session_provider_keys = credentials.SessionProviderKeys()
    vault.unavailable = destination == "session"
    binding = credentials._binding(instance, "kimi", settings[instance])
    session._ui.prompt_provider_key_storage = AsyncMock(
        return_value="file-session" if destination == "session" else "file-vault",
    )
    read_dotenv = Mock()
    monkeypatch.setattr(credentials, "_read_dotenv_key", read_dotenv)

    snapshot = {"turn_id": "turn", "coordinator_active": False, "credential_required": {"provider": instance}}
    review = RecoveryReview(str(tmp_path), "turn", 3)
    stale = RecoveryReview(str(tmp_path), "turn", 4)
    view = {"latest": snapshot, "cursor": review}

    async def inspect():
        return view["latest"], view["cursor"]

    async def hidden(prompt):
        if prompt.startswith("Dotenv file path"):
            return str(source)
        view.update(latest={**snapshot}, cursor=stale)  # version moves as the variable prompt completes
        return "KIMI_API_KEY"

    recovery = TurnRecovery(session)
    recovery.inspect = inspect
    session._ui.prompt_provider_secret = hidden

    message = await recovery.configure_provider(review)
    assert "Turn changed" in message and "fixture-dotenv-secret" not in message
    read_dotenv.assert_not_called()
    assert not vault.keys and not vault.reads
    assert not session._session_provider_keys.has(binding)
    session._ui.prompt_provider_key_storage.assert_awaited_once_with(
        instance, **({} if destination == "vault" else {"vault_available": False}),
    )
    session._ensure_provider_ready.assert_not_awaited()
