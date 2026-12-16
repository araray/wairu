"""Provider and effort selection through Wairu's normal interactive path."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks import replacement
from wairu.repl.catalog_cache import CatalogModelDetails, read_saved_catalogs
from wairu.repl.model_catalog import discovered_efforts, discovered_models, has_current_catalog
from wairu.repl.route_picker import (
    apply_route,
    choose_route,
    close_provider_draft,
    current_route,
    effort_choices,
    parse_model_reference,
    prepare_provider_selection,
    provider_choices,
    route_candidates,
)
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import default_journal


class Script:
    def __init__(self, *, use_tool=False):
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.use_tool = use_tool

    def answer(self, body):
        if self.use_tool and len(self.requests) == 1:
            assert any(tool["function"]["name"] == "read_file_lines" for tool in body["tools"])
            return "read-source", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        return "Wairu route verified."


def setup_workspace(tmp_path, monkeypatch, base, *, startup, name, adapter, model):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("WAIRU_PICKER_FIXTURE_KEY", "test-key-loopback-only")
    config = tmp_path / "test.toml"
    config.write_text(
        f'[llmcore]\ndefault_provider="{startup}"\n'
        f'[providers.{name}]\ntype="{adapter}"\ndefault_model="{model}"\nbase_url="{base}/v1"\n'
        'api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\nthinking="disabled"\n'
        '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
        f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        '[wairu.protocol]\ntool_loop="coding"\n'
    )
    return config


@pytest.mark.parametrize("operation", ["select", "cancel", "probe", "bootstrap"])
async def test_stored_key_lookup_leaves_the_route_picker_responsive(tmp_path, monkeypatch, operation):
    from wairu import credentials

    entered = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    lookup_threads = []

    class Keyring:
        ready = False

        def persistent_collection(self):
            return "/fixture/vault"

        def status(self, binding):
            return "saved" if self.ready else "missing"

        def lookup(self, binding):
            if not self.ready or binding.instance != "stored":
                return None
            lookup_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(entered.set)
            try:
                if lookup_threads[-1] != loop_thread:
                    assert release.wait(5)
                return "test-stored-key-loopback-only"
            finally:
                loop.call_soon_threadsafe(finished.set)

    vault = Keyring()
    monkeypatch.setattr(credentials, "_system_keyring", lambda: vault)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="startup", name="startup",
                                 adapter="openai", model="gpt-4.1-mini")
        config.write_text(config.read_text() + (
            f'\n[providers.stored]\ntype="deepseek"\nbase_url="{base}/v1"\n'
            'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_MISSING_KEY"\n'
        ))
        monkeypatch.delenv("WAIRU_TEST_MISSING_KEY", raising=False)
        startup = "unavailable-startup" if operation == "bootstrap" else "startup"
        session = REPLSession(config_path=config, provider=startup, enable_tui=False)
        await session.initialize()
        client = session._llmcore
        assert (client is None) == (operation == "bootstrap")
        if client is not None:
            assert "stored" not in client.get_available_providers()
        previous = current_route(session)
        vault.ready = True

        async def probe():
            settings = client.config.get("providers.stored")
            async with credentials.open_provider_instance("stored", settings) as provider:
                assert provider._client.api_key == "test-stored-key-loopback-only"

        pending = asyncio.create_task(probe() if operation == "probe" else
                                      session.process_input("/model stored:deepseek-chat"))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert len(lookup_threads) == 1 and lookup_threads[0] != loop_thread
            assert not pending.done()
            assert session._llmcore is client
            if client is not None:
                assert "stored" not in client.get_available_providers()
            assert current_route(session) == previous
            if operation == "cancel":
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                release.set()
                await asyncio.wait_for(finished.wait(), 5)
            else:
                release.set()
                await pending
            if operation in {"select", "bootstrap"}:
                assert current_route(session).provider == "stored"
                if client is not None:
                    assert session._llmcore is client
                assert await session._run_cognitive_cycle("Reply with the fixture answer.") == "Wairu route verified."
                [request] = fake.requests
                assert request["body"]["model"] == "deepseek-chat"
            else:
                assert current_route(session) == previous
                assert "stored" not in client.get_available_providers()
                assert not fake.requests
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)
            if session._llmcore is not None:
                await session._llmcore.close()


async def test_selecting_explicit_openai_model_recovers_from_unavailable_startup(tmp_path, monkeypatch):
    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="unavailable-startup", name="openai",
                                 adapter="openai", model="gpt-4.1-mini")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key-loopback-only")
        # This case exercises discovery and real SDK transport through the conventional env name.
        config.write_text(config.read_text().replace('api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n', ''))
        session = REPLSession(config_path=config, provider="unavailable-startup", enable_tui=False)
        await session.initialize()
        assert session._llmcore is None
        assert "Provider instance unavailable-startup is missing from this profile" in session.startup_route_notice
        try:
            assert parse_model_reference(session, "openai:gpt-6-luna") == ("openai", "gpt-6-luna")
            with monkeypatch.context() as fault:
                fault.setattr(session, "_build_route_client", AsyncMock(side_effect=RuntimeError("private failure")))
                with pytest.raises(ValueError, match="/status providers openai") as failure:
                    await apply_route(session, provider="openai", model="gpt-6-luna")
                assert "private failure" not in str(failure.value)
                assert "key source: environment" in str(failure.value)
                assert "test-openai-key-loopback-only" not in str(failure.value)
                assert session._llmcore is None and current_route(session).provider == "unavailable-startup"
            await session.process_input("/model openai:gpt-6-luna")
            assert session._tool_dispatcher is not None
            assert session.get_session_info()["provider"] == "openai"
            response = await session._run_cognitive_cycle("Reply with the fixture answer.")
        finally:
            if session._llmcore is not None:
                await session._llmcore.close()
    assert response == "Wairu route verified."
    [request] = fake.requests
    assert request["body"]["model"] == "gpt-6-luna"
    assert fake.failures == []


@pytest.mark.parametrize(("adapter", "selected_model"), [("deepseek", "deepseek-chat"), ("openai", "gpt-4.1-mini")])
async def test_delegated_tasks_use_the_provider_selected_after_startup(tmp_path, monkeypatch, adapter, selected_model):
    single = "Delegate one workspace read."
    parallel = "Delegate two parallel workspace reads."
    evidence = "Exact evidence from the delegated file read."

    class StartupGateway(Script):
        def answer(self, body):
            if any(row["role"] == "user" and row["content"].startswith("Task: Review ") for row in body["messages"]):
                return "Answered by the startup gateway. GOAL_COMPLETE"
            return super().answer(body)

    class SelectedGateway(Script):
        def answer(self, body):
            assert body["model"] == selected_model
            messages, tools = body["messages"], body.get("tools", [])
            latest_user = next(message["content"] for message in reversed(messages) if message["role"] == "user")
            if latest_user.startswith("Task: Review "):
                names = {tool["function"]["name"] for tool in tools}
                assert names == {"read_file_lines"}
                return "read-evidence", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            if feedback := replacement.native_feedback(messages, "read-evidence"):
                assert evidence in feedback[-1][1]
                return "Checked the file. GOAL_COMPLETE"
            if latest_user == single:
                return "single-child", "task", {"description": "Review single", "tools": ["read_file_lines"]}
            if latest_user == parallel:
                return "parallel-children", "batch_task", {"tasks": [
                    {"description": f"Review {name}", "tools": ["read_file_lines"]} for name in ("first", "second")
                ]}
            if result := replacement.native_feedback(messages, "parallel-children"):
                assert all(row["ok"] for row in json.loads(result[-1][1])["results"])
                return "Parallel delegation finished."
            result = replacement.native_feedback(messages, "single-child")
            assert json.loads(result[-1][1])["ok"]
            return "Single delegation finished."

    primary, target = StartupGateway(), SelectedGateway()
    with replacement.serve(primary) as base, replacement.serve(target) as next_base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="deepseek", name="deepseek",
                                 adapter="deepseek", model=replacement.MODEL)
        (tmp_path / "evidence.txt").write_text(evidence + "\n")
        with config.open("a") as stream:
            stream.write(
                f'[providers.review-gateway]\ntype="{adapter}"\n'
                f'base_url="{next_base}/v1"\ndefault_model="{selected_model}"\n'
                'api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\nthinking="disabled"\n'
                '[wairu.subagents]\nenabled=true\nmax_parallel=2\nallow_tools=["read_file_lines"]\n'
            )
        session = REPLSession(config_path=config, provider="deepseek", enable_tui=False)
        await session.initialize()
        try:
            allow = AsyncMock(return_value=True)
            monkeypatch.setattr(session._tool_dispatcher, "_approval_callback", allow)
            assert await session._run_cognitive_cycle("Establish the initial conversation route.") == "Wairu route verified."
            await session.process_input(f"/model review-gateway:{selected_model}")
            assert current_route(session).provider == "review-gateway"
            assert await session._run_cognitive_cycle(single) == "Single delegation finished."
            assert await session._run_cognitive_cycle(parallel) == "Parallel delegation finished."
            assert [call.args[0].name for call in allow.await_args_list] == ["task", "batch_task"]
        finally:
            await session.cleanup()

    original_gateway_tasks = [
        row["content"] for request in primary.requests for row in request["body"]["messages"]
        if row["role"] == "user" and row["content"].startswith("Task: Review ")
    ]
    assert original_gateway_tasks == []
    assert len(primary.requests) == 1 and not primary.failures and not target.failures
    child_prompts = [row["content"] for request in target.requests for row in request["body"]["messages"]
                     if row["role"] == "user" and row["content"].startswith("Task: Review ")]
    assert set(child_prompts) == {"Task: Review single", "Task: Review first", "Task: Review second"}


async def test_startup_with_a_missing_key_names_the_provider_and_environment_variable(tmp_path, monkeypatch):
    from wairu.repl.usage_stats import status_rows

    config = setup_workspace(tmp_path, monkeypatch, "http://127.0.0.1:1", startup="openai", name="openai",
                             adapter="openai", model="gpt-4.1-mini")
    monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    session = REPLSession(config_path=config, provider="openai", enable_tui=False)
    await session.initialize()
    try:
        assert session.needs_model_selection
        assert "openai needs a usable API key" in session.startup_route_notice
        assert "Use /auth add openai or export WAIRU_PICKER_FIXTURE_KEY" in session.startup_route_notice
        assert dict(await status_rows(session))["Model availability"] == session.startup_route_notice
    finally:
        await session.cleanup()


@pytest.mark.parametrize("degraded", [False, True], ids=["healthy-chat", "degraded-startup"])
async def test_missing_sdk_is_reported_before_interactive_key_setup(tmp_path, monkeypatch, capsys, degraded):
    from llmcore.providers import deepseek_provider

    from wairu import credentials
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.sessions.council import Seat

    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="analysis" if degraded else "openai",
                                 name="openai", adapter="openai", model="gpt-4.1-mini")
        config.write_text(config.read_text() + "\n[providers.analysis]\ntype=\"deepseek\"\n"
                          'default_model="deepseek-chat"\napi_key_env_var="WAIRU_MISSING_TEST_KEY"\n')
        monkeypatch.delenv("WAIRU_MISSING_TEST_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setattr(deepseek_provider, "openai_available", False)
        key_prompt = AsyncMock(side_effect=AssertionError("Missing SDK must precede key setup"))
        monkeypatch.setattr(credentials, "register_provider_credential", key_prompt)
        session = REPLSession(config_path=config, enable_tui=False)
        await session.initialize()
        try:
            original = current_route(session)
            assert (session._llmcore is None) is degraded
            if degraded:
                assert "Provider analysis requires the openai package" in session.startup_route_notice
            rows = {row.name: row for row in await provider_choices(session)}
            assert rows["analysis"].credential_label == "SDK missing"
            assert rows["analysis"].subdued and not rows["analysis"].needs_key
            await session.process_input("/provider analysis")
            await session.process_input("/model analysis:deepseek-chat")
            await session.process_input("/status providers analysis")
            assert capsys.readouterr().out.count("analysis requires the openai package") >= 3
            assert current_route(session) == original
            key_prompt.assert_not_awaited()
            assert fake.requests == []
            if not degraded:
                with pytest.raises(credentials.ProviderStartupError, match="analysis requires the openai package"):
                    Seat("reviewer", "analysis", "deepseek-chat").pin(session._llmcore, None)
                workers = SubagentsPlugin()
                workers.set_llmcore(session._llmcore)
                with pytest.raises(credentials.ProviderStartupError, match="analysis requires the openai package"):
                    workers.preview_member_route("analysis/deepseek-chat", None)
                assert await session._run_cognitive_cycle("Reply with the fixture answer.") == "Wairu route verified."
        finally:
            await session.cleanup()


@pytest.mark.parametrize("output_format", ["text", "json", "jsonl"])
def test_headless_missing_provider_sdk_with_dotenv(tmp_path, monkeypatch, output_format):
    config = setup_workspace(tmp_path, monkeypatch, "http://127.0.0.1:1", startup="analysis",
                             name="analysis", adapter="deepseek", model="deepseek-chat")
    monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    dotenv = tmp_path / "fixture.env"
    dotenv.write_text("WAIRU_PICKER_FIXTURE_KEY=test-dotenv-key-must-not-leak\n")
    dotenv.chmod(0o600)
    result = subprocess.run([
        sys.executable, "-B", "-c",
        "from llmcore.providers import deepseek_provider; deepseek_provider.openai_available = False; "
        "from wairu.cli.main import main; main()",
        "--config", str(config), "-p", "Say hello.", "--provider", "analysis",
        "--key-from-dotenv", str(dotenv), "WAIRU_PICKER_FIXTURE_KEY", "--output-format", output_format,
    ], capture_output=True, text=True, timeout=30)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "test-dotenv-key-must-not-leak" not in result.stdout + result.stderr
    if output_format == "text":
        assert "Provider analysis requires the openai package" in result.stderr
    else:
        payload = json.loads(result.stdout.splitlines()[-1])
        assert payload["state"] == "provider_dependency_missing"
        assert payload["dependency_required"] == {"provider": "analysis", "package": "openai", "extra": "openai"}


@pytest.mark.parametrize(("launch", "output_format"), [("default", "json"), ("explicit", "jsonl")])
def test_headless_managed_gateway_requires_its_key_before_dispatch(tmp_path, monkeypatch, launch, output_format):
    key_name = "WAIRU_PICKER_FIXTURE_KEY"
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    key = "fixture-authenticated-gateway"
    authorizations = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorizations.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="gateway", name="gateway",
                                 adapter="vllm", model="gpt-4.1-mini")
        config.write_text(config.read_text().replace(
            'thinking="disabled"', 'wairu_auth="key"\nfallback_context_length=16384',
        ))
        monkeypatch.delenv(key_name)
        cmd = [
            sys.executable, "-B", "-c", "from wairu.cli.main import main; main()",
            "--config", str(config), "-p", "Say hello.", "--engine", "lite",
            "--output-format", output_format, "--record-turn",
        ]
        if launch == "explicit":
            cmd.extend(["--provider", "gateway"])
        rejected = subprocess.run(cmd, input="", capture_output=True, text=True, timeout=35)
        assert rejected.returncode == 3, rejected.stdout + rejected.stderr
        assert not script.requests and not authorizations and not script.failures
        diagnostic = json.loads(rejected.stdout.splitlines()[-1])
        assert diagnostic["state"] == "provider_credentials_required"
        assert diagnostic["credential_required"] == {"provider": "gateway", "environment_variable": key_name}
        assert f"Export {key_name}" in diagnostic["detail"]
        journal = default_journal()
        if journal.path.exists():
            assert not journal.streams(str(tmp_path.resolve()), "coding")

        monkeypatch.setenv(key_name, key)
        accepted = subprocess.run(cmd, input="", capture_output=True, text=True, timeout=35)
        assert accepted.returncode == 0, accepted.stdout + accepted.stderr
        assert "Wairu route verified." in accepted.stdout
        assert key not in accepted.stdout + accepted.stderr
        assert authorizations == [f"Bearer {key}"] and not script.failures


async def test_terminal_can_select_a_gateway_after_its_startup_key_becomes_available(tmp_path, monkeypatch):
    key_name = "WAIRU_PICKER_FIXTURE_KEY"
    with replacement.serve(script := Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="gateway", name="gateway",
                                 adapter="vllm", model="gpt-4.1-mini")
        config.write_text(config.read_text().replace(
            'thinking="disabled"', 'wairu_auth="key"\nfallback_context_length=16384',
        ))
        monkeypatch.delenv(key_name)
        session = REPLSession(config_path=config, enable_tui=False)
        await session.initialize()
        try:
            assert session._llmcore is None and not script.requests
            assert "API key required for gateway" in session.startup_route_notice
            assert f"Export {key_name}" in session.startup_route_notice
            monkeypatch.setenv(key_name, "fixture-terminal-gateway-key")
            await session.process_input("/provider gateway")
            assert session._llmcore is not None and session.provider == "gateway"
            assert await session._run_cognitive_cycle("Say hello.") == "Wairu route verified."
            assert len(script.requests) == 1 and not script.failures
        finally:
            await session.cleanup()


@pytest.mark.parametrize("surface", ["classic", "text", "json", "jsonl"])
def test_explicit_storage_failure_precedes_provider_credentials(tmp_path, monkeypatch, surface):
    config = setup_workspace(tmp_path, monkeypatch, "http://127.0.0.1:1", startup="analysis",
                             name="analysis", adapter="deepseek", model="deepseek-chat")
    config.write_text(config.read_text().replace('[storage.vector]\ntype=""', '[storage.vector]\ntype="chromadb"'))
    monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    command = [
        sys.executable, "-B", "-c",
        "from llmcore.storage import chromadb_vector; chromadb_vector.chromadb_available = False; "
        "from wairu.cli.main import main; main()", "--config", str(config),
    ]
    if surface == "classic":
        command += ["run", "--no-tui", "--provider", "analysis", "--model", "deepseek-chat"]
    else:
        command += ["-p", "Say hello.", "--provider", "analysis", "--output-format", surface]
    result = subprocess.run(command, input="/quit\n" if surface == "classic" else "", capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == (0 if surface == "classic" else 3), result.stdout + result.stderr
    assert "Could not initialize storage" in result.stdout + result.stderr
    assert "needs a usable API key" not in result.stdout and "API key required for analysis" not in result.stderr
    if surface in {"json", "jsonl"}:
        payload = json.loads(result.stdout.splitlines()[-1])
        assert payload["state"] == "storage_unavailable"
        assert "credential_required" not in payload


@pytest.mark.parametrize("surface", ["classic", "text", "json", "jsonl"])
def test_routing_startup_reports_the_field_without_its_value(tmp_path, monkeypatch, surface):
    from llmcore.exceptions import ConfigError
    from llmcore.routing.settings import RoutingSettings

    invalid_cooldown = "fixture-private-invalid-cooldown"
    inputs = {"routing.cooldowns": {"rate_limit": invalid_cooldown}}
    field = "routing.cooldowns.rate_limit"
    # Older supported llmcore builds identify the stage only.
    with pytest.raises((ConfigError, ValueError)) as routing_error:
        RoutingSettings.from_config(inputs.get)
    has_field = field in getattr(routing_error.value, "fields", ())
    with replacement.serve(script := Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="analysis", name="analysis",
                                 adapter="openai", model="gpt-4.1-mini")
        config.write_text(config.read_text() + f'\n[routing.cooldowns]\nrate_limit="{invalid_cooldown}"\n')
        command = [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()",
                   "--debug", "--config", str(config)]
        if surface == "classic":
            command += ["run", "--no-tui", "--provider", "analysis", "--model", "gpt-4.1-mini"]
        else:
            command += ["-p", "Say hello.", "--provider", "analysis", "--engine", "lite",
                        "--output-format", surface, "--record-turn"]
        result = subprocess.run(command, input="/quit\n" if surface == "classic" else "", capture_output=True,
                                text=True, timeout=30)
        output = result.stdout + result.stderr
        assert result.returncode == (0 if surface == "classic" else 3), output
        assert invalid_cooldown not in output
        assert "Could not initialize routing. Check [routing]" in " ".join(output.split())
        assert (field in output) is has_field
        log = tmp_path / "data" / "wairu" / "logs" / "wairu.log"
        assert invalid_cooldown not in log.read_text(encoding="utf-8")
        assert not script.requests and not script.failures
        journal = default_journal()
        if journal.path.exists():
            assert not journal.streams(str(tmp_path.resolve()), "coding")
        if surface in {"json", "jsonl"}:
            payload = json.loads(result.stdout.splitlines()[-1])
            assert payload["state"] == ("startup_configuration_invalid" if has_field else "startup_component_unavailable")
            assert payload["stage"] == "routing"
            assert payload.get("config_fields", []) == ([field] if has_field else [])
            assert "turn_id" not in payload and "credential_required" not in payload
        if surface == "jsonl":
            config.write_text(config.read_text().replace(f'"{invalid_cooldown}"', "20.0"))
            retried = subprocess.run(command, input="", capture_output=True, text=True, timeout=30)
            assert retried.returncode == 0, retried.stdout + retried.stderr
            assert "Wairu route verified." in retried.stdout and len(script.requests) == 1


@pytest.mark.parametrize("fault", ["unreadable-dotenv", "unclassified"])
def test_headless_bootstrap_failures_produce_safe_final_events(tmp_path, monkeypatch, fault):
    config = setup_workspace(tmp_path, monkeypatch, "http://127.0.0.1:1", startup="analysis",
                             name="analysis", adapter="openai", model="gpt-4.1-mini")
    marker = "fixture-private-bootstrap-detail"
    bootstrap = "from wairu.cli.main import main; main()"
    options = []
    if fault == "unreadable-dotenv":
        monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")
        options = ["--key-from-dotenv", str(tmp_path / marker), "WAIRU_PICKER_FIXTURE_KEY"]
        expected_state = "provider_credential_source_unavailable"
        expected_detail = "Unable to read the selected dotenv file."
    else:
        bootstrap = (
            "from wairu.cli.commands import print_cmd\n"
            f"async def fail(*args, **kwargs): raise OSError({marker!r})\n"
            "print_cmd._create_llmcore = fail\n" + bootstrap
        )
        expected_state = "provider_unavailable"
        expected_detail = "Could not start llmcore."
    result = subprocess.run([
        sys.executable, "-B", "-c", bootstrap, "--debug", "--config", str(config), "--provider", "analysis",
        "-p", "Say hello.", "--engine", "lite", "--output-format", "jsonl", "--record-turn", *options,
    ], input="", capture_output=True, text=True, timeout=30)
    assert result.returncode == 3, result.stdout + result.stderr
    assert marker not in result.stdout + result.stderr
    log = tmp_path / "data" / "wairu" / "logs" / "wairu.log"
    assert marker not in log.read_text(encoding="utf-8")
    payload = json.loads(result.stdout.splitlines()[-1])
    assert payload["state"] == expected_state and expected_detail in payload["detail"]
    assert "turn_id" not in payload and "credential_required" not in payload


@pytest.mark.parametrize(("surface", "reason"), [
    ("classic", "invalid_toml"), ("fly", "invalid_toml"), ("text", "missing"), ("json", "invalid_toml"),
    ("jsonl", "invalid_toml"),
])
def test_selected_profile_failure_stops_before_using_the_fallback_route(tmp_path, monkeypatch, surface, reason):
    marker = "fixture-private-profile-fragment"
    with replacement.serve(fallback := Script()) as base, replacement.serve(selected := Script()) as intended_base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="analysis", name="analysis",
                                 adapter="openai", model="gpt-4.1-mini")
        fallback_text = config.read_text()
        lower_profile = tmp_path / ".config" / "llmcore" / "config.toml"
        lower_profile.parent.mkdir(parents=True)
        lower_profile.write_text(fallback_text)
        intended = fallback_text.replace(base, intended_base)
        if reason == "missing":
            config.unlink()
        else:
            config.write_text(f'{intended}\n[fixture]\n"{marker}"=1\n"{marker}"=2\n')
        launcher = [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()", "--debug",
                    "--config", str(config)]
        if surface == "classic":
            options = ["run", "--no-tui", "--provider", "analysis", "--model", "gpt-4.1-mini"]
        elif surface == "fly":
            options = ["fly", "--dry-run", "Write a report."]
        else:
            options = ["-p", "Say hello.", "--provider", "analysis", "--engine", "lite",
                       "--output-format", surface, "--record-turn"]
        command = [*launcher, *options]
        result = subprocess.run(command, input="Say hello.\n/quit\n" if surface == "classic" else "",
                                capture_output=True, text=True, timeout=30)
        assert not fallback.requests and not selected.requests, "An invalid explicit profile allowed dispatch"
        assert result.returncode == 1, result.stdout + result.stderr
        output = result.stdout + result.stderr
        assert marker not in output
        log = tmp_path / "data" / "wairu" / "logs" / "wairu.log"
        assert marker not in log.read_text(encoding="utf-8")
        assert "selected profile" in output and ("not found" if reason == "missing" else "line") in output
        journal = default_journal()
        if journal.path.exists():
            assert not journal.streams(str(tmp_path.resolve()), "coding")
        if surface in {"json", "jsonl"}:
            payload = json.loads(result.stdout.splitlines()[-1])
            assert payload["state"] == "startup_profile_unavailable"
            assert payload["reason"] == reason
            assert "turn_id" not in payload and "credential_required" not in payload
        if surface == "jsonl":
            validation = subprocess.run([*launcher, "config", "validate"], input="", capture_output=True,
                                        text=True, timeout=30)
            assert validation.returncode == 1 and "Syntax error" in validation.stdout
            assert marker not in validation.stdout + validation.stderr
            config.write_text(intended)
            retried = subprocess.run(command, input="", capture_output=True, text=True, timeout=30)
            assert retried.returncode == 0, retried.stdout + retried.stderr
            assert "Wairu route verified." in retried.stdout and len(selected.requests) == 1
            assert not fallback.requests
            turn_id = json.loads(retried.stdout.splitlines()[-1])["turn_id"]
            config.unlink()
            replayed = subprocess.run([*launcher, "--output-format", "jsonl", "--resume-turn", turn_id],
                                      input="", capture_output=True, text=True, timeout=30)
            assert replayed.returncode == 0, replayed.stdout + replayed.stderr
            assert json.loads(replayed.stdout.splitlines()[-1])["replayed"] is True
            assert len(selected.requests) == 1 and not fallback.requests


def test_profile_lost_after_preflight_cannot_dispatch_through_a_default(tmp_path, monkeypatch):
    from llmcore.api import LLMCore

    config_path = tmp_path / "test.toml"
    if "required_file_paths" not in LLMCore._config_sources(str(config_path)):
        pytest.skip("The llmcore and Confy pair cannot enforce required files in the loader")
    with replacement.serve(script := Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="analysis", name="analysis",
                                 adapter="openai", model="gpt-4.1-mini")
        lower_profile = tmp_path / ".config" / "llmcore" / "config.toml"
        lower_profile.parent.mkdir(parents=True)
        lower_profile.write_bytes(config.read_bytes())
        bootstrap = (
            "from pathlib import Path\nimport sys\n"
            "from wairu.cli.commands import print_cmd\n"
            "original = print_cmd.build_grimoire_runtime\n"
            "def change_profile(*args, **kwargs):\n"
            "    runtime = original(*args, **kwargs)\n"
            "    Path(sys.argv[sys.argv.index('--config') + 1]).unlink()\n"
            "    return runtime\n"
            "print_cmd.build_grimoire_runtime = change_profile\n"
            "from wairu.cli.main import main; main()"
        )
        result = subprocess.run([
            sys.executable, "-B", "-c", bootstrap, "--config", str(config), "--provider", "analysis",
            "-p", "Say hello.", "--engine", "lite", "--output-format", "jsonl", "--record-turn",
        ], input="", capture_output=True, text=True, timeout=30)
        assert not config.exists() and not script.requests
        assert result.returncode == 3, result.stdout + result.stderr
        payload = json.loads(result.stdout.splitlines()[-1])
        assert payload["state"] == "startup_configuration_invalid" and payload["stage"] == "configuration"
        assert "turn_id" not in payload


@pytest.mark.parametrize(("surface", "fault"), [
    ("classic", "parse"), ("fly", "parse"), ("text", "parse"), ("json", "parse"), ("jsonl", "parse"),
    ("jsonl", "system-role"), ("jsonl", "rune"),
])
def test_invalid_grimoire_overlay_stops_before_model_admission(tmp_path, monkeypatch, surface, fault):
    from grimoire import exceptions as grimoire_errors

    marker = "fixture-private-grimoire-source"
    typed_source = hasattr(grimoire_errors, "RepoLoadError")
    with replacement.serve(script := Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="analysis", name="analysis",
                                 adapter="openai", model="gpt-4.1-mini")
        overlay = tmp_path / "overlay"
        target = overlay / "spells" / "startup.spell.md"
        target.parent.mkdir(parents=True)
        config.write_text(config.read_text() + f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n')

        def write_spell(role, extra=""):
            target.write_text(f'---\nid: wairu/headless/system\nname: Startup\n{extra}---\n\n# {role}\n{marker}\n')

        if fault == "parse":
            target.write_text(f'---\nid: [{marker}\n---\n\n# SYSTEM\nExample\n')
        elif fault == "rune":
            write_spell("SYSTEM", f"requires_runes: [{marker}]\n")
        else:
            write_spell("USER")
        command = [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()", "--debug",
                   "--config", str(config)]
        if surface == "classic":
            command += ["run", "--no-tui", "--provider", "analysis", "--model", "gpt-4.1-mini"]
        elif surface == "fly":
            command += ["fly", "--dry-run", "Write a report."]
        else:
            command += ["-p", "Say hello.", "--provider", "analysis", "--engine", "lite",
                        "--output-format", surface, "--record-turn"]
        result = subprocess.run(command, input="/quit\n" if surface == "classic" else "", capture_output=True,
                                text=True, timeout=30)
        output = result.stdout + result.stderr
        assert result.returncode == 1, output
        assert marker not in output
        log = tmp_path / "data" / "wairu" / "logs" / "wairu.log"
        assert marker not in log.read_text(encoding="utf-8")
        assert "Traceback" not in output and "Grimoire" in output and "user" in output
        if fault in {"system-role", "rune"}:
            assert "wairu/headless/system" in output
        elif typed_source:
            assert "spells/startup.spell.md" in output
        assert not script.requests and not script.failures
        journal = default_journal()
        if journal.path.exists():
            assert not journal.streams(str(tmp_path.resolve()), "coding")
        if surface in {"json", "jsonl"}:
            diagnostic = json.loads(result.stdout.splitlines()[-1])
            assert diagnostic["state"] == "startup_grimoire_invalid"
            assert "turn_id" not in diagnostic
            if fault == "system-role":
                assert diagnostic["layer"] == "user"
                assert diagnostic["reason"] == "required_spell_invalid"
                assert diagnostic["spell_id"] == "wairu/headless/system"
            elif fault == "rune":
                assert diagnostic["layer"] == "user"
                assert diagnostic["reason"] == "layer_validation_failed"
                assert diagnostic["artifact_id"] == "wairu/headless/system"
                assert diagnostic["field"] == "requires_runes"
            elif typed_source:
                assert diagnostic["layer"] == "user"
                assert diagnostic["reason"] == "artifact_parse_failed"
                assert diagnostic["artifact_path"] == "spells/startup.spell.md"
            else:
                assert diagnostic["reason"] == "layer_load_failed"
        if surface == "jsonl":
            write_spell("SYSTEM")
            retried = subprocess.run(command, input="", capture_output=True, text=True, timeout=30)
            assert retried.returncode == 0, retried.stdout + retried.stderr
            assert len(script.requests) == 1 and marker in script.requests[0]["body"]["messages"][0]["content"]


@pytest.mark.parametrize(("record", "drift", "adapter"), [
    (False, False, "deepseek"), (True, False, "deepseek"), (True, True, "deepseek"), (True, False, "gpuai"),
], ids=["interactive", "recorded", "changed-destination", "gpuai-tariff"])
async def test_swarm_inherits_serving_route_and_continues_its_saved_worker(tmp_path, monkeypatch, record, drift, adapter):
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_usage import read_swarm_usage

    primary_model, selected_model = {
        "deepseek": (replacement.MODEL, "deepseek-chat"),
        "gpuai": ("gpuai/qwen3.8-flash", "gpuai/qwen3.8-flash"),
    }[adapter]
    kickoff = "Ask the swarm to inspect two parts of the workspace."
    follow = "Ask the first reviewer to check again, with a fresh reviewer."
    findings = {"first", "second", "confirm first", "third"}
    launches = {
        kickoff: {"description": "Inspect the repo", "prompt_template": "{{item}}", "items": ["first", "second"]},
        follow: {"description": "Verify the findings", "prompt_template": "{{item}}", "items": ["third"]},
    }

    class Gateway(Script):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.worker_tasks = []

        def answer(self, body):
            assert body["model"] == self.model
            messages = body["messages"]
            latest_user = next(row["content"] for row in reversed(messages) if row["role"] == "user")
            worker = latest_user.rsplit("Task: ", 1)[-1].strip()
            if worker in findings:
                self.worker_tasks.append(worker)
                return f"Verified {worker}. GOAL_COMPLETE"
            request = next((row["content"] for row in reversed(messages)
                            if row["role"] == "user" and row["content"] in launches), None)
            if request is not None:
                call_id = "initial-swarm" if request == kickoff else "mixed-swarm"
                if feedback := replacement.native_feedback(messages, call_id):
                    report = json.loads(feedback[-1][1])
                    if drift:
                        assert report["ok"] is False and "Worker routes changed after approval" in report["error"], report
                        return "Swarm route change refused."
                    assert report["ok"] and len(report["members"]) == 2, report
                    if request == kickoff:
                        launches[follow]["resume_agent_ids"] = {report["members"][0]["agent_id"]: "confirm first"}
                    return "Swarm verified."
                return call_id, "agent_swarm", launches[request]
            return super().answer(body)

    primary, selected = Gateway(primary_model), Gateway(selected_model)
    with replacement.serve(primary) as base, replacement.serve(selected) as next_base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup=adapter, name=adapter,
                                 adapter=adapter, model=primary_model)
        with config.open("a") as stream:
            stream.write(
                f'[providers.review-gateway]\ntype="{adapter}"\n'
                f'base_url="{next_base}/v1"\ndefault_model="{selected_model}"\n'
                'api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\nthinking="disabled"\n'
                '[wairu.subagents]\nenabled=true\nmax_parallel=2\nallow_tools=["read_file_lines"]\n'
            )
        session = REPLSession(config_path=config, provider=adapter, enable_tui=False, record_turns=record)
        await session.initialize()
        reviews = []

        async def approve(definition, arguments, context):
            assert definition.name == "agent_swarm" and "worker_routes" not in arguments
            reviews.append((context.review_arguments or {}).get("worker_routes"))
            if drift:
                adapter = session._llmcore.get_provider("review-gateway")
                monkeypatch.setattr(adapter, "chat_destination_revision", lambda: "b" * 64)
            return True

        try:
            monkeypatch.setattr(session._tool_dispatcher, "_approval_callback", approve)
            assert await session._run_cognitive_cycle("Establish the initial conversation route.") == "Wairu route verified."
            await session.process_input(f"/model review-gateway:{selected_model}")
            await session.process_input("/swarm on")
            expected = "Swarm route change refused." if drift else "Swarm verified."
            assert await session._run_cognitive_cycle(kickoff) == expected
            assert reviews == [[{"position": position, "route": f"review-gateway:{selected_model}"} for position in (1, 2)]]
            assert not primary.worker_tasks
            if drift:
                assert not selected.worker_tasks and not default_journal().streams(str(tmp_path), "swarm")
                return
            assert sorted(selected.worker_tasks) == ["first", "second"]

            if record:
                saved_session = session.session_id
                await session.cleanup()
                session = REPLSession(
                    config_path=config, provider="review-gateway", session_id=saved_session,
                    enable_tui=False, record_turns=True, startup_route_is_explicit=True,
                )
                await session.initialize()
                monkeypatch.setattr(session._tool_dispatcher, "_approval_callback", approve)
                await session.process_input("/swarm on")
            await session.process_input(f"/model {adapter}:{primary_model}")
            assert await session._run_cognitive_cycle(follow) == "Swarm verified."
        finally:
            await session.cleanup()

    assert primary.worker_tasks == ["third"]
    assert sorted(selected.worker_tasks) == ["confirm first", "first", "second"]
    assert not primary.failures and not selected.failures
    journal = default_journal()
    batches = [
        (row["id"], journal.events(str(tmp_path), "swarm", row["id"], limit=1)[0]["body"])
        for row in journal.streams(str(tmp_path), "swarm")
    ]
    assert len(batches) == 2
    (initial_id, initial), (mixed_id, mixed) = sorted(batches, key=lambda row: len(row[1].get("continuations", ())))
    assert initial["inherited_worker_route"] == {"instance": "review-gateway", "model": selected_model}
    assert mixed["inherited_worker_route"] == {"instance": adapter, "model": primary_model}
    assert mixed["continuations"][0]["authority"] == "inherited"
    assert reviews[1] == [
        {"position": 1, "route": f"review-gateway:{selected_model}", "continuing": mixed["continuations"][0]["agent_id"]},
        {"position": 2, "route": f"{adapter}:{primary_model}"},
    ]
    if record:
        assert (initial["policy"]["provider"], mixed["policy"]["provider"]) == (adapter, "review-gateway")
    assert mixed["continuations"][0]["source_id"].split("/")[0] == initial_id
    result = read_swarm(journal, str(tmp_path), initial_id)
    assert [row["result"]["last_service"]["configured_instance"] for row in result["members"]] == ["review-gateway"] * 2
    if adapter == "gpuai":
        for batch in (initial_id, mixed_id):
            summary = read_swarm_usage(journal, str(tmp_path), batch)
            assert summary["priced_calls"] == summary["usage_entries"] == 2
            assert summary["estimated_cost_usd"] > 0
            assert "reported_fees_usd" not in summary


@pytest.mark.parametrize("use_draft", [False, True])
async def test_failed_route_activation_preserves_startup_state(tmp_path, monkeypatch, use_draft):
    from wairu.sessions import moderation

    with replacement.serve(Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="unavailable-startup", name="openai",
                                 adapter="openai", model="gpt-4.1-mini")
        session = REPLSession(config_path=config, provider="unavailable-startup", enable_tui=False)
        await session.initialize()
        assert session._llmcore is None
        previous = current_route(session)
        session._router = SimpleNamespace(enabled=True)

        candidate = await prepare_provider_selection(session, "openai")
        close = AsyncMock(wraps=candidate.close)
        monkeypatch.setattr(candidate, "close", close)
        build = AsyncMock(return_value=candidate)

        def fail_moderation(_config):
            raise RuntimeError("fixture details should stay private")

        try:
            with monkeypatch.context() as fault:
                fault.setattr(moderation, "build_moderation_guard", fail_moderation)
                fault.setattr(session, "_build_route_client", build)
                with pytest.raises(ValueError, match=r"Check the session configuration, including \[wairu.moderation\]") as error:
                    await apply_route(session, provider="openai", draft_client=candidate if use_draft else None)
                assert "fixture details" not in str(error.value)
            assert current_route(session) == previous
            assert not session.manual_route and session._router.enabled
            assert session._llmcore is None and session._tool_dispatcher is None
            if use_draft:
                close.assert_not_awaited()
                await close_provider_draft(session, candidate)
            close.assert_awaited_once()

            route = await apply_route(session, provider="openai")
            assert current_route(session) == route
            assert session.manual_route and not session._router.enabled
            assert session._tool_dispatcher is not None
        finally:
            if close.await_count == 0:
                await candidate.close()
            await session.cleanup()


@pytest.mark.parametrize("adapter", ["openai", "openrouter"])
async def test_provider_check_uses_the_exported_key_and_keeps_the_chat_route(tmp_path, monkeypatch, capsys, adapter):
    from typer.testing import CliRunner

    from wairu import credentials
    from wairu.cli.main import app

    fake = Script()
    authorization = []
    chat_probes = []
    model = "team/diagnostic-model"
    key = "fixture-provider-check-key"
    rejected = "fixture-rejected-key"
    private_reply = "private rejection payload"
    assistant_reply = "Private provider response should stay out of diagnostics."
    public_listing = False

    class MissingVault:
        def persistent_collection(self):
            raise credentials.CredentialError("Test vault unavailable")

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command == "POST":
                self.chat_probe()
                return False
            if self.command != "GET":
                return True
            assert self.path == "/v1/models"
            auth = self.headers.get("Authorization")
            authorization.append(auth)
            if not public_listing and auth != f"Bearer {key}":
                self.send(401, "application/json", json.dumps({"error": {"message": private_reply}}))
            else:
                self.send(200, "application/json", json.dumps({
                    "object": "list", "data": [{"object": "model", "id": model, "owned_by": "fixture"}],
                }))
            return False

        def chat_probe(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            auth = self.headers.get("Authorization")
            chat_probes.append((auth, body))
            if auth != f"Bearer {key}":
                self.send(401, "application/json", json.dumps({
                    "error": {"message": private_reply, "type": "invalid_request_error"},
                }))
            else:
                mime, payload = replacement.completion(body, assistant_reply)
                self.send(200, mime, payload)

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    monkeypatch.setattr(credentials, "SecretServiceKeyring", MissingVault)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="offline-startup", name="gateway",
                                 adapter=adapter, model=model)
        original = config.read_bytes()
        monkeypatch.setenv("WAIRU_PICKER_FIXTURE_KEY", key)
        session = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await session.initialize()
        try:
            assert session._llmcore is None
            previous = current_route(session)
            await session.process_input(f"/provider check gateway:{model}")
            output = capsys.readouterr().out
            assert "Model catalog answered" in output and f"{model} · listed" in output
            assert "Credential source · environment" in output and key not in output
            assert current_route(session) == previous and session._llmcore is None
            assert not has_current_catalog(session, "gateway")

            def run_status(*args):
                return CliRunner().invoke(app, ["--config", str(config), "status", *args, "--json"])

            offline = await asyncio.to_thread(run_status, "--provider", "gateway")
            assert offline.exit_code == 0 and json.loads(offline.output)["backend"] == "untested"
            assert authorization == [f"Bearer {key}"]
            different = await asyncio.to_thread(run_status, "--check-provider", "gateway:team/other")
            assert different.exit_code == 0 and json.loads(different.output)["model_listing"] == "not_listed"
            assert not chat_probes
            await session.process_input(f"/provider check gateway:{model} --chat")
            output = capsys.readouterr().out
            assert "Chat endpoint answered" in output and "Assistant text received" in output
            assert assistant_reply not in output and key not in output
            assert current_route(session) == previous and session._llmcore is None
            session._recorded_budget = "fixture-budget"
            await session.process_input(f"/provider check gateway:{model} --chat")
            assert " ".join(capsys.readouterr().out.split()).endswith("Use its regular chat for a metered test.")
            assert len(chat_probes) == 1
            session._recorded_budget = None
            probe = await asyncio.to_thread(run_status, "--check-provider", f"gateway:{model}", "--check-chat")
            report = json.loads(probe.output)
            assert probe.exit_code == 0 and report["check"] == "chat"
            assert report["inference"] == "text_received" and report["model_listing"] == "untested"
            assert report["usage"]["total_tokens"] > 0
            for auth, body in chat_probes:
                assert auth == f"Bearer {key}" and body["model"] == model and body["max_tokens"] == 64
                assert body["messages"] == [{"role": "user", "content": "Reply with OK."}] and not body.get("tools")
            monkeypatch.setenv("WAIRU_PICKER_FIXTURE_KEY", rejected)
            result = await asyncio.to_thread(run_status, "--check-provider", f"gateway:{model}")
            report = json.loads(result.output)
            assert result.exit_code == 1 and report["http_status"] == 401
            assert report["status"] == "authentication_rejected" and report["inference"] == "untested"
            assert rejected not in result.output and private_reply not in result.output
            public_listing = True
            public = await asyncio.to_thread(run_status, "--check-provider", f"gateway:{model}")
            assert public.exit_code == 0 and json.loads(public.output)["model_listing"] == "listed"
            failure = await asyncio.to_thread(run_status, "--check-provider", f"gateway:{model}", "--check-chat")
            diagnosed = json.loads(failure.output)
            assert failure.exit_code == 1 and diagnosed["http_status"] == 401
            assert diagnosed["status"] == "authentication_rejected"
            assert rejected not in failure.output and private_reply not in failure.output

            for variable in ("WAIRU_PICKER_FIXTURE_KEY", "OPENAI_API_KEY", "GATEWAY_API_KEY"):
                monkeypatch.delenv(variable, raising=False)
            missing = await asyncio.to_thread(run_status, "--check-provider", "gateway")
            assert missing.exit_code == 1 and json.loads(missing.output)["status"] == "missing_credentials"
            assert len(chat_probes) == 3
            assert authorization == [f"Bearer {key}", f"Bearer {key}", f"Bearer {rejected}", f"Bearer {rejected}"]
            assert config.read_bytes() == original and fake.requests == []
        finally:
            await session.cleanup()


@pytest.mark.parametrize(("adapter", "model", "effort"), [
    ("openai", "gpt-5.2", "high"),
    ("deepseek", "deepseek-v4-pro", "max"),
])
async def test_provider_chat_probe_checks_the_exact_reasoning_effort(tmp_path, monkeypatch, capsys, adapter, model, effort):
    from typer.testing import CliRunner

    from wairu.cli.main import app

    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="offline-startup", name="gateway",
                                 adapter=adapter, model=model)
        if adapter == "openai":
            config.write_text(config.read_text().replace('thinking="disabled"', 'responses_api="never"'))
        session = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await session.initialize()
        try:
            before = current_route(session)
            await session.process_input(f"/provider check gateway:{model} --effort {effort}")
            assert "Use --effort with a chat or tool probe" in capsys.readouterr().out
            await session.process_input(f"/provider check gateway:unknown-model --chat --effort {effort}")
            assert "Available efforts · default" in capsys.readouterr().out
            assert not fake.requests

            await session.process_input(f"/provider check gateway:{model} --chat --effort {effort}")
            output = capsys.readouterr().out
            assert f"Requested effort · {effort}" in output and "Assistant text received" in output
            result = await asyncio.to_thread(CliRunner().invoke, app, [
                "--config", str(config), "status", "--check-provider", f"gateway:{model}",
                "--check-chat", "--check-effort", effort, "--json",
            ])
            assert result.exit_code == 0, result.output
            assert json.loads(result.output)["requested_effort"] == effort
            assert current_route(session) == before and session._llmcore is None
            assert not has_current_catalog(session, "gateway")
            selected = await apply_route(session, provider="gateway", model=model, effort=effort)
            assert selected.effort == effort
        finally:
            await session.cleanup()
    assert len(fake.requests) == 2 and not fake.failures
    for request in fake.requests:
        body = request["body"]
        assert body["model"] == model and body["reasoning_effort"] == effort
        assert body.get("max_tokens", body.get("max_completion_tokens")) == 64
        assert body["messages"] == [{"role": "user", "content": "Reply with OK."}] and not body.get("tools")
        if adapter == "deepseek":
            assert body["thinking"] == {"type": "enabled"}


@pytest.mark.parametrize(("adapter", "model", "protocol"), [
    ("openai", "team/diagnostic-model", "never"),
    ("openai", "gpt-6-luna", "always"),
    ("deepseek", "deepseek-v4-pro", "never"),
    ("kimi", "kimi-k2.6", "never"),
])
async def test_provider_tool_probe_requires_native_feedback(tmp_path, monkeypatch, capsys, adapter, model, protocol):
    from typer.testing import CliRunner

    from tests.integration.test_openai_responses_recovery import reasoning_item, responses_completion
    from wairu.cli.main import app

    call_id = "call_probe_fixture"
    use_responses = protocol == "always"
    feedback_code = None

    class ToolProbe(Script):
        mode = "verified"

        def answer(self, body):
            nonlocal feedback_code
            assert not body.get("stream") and body["model"] == model
            [tool] = body["tools"]
            assert (tool if use_responses else tool["function"])["name"] == "wairu_probe"
            limit = "max_output_tokens" if use_responses else "max_completion_tokens" if adapter == "kimi" else "max_tokens"
            assert body[limit] == 256
            items = body["input" if use_responses else "messages"]
            if len(items) == 1:
                if self.mode == "missing":
                    return "Private first response"
                if self.mode == "invalid":
                    return call_id, "wairu_probe", {"operation": "wrong"}
                return call_id, "wairu_probe", {"operation": "ping"}
            if use_responses:
                user, reasoning, call, result = items
                assert reasoning == reasoning_item(call_id)
                assert call["type"] == "function_call" and call["call_id"] == result["call_id"] == call_id
                assert result["type"] == "function_call_output"
                feedback_code = json.loads(result["output"])["code"]
            else:
                user, assistant, result = items
                [call] = assistant["tool_calls"]
                assert assistant["role"] == "assistant" and result["role"] == "tool"
                assert call["id"] == result["tool_call_id"] == call_id
                feedback_code = json.loads(result["content"])["code"]
            assert feedback_code not in json.dumps(user)
            if self.mode == "rejected":
                return replacement.HttpFailure(400, {"message": "Private tool feedback rejection"})
            return feedback_code if self.mode == "verified" else "Private second response"

    script = ToolProbe()
    completion = replacement.completion

    def complete(body, answer):
        mime, payload = completion(body, answer)
        if script.mode == "limit":
            data = json.loads(payload)
            data["choices"][0]["finish_reason"] = "length"
            payload = json.dumps(data)
        return mime, payload

    monkeypatch.setattr(replacement, "completion", complete)
    with replacement.serve(script, responses=responses_completion) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="offline-startup", name="gateway",
                                 adapter=adapter, model=model)
        if adapter == "openai":
            config.write_text(config.read_text().replace('thinking="disabled"', f'responses_api="{protocol}"'))
        session = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await session.initialize()
        try:
            selected = current_route(session)
            sessions = tmp_path / "sessions"
            before_sessions = {file.name: file.read_bytes() for file in sessions.glob("*.json")}
            if use_responses:
                probe = await asyncio.to_thread(CliRunner().invoke, app, [
                    "--config", str(config), "status", "--check-provider", f"gateway:{model}", "--check-tools", "--json",
                ])
                assert not script.failures, script.failures
                report = json.loads(probe.output)
                assert probe.exit_code == 0 and report["check"] == "tools"
                assert report["inference"] == "tool_feedback_verified"
                assert [row["usage"]["total_tokens"] for row in report["rounds"]] == [25, 25]
                assert feedback_code not in probe.output and call_id not in probe.output
            else:
                await session.process_input(f"/provider check gateway:{model} --tools")
                assert not script.failures, script.failures
                report = capsys.readouterr().out
                assert "Native tool round trip verified" in report
                assert "Tool call · provider-reported tokens" in report and "Tool feedback · provider-reported tokens" in report
                assert feedback_code not in report and call_id not in report
            assert len(script.requests) == 2 and session._llmcore is None and current_route(session) == selected
            assert {file.name: file.read_bytes() for file in sessions.glob("*.json")} == before_sessions

            if adapter == "openai" and not use_responses:
                for mode, expected, count in (
                    ("missing", "Model returned no native tool call", 1),
                    ("invalid", "Model returned a tool call that did not match the probe", 1),
                    ("limit", "The model reached the probe's output limit", 1),
                    ("ignored", "The model did not return the value from the native tool result", 2),
                    ("rejected", "HTTP 400", 2),
                ):
                    script.mode = mode
                    before = len(script.requests)
                    await session.process_input(f"/provider check gateway:{model} --tools")
                    report = capsys.readouterr().out
                    assert expected in report and "Private" not in report
                    assert len(script.requests) == before + count
                session._recorded_budget = "test-budget"
                before = len(script.requests)
                await session.process_input(f"/provider check gateway:{model} --tools")
                assert "spending budget" in capsys.readouterr().out and len(script.requests) == before
        finally:
            await session.cleanup()
    assert not script.failures


async def test_cancelling_route_activation_releases_unpublished_resources(tmp_path, monkeypatch):
    from wairu.plugins.registry import PluginRegistry

    with replacement.serve(Script()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="unavailable-startup", name="openai",
                                 adapter="openai", model="gpt-4.1-mini")
        session = REPLSession(config_path=config, provider="unavailable-startup", enable_tui=False)
        await session.initialize()
        assert session._llmcore is None
        previous = current_route(session)
        candidate = await prepare_provider_selection(session, "openai")
        close = AsyncMock(wraps=candidate.close)
        monkeypatch.setattr(candidate, "close", close)
        monkeypatch.setattr(session, "_build_route_client", AsyncMock(return_value=candidate))
        entered = asyncio.Event()
        registries = []

        async def pause_collection(registry):
            registries.append(registry)
            entered.set()
            await asyncio.Future()

        shutdown = PluginRegistry.shutdown
        stopped = []

        async def stop_registry(registry):
            await shutdown(registry)
            stopped.append(registry)

        monkeypatch.setattr(session._command_handler, "collect_plugin_commands", pause_collection)
        monkeypatch.setattr(PluginRegistry, "shutdown", stop_registry)
        selection = asyncio.create_task(apply_route(session, provider="openai"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert current_route(session) == previous
            assert session._llmcore is None and session._plugin_registry is None
        finally:
            selection.cancel()
            with pytest.raises(asyncio.CancelledError):
                await selection
            await session.cleanup()
        assert stopped == registries and len(stopped) == 1
        close.assert_awaited_once()
        assert current_route(session) == previous


@pytest.mark.parametrize("selection", ["model", "auth", "placeholder", "dotenv"])
async def test_session_key_reaches_the_installed_http_adapter(tmp_path, monkeypatch, capsys, selection):
    from wairu import credentials

    class UnavailableVault:
        def persistent_collection(self):
            raise credentials.CredentialError("Fixture has no system keyring")

    monkeypatch.setattr(credentials, "SecretServiceKeyring", UnavailableVault)
    key = "fixture-interactive-only-key"
    reader = AsyncMock(return_value=key)
    monkeypatch.setattr(credentials, "read_provider_secret", reader)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY_NEW", raising=False)

    authorization = {"GET": [], "POST": []}

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command in authorization:
                authorization[self.command].append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    gateway = selection == "placeholder"
    name, adapter = ("gateway", "vllm") if gateway else ("openai", "openai")
    startup = "public-endpoint" if gateway else "offline-startup"
    model = "gpt-4.1-mini"
    if selection == "dotenv":
        name, adapter, model = "openrouter", "openrouter", "team/chess"
    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup=startup, name=name, adapter=adapter, model=model)
        monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")
        if gateway:
            config.write_text(
                config.read_text().replace('thinking="disabled"', 'wairu_auth="key"\nfallback_context_length=8192')
                + f'\n[providers.public-endpoint]\ntype="vllm"\nbase_url="{base}/v1"\n'
                + f'default_model="{model}"\nwairu_auth="none"\nfallback_context_length=8192\n',
            )
        original = config.read_bytes()
        session = REPLSession(config_path=config, provider=startup, enable_tui=False)
        await session.initialize()
        try:
            client = session._llmcore
            if gateway:
                assert credentials.compatible_provider_needs_key(client.get_provider(name))
                from wairu.cli.commands.print_cmd import _create_llmcore

                with pytest.raises(credentials.ProviderStartupError, match="needs its own API key"):
                    await _create_llmcore(config, name, model)
                command = f"/provider {name}"
            elif selection == "auth":
                assert client is None
                command = f"/auth session {name}"
            elif selection == "dotenv":
                assert client is None
                source = tmp_path / "selected keys.env"
                source.write_text(f"OPENROUTER_API_KEY_NEW={key}\nOPENROUTER_API_KEY=unused-fixture-key\n"
                                  "OPENROUTER_BASE_URL=https://unused.example/v1\n")
                command = f'/auth session {name} --env-file "{source}" --env-var OPENROUTER_API_KEY_NEW'
            else:
                assert client is None
                command = f"/model {name}:{model}"
            await session.process_input(command)
            assert session.provider == name and session.model == model
            if gateway:
                assert session._llmcore is client
            assert not fake.requests
            assert credentials.credential_states(session)[name] == "session key"
            assert "api_key" not in session._llmcore.config.get("providers")[name]
            assert "WAIRU_PICKER_FIXTURE_KEY" not in os.environ and "OPENAI_API_KEY" not in os.environ
            if selection == "dotenv":
                reader.assert_not_awaited()
                assert "OPENROUTER_API_KEY_NEW" not in os.environ and "OPENROUTER_API_KEY" not in os.environ
            else:
                reader.assert_awaited_once_with(f"Enter session-only key for {name} ({base}): ")

            await session.process_input(f"/provider refresh {name}")
            assert any(value == f"Bearer {key}" for value in authorization["GET"])
            assert "listed by provider" in capsys.readouterr().out
            scope = session._model_catalogs[name].scope
            assert not read_saved_catalogs(session._catalog_cache_profile, {name: scope})
            assert await session._run_cognitive_cycle("Reply with the fixture answer.") == "Wairu route verified."
            assert authorization["POST"] == [f"Bearer {key}"]
        finally:
            await session.cleanup()

        assert credentials.credential_states(session)[name] == "missing"
        assert config.read_bytes() == original
        assert key not in capsys.readouterr().out
        assert not fake.failures


@pytest.mark.parametrize("degraded_startup", [False, True])
async def test_vllm_refresh_keeps_context_limits_on_the_serving_adapter(tmp_path, monkeypatch, degraded_startup):
    from llmcore.routing.reservations import SpendError

    from wairu.repl.route_picker import model_picker_options, model_preview

    model = "team/unknown-chat"
    requests = []
    listing_available = True
    windows = {"/v1/models": 32768, "/second/v1/models": 16384}

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            requests.append(self.path)
            assert self.headers.get("Authorization") == "Bearer test-key-loopback-only"
            if listing_available:
                body = {"data": [{"id": model, "max_model_len": windows[self.path]}]}
                self.send(200, "application/json", json.dumps(body))
            else:
                self.send(503, "application/json", "{}")
            return False

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    fake = Script()
    with replacement.serve(fake) as base:
        startup = "offline-startup" if degraded_startup else "gateway"
        config = setup_workspace(tmp_path, monkeypatch, base, startup=startup, name="gateway",
                                 adapter="vllm", model=model)
        config.write_text(config.read_text().replace('type="vllm"\n', 'type="vllm"\ntransport="httpx"\n', 1))
        cards = tmp_path / "cards"
        cards.mkdir()
        for provider, window, vision in (("vllm", 8192, True), ("second", 12288, False)):
            (cards / f"{provider}.json").write_text(json.dumps({
                "provider": provider, "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": window},
                "capabilities": {"vision": vision},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
        with config.open("a") as file:
            file.write(f'\n[providers.second]\ntype="vllm"\ntransport="httpx"\nbase_url="{base}/second/v1"\n'
                       'api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n')
            file.write('\n[providers.unavailable]\ntype="openrouter"\napi_key_env_var="WAIRU_CONTEXT_MISSING_KEY"\n')
            file.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
        monkeypatch.delenv("WAIRU_CONTEXT_MISSING_KEY", raising=False)
        session = REPLSession(config_path=config, provider=startup, enable_tui=False)
        await session.initialize()
        try:
            if degraded_startup:
                assert session._llmcore is None
                pick = AsyncMock(side_effect=["gateway", ":refresh", model])
                route = await choose_route(session, pick)
                assert (route.provider, route.model) == ("gateway", model)
            else:
                previous = current_route(session)
                assert "Window 8,192 tokens" in await session.inspect_context("Preview this draft.")
                assert not requests
                await session.process_input("/provider refresh gateway")
                assert current_route(session) == previous
            assert requests == ["/v1/models"]
            assert "Window 32,768 tokens" in await session.inspect_context("Preview this draft.")

            second = session._llmcore.get_provider("second")
            assert second.get_max_context_length(model) == 12288
            assert model_picker_options(session, "gateway", card_only=True)[0][model] == ("vision",)
            assert model_picker_options(session, "second", card_only=True)[0][model] == ()
            assert "Base token rates unknown" in model_preview(session, "gateway", model)
            assert any("Card base USD/1M tokens" in line for line in model_preview(session, "second", model))
            with pytest.raises(SpendError, match="No supported USD text tariff"):
                session._llmcore.preview_chat_target(f"gateway:{model}", guarded_output_tokens=100, guarded_stream=True)
            assert session._llmcore.preview_chat_target(
                f"second:{model}", guarded_output_tokens=100, guarded_stream=True,
            ).spec() == f"second:{model}#second"
            default = second.default_model
            await session.process_input("/provider refresh second")
            assert session.provider == "gateway"
            assert second.default_model == default and default != model
            preview = await session.inspect_context(f"--text --route second:{model} Keep 'literal quotes'.")
            assert f"second:{model}" in preview and "Window 16,384 tokens" in preview
            assert "Keep 'literal quotes'." in preview and session.provider == "gateway"
            compare = await session.inspect_context(
                f"--route gateway:{model} --route unavailable:{model} --text --route second:{model} -- --route literal"
            )
            assert "Window 32,768" in compare and "Window 16,384" in compare
            assert "Provider unavailable is unavailable" in compare
            assert compare.count("--route literal") == 2
            from wairu.repl.route_completion import route_argument_completions

            completions = dict(route_argument_completions(session, "context", f"--route gateway:{model} --route second:team"))
            assert f"--route gateway:{model} --route second:{model}" in completions
            await session.process_input(f"/model second:{model}")
            assert "Window 16,384 tokens" in await session.inspect_context("Preview this draft.")
            await session.process_input(f"/model gateway:{model}")
            assert "Window 32,768 tokens" in await session.inspect_context("Preview this draft.")
            assert requests == ["/v1/models", "/second/v1/models"]
            assert not fake.requests

            listing_available = False
            assert await session._run_cognitive_cycle("Reply with the fixture answer.") == "Wairu route verified."
            assert "Window 32,768 tokens" in await session.inspect_context("")
        finally:
            await session.cleanup()
    assert len(fake.requests) == 1 and fake.failures == []


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
async def test_openrouter_chat_uses_the_catalog_of_its_configured_gateway(tmp_path, monkeypatch, transport):
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    catalogs = []
    public_catalog = AsyncMock(side_effect=AssertionError("A configured gateway must use its own catalog"))
    monkeypatch.setattr(OpenRouterProvider, "_fetch_models", public_catalog)

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            catalogs.append((self.path, self.headers.get("Authorization")))
            model = {"id": "gateway/chat", "object": "model", "owned_by": "fixture", "created": 1}
            self.send(200, "application/json", json.dumps({"object": "list", "data": [model]}))
            return False

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    script = Script()
    with replacement.serve(script) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="gateway", name="gateway",
                                 adapter="openrouter", model="gateway/chat")
        config.write_text(config.read_text().replace('thinking="disabled"', f'transport="{transport}"'))
        session = REPLSession(config_path=config, provider="gateway", model="gateway/chat", enable_tui=False)
        await session.initialize()
        try:
            with pytest.raises(ValueError, match="effort offered"):
                await apply_route(session, provider="gateway", model="gateway/chat", effort="high")
            assert not catalogs
            assert await session._run_cognitive_cycle("Use the configured gateway.") == "Wairu route verified."
        finally:
            await session.cleanup()
    assert catalogs == [("/v1/models", "Bearer test-key-loopback-only")]
    public_catalog.assert_not_awaited()
    assert not script.failures and len(script.requests) == 1


async def test_openrouter_official_catalog_preserves_models_with_unknown_context_windows(monkeypatch):
    from llmcore.model_cards import registry
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    provider = OpenRouterProvider({"api_key": "test-key-loopback-only"})
    provider._models_cache = [
        {"id": "fixture/no-window", "context_length": None},
        {"id": "fixture/chat", "context_length": 32768},
    ]
    missing_window = SimpleNamespace(get_context_length=lambda: None)
    monkeypatch.setattr(registry, "get_model_card_registry",
                        lambda: SimpleNamespace(get=lambda *_: missing_window))
    try:
        details = await provider.get_models_details()
        assert [(row.id, row.context_length) for row in details] == [
            ("fixture/no-window", None), ("fixture/chat", 32768),
        ]
        assert provider.get_max_context_length("fixture/no-window") > 0
        assert provider.get_max_context_length("fixture/chat") == 32768
    finally:
        await provider.close()


@pytest.mark.parametrize("source", ["environment", "vault", "public"])
async def test_catalog_refresh_uses_the_bound_provider_and_retains_failed_inventory(tmp_path, monkeypatch, capsys, source):
    from wairu import credentials

    key = "fixture-discovery-key"
    fake = Script()
    listed = ["research-team/new-chat", "openai/text-embedding-3-small"]
    public = source == "public"
    if public:
        listed.append("research-team/renderer")
    requests = []
    status = 200
    context_limit = 65536
    pricing = {"prompt": "0.0000002", "completion": "0.0000012", "input_cache_read": "0.00000004",
               "input_cache_write": "0", "input_cache_write_1h": "0.0000004", "discarded": key}

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            requests.append((self.path, self.headers.get("Authorization")))
            if status == 200:
                body = {"data": [
                    {"id": item, "object": "model", "owned_by": "fixture",
                     "context_length": context_limit, "top_provider": {"max_completion_tokens": 4096},
                     "pricing": pricing,
                     "supported_parameters": ["tools"],
                     "reasoning": {"supported_efforts": ["low"]},
                     "architecture": {"input_modalities": ["text", "image"],
                                      "output_modalities": ["image" if item.endswith("/renderer") else "text"]}}
                    for item in listed
                ]}
            else:
                body = {"error": {"message": "The key is rejected: " + key, "type": "invalid_request_error"}}
            self.send(status, "application/json", json.dumps(body))
            return False

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="offline-startup", name="openrouter",
                                 adapter="openrouter", model="fixture-default")
        monkeypatch.setenv("WAIRU_PICKER_FIXTURE_KEY", key)
        if public:
            from llmcore.providers import openrouter_provider

            config.write_text(config.read_text().replace(f"{base}/v1", openrouter_provider.OPENROUTER_BASE_URL))
            monkeypatch.setattr(openrouter_provider, "OPENROUTER_MODELS_URL", f"{base}/v1/models")
        elif source == "vault":
            monkeypatch.delenv("WAIRU_PICKER_FIXTURE_KEY")

            class Vault:
                def persistent_collection(self):
                    return "/session/fixture"

                def status(self, binding):
                    return "saved" if binding.instance == "openrouter" else "missing"

                def lookup(self, binding):
                    assert binding.instance == "openrouter" and binding.destination == base
                    return key

            monkeypatch.setattr(credentials, "SecretServiceKeyring", Vault)

        session = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await session.initialize()
        assert session._llmcore is None
        await session.process_input("/provider list")
        assert not requests
        assert "research-team/new-chat" not in route_candidates(session, "openrouter")
        await session.process_input("/provider list openrouter fixture-default")
        assert "fixture-default · provider default" in capsys.readouterr().out
        assert not requests

        await session.process_input("/provider refresh openrouter")
        first = capsys.readouterr().out
        assert "1 listed by provider" in first and "1 added, 0 removed" in first
        assert "Added research-team/new-chat" in first
        assert session.provider == "offline-startup" and session._llmcore is None
        await session.process_input("/provider list openrouter new research")
        inventory = capsys.readouterr().out
        assert "research-team/new-chat · listed by provider" in inventory and " · fetched " in inventory
        assert "fixture-default" not in inventory and len(requests) == 1
        assert ("0.2 in · 1.2 out" in inventory) is public
        assert key not in inventory

        draft = await prepare_provider_selection(session, "openrouter")
        try:
            assert route_candidates(session, "openrouter", draft_client=draft)[:2] == [
                "fixture-default", "research-team/new-chat",
            ]
            expected = ("default", "low") if public else ("default",)
            assert effort_choices(session, "openrouter", "research-team/new-chat", draft_client=draft) == expected
            redirected = SimpleNamespace(config={"providers": {
                "openrouter": {"type": "openrouter", "base_url": "http://127.0.0.1:1/v1"},
            }})
            assert not discovered_models(session, "openrouter", redirected)

            status = 401
            await session.process_input("/provider refresh openrouter")
            failure = capsys.readouterr().out
            assert "listing was rejected" in failure and key not in failure
            assert "research-team/new-chat" in discovered_models(session, "openrouter", draft)
            await session.process_input("/provider changes openrouter")
            assert "Added research-team/new-chat" in capsys.readouterr().out and len(requests) == 2

            status = 200
            if public:
                context_limit = 32768
                pricing["prompt"] = "0.00000023"
                await session.process_input("/provider refresh openrouter")
                revised = capsys.readouterr().out
                assert "0 added, 0 removed, 1 updated" in revised
                assert "Updated research-team/new-chat · context 65,536 tokens → 32,768 tokens" in revised
                assert "in USD/1M tokens 0.2 → 0.23" in " ".join(revised.split())

            context_limit = 65536
            listed[:] = ["research-team/replacement"]
            await session.process_input("/provider refresh openrouter")
            update = capsys.readouterr().out
            assert "1 added, 1 removed" in update
            assert "Added research-team/replacement" in update and "Removed research-team/new-chat" in update
            choices = route_candidates(session, "openrouter", draft_client=draft)
            assert choices[:2] == ["fixture-default", "research-team/replacement"]
            assert "research-team/new-chat" not in choices
            assert session._llmcore is None and not fake.requests
        finally:
            await draft.close()

        reopened = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await reopened.initialize()
        await reopened.process_input("/provider default openrouter team/preferred-off-catalog")
        await reopened.process_input("/provider list openrouter")
        inventory = capsys.readouterr().out
        assert "team/preferred-off-catalog · saved preference" in inventory
        assert "research-team/replacement · saved listing" in inventory
        assert discovered_models(reopened, "openrouter") == {"research-team/replacement"}
        assert reopened._command_handler.registry.complete("/model openrouter:research-team/rep") == [
            ("/model openrouter:research-team/replacement", "Saved provider model"),
        ]
        await reopened.process_input("/provider list openrouter replacement")
        assert "research-team/replacement · saved listing" in capsys.readouterr().out
        assert not has_current_catalog(reopened, "openrouter")
        assert discovered_efforts(reopened, "openrouter", "research-team/replacement") is None
        if public:
            from wairu.repl.route_picker import local_model_routes, model_preview

            await reopened.process_input("/provider list openrouter has:vision has:tools")
            assert "research-team/replacement · saved listing" in capsys.readouterr().out
            route = "openrouter:research-team/replacement"
            assert (await local_model_routes(reopened))[route].capabilities == ("tools", "vision", "reasoning")
            assert not (await local_model_routes(reopened, card_only=True))[route].capabilities
            client = await prepare_provider_selection(reopened, "openrouter")
            try:
                assert model_preview(reopened, "openrouter", "research-team/replacement", draft_client=client) == (
                    "Saved listing · 65,536 context tokens · 4,096 output tokens · tools, vision, reasoning",
                    "Saved listing rates · USD/1M tokens · 0.23 in · 1.2 out · 0.04 cache read · 0 cache write · 0.4 cache write (1h)",
                    "No model card",
                )
            finally:
                await client.close()
    if public:
        assert requests == [("/v1/models?output_modalities=all&limit=1000&offset=0", None)] * 4
    else:
        assert requests == [("/v1/models", f"Bearer {key}")] * 3


@pytest.mark.parametrize(("backend", "record"), [("openai", False), ("openai", True), ("sdk", True)])
async def test_openrouter_listed_effort_reaches_new_chat_and_tracks_catalog_changes(
    tmp_path, monkeypatch, capsys, backend, record,
):
    from llmcore.providers import openai_provider, openrouter_provider

    from wairu.cli.commands.print_cmd import print_command
    from wairu.repl.startup_route import (
        named_route_command,
        provider_default_command,
        read_startup_route,
        startup_route_command,
    )

    model = "team/model-without-a-bundled-card"
    levels = ["high", "none", "other-vendor-setting"]
    catalog_requests = []
    reject_catalog = True
    fake = Script(use_tool=True)
    if backend == "sdk":
        original_completion = replacement.completion

        def sdk_completion(body, answer):
            mime, raw = original_completion(body, answer)
            return mime, json.dumps({**json.loads(raw), "system_fingerprint": "fixture"})

        monkeypatch.setattr(replacement, "completion", sdk_completion)

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            assert self.path.startswith("/v1/models?")
            assert self.headers.get("Authorization") is None
            catalog_requests.append(self.path)
            if reject_catalog:
                self.send(503, "application/json", '{"error":"fixture catalog unavailable"}')
                return False
            body = {"data": [{"id": model, "reasoning": {"supported_efforts": levels}}] if levels else []}
            self.send(200, "application/json", json.dumps(body))
            return False

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="openrouter", name="openrouter",
                                 adapter="openrouter", model="fixture-default")
        native_url = openrouter_provider.OPENROUTER_BASE_URL
        config.write_text(config.read_text().replace(f"{base}/v1", native_url).replace(
            'thinking="disabled"', f'responses_api="never"\nbackend="{backend}"',
        ))
        monkeypatch.setattr(openrouter_provider, "OPENROUTER_MODELS_URL", f"{base}/v1/models")
        real_client = openai_provider.AsyncOpenAI

        def local_client(**kwargs):
            assert kwargs["base_url"] == native_url
            return real_client(**{**kwargs, "base_url": f"{base}/v1"})

        monkeypatch.setattr(openai_provider, "AsyncOpenAI", local_client)
        if backend == "sdk":
            sdk = pytest.importorskip("openrouter")
            real_sdk = sdk.OpenRouter
            monkeypatch.setattr(sdk, "OpenRouter", lambda **kwargs: real_sdk(**kwargs, server_url=f"{base}/v1"))
        (tmp_path / "source.txt").write_text("Evidence from the source file.\n")
        startup_provider = "openrouter" if record else "offline-startup"
        session = REPLSession(config_path=config, provider=startup_provider, model="fixture-default", enable_tui=False,
                              record_turns=record)
        await session.initialize()
        try:
            previous_client = session._llmcore
            assert (previous_client is not None) is record
            assert effort_choices(session, "openrouter", model) == ("default",)
            command = f"/model openrouter:{model} --effort"
            await session.process_input(f"{command} invalid")
            assert "effort offered" in capsys.readouterr().out
            assert not catalog_requests
            await session.process_input(f"{command} high")
            assert "Could not load models from the configured provider" in capsys.readouterr().out
            assert session._llmcore is previous_client and session.model == "fixture-default"
            assert len(catalog_requests) == 1 and not fake.requests
            reject_catalog = False
            if record:
                await session.process_input(f"{command} high")
                assert "Route selected" in capsys.readouterr().out
            else:
                replies = iter(("openrouter", "=not a model", f"={model}", ":refresh", "high"))
                prompts = []

                async def choose(text):
                    assert session._llmcore is previous_client and session.model == "fixture-default"
                    prompts.append(text)
                    return next(replies)

                assert (await choose_route(session, choose)).effort == "high"
                assert "valid model ID" in prompts[2]
                assert "Fetch provider efforts" in prompts[3] and "3. high" in prompts[4]
            assert session._llmcore.get_provider("openrouter")._backend == backend
            assert session.model == model and session.reasoning_effort == "high" and session.listed_effort_required
            assert effort_choices(session, "openrouter", model) == ("default", "none", "high")
            assert len(catalog_requests) == 2 and not fake.requests
            await apply_route(session, model="fixture-default", effort="default")
            with pytest.raises(ValueError, match="effort offered"):
                await apply_route(session, model=model, effort="max")
            assert len(catalog_requests) == 2
            assert session.model == "fixture-default"
            replies = iter(("openrouter", model, "high"))

            async def pick(_):
                return next(replies)

            assert (await choose_route(session, pick)).effort == "high"
            assert "Saved startup route" in await startup_route_command(session, ["save"])
            assert "Saved route reason" in await named_route_command(session, ["save", "reason"])
            assert "effort high" in await provider_default_command(session, ["openrouter", model, "--effort", "high"])
            startup = read_startup_route(config)
            assert startup.choice.effort == "high" and startup.listed_effort
            assert await session._chat("Read source.txt and report what it says."), capsys.readouterr().out
            assert len(fake.requests) == 2
            assert all(row["body"]["model"] == model and row["body"]["reasoning_effort"] == "high"
                       for row in fake.requests)

            levels[:] = ["low"]
            await session.process_input("/provider refresh openrouter")
            updated = " ".join(capsys.readouterr().out.split())
            assert f"Selected effort high was removed for {model}." in updated
            assert f"Updated {model} · effort none, high → low" in updated
            assert effort_choices(session, "openrouter", model) == ("default", "low")
            assert session.reasoning_effort == "high"
            assert not await session._chat("Wait for an explicit new effort selection.")
            assert "catalog changed the available effort" in capsys.readouterr().out
            with pytest.raises(ValueError, match="effort offered"):
                await startup_route_command(session, ["save"])
            with pytest.raises(ValueError, match="no longer offers that saved effort"):
                await named_route_command(session, ["use", "reason"])
            with pytest.raises(ValueError, match="no longer offers that saved effort"):
                await apply_route(session, provider="openrouter", default_model=True)
            assert read_startup_route(config) == startup
            assert len(fake.requests) == 2
            await apply_route(session, effort="low")
            assert await session._chat("Continue with the newly selected effort.")
            assert fake.requests[2]["body"]["reasoning_effort"] == "low"
            if record:
                journal = default_journal()
                choices = set()
                for turn in journal.streams(str(tmp_path), "coding"):
                    receipt = CodingReceipts(journal, str(tmp_path), stream=turn["id"], parent=session.session_id)
                    receipt.load()
                    assert receipt.closed is not None and receipt.opened["options"]["listed_effort"] is True
                    choices.add(receipt.opened["options"]["effort"])
                assert choices == {"high", "low"}
        finally:
            await session.cleanup()

        if record:
            latest, *_ = journal.streams(str(tmp_path), "coding")
            saved = CodingReceipts(journal, str(tmp_path), latest["id"], parent=session.session_id)
            saved.load()
            assert saved.opened["options"]["effort"] == "low"
            before = len(catalog_requests)
            reopened = REPLSession(config_path=config, provider="openrouter", model=model, session_id=saved.parent,
                                   enable_tui=False, resume_turn=saved)
            try:
                with monkeypatch.context() as offline:
                    offline.delenv("WAIRU_PICKER_FIXTURE_KEY")
                    offline.delenv("OPENROUTER_API_KEY", raising=False)
                    await reopened.initialize()
                    assert reopened._llmcore is None
                    assert await reopened.resume_recorded_turn()
                assert reopened.reasoning_effort == "low"
                assert (await apply_route(reopened, provider="openrouter")).effort == "low"
                assert len(fake.requests) == 3 and len(catalog_requests) == before
                assert await reopened._chat("Follow up after reopening the saved conversation.")
                assert len(catalog_requests) > before
                assert effort_choices(reopened, "openrouter", model) == ("default", "low")
                assert fake.requests[-1]["body"]["reasoning_effort"] == "low"
                assert len(fake.requests) == 4
                newest, *_ = journal.streams(str(tmp_path), "coding")
                followup = CodingReceipts(journal, str(tmp_path), newest["id"], parent=saved.parent)
                followup.load()
                assert followup.opened["options"]["listed_effort"] is True
                assert followup.opened["options"]["effort"] == "low"

                levels.clear()
                await reopened.process_input("/provider refresh openrouter")
                update = " ".join(capsys.readouterr().out.split())
                assert f"Selected model {model} was removed from the listing." in update
                assert not await reopened._chat("The provider no longer lists this model.")
                assert "catalog changed the available effort" in capsys.readouterr().out
                assert len(fake.requests) == 4
                assert len(journal.streams(str(tmp_path), "coding")) == 3
            finally:
                await reopened.cleanup()

        before, before_list = len(fake.requests), len(catalog_requests)
        fresh = REPLSession(config_path=config, provider="openrouter", model="fixture-default", enable_tui=False,
                            record_turns=record, startup_route=startup)
        try:
            await fresh.initialize()
            assert fresh.model == model and fresh.reasoning_effort == "high" and fresh.listed_effort_required
            assert "Saved startup route" in await startup_route_command(fresh, ["save"])
            await apply_route(fresh, model="fixture-default", effort="default")
            assert "effort high" in await named_route_command(fresh, ["use", "reason"])
            assert fresh.model == model and fresh.reasoning_effort == "high" and fresh.listed_effort_required
            assert len(fake.requests) == before and len(catalog_requests) == before_list
            levels[:] = ["low"]
            assert not await fresh._chat("Reject an effort removed since the previous launch.")
            assert "catalog changed the available effort" in capsys.readouterr().out
            assert len(catalog_requests) == before_list + 1 and len(fake.requests) == before
            levels[:] = ["high"]
            await fresh.process_input("/provider refresh openrouter")
            assert await fresh._chat("Check the saved model and effort on the new launch.")
            [request] = fake.requests[before:]
            assert request["body"]["model"] == model and request["body"]["reasoning_effort"] == "high"
        finally:
            await fresh.cleanup()

        before, before_list = len(fake.requests), len(catalog_requests)
        launched = REPLSession(config_path=config, provider="openrouter", model=model, enable_tui=False,
                               record_turns=record, launch_effort="high")
        try:
            await launched.initialize()
            assert launched.listed_effort_required and launched.reasoning_effort == "high"
            assert len(catalog_requests) == before_list + 1 and len(fake.requests) == before
            assert await launched._chat("Verify the selected launch route.")
            [request] = fake.requests[before:]
            assert request["body"]["model"] == model and request["body"]["reasoning_effort"] == "high"
        finally:
            await launched.cleanup()

        for selection in ({"route": "reason"}, {"provider": "openrouter"}):
            before, before_list = len(fake.requests), len(catalog_requests)
            levels[:] = ["low"]
            options = {**selection, "config": config, "prompt": "Use the saved route for this headless prompt."}
            assert await asyncio.to_thread(print_command, **options) == 1
            assert "no longer offers that saved effort" in capsys.readouterr().err
            assert len(catalog_requests) == before_list + 1 and len(fake.requests) == before
            levels[:] = ["high"]
            assert await asyncio.to_thread(print_command, **options) == 0
            assert len(catalog_requests) >= before_list + 2
            [request] = fake.requests[before:]
            assert request["body"]["model"] == model and request["body"]["reasoning_effort"] == "high"

        from wairu.repl.provider_check import check_provider

        before, before_list = len(fake.requests), len(catalog_requests)
        profile = SimpleNamespace(config_path=config)
        reject_catalog = True
        unavailable = await check_provider(profile, f"openrouter:{model}", chat=True, effort="high")
        assert unavailable["status"] == "effort_catalog_unavailable" and unavailable["http_status"] == 503
        reject_catalog = False
        rejected = await check_provider(profile, f"openrouter:{model}", chat=True, effort="low")
        assert rejected["status"] == "unsupported_effort" and rejected["available_efforts"] == ["default", "high"]
        assert len(fake.requests) == before
        # The current catalog approves high. The adapter's independent local
        # cache must not clamp the probe to its previously observed levels.
        with monkeypatch.context() as stale:
            stale.setattr(openrouter_provider.OpenRouterProvider, "_listed",
                          lambda _provider, _model: {"reasoning": {"supported_efforts": ["low"]}})
            probe = await check_provider(profile, f"openrouter:{model}", chat=True, effort="high")
        assert probe["inference"] == "text_received", probe
        assert len(catalog_requests) == before_list + 3
        [request] = fake.requests[before:]
        body = request["body"]
        assert body["model"] == model and not body.get("tools")
        assert (body.get("reasoning_effort") or body.get("reasoning", {}).get("effort")) == "high"

        assert not fake.failures and len(fake.requests) == (9 if record else 8)


async def test_council_pins_live_openrouter_effort_and_refuses_a_changed_listing(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from llmcore.providers import openai_provider, openrouter_provider
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.repl.model_catalog import provider_config_scope
    from wairu.repl.route_picker import RouteChoice
    from wairu.repl.startup_route import StartupRoute
    from wairu.tui.council_picker import CouncilPicker

    provider = "gateway"
    model = "team/model-with-advertised-effort"
    other = "team/independent-reviewer"
    levels = ["high", "low"]
    listings = []

    class Ballots(Script):
        def answer(self, body):
            return json.dumps({
                "choice": "keep", "rationale": "The recorded input supports this choice.",
                "strongest_objection": "The fixture is small.", "verification": "Run the independent test.",
            })

    class Catalog(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            listings.append(self.path)
            self.send(200, "application/json", json.dumps({"data": [
                {"id": model, "context_length": 65536, "reasoning": {"supported_efforts": levels}},
                {"id": other, "context_length": 65536,
                 "reasoning": {"supported_efforts": None, "mandatory": True}},
            ]}))
            return False

    fake = Ballots()
    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Catalog)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup=provider, name=provider,
                                 adapter="openrouter", model=other)
        official = openrouter_provider.OPENROUTER_BASE_URL
        config.write_text(config.read_text().replace(f"{base}/v1", official).replace(
            'thinking="disabled"', 'responses_api="never"',
        ))
        monkeypatch.setattr(openrouter_provider, "OPENROUTER_MODELS_URL", f"{base}/v1/models")
        sdk = openai_provider.AsyncOpenAI
        monkeypatch.setattr(openai_provider, "AsyncOpenAI", lambda **kw: sdk(**{**kw, "base_url": f"{base}/v1"}))
        session = REPLSession(config_path=config, provider=provider, model=other, enable_tui=False)
        await session.initialize()
        picker = CouncilPicker(session, {}, lambda _: None)
        try:
            await picker._open_models(provider, False, None)
            await picker._refresh_provider(provider, False, None)
            picker.assign(provider, False, None, model)
            labels = [picker.list.model.at(i)["label"] for i in range(len(picker.list.actions))]
            assert "high" in labels and "low" in labels and "max" not in labels
            picker.assign(provider, False, None, other)
            labels = [picker.list.model.at(i)["label"] for i in range(len(picker.list.actions))]
            assert set(labels) - {"Back", "Return to chat"} == {"default", "minimal", "low", "medium", "high", "xhigh", "max"}
            scope = provider_config_scope(session._llmcore, provider)
            saved = StartupRoute(RouteChoice(provider, model, "high"), scope, listed_effort=True)
            await picker._select_saved_route(saved, False, None, lambda: None)
            assert f"{provider}:{model}?effort=high" in picker.title.text
            assert session.model == other
        finally:
            await picker.shutdown()
            await session.cleanup()

        args = ["--config", str(config), "council", "run", "--question", "Keep the change?",
                "--option", "keep", "--option", "change",
                "--seat", f"first={provider}:{model}?effort=high", "--seat", f"second={provider}:{other}"]

        async def invoke(*flags):
            return await asyncio.to_thread(CliRunner().invoke, app, [*args, *flags])

        preview = await invoke("--preview-roster")
        if preview.exit_code != 0:
            pytest.fail(preview.output, pytrace=False)
        roster = json.loads(preview.stdout)["roster_preview"]
        assert roster["seats"][0]["listed_effort"] is True and roster["seats"][0]["effort"] == "high"
        assert not fake.requests
        before = len(listings)
        levels[:] = ["low"]
        rejected = await invoke("--expect-roster", roster["sha256"], "--record")
        assert rejected.exit_code != 0 and "(default, low)" in rejected.output
        assert len(listings) > before and not fake.requests
        levels.append("high")
        settled = await invoke("--expect-roster", roster["sha256"], "--record")
        assert settled.exit_code == 0, (settled.output, settled.exception)
        report = json.loads(settled.stdout)
        assert report["votes"]["keep"] == 2 and report["recommendation"] == "keep"
        assert report["roster_preview"]["sha256"] == roster["sha256"]
        assert len(fake.requests) == 2
        [wire] = [row["body"] for row in fake.requests if row["body"]["model"] == model]
        assert wire["reasoning_effort"] == "high" and not fake.failures


async def test_worker_openrouter_effort_is_checked_at_launch_and_cold_retry(tmp_path, monkeypatch):
    from llmcore.providers import openai_provider, openrouter_provider
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.repl.route_picker import apply_worker_route, worker_effort_choices
    from wairu.sessions.swarm_receipts import read_swarm

    instance = "gateway"
    model = "team/live-worker-effort"
    parent_model = "team/parent-chat"
    target = f"{instance}:{model}?effort=high"
    levels = ["high", "low"]
    hold, release = threading.Event(), threading.Event()

    class Reviews(Script):
        def answer(self, body):
            assert body["model"] == model and body["reasoning_effort"] == "high"
            prompt = body["messages"][-1]["content"]
            if "slow" in prompt and not hold.is_set():
                def finish():
                    hold.set()
                    release.wait(20)
                    return "Late review. GOAL_COMPLETE"

                return finish
            return "Verified review. GOAL_COMPLETE"

    class Catalog(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.command != "GET":
                return True
            assert self.headers.get("Authorization") is None
            self.send(200, "application/json", json.dumps({
                "data": [{"id": model, "context_length": 65536, "reasoning": {"supported_efforts": levels}}],
            }))
            return False

    fake = Reviews()
    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Catalog)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup=instance, name=instance,
                                 adapter="openrouter", model=parent_model)
        official = openrouter_provider.OPENROUTER_BASE_URL
        config.write_text(config.read_text().replace(f"{base}/v1", official).replace(
            'thinking="disabled"', 'responses_api="never"',
        ))
        monkeypatch.setattr(openrouter_provider, "OPENROUTER_MODELS_URL", f"{base}/v1/models")
        sdk = openai_provider.AsyncOpenAI
        monkeypatch.setattr(openai_provider, "AsyncOpenAI", lambda **kw: sdk(**{**kw, "base_url": f"{base}/v1"}))

        session = REPLSession(config_path=config, provider=instance, model=parent_model, enable_tui=False)
        await session.initialize()
        try:
            assert worker_effort_choices(session, instance, model) == ("default",)
            choice = await apply_worker_route(session, instance, model, effort="high")
            assert choice.effort == "high" and session.model == parent_model
            assert worker_effort_choices(session, instance, model) == ("default", "low", "high")
        finally:
            await session.cleanup()

        manifest = tmp_path / "reviews.json"
        manifest.write_text(json.dumps({
            "description": "Review", "prompt_template": "Check {{item}}",
            "items": ["slow", "fast"], "model": target,
        }))
        journal = default_journal()

        async def invoke(*args):
            return await asyncio.to_thread(CliRunner().invoke, app, ["--config", str(config), "swarm", *args])

        launch = ("run", "--manifest", str(manifest), "--member-timeout", "8")
        levels[:] = ["low"]
        rejected = await invoke(*launch)
        assert rejected.exit_code != 0 and "no longer listed" in rejected.output
        assert not fake.requests and not journal.streams(str(tmp_path), "swarm")
        levels.append("high")
        try:
            started = await invoke(*launch)
            if started.exit_code:
                pytest.fail(started.output, pytrace=False)
            partial = json.loads(started.stdout)
            batch = partial["batch_id"]
            assert hold.is_set() and partial["members"][1]["state"] == "completed"
            assert partial["members"][0]["result"]["timed_out"] is True
            assert all(member["requested_route"]["listed_effort"] is True for member in partial["members"])
            assert len(fake.requests) == 2
        finally:
            release.set()

        retry = ("resume", batch, "--generation", "1", "--member", "1", "--retry-unknown", "--restart")
        levels[:] = ["low"]
        rejected = await invoke(*retry)
        assert rejected.exit_code != 0 and "no longer listed" in rejected.output
        assert read_swarm(journal, str(tmp_path), batch)["generation"] == 1
        assert len(fake.requests) == 2
        levels.append("high")
        resumed = await invoke(*retry)
        if resumed.exit_code:
            pytest.fail(resumed.output, pytrace=False)
        settled = json.loads(resumed.stdout)
        assert settled["generation"] == 2 and settled["state"] == "completed"
        assert settled["members"][1] == partial["members"][1]
        assert len(fake.requests) == 3 and not fake.failures


@pytest.mark.parametrize(("launcher", "provider", "env_name", "separator", "model"), [
    ("wairu", "openai", "OPENAI_API_KEY", "/", "gpt-6-luna"),
    ("wairu-next", "openai", "OPENAI_API_KEY", "/", "gpt-6-luna"),
    ("wairu", "openrouter", "OPENROUTER_API_KEY", ":", "fixture-team/inkling-2-mini-preview"),
])
def test_installed_repl_switches_from_offline_startup_with_exported_key(
    tmp_path, monkeypatch, launcher, provider, env_name, separator, model,
):
    next_profile = launcher == "wairu-next"
    if next_profile:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name(launcher)
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fake = Script()
    authorization = []
    listings = []
    key = "fixture-exported-provider-key"
    workspace_rule = "Keep the installed launcher fixture local."
    (tmp_path / "AGENTS.md").write_text(workspace_rule)

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorization.append(self.headers.get("Authorization"))
            if parsed and self.command == "GET" and self.path.startswith("/v1/models"):
                listings.append(self.path)
            return parsed

        def do_GET(self):
            if self.path.endswith("/models"):
                self.send(200, "application/json", json.dumps({
                    "object": "list", "data": [{"id": model, "object": "model", "owned_by": "fixture"}],
                }))
            else:
                super().do_GET()

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(fake) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(
            TERM="xterm-256color",
            PROMPT_TOOLKIT_NO_CPR="1",
            DBUS_SESSION_BUS_ADDRESS=f"unix:path={tmp_path / 'unused-bus'}",
        )
        env[env_name] = key
        profile = tmp_path / "home/.config/wairu/config.toml"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            '[wairu]\ndefault_provider="offline-startup"\n'
            '[llmcore]\ndefault_provider="offline-startup"\n'
            f'[providers.{provider}]\nbase_url="{base}/v1"\n'
            f'default_model="{model if provider == "openai" else "fixture-default"}"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )

        transcript = tmp_path / "terminal.log"
        args = [str(entry)] if next_profile else [str(entry), "run", "--engine", "lite"]
        with Peer(args, env, tmp_path, 30, transcript) as peer:
            peer.terminal(b"Provider instance offline-startup is missing from this profile")
            peer.terminal(b"No active model. Use /model")
            peer.terminal(b"Enter sends" if next_profile else b"wairu [")
            if provider == "openrouter":
                peer.send(b"/provider refresh openrouter\r")
                peer.terminal(b"1 listed by provider")
                peer.terminal(b"wairu [")
                peer.send(f"/model {provider}{separator}{model}\r".encode())
            elif next_profile:
                peer.send(f"/model {provider}{separator}{model}\r".encode())
            else:
                partial = f"/model {provider}{separator}{model[:-1]}".encode()
                peer.send(partial)
                peer.terminal(partial)
                peer.send(b"\t\x0c")
                peer.terminal(f"/model {provider}{separator}{model}".encode())
                peer.send(b"\r")
            peer.terminal(b"Route selected")
            if not next_profile:
                peer.terminal(b"wairu [")
            peer.send(b"Hello from the installed terminal.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 1" if next_profile else b"wairu [")
            peer.send(b"/usage session\r")
            peer.terminal(b"Saved conversation")
            peer.terminal(b"provider-reported")
            if not next_profile:
                peer.terminal(b"wairu [")
            peer.send(b"/status\r")
            peer.terminal(b"Last saved chat route")
            if not next_profile:
                peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        if provider == "openrouter":
            restarted = tmp_path / "restarted-terminal.log"
            before = len(fake.requests)
            listed_before = len(listings)
            assert listed_before >= 1
            with Peer([str(entry), "run", "--engine", "lite"], env, tmp_path, 60, restarted) as peer:
                peer.terminal(b"wairu [")
                peer.send(b"/status providers openrouter\r")
                peer.terminal(b"saved listing")
                peer.terminal(b"fetched")
                peer.terminal(b"wairu [")
                assert len(listings) == listed_before
                peer.send(f"/model openrouter:{model}\r".encode())
                peer.terminal(b"Route selected")
                peer.terminal(b"wairu [")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert len(fake.requests) == before
            assert key.encode() not in restarted.read_bytes()

    assert fake.requests and {request["body"]["model"] for request in fake.requests} == {model}
    assert all((workspace_rule in json.dumps(request["body"]["messages"])) is next_profile for request in fake.requests)
    assert authorization == [f"Bearer {key}"] * len(fake.requests)
    assert not fake.failures
    assert key.encode() not in transcript.read_bytes()


@pytest.mark.parametrize("backend", ["classic", "avui"])
def test_provider_key_storage_and_hidden_input_in_terminal(tmp_path, monkeypatch, backend):
    if backend == "avui":
        pytest.importorskip("avui")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from replacement_interactive import Peer

    class PrivateRouteScript(Script):
        def answer(self, body):
            messages = body["messages"]
            if messages[-1]["content"] == "Propose two background reviews.":
                assert any(tool["function"]["name"] == "start_swarm_review" for tool in body["tools"])
                return "private-reviews", "start_swarm_review", {
                    "description": "Independent reviews", "items": ["first file", "second file"],
                    "prompt_template": "Review {{item}} independently.",
                }
            replies = {
                "Check the saved provider key.": "The saved provider key works.",
                "Check the new conversation.": "The key works in a fresh conversation.",
                "Check the reopened conversation.": "The key works in the reopened conversation.",
                "Keep this draft after logout.": "The replacement key works.",
            }
            if reply := replies.get(messages[-1]["content"]):
                return reply
            if len(feedback := replacement.native_feedback(messages, "private-reviews")) == 2:
                assert "/auth save openai" in feedback[1][1]
                return "The proposed reviewers need a saved key."
            return super().answer(body)

    fake = PrivateRouteScript()
    authorization = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorization.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    profile = tmp_path / "profile.toml"
    command = [sys.executable, "-B", "-c", (
        "from tests.unit.test_provider_credentials import FakeKeyring; "
        "from wairu import credentials; from wairu.cli.main import main; "
        "vault = FakeKeyring(); credentials.SecretServiceKeyring = lambda: vault; main()"
    ), "--config", str(profile), "run", "--engine", "lite", "--provider", "offline-startup"]
    if backend == "avui":
        command.extend(["--tui-backend", "avui", "--session", "owner", "--record-turns"])
    ready = b"wairu [" if backend == "classic" else b"Enter sends"
    key = b"fixture-terminal-private-key"
    replacement_key = b"fixture-terminal-restored-key"
    transcript = tmp_path / "terminal.log"
    with replacement.serve(fake) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        pythonpath = os.pathsep.join(filter(None, (str(root / "src"), str(root), os.environ.get("PYTHONPATH"))))
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", PYTHONPATH=pythonpath)
        profile.write_text(
            f'[providers.openai]\nbase_url="{base}/v1"\ndefault_model="gpt-4.1-mini"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
            '[wairu.plugins.jobs]\nenabled=true\n'
        )
        with Peer(command, env, tmp_path, 90, transcript) as peer:
            def submit_after_reply(text, marker):
                peer.send(text + b"\r")
                while peer.terminal(marker, b"Press Enter to retry.", "Command kept · Enter runs it".encode("utf-8")) != marker:
                    peer.send(b"\r")

            peer.terminal(ready)
            peer.send(b"/provider opena")
            if backend == "classic":
                peer.terminal(b"/provider opena")
                peer.send(b"\t\x0c")
                peer.terminal(b"/provider openai")
                peer.send(b"\r")
            else:
                peer.send(b"\t\r")
            peer.terminal(b"Keyring")
            peer.send(b"\x1b")
            peer.terminal(b"Credential setup cancelled")
            peer.send(b"/providers pick\r")
            if backend == "avui":
                peer.terminal(b"Filter providers")
                peer.send(b"openai missing")
                peer.terminal(b"1 matching provider")
                peer.send(b"\r")
            else:
                peer.terminal(b"Choose a provider")
                peer.send(b"openai\r")
            peer.terminal(b"Keyring")
            if backend == "classic":
                peer.send(b"\t\r")
                peer.terminal(b"Enter key for openai")
            else:
                peer.send(b"\r")
                peer.terminal(b"Enter session-only key for openai")
            peer.send(key + b"\r")
            peer.terminal(b"Route selected")
            peer.send(b"/auth\r")
            peer.terminal(b"openai \xc2\xb7 saved" if backend == "classic" else b"openai \xc2\xb7 session key")
            peer.send(b"Check the private provider route.\r")
            peer.terminal(b"Wairu route verified.")
            if backend == "avui":
                submit_after_reply(b"/new", b"Started a fresh conversation.")
                peer.send(b"Check the new conversation.\r")
                peer.terminal(b"The key works in a fresh conversation.")
                submit_after_reply(b"/resume owner", b"Reopening recorded turn")
                peer.terminal(b"Wairu route verified.")
                assert len(authorization) == 2
                peer.send(b"Check the reopened conversation.\r")
                peer.terminal(b"The key works in the reopened conversation.")
                submit_after_reply(b'/swarm launch --task "Check A" --task "Check B"', b"Run /auth save openai")
                from wairu.sessions.journal import SessionJournal
                from wairu.sessions.process_jobs import ProcessJobs

                jobs = ProcessJobs(SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal"), tmp_path, "owner")
                assert jobs.list() == [] and len(authorization) == 3
                workspace = str(tmp_path.resolve())
                before = {row["id"] for row in jobs.session_journal.streams(workspace, "coding")}
                peer.send(b"Propose two background reviews.\r")
                remedy = b"Run /auth save openai"
                assert peer.terminal(remedy, b"/allow 1", b"Agent error") == remedy, fake.failures
                peer.terminal(b"The proposed reviewers need a saved key.")
                [turn] = [row["id"] for row in jobs.session_journal.streams(workspace, "coding") if row["id"] not in before]
                events = list(jobs.session_journal.replay(workspace, "coding", turn))
                [result] = [event["body"] for event in events if event["kind"] == "tool.result"]
                assert result["executed"] is False and result["result"]["error_code"] == "unavailable"
                assert all(event["kind"] not in {"approval.requested", "effect.started"} for event in events)
                assert jobs.list() == [] and len(authorization) == 5
                submit_after_reply(b"/provider credentials openai", b"Save session key in the keyring")
                peer.send(b"\r")
                peer.terminal(b"Saved the session key for openai")
                peer.send(b"\x1b")
                peer.terminal(b"The proposed reviewers need a saved key.")
                peer.send(b"/auth\r")
                peer.terminal(b"openai \xc2\xb7 saved")
                peer.send(b"Check the saved provider key.\r")
                peer.terminal(b"The saved provider key works.")

            if backend == "classic":
                peer.send(b"/provider credentials openai\r")
                peer.terminal(b"Replace key in the keyring")
                peer.send(b"remove\r")
                peer.terminal(b"Remove keys for openai?")
                peer.send(b"remove\r")
                peer.terminal(b"Released the active openai client")
            else:
                submit_after_reply(b"/logout openai", b"Released the active openai client")
            before_repair = len(fake.requests)
            draft = b"Keep this draft after logout."
            peer.send(draft + b"\r")
            if backend == "avui":
                peer.terminal(b"Filter providers")
                peer.send(b"\x1b")
                peer.terminal(draft)
                peer.send(b"\r")
                peer.terminal(b"Filter providers")
                peer.send(b"openai missing\r")
            else:
                peer.terminal(b"Choose a provider")
                peer.send(b"\r")
                peer.terminal(draft)
                peer.send(b"\r")
                peer.terminal(b"Choose a provider")
                peer.send(b"openai\r")
            peer.terminal(b"Keyring")
            peer.send(b"\r")
            peer.terminal(b"Enter session-only key for openai")
            peer.send(replacement_key + b"\r")
            peer.terminal(b":refresh lists" if backend == "avui" else b"Choose a model on openai")
            peer.send(b"=gpt-4.1-mini\r")
            if backend == "avui":
                peer.terminal(b"Choose effort")
                peer.send(b"\r")
            peer.terminal(b"Route selected")
            peer.terminal(b"Draft kept" if backend == "avui" else b"Draft restored. Press Enter to send.")
            assert len(fake.requests) == before_repair
            peer.send(b"\r")
            peer.terminal(b"The replacement key works.")
            assert len(fake.requests) == before_repair + 1
            assert fake.requests[-1]["body"]["messages"][-1]["content"] == draft.decode()
            if backend == "classic":
                peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        if backend == "avui":
            with Peer(command, env, tmp_path, 45, tmp_path / "restarted.log") as peer:
                peer.terminal(ready)
                peer.send(b"/auth\r")
                peer.terminal(b"openai \xc2\xb7 missing")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

    assert authorization == ["Bearer " + key.decode()] * (6 if backend == "avui" else 1) + [
        "Bearer " + replacement_key.decode(),
    ]
    assert not fake.failures
    for path in tmp_path.rglob("*"):
        if path.is_file() and not path.is_symlink():
            content = path.read_bytes()
            assert key not in content and replacement_key not in content


@pytest.mark.parametrize("backend,vault_available", [("classic", True), ("avui", False)])
def test_provider_picker_imports_one_named_key_in_terminal(tmp_path, monkeypatch, backend, vault_available):
    if backend == "avui":
        pytest.importorskip("avui")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from replacement_interactive import Peer

    key = "fixture-named-provider-key"
    other = "fixture-unselected-provider-key"
    variable = "OPENROUTER_API_KEY_NEW"
    model = "team/fixture-chat"
    source = tmp_path / "selected keys.env"
    source.write_text(f"{variable}={key}\nOPENROUTER_API_KEY={other}\n"
                      "OPENROUTER_BASE_URL=https://unused.example/v1\n")
    source.chmod(0o600)
    original_source = source.read_bytes()
    authorization = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                authorization.append((self.command, self.path, self.headers.get("Authorization")))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="offline-startup", name="openrouter",
                                 adapter="openrouter", model=model)
        original_profile = config.read_bytes()
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))))
        command = [sys.executable, "-B", "-c", (
            "from tests.unit.test_provider_credentials import FakeKeyring; "
            "from wairu import credentials; from wairu.cli.main import main; "
            f"vault = FakeKeyring(); vault.unavailable = {not vault_available}; "
            "credentials.SecretServiceKeyring = lambda: vault; main()"
        ), "--config", str(config), "run", "--engine", "lite", "--provider", "offline-startup"]
        if backend == "avui":
            command.extend(["--tui-backend", "avui", "--record-turns"])
        with Peer(command, env, tmp_path, 45, tmp_path / "terminal.log") as peer:
            if backend == "avui":
                peer.terminal(b"Enter sends")
                peer.send(b"/provider\r")
                peer.terminal(b"Filter providers")
                peer.send(b"openrouter missing\r")
            else:
                peer.terminal(b"wairu [")
                peer.send(b"/provider openrouter\r")
            peer.terminal(b"From file")
            peer.send(b"\t" * (2 if vault_available else 1) + b"\r")
            if vault_available:
                peer.terminal(b"Choose where to keep the imported key")
                peer.send(b"\t\r")
            peer.terminal(b"Dotenv file path for openrouter")
            peer.send(os.fsencode(source) + b"\r")
            peer.terminal(b"Exact variable name in that file")
            peer.send(variable.encode() + b"\r")
            peer.terminal(b"Route selected")
            assert authorization == []
            peer.send(b"/auth\r")
            peer.terminal(b"openrouter \xc2\xb7 " + (b"saved" if vault_available else b"session key"))
            peer.send(b"Check the imported provider key.\r")
            peer.terminal(b"Wairu route verified.")
            if backend == "classic":
                peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert authorization == [
            ("GET", "/v1/models", f"Bearer {key}"),
            ("POST", "/v1/chat/completions", f"Bearer {key}"),
        ]
        [request] = fake.requests
        assert request["body"]["model"] == model
        assert not fake.failures
        assert config.read_bytes() == original_profile
        assert source.read_bytes() == original_source
        for path in tmp_path.rglob("*"):
            if path != source and path.is_file() and not path.is_symlink():
                content = path.read_bytes()
                assert all(value not in content for value in (key.encode(), other.encode(), os.fsencode(source), variable.encode()))


@pytest.mark.parametrize("record", [False, True])
async def test_reasoning_effort_reaches_each_tool_round(tmp_path, monkeypatch, record):
    original_completion = replacement.completion

    def with_reasoning(body, answer):
        mime, payload = original_completion(body, answer)
        if isinstance(answer, tuple):
            reasoning = "Fixture reasoning for the retained tool request."
            if body.get("stream"):
                first, rest = payload.split("\n\n", 1)
                reply = json.loads(first.removeprefix("data: "))
                reply["choices"][0]["delta"]["reasoning_content"] = reasoning
                payload = f"data: {json.dumps(reply)}\n\n{rest}"
            else:
                reply = json.loads(payload)
                reply["choices"][0]["message"]["reasoning_content"] = reasoning
                payload = json.dumps(reply)
        return mime, payload

    monkeypatch.setattr(replacement, "completion", with_reasoning)
    fake = Script(use_tool=True)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="fixture", name="fixture",
                                 adapter="deepseek", model="deepseek-v4-flash")
        if record:
            config.write_text(config.read_text() + "stream_tools=true\n")
        (tmp_path / "source.txt").write_text("Read this harmless fixture.\n")
        session = REPLSession(config_path=config, provider="fixture", model="deepseek-v4-flash",
                              enable_tui=record, record_turns=record)
        await session.initialize()
        try:
            if record:
                client = session._llmcore
                model = "deepseek-v4-flash"
                assert client.can_record_tool_stream("fixture")
                assert client.can_record_tool_stream("fixture", target=f"fixture:{model}#fixture", model_name=model)
                assert not client.can_record_tool_stream("fixture", target=f"fixture:{model}", model_name=model)
                assert not client.can_record_tool_stream("fixture", target=f"fixture:{model}#missing", model_name=model)
                assert not client.can_record_tool_stream("fixture", target="fixture:other#fixture", model_name=model)
                pin = await client.get_session_input_pin(session.llmcore_session_id)
                with pytest.raises(ValueError, match="Recorded effort requires one pinned provider instance and model"):
                    await client.chat(message="Do not send this.", session_id=session.llmcore_session_id, stream=True,
                                      effort="max", session_input_pin=pin, completion_key="0" * 32)
                assert not fake.requests
            assert effort_choices(session, "fixture", "deepseek-v4-flash") == ("default", "none", "high", "max")
            selected = await apply_route(session, effort="max")
            assert selected.effort == "max"
            response = await session._run_cognitive_cycle("Read source.txt and reply with the fixture answer.")
        finally:
            await session._llmcore.close()

    assert response == "Wairu route verified."
    assert fake.failures == []
    assert len(fake.requests) == 2
    for request in fake.requests:
        assert (request["body"].get("stream") is True) is record
        assert request["body"]["model"] == "deepseek-v4-flash"
        assert request["body"]["thinking"] == {"type": "enabled"}
        assert request["body"]["reasoning_effort"] == "max"
    feedback = fake.requests[-1]["body"]["messages"]
    assert any(message["role"] == "tool" for message in feedback), [
        (m["role"], str(m.get("content"))[:220]) for m in feedback if m["role"] != "system"
    ]
    if record:
        journal = default_journal()
        [row] = journal.streams(str(tmp_path), "coding")
        receipts = CodingReceipts(journal, str(tmp_path), row["id"], parent=session.session_id)
        receipts.load()
        assert receipts.opened["options"]["manual_route"] is True
        assert receipts.opened["options"]["effort"] == "max"
        assert len({step["runtime"] for step in receipts.steps.values()}) == 1
        assert [step["stream_finish_reason"] for step in receipts.steps.values()] == ["tool_calls", "stop"]


def picker_session(monkeypatch):
    from wairu import credentials

    monkeypatch.setattr(credentials, "configured_providers", lambda session, **kwargs: {"missing": {"type": "openai"}})
    monkeypatch.setattr(credentials, "credential_states", lambda session, **kwargs: {
        "openrouter": "environment", "missing": "missing",
    })

    provider = SimpleNamespace(get_name=lambda: "openrouter", default_model="fixture-default",
                               get_supported_parameters=lambda model: {})
    client = SimpleNamespace(
        get_available_providers=lambda: ["openrouter"], get_provider=lambda name: provider,
        get_chat_model_card=lambda provider, model: None, list_chat_model_cards=lambda provider: [],
    )
    monkeypatch.setattr(credentials, "_load_provider_config",
                        lambda session, **kwargs: getattr(client, "config", {}))
    session = REPLSession(provider="openrouter", model="fixture-override", enable_tui=False)
    session._llmcore = client
    return session


async def test_provider_picker_orders_ready_instances_and_uses_provider_default(monkeypatch):
    session = picker_session(monkeypatch)
    choices = await provider_choices(session)
    assert [(row.name, row.credential, row.needs_key) for row in choices] == [
        ("openrouter", "environment", False), ("missing", "missing", True),
    ]

    async def pick(text):
        assert text.index("openrouter · environment") < text.index("missing · missing · add key")
        # Without terminal styling the rows keep numbered entries and the textual key label.
        assert "\x1b" not in text
        return "1"

    selected = await choose_route(session, pick, provider_only=True)
    assert selected.model == "fixture-default", "the ready provider default stays selectable"


async def test_classic_provider_picker_searches_key_status_and_dims_missing(monkeypatch):
    """Classic pickers match key-status words and dim missing rows on real terminals."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import to_formatted_text

    session = picker_session(monkeypatch)
    prompts = []

    class FixtureSession(PromptSession):
        async def prompt_async(self, text):
            prompts.append(text)
            merged = []
            for style, value in to_formatted_text(text):
                if merged and merged[-1][0] == style:
                    merged[-1][1] += value
                else:
                    merged.append([style, value])
            if len(prompts) == 1:
                assert any("missing · missing · add key" in value and "dim" in style
                           for style, value in merged)
                assert any("openrouter · environment" in value and "dim" not in style
                           for style, value in merged)
                assert any("Filter by name or key status" in value for _, value in merged)
                return "environment"
            assert any("openrouter · environment" in value and "dim" not in style
                       for style, value in merged)
            assert not any("missing · missing · add key" in value for _, value in merged)
            return ""

    assert await choose_route(session, FixtureSession().prompt_async, provider_only=True) is None
    assert len(prompts) == 2


async def test_preferred_provider_model_survives_reopen_and_stays_bound_to_destination(tmp_path, monkeypatch, capsys):
    fake = Script()
    with replacement.serve(fake) as base:
        name = "openai"
        configured = "gpt-4.1-mini"
        preferred = "team/chat-model"
        config = setup_workspace(tmp_path, monkeypatch, base, startup=name, name=name,
                                 adapter=name, model=configured)
        original = config.read_text()
        session = REPLSession(config_path=config, provider=name, model=configured, enable_tui=False)
        await session.initialize()
        try:
            complete = session._command_handler.registry.complete
            assert ("/providers default openai", "Provider client loaded") in complete("/providers default op")
            assert (f"/provider default OPENAI {configured}", "Chat model") in complete("/provider default OPENAI gpt-4.1-m")
            assert (f"/context --text --route {name}:{configured}", "Configured or bundled model") in complete(
                f"/context --text --route {name}:gpt-4.1-m"
            )
            await session.process_input(f"/provider default {name} {preferred}")
            assert current_route(session).model == configured
            assert config.read_text() == original and not fake.requests
            capsys.readouterr()
            await session.process_input("/provider default")
            assert f"{name}:{preferred}" in capsys.readouterr().out

            async def browse(prompt):
                assert f"1. {preferred} · saved preference" in prompt
                assert f"{configured} · current route, provider default" in prompt
                return ""

            assert await choose_route(session, browse, provider=name) is None
            assert current_route(session).model == configured and not fake.requests

            await session.process_input(f"/provider {name.upper()}")
            assert current_route(session).provider == name
            assert current_route(session).model == preferred
            assert await session._run_cognitive_cycle("Check the preferred route.") == "Wairu route verified."
            assert [request["body"]["model"] for request in fake.requests] == [preferred]
        finally:
            await session._llmcore.close()

        async def reopen(expected, *, model=None, stale=False):
            launch = REPLSession(config_path=config, provider=name, model=model, launch_effort="default",
                                 enable_tui=False)
            await launch.initialize()
            try:
                assert current_route(launch).model == expected
                if stale:
                    async def browse(prompt):
                        assert preferred not in prompt
                        return ""

                    assert await choose_route(launch, browse, provider=name) is None
                    capsys.readouterr()
                    await launch.process_input(f"/provider default {name}")
                    assert "Saved preference belongs to a different destination" in " ".join(capsys.readouterr().out.split())
                    await launch.process_input(f"/provider default {name} --clear")
            finally:
                await launch._llmcore.close()

        await reopen(preferred)
        await reopen("gpt-6-luna", model="gpt-6-luna")
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()",
             "--config", str(config), "--provider", name, "-p", "Check the headless preferred route."],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "Wairu route verified." in result.stdout
        assert [request["body"]["model"] for request in fake.requests] == [preferred, preferred]

        config.write_text(original.replace(base, "http://127.0.0.1:1"))
        await reopen(configured, stale=True)
        config.write_text(original)
        await reopen(configured)
        assert len(fake.requests) == 2


async def test_provider_preference_saves_effort_without_switching_or_sending(tmp_path, monkeypatch, capsys):
    fake = Script()
    provider, configured, preferred = "deepseek", "deepseek-chat", "deepseek-v4-flash"
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup=provider, name=provider,
                                 adapter=provider, model=configured)
        session = REPLSession(config_path=config, provider=provider, model=configured, enable_tui=False)
        await session.initialize()
        try:
            complete = session._command_handler.registry.complete
            command = f"/provider default {provider} {preferred}"
            assert (f"{command} --effort", "Choose reasoning effort") in complete(f"{command} --ef")
            assert (f"{command} --effort max", "Reasoning effort") in complete(f"{command} --effort ma")
            await session.process_input(f"{command} --effort MAX")
            assert current_route(session).model == configured and not fake.requests
            await session.process_input(f"{command} --effort medium")
            assert "Choose an effort offered for this model" in " ".join(capsys.readouterr().out.split())

            await session.process_input(f"/provider {provider}")
            route = current_route(session)
            assert (route.model, route.effort) == (preferred, "max")
            assert session.route_sources["effort"] == "provider default selection"

            async def pick_provider(_):
                return provider

            await session.process_input(f"/model {configured}")
            assert current_route(session).effort is None
            assert await choose_route(session, pick_provider, provider_only=True) == route

            result = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-B", "-m", "wairu.cli.main", "--config", str(config), "--provider", provider,
                 "--preview-context", "--output-format", "json", "-p", "Preview the route."],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, result.stderr
            preview = json.loads(result.stdout)
            assert preview["requested_effort"] == "max"
            assert not fake.requests

            await session.process_input(f"{command} --effort default")
            assert current_route(session).effort == "max"
            await session.process_input(f"/provider {provider}")
            assert current_route(session).model == preferred and current_route(session).effort is None
            await session.process_input(f"/provider default {provider} --clear")
            await session.process_input(f"/provider {provider}")
            assert current_route(session).model == configured and not fake.requests
        finally:
            await session._llmcore.close()


async def test_selecting_a_missing_provider_registers_it_and_uses_its_default(monkeypatch):
    from wairu import credentials

    session = picker_session(monkeypatch)
    original = session._llmcore
    ready = ["openrouter"]
    original.get_available_providers = lambda: list(ready)
    register = AsyncMock(return_value=(True, "Credential registered."))
    monkeypatch.setattr(credentials, "register_provider_credential", register)

    async def initialize(instance):
        ready.append(instance)
        return True

    monkeypatch.setattr(session, "_ensure_provider_ready", initialize)
    registered = await choose_route(session, AsyncMock(return_value="missing"), provider_only=True)

    register.assert_awaited_once_with(session, "missing", allow_session=True, active_config=None)
    assert registered.provider == session.provider == "missing"
    assert registered.model == "fixture-default"


async def test_bulk_refresh_and_classic_picker_limit_requests_to_eligible_providers(monkeypatch):
    from wairu import credentials
    from wairu.repl import model_catalog

    session = picker_session(monkeypatch)
    session._llmcore.config = {"providers": {
        "openrouter": {"type": "openrouter"}, "missing": {"type": "openai"},
        "incomplete": {"type": "vllm"}, "unsupported": {"type": "anthropic"},
    }}
    checked = []

    def states(_session, *, config, instances=None):
        values = {"openrouter": "environment", "missing": "missing", "incomplete": "local", "unsupported": "saved"}
        names = tuple(values if instances is None else instances)
        checked.append(names)
        return {name: values[name] for name in names}

    monkeypatch.setattr(credentials, "credential_states", states)
    fetch = AsyncMock(side_effect=[({"team/previous": None}, {}), ({"team/new": None}, {})])
    monkeypatch.setattr(model_catalog, "_fetch", fetch)
    result, = await model_catalog.refresh_catalogs(session)
    assert result.provider == "openrouter" and result.count == 1
    fetch.assert_awaited_once_with("openrouter", {"type": "openrouter"}, client=session._llmcore,
                                 session_keys=session._session_provider_keys)
    assert (await model_catalog.refresh_catalogs(session, "missing"))[0].problem.startswith("Credentials required")
    assert (await model_catalog.refresh_catalogs(session, "unsupported"))[0].problem.startswith("Live catalog is unavailable")
    assert fetch.await_count == 1
    assert checked == [("missing", "openrouter"), ("missing",)]

    replies = iter(("openrouter", ":refresh", "team/new"))
    prompts = []

    async def pick(text):
        prompts.append(text)
        return next(replies)

    route = await choose_route(session, pick)
    assert route.model == "team/new" and route.provider == "openrouter"
    assert "team/new · listed by provider" in prompts[-1] and "team/previous · listed by provider" not in prompts[-1]
    assert "Added team/new" in prompts[-1] and "Removed team/previous" in prompts[-1]
    assert "1 added, 1 removed" in prompts[-1] and fetch.await_count == 2


def test_model_parser_preserves_namespaces_and_tags(monkeypatch):
    from wairu.repl.route_picker import model_picker_request

    session = picker_session(monkeypatch)
    assert parse_model_reference(session, "OpenRouter:thinkingmachines/inkling-2-mini") == (
        "openrouter", "thinkingmachines/inkling-2-mini",
    )
    assert parse_model_reference(session, "openrouter/thinkingmachines/inkling-2-mini") == (
        "openrouter", "thinkingmachines/inkling-2-mini",
    )
    assert parse_model_reference(session, "thinkingmachines/inkling-2-mini") == (None, "thinkingmachines/inkling-2-mini")
    assert parse_model_reference(session, "llama:latest") == (None, "llama:latest")
    assert model_picker_request(session, "OpenRouter:") == ("openrouter", None)
    assert model_picker_request(session, "openrouter/") == ("openrouter", None)
    for reference in ("openrouter:thinkingmachines/inkling-2-mini", "llama:latest", "unknown:",
                      "openrouter: --effort high"):
        assert model_picker_request(session, reference) is None


@pytest.mark.parametrize("command", ["/model pick OPENROUTER team has:vision", "/model OPENROUTER:"])
async def test_classic_model_pick_opens_the_requested_provider(monkeypatch, capsys, command):
    import prompt_toolkit
    from llmcore.model_cards import ModelCard
    from llmcore.model_cards.schema import ModelCardSummary

    from wairu.repl.commands import REPLCommandHandler

    session = picker_session(monkeypatch)
    session._prompt_session = object()
    session._llmcore.config = {"providers": {"openrouter": {"type": "openrouter"}}}
    card = ModelCard.model_validate({
        "model_id": "team/custom-chat", "provider": "openrouter", "model_type": "chat", "source": "user",
        "context": {"max_input_tokens": 131072, "max_output_tokens": 32768},
        "capabilities": {"tool_use": True, "vision": True, "structured_output": True},
        "pricing": {"per_million_tokens": {"input": 0.35, "output": 0.75}},
    })
    session._llmcore.list_chat_model_cards = lambda _provider: [ModelCardSummary.from_card(card)]
    session._llmcore.get_chat_model_card = lambda provider, model: card if model == card.model_id else None
    replies = iter(("?team/custom-chat", "?team/unknown-chat", "team has:vision has:tools", "1"))

    async def answer(_):
        assert session.model == "fixture-override"
        return next(replies)

    prompt = AsyncMock(side_effect=answer)
    monkeypatch.setattr(prompt_toolkit, "PromptSession", lambda: SimpleNamespace(prompt_async=prompt))
    commands = REPLCommandHandler(session)
    await commands.handle(command)
    assert session.model == "team/custom-chat"
    initial, known, unknown, filtered = (call.args[0] for call in prompt.await_args_list)
    assert "Choose a model on openrouter" in initial and "?MODEL" in initial
    assert ("fixture-default" not in initial) == ("has:vision" in command)
    assert "openrouter:team/custom-chat" in known
    assert "131,072 input tokens · 32,768 output tokens · local card" in known
    assert "Card lists tools, vision, schemas" in known
    assert "Card base USD/1M tokens · 0.35 in · 0.75 out" in known
    assert "openrouter:team/unknown-chat" in unknown and "No model card" in unknown
    assert "1. team/custom-chat" in filtered and "fixture-default" not in filtered

    capsys.readouterr()
    await commands.handle("/provider list openrouter has:vision has:tools")
    catalog = capsys.readouterr().out
    assert "Models on openrouter · 1 of " in catalog
    assert "team/custom-chat · " in catalog and "fixture-default" not in catalog
    await commands.handle("/model pick bad:instance extra")
    assert "Use /model pick [INSTANCE [QUERY]]." in capsys.readouterr().out
    assert prompt.await_count == 4


async def test_classic_picker_pages_without_losing_its_model_filter(monkeypatch):
    from wairu.repl import route_picker

    session = picker_session(monkeypatch)
    models = {
        "first-vision": ("vision",), "text-only": (), "second-vision": ("vision",),
        "third-vision": ("vision",), "fourth-vision": ("vision",), "fifth-vision": ("vision",),
    }
    monkeypatch.setattr(route_picker, "_PAGE", 2)
    monkeypatch.setattr(route_picker, "model_picker_options", lambda *args, **kwargs: (models, {k: k for k in models}))
    replies = AsyncMock(side_effect=["has:vision", ":next", ":next", ":next", ":prev", "2"])

    selected = await choose_route(session, replies, provider="openrouter")
    initial, filtered, middle, last, last_again, back = (call.args[0] for call in replies.await_args_list)
    assert "Showing 1–2 of 6" in initial and "2. text-only" in initial
    assert "Showing 1–2 of 5" in filtered and "2. second-vision" in filtered
    assert "Showing 3–4 of 5" in middle and "2. fourth-vision" in middle
    assert "Showing 5–5 of 5" in last and "1. fifth-vision" in last
    assert last_again == last and back == middle
    assert selected.model == "fourth-vision"


def _install_capable_model(session, model):
    from llmcore.model_cards import ModelCard
    from llmcore.model_cards.schema import ModelCardSummary

    card = ModelCard.model_validate({
        "model_id": model, "provider": "openrouter", "model_type": "chat", "source": "user",
        "capabilities": {"tool_use": True, "vision": True, "structured_output": True},
    })
    session._llmcore.list_chat_model_cards = lambda provider: [ModelCardSummary.from_card(card)]
    session._llmcore.get_chat_model_card = lambda provider, name: card if name == model else None


async def test_avui_escape_cancels_a_model_switch_ready_to_resume(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock

    from tests.fixtures.interaction import wait_for
    from wairu.repl import route_picker
    from wairu.tui.avui_app import WairuAvui

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    session = picker_session(monkeypatch)
    previous = current_route(session)
    entered, release = asyncio.Event(), asyncio.Event()
    saving, saved, escaped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def persist_selection(*args, **kwargs):
        saving.set()
        await saved.wait()

    remember = AsyncMock(side_effect=persist_selection)
    monkeypatch.setattr(REPLSession, "remember_route", remember)

    async def validate_profile(*args, **kwargs):
        entered.set()
        await release.wait()

    monkeypatch.setattr(route_picker, "_check_gateway_profile", validate_profile)
    backend = HeadlessBackend(HeadlessConfig(Size(100, 24)))
    host = WairuAvui(session, backend)
    shortcut = host._question_shortcut

    def release_at_escape(context):
        is_escape = context.event.payload.get("key") == "Esc"
        if is_escape:
            # The validation has completed in the same event-loop turn as Esc.
            release.set()
        shortcut(context)
        if is_escape:
            escaped.set()

    monkeypatch.setattr(host, "_question_shortcut", release_at_escape)
    emitter = EventEmitter(lambda: 1, VirtualClock(), "cancel-route-test")
    run = asyncio.create_task(host.run())

    async def select_model():
        host._open_model_shortcut()
        await wait_for(lambda: host.route_picker is not None and host.route_picker.provider_page is not None)
        picker = host.route_picker
        picker.select_model("openrouter", "fixture-new")
        assert picker.list.activate_cursor()

    async def escape():
        escaped.clear()
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Esc", "repeat": False}))
        await asyncio.wait_for(escaped.wait(), 4)

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("Keep the unsent request.")
        await select_model()
        await asyncio.wait_for(entered.wait(), 4)
        await escape()
        await wait_for(lambda: host.route_picker is None)
        assert current_route(session) == previous
        remember.assert_not_awaited()
        assert host.composer.value == "Keep the unsent request."

        await select_model()
        await asyncio.wait_for(saving.wait(), 4)
        assert current_route(session).model == "fixture-new"
        await escape()
        assert host.route_picker is not None
        assert "Saving the selected route" in host.route_picker.hint.text
        saved.set()
        await wait_for(lambda: host.route_picker is None)
        remember.assert_awaited_once()
        assert host.composer.value == "Keep the unsent request."
    finally:
        release.set()
        saved.set()
        host.app.stop(reason="test complete")
        await run


async def test_avui_opens_vision_picker_without_submitting_a_staged_draft(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size

    from tests.unit.test_avui_app import wait_for
    from wairu.sessions.handoff_images import require_vision_route
    from wairu.tui.avui_app import WairuAvui

    monkeypatch.chdir(tmp_path)
    session = picker_session(monkeypatch)
    client = session._llmcore
    client.routing = SimpleNamespace(settings=lambda: {})
    adapter = client.get_provider("openrouter")
    adapter.supports_inline_chat_image_data = True
    model = "team/vision-model"
    _install_capable_model(session, model)
    session.check_draft_image_route = lambda prompt: require_vision_route(client, session.provider, session.model)
    session._chat = AsyncMock(return_value=True)
    image = {"data": "YWJj", "media_type": "image/png"}
    session._pending_attachments.append(image)
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(100, 24))))
    run = asyncio.create_task(host.run())
    draft = "Describe the staged screenshot."

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text(draft)
        assert host.composer.submit()
        await wait_for(lambda: host.route_picker and host.route_picker.local_models_page is not None)
        assert host.route_picker.route_search.value == "has:vision"
        assert host.route_picker.draft == draft
        assert host.route_picker.matches >= 1
        assert host.composer.value == draft and session.staged_images == (image,)
        assert not host.followups.entries
        session._chat.assert_not_awaited()

        picker = host.route_picker
        picker.route_search.set_value("openrouter has:vision")
        assert picker.route_search.submit()
        await wait_for(lambda: "Choose effort" in picker.title.text)
        adapter.supports_inline_chat_image_data = False
        assert picker.list.activate_cursor()
        await wait_for(lambda: "known vision support" in picker.hint.text)
        assert session.model == "fixture-override" and host.route_picker is picker

        adapter.supports_inline_chat_image_data = True
        assert picker.list.activate_cursor()
        await wait_for(lambda: host.route_picker is None)
        assert session.model == model and host.composer.value == draft and session.staged_images == (image,)
        session._chat.assert_not_awaited()

        assert host.composer.submit()
        await wait_for(lambda: session._chat.await_count == 1)
        session._chat.assert_awaited_once_with(draft, draft_images=(image,))
        assert not session.staged_images
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize(("adapter", "model", "effort"), [
    ("openai", "team/diagnostic-model", "default"),
    ("deepseek", "deepseek-v4-pro", "max"),
])
async def test_avui_probes_a_route_before_switching_from_a_failed_startup(tmp_path, monkeypatch, adapter, model, effort):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock

    from tests.unit.test_avui_app import wait_for
    from wairu.repl.usage_stats import status_rows, usage_rows
    from wairu.tui.avui_app import WairuAvui

    draft, provider = "Preserve my unsent request.", "gateway"

    class ProbeScript(Script):
        def answer(self, body):
            assert body["model"] == model
            if effort != "default":
                assert body["reasoning_effort"] == effort
                assert body["thinking"] == {"type": "enabled"}
            else:
                assert "reasoning_effort" not in body
            if any(message.get("content") == "Reply with OK." for message in body["messages"]):
                return replacement.HttpFailure(401, {"message": "private gateway rejection"})
            if any(tool["function"]["name"] == "wairu_probe" for tool in body.get("tools") or ()):
                assert not body.get("stream") and draft not in json.dumps(body)
                if body["messages"][-1]["role"] == "tool":
                    return json.loads(body["messages"][-1]["content"])["code"]
                return "fixture-test-call", "wairu_probe", {"operation": "ping"}
            return super().answer(body)

    script = ProbeScript()
    with replacement.serve(script) as endpoint:
        config = setup_workspace(tmp_path, monkeypatch, endpoint, startup="offline-startup", name=provider,
                                 adapter=adapter, model=model)
        session = REPLSession(config_path=config, provider="offline-startup", enable_tui=False)
        await session.initialize()
        assert session._llmcore is None
        backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
        host = WairuAvui(session, backend)
        run = asyncio.create_task(host.run())
        try:
            await wait_for(lambda: host.composer.mounted)
            host.composer.set_text(draft)
            assert host.composer.submit()
            await wait_for(lambda: host.route_picker and host.route_picker.provider_page is not None)
            picker = host.route_picker
            assert picker.draft == draft and not script.requests
            picker.select_provider(provider)
            await wait_for(lambda: picker.model_page is not None)
            assert picker.list.activate_cursor()
            await wait_for(lambda: "Test native tools" in backend.plain_text())

            def option_index(prefix):
                return next(
                    row for row in range(len(picker.list.actions))
                    if picker.list.model.at(row)["label"].startswith(prefix)
                )

            def activate(prefix):
                picker.list.move_cursor_edge(False)
                picker.list.move_cursor(option_index(prefix))
                assert picker.list.activate_cursor()

            emitter = EventEmitter(lambda: 1, VirtualClock(), "effort-probe-test")

            def keypress(key):
                backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

            async def probe(label):
                before = len(script.requests)
                activate(label)
                if effort != "default":
                    assert "Choose effort to test" in picker.title.text
                    index = option_index(f"{label} · effort {effort}")
                    await wait_for(lambda: picker.list.tree.focused_widget is picker.list)
                    for _ in range(index):
                        keypress("Down")
                    await wait_for(lambda: picker.list.cursor_key == index)
                    assert len(script.requests) == before
                    keypress("Enter")

            await probe("Test chat")
            await wait_for(lambda: "Manage provider keys" in backend.plain_text())
            assert "Authentication rejected" in backend.plain_text()
            assert f"Requested effort · {effort}" in backend.plain_text()
            assert "private gateway rejection" not in backend.plain_text()
            assert len(script.requests) == 1 and session._llmcore is None and host.composer.value == draft

            previous_client = picker.draft_client
            assert picker.list.activate_cursor()
            await wait_for(lambda: "Provider keys" in picker.title.text and picker.pending is None)
            picker.list.move_cursor_edge(True)
            picker.list.move_cursor(-1)
            assert picker.list.activate_cursor()
            await wait_for(lambda: "Choose effort" in picker.title.text and picker.pending is None)
            assert picker.draft_client is not previous_client

            await probe("Test native tools")
            await wait_for(lambda: "Native tool round trip verified" in backend.plain_text())
            assert len(script.requests) == 3 and not script.failures
            assert session._llmcore is None and host.composer.value == draft
            assert all(draft not in json.dumps(request["body"]) for request in script.requests)
            probe_usage = dict(await usage_rows(session, "probes"))
            assert probe_usage["This run · provider probes"] == "3 requests attempted · 2 returned · 1 failed"
            assert "(2/3 reported)" in probe_usage[f"Probe · {provider}:{model}"]
            provider_status = dict(await status_rows(session, f"providers {provider}"))
            assert provider_status["Last provider probe · this run"].endswith("Native tool round trip verified")
            assert f"effort {effort}" in provider_status["Last provider probe · this run"]
            assert len(script.requests) == 3

            activate(f"Use tested route · effort {effort}")
            await wait_for(lambda: host.route_picker is None)
            assert current_route(session).provider == provider and current_route(session).model == model
            assert current_route(session).effort == (None if effort == "default" else effort)
            assert len(script.requests) == 3 and host.composer.value == draft
            assert host.composer.submit()
            await wait_for(lambda: "Wairu route verified." in backend.plain_text())
            assert len(script.requests) == 4 and draft in json.dumps(script.requests[-1]["body"])
        finally:
            host.app.stop(reason="test complete")
            await run
            if session._llmcore is not None:
                await session._llmcore.close()


@pytest.mark.parametrize("query", ["team chat:2026", "team has:vision has:tools"])
async def test_classic_model_find_uses_local_route_and_confirms_before_switch(monkeypatch, query):
    import prompt_toolkit

    from wairu import credentials
    from wairu.repl import model_catalog
    from wairu.repl.commands import REPLCommandHandler

    session = picker_session(monkeypatch)
    session._prompt_session = object()
    provider = session._llmcore.get_provider("openrouter")
    provider.default_model = "team/chat:2026"
    _install_capable_model(session, provider.default_model)
    monkeypatch.setattr(credentials, "configured_providers", lambda session, **kwargs: {
        "missing": {"type": "openai", "default_model": provider.default_model},
    })
    register, fetch = AsyncMock(), AsyncMock()
    monkeypatch.setattr(credentials, "register_provider_credential", register)
    monkeypatch.setattr(model_catalog, "_fetch", fetch)
    replies = iter(("1", "default"))

    async def answer(_):
        assert session.model == "fixture-override"
        return next(replies)

    prompt = AsyncMock(side_effect=answer)
    monkeypatch.setattr(prompt_toolkit, "PromptSession", lambda: SimpleNamespace(prompt_async=prompt))
    await REPLCommandHandler(session).handle(f"/models find {query}")

    results, selected = (call.args[0] for call in prompt.await_args_list)
    assert "1. openrouter:team/chat:2026 · environment" in results
    assert ("2. missing:team/chat:2026 · missing · add key" in results) == ("has:" not in query)
    assert "Choose reasoning effort" in selected and "openrouter:team/chat:2026" in selected
    assert session.model == "team/chat:2026"
    register.assert_not_awaited()
    fetch.assert_not_awaited()


async def test_classic_retains_draft_until_a_supported_effort_is_selected(tmp_path, monkeypatch):
    from wairu.repl import session as session_module
    from wairu.repl.model_catalog import ModelCatalog, provider_config_scope

    monkeypatch.chdir(tmp_path)
    tty = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(session_module, "sys", SimpleNamespace(stdin=tty, stdout=tty))
    session = picker_session(monkeypatch)
    session._initialized = session.manual_route = session.listed_effort_required = True
    session.reasoning_effort = "high"
    session._llmcore.config = {"providers": {"openrouter": {"type": "openrouter"}}}
    session._llmcore.get_provider("openrouter").get_supported_parameters = lambda model: {"effort": {}, "reasoning_effort": {}}
    scope = provider_config_scope(session._llmcore, "openrouter")
    session._model_catalogs["openrouter"] = ModelCatalog(scope, {session.model: ("low",)})
    draft = "Review this source using an available reasoning effort."
    prompt = AsyncMock(side_effect=[draft, draft, draft, EOFError()])
    effort_prompt = AsyncMock(side_effect=["", "low"])
    session._prompt_session = SimpleNamespace(prompt_async=prompt)
    session._pending_recorded_turn = AsyncMock(return_value=None)
    session.process_input = AsyncMock()
    monkeypatch.setattr(session_module, "PromptSession", lambda: SimpleNamespace(prompt_async=effort_prompt))

    await session.run()

    assert [call.kwargs.get("default") for call in prompt.await_args_list] == [None, draft, draft, None]
    assert all("Choose reasoning effort" in call.args[0] and "2. low" in call.args[0]
               for call in effort_prompt.await_args_list)
    session.process_input.assert_awaited_once_with(draft, operator_shell=True)
    assert session.reasoning_effort == "low"


async def test_avui_provider_and_model_modal(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Point, Size
    from avui.render import Attr
    from avui.runtime import EventEmitter, VirtualClock

    from wairu import credentials
    from wairu.repl import model_catalog
    from wairu.repl.commands import REPLCommandHandler
    from wairu.repl.startup_route import provider_default_command
    from wairu.sessions.journal import default_journal
    from wairu.tui.avui_app import WairuAvui

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    batch = "9" * 32
    default_journal().append(
        stream=batch, workspace=str(tmp_path.resolve()), parent="parent", category="swarm",
        expected_tail=0, command="open", kind="batch.opened",
        body={"description": "Review saved sources", "items": ["Read fixtures", "Review assertions"]},
    )
    session = picker_session(monkeypatch)
    session._llmcore.config = {"providers": {
        "openrouter": {"type": "openrouter"},
        "missing": {"type": "openai", "default_model": "thinkingmachines/inkling-2-mini"},
    }}
    _install_capable_model(session, "team/vision-model")
    monkeypatch.setattr(credentials, "configured_providers", lambda session, **kwargs: {
        "missing": {"type": "openai", "default_model": "thinkingmachines/inkling-2-mini"},
        "openrouter": {"type": "openrouter"},
    })
    model = "thinkingmachines/inkling-2-mini"
    rates = (("prompt", "0.2"), ("completion", "1.2"), ("input_cache_read", "0.04"))
    fetch = AsyncMock(return_value=({model: ("none", "high")}, {model: CatalogModelDetails(("vision",), 100000, 4096, rates)}))
    register = AsyncMock(return_value=(False, "Credential setup cancelled."))
    monkeypatch.setattr(credentials, "register_provider_credential", register)
    session._llmcore.get_provider("openrouter").get_supported_parameters = lambda model: {
        "effort": {}, "reasoning_effort": {},
    }
    monkeypatch.setattr(model_catalog, "_fetch", fetch)
    monkeypatch.setattr("wairu.repl.route_picker.native_openrouter_catalog_settings", lambda provider: {"type": "openrouter"})
    session._command_handler = REPLCommandHandler(session)
    backend = HeadlessBackend(HeadlessConfig(Size(100, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def until(check):
        async with asyncio.timeout(4):
            while not check():
                await asyncio.sleep(0.01)

    try:
        await until(lambda: host.composer.tree is not None and host.composer.tree.focused_widget is host.composer)
        emitter = EventEmitter(lambda: 1, VirtualClock(), "route-picker-test")

        def keypress(key):
            backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

        assert host.composer.insert("/")
        await until(lambda: "Tab completes" in backend.plain_text() and host.slash_menu.rows == 6)
        keypress("PageDown")
        await until(lambda: "Enter inserts" in backend.plain_text())
        assert host.slash_menu.options.cursor_key > 0 and host.composer.value == "/"
        keypress("Esc")
        await until(lambda: not host.slash_menu.rows and "Tab completes" not in backend.plain_text())
        assert host.composer.value == "/" and host.composer.tree.focused_widget is host.composer

        host.composer.set_text("")
        assignment = '/swarm launch --task "Only in the draft"'
        assert host.composer.insert(assignment + " --mo")
        await until(lambda: "Tab completes · --model" in backend.plain_text())
        assert host.slash_menu.options.model.at(0)["label"] == "--model · Choose a worker route"
        keypress("Tab")
        await until(lambda: host.composer.value == assignment + " --model ")

        host.composer.set_text("")
        assert host.composer.insert("/swarm result 99")
        await until(lambda: "Review saved sources" in host.slash_menu.options.model.at(0)["label"])
        keypress("Tab")
        await until(lambda: host.composer.value == f"/swarm result {batch} ")
        assert host.slash_menu.options.model.at(1)["label"] == "2 · Review assertions"

        host.composer.set_text("")
        assert host.composer.insert("/prov")
        await until(lambda: "Alias for /provider" in backend.plain_text())
        keypress("Down")
        await until(lambda: "Enter inserts · /providers" in backend.plain_text())
        keypress("Enter")
        await until(lambda: host.composer.value == "/providers ")
        assert host.route_picker is None and session.model == "fixture-override"
        fetch.assert_not_awaited()
        host.composer.set_text("")
        assert host.composer.insert("/prov")
        await until(lambda: "Tab completes · /provider" in backend.plain_text())
        keypress("Tab")
        await until(lambda: host.composer.value == "/provider")
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and "openrouter · environment" in backend.plain_text())
        assert "missing · missing · add key" in backend.plain_text()
        lines = backend.plain_text().splitlines()
        ready_row = next(i for i, line in enumerate(lines) if "openrouter · environment" in line)
        missing_row = next(i for i, line in enumerate(lines) if "missing · missing · add key" in line)
        canvas = backend.committed_canvas
        assert not canvas.cell(Point(0, ready_row)).style.attrs & Attr.DIM
        assert canvas.cell(Point(0, missing_row)).style.attrs & Attr.DIM
        provider_filter = host.route_picker.route_search
        assert provider_filter.tree.focused_widget is provider_filter
        keypress("End")
        await until(lambda: host.route_picker.list.model.at(host.route_picker.list.cursor_key)["label"] == "Return to chat")
        keypress("Home")
        await until(lambda: host.route_picker.list.cursor_key == 0)
        backend.push_event(emitter.emit("input.text", {"text": "miss"}))
        await until(lambda: "1 matching provider" in backend.plain_text()
                    and "openrouter · environment" not in backend.plain_text())
        missing_row = next(i for i, line in enumerate(backend.plain_text().splitlines())
                           if "missing · missing · add key" in line)
        assert backend.committed_canvas.cell(Point(0, missing_row)).style.attrs & Attr.DIM
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Enter", "repeat": False}))
        await until(lambda: "Credential setup cancelled" in backend.plain_text())
        register.assert_awaited_once_with(session, "missing", allow_session=True, active_config=session._llmcore.config)
        assert session.model == "fixture-override"
        provider_filter.set_value("no-such-provider")
        await until(lambda: "0 matching providers" in backend.plain_text())
        assert not provider_filter.submit()
        provider_filter.set_value("ENV openr")
        await until(lambda: "1 matching provider" in backend.plain_text()
                    and "openrouter · environment" in backend.plain_text())
        assert "missing · missing · add key" not in backend.plain_text()
        assert provider_filter.submit()
        await until(lambda: host.route_picker is None)
        assert session.model == "fixture-default"

        await provider_default_command(session, ["openrouter", "team/preferred-off-catalog"])
        host.composer.set_text("/models pick OPENROUTER")
        assert host.composer.submit()
        await until(lambda: "Choose a model on openrouter" in backend.plain_text()
                    and "Filter models" in backend.plain_text())
        search = host.route_picker.route_search
        assert search.tree.focused_widget is search
        assert host.route_picker.list.model.at(0)["label"] == "team/preferred-off-catalog · saved preference"
        assert "fixture-default · current route, provider default" in backend.plain_text()
        fetch.assert_not_awaited()
        search.set_value("team has:vision has:schemas")
        await until(lambda: "1 match for team has:vision has:schemas" in backend.plain_text())
        assert "team/vision-model" in backend.plain_text() and "fixture-default" not in backend.plain_text()
        search.set_value("no-such-id")
        await until(lambda: "0 matches for no-such-id" in backend.plain_text())
        assert not search.submit()
        fetch.assert_not_awaited()
        search.set_value("=")
        assert not search.submit()
        await until(lambda: "valid model ID" in backend.plain_text())
        search.set_value(f"={model}")
        assert search.submit()
        await until(lambda: "Fetch provider efforts" in backend.plain_text())
        fetch.assert_not_awaited()
        assert session.model == "fixture-default"
        host.route_picker.list.move_cursor(1)
        assert host.route_picker.list.activate_cursor()
        await until(lambda: "1 listed by provider" in backend.plain_text() and "Choose effort" in backend.plain_text())
        fetch.assert_awaited_once()
        assert session.model == "fixture-default"
        assert "100,000 context tokens · 4,096 output tokens · vision" in backend.plain_text()
        assert "Listed by provider rates · USD/1M tokens · 0.2 in · 1.2 out · 0.04 cache read" in backend.plain_text()
        assert [host.route_picker.list.model.at(i)["label"] for i in range(3)] == ["default", "none", "high"]
        host.route_picker.list.move_cursor(2)
        assert host.route_picker.list.activate_cursor()
        await until(lambda: host.route_picker is None)
        assert session.model == "thinkingmachines/inkling-2-mini" and session.reasoning_effort == "high"

        def tab():
            backend.push_event(emitter.emit("input.key.pressed", {"key": "Tab", "repeat": False}))

        host.composer.set_text("")
        assert host.composer.insert("/model openr")
        tab()
        await until(lambda: host.composer.value == "/model openrouter:")
        assert host.composer.insert("thinking")
        tab()
        await until(lambda: host.composer.value == "/model openrouter:thinkingmachines/inkling-2-mini ")
        assert host.composer.insert("--e")
        tab()
        await until(lambda: host.composer.value.endswith("--effort "))
        assert host.composer.insert("hi")
        tab()
        await until(lambda: host.composer.value.endswith("--effort high "))
        fetch.assert_awaited_once()

        _install_capable_model(session, session.model)
        host.composer.set_text("/models find inkling MINI")
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and "2 of " in backend.plain_text()
                    and "missing:thinkingmachines/inkling-2-mini" in backend.plain_text())
        picker = host.route_picker
        assert picker.list.model.at(0)["label"] == "openrouter:thinkingmachines/inkling-2-mini · environment"
        assert picker.list.model.at(1)["subdued"]
        assert register.await_count == 1
        picker.route_search.set_value("inkling has:reasoning")
        await until(lambda: "0 of " in backend.plain_text())
        assert not picker.route_search.submit()
        picker.route_search.set_value("missing INKLING")
        assert picker.route_search.submit()
        await until(lambda: register.await_count == 2 and "Credential setup cancelled" in backend.plain_text())
        assert session.provider == "openrouter" and session.reasoning_effort == "high"
        picker.route_search.set_value("MINI HAS:VISION has:schemas")
        await until(lambda: "1 of " in backend.plain_text())
        assert picker.route_search.submit()
        await until(lambda: "Choose effort" in backend.plain_text() and "100,000 context tokens" in backend.plain_text())
        assert picker.list.model.at(picker.list.cursor_key)["label"] == "high"
        keypress("End")
        await until(lambda: picker.list.model.at(picker.list.cursor_key)["label"] == "Return to chat")
        keypress("Up")
        await until(lambda: picker.list.model.at(picker.list.cursor_key)["label"] == "Back")
        keypress("Enter")
        await until(lambda: "Find a model across providers" in backend.plain_text())
        assert picker.route_search.value == "MINI HAS:VISION has:schemas"
        assert picker.route_search.submit()
        await until(lambda: "Choose effort" in backend.plain_text())
        keypress("Enter")
        await until(lambda: host.route_picker is None)
        assert session.model == "thinkingmachines/inkling-2-mini" and session.reasoning_effort == "high"
        fetch.assert_awaited_once()

        from wairu.sessions.swarm_routes import MemberRoute

        session._swarm = SimpleNamespace(
            enabled=False, prepare_worker_default=lambda route: MemberRoute(route, "openrouter", "openrouter"),
        )
        host.composer.set_text("/secondary-model")
        assert host.composer.submit()
        await until(lambda: "Choose a worker provider" in backend.plain_text() and not host.route_picker.pending)
        assert host.route_picker.list.activate_cursor()
        await until(lambda: "Choose a model on openrouter" in backend.plain_text())
        search = host.route_picker.route_search
        search.set_value("=other-team/second-model")
        assert search.submit()
        await until(lambda: "Choose effort" in backend.plain_text())
        assert host.route_picker.list.model.at(1)["label"] == "Fetch provider efforts"
        assert host.route_picker.list.activate_cursor()
        await until(lambda: host.route_picker is None)
        assert session.worker_route == "openrouter/other-team/second-model"
        assert session.model == "thinkingmachines/inkling-2-mini" and session.reasoning_effort == "high"

        fetch.return_value = {session.model: ("low",)}, {}
        host.composer.set_text("/model pick openrouter thinkingmachines")
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and not host.route_picker.pending
                    and "Choose a model on openrouter" in backend.plain_text())
        search = host.route_picker.route_search
        assert search.value == "thinkingmachines"
        assert "fixture-default" not in backend.plain_text()
        search.set_value(":refresh")
        assert search.submit()
        await until(lambda: f"Updated {model}" in backend.plain_text())
        keypress("Esc")
        await until(lambda: host.route_picker is None)
        session._chat = AsyncMock(return_value=True)
        draft = "Keep this draft after the catalog changes."
        host.composer.set_text(draft)
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and "Choose effort" in backend.plain_text())
        assert host.route_picker.list.model.at(1)["label"] == "low"
        assert host.composer.value == draft
        session._chat.assert_not_awaited()
        keypress("Esc")
        await until(lambda: host.route_picker is None)
        assert session.reasoning_effort == "high" and host.composer.value == draft
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and "Choose effort" in backend.plain_text())
        host.route_picker.list.move_cursor(1)
        assert host.route_picker.list.activate_cursor()
        await until(lambda: host.route_picker is None)
        assert session.reasoning_effort == "low" and host.composer.value == draft
        session._chat.assert_not_awaited()
        assert host.composer.submit()
        await until(lambda: session._chat.await_count == 1)
        session._chat.assert_awaited_once_with(draft)
    finally:
        host.app.stop(reason="test complete")
        await run
