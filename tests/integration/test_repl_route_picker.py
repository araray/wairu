"""Provider and effort selection through Wairu's normal interactive path."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from wairu.repl.route_picker import apply_route, choose_route, effort_choices, parse_model_reference, provider_choices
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
        try:
            assert parse_model_reference(session, "openai:gpt-6-luna") == ("openai", "gpt-6-luna")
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


@pytest.mark.parametrize("record", [False, True])
async def test_reasoning_effort_reaches_each_tool_round(tmp_path, monkeypatch, record):
    original_completion = replacement.completion

    def with_reasoning(body, answer):
        mime, payload = original_completion(body, answer)
        if isinstance(answer, tuple):
            reply = json.loads(payload)
            reply["choices"][0]["message"]["reasoning_content"] = "Fixture reasoning for the retained tool request."
            payload = json.dumps(reply)
        return mime, payload

    monkeypatch.setattr(replacement, "completion", with_reasoning)
    fake = Script(use_tool=True)
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="fixture", name="fixture",
                                 adapter="deepseek", model="deepseek-v4-flash")
        (tmp_path / "source.txt").write_text("Read this harmless fixture.\n")
        session = REPLSession(config_path=config, provider="fixture", model="deepseek-v4-flash",
                              enable_tui=False, record_turns=record)
        await session.initialize()
        try:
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


def picker_session(monkeypatch):
    from wairu import credentials

    monkeypatch.setattr(credentials, "configured_providers", lambda session: {"missing": {"type": "openai"}})
    monkeypatch.setattr(credentials, "credential_states", lambda session: {
        "openrouter": "environment", "missing": "missing",
    })

    provider = SimpleNamespace(get_name=lambda: "openrouter", default_model="fixture-default",
                               get_supported_parameters=lambda model: {})
    client = SimpleNamespace(
        get_available_providers=lambda: ["openrouter"], get_provider=lambda name: provider,
        get_chat_model_card=lambda provider, model: None, list_chat_model_cards=lambda provider: [],
    )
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
        return "1"

    selected = await choose_route(session, pick, provider_only=True)
    assert selected.model == "fixture-default"


def test_model_parser_preserves_namespaces_and_tags(monkeypatch):
    session = picker_session(monkeypatch)
    assert parse_model_reference(session, "openrouter:thinkingmachines/inkling-2-mini") == (
        "openrouter", "thinkingmachines/inkling-2-mini",
    )
    assert parse_model_reference(session, "openrouter/thinkingmachines/inkling-2-mini") == (
        "openrouter", "thinkingmachines/inkling-2-mini",
    )
    assert parse_model_reference(session, "thinkingmachines/inkling-2-mini") == (None, "thinkingmachines/inkling-2-mini")
    assert parse_model_reference(session, "llama:latest") == (None, "llama:latest")


async def test_avui_provider_and_model_modal(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size

    from wairu.tui.avui_app import WairuAvui

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session = picker_session(monkeypatch)
    backend = HeadlessBackend(HeadlessConfig(Size(100, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def until(check):
        async with asyncio.timeout(4):
            while not check():
                await asyncio.sleep(0.01)

    try:
        await until(lambda: host.composer.tree is not None)
        host.composer.set_text("/provider")
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and "openrouter · environment" in backend.plain_text())
        assert "missing · missing · add key" in backend.plain_text()
        assert host.route_picker.list.activate_cursor()
        await until(lambda: host.route_picker is None)
        assert session.model == "fixture-default"

        host.composer.set_text("/model")
        assert host.composer.submit()
        await until(lambda: host.route_picker is not None and not host.route_picker.pending
                    and "openrouter · environment" in backend.plain_text())
        assert host.route_picker.list.activate_cursor()
        await until(lambda: "Choose a model on openrouter" in backend.plain_text())
        search = host.route_picker.search
        search.set_text("=thinkingmachines/inkling-2-mini")
        assert search.submit()
        await until(lambda: "Choose effort" in backend.plain_text())
        assert host.route_picker.list.activate_cursor()
        await until(lambda: host.route_picker is None)
        assert session.model == "thinkingmachines/inkling-2-mini"
    finally:
        host.app.stop(reason="test complete")
        await run
