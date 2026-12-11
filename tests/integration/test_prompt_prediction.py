"""Exercise AVUI's suggestion lane with the installed llmcore adapter and spend ledger."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tests.fixtures.interaction import wait_for
from tests.integration.test_shared_spending import cli, create
from tests.integration.test_shared_spending import routes as sdk_routes
from wairu.repl.session import REPLSession

routes = sdk_routes


@pytest.mark.parametrize("outcome", ["generated", "rename", "denied", "disabled"])
async def test_recorded_session_title_uses_one_separate_model_request(routes, monkeypatch, outcome):
    from llmcore.memory.manager import MemoryManager

    from wairu.repl.automatic_title import _QUERY

    config, calls = routes
    budget = create("0.000000001" if outcome == "denied" else "0.01")
    coding_budget = create("0.01")
    enabled = "false" if outcome == "disabled" else "true"
    with config.open("a") as stream:
        stream.write(f'\n[wairu.session_titles]\nenabled={enabled}\nroute="kimi:kimi-fixture"\nbudget="{budget}"\n')
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))

    async def reply(payload, message):
        if payload["model"] == "deepseek-fixture":
            return {**message, "content": "FOREGROUND-ONLY-REPLY"}
        assert payload["model"] == "kimi-fixture"
        assert payload.get("max_completion_tokens", payload.get("max_tokens")) == 25
        assert not payload.get("tools") and not payload.get("stream")
        assert [row["role"] for row in payload["messages"]] == ["system", "user"]
        prompt = payload["messages"][-1]["content"]
        assert prompt.endswith(_QUERY) and "Inspect the build configuration" in prompt
        assert "FOREGROUND-ONLY-REPLY" not in prompt
        return {**message, "content": "Build configuration review"}

    calls.scripted_reply = reply
    calls.stream_workers = True
    entered, release = asyncio.Event(), asyncio.Event()
    if outcome == "rename":
        calls.pause_on = (_QUERY, entered, release)
    session = REPLSession(config_path=config, provider="deepseek", model="deepseek-fixture",
                          engine="lite", record_turns=True, budget=coding_budget, enable_tui=False)
    await session.initialize()
    parent = session.session_id
    show = ["session", "show", parent]
    try:
        assert await session._chat("Inspect the build configuration")
        if outcome == "rename":
            await asyncio.wait_for(entered.wait(), timeout=4)
            assert cli(["session", "rename", parent, "My build review"])["title"] == "My build review"
            release.set()
        if outcome == "disabled":
            assert session._title_task is None
        else:
            await session._title_task
        result = cli(show)
        assert result["title"] == {
            "generated": "Build configuration review", "rename": "My build review",
            "denied": "Inspect the build configuration", "disabled": "Inspect the build configuration",
        }[outcome]
        assert result.get("title_source") == ("generated" if outcome == "generated" else None)
        assert [row["response"] for row in result["turns"]] == ["FOREGROUND-ONLY-REPLY"]
        assert await session._chat("Follow up on the build configuration")
        if session._title_task is not None:
            await session._title_task
        title_calls = [payload for _, payload in calls if payload["model"] == "kimi-fixture"]
        assert len(title_calls) == (1 if outcome in {"generated", "rename"} else 0)
        if title_calls:
            usage = cli(["budget", "show", budget, "--by-workload"])["workloads"]["session-title"]
            assert usage["attempts"] == 1 and usage["settled"] > 0
        if outcome == "generated":
            cli(["session", "rename", parent, result["title"]])
            assert "title_source" not in cli(show)
    finally:
        release.set()
        await session.cleanup()


@pytest.mark.parametrize("outcome", ["accept", "edit", "escape", "expire", "unsafe", "denied", "disabled"])
async def test_prediction_keeps_provider_and_composer_authority_separate(routes, monkeypatch, outcome):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import Event
    from llmcore.memory.manager import MemoryManager

    from wairu.repl.prompt_prediction import _QUERY
    from wairu.tui.avui_app import WairuAvui

    config, calls = routes
    budget = create("0.000000001" if outcome == "denied" else "0.01")
    enabled = "false" if outcome == "disabled" else "true"
    with config.open("a") as stream:
        stream.write(f'\n[wairu.prompt_prediction]\nenabled={enabled}\nroute="kimi:kimi-fixture"\nbudget="{budget}"\n')
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    if outcome == "expire":
        monkeypatch.setattr("wairu.tui.avui_app.VISIBLE_SECONDS", 0.4)

    class Conversation(REPLSession):
        async def _run_cognitive_cycle(self, text, **kwargs):
            if outcome == "escape":
                self._transcript.append({"role": "assistant", "kind": "tool_text", "content": "Preparing a tool call."})
            return "The code is ready."

    async def fixture_reply(payload, message):
        assert payload["model"] == "kimi-fixture"
        assert not payload.get("tools") and not payload.get("stream")
        assert [row["role"] for row in payload["messages"]] == ["system", "user"]
        context = payload["messages"][-1]["content"]
        assert context.endswith(_QUERY)
        assert "Fix the build and run the tests." in context and "The code is ready." in context
        assert "Prior chat" not in context and "Preparing a tool call." not in context
        return {**message, "content": "/quit" if outcome == "unsafe" else "Run the tests."}

    calls.scripted_reply = fixture_reply
    entered, release = asyncio.Event(), asyncio.Event()
    if outcome == "edit":
        calls.pause_on = (_QUERY, entered, release)
    session = Conversation(config_path=config, provider="deepseek", enable_tui=False)
    await session.initialize()
    assert session._llmcore is not None
    session._record_turn("user", "Prior chat")
    session._record_turn("assistant", "Earlier reply")
    backend = HeadlessBackend(HeadlessConfig(Size(100, 28)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: host.composer.tree is not None and host.composer.tree.focused_widget is host.composer)
        host.composer.set_text("Fix the build and run the tests.")
        assert host.composer.submit()
        if outcome == "edit":
            await asyncio.wait_for(entered.wait(), timeout=4)
            host.composer.set_text("My own draft")
            release.set()
            await wait_for(lambda: host._prediction_task.done())
            assert host.composer.value == "My own draft" and host._prediction_hint is None
            assert host.prediction.tally.unmetered_calls == 1
            assert cli(["budget", "show", budget])["held"] > 0
            host.composer.set_text("/usage run")
            assert host.composer.submit()
            await wait_for(lambda: "Prediction budget · USD" in host.model.blocks[-1].content)
            assert "1 unmetered" in host.model.blocks[-1].content and "held" in host.model.blocks[-1].content
        elif outcome in {"unsafe", "denied"}:
            await wait_for(lambda: host._prediction_task is not None and host._prediction_task.done())
            assert host._prediction_hint is None and not host.composer.value
        elif outcome == "disabled":
            await wait_for(lambda: len(session.get_transcript()) == 4 and host.turn.done())
            assert host._prediction_task is None
        else:
            await wait_for(lambda: "Tab inserts" in backend.plain_text())
            assert not host.composer.value
            assert all("Run the tests." != row["content"] for row in session.get_transcript())
            assert all("Run the tests." != block.content for block in host.model.blocks)
            assert host.prediction.tally.total_tokens == 11
            assert cli(["budget", "show", budget])["settled"] > 0
            if outcome == "accept":
                router = host.surface.tree.router
                router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "Tab"}))
                assert host.composer.value == "Run the tests."
                assert len(session.get_transcript()) == 4
                host.composer.insert(" Then stop.")
                assert host.composer.submit()
                await wait_for(lambda: len(session.get_transcript()) == 6)
                assert session.get_transcript()[-2]["content"] == "Run the tests. Then stop."
            else:
                if outcome == "escape":
                    host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "Esc"}))
                await wait_for(lambda: host._prediction_task.done())
                assert host._prediction_hint is None and not host.composer.value
        assert len(calls) == (0 if outcome in {"denied", "disabled"} else 1)
        assert not list((config.parent / "sessions").glob("*.json"))
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run
        await session._llmcore.close()
