"""Recover a recorded native feedback step after a real SDK context rejection."""

import asyncio
import importlib.util
import inspect
import json
import multiprocessing
import re
import shlex
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_automatic_compaction import prepare, run
from tests.integration.test_interactive_handoff import _command
from tests.integration.test_shared_spending import create
from tests.integration.test_shared_spending import routes as sdk_routes
from wairu.repl.context_recovery import inspect_context_recovery
from wairu.sessions.coding_handoff import CATEGORY

routes = sdk_routes
_OPENAI_MODEL = "gpt-4o-mini"
_RESPONSES_MODEL = "gpt-6.2-sol"


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_assignment", [False, True], ids=["restore", "deduplicate"])
async def test_prepared_worker_retry_restores_the_pinned_assignment(prior_assignment):
    from wairu.sessions.coding_archive import storage_binding
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.reactive_compaction import recovery_options

    async def chat(*, context_recovery=None):
        pytest.fail("Restoring request options must not dispatch")

    client = SimpleNamespace(chat=chat, chat_with_usage=chat,
                             get_runtime_config=lambda _: {"type": "json", "path": "saved-sessions"})
    task = "Check the original source observations."
    guidance = "Preserve the exact verifiable evidence."
    expected_guidance = f"{guidance}\n\nOriginal worker assignment:\n{task}"
    handoff = {"storage": storage_binding(client), "retain_assignment": True, "source_ids": ["opening-source"],
               "source_digest": "sha256:" + "0" * 64, "text": "Saved conversation evidence."}
    retry = {"step": 4, "handoff": handoff}
    receipts = SimpleNamespace(opened={"prompt": task}, image_limits=None, direct_input_window=False, last_context_rejection=None,
                               context_retry=retry, context_retry_handoff=retry)

    prepared = await recovery_options(client, receipts, 4, "saved-request", {}, worker_options={
        "request_guidance": expected_guidance if prior_assignment else guidance,
    })
    assert prepared["request_guidance"] == expected_guidance
    assert prepared["history_handoff"] == _handoff(handoff)


class _ExitPrompt:
    def __init__(self, **kwargs):
        pass

    async def prompt_async(self, label):
        return "/quit"


def _register_openai_fixture(monkeypatch, *, responses=False):
    from llmcore.providers.manager import ProviderManager
    from llmcore.providers.openai_provider import OpenAIProvider

    register = ProviderManager._load_configured_providers
    model = _RESPONSES_MODEL if responses else _OPENAI_MODEL

    def register_openai(manager):
        register(manager)
        manager._providers["openai"] = OpenAIProvider({
            "api_key": "offline-fixture",
            "default_model": model,
            "responses_api": "auto" if responses else "never",
        })

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", register_openai)
    return model


def _tool_feedback(wire):
    if "input" in wire:
        return [{"tool_call_id": row["call_id"], "content": row["output"]}
                for row in wire["input"] if row.get("type") == "function_call_output"]
    if wire["model"].startswith("claude-"):
        return [{"tool_call_id": block["tool_use_id"], "content": block["content"]}
                for message in wire["messages"] if message["role"] == "user"
                for block in message["content"] if block["type"] == "tool_result"]
    return [row for row in wire["messages"] if row["role"] == "tool"]


def _add_messages_fixture(monkeypatch, calls, *, stream):
    from llmcore.providers.anthropic_provider import AnthropicProvider
    from llmcore.providers.manager import ProviderManager

    from tests.integration.test_anthropic_stream_recovery import MODEL, buffered_completion, completion

    pytest.importorskip("anthropic")
    http = pytest.importorskip("httpx2")
    register = ProviderManager._load_configured_providers
    transport = http.AsyncHTTPTransport.handle_async_request

    def register_messages(manager):
        register(manager)
        manager._providers["anthropic"] = AnthropicProvider({
            "api_key": "offline-fixture", "default_model": MODEL, "capability_lookup": False,
        })

    async def handle(client, request):
        if request.url.path == "/v1/messages/count_tokens":
            payload = await request.aread()
            return http.Response(200, json={"input_tokens": (len(payload) + 3) // 4})
        if request.url.path != "/v1/messages":
            return await transport(client, request)
        body = json.loads(await request.aread())
        assert body["stream"] is stream
        calls.append((request.url.path, body))
        if calls.http_failure and calls.http_failure(body):
            return http.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": "prompt is too long: 24001 tokens > 24000 maximum",
            }})
        reply = await calls.scripted_reply(body, None)
        if tool_calls := reply.get("tool_calls"):
            [tool] = tool_calls
            answer = tool["id"], tool["function"]["name"], json.loads(tool["function"]["arguments"])
        else:
            answer = reply["content"]
        content_type, payload = (completion if stream else buffered_completion)(body, answer)
        return http.Response(200, content=payload, headers={"Content-Type": content_type})

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", register_messages)
    monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", handle)
    return MODEL


def _add_responses_fixture(monkeypatch, calls, *, stream=False, provider="openai"):
    import httpx

    from llmcore.providers.manager import ProviderManager

    from tests.integration.test_openai_responses_recovery import responses_completion

    if provider != "openai":
        register = ProviderManager._load_configured_providers

        def register_responses(manager):
            register(manager)
            manager._providers[provider].responses_api = "always"

        monkeypatch.setattr(ProviderManager, "_load_configured_providers", register_responses)

    transports = [httpx]
    if importlib.util.find_spec("httpx2") is not None:
        import httpx2
        transports.append(httpx2)

    def route(original, response):
        async def handle(transport, request):
            if provider == "kimi" and request.url.path == "/v1/tokenizers/estimate-token-count":
                size = len(await request.aread())
                return response(200, json={"data": {"total_tokens": (size + 3) // 4}})
            if request.url.path != "/v1/responses":
                return await original(transport, request)
            body = json.loads(await request.aread())
            assert body["stream"] is stream
            calls.append((request.url.path, body))
            if calls.http_failure and (failure := calls.http_failure(body)):
                status, code = failure
                return response(status, json={"error": {"code": code, "message": "maximum context length"}})
            reply = await calls.scripted_reply(body, None)
            if stream:
                if tool_calls := reply.get("tool_calls"):
                    [tool] = tool_calls
                    answer = tool["id"], tool["function"]["name"], json.loads(tool["function"]["arguments"])
                else:
                    answer = reply["content"]
                mime, payload = responses_completion(body, answer)
                return response(200, content=payload, headers={"Content-Type": mime})
            output = [
                {"type": "function_call", "call_id": call["id"], "id": "item_" + call["id"], **call["function"]}
                for call in reply.get("tool_calls", ())
            ]
            if reply["content"] is not None:
                output.append({"type": "message", "role": "assistant",
                               "content": [{"type": "output_text", "text": reply["content"], "annotations": []}]})
            return response(200, json={
                "id": "resp_fixture", "model": body["model"], "object": "response", "created_at": 1,
                "status": "completed", "output": output,
                "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
            })
        return handle

    for module in transports:
        kind = module.AsyncHTTPTransport
        monkeypatch.setattr(kind, "handle_async_request", route(kind.handle_async_request, module.Response))


@pytest.mark.parametrize(("routes", "guarded", "provider", "responses", "native_stream"), [
    ("unbudgeted", False, "deepseek", False, False),
    ("budgeted", True, "deepseek", False, False),
    ("unbudgeted", False, "openai", False, False),
    ("unbudgeted", False, "openai", True, False),
    ("unbudgeted", False, "kimi", True, True),
    ("unbudgeted", False, "deepseek", True, True),
    ("unbudgeted", False, "anthropic", False, False),
    ("unbudgeted", False, "anthropic", False, True),
], indirect=["routes"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_terminal_recovers_shortened_native_feedback_without_repeating_the_verifier(
    routes, monkeypatch, guarded, provider, responses, native_stream,
):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager

    from wairu.repl import session
    from wairu.sessions import reactive_compaction
    from wairu.sessions.journal import JournalWriter, default_journal

    if "context_recovery" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore native context recovery")
    if guarded and not getattr(LLMCore, "supports_guarded_context_recovery", False):
        pytest.skip("requires llmcore guarded context recovery")
    config, calls = routes
    if provider == "anthropic":
        from llmcore.providers.anthropic_provider import AnthropicProvider

        if not hasattr(AnthropicProvider, "supports_native_context_recovery"):
            pytest.skip("requires llmcore Messages context recovery")
        model = _add_messages_fixture(monkeypatch, calls, stream=native_stream)
    else:
        model = _register_openai_fixture(monkeypatch, responses=responses) if provider == "openai" else f"{provider}-fixture"
    if responses:
        from llmcore.providers.kimi_provider import KimiProvider

        if provider != "openai" and getattr(KimiProvider, "supports_native_context_recovery", False) is not True:
            pytest.skip("requires llmcore native SDK Responses context recovery")
        _add_responses_fixture(monkeypatch, calls, stream=native_stream, provider=provider)
    root = config.parent
    profile = config.read_text() + '\n[wairu.compaction]\nauto="literal"\nreactive=true\n'
    profile += f'\n[wairu.protocol]\nstream_tools={str(native_stream or guarded).lower()}\n'
    if native_stream and provider == "anthropic":
        from wairu.sessions.tool_dispatch import ToolDispatcher

        original_init = ToolDispatcher.__init__

        async def consume_visible_text(_text):
            pass

        def with_stream_consumer(self, *args, **kwargs):
            original_init(self, *args, **{**kwargs, "on_token": consume_visible_text})

        monkeypatch.setattr(ToolDispatcher, "__init__", with_stream_consumer)
    config.write_text(profile)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=24_000))
    if guarded:
        original_card = LLMCore.get_model_card

        def enlarged_card(self, provider, model):
            card = original_card(self, provider, model)
            if (provider, model) == ("deepseek", "deepseek-fixture"):
                return card.model_copy(update={"context": card.context.model_copy(update={"max_input_tokens": 24_000})})
            return card

        monkeypatch.setattr(LLMCore, "get_model_card", enlarged_card)
    calls.stream_workers = guarded
    budget = create("0.001") if guarded else None
    (root / "verifier.py").write_text(
        'from pathlib import Path\nwith Path("checks").open("a") as record: record.write("once\\n")\n'
        'print("BEGIN\\n" + "noise " * 1500 + "END")\n',
    )
    prompt = "Run the local verifier and report its result."

    class Prompts(_ExitPrompt):
        def __init__(self, **kwargs):
            self.prompts = iter((prompt, "y", "/quit"))

        async def prompt_async(self, label):
            return next(self.prompts)

    monkeypatch.setattr(session, "PromptSession", Prompts)

    def tool_call(identifier, name, arguments):
        function = {"name": name, "arguments": json.dumps(arguments)}
        return {"role": "assistant", "content": None,
                "tool_calls": [{"id": identifier, "type": "function", "function": function}]}

    async def reply(wire, _message):
        feedback = _tool_feedback(wire)
        if not feedback:
            return tool_call("verifier", "run_command", {"command": shlex.join([sys.executable, "verifier.py"])})
        if feedback[-1]["tool_call_id"] == "verifier":
            match = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", feedback[-1]["content"])
            assert match, feedback[-1]["content"][:100]
            return tool_call("page", "read_tool_output", {"artifact_id": match[1], "offset": 6, "limit": 6})
        assert json.loads(feedback[-1]["content"])["data"] == "noise "
        return {"role": "assistant", "content": "Verified without repeating the check."}

    calls.scripted_reply = reply
    calls.http_failure = lambda wire: (400, "context_length_exceeded") if any(
        row["tool_call_id"] == "verifier" for row in _tool_feedback(wire)
    ) else None
    base = ["--config", str(config), "run", "--engine", "lite", "--no-tui"]
    start = [*base, "--record-turns", "--session", "owner", "--provider", provider, "--model", model]
    if budget:
        start.extend(["--budget", budget])
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    rejected = root / "rejected-feedback.json"
    record = JournalWriter.record

    async def cut_after_preparation(self, command, kind, body, **kwargs):
        seq = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            rejected.write_text(json.dumps(calls[-1][1]))
            reached.set()
            await asyncio.Event().wait()
        return seq

    with monkeypatch.context() as cut:
        cut.setattr(JournalWriter, "record", cut_after_preparation)
        host = context.Process(target=run, args=(start,))
        host.start()
        try:
            assert reached.wait(15), f"host did not prepare a feedback retry, exit code {host.exitcode}"
        finally:
            if host.is_alive():
                host.kill()
            host.join(10)

    assert host.exitcode == -9
    journal, workspace = default_journal(), str(root)
    [turn] = journal.streams(workspace, "coding")
    report = inspect_context_recovery(journal, workspace, "owner", "owner", turn["id"])
    assert "Context retry · prepared · shortened tool feedback · 1 result" in report
    assert ("Responses API" in report) is responses
    assert ("Messages API" in report) is (provider == "anthropic")
    assert (root / "checks").read_text() == "once\n"
    calls.http_failure = None
    monkeypatch.setattr(session, "PromptSession", _ExitPrompt)
    monkeypatch.setattr(reactive_compaction, "_candidate", AsyncMock(side_effect=AssertionError("Repeated compaction")))
    assert "Verified without repeating the check." in " ".join(run([*base, "--resume-turn", turn["id"]]).split())
    [(retry_path, retry), (followup_path, followup)] = calls
    original = json.loads(rejected.read_text())
    assert original["model"] == retry["model"]
    if responses:
        assert retry_path == followup_path == "/v1/responses"
        assert original["instructions"] == retry["instructions"]
        native_items = {"reasoning", "function_call"}
        assert [row for row in original["input"] if row.get("type") in native_items] == [
            row for row in retry["input"] if row.get("type") in native_items
        ]
        if native_stream:
            assert original["stream"] is retry["stream"] is followup["stream"] is True
            assert any(row.get("type") == "reasoning" for row in retry["input"])
    elif provider == "anthropic":
        assert retry_path == followup_path == "/v1/messages"
        assert original["system"] == retry["system"] and original["tools"] == retry["tools"]
        [signed] = [row for row in original["messages"] if row["role"] == "assistant"]
        assert signed in retry["messages"]
        assert [block["type"] for block in signed["content"]] == ["thinking", "redacted_thinking", "tool_use"]
    else:
        assert original["messages"][-3] == retry["messages"][-3]
    [before], [after] = _tool_feedback(original), _tool_feedback(retry)
    assert before["tool_call_id"] == after["tool_call_id"] == "verifier"
    assert len(after["content"]) < len(before["content"])
    assert _tool_feedback(followup)[-1]["tool_call_id"] == "page"
    assert (root / "checks").read_text() == "once\n"
    status = _command(["turn", "show", turn["id"]])
    assert status["closed"] and status["context_retry"]["feedback_calls"] == 1
    api = "responses" if responses else "anthropic_messages" if provider == "anthropic" else None
    assert status["last_context_rejection"]["rejection"].get("api") == api
    if budget:
        charges = _command(["budget", "show", budget, "--attempts"])["attempts"]
        assert [charge["state"] for charge in charges] == ["settled", "unknown", "settled", "settled"]


def prepare_reactive(
    routes, monkeypatch, *, reject_twice=False, code="context_length_exceeded",
    provider="kimi", prepared_window=32000, retry_target=None, retry_window=65536, recovery=False,
    historical_image=False,
):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager

    if "context_recovery" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore native context recovery")
    if provider == "openai":
        _register_openai_fixture(monkeypatch)
    settings = 'auto="literal"\nthreshold=0.99\nreactive=true'
    if retry_target:
        if not hasattr(LLMCore, "preview_context_retry_target"):
            pytest.skip("requires llmcore authorized retry routing")
        settings += f"\nretry_target={json.dumps(retry_target)}"
    if historical_image:
        settings += "\noffload_images=true"
    result = prepare(routes, monkeypatch, settings, recovery=recovery, historical_image=historical_image)
    profile, _, calls, source, transcript, captures = result
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(
        side_effect=lambda adapter, model: retry_window if retry_target and model == "deepseek-fixture" else prepared_window,
    ))
    original = LLMCore.get_model_card

    def cards(self, provider, model):
        card = original(self, provider, model)
        return card.model_copy(update={"context": card.context.model_copy(update={"max_input_tokens": 32000})})

    monkeypatch.setattr(LLMCore, "get_model_card", cards)
    rejected = 0

    def http_failure(payload):
        nonlocal rejected
        if any(msg["role"] == "tool" and msg.get("tool_call_id") == "read" for msg in payload["messages"]):
            rejected += 1
            if rejected == 1 or reject_twice:
                return 400, code
        return None

    calls.http_failure = http_failure
    model = _OPENAI_MODEL if provider == "openai" else f"{provider}-fixture"
    start = [*profile, "--record-turns", "--session", "owner", "--provider", provider, "--model", model]
    return profile, start, calls, source, transcript, captures


def _tool_projection(request):
    messages = request["messages"]
    assert [m["role"] for m in messages[-3:]] == ["assistant", "tool", "user"]
    assert "value = 42" in messages[-2]["content"]
    return messages[-3:]


def _assert_native_exchange_preserved(before, after):
    assert before[0]["tool_calls"] == after[0]["tool_calls"]
    assert before[1]["tool_call_id"] == after[1]["tool_call_id"]
    assert before[1]["content"] == after[1]["content"]
    assert before[2]["content"] == after[2]["content"]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_authorized_larger_retry_preserves_history_and_pins_followup_steps(routes, monkeypatch):
    target = "deepseek:deepseek-fixture"
    _, start, calls, source, _, captures = prepare_reactive(routes, monkeypatch, retry_target=target)

    async def reply(payload, message):
        if (
            payload["model"] == "deepseek-fixture"
            and payload["messages"][-2].get("tool_call_id") == "read"
        ):
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "read-again", "type": "function",
                "function": {"name": "read_file_lines", "arguments": json.dumps({"path": "example.py"})},
            }]}
        return message

    calls.scripted_reply = reply
    assert "Checked." in run(start)
    sent = [body for _, body in calls]
    assert [body["model"] for body in sent] == [
        "kimi-fixture", "kimi-fixture", "deepseek-fixture", "deepseek-fixture", "kimi-fixture",
    ]
    _assert_native_exchange_preserved(_tool_projection(sent[1]), _tool_projection(sent[2]))
    assert any("larger log payload" in (msg["content"] or "") for msg in sent[2]["messages"])
    assert sent[3]["messages"][-2]["tool_call_id"] == "read-again"
    following, recovered = [_command(["turn", "show", row["id"]]) for row in _command(["turn", "list"])[:2]]
    assert recovered["context_retry_target"] == target + "#deepseek" == recovered["context_retry"]["target"]
    assert recovered["closed"] and len(recovered["calls"]) == 2
    assert "context_retry" not in following and source.journal.streams(source.workspace, CATEGORY) == []
    trace = next(report for path in captures.glob("*.jsonl") if (
        report := _command(["trace", "show", str(path)])
    )["turn_id"] == recovered["turn_id"])
    assert trace["context_retry_bindings"] == [
        {"attempt": attempt, "journal_seq": recovered["context_retry"]["sequence"]} for attempt in (3, 4)
    ]
    assert [attempt["context"]["estimated_budget"]["max_tokens_for_model"]
            for attempt in trace["provider_attempts"]] == [32000, 32000, 65536, 65536]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_reactive_retry_allows_the_output_it_admitted_before_publication(routes, monkeypatch):
    _, start, calls, source, _, _ = prepare_reactive(routes, monkeypatch, recovery=True)
    sequence, artifact = next(source.output_receipts())
    identifier = artifact["artifact_id"]
    pages = []

    async def reply(payload, default):
        messages = payload["messages"]
        if messages[-1]["content"].endswith("Confirm the evidence again."):
            return default
        latest = messages[-2] if len(messages) > 1 else {}
        if latest.get("tool_call_id") == "read":
            assert identifier in json.dumps(messages) and not source.journal.streams(source.workspace, CATEGORY)
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "reactive-output", "type": "function", "function": {"name": "read_tool_output",
                    "arguments": json.dumps({"artifact_id": identifier, "offset": 8, "limit": 11})},
            }]}
        if latest.get("tool_call_id") == "reactive-output":
            assert not source.journal.streams(source.workspace, CATEGORY)
            pages.append(json.loads(latest["content"]))
        return default

    calls.scripted_reply = reply
    assert "Checked." in run(start)
    [page] = pages
    assert page["source_turn"] == source.id and page["source_sequence"] == sequence and page["data"] == "calibration"
    assert len(calls) == 5 and len(source.journal.streams(source.workspace, CATEGORY)) == 1


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_same_window_retry_never_reaches_the_authorized_route(routes, monkeypatch):
    _, start, calls, source, _, _ = prepare_reactive(
        routes, monkeypatch, retry_target="deepseek:deepseek-fixture", retry_window=32000,
    )
    assert "context_recovery_stopped" in run(start)
    status = _command(["turn", "show", _command(["turn", "list"])[0]["id"]])
    assert len(calls) == 2 and status["context_retry_stop"]["not_sent"]
    assert "no larger usable context window" in status["context_retry_stop"]["reason"]
    assert status["unsettled_model_step"] is None and source.journal.streams(source.workspace, CATEGORY) == []
    report = inspect_context_recovery(source.journal, source.workspace, source.parent, source.parent)
    assert f"Turn {status['turn_id']} · pending" in report
    assert "Context retry stopped" in report and "retry request not sent" in report
    assert "no larger usable context window" in report and "--resume-turn" not in report


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_unconfigured_retry_route_fails_before_opening_a_turn(routes, monkeypatch):
    _, start, calls, source, _, _ = prepare_reactive(routes, monkeypatch, retry_target="missing:never-configured")
    assert "configured context retry route is unavailable" in run(start)
    assert calls == [] and [row["id"] for row in _command(["turn", "list"])] == [source.id]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("provider", ["kimi", "deepseek", "openai"])
def test_context_retry_preserves_open_exchange_and_publishes_the_successful_cut(routes, monkeypatch, provider):
    from llmcore.routing import context_manifest

    _, start, calls, source, _, captures = prepare_reactive(routes, monkeypatch, provider=provider)
    assert "Checked." in run(start)
    sent = [body for _, body in calls]
    model = start[-1]
    assert len(sent) == 4 and all(body["model"] == model for body in sent)
    _, rejected, recovered, following = sent
    assert _tool_projection(rejected) == _tool_projection(recovered)
    assert any("larger log payload" in (m["content"] or "") for m in rejected["messages"])
    before, after = [sum(len(m["content"] or "") for m in body["messages"]) for body in (rejected, recovered)]
    assert after < before

    next_turn, retried = _command(["turn", "list"])[:2]
    status = _command(["turn", "show", retried["id"]])
    assert status["context_pressure"]["outcome"] == "below_watermark"
    proof = status["last_context_rejection"]
    assert proof["step"] == 1 and proof["rejection"]["input_bytes"] > 40000
    assert status["context_retry"]["rejection_sequence"] == proof["sequence"]
    assert status["closed"] and status["unsettled_model_step"] is None
    stream, = source.journal.streams(source.workspace, CATEGORY)
    published, = source.journal.events(source.workspace, CATEGORY, stream["id"])
    assert published["body"]["text"] in [m["content"] for m in following["messages"]]
    assert _command(["turn", "show", next_turn["id"]])["history_handoff"]["sequence"] == published["seq"]
    report = inspect_context_recovery(source.journal, source.workspace, source.parent, source.parent)
    assert f"Turn {retried['id']} · settled" in report
    assert f"Provider rejected context · {provider}:{model} · step 2 · receipt {proof['sequence']}" in report
    assert "below watermark" in report and "Local token estimates" in report
    assert "Context retry · settled · shorter history" in report
    assert "published from this retry" in report and "larger log payload" not in report and "value = 42" not in report
    with pytest.raises(ValueError, match="Unknown recorded turn"):
        inspect_context_recovery(source.journal, source.workspace, "another-parent", source.parent, retried["id"])
    with pytest.raises(ValueError, match="Unknown recorded turn"):
        inspect_context_recovery(source.journal, source.workspace + "/elsewhere", source.parent, source.parent, retried["id"])
    traces = {
        (report := _command(["trace", "show", str(path)]))["turn_id"]: (path, report)
        for path in captures.glob("*.jsonl")
    }
    path, trace = traces[retried["id"]]
    assert trace["context_retry_bindings"] == [{"attempt": 3, "journal_seq": status["context_retry"]["sequence"]}]
    assert _command(["trace", "ancestry", str(path), "2"])["state"] == "no_handoff_evidence"
    repaired = _command(["trace", "ancestry", str(path), "3"])
    subsequent = _command(["trace", "ancestry", str(traces[next_turn["id"]][0]), "1"])
    state = "matched_at_adapter_input" if hasattr(context_manifest, "handoff_context_identity") else "producer_range_unavailable"
    assert repaired["state"] == subsequent["state"] == state
    source_cut = {
        "source_turn": retried["id"], "source_sequence": proof["sequence"],
        "covered_messages": len(published["body"]["source_ids"]), "cause": "rejection", "projection": "literal",
    }
    assert repaired["cuts"] == [{"scope": "turn", "sequence": status["context_retry"]["sequence"], **source_cut}]
    assert subsequent["cuts"] == [{"scope": "handoff", "sequence": published["seq"], **source_cut}]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_candidate_that_does_not_shrink_prepared_input_stops_before_retry_transport(routes, monkeypatch):
    _, start, calls, source, transcript, _ = prepare_reactive(routes, monkeypatch, prepared_window=7000)
    transcript.messages[4].content = "Earlier check settled."
    (routes[0].parent / "sessions/owner.json").write_text(transcript.model_dump_json())
    run(start)
    status = _command(["turn", "show", _command(["turn", "list"])[0]["id"]])
    assert len(calls) == 2
    assert status["context_retry_stop"]["not_sent"] and "did not shrink" in status["context_retry_stop"]["reason"]
    assert status["unsettled_model_step"] is None
    assert source.journal.streams(source.workspace, CATEGORY) == []


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("canonical", [True, False])
def test_second_overflow_stops_and_untyped_error_keeps_uncertainty(routes, monkeypatch, canonical):
    profile, start, calls, source, _, _ = prepare_reactive(
        routes, monkeypatch, reject_twice=True, code="context_length_exceeded" if canonical else "unknown",
    )
    run(start)
    turn = _command(["turn", "list"])[0]["id"]
    status = _command(["turn", "show", turn])
    assert len(calls) == (3 if canonical else 2)
    assert not status["closed"] and source.journal.streams(source.workspace, CATEGORY) == []
    if canonical:
        assert status["unsettled_model_step"] is None
        assert "exhausted" in status["context_retry_stop"]["reason"]
        assert "context_recovery_stopped" in run([*profile, "--resume-turn", turn])
        assert len(calls) == 3
    else:
        assert status["unsettled_model_step"] == 1 and "context_retry" not in status
        assert "provider_outcome_unknown" in run([*profile, "--resume-turn", turn])
        assert len(calls) == 2


@pytest.mark.parametrize("routes", ["budgeted"], indirect=True)
@pytest.mark.parametrize(("provider", "code", "limit", "result"), [
    ("kimi", "context_length_exceeded", "0.001", "settled"),
    ("deepseek", "context_length_exceeded", "0.001", "settled"),
    ("deepseek", "invalid_request_error", "0.001", "budget_unconfirmed"),
    ("kimi", "context_length_exceeded", "0.000032036", "budget_denied"),
])
def test_guarded_context_retry_keeps_each_spending_receipt(routes, monkeypatch, provider, code, limit, result):
    from llmcore.api import LLMCore

    from wairu.repl import session

    if not getattr(LLMCore, "supports_guarded_context_recovery", False):
        pytest.skip("requires llmcore guarded context recovery")
    profile, start, calls, source, _, _ = prepare_reactive(routes, monkeypatch, provider=provider, code=code)
    calls.stream_workers = True
    calls.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
    budget = create(limit)
    terminal = run([*start, "--budget", budget])
    requests = [wire for _, wire in calls]
    rows = _command(["turn", "list"])
    turn = rows[-2]["id"]
    status = _command(["turn", "show", turn])
    balance = _command(["budget", "show", budget, "--attempts"])
    assert len(requests) == len(balance["attempts"]) == (4 if result == "settled" else 2)
    assert all(wire["stream"] is True and wire["model"] == f"{provider}-fixture" for wire in requests)
    assert len(set(calls.hosts)) == 1
    unknown, = [a for a in balance["attempts"] if a["state"] == "unknown"]
    assert unknown["owner"] == f"coding/{turn}" and balance["held"] == unknown["ceiling"] > 0
    assert len([a for a in balance["attempts"] if a["state"] == "settled"]) == len(requests) - 1
    assert bool(status.get("last_context_rejection")) == (code == "context_length_exceeded")
    if result == "settled":
        assert "Checked." in terminal and status["closed"]
        assert _tool_projection(requests[1]) == _tool_projection(requests[2])
        assert len(json.dumps(requests[2]["messages"])) < len(json.dumps(requests[1]["messages"]))
        assert len(status["calls"]) == 1
        assert status["context_retry"]["rejection_sequence"] == status["last_context_rejection"]["sequence"]
        assert source.journal.streams(source.workspace, CATEGORY)
        monkeypatch.setattr(session, "PromptSession", _ExitPrompt)
        assert "Checked." in run([*profile, "--resume-turn", turn]) and len(calls) == 4
    else:
        assert result in terminal and not status["closed"]
        assert bool(status.get("context_retry")) == (result == "budget_denied")
        assert not source.journal.streams(source.workspace, CATEGORY)


@pytest.mark.parametrize(("routes", "retry_target", "guarded"), [
    ("unbudgeted", None, False),
    ("unbudgeted", "deepseek:deepseek-fixture", False),
    ("budgeted", None, True),
], indirect=["routes"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_restart_reuses_the_saved_retry_after_a_process_kill(routes, monkeypatch, retry_target, guarded):
    from llmcore.api import LLMCore

    from wairu.repl import session
    from wairu.sessions import reactive_compaction
    from wairu.sessions.journal import JournalWriter

    if guarded and not getattr(LLMCore, "supports_guarded_context_recovery", False):
        pytest.skip("requires llmcore guarded context recovery")
    profile, start, calls, source, _, _ = prepare_reactive(
        routes, monkeypatch, retry_target=retry_target, recovery=True, historical_image=retry_target is None and not guarded,
    )
    budget = create("0.001") if guarded else None
    if budget:
        calls.stream_workers = True
        calls.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
        start.extend(["--budget", budget])
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    record = JournalWriter.record
    rejected_wire = routes[0].parent / "rejected-wire.json"

    async def stop_after_preparation(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            rejected_wire.write_text(json.dumps(_tool_projection(calls[-1][1])))
            reached.set()
            await asyncio.Event().wait()
        return sequence

    monkeypatch.setattr(JournalWriter, "record", stop_after_preparation)
    host = context.Process(target=run, args=(start,))
    host.start()
    try:
        assert reached.wait(15), f"host was stopped before proposing recovery, exit code {host.exitcode}"
        turn = _command(["turn", "list"])[0]["id"]
        receipts = _command(["turn", "show", turn, "--events"])
        assert receipts[-1]["kind"] == "context.retry.prepared"
        prepared = receipts[-1]["body"]
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    assert host.exitcode == -9

    calls.http_failure = None
    output, = [record for record in source.output_records() if record.get("artifact_id")]
    (source.output_directory / f"{output['artifact_id']}.bin").unlink()
    if not retry_target:
        footer = prepared["handoff"]["recovery_footer"]
        assert footer["task_revision"] == 1 and footer["tasks"][0]["status"] == "in_progress"
        assert [record["artifact_id"] for record in footer["output"]] == [output["artifact_id"]]

    monkeypatch.setattr(session, "PromptSession", _ExitPrompt)
    monkeypatch.setattr(JournalWriter, "record", record)
    monkeypatch.setattr(reactive_compaction, "_candidate", AsyncMock(side_effect=AssertionError("Repeated compaction")))
    if budget:
        from llmcore.providers.kimi_provider import KimiProvider

        with monkeypatch.context() as changed:
            changed.setattr(KimiProvider, "chat_destination_revision", lambda _self: "a" * 64)
            assert "configured budgeted route changed" in run([*profile, "--resume-turn", turn])
        assert not calls
    assert "Checked." in run([*profile, "--resume-turn", turn])
    [(_, wire)] = calls
    before, after = json.loads(rejected_wire.read_text()), _tool_projection(wire)
    if retry_target:
        from wairu.cli.turn_watch import _WatchFrames

        assert prepared["target"] == retry_target + "#deepseek" and wire["model"] == "deepseek-fixture"
        _assert_native_exchange_preserved(before, after)
        watch = _WatchFrames()
        projected = [{**frame, "at": row["seq"]} for row in receipts for frame in watch.consume(row)]
        [rejection] = [frame for frame in projected if frame["type"] == "model.context_rejected"]
        [preparation] = [frame for frame in projected if frame["type"] == "model.context_retry_prepared"]
        assert preparation["projection"] == "target" and preparation["rejection_at"] == rejection["at"]
    else:
        assert prepared["handoff"]["text"] in [m["content"] for m in wire["messages"]]
        if not guarded:
            [image] = prepared["handoff"]["offloaded_images"]
            assert image["index"] == 0 and image["media_type"] == "image/png"
        assert not any(isinstance(message["content"], list) for message in wire["messages"])
        assert before == after
    status = _command(["turn", "show", turn])
    assert status["closed"] and len(status["calls"]) == 1
    if budget:
        assert wire["stream"] is True
        balance = _command(["budget", "show", budget, "--attempts"])
        assert sorted(a["state"] for a in balance["attempts"]) == ["settled", "settled", "unknown"]
        assert balance["held"] == sum(a["ceiling"] for a in balance["attempts"] if a["state"] == "unknown")


@pytest.mark.parametrize("routes", ["budgeted"], indirect=True)
@pytest.mark.parametrize("throttled_retry", [False, True], ids=["settled", "throttled"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_guarded_pool_context_retry_stays_with_the_rejecting_member(routes, monkeypatch, throttled_retry):
    from llmcore.api import LLMCore
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.routing.reservations import SpendQuote

    from wairu.repl import session
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.tool_dispatch import ToolDispatcher

    if not getattr(LLMCore, "supports_guarded_pool_context_recovery", False):
        pytest.skip("requires llmcore guarded pool context recovery")
    profile, _, calls, source, _, _ = prepare_reactive(routes, monkeypatch)
    config = routes[0]
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\nmax_attempts=3\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["kimi:kimi-fixture", "deepseek:deepseek-fixture?temperature=0.2"]\n'
        )
    calls.stream_workers = True
    calls.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}

    def reject_feedback(wire):
        if any(m.get("tool_call_id") == "read" for m in wire["messages"]):
            if wire["model"] == "kimi-fixture":
                return 429, "rate_limit_exceeded"
            return 400, "context_length_exceeded"
        return None

    calls.http_failure = reject_feedback
    budget = create("0.001")
    start = [*profile, "--record-turns", "--session", "owner", "--pool", "review", "--budget", budget]
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    record = JournalWriter.record
    rejected_wire = config.parent / "rejected-wire.json"

    async def stop_after_preparation(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            rejected_wire.write_text(json.dumps([wire for _, wire in calls]))
            reached.set()
            await asyncio.Event().wait()
        return sequence

    monkeypatch.setattr(JournalWriter, "record", stop_after_preparation)
    host = context.Process(target=run, args=(start,))
    host.start()
    try:
        assert reached.wait(20), f"host exited before preparing the pool retry, exit code {host.exitcode}"
        turn = _command(["turn", "list"])[0]["id"]
        status = _command(["turn", "show", turn])
        proof = status["last_context_rejection"]["rejection"]
        assert (proof["provider"], proof["instance"], proof["model"]) == ("deepseek", "deepseek", "deepseek-fixture")
        assert status["context_retry"]["rejection_sequence"] == status["last_context_rejection"]["sequence"]
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    assert host.exitcode == -9
    first, limited, rejected = json.loads(rejected_wire.read_text())
    assert [wire["model"] for wire in (first, limited, rejected)] == ["kimi-fixture", "kimi-fixture", "deepseek-fixture"]
    original = _command(["budget", "show", budget, "--attempts"])
    assert sorted(a["state"] for a in original["attempts"]) == ["settled", "unknown", "unknown"]
    own_hold = original["held"]
    ledger = BudgetLedger(source.journal, source.workspace)
    peer_owner = f"coding/{turn}/fixture-peer"
    peer_attempt = "f" * 32
    ledger.reserve(budget, peer_owner, peer_attempt, SpendQuote(**original["attempts"][0]["quote"]), dispatch=True)
    ledger.finish(budget, peer_owner, peer_attempt, usage=None, model=None)
    original = _command(["budget", "show", budget, "--attempts"])
    review = _command(["turn", "recovery", turn, "--json"])
    assert review["phase"] == "context_retry" and not review["coordinator_active"]
    assert review["context"]["state"] == "prepared" and review["context"]["step"] == 1
    assert review["spending"]["held"] == own_hold < original["held"]
    assert review["spending"]["available"] == original["available"]
    assert review["spending"]["holds"]["unknown"]["attempts"] == 2
    assert set(review["spending"]) == {"available", "settled", "held", "holds", "quote_breached"}

    def retry_failure(wire):
        return (429, "rate_limit_exceeded") if throttled_retry and wire["model"] == "deepseek-fixture" else None

    calls.http_failure = retry_failure
    monkeypatch.setattr(session, "PromptSession", _ExitPrompt)
    monkeypatch.setattr(JournalWriter, "record", record)
    resume = [*profile, "--resume-turn", turn]
    with monkeypatch.context() as changed:
        changed.setattr(DeepSeekProvider, "chat_destination_revision", lambda _self: "b" * 64)
        assert "pool membership, tariffs or routing policy changed" in run(resume)
    assert calls == []
    if throttled_retry:
        terminal = run(resume)
        [(_, retry)] = calls
    else:
        read_completion = ToolDispatcher._read_stream_completion
        retry_wire = config.parent / "retry-wire.json"
        reached.clear()

        async def stop_after_reply(self, kwargs, text):
            saved = await read_completion(self, kwargs, text)
            [(_, wire)] = calls
            retry_wire.write_text(json.dumps(wire))
            reached.set()
            await asyncio.Event().wait()
            return saved

        with monkeypatch.context() as cut:
            cut.setattr(ToolDispatcher, "_read_stream_completion", stop_after_reply)
            successor = context.Process(target=run, args=(resume,))
            successor.start()
            try:
                assert reached.wait(20), f"host exited before saving the reply, exit code {successor.exitcode}"
            finally:
                if successor.is_alive():
                    successor.kill()
                successor.join(10)
        assert successor.exitcode == -9
        assert not _command(["turn", "show", turn])["closed"]
        assert not source.journal.streams(source.workspace, CATEGORY)
        retry = json.loads(retry_wire.read_text())
        terminal = run(resume)
        assert calls == []
    assert retry["model"] == rejected["model"] and retry["stream"] is True
    assert retry["temperature"] == rejected["temperature"] == 0.2
    _assert_native_exchange_preserved(_tool_projection(rejected), _tool_projection(retry))
    assert len(json.dumps(retry["messages"])) < len(json.dumps(rejected["messages"]))
    balance = _command(["budget", "show", budget, "--attempts"])
    by_attempt = {attempt["id"]: attempt for attempt in balance["attempts"]}
    for attempt in original["attempts"]:
        assert by_attempt.pop(attempt["id"]) == attempt
    [retry_charge] = by_attempt.values()
    assert retry_charge["quote"]["configured_instance"] == "deepseek"
    current = _command(["turn", "show", turn])
    assert len(current["calls"]) == 1
    if throttled_retry:
        assert "budget_unconfirmed" in terminal and not current["closed"] and retry_charge["state"] == "unknown"
        assert not source.journal.streams(source.workspace, CATEGORY)
    else:
        assert "Checked." in terminal and current["closed"] and retry_charge["state"] == "settled"
        assert source.journal.streams(source.workspace, CATEGORY)
        assert "Checked." in run(resume) and not calls


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("mode", ["older-image", "retained-image", "current-attachment"])
@pytest.mark.parametrize("responses", [False, True], ids=["chat-completions", "responses"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_serialized_image_limit_offloads_only_selected_older_history(routes, monkeypatch, mode, responses):
    from llmcore.api import LLMCore
    from llmcore.context import ContextRecovery
    from llmcore.memory.manager import MemoryManager
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.repl import session
    from wairu.sessions import reactive_compaction
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.trace_timeline import format_timeline_entry, project_coding_timeline

    if not hasattr(ContextRecovery, "image_limits"):
        pytest.skip("requires llmcore native image limits")
    compaction = 'auto="literal"\nthreshold=0.99\nreactive=true\noffload_images=true\nmax_request_images=1\n'
    if not responses:
        compaction += 'retry_target="deepseek:deepseek-fixture"'
    profile, start, calls, source, transcript, _ = prepare(
        routes, monkeypatch, compaction, historical_image=True,
    )
    if responses:
        model = _register_openai_fixture(monkeypatch, responses=True)
        monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
        start = [*profile, "--record-turns", "--session", "owner", "--provider", "openai", "--model", model,
                 "--effort", "low"]
        _add_responses_fixture(monkeypatch, calls)

        async def reply(wire, _message):
            if any(result["tool_call_id"] == "response-image-read" for result in _tool_feedback(wire)):
                return {"role": "assistant", "content": "Checked."}
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": "response-image-read", "type": "function", "function": {
                    "name": "read_file_lines", "arguments": '{"path":"example.py"}',
                }},
            ]}

        calls.scripted_reply = reply
    if mode == "current-attachment":
        image = routes[0].parent / "current.png"
        image.write_bytes(b"new")

        class AttachmentPrompt:
            def __init__(self, **kwargs):
                self.inputs = iter(("/image current.png", "Please request a file.", "/quit"))

            async def prompt_async(self, label):
                return next(self.inputs)

        monkeypatch.setattr(session, "PromptSession", AttachmentPrompt)
    else:
        transcript.messages[-2].metadata["inline_images"] = [{"data": "bmV3", "media_type": "image/png"}]
        store = routes[0].parent / "sessions/owner.json"
        store.write_text(transcript.model_dump_json())
    original = LLMCore.get_model_card

    def larger_card(self, provider, model):
        card = original(self, provider, model)
        capabilities = {"vision": True}
        if responses and model == _RESPONSES_MODEL:
            capabilities["reasoning"] = True
        return card.model_copy(update={
            "context": card.context.model_copy(update={"max_input_tokens": 65536}),
            "capabilities": card.capabilities.model_copy(update=capabilities),
        })

    monkeypatch.setattr(LLMCore, "get_model_card", larger_card)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=65536))
    if mode == "retained-image":
        config = routes[0]
        config.write_text(config.read_text().replace("keep_recent=2", "keep_recent=6"))
        terminal = run(start)
        assert "changing recent or unsupported attachments" in " ".join(terminal.split()), terminal
        assert calls == []
        [pending, _] = _command(["turn", "list"])
        status = _command(["turn", "show", pending["id"]])
        assert status["context_retry_stop"] and status["unsettled_model_step"] is None
        assert status["last_context_rejection"]["request_not_sent"] is True
        assert status["last_context_rejection"]["rejection"].get("api") == ("responses" if responses else None)
        assert "context_retry" not in status
        report = inspect_context_recovery(source.journal, source.workspace, source.parent, source.parent, pending["id"])
        assert "Local image limit · request not sent" in report and "images 2" in report
        assert "Provider rejected context" not in report
        return

    context = multiprocessing.get_context("fork")
    reached = context.Event()
    record = JournalWriter.record

    async def stop_after_preparation(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            assert calls == []
            reached.set()
            await asyncio.Event().wait()
        return sequence

    monkeypatch.setattr(JournalWriter, "record", stop_after_preparation)
    host = context.Process(target=run, args=(start,))
    host.start()
    try:
        assert reached.wait(15), f"host failed before preparing the image retry, exit code {host.exitcode}"
        turn = _command(["turn", "list"])[0]["id"]
        events = _command(["turn", "show", turn, "--events"])
        refusal, retry = events[-2:]
        assert refusal["kind"] == "attempt.context_rejected" and refusal["body"]["request_not_sent"] is True
        assert refusal["body"]["rejection"]["image_source_ids"] == ["constraint"]
        assert refusal["body"]["rejection"].get("api") == ("responses" if responses else None)
        assert retry["kind"] == "context.retry.prepared" and retry["body"]["rejection_sequence"] == refusal["seq"]
        cut = retry["body"]["handoff"]
        assert cut["source_ids"] == ["constraint"]
        assert [entry["message_id"] for entry in cut["offloaded_images"]] == ["constraint"]
        status = _command(["turn", "show", turn])
        assert status["context_pressure"]["outcome"] == "below_watermark"
        assert "image_source_ids" not in status["last_context_rejection"]["rejection"]
        watched = CliRunner().invoke(app, ["turn", "watch", turn, "--once", "--json"])
        assert watched.exit_code == 0, watched.output
        [projection] = [event for line in watched.stdout.splitlines() for event in json.loads(line).get("events", ())
                        if event["type"] == "model.context_rejected"]
        assert projection["image_count"] == 2 and projection["offload_count"] == 1
        assert projection["image_encoded_bytes"] == status["last_context_rejection"]["rejection"]["image_encoded_bytes"]
        assert projection["request_not_sent"] and "image_source_ids" not in projection
        entries, _, _ = project_coding_timeline(events)
        label, *details = format_timeline_entry(entries[refusal["seq"]]).splitlines()
        assert "Native image limit before send" in label
        assert any("2 present · 1 to offload" in line for line in details)
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    assert host.exitcode == -9

    class ExitPrompt:
        def __init__(self, **kwargs):
            pass

        async def prompt_async(self, label):
            return "/quit"

    monkeypatch.setattr(session, "PromptSession", ExitPrompt)
    monkeypatch.setattr(JournalWriter, "record", record)
    monkeypatch.setattr(reactive_compaction, "_candidate", AsyncMock(side_effect=AssertionError("Repeated image cut")))
    assert "Checked." in run([*profile, "--resume-turn", turn])
    [(first_path, first), (feedback_path, feedback)] = calls
    assert first_path == feedback_path == ("/v1/responses" if responses else "/v1/chat/completions")
    assert first["model"] == feedback["model"] == (_RESPONSES_MODEL if responses else "kimi-fixture")
    inputs = "input" if responses else "messages"
    query = first[inputs][-1]["content"]
    if isinstance(query, list):
        query = "".join(part["text"] for part in query if part.get("type") in {"input_text", "text"})
    assert query.endswith("Please request a file.")
    assert cut["text"] in first.get("instructions", "") or any(
        message.get("content") == cut["text"] for message in first[inputs]
    )
    for wire in (first, feedback):
        image_type = "input_image" if responses else "image_url"
        parts = [part for message in wire[inputs] if isinstance(message.get("content"), list)
                 for part in message["content"] if part["type"] == image_type]
        images = [part["image_url"] if responses else part["image_url"]["url"] for part in parts]
        assert images == ["data:image/png;base64,bmV3"]
    if responses:
        assert first["reasoning"]["effort"] == feedback["reasoning"]["effort"] == "low"
        [call] = [item for item in feedback[inputs]
                  if item.get("type") == "function_call" and item.get("call_id") == "response-image-read"]
        result = _tool_feedback(feedback)[-1]
        assert call["call_id"] == result["tool_call_id"] == "response-image-read"
        assert "value = 42" in result["content"]
    else:
        _tool_projection(feedback)
    stream, = source.journal.streams(source.workspace, CATEGORY)
    assert source.journal.events(source.workspace, CATEGORY, stream["id"])[0]["body"] == cut
