"""Run the shipped trace entry points with actual offline SDK transports."""

import asyncio
import inspect
import json
import multiprocessing
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_shared_spending import cli, create
from tests.integration.test_shared_spending import routes as _routes

routes = _routes


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
@pytest.mark.parametrize("file_scopes", [False, True])
def test_interactive_capture_leaves_native_sdk_handoff_requests_unchanged(
    routes, observations, monkeypatch, provider, file_scopes,
):
    from typer.testing import CliRunner

    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing.context_manifest import AttemptContextPolicy

    from tests.integration.test_interactive_handoff import _closed_turn, conversation
    from wairu.cli.main import app
    from wairu.repl import session
    from wairu.sessions.coding_handoff import supports_handoff

    if not supports_handoff(LLMCore):
        pytest.skip("requires llmcore verified handoffs")
    if file_scopes and "request_guidance" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    require_context_capture()
    config, sends = routes
    model = provider + "-fixture"
    root = config.parent
    with config.open("a") as stream:
        stream.write('\n[wairu.plugins.files]\nallowed_dirs=["."]\n')
        if file_scopes:
            stream.write("\n[wairu.project]\nscoped_instructions=true\n")
    if file_scopes:
        (root / "section").mkdir()
        (root / "AGENTS.md").write_text("Launch guidance.")
        (root / "section" / "AGENTS.md").write_text("Section guidance.")
        (root / "section" / "example.py").write_text("value = 42\n")

        async def nested_file(payload, message):
            if requests := message.get("tool_calls"):
                requests[0]["function"]["arguments"] = json.dumps({"path": "section/example.py"})
            return message

        sends.scripted_reply = nested_file
    else:
        (root / "example.py").write_text("value = 42\n")
    store, captures = root / "sessions", root / "prepared traces"
    store.mkdir()
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=32000))
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))

    class Prompt:
        def __init__(self, **kwargs):
            self.prompts = iter(("Please request a file", "Summarize the verification.",
                                 "/context", "/status", "/usage last", "/trace recent", "/trace latest", "/quit"))

        async def prompt_async(self, label):
            return next(self.prompts)

    monkeypatch.setattr(session, "PromptSession", Prompt)
    transcript = conversation()
    full_input = []
    from llmcore.providers.kimi_provider import KimiProvider

    capture_http = file_scopes and (provider == "deepseek" or hasattr(KimiProvider, "supports_chat_http_observation"))
    for parent in ("capture-active", "capture-inactive"):
        transcript.id = parent
        (store / f"{parent}.json").write_text(transcript.model_dump_json())
        turn = _closed_turn(root, transcript.messages, parent, provider, model)
        owner = ["--config", str(config)]
        command = [*owner, "turn", "handoff", turn.id, "--session", parent, "--keep-recent", "2"]
        proposal = cli(command)
        cli([*command, "--commit", proposal["proposal"]])
        trace_args = ["--trace-dir", str(captures), "--trace-context"] if parent == "capture-active" else []
        if trace_args and capture_http:
            trace_args.extend(["--trace-http-bodies", "5"])
        result = CliRunner().invoke(app, [
            *owner, "run", "--engine", "lite", "--no-tui", "--record-turns", "--session", parent,
            "--provider", provider, "--model", model, *trace_args,
        ])
        assert result.exit_code == 0 and "Checked." in result.output, (result.output, result.exception)
        if hasattr(AttemptContextPolicy, "capture_native_input"):
            assert result.output.split("Trace closed")[0].count("Prepared wire input") == 3, result.output
            assert "1/1 requests measured" in result.output
            assert "Peak measured wire input" in result.output
        if trace_args:
            assert captures.stat().st_mode & 0o777 == 0o700
            assert "Recent traces for this conversation" in result.output
            assert "Trace closed" in result.output
        else:
            assert "No saved trace captures for this conversation" in result.output
        full_input.append(sends[:])
        sends.clear()
    assert full_input[0] == full_input[1] and len(full_input[0]) == 3
    assert [payload["model"] for _, payload in full_input[0]] == [model] * 3
    for _, payload in full_input[0]:
        assert any(message["content"] == proposal["text"] for message in payload["messages"])
    assert "value = 42" in full_input[0][1][1]["messages"][-2]["content"]
    reports = [cli(["trace", "show", str(capture)]) for capture in captures.glob("*.jsonl")]
    assert len({report["turn_id"] for report in reports}) == len(reports) == 2
    assert all(report["closed"] and report["context_comparison"] for report in reports)
    if hasattr(AttemptContextPolicy, "capture_native_input"):
        observed = [attempt["native_input"] for report in reports for attempt in report["provider_attempts"]]
        serialized = [json.dumps({key: body[key] for key in ("messages", "tools", "response_format") if key in body},
                                 ensure_ascii=False, sort_keys=True, separators=(",", ":")) for _, body in full_input[0]]
        assert sorted((item["input_bytes"], item["input_tokens"]) for item in observed) == sorted(
            (len(body.encode()), (len(body) + 3) // 4) for body in serialized
        )
    if capture_http:
        assert all(report["schema"] == "wairu.trace.v4" for report in reports)
        supported = inspect.signature(AttemptContextPolicy).parameters
        if "http_observer" in supported:
            assert all(attempt["http"]["exchanges"][0]["response"]["state"] == "eof"
                       for report in reports for attempt in report["provider_attempts"])
        else:
            assert all(attempt["http"]["status"] == "unavailable"
                       for report in reports for attempt in report["provider_attempts"])
        if "http_body_observer" in supported:
            for capture in captures.glob("*.jsonl"):
                body = cli(["trace", "body", str(capture), "1", "1", "--direction", "request"])
                assert body["state"] == "complete" and body["retained"] > 0
    assert sorted(
        [event["context"]["native_pairs_observed"] for event in report["provider_attempts"]] for report in reports
    ) == [[0, 1], [1]]
    if file_scopes:
        queries = [payload["messages"][-1]["content"] for _, payload in full_input[0]]
        assert all("Launch guidance." in query for query in queries)
        assert "Section guidance." not in queries[0]
        assert "Section guidance." in queries[1]
        assert "Section guidance." not in queries[2]
        assert sorted(len(report["instruction_bindings"]) for report in reports) == [1, 2]


@pytest.fixture
def observations():
    from llmcore.api import LLMCore

    if "attempt_observer" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires the optional llmcore attempt observer")


def require_context_capture():
    from llmcore.api import LLMCore

    if "attempt_context" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires the optional llmcore context capture policy")


def test_stream_observation_keeps_the_latest_valid_reported_model():
    observations = pytest.importorskip("llmcore.routing.observations")
    published = []
    request = observations.ObservationRequest(published.append, None)
    attempt = request.begin("openrouter", None, "fixture/default", streaming=True)
    attempt.observe_chunk({"model": "fixture/first"})
    attempt.observe_chunk({"model": "fixture/first"})
    attempt.observe_chunk({"model": "https://fixture.invalid/private"})
    assert attempt.reported_model == "fixture/first"
    attempt.observe_chunk({"model": "fixture/second", "usage": {"completion_tokens": 7}})
    attempt.observe_chunk({})
    attempt.finish("returned")
    assert published[-1].reported_model == "fixture/second"
    assert published[-1].completion_tokens == 7
    assert published[-1].chunks == 5


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("retry_owner", ["manager", "sdk"])
def test_trace_matches_each_retry_to_its_own_native_input(routes, observations, monkeypatch, retry_owner):
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.manager import ProviderManager
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from typer.testing import CliRunner

    from benchmarks.chess_observations import _request_evidence
    from wairu.cli.main import app
    from wairu.sessions.trace_export import export_shareable_trace

    if not {"capture_native_input", "http_observer"} <= AttemptContextPolicy.__dataclass_fields__.keys():
        pytest.skip("requires native input and HTTP observability")
    config, sends = routes
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    if retry_owner == "sdk":
        # Exercise multiple exchanges from a client that owns its own retries.
        retry = ProviderManager._run_chat_attempts
        monkeypatch.setattr(ProviderManager, "_run_chat_attempts", retry.__wrapped__)
    sends.record_raw_requests = True
    sends.http_failure = lambda _: (503, "busy", {"Retry-After": "0.01"}) if len(sends) == 1 else None
    path = config.parent / "retry.jsonl"
    prompt = "Check the private retry fixture — διά."
    response = cli(["--config", str(config), "-p", prompt, "--output-format", "json", "--trace-file", str(path),
                    "--trace-context", "--trace-http"])
    assert "Checked." in response["response"] and len(sends.raw_requests) == 2

    report = cli(["trace", "show", str(path)])
    attempts = report["provider_attempts"]
    progressions = cli(["trace", "context", str(path)])["attempts"]

    def check_exchange(request, exchange, actual, number):
        body = json.loads(actual)
        normalized = json.dumps({key: body[key] for key in ("messages", "tools", "response_format") if key in body},
                                ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        estimate = {"version": 1, "exchange": number, "input_tokens": (len(normalized) + 3) // 4,
                    "input_bytes": len(normalized.encode())}
        assert request["exchange"] == exchange["exchange"] == number
        assert request["byte_count"] == exchange["request"]["byte_count"] == len(actual)
        assert request["native_input"] == exchange["native_input"] == estimate
        return estimate

    if retry_owner == "manager":
        first, second = attempts
        assert first["provider_request"] == second["provider_request"]
        assert first["provider_attempt"] != second["provider_attempt"]
        assert [item["outcome"] for item in attempts] == ["failed", "returned"]
        for attempt, progress, actual, status in zip(attempts, progressions, sends.raw_requests, (503, 200), strict=True):
            [request] = progress["http"]["requests"]
            [exchange] = cli(["trace", "http", str(path), attempt["provider_attempt"]])["exchanges"]
            assert request["response_status"] == status
            assert progress["provider_attempt"] == attempt["provider_attempt"]
            assert attempt["native_inputs"] == [check_exchange(request, exchange, actual, 1)]
        return

    [attempt] = attempts
    [progress] = progressions
    assert attempt["outcome"] == "returned"
    exchanges = cli(["trace", "http", str(path), "1"])["exchanges"]
    assert [row["response_status"] for row in progress["http"]["requests"]] == [503, 200]
    for number, (request, exchange, actual) in enumerate(zip(
        progress["http"]["requests"], exchanges, sends.raw_requests, strict=True,
    ), 1):
        assert attempt["native_inputs"][number - 1] == check_exchange(request, exchange, actual, number)
    assert attempt["native_input"] == progress["native_inputs"][-1]
    assert prompt not in json.dumps(progress, ensure_ascii=False)
    tree = CliRunner().invoke(app, ["trace", "context", str(path), "--tree"])
    assert tree.exit_code == 0 and "HTTP 503" in tree.stdout and "HTTP 200" in tree.stdout
    assert tree.stdout.count("Prepared wire input") == 2
    summary = _request_evidence("run", [{"receipt": {"request_sequence": 4, "step": 0, "state": "settled"},
                                         "provider_attempts": [{**progress, "capture": "run"}]}])
    counts = summary["prepared_native_input"]
    assert (counts["measured_attempts"], counts["measured_exchanges"], counts["paired_exchanges"]) == (1, 2, 2)
    assert summary["largest_wire_request"]["native_input"]["exchange"] == summary["largest_wire_request"]["exchange"]
    portable = config.parent / "retry-shareable.jsonl"
    export_shareable_trace(path, portable)
    shared = portable.read_text()
    assert all(field not in shared for field in ('"native_inputs"', '"input_bytes"', '"input_tokens"', prompt))

    # Losing one side of each measurement must not pair it with the other exchange.
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["kind"] == "run.closed"
    rows[-1]["dropped"] += 2
    incomplete = config.parent / "retry-missing.jsonl"
    incomplete.write_text("".join(json.dumps(row) + "\n" for row in rows if not (
        (row.get("phase") == "native_input_prepared" and row["native_input"]["exchange"] == 1)
        or (row.get("http_phase") == "request" and row["exchange"] == 2)
    )))
    capture = cli(["trace", "context", str(incomplete)])
    [attempt] = capture["attempts"]
    first, second = attempt["http"]["requests"]
    assert capture["missing_provider_observations"] == attempt["http"]["missing_observations"] == 1
    assert first["response_status"] == 503 and "native_input" not in first
    assert second["response_status"] == 200 and "byte_count" not in second
    assert second["native_input"]["exchange"] == 2


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize(("capture_context", "capture_http"), [(False, False), (True, False), (False, True), (True, True)])
def test_headless_trace_preserves_failed_and_serving_routes(routes, observations, monkeypatch, capture_context, capture_http):
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Message
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider

    if capture_context:
        require_context_capture()
    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    call = Message(role="assistant", content="", tool_calls=[{
        "id": "fixture-read", "type": "function", "function": {
            "name": "read_file_lines", "arguments": '{"path":"earlier-private-source.txt"}',
        },
    }])
    feedback = Message(role="tool", content="private earlier result", tool_call_id="fixture-read")
    prepare = MemoryManager.prepare_context

    async def route_context(self, **kwargs):
        details = await prepare(self, **kwargs)
        if kwargs["provider_name"] == "deepseek":
            details.prepared_messages[-1:-1] = [call, feedback]
        else:
            details.max_tokens_for_model = 2048
        return details

    monkeypatch.setattr(MemoryManager, "prepare_context", route_context)
    original = DeepSeekProvider.chat_completion

    async def one_sdk_attempt(self, **kwargs):
        return await original(self, **{**kwargs, "disable_sdk_retries": True})

    monkeypatch.setattr(DeepSeekProvider, "chat_completion", one_sdk_attempt)
    path = config.parent / "attempts.jsonl"
    args = ["--config", str(config), "-p", "pressure-first", "--output-format", "json"]
    retain_bodies = capture_http and capture_context
    sends.record_raw_requests = retain_bodies
    sends.gzip_kimi = retain_bodies
    trace_options = ["--trace-context"] if capture_context else []
    if retain_bodies:
        args.append("--record-turn")
        trace_options.extend(["--trace-http-bodies", "5"])
    elif capture_http:
        trace_options.append("--trace-http")
    trace_on = cli([*args, "--trace-file", str(path), *trace_options])
    raw_requests = tuple(sends.raw_requests)
    sends.raw_requests.clear()
    observed_payloads = sends[:]
    sends.clear()
    trace_off = cli(args)
    assert trace_on["response"] == trace_off["response"]
    assert sends == observed_payloads
    if retain_bodies:
        assert tuple(sends.raw_requests) == raw_requests
    assert [body["model"] for _, body in sends] == ["deepseek-fixture", "kimi-fixture"]
    report = cli(["trace", "show", str(path)])
    assert report["schema"] == ("wairu.trace.v4" if capture_http else "wairu.trace.v3") and report["closed"]
    failed, returned = report["provider_attempts"]
    assert failed["attempt"] == returned["attempt"] == 1
    assert failed["provider_request"] == returned["provider_request"]
    assert failed["provider_attempt"] != returned["provider_attempt"]
    assert (failed["route_ordinal"], returned["route_ordinal"]) == (1, 2)
    assert failed["configured_instance"] == "deepseek" and failed["status_code"] == 429
    assert failed["outcome"] == "failed" and "sdk_entered" not in failed["phases"]
    assert returned["configured_instance"] == "kimi" and returned["outcome"] == "returned"
    assert returned["reported_model"] == "kimi-fixture-revision"
    assert returned["representation"] == "semantic_metadata"
    assert report["provider_capture"] == {"missing_observations": 0, "unavailable_calls": []}
    if retain_bodies:
        usage = cli(["turn", "usage", trace_on["turn_id"], "--json"])["native_input"]
        assert usage["measured_requests"] == usage["total_requests"] == 1
        assert failed["native_input"]["input_bytes"] > returned["native_input"]["input_bytes"]
        for field, attempt in (("peak_bytes", failed), ("latest", returned)):
            assert {key: usage[field][key] for key in attempt["native_input"]} == attempt["native_input"]
    matches = cli(["trace", "find", str(path), "--where", "rate-limits"])
    [match] = matches["matches"]
    assert match["attempt"] == 1 and match["fields"]["instance"]["value"] == "deepseek"
    assert match["fields"]["http-status"]["value"] == 429
    assert matches["undetermined"] == int(returned.get("status_code") is None)
    from typer.testing import CliRunner

    from wairu.cli.main import app

    tree = CliRunner().invoke(app, ["trace", "show", str(path), "--tree"])
    assert tree.exit_code == 0 and "HTTP 429" in tree.stdout
    assert "context_manifest" not in failed
    if capture_context:
        assert report["context_comparison"] and "Attempt 2" in tree.stdout
        budget = failed["context"]["estimated_budget"]
        prepared = cli(["trace", "find", str(path), "--where", "http-status=429", "--where",
                        f"estimated-input-tokens={budget['final_token_count']}", "--where",
                        f"estimated-headroom-tokens={budget['available_context_tokens'] - budget['final_token_count']}"])
        [prepared_match] = prepared["matches"]
        assert prepared_match["fields"]["estimated-input-tokens"]["state"] == "observed"
        assert prepared_match["fields"]["estimated-headroom-tokens"]["state"] == "reconstructed"
        assert failed["context"]["native_pairs_observed"] == 1 and returned["context"]["native_pairs_observed"] == 0
        comparison = cli(["trace", "diff", str(path), "1", returned["provider_attempt"]])
        removed = [row for row in comparison["messages"]["changes"] if row["changes"] == ["removed"]]
        assert [row["label"] for row in removed] == ["assistant", "tool"]
        assert removed[1]["paired_before"] == removed[0]["before"]
        assert comparison["estimated_budget_changes"]["max_tokens_for_model"]["after"] == 2048
        tree = CliRunner().invoke(app, ["trace", "diff", str(path), "1", "2", "--tree"])
        assert tree.exit_code == 0 and "removed" in tree.stdout and "2048 tokens" in tree.stdout
    else:
        assert "context_comparison" not in report and "context" not in failed
    if capture_http:
        from llmcore.routing.context_manifest import AttemptContextPolicy

        kimi_http = hasattr(KimiProvider, "supports_chat_http_observation")
        producer_options = inspect.signature(AttemptContextPolicy).parameters
        details = cli(["trace", "http", str(path), "1"])
        if "http_observer" not in producer_options:
            assert details["status"] == "unavailable" and details["exchanges"] == []
        else:
            assert details["status"] == "observed" and details["missing_observations"] == 0
            [exchange] = details["exchanges"]
            assert exchange["request"]["byte_count"] > 0 and exchange["request"]["fingerprint"]
            assert exchange["response"]["status_code"] == 429 and exchange["response"]["state"] == "eof"
            if kimi_http:
                assert returned["http"]["status"] == "observed"
                [second] = returned["http"]["exchanges"]
                assert second["response"]["status_code"] == 200 and second["response"]["state"] == "eof"
                assert second["response"]["content_encoding"] == ("gzip" if retain_bodies else "identity")
                assert second["request"]["fingerprint"] != exchange["request"]["fingerprint"]
            else:
                assert returned["http"]["status"] == "unsupported"
            tree = CliRunner().invoke(app, ["trace", "http", str(path), "1", "--tree"])
            assert tree.exit_code == 0 and "Exchange 1 · HTTP 429" in tree.stdout
            if retain_bodies and "http_body_observer" in producer_options:
                for number, expected in enumerate(raw_requests[:2] if kimi_http else raw_requests[:1], 1):
                    command = ["trace", "body", str(path), str(number), "1", "--direction", "request"]
                    body_file = config.parent / f"request-{number}.bin"
                    retained = cli([*command, "--output", str(body_file)])
                    assert retained["state"] == "complete" and retained["retained"] == len(expected)
                    assert body_file.read_bytes() == expected[:16384]
                if kimi_http:
                    import gzip

                    response_file = config.parent / "kimi-response.gz"
                    retained = cli(["trace", "body", str(path), "2", "1", "--direction", "response",
                                    "--output", str(response_file)])
                    decoded = json.loads(gzip.decompress(response_file.read_bytes()))
                    assert retained["state"] == "complete" and retained["response_mode"] == "raw_stream"
                    assert retained["content_encoding"] == "gzip" and decoded["model"] == returned["reported_model"]
                    assert decoded["choices"][0]["message"]["content"] == "Checked. GOAL_COMPLETE"
                    tree = CliRunner().invoke(app, ["trace", "http", str(path), "2", "--tree"])
                    assert tree.exit_code == 0 and "gzip content encoding" in tree.stdout
    capture = path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    assert all(secret not in capture for secret in (
        "pressure-first", "Checked.", str(config), "offline-fixture",
        "fixture-read", "private earlier result", "earlier-private-source.txt",
    ))
    if capture_context or capture_http:
        output = config.parent / "shareable.jsonl"
        exported = cli(["trace", "export", str(path), "--profile", "shareable", "--output", str(output)])
        path.unlink()
        portable = cli(["trace", "show", str(output)])
        assert portable["sha256"] == exported["sha256"]
        first, second = portable["attempts"]
        assert first["status_code"] == 429 and first["request"] == second["request"] == 1
        assert (first["route_ordinal"], second["route_ordinal"]) == (1, 2)
        assert (first["outcome"], second["outcome"]) == ("failed", "returned")
        assert first["directions"]["request"]["completeness"] == "partial"
        assert second["directions"]["response"]["boundary"] == "adapter_response"
        if capture_http:
            assert portable["schema"] == "wairu.trace.shareable.v2"
            transport = [entry for entry in portable["events"] if entry["kind"] == "provider.transport"]
            for event in transport:
                assert event["provider_attempt"] in ({1, 2} if kimi_http else {1}) and event["exchange"] == 1
                assert all(field not in event for field in (
                    "byte_count", "fragments", "elapsed_ns", "fingerprint", "content_encoding",
                ))
            if kimi_http:
                assert [(event["provider_attempt"], event["status_code"]) for event in transport
                        if event["http_phase"] == "headers"] == [(1, 429), (2, 200)]
        assert all(secret not in output.read_text() for secret in (
            "pressure-first", "fixture-read", "earlier-private-source.txt", str(config),
            "deepseek", "kimi", "deepseek-fixture", "kimi-fixture-revision", "review",
            returned["provider_attempt"], failed["provider_attempt"], failed["provider_request"],
            "context_manifest", "estimated_budget", "fingerprint",
        ))


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
async def test_native_tool_history_matches_the_catalogs_sent_to_the_sdk(routes, monkeypatch):
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Tool
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from openai.resources.chat.completions import AsyncCompletions

    from benchmarks.chess_observations import _request_evidence
    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.sessions.trace import TraceRecorder

    require_context_capture()
    if "http_body_observer" not in AttemptContextPolicy.__dataclass_fields__:
        pytest.skip("Requires bounded native request observation")
    config, sends = routes
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    backend = await _create_llmcore(config, None, None)
    capture = config.parent / "catalog.jsonl"
    recorder = TraceRecorder(capture, provider_attempts=True, trace_context=True, trace_http=True)
    known = Tool(name="read_file", description="Read a bounded file", parameters={"type": "object"})
    private = Tool(name="mcp_internal__inventory", description="A private extension", parameters={"type": "object"})
    revised = known.model_copy(update={"description": "Read a bounded text file"})
    added = Tool(name="grep", description="Find a bounded match", parameters={"type": "object"})
    create_request = AsyncCompletions.create

    async def change_sdk_catalog(self, **options):
        tools = options.get("tools")
        if isinstance(tools, list) and any(row["function"]["name"] == "grep" for row in tools):
            [first, _] = tools
            options["tools"] = [
                {"type": "function", "function": {"name": "injected_gateway_function", "parameters": {}}},
                {**first, "function": {**first["function"], "parameters": {
                    "type": "object", "required": ["private_serialized_parameter"],
                }}},
            ]
        return await create_request(self, **options)

    monkeypatch.setattr(AsyncCompletions, "create", change_sdk_catalog)
    try:
        dispatcher = ToolDispatcher(backend, "tool-catalog", recorder=recorder, continuation_instruction="")
        await dispatcher._chat_once(message="Review the first catalog", system_message=None,
                                    tools=[known, private], save_session=False)
        await dispatcher._chat_once(message="Review the revised catalog", system_message=None,
                                    tools=[revised, added], save_session=False)
        await dispatcher._chat_once(message="Summarize without tools", system_message=None, tools=None, save_session=False)
    finally:
        recorder.close(0)
        await backend.close()
    declarations = [[item["function"] for item in body.get("tools", [])] for _, body in sends]
    assert [[item["name"] for item in catalog] for catalog in declarations] == [
        ["read_file", "mcp_internal__inventory"], ["injected_gateway_function", "read_file"], [],
    ]
    assert declarations[0][0]["description"] != declarations[1][1]["description"]
    audit = cli(["trace", "tools", str(capture)])
    first, second, _ = audit["attempts"]
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert [(row["after"] or row["before"])["label"] for row in second["changes"]] == ["read_file", None, "grep"]
    assert [row["change"] for row in second["changes"]] == ["declaration_changed", "removed", "added"]
    assert audit["attempts"][-1]["catalog"]["total"] == 0
    http = [cli(["trace", "http", str(capture), str(attempt)])["exchanges"][0]["request"]
            for attempt in (1, 2, 3)]
    assert [request["wire_tool_catalog"] for request in http] == [
        {
            "state": "observed", "host_count": 2, "wire_count": 2, "tool_choice": "default",
            "checks": [{"tool": "read_file", "status": "matched", "position": 1}, {"status": "matched", "position": 2}],
            "additional_count": 0, "additional_positions": [],
        },
        {
            "state": "observed", "host_count": 2, "wire_count": 2, "tool_choice": "default",
            "checks": [{"tool": "read_file", "status": "parameters_changed", "position": 2},
                       {"tool": "grep", "status": "absent"}],
            "additional_count": 1, "additional_positions": [1],
        },
        {
            "state": "observed", "host_count": 0, "wire_count": 0, "tool_choice": "default",
            "checks": [], "additional_count": 0, "additional_positions": [],
        },
    ]
    progression = cli(["trace", "context", str(capture)])
    summary = _request_evidence("coding", [
        {"receipt": {"request_sequence": index, "step": index - 1, "state": "settled"},
         "provider_attempts": [{**attempt, "capture": "coding"}]}
        for index, attempt in enumerate(progression["attempts"], 1)
    ])
    catalogs = summary["wire_tool_catalogs"]
    assert catalogs["states"] == {"observed": 3}
    assert [(row["step"], row["exchange"], row["wire_count"]) for row in catalogs["exchanges"]] == [
        (0, 1, 2), (1, 1, 2), (2, 1, 0),
    ]
    portable = config.parent / "shareable-catalog.jsonl"
    cli(["trace", "export", str(capture), "--output", str(portable)])
    assert "wire_tool_catalog" not in portable.read_text()
    for value in ("mcp_internal__inventory", "A private extension", "private_serialized_parameter",
                  "injected_gateway_function", "Summarize without tools"):
        assert all(value not in text for text in (capture.read_text(), json.dumps(audit), portable.read_text()))


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("trace_enabled", [True, False], ids=["manifest", "metadata"])
async def test_real_fallback_explains_native_exchange_budget_pruning(routes, monkeypatch, trace_enabled):
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Message
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing import context_manifest

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.recorded_provider import provider_outcomes_in, record_provider_outcomes
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.sessions.trace import TraceRecorder

    if "observe_preparation" not in inspect.signature(MemoryManager.prepare_context).parameters:
        pytest.skip("requires llmcore preparation provenance")
    if not trace_enabled and not hasattr(context_manifest.AttemptContextPolicy, "capture_preparation"):
        pytest.skip("requires llmcore lightweight context packing")
    if not trace_enabled:
        def fingerprints(*args):
            pytest.fail("Default recorded diagnostics enabled the full context manifest")

        monkeypatch.setattr(context_manifest, "_Fingerprints", fingerprints)
    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )

    async def context_window(self, provider, model):
        return 8192 if model == "deepseek-fixture" else 1200

    original = DeepSeekProvider.chat_completion

    async def one_sdk_attempt(self, **kwargs):
        return await original(self, **{**kwargs, "disable_sdk_retries": True})

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    monkeypatch.setattr(DeepSeekProvider, "chat_completion", one_sdk_attempt)
    native = Message(role="assistant", content="", tool_calls=[{
        "id": "private-fixture-tool-id", "type": "function",
        "function": {"name": "read_file_lines", "arguments": "{}"},
    }])
    feedback = Message(role="tool", content="token " * 1400, tool_call_id="private-fixture-tool-id")
    backend = await _create_llmcore(config, None, None)
    trace_file = config.parent / "provenance.jsonl"
    journal = SessionJournal(config.parent / "preparation-journal")
    writer = JournalWriter(journal, str(config.parent), "prep-fixture", "coding")
    await writer.record("open", "turn.opened", {})
    sequence = await writer.record("start", "attempt.started", {"step": 0})
    recorder = TraceRecorder(trace_file, provider_attempts=True, trace_context=True) if trace_enabled else None
    try:
        dispatcher = ToolDispatcher(backend, "prep-fixture", recorder=recorder, continuation_instruction="")
        async with record_provider_outcomes(writer, 0, sequence):
            reply = await dispatcher._chat_once(message="pressure-first", system_message=None, tools=None,
                                                save_session=False, extra_messages=[native, feedback])
        assert reply.startswith("Checked.")
    finally:
        if recorder is not None:
            recorder.close(0)
        await backend.close()
    assert [[message["role"] for message in body["messages"]] for _, body in sends] == [
        ["assistant", "tool", "user"], ["user"],
    ]
    before = {"source_counts": {"query": 1, "tool_exchange": 2}, "changes": []}
    after = {"source_counts": {"query": 1}, "changes": [["history_budget", "tool_exchange", 2]]}
    if trace_enabled:
        check_packing_trace(trace_file, before, after)
        trace_file.unlink()
    assert not trace_file.exists()
    with journal.transaction() as db:
        checkpoint = provider_outcomes_in(db, writer.id, attempt_sequence=sequence, step=0)
    first, second = (route["context_packing"] for route in checkpoint["routes"])
    assert first["preparation"] == before and second["preparation"] == after
    assert first["truncation_observed"] is False and second["truncation_observed"] is True
    assert first["estimated_budget"]["max_tokens_for_model"] == 8192
    assert second["estimated_budget"]["max_tokens_for_model"] == 1200
    assert "private-fixture-tool-id" not in json.dumps(checkpoint)
    assert "positions" not in json.dumps((first, second))


def check_packing_trace(trace_file, before, after):
    report = cli(["trace", "diff", str(trace_file), "1", "2"])
    assert report["preparation"] == {"before": before, "after": after}
    assert report["truncation_observed"] == {"before": False, "after": True}
    removed = [row for row in report["messages"]["changes"] if row["changes"] == ["removed"]]
    assert [item["source_before"] for item in removed] == ["tool_exchange", "tool_exchange"]
    assert removed[1]["paired_before"] == removed[0]["before"]
    from typer.testing import CliRunner

    from wairu.cli.main import app

    tree = CliRunner().invoke(app, ["trace", "diff", str(trace_file), "1", "2", "--tree"])
    assert tree.exit_code == 0 and "Omitted by history budget · 2 messages" in tree.stdout
    exported = trace_file.with_name("portable.jsonl")
    cli(["trace", "export", str(trace_file), "--output", str(exported)])
    assert "private-fixture-tool-id" not in trace_file.read_text()
    assert "history_budget" not in exported.read_text() and "tool_exchange" not in exported.read_text()


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("mode", ["larger_route", "all_denied", "prior_sdk_send"])
async def test_required_feedback_preflight_respects_pool_and_distinguishes_prior_send(routes, monkeypatch, mode):
    from contextlib import asynccontextmanager

    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Message
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing import pools

    from wairu.cli.commands.print_cmd import _create_llmcore

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    from llmcore.exceptions import RequiredFeedbackOverflow

    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )
    windows = {
        "deepseek-fixture": 8192 if mode == "prior_sdk_send" else 900,
        "kimi-fixture": 3200 if mode == "larger_route" else 900,
    }

    async def context_window(self, adapter, model):
        return windows[model]

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    monkeypatch.setattr(pools, "context_window", lambda target, **kwargs: None)
    raw_call = {"id": "same-id", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"}}
    history = [
        Message(role="assistant", content="", tool_calls=[raw_call]),
        Message(role="tool", content="old " * 3600, tool_call_id="same-id"),
        Message(role="assistant", content="", tool_calls=[raw_call]),
        Message(role="tool", content="current " * 800, tool_call_id="same-id"),
    ]
    slots = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            slots.append(model)
            yield

    events = []
    backend = await _create_llmcore(config, None, None)
    try:
        options = {
            "extra_messages": history, "save_session": False, "required_tool_result_ids": (history[-1].id,),
            "attempt_observer": events.append, "request_schedule": Schedule(),
        }
        if mode == "larger_route":
            reply, usage = await backend.chat_with_usage("validate", **options)
            assert reply.startswith("Checked.") and usage.configured_instance == "kimi"
            assert slots == ["kimi-fixture"]
            [(_, payload)] = sends
            assert [message["role"] for message in payload["messages"]] == ["assistant", "tool", "user"]
            assert payload["messages"][1]["content"] == history[-1].content
        else:
            with pytest.raises(RequiredFeedbackOverflow) as caught:
                await backend.chat_with_usage("pressure-first", **options)
            assert caught.value.request_not_sent is (mode == "all_denied")
            assert len(sends) == (1 if mode == "prior_sdk_send" else 0)
            assert slots == (["deepseek-fixture"] if mode == "prior_sdk_send" else [])
    finally:
        await backend.close()
    denied = {event.ordinal for event in events if event.required_input_tokens is not None}
    assert denied == {"larger_route": {1}, "all_denied": {1, 2}, "prior_sdk_send": {2}}[mode]
    for ordinal in denied:
        route = [event for event in events if event.ordinal == ordinal]
        assert [event.phase for event in route] == ["resolved", "finished"]
        assert route[-1].available_input_tokens < route[-1].required_input_tokens


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("fallback_fits", [True, False])
async def test_request_guidance_is_required_across_native_sdk_routes(routes, monkeypatch, fallback_fits):
    from llmcore.api import LLMCore
    from llmcore.exceptions import RequiredContextOverflow
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing import pools

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.trace import TraceRecorder, inspect_trace

    if "request_guidance" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )

    async def window(self, adapter, model):
        return 4096 if model == "kimi-fixture" and fallback_fits else 768

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", window)
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    monkeypatch.setattr(pools, "context_window", lambda *args, **kwargs: None)
    backend = await _create_llmcore(config, None, None)
    capture = config.parent / "guidance.jsonl"
    sink = TraceRecorder(capture, provider_attempts=True)
    guidance = "Private project rule. " + "boundary " * 740
    try:
        with sink.attempt(0, 0, 0):
            options = {
                "request_guidance": guidance, "session_id": "scope",
                **sink.provider_options(backend.chat_with_usage),
            }
            if fallback_fits:
                text, usage = await backend.chat_with_usage("Verify.", **options)
                assert text.startswith("Checked.") and usage.configured_instance == "kimi"
                [(_, body)] = sends
                assert body["messages"][-1] == {"role": "user", "content": guidance + "\n\nVerify."}
                stored = await backend.get_session("scope")
                assert stored.messages[-2].content == "Verify."
            else:
                with pytest.raises(RequiredContextOverflow) as error:
                    await backend.chat_with_usage("Verify.", **options)
                assert error.value.source == "request_guidance" and error.value.request_not_sent
                assert not sends
    finally:
        sink.close(0 if fallback_fits else 1)
        await backend.close()
    rejected = [item for item in inspect_trace(capture)["provider_attempts"] if item["outcome"] == "failed"]
    assert len(rejected) == (1 if fallback_fits else 2)
    assert all(item["required_context_source"] == "request_guidance" for item in rejected)
    assert "Private project rule" not in capture.read_text()


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("mode", ["larger_route", "all_denied", "prior_sdk_send", "both_fit"])
async def test_history_handoff_preserves_bound_history_across_sdk_routes(routes, monkeypatch, mode):
    from contextlib import asynccontextmanager

    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import ChatSession, Message
    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing import pools

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.trace import TraceRecorder, format_trace, inspect_trace
    from wairu.sessions.trace_export import export_shareable_trace

    if "history_handoff" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore history handoffs")
    from llmcore.context import HistoryHandoff, history_handoff_digest
    from llmcore.exceptions import RequiredContextOverflow

    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )
    succeeds = mode in {"larger_route", "both_fit"}
    windows = {
        "deepseek-fixture": 4096 if mode in {"prior_sdk_send", "both_fit"} else 900,
        "kimi-fixture": 3200 if succeeds else 900,
    }

    async def context_window(self, adapter, model):
        return windows[model]

    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", context_window)
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    monkeypatch.setattr(pools, "context_window", lambda target, **kwargs: None)
    wire = {"id": "repeated", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"}}
    older = [
        Message(role="user", content="private earlier request"),
        Message(role="assistant", content="", tool_calls=[wire]),
        Message(role="tool", content="private original result " * 700, tool_call_id="repeated"),
    ]
    stored = ChatSession(id="handoff-fixture", messages=[
        Message(role="system", content="system authority"), *older,
        Message(role="assistant", content="retained suffix"),
    ])
    active_result = Message(role="tool", content="required active result", tool_call_id="repeated")
    extras = [Message(role="assistant", content="", tool_calls=[wire]), active_result] if succeeds else None
    note = "private handoff text " + "verified " * 600
    handoff = HistoryHandoff(tuple(m.id for m in older), history_handoff_digest(older), note)
    slots = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            slots.append(model)
            yield

    backend = await _create_llmcore(config, None, None)
    path = config.parent / "history-attempts.jsonl"
    recorder = TraceRecorder(path, provider_attempts=True, trace_context=True)
    try:
        await backend._session_manager.save_session(stored)
        baseline = await backend.get_session(stored.id)
        with recorder.attempt(0, 0, 0):
            options = {
                "session_id": stored.id, "history_handoff": handoff, "request_schedule": Schedule(),
                "extra_messages": extras, "required_tool_result_ids": (active_result.id,) if succeeds else (),
                **recorder.provider_options(backend.chat_with_usage),
            }
            if succeeds:
                query = "pressure-first" if mode == "both_fit" else "continue"
                reply, usage = await backend.chat_with_usage(query, **options)
                assert reply.startswith("Checked.") and usage.configured_instance == "kimi"
            else:
                with pytest.raises(RequiredContextOverflow) as caught:
                    await backend.chat_with_usage("pressure-first", **options)
                assert caught.value.source == "history_handoff"
                assert caught.value.request_not_sent is (mode == "all_denied")
        saved = await backend.get_session(stored.id)
        assert saved.messages[:len(baseline.messages)] == baseline.messages
        assert all(message.content != note for message in saved.messages)
        if not succeeds:
            assert saved == baseline
    finally:
        recorder.close(0 if succeeds else 1)
        await backend.close()

    expected_routes = {
        "larger_route": ["kimi-fixture"], "all_denied": [],
        "prior_sdk_send": ["deepseek-fixture"], "both_fit": ["deepseek-fixture", "kimi-fixture"],
    }[mode]
    assert [body["model"] for _, body in sends] == slots == expected_routes
    for _, payload in sends:
        messages = payload["messages"]
        assert [(m["role"], m["content"]) for m in messages[:3]] == [
            ("system", "system authority"), ("assistant", note), ("assistant", "retained suffix"),
        ]
        assert all("private original result" not in (m.get("content") or "") for m in messages)
        if succeeds:
            request, result = messages[-3:-1]
            assert request["tool_calls"][0]["id"] == result["tool_call_id"] == "repeated"

    report = inspect_trace(path)
    attempts = report["provider_attempts"]
    if not succeeds:
        refused = [item for item in attempts if item.get("required_context_source") == "history_handoff"]
        assert refused and all(item["phases"] == ["resolved", "finished"] for item in refused)
        assert "History handoff preflight" in format_trace(report)
    if sends:
        prepared = [item["context"]["preparation"] for item in attempts if "context" in item]
        assert len(prepared) == len(sends)
        assert all(details["source_counts"]["compacted_history"] == 1 for details in prepared)
        assert all(["history_handoff", "tool_exchange", 2] in details["changes"] for details in prepared)
        manifests = [row["context_manifest"] for line in path.read_text().splitlines()
                     if "context_manifest" in (row := json.loads(line))]
        assert len(manifests) == len(sends)
        assert all("preparation_v2" in manifest and "preparation" not in manifest for manifest in manifests)
    portable = config.parent / "history-portable.jsonl"
    export_shareable_trace(path, portable)
    for capture in (path.read_text(), portable.read_text()):
        assert all(value not in capture for value in (note, handoff.source_digest, *handoff.source_message_ids))


@pytest.mark.parametrize("kind", ["feedback", "handoff"])
async def test_required_feedback_refuses_a_guarded_route_before_reserving(routes, kind):
    from llmcore.api import LLMCore
    from llmcore.models import Message

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetGuard, BudgetLedger

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    from llmcore.exceptions import RequiredFeedbackOverflow

    config, sends = routes
    request = Message(role="assistant", content="", tool_calls=[{
        "id": "fixture-id", "type": "function", "function": {"name": "read_file", "arguments": "{}"},
    }])
    large = Message(role="tool", content="x " * 40_000, tool_call_id="fixture-id")
    ledger = BudgetLedger(default_journal(), str(config.parent))
    budget = ledger.create(1_000_000, 25)
    guard = BudgetGuard(ledger, budget, "preflight-fixture", 25)
    backend = await _create_llmcore(config, "deepseek", "deepseek-fixture")
    try:
        options = {"extra_messages": [request, large], "required_tool_result_ids": (large.id,)}
        error_type = RequiredFeedbackOverflow
        if kind == "handoff":
            if "history_handoff" not in inspect.signature(LLMCore.chat).parameters:
                pytest.skip("requires llmcore history handoffs")
            from llmcore.context import HistoryHandoff, history_handoff_digest
            from llmcore.exceptions import RequiredContextOverflow
            from llmcore.models import ChatSession

            old_message = Message(role="assistant", content="previous result")
            await backend._session_manager.save_session(ChatSession(id="guarded-handoff", messages=[old_message]))
            options = {"session_id": "guarded-handoff", "history_handoff": HistoryHandoff(
                (old_message.id,), history_handoff_digest([old_message]), "x " * 30_000,
            )}
            error_type = RequiredContextOverflow
        with pytest.raises(error_type) as caught:
            await backend.chat_with_usage(
                "verify", target="deepseek:deepseek-fixture", spend_guard=guard, save_session=False, **options,
            )
        assert caught.value.request_not_sent
    finally:
        await backend.close()
    assert not sends and guard.admissions == 0
    assert ledger.status(budget, attempts=True)["attempts"] == []


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_recorded_council_usage_labels_only_matching_provider_samples(routes, observations):
    config, sends = routes
    sends.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11,
                            "prompt_tokens_details": {"cached_tokens": 2},
                            "completion_tokens_details": {"reasoning_tokens": 1}}
    memo = cli([
        "--config", str(config), "council", "run", "--record",
        "--question", "Review an unmetered ballot", "--option", "A", "--option", "B",
        "--seat", "reader=kimi/kimi-fixture", "--seat", "critic=deepseek/deepseek-fixture",
    ])
    requests = len(sends)
    usage = cli(["council", "usage", memo["council_id"], "--attempts"])
    by_seat = {row["seat"]: row["usage"] for row in usage["observations"]}
    assert by_seat["critic"] == {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11,
                                 "token_source": "provider", "cached_tokens": 2, "reasoning_tokens": 1}
    assert "token_source" not in by_seat["reader"]
    assert usage["token_sources"]["provider"] == 1
    assert usage["cached_input_tokens"] == 2 and usage["cached_input_samples"] == 1
    assert usage["output_tokens"] >= 3 and usage["reasoning_tokens"] == 1 and usage["reasoning_samples"] == 1
    assert len(sends) == requests
    assert sum(path.endswith("/chat/completions") for path, _ in sends) == 2


@pytest.mark.parametrize("capture_context", [False, True])
def test_council_trace_links_guarded_dispatches_to_their_seats(routes, observations, capture_context):
    if capture_context:
        require_context_capture()
    config, sends = routes
    budget = create("0.0002")
    path = config.parent / "council-provider.jsonl"
    memo = cli([
        "--config", str(config), "council", "run",
        "--question", "A private council question", "--option", "A", "--option", "B",
        "--seat", "private-voter=kimi/kimi-fixture", "--seat", "other-voter=deepseek/deepseek-fixture",
        "--budget", budget, "--record", "--trace-file", str(path),
        *(["--trace-context"] if capture_context else []),
    ])
    assert memo["recommendation"] == "A" and len(sends) == 2
    report = cli(["trace", "show", str(path)])
    assert report["schema"] == "wairu.trace.v3" and report["council_id"]
    attempts = sorted(report["provider_attempts"], key=lambda item: item["seat"])
    assert len({item["provider_request"] for item in attempts}) == 2
    assert [(p["round"], p["seat"], p["provider"]) for p in attempts] == [(1, 1, "kimi"), (1, 2, "deepseek")]
    assert all(p["phases"] == ["resolved", "adapter_entered", "sdk_entered", "sdk_returned", "finished"]
               for p in attempts)
    ledger = cli(["budget", "show", budget, "--attempts"])
    assert {item["reservation_id"] for item in attempts} == {item["id"] for item in ledger["attempts"]}
    assert all(item["prompt_tokens"] == 8 and item["completion_tokens"] == 3 for item in attempts)
    from llmcore.routing import context_manifest

    inputs = [cli(["trace", "inputs", str(path), attempt["provider_attempt"]]) for attempt in attempts]
    if capture_context:
        assert all(item["context"]["messages"]["observed"] >= 1 for item in attempts)
        comparison = cli(["trace", "diff", str(path), *(item["provider_attempt"] for item in attempts)])
        assert comparison["messages"]["unchanged_matches"] >= 1
        supported = hasattr(context_manifest, "PreparedTextProbe")
        assert all(item["status"] == ("observed" if supported else "producer_match_unavailable") for item in inputs)
        assert all(item["basis"]["system_origin"] == "base_role" and not item["basis"]["passages"] for item in inputs)
        assert all((item["adapter_slots"] is not None) == supported for item in inputs)
    else:
        assert all("context" not in attempt for attempt in attempts)
        assert all(item["status"] == "admission_unavailable" and item["basis"] is None for item in inputs)
    assert all(secret not in path.read_text() for secret in (
        "private-voter", "other-voter", "private council question", "Reader verified", "offline-fixture",
    ))
    timeline = cli(["trace", "timeline", str(path)])
    [capture] = timeline["captures"]
    assert not capture["unavailable_links"] and not capture["unlinked_routes"]
    starts = sorted((row for row in timeline["events"] if row["kind"] == "seat.started"), key=lambda row: row["ordinal"])
    assert [[route["model"] for route in row["observed_in"][0]["routes"]] for row in starts] == [
        ["kimi-fixture"], ["deepseek-fixture"],
    ]


def reviewing_process(root, budget, entered, stream_http=None, capture=True):
    with pytest.MonkeyPatch.context() as patches:
        config, sends = routes.__wrapped__(root, patches, SimpleNamespace(param="budgeted"))

        async def respond(payload, default):
            if payload["model"] == "kimi-fixture":
                entered.set()
                await asyncio.Event().wait()
            return default

        if stream_http:
            sends.hold_ballot = (f"{stream_http}-fixture", entered, asyncio.Event())
            other = "kimi" if stream_http == "deepseek" else "deepseek"
            seats = [f"interrupted={stream_http}/{stream_http}-fixture", f"other={other}/{other}-fixture"]
        else:
            sends.scripted_reply = respond
            seats = ["interrupted=kimi/kimi-fixture", "other=deepseek/deepseek-fixture"]
        cli([
            "--config", str(config), "council", "run", "--question", "Interrupted private question",
            "--option", "A", "--option", "B",
            "--seat", seats[0], "--seat", seats[1],
            "--budget", budget, "--record",
            *(["--trace-file", str(root / "killed.jsonl")] if capture else []),
            *(["--guarded-stream"] if stream_http else []),
            *(["--trace-http-bodies", "10"] if stream_http and capture else []),
        ])


def test_killed_council_leaves_a_provider_attempt_linked_to_the_held_reservation(routes, observations):
    from wairu.sessions.trace import inspect_trace

    config, _ = routes
    budget = create("0.0002")
    context = multiprocessing.get_context("spawn")
    entered = context.Event()
    child = context.Process(target=reviewing_process, args=(config.parent, budget, entered))
    child.start()
    path = config.parent / "killed.jsonl"
    try:
        assert entered.wait(15) and child.is_alive()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            report = inspect_trace(path)
            candidates = [item for item in report.get("provider_attempts", [])
                          if item["provider"] == "kimi" and "sdk_entered" in item["phases"]]
            if candidates:
                break
            time.sleep(0.01)
        assert candidates
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
    result = cli(["trace", "show", str(path)])
    [item] = [attempt for attempt in result["provider_attempts"] if attempt["provider"] == "kimi"]
    assert not result["closed"] and not item["finished"]
    assert item["seat"] == 1 and item["outcome"] == "unconfirmed"
    ledger = cli(["budget", "show", budget, "--attempts"])
    [held] = [row for row in ledger["attempts"] if row["id"] == item["reservation_id"]]
    assert held["state"] in {"started", "unknown"} and ledger["held"] >= held["ceiling"]
    assert "Interrupted private question" not in path.read_text()
    output = config.parent / "interrupted-shareable.jsonl"
    cli(["trace", "export", str(path), "--output", str(output)])
    path.unlink()
    portable = cli(["trace", "show", str(output)])
    [seat] = [entry for entry in portable["attempts"] if entry["host"].get("ordinal") == 1]
    assert portable["kind"] == "council" and not portable["closed"]
    assert seat["host"] == {"kind": "seat", "ordinal": 1, "round": 1, "attempt": 1, "brief_revision": 1}
    assert seat["outcome"] == "unconfirmed" and seat["reservation_observed"]
    assert seat["directions"]["response"]["completeness"] == "missing"
    assert all(value not in output.read_text() for value in (
        "kimi", "deepseek", item["reservation_id"], result["council_id"], result["run"], budget,
    ))


def test_killed_council_retains_the_live_http_checkpoint_without_a_trace(routes, observations):
    from llmcore.api import LLMCore

    from wairu.sessions.council_watch import council_watch_snapshot
    from wairu.sessions.journal import default_journal
    from wairu.sessions.trace_timeline import inspect_timeline

    if not getattr(LLMCore, "supports_scheduled_guarded_streams", False):
        pytest.skip("requires llmcore guarded streams")
    config, _ = routes
    workspace = str(config.parent)
    journal = default_journal()
    budget = create("0.0002")
    context = multiprocessing.get_context("spawn")
    entered = context.Event()
    child = context.Process(target=reviewing_process, args=(config.parent, budget, entered, "deepseek", False))
    child.start()
    try:
        assert entered.wait(20) and child.is_alive()
        [stream] = journal.streams(workspace, "council")
        deadline = time.monotonic() + 8
        while True:
            report = inspect_timeline([], journal=journal, workspace=workspace, council_id=stream["id"])
            [start] = [row for row in report["events"] if row["kind"] == "seat.started" and row["ordinal"] == 1]
            route = start.get("provider_diagnostics", {}).get("routes", [{}])[-1]
            transfers = route.get("http_transfers", ())
            if transfers and transfers[-1].get("response_bytes", 0) > 0:
                break
            assert time.monotonic() < deadline and child.is_alive()
            time.sleep(0.025)
        live = council_watch_snapshot(journal, workspace, stream["id"])
        seat = live["seats"][0]
        assert live["state"] == "running" and live["coordinator_active"]
        assert seat["state"] == "in_progress" and seat["start_sequence"] == start["sequence"]
        assert seat["exchange"] == 1 and seat["status_code"] == 200
        assert seat["provider_outcome"] == "unconfirmed"
        assert seat["http_transfer"]["response_bytes"] > 0 and seat["http_transfer"]["response_fragments"] > 0
        timing = seat["dispatch_timing"]
        assert timing == route["dispatch_timing"] and 0 <= timing["resolved_ns"] <= timing["adapter_entered_ns"]
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)

    result = cli(["council", "timeline", stream["id"]])
    [retained] = [row for row in result["events"] if row["sequence"] == start["sequence"]]
    assert retained == start and "return_sequence" not in retained and result["captures"] == []
    [route] = retained["provider_diagnostics"]["routes"]
    assert route["outcome"] == "unconfirmed"
    assert route["http"]["exchanges"] == [{"exchange": 1, "status_code": 200, "outcome": "unconfirmed"}]
    assert "Interrupted private question" not in json.dumps(result) and not list(config.parent.glob("*.jsonl"))
    lost = cli(["council", "watch", stream["id"], "--once", "--json"])
    assert lost["state"] == "idle" and not lost["coordinator_active"]
    retained_seat = {key: value for key, value in seat.items() if key != "route_slot"}
    assert lost["seats"][0] == {**retained_seat, "state": "unconfirmed"}
    assert "Interrupted private question" not in json.dumps(lost) and "interrupted" not in json.dumps(lost)
    assert cli(["budget", "show", budget])["held"] > 0


@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
def test_killed_stream_keeps_observed_http_prefix_and_no_terminal_claim(routes, observations, provider):
    import os
    import sys
    from importlib.util import find_spec

    from llmcore.providers.kimi_provider import KimiProvider
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace

    if "http_body_observer" not in inspect.signature(AttemptContextPolicy).parameters:
        pytest.skip("requires llmcore transport observation")
    if provider == "kimi" and not hasattr(KimiProvider, "supports_chat_http_observation"):
        pytest.skip("requires llmcore Kimi HTTP observation")
    config, _ = routes
    budget = create("0.0002")
    context = multiprocessing.get_context("spawn")
    entered = context.Event()
    child = context.Process(target=reviewing_process, args=(config.parent, budget, entered, provider))
    path = config.parent / "killed.jsonl"

    def watch(council):
        result = CliRunner().invoke(app, ["council", "watch", council, "--recorded-captures", "--once", "--json"])
        assert result.exit_code == 0, (result.output, result.exception)
        assert all(secret not in result.stdout for secret in ("Interrupted private question", "offline-fixture"))
        return [json.loads(line) for line in result.stdout.splitlines()]

    child.start()
    try:
        assert entered.wait(15) and child.is_alive()
        deadline = time.monotonic() + 5
        while True:
            attempt = next((row for row in inspect_trace(path)["provider_attempts"]
                            if row["seat"] == 1 and row["http"]["exchanges"]
                            and row["http"]["exchanges"][0]["samples"]), None)
            if attempt is not None and cli([
                "trace", "body", str(path), attempt["provider_attempt"], "1", "--direction", "request",
            ])["state"] == "complete":
                break
            assert time.monotonic() < deadline and child.is_alive()
            time.sleep(0.01)
        [snapshot, *frames] = watch(inspect_trace(path)["council_id"])
        seat = snapshot["seats"][0]
        assert seat["state"] == "in_progress"
        [live] = [frame for frame in frames if frame["type"] == "watch.trace_state"]
        assert live["state"] == "following" and live["path"] == str(path)
        wire = [frame for frame in frames if frame.get("trace", {}).get("provider_attempt") == attempt["provider_attempt"]
                and frame["trace"]["type"] == "provider.transport"]
        assert {frame["trace"]["http_phase"] for frame in wire} == {"request", "headers", "progress"}
        assert all(frame["link"] == "verified" and frame["attempt_at"] == seat["start_sequence"]
                   and frame["seat"] == 1 and frame["round"] == 1 for frame in wire)
        [selector] = [frame["trace"]["request_text_candidate"] for frame in wire
                      if "request_text_candidate" in frame["trace"]]
        assert selector["attempt"] == attempt["provider_attempt"] and selector["exchange"] == 1
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
    [row] = cli(["trace", "http", str(path), attempt["provider_attempt"]])["exchanges"]
    assert row["request"]["state"] == "buffered" and row["response"]["status_code"] == 200
    assert row["response"]["state"] == "unconfirmed" and row["response"]["byte_count"] > 0
    assert "fingerprint" not in row["response"] and not inspect_trace(path)["closed"]
    [snapshot, *frames] = watch(inspect_trace(path)["council_id"])
    assert snapshot["seats"][0]["state"] == "unconfirmed"
    [lost] = [frame for frame in frames if frame["type"] == "watch.trace_state"]
    assert lost["state"] == "interrupted" and lost["through_trace_seq"] >= live["through_trace_seq"]
    ledger = cli(["budget", "show", budget, "--attempts"])
    assert ledger["held"] > 0
    if hasattr(KimiProvider, "supports_chat_http_observation"):
        [hold] = [row for row in ledger["attempts"] if row["id"] == attempt["reservation_id"]]
        assert hold["state"] in {"started", "unknown"}
        assert hold["quote"]["provider"] == provider
    assert "Interrupted private question" not in path.read_text()
    body_command = ["trace", "body", str(path), attempt["provider_attempt"], "1"]
    assert cli([*body_command, "--direction", "request"])["state"] == "complete"
    assert cli([*body_command, "--direction", "response"])["state"] == "unsealed"

    # A captured response prefix can survive loss of the outgoing file record.
    reduced = config.parent / "lost-request.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    reduced.write_text("".join(json.dumps(event) + "\n" for event in records if not (
        event.get("http_phase") == "request" and event.get("provider_attempt") == attempt["provider_attempt"]
    )))
    reduced_report = cli(["trace", "http", str(reduced), attempt["provider_attempt"]])
    assert reduced_report["missing_observations"] == 1
    assert reduced_report["exchanges"][0]["request"]["state"] == "unavailable"
    assert reduced_report["exchanges"][0]["response"] == row["response"]
    portable = config.parent / "interrupted-http-shareable.jsonl"
    cli(["trace", "export", str(reduced), "--output", str(portable)])
    share = cli(["trace", "show", str(portable)])
    [held_seat] = [item for item in share["attempts"] if item["host"].get("ordinal") == 1]
    surviving = [event for event in share["events"] if event["kind"] == "provider.transport"
                 and event.get("provider_attempt") == held_seat["number"]]
    assert [event["http_phase"] for event in surviving] == ["headers", "progress"]
    assert share["capture"]["missing_file_events"] == 1
    assert "http_bodies" not in share and "expires_at" not in portable.read_text()
    if "reservation_id" in attempt:
        assert held_seat["reservation_observed"] and attempt["reservation_id"] not in portable.read_text()

    if find_spec("avui") is not None:
        from tests.unit.test_avui_app import run_terminal_case

        program = """import asyncio
from wairu.tui.avui_app import WairuAvui

class Session:
    def get_transcript(self):
        return []

    def attach_ui(self, ui):
        self.ui = ui

asyncio.run(WairuAvui(Session()).run())
"""
        run_terminal_case(
            [sys.executable, "-c", program], {**os.environ, "TERM": "xterm-256color"},
            [(b"Enter sends", f'/trace http "{path}" {attempt["provider_attempt"]}'.encode()),
             (b"Response \xc2\xb7 unconfirmed", f'/trace body "{path}" {attempt["provider_attempt"]} 1 response'.encode()),
             (b"exchange 1 \xc2\xb7 unsealed", b"/quit")], cwd=config.parent, dimensions=(26, 92),
        )


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_wire_response_links_local_rejection_to_the_original_attempt(routes):
    config, sends = routes
    root = config.parent
    trace = root / "rejected.jsonl"
    (root / "example.py").write_text("value = 1\n")
    with config.open("a") as stream:
        stream.write('\n[wairu.plugins.files]\nallowed_dirs=["."]\n')

    async def reply(payload, default):
        query = payload["messages"][-1]["content"]
        if "Your last native tool proposal was rejected" in query:
            return {"role": "assistant", "content": "The edit is still pending."}
        if "Set the value in the test file." not in query:
            return default
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "private-proposal", "type": "function", "function": {
                "name": "patch_file", "arguments": json.dumps({
                    "path": "example.py", "old_string": "value = 1", "new_string": "value = 42",
                }),
            }},
            {"id": "private-rejected-call", "type": "function",
             "function": {"name": "private-unadvertised-tool", "arguments": "{}"}},
        ]}

    sends.scripted_reply = reply
    result = cli(["--config", str(config), "--provider", "deepseek", "--model", "deepseek-fixture",
                  "-p", "Set the value in the test file.", "--output-format", "json", "--record-turn",
                  "--allowed-tools", "patch_file", "--trace-file", str(trace), "--trace-http-bodies", "5"])
    assert result["response"] == "The edit is still pending." and (root / "example.py").read_text() == "value = 1\n"
    attempts = [cli(["trace", "wire-response", str(trace), f"{n}.1", "--host"]) for n in (1, 2)]
    assert all(row["host"]["state"] == "linked" for row in attempts)
    first, repair = attempts
    assert first["http_status"] == 200 and first["choices"][0]["finish_reason"] == "tool_calls"
    assert [row["arguments"] for row in first["choices"][0]["tool_calls"]] == ["object", "object"]
    rejection = first["host"]["tool_execution"]
    assert rejection["state"] == "rejected" and rejection["repair"]
    assert rejection["issue"] == {"code": "unadvertised_tool", "call": 2}
    assert first["host"]["outcome_sequence"] < repair["host"]["start_sequence"]
    assert "tool_execution" not in repair["host"]
    assert "private-" not in json.dumps(attempts) and "example.py" not in json.dumps(attempts)


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_retained_http_bodies_expire_without_changing_an_approved_effect(routes, monkeypatch):
    import shutil

    from llmcore.routing.context_manifest import AttemptContextPolicy
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions import trace_bodies
    from wairu.sessions.journal import default_journal
    from wairu.sessions.trace import inspect_trace_command
    from wairu.sessions.trace_prompts import inspect_retained_prompt

    if "http_body_observer" not in inspect.signature(AttemptContextPolicy).parameters:
        pytest.skip("requires llmcore HTTP body observation")
    config, sends = routes
    root = config.parent
    trace = root / "private trace.jsonl"
    sends.record_raw_requests = True
    target = root / "example.py"
    target.write_text("value = 1\n")
    with config.open("a") as stream:
        stream.write('\n[wairu.plugins.files]\nallowed_dirs=["."]\n')
    secret = "Optional raw trace résumé sentinel."

    async def reply(payload, default):
        if any(message["role"] == "tool" for message in payload["messages"]):
            return {"role": "assistant", "content": "Verified the approved edit."}
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": "edit-1", "type": "function", "function": {"name": "patch_file", "arguments": json.dumps({
                "path": "example.py", "old_string": "value = 1", "new_string": "value = 42",
            })},
        }]}

    sends.scripted_reply = reply
    launch = ["--config", str(config), "--provider", "deepseek", "--model", "deepseek-fixture",
              "-p", secret, "--output-format", "json", "--record-turn",
              "--allowed-tools", "patch_file", "--trace-file", str(trace), "--trace-http-bodies", "5"]
    result = cli(launch)
    assert result["response"] == "Verified the approved edit." and target.read_text() == "value = 42\n"
    summary = cli(["trace", "show", str(trace)])
    expires = summary["http_bodies"]["expires_at"]
    turn = summary["turn_id"]
    run = summary["run"]
    prompt = inspect_retained_prompt(trace, "1", 1, expected_run=run)
    assert prompt["state"] == "readable"
    assert any(row["role"] == "user" and row["text"] == secret for row in prompt["messages"])
    wire = cli(["trace", "wire-diff", str(trace), "1.1", "2.1"])
    assert wire["state"] == "compared" and wire["tool_pairs"]["added_pairs"] == 1
    assert (wire["bytes"]["before"], wire["bytes"]["after"]) == tuple(map(len, sends.raw_requests))
    assert secret not in json.dumps(wire) and "example.py" not in json.dumps(wire)
    inventory = cli(["trace", "wire-tools", str(trace), "2.1"])
    body = json.loads(sends.raw_requests[1])
    assert [row["name"] for row in inventory["catalog"]["entries"]] == [
        declaration["function"]["name"] for declaration in body["tools"]
    ]
    [pair] = inventory["history"]["entries"]
    assert pair["call_id"] == "edit-1" and pair["state"] == "paired"
    assert pair["calls"][0]["name"] == "patch_file" and pair["calls"][0]["message"] < pair["results"][0]["message"]
    assert secret not in json.dumps(inventory) and "example.py" not in json.dumps(inventory)
    wire_return = cli(["trace", "wire-response", str(trace), "1.1"])
    assert wire_return["format"] == "chat_completions_json" and wire_return["usage_frames"] == 1
    assert wire_return["http_status"] == 200
    [choice] = wire_return["choices"]
    [proposal] = choice["tool_calls"]
    assert choice["content_bytes"] == 0 and proposal["name"] == "patch_file"
    assert proposal["arguments"] == "object" and proposal["id_present"]
    assert all(private not in json.dumps(wire_return) for private in (secret, "example.py", "edit-1"))
    linked = cli(["trace", "wire-response", str(trace), "1.1", "--host"])
    host = linked.pop("host")
    assert linked == wire_return and host["scope"] == "model_attempt" and host["outcome"] == "reply recorded"
    [call] = host["tool_execution"]["calls"]
    assert call["tool"] == "patch_file" and call["state"] == "succeeded"
    assert call["receipts"]["effect_start"] < call["receipts"]["result"]
    text = inspect_trace_command(f'wire-response "{trace}" 1.1 --host')
    assert f"Host attempt #{host['start_sequence']}" in text and "Call 1 patch_file · succeeded" in text
    assert all(private not in text + json.dumps(host) for private in (secret, "example.py", "edit-1"))
    retention = cli(["trace", "retention", str(trace)])
    assert retention["capture_closed"] and retention["writer_active"] is False
    assert retention["counts"] == {"complete": 4}
    assert retention["mismatched_transport_directions"] == 0
    assert all(row["transport_matches"] for row in retention["directions"])
    assert secret not in json.dumps(retention) and "example.py" not in json.dumps(retention)
    tree = CliRunner().invoke(app, ["trace", "retention", str(trace), "2", "--tree"])
    assert tree.exit_code == 0 and "Attempt 2.1 request · complete" in tree.stdout
    assert inspect_trace_command(f'retention "{trace}"') == trace_bodies.format_http_retention(retention)
    rows = list(default_journal().replay(str(root), "coding", turn))
    assert any(row["kind"] == "tool.result" and row["body"]["result"]["tool_name"] == "patch_file" for row in rows)

    body = ["trace", "body", str(trace), "1", "1", "--direction"]
    outgoing = root / "request.bin"
    incoming = root / "response.bin"
    request = cli([*body, "request", "--output", str(outgoing)])
    response = cli([*body, "response", "--output", str(incoming)])
    assert request["state"] == response["state"] == "complete"
    parts = [outgoing.read_bytes()]
    assert request["retained"] == len(sends.raw_requests[0])
    for offset in range(request["written"], request["retained"], 16384):
        page = root / f"request-{offset}.bin"
        cli([*body, "request", "--offset", str(offset), "--output", str(page)])
        parts.append(page.read_bytes())
    assert b"".join(parts) == sends.raw_requests[0]
    assert json.loads(incoming.read_bytes())["choices"][0]["message"]["tool_calls"][0]["id"] == "edit-1"
    assert outgoing.stat().st_mode & 0o777 == incoming.stat().st_mode & 0o777 == 0o600
    assert secret not in trace.read_text() and "offline-fixture" not in outgoing.read_text()
    ranged = root / "part.bin"
    cli([*body, "request", "--offset", "3", "--limit", "6", "--output", str(ranged)])
    assert ranged.read_bytes() == outgoing.read_bytes()[3:9]
    assert CliRunner().invoke(app, [*body, "request", "--output", str(ranged)]).exit_code == 2
    assert ranged.read_bytes() == outgoing.read_bytes()[3:9]
    copy = root / "copied trace.jsonl"
    shutil.copy(trace, copy)
    assert cli(["trace", "body", str(copy), "1", "1", "--direction", "request"])["state"] == "different_trace"
    assert inspect_retained_prompt(copy, "1", 1, expected_run=run)["state"] == "different_trace"
    assert cli(["trace", "wire-tools", str(copy), "2.1"])["state"] == "different_trace"
    assert cli(["trace", "wire-response", str(copy), "1.1"])["state"] == "different_trace"
    assert cli(["trace", "wire-response", str(copy), "1.1", "--host"])["host"] == {"state": "unavailable"}
    assert cli(["trace", "retention", str(copy)])["state"] == "different_trace"
    sibling = root / "other-workspace"
    sibling.mkdir()
    with monkeypatch.context() as current:
        current.chdir(sibling)
        assert cli([*body, "request"])["state"] == "capture_unavailable"
        assert inspect_retained_prompt(trace, "1", 1, expected_run=run)["state"] == "capture_unavailable"
        assert cli(["trace", "wire-response", str(trace), "1.1"])["state"] == "capture_unavailable"
        assert cli(["trace", "retention", str(trace)])["state"] == "capture_unavailable"
    portable = root / "portable.jsonl"
    cli(["trace", "export", str(trace), "--output", str(portable)])
    assert all(literal not in portable.read_text() for literal in (secret, "http_bodies", "expires_at", "example.py"))

    monkeypatch.setattr(trace_bodies, "time", SimpleNamespace(time=lambda: expires + 1))
    assert cli([*body, "request"])["state"] == "expired"
    assert inspect_retained_prompt(trace, "1", 1, expected_run=run)["state"] == "expired"
    assert cli(["trace", "wire-tools", str(trace), "2.1"])["state"] == "expired"
    assert cli(["trace", "wire-response", str(trace), "1.1"])["state"] == "expired"
    expired = cli(["trace", "retention", str(trace)])
    assert expired["state"] == "expired" and "directions" not in expired
    assert cli(["trace", "prune-bodies"]) == {"remaining_runs": 0, "removed_runs": 1}
    assert cli(["trace", "http", str(trace), "1"])["status"] == "observed"
    assert list(default_journal().replay(str(root), "coding", turn)) == rows
    calls = sum(path.endswith("/chat/completions") for path, _ in sends)
    recovered = cli(["--config", str(config), "--resume-turn", turn, "--output-format", "json"])
    assert recovered["response"] == result["response"]
    assert sum(path.endswith("/chat/completions") for path, _ in sends) == calls
