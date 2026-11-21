"""Run the shipped trace entry points with actual offline SDK transports."""

import asyncio
import inspect
import multiprocessing
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_shared_spending import cli, create
from tests.integration.test_shared_spending import routes as _routes

routes = _routes


@pytest.fixture
def observations():
    from llmcore.api import LLMCore

    if "attempt_observer" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires the optional llmcore attempt observer")


def require_context_capture():
    from llmcore.api import LLMCore

    if "attempt_context" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires the optional llmcore context capture policy")


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("capture_context", [False, True])
def test_headless_trace_preserves_failed_and_serving_routes(routes, observations, monkeypatch, capture_context):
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
    trace_on = cli([*args, "--trace-file", str(path), *(["--trace-context"] if capture_context else [])])
    observed_payloads = sends[:]
    sends.clear()
    trace_off = cli(args)
    assert trace_on["response"] == trace_off["response"]
    assert sends == observed_payloads
    assert [body["model"] for _, body in sends] == ["deepseek-fixture", "kimi-fixture"]
    report = cli(["trace", "show", str(path)])
    assert report["schema"] == "wairu.trace.v3" and report["closed"]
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
    from typer.testing import CliRunner

    from wairu.cli.main import app

    tree = CliRunner().invoke(app, ["trace", "show", str(path), "--tree"])
    assert tree.exit_code == 0 and "HTTP 429" in tree.stdout
    assert "context_manifest" not in failed
    if capture_context:
        assert report["context_comparison"] and "Attempt 2" in tree.stdout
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
    capture = path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    assert all(secret not in capture for secret in (
        "pressure-first", "Checked.", str(config), "offline-fixture",
        "fixture-read", "private earlier result", "earlier-private-source.txt",
    ))
    if capture_context:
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
        assert all(secret not in output.read_text() for secret in (
            "pressure-first", "fixture-read", "earlier-private-source.txt", str(config),
            "deepseek", "kimi", "deepseek-fixture", "kimi-fixture-revision", "review",
            returned["provider_attempt"], failed["provider_attempt"], failed["provider_request"],
            "context_manifest", "estimated_budget", "fingerprint",
        ))


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
async def test_real_fallback_explains_native_exchange_budget_pruning(routes, monkeypatch):
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Message
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.sessions.trace import TraceRecorder

    if "observe_preparation" not in inspect.signature(MemoryManager.prepare_context).parameters:
        pytest.skip("requires llmcore preparation provenance")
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
    feedback = Message(role="tool", content="x " * 800, tool_call_id="private-fixture-tool-id")
    backend = await _create_llmcore(config, None, None)
    trace_file = config.parent / "provenance.jsonl"
    recorder = TraceRecorder(trace_file, provider_attempts=True, trace_context=True)
    try:
        dispatcher = ToolDispatcher(backend, "prep-fixture", recorder=recorder, continuation_instruction="")
        reply = await dispatcher._chat_once(message="pressure-first", system_message=None, tools=None,
                                            save_session=False, extra_messages=[native, feedback])
        assert reply.startswith("Checked.")
    finally:
        recorder.close(0)
        await backend.close()
    assert [[message["role"] for message in body["messages"]] for _, body in sends] == [
        ["assistant", "tool", "user"], ["user"],
    ]
    report = cli(["trace", "diff", str(trace_file), "1", "2"])
    before, after = (report["preparation"][side] for side in ("before", "after"))
    assert before == {"source_counts": {"query": 1, "tool_exchange": 2}, "changes": []}
    assert after == {"source_counts": {"query": 1}, "changes": [["history_budget", "tool_exchange", 2]]}
    assert report["truncation_observed"] == {"before": False, "after": True}
    removed = [row for row in report["messages"]["changes"] if row["changes"] == ["removed"]]
    assert [item["source_before"] for item in removed] == ["tool_exchange", "tool_exchange"]
    assert removed[1]["paired_before"] == removed[0]["before"]
    from typer.testing import CliRunner

    from wairu.cli.main import app

    tree = CliRunner().invoke(app, ["trace", "diff", str(trace_file), "1", "2", "--tree"])
    assert tree.exit_code == 0 and "Omitted by history budget · 2 messages" in tree.stdout
    exported = config.parent / "portable.jsonl"
    cli(["trace", "export", str(trace_file), "--output", str(exported)])
    assert "private-fixture-tool-id" not in trace_file.read_text()
    assert "history_budget" not in exported.read_text() and "tool_exchange" not in exported.read_text()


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
    if capture_context:
        assert all(item["context"]["messages"]["observed"] >= 1 for item in attempts)
        comparison = cli(["trace", "diff", str(path), *(item["provider_attempt"] for item in attempts)])
        assert comparison["messages"]["unchanged_matches"] >= 1
    else:
        assert all("context" not in attempt for attempt in attempts)
    assert all(secret not in path.read_text() for secret in (
        "private-voter", "other-voter", "private council question", "Reader verified", "offline-fixture",
    ))


def reviewing_process(root, budget, entered):
    with pytest.MonkeyPatch.context() as patches:
        config, sends = routes.__wrapped__(root, patches, SimpleNamespace(param="budgeted"))

        async def respond(payload, default):
            if payload["model"] == "kimi-fixture":
                entered.set()
                await asyncio.Event().wait()
            return default

        sends.scripted_reply = respond
        cli([
            "--config", str(config), "council", "run", "--question", "Interrupted private question",
            "--option", "A", "--option", "B",
            "--seat", "interrupted=kimi/kimi-fixture", "--seat", "other=deepseek/deepseek-fixture",
            "--budget", budget, "--record", "--trace-file", str(root / "killed.jsonl"),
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
