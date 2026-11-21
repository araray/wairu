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


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_headless_trace_preserves_failed_and_serving_routes(routes, observations, monkeypatch):
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.deepseek_provider import DeepSeekProvider
    from llmcore.providers.kimi_provider import KimiProvider

    config, sends = routes
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_pool="review"\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    original = DeepSeekProvider.chat_completion

    async def one_sdk_attempt(self, **kwargs):
        return await original(self, **{**kwargs, "disable_sdk_retries": True})

    monkeypatch.setattr(DeepSeekProvider, "chat_completion", one_sdk_attempt)
    path = config.parent / "attempts.jsonl"
    args = ["--config", str(config), "-p", "pressure-first", "--output-format", "json"]
    trace_on = cli([*args, "--trace-file", str(path)])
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
    assert tree.exit_code == 0 and "HTTP 429" in tree.stdout and "kimi/kimi-fixture" in tree.stdout
    capture = path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    assert all(secret not in capture for secret in ("pressure-first", "Checked.", str(config), "offline-fixture"))


def test_council_trace_links_guarded_dispatches_to_their_seats(routes, observations):
    config, sends = routes
    budget = create("0.0002")
    path = config.parent / "council-provider.jsonl"
    memo = cli([
        "--config", str(config), "council", "run",
        "--question", "A private council question", "--option", "A", "--option", "B",
        "--seat", "private-voter=kimi/kimi-fixture", "--seat", "other-voter=deepseek/deepseek-fixture",
        "--budget", budget, "--record", "--trace-file", str(path),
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
