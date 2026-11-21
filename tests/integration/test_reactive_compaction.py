"""Recover a recorded native feedback step after a real SDK context rejection."""

import asyncio
import inspect
import json
import multiprocessing
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_automatic_compaction import prepare, run
from tests.integration.test_interactive_handoff import _command
from tests.integration.test_shared_spending import routes as sdk_routes
from wairu.sessions.coding_handoff import CATEGORY

routes = sdk_routes


def prepare_reactive(
    routes, monkeypatch, *, reject_twice=False, code="context_length_exceeded",
    provider="kimi", prepared_window=32000,
):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager

    if "context_recovery" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore native context recovery")
    result = prepare(routes, monkeypatch, 'auto="literal"\nthreshold=0.99\nreactive=true')
    profile, _, calls, source, transcript, captures = result
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=prepared_window))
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
    start = [*profile, "--record-turns", "--session", "owner", "--provider", provider, "--model", f"{provider}-fixture"]
    return profile, start, calls, source, transcript, captures


def _tool_projection(request):
    messages = request["messages"]
    assert [m["role"] for m in messages[-3:]] == ["assistant", "tool", "user"]
    assert "value = 42" in messages[-2]["content"]
    return messages[-3:]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("provider", ["kimi", "deepseek"])
def test_context_retry_preserves_open_exchange_and_publishes_the_successful_cut(routes, monkeypatch, provider):
    _, start, calls, source, _, captures = prepare_reactive(routes, monkeypatch, provider=provider)
    assert "Checked." in run(start)
    sent = [body for _, body in calls]
    assert len(sent) == 4 and all(body["model"] == f"{provider}-fixture" for body in sent)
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
    trace = next(report for path in captures.glob("*.jsonl")
                 if (report := _command(["trace", "show", str(path)]))["turn_id"] == retried["id"])
    assert trace["context_retry_bindings"] == [{"attempt": 3, "journal_seq": status["context_retry"]["sequence"]}]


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


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_restart_reuses_the_saved_retry_after_a_process_kill(routes, monkeypatch):
    from wairu.repl import session
    from wairu.sessions import reactive_compaction
    from wairu.sessions.journal import JournalWriter

    profile, start, calls, _, _, _ = prepare_reactive(routes, monkeypatch)
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    record = JournalWriter.record
    rejected_wire = routes[0].parent / "rejected-wire.json"

    async def stop_after_preparation(self, command, kind, body, **kwargs):
        await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            rejected_wire.write_text(json.dumps(_tool_projection(calls[-1][1])))
            reached.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(JournalWriter, "record", stop_after_preparation)
    host = context.Process(target=run, args=(start,))
    host.start()
    try:
        assert reached.wait(15), f"host was stopped before proposing recovery, exit code {host.exitcode}"
        turn = _command(["turn", "list"])[0]["id"]
        receipts = _command(["turn", "show", turn, "--events"])
        assert receipts[-1]["kind"] == "context.retry.prepared"
        prepared = receipts[-1]["body"]["handoff"]["text"]
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    assert host.exitcode == -9

    calls.http_failure = None

    class ExitPrompt:
        def __init__(self, **kwargs):
            pass

        async def prompt_async(self, label):
            return "/quit"

    monkeypatch.setattr(session, "PromptSession", ExitPrompt)
    monkeypatch.setattr(JournalWriter, "record", record)
    monkeypatch.setattr(reactive_compaction, "_candidate", AsyncMock(side_effect=AssertionError("Repeated compaction")))
    assert "Checked." in run([*profile, "--resume-turn", turn])
    [(_, wire)] = calls
    assert prepared in [m["content"] for m in wire["messages"]]
    assert _tool_projection(wire) == json.loads(rejected_wire.read_text())
    status = _command(["turn", "show", turn])
    assert status["closed"] and len(status["calls"]) == 1
