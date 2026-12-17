"""Focused coverage for [wairu.protocol] stream_idle_seconds (stream liveness)."""
import asyncio
import time
from contextlib import aclosing
from secrets import token_bytes
from types import SimpleNamespace

import pytest

from wairu.sessions.stream_idle import (
    DEFAULT_STREAM_IDLE_SECONDS,
    StreamIdleExpiry,
    StreamIdleGuard,
    attach_stream_idle_watchdog,
    stream_idle_seconds_from_config,
)


def test_parser_defaults_and_validation():
    assert stream_idle_seconds_from_config({}) == DEFAULT_STREAM_IDLE_SECONDS
    assert stream_idle_seconds_from_config(None) == DEFAULT_STREAM_IDLE_SECONDS
    assert stream_idle_seconds_from_config({"stream_idle_seconds": 0}) is None
    assert stream_idle_seconds_from_config({"stream_idle_seconds": 2}) == 2.0
    assert stream_idle_seconds_from_config({"stream_idle_seconds": 90.5}) == 90.5
    for bad in (1, 1.9, -1, True, "5", None, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            stream_idle_seconds_from_config({"stream_idle_seconds": bad})


def activity(reasoning=0, text=0, tool=0, usage=0, *, drained=False):
    return SimpleNamespace(reasoning_chunks=reasoning, text_chunks=text,
                           tool_call_chunks=tool, usage_chunks=usage, drained=drained)


def test_guard_counts_only_model_progress():
    guard = StreamIdleGuard(2.0)
    guard.observe(activity())
    assert not guard.progressed()
    guard.observe(activity(reasoning=3))
    assert guard.progressed()
    # An increase in the raw chunk count alone is not activity.
    guard.observe(activity(reasoning=3))
    assert guard.progressed()
    assert guard._counts == {"reasoning_chunks": 3, "text_chunks": 0,
                             "tool_call_chunks": 0, "usage_chunks": 0}
    guard.observe(activity(reasoning=3, usage=1))
    assert guard._counts["usage_chunks"] == 1


def test_guard_expires_on_idle_and_closes_child():
    guard = StreamIdleGuard(2.0)
    closed = []

    async def stalled():
        class Iter:
            def __aiter__(self):
                return self

            async def __aexit__(self, *exc):
                closed.append(True)

            async def __aenter__(self):
                return self

            async def aclose(self):
                await self.__aexit__(None, None, None)

        async def consume():
            async with guard.guarded():
                async with aclosing(Iter()):
                    await asyncio.sleep(3600)

        return await consume()

    started = time.monotonic()
    with pytest.raises(StreamIdleExpiry) as caught:
        asyncio.run(asyncio.wait_for(stalled(), 10))
    assert 1.5 <= time.monotonic() - started < 4.0
    assert caught.value.idle_seconds == 2.0
    assert "no model progress" in str(caught.value)
    assert closed == [True] and guard.expired


def test_guard_activity_resets_deadline():
    guard = StreamIdleGuard(2.0)

    async def progress():
        outer = asyncio.current_task()

        async with guard.guarded():
            # Same-task draining: the idle deadline lives in this task.
            assert asyncio.current_task() is outer
            for count in range(1, 5):
                # A healthy response (6s) longer than the 2.0s deadline:
                # without a reschedule on each increased count it would
                # expire after the first beat.
                await asyncio.sleep(1.5)
                guard.observe(activity(text=count))
        return "done"

    assert asyncio.run(asyncio.wait_for(progress(), 10)) == "done"
    assert not guard.expired


@pytest.mark.asyncio
async def test_verified_drain_disarms_idle_during_terminal_settlement():
    guard = StreamIdleGuard(0.05)
    async with guard.guarded():
        guard.observe(activity(text=1, drained=True))
        guard.observe(activity(text=1, usage=1))  # Accounting can publish a later usage sample.
        await asyncio.sleep(0.12)
    assert not guard.expired and guard.text_chunks == 1


def test_guard_covers_stream_opening_too():
    guard = StreamIdleGuard(2.0)
    started = asyncio.Event()

    async def run():
        async with guard.guarded():
            started.set()
            await asyncio.sleep(3600)
            return "stream"

    with pytest.raises(StreamIdleExpiry) as caught:
        asyncio.run(asyncio.wait_for(run(), 10))
    assert caught.value.idle_seconds == 2.0 and guard.expired


def test_provider_timeout_is_not_rebranded_as_watchdog_expiry():
    guard = StreamIdleGuard(5.0)

    async def run():
        async with guard.guarded():
            raise TimeoutError("provider gave up")

    with pytest.raises(TimeoutError, match="provider gave up"):
        asyncio.run(asyncio.wait_for(run(), 10))
    assert not guard.expired


def test_outer_cancellation_propagates_as_cancellation():
    guard = StreamIdleGuard(5.0)

    async def body():
        async with guard.guarded():
            await asyncio.sleep(3600)

    async def run():
        task = asyncio.ensure_future(body())
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(run())
    assert not guard.expired


def test_attach_chains_without_losing_observers():
    from llmcore.routing.context_manifest import AttemptContextPolicy

    seen = []

    def http(event):
        seen.append(event)

    policy = AttemptContextPolicy(token_bytes(32), capture_manifest=False, http_observer=http)
    stream_args = {"attempt_context": policy}

    def fake_chat(*args, attempt_context=None, **kw):
        return attempt_context

    guard = attach_stream_idle_watchdog(fake_chat, stream_args, 5.0)
    assert guard is not None
    chained = stream_args["attempt_context"]
    assert chained is not policy and chained.http_observer is not None
    chained.http_observer("e")
    assert seen == ["e"]
    chained.stream_activity_observer(activity(reasoning=2))
    assert guard.progressed()
    assert chained.capture_manifest is False


def test_attach_builds_watchdog_only_context():
    from llmcore.routing.context_manifest import AttemptContextPolicy

    stream_args = {}

    def fake_chat(*args, attempt_context=None, **kw):
        return attempt_context

    guard = attach_stream_idle_watchdog(fake_chat, stream_args, 2.0)
    assert guard is not None
    policy = stream_args["attempt_context"]
    assert isinstance(policy, AttemptContextPolicy)
    assert len(policy.key) == 32
    assert policy.capture_manifest is False and policy.capture_preparation is False
    assert policy.http_observer is None
    policy.stream_activity_observer(activity(tool=1))
    assert guard.progressed()


@pytest.mark.asyncio
async def test_scheduled_watchdog_arms_on_provider_entry_after_queue_wait():
    def chat(*, attempt_context=None, attempt_observer=None):
        pass

    phases = []
    stream_args = {"attempt_observer": lambda event: phases.append(event.phase)}
    guard = attach_stream_idle_watchdog(chat, stream_args, 0.05, after_admission=True)
    assert guard is not None
    observe = stream_args["attempt_observer"]
    with pytest.raises(StreamIdleExpiry):
        async with guard.guarded():
            observe(SimpleNamespace(phase="resolved"))
            await asyncio.sleep(0.12)
            assert not guard.expired
            observe(SimpleNamespace(phase="adapter_entered"))
            await asyncio.sleep(0.2)
    assert phases == ["resolved", "adapter_entered"]


def test_attach_skips_unsupported_or_disabled():
    stream_args = {}
    assert attach_stream_idle_watchdog(lambda **kw: None, stream_args, None) is None
    assert stream_args == {}
    # A method that cannot accept attempt_context is left untouched.
    def method(**kw):
        return "x"

    stream_args = {"attempt_context": "kept"}
    assert attach_stream_idle_watchdog(method, stream_args, 5.0) is None
    assert stream_args["attempt_context"] == "kept"


def bare_dispatcher(chat):
    """A real ToolDispatcher on a fake llmcore client."""
    from wairu.sessions.tool_dispatch import ToolDispatcher

    return ToolDispatcher(SimpleNamespace(chat=chat), "fixture", coding_loop=True, stream_idle_seconds=5.0)


@pytest.mark.asyncio
async def test_keyed_recorded_non_stream_reply_refused():
    # A fake with an explicit signature: no ``attempt_context`` parameter,
    # so the watchdog is not installed and stream=True is just forwarded.
    async def fake_chat(*args, stream=False, **kw):
        return "full non-streamed body"

    dispatcher = bare_dispatcher(fake_chat)
    with pytest.raises(UnsettledTurn) as caught:
        await dispatcher._send_chat_request(
            {"completion_key": "k", "tools": None}, recorded_transport="text",
        )
    assert (caught.value.state, str(caught.value)) == (
        "provider_outcome_unknown", "The recorded model request returned no stream",
    )


@pytest.mark.asyncio
async def test_unkeyed_recorded_non_stream_reply_records_usage():
    recorded = []

    async def fake_chat(*args, stream=False, **kw):
        return "full non-streamed body"

    dispatcher = bare_dispatcher(fake_chat)
    original = dispatcher._record_usage_from_context_info

    async def spy(*args, **kw):
        recorded.append(True)
        return await original(*args, **kw)

    dispatcher._record_usage_from_context_info = spy
    text = await dispatcher._send_chat_request({"tools": None}, recorded_transport="text")
    assert text == "full non-streamed body"
    assert recorded == [True]
    assert dispatcher._usage_tally is not None


import pytest  # noqa: E402  (kept near the dispatcher tests it marks)
from wairu.sessions.coding_receipts import UnsettledTurn  # noqa: E402
from wairu.sessions.tool_dispatch import ToolDispatcher  # noqa: E402


@pytest.mark.asyncio
async def test_idle_expiry_carries_immediately_drained_visible_text():
    # [wairu.protocol] headless_retry_idle_once safety invariant: the
    # no-visible-output fence must not depend on llmcore's batched activity
    # samples. One nonempty chunk actually drained by ``_consume_stream``
    # marks the attempt, so a watchdog expiry after visible text can never
    # carry the automatic resend marker.
    async def fake_chat(*args, attempt_context=None, stream=False, **kw):
        async def chunks():
            yield "Visible beginning."
            await asyncio.sleep(5)

        return chunks()

    dispatcher = ToolDispatcher(
        SimpleNamespace(chat=fake_chat), "fixture", coding_loop=True, stream_idle_seconds=0.1,
    )
    with pytest.raises(UnsettledTurn) as caught:
        await dispatcher._send_chat_request(
            {"completion_key": "k", "tools": None}, recorded_transport="text",
        )
    failure = caught.value
    assert failure.state == "provider_outcome_unknown"
    assert failure.stream_idle is True
    assert failure.idle_text_chunks >= 1
