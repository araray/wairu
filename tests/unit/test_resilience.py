# tests/unit/test_resilience.py
"""
Unit tests for wairu.sessions.resilience (R-1 retry/backoff).

Covers:
- classify: llmcore taxonomy, generic status_code/timeout/errno markers
- RetryPolicy: defaults, config parsing, backoff/retry_after delays
- retry_call: transient retries, fatal fast-fail, retry_after honoring,
  max_attempts, on_retry hook
"""

from __future__ import annotations

import asyncio
import errno
from typing import Any

import pytest

from wairu.sessions.resilience import ErrorClass, RetryPolicy, classify, retry_call

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StatusCodeError(Exception):
    """Generic exception carrying HTTP-ish metadata (SDK-style)."""

    def __init__(
        self,
        message: str = "boom",
        status_code: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        if retry_after is not None:
            self.retry_after = retry_after


class SleepRecorder:
    """Awaitable sleep stub recording requested delays without sleeping."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _flaky(failures: list[BaseException], result: Any = "ok"):
    """Build a zero-arg coroutine factory failing with each exception first."""
    calls = {"count": 0}
    pending = list(failures)

    async def fn() -> Any:
        calls["count"] += 1
        if pending:
            raise pending.pop(0)
        return result

    return fn, calls


@pytest.fixture()
def llmcore_exc():
    """The real llmcore exceptions module (skips if llmcore is absent)."""
    return pytest.importorskip("llmcore.exceptions")


# =========================================================================
# classify — generic markers
# =========================================================================


class TestClassifyGeneric:
    def test_asyncio_timeout_is_transient(self):
        assert classify(asyncio.TimeoutError()) is ErrorClass.TRANSIENT

    def test_builtin_timeout_is_transient(self):
        assert classify(TimeoutError("timed out")) is ErrorClass.TRANSIENT

    def test_connection_error_is_transient(self):
        assert classify(ConnectionError("reset by peer")) is ErrorClass.TRANSIENT
        assert classify(ConnectionResetError()) is ErrorClass.TRANSIENT

    def test_oserror_network_errno_is_transient(self):
        assert classify(OSError(errno.ECONNRESET, "reset")) is ErrorClass.TRANSIENT
        assert classify(OSError(errno.ETIMEDOUT, "timed out")) is ErrorClass.TRANSIENT
        assert classify(OSError(errno.EHOSTUNREACH, "no route")) is ErrorClass.TRANSIENT

    def test_oserror_non_network_errno_is_fatal(self):
        assert classify(OSError(errno.ENOENT, "missing")) is ErrorClass.FATAL
        assert classify(PermissionError(errno.EACCES, "denied")) is ErrorClass.FATAL

    def test_status_code_429_is_rate_limit(self):
        assert classify(StatusCodeError(status_code=429)) is ErrorClass.RATE_LIMIT

    def test_status_code_5xx_is_transient(self):
        for status in (500, 502, 503, 504, 408):
            assert classify(StatusCodeError(status_code=status)) is ErrorClass.TRANSIENT

    def test_status_code_4xx_is_fatal(self):
        for status in (400, 401, 403, 404, 422):
            assert classify(StatusCodeError(status_code=status)) is ErrorClass.FATAL

    def test_rate_limit_message_marker(self):
        assert classify(StatusCodeError("Rate limit exceeded")) is ErrorClass.RATE_LIMIT

    def test_unknown_exception_is_fatal(self):
        assert classify(ValueError("bad input")) is ErrorClass.FATAL
        assert classify(RuntimeError("boom")) is ErrorClass.FATAL
        assert classify(KeyError("k")) is ErrorClass.FATAL


# =========================================================================
# classify — llmcore taxonomy
# =========================================================================


class TestClassifyLLMCore:
    """Classification keyed on the real llmcore exception hierarchy."""

    def test_provider_error_429_is_rate_limit(self, llmcore_exc):
        exc = llmcore_exc.ProviderError("openai", "throttled", status_code=429)
        assert classify(exc) is ErrorClass.RATE_LIMIT

    def test_provider_error_rate_limit_message_is_rate_limit(self, llmcore_exc):
        exc = llmcore_exc.ProviderError("openai", "Rate limit exceeded, slow down")
        assert classify(exc) is ErrorClass.RATE_LIMIT

    def test_provider_error_retryable_is_transient(self, llmcore_exc):
        exc = llmcore_exc.ProviderError("ollama", "service unavailable", status_code=503)
        assert classify(exc) is ErrorClass.TRANSIENT

    def test_provider_error_non_retryable_is_fatal(self, llmcore_exc):
        exc = llmcore_exc.ProviderError("openai", "invalid api key", status_code=401)
        assert classify(exc) is ErrorClass.FATAL

    def test_context_length_error_is_fatal(self, llmcore_exc):
        exc = llmcore_exc.ContextLengthError("m", limit=10, actual=20)
        assert classify(exc) is ErrorClass.FATAL

    def test_config_error_is_fatal(self, llmcore_exc):
        assert classify(llmcore_exc.ConfigError("bad config")) is ErrorClass.FATAL

    def test_storage_unavailable_is_transient(self, llmcore_exc):
        exc = llmcore_exc.StorageUnavailableError("sqlite", retry_after_seconds=5)
        assert classify(exc) is ErrorClass.TRANSIENT

    def test_sandbox_execution_error_is_tool_error(self, llmcore_exc):
        exc = llmcore_exc.SandboxExecutionError("exit 1", exit_code=1)
        assert classify(exc) is ErrorClass.TOOL_ERROR

    def test_sandbox_access_denied_is_tool_error(self, llmcore_exc):
        assert classify(llmcore_exc.SandboxAccessDenied()) is ErrorClass.TOOL_ERROR

    def test_sandbox_timeout_is_transient(self, llmcore_exc):
        assert classify(llmcore_exc.SandboxTimeoutError()) is ErrorClass.TRANSIENT

    def test_sandbox_connection_error_is_transient(self, llmcore_exc):
        assert classify(llmcore_exc.SandboxConnectionError()) is ErrorClass.TRANSIENT

    def test_search_provider_error_uses_status(self, llmcore_exc):
        transient = llmcore_exc.SearchProviderError("brightdata", "flaky", status_code=503)
        fatal = llmcore_exc.SearchProviderError("brightdata", "bad key", status_code=401)
        assert classify(transient) is ErrorClass.TRANSIENT
        assert classify(fatal) is ErrorClass.FATAL


# =========================================================================
# RetryPolicy
# =========================================================================


class TestRetryPolicy:
    def test_defaults(self):
        policy = RetryPolicy()
        assert policy.max_attempts == 3
        assert policy.base_delay == 1.0
        assert policy.max_delay == 30.0

    def test_from_config_reads_section(self):
        policy = RetryPolicy.from_config(
            {"max_attempts": 5, "base_delay": 0.5, "max_delay": 10}
        )
        assert policy == RetryPolicy(max_attempts=5, base_delay=0.5, max_delay=10.0)

    def test_from_config_defaults_on_missing_or_bad_values(self):
        assert RetryPolicy.from_config({}) == RetryPolicy()
        assert RetryPolicy.from_config(None) == RetryPolicy()
        assert RetryPolicy.from_config("nope") == RetryPolicy()
        policy = RetryPolicy.from_config({"max_attempts": "many", "base_delay": "soon"})
        assert policy == RetryPolicy()

    def test_from_config_clamps_values(self):
        policy = RetryPolicy.from_config(
            {"max_attempts": 0, "base_delay": -1.0, "max_delay": -5.0}
        )
        assert policy.max_attempts == 1
        assert policy.base_delay == 0.0
        assert policy.max_delay == 0.0

    def test_delay_grows_exponentially_with_jitter(self):
        policy = RetryPolicy(base_delay=1.0, max_delay=100.0)
        for attempt, expected in ((1, 1.0), (2, 2.0), (3, 4.0)):
            delay = policy.compute_delay(attempt)
            assert expected / 2 <= delay <= expected

    def test_delay_capped_at_max_delay(self):
        policy = RetryPolicy(base_delay=1.0, max_delay=4.0)
        assert policy.compute_delay(10) <= 4.0

    def test_retry_after_takes_precedence_over_backoff(self):
        policy = RetryPolicy(base_delay=1.0, max_delay=30.0)
        assert policy.compute_delay(1, retry_after=7.5) == 7.5

    def test_retry_after_capped_at_max_delay(self):
        policy = RetryPolicy(base_delay=1.0, max_delay=30.0)
        assert policy.compute_delay(1, retry_after=120.0) == 30.0


# =========================================================================
# retry_call
# =========================================================================


class TestRetryCall:
    async def test_success_first_try_no_sleep(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky([], result="value")
        result = await retry_call(fn, policy=RetryPolicy(), sleep=sleeper)
        assert result == "value"
        assert calls["count"] == 1
        assert sleeper.delays == []

    async def test_transient_failures_retried_until_success(self):
        """Flaky call failing twice with a transient error then succeeding."""
        sleeper = SleepRecorder()
        fn, calls = _flaky(
            [ConnectionError("blip 1"), ConnectionError("blip 2")], result="done"
        )
        result = await retry_call(
            fn, policy=RetryPolicy(max_attempts=3, base_delay=0.01), sleep=sleeper
        )
        assert result == "done"
        assert calls["count"] == 3
        assert len(sleeper.delays) == 2

    async def test_fatal_aborts_immediately_no_retry(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky([ValueError("bad request")])
        with pytest.raises(ValueError, match="bad request"):
            await retry_call(fn, policy=RetryPolicy(max_attempts=5), sleep=sleeper)
        assert calls["count"] == 1
        assert sleeper.delays == []

    async def test_tool_error_aborts_immediately(self, llmcore_exc):
        sleeper = SleepRecorder()
        fn, calls = _flaky([llmcore_exc.SandboxExecutionError("exit 1", exit_code=1)])
        with pytest.raises(llmcore_exc.SandboxExecutionError):
            await retry_call(fn, policy=RetryPolicy(max_attempts=5), sleep=sleeper)
        assert calls["count"] == 1
        assert sleeper.delays == []

    async def test_rate_limit_honors_retry_after(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky(
            [StatusCodeError("throttled", status_code=429, retry_after=2.25)],
            result="ok",
        )
        result = await retry_call(
            fn, policy=RetryPolicy(max_attempts=3, base_delay=100.0), sleep=sleeper
        )
        assert result == "ok"
        assert calls["count"] == 2
        assert sleeper.delays == [2.25]

    async def test_rate_limit_honors_llmcore_retry_after_seconds(self, llmcore_exc):
        sleeper = SleepRecorder()
        exc = llmcore_exc.ProviderError(
            "openai", "throttled", status_code=429, retry_after_seconds=1.5
        )
        fn, _calls = _flaky([exc], result="ok")
        result = await retry_call(
            fn, policy=RetryPolicy(max_attempts=3, base_delay=100.0), sleep=sleeper
        )
        assert result == "ok"
        assert sleeper.delays == [1.5]

    async def test_max_attempts_respected_then_reraises(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky([ConnectionError(f"blip {i}") for i in range(10)])
        with pytest.raises(ConnectionError):
            await retry_call(
                fn, policy=RetryPolicy(max_attempts=3, base_delay=0.01), sleep=sleeper
            )
        assert calls["count"] == 3
        assert len(sleeper.delays) == 2  # no sleep after the final attempt

    async def test_single_attempt_policy_never_retries(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky([ConnectionError("blip")], result="never reached")
        with pytest.raises(ConnectionError):
            await retry_call(fn, policy=RetryPolicy(max_attempts=1), sleep=sleeper)
        assert calls["count"] == 1
        assert sleeper.delays == []

    async def test_on_retry_hook_invoked_with_context(self):
        sleeper = SleepRecorder()
        seen: list[tuple[BaseException, int, float]] = []
        fn, _ = _flaky([ConnectionError("blip")], result="ok")

        def hook(exc: BaseException, attempt: int, delay: float) -> None:
            seen.append((exc, attempt, delay))

        result = await retry_call(
            fn,
            policy=RetryPolicy(max_attempts=3, base_delay=0.01),
            on_retry=hook,
            sleep=sleeper,
        )
        assert result == "ok"
        assert len(seen) == 1
        exc, attempt, delay = seen[0]
        assert isinstance(exc, ConnectionError)
        assert attempt == 1
        assert delay == sleeper.delays[0]

    async def test_async_on_retry_hook_awaited(self):
        sleeper = SleepRecorder()
        seen: list[int] = []
        fn, _ = _flaky([ConnectionError("blip")], result="ok")

        async def hook(exc: BaseException, attempt: int, delay: float) -> None:
            seen.append(attempt)

        await retry_call(
            fn,
            policy=RetryPolicy(max_attempts=3, base_delay=0.01),
            on_retry=hook,
            sleep=sleeper,
        )
        assert seen == [1]

    async def test_default_policy_used_when_none(self):
        sleeper = SleepRecorder()
        fn, calls = _flaky([ConnectionError("blip"), ConnectionError("blip")], result="ok")
        result = await retry_call(fn, policy=None, sleep=sleeper)
        assert result == "ok"
        assert calls["count"] == 3  # default max_attempts=3


# =========================================================================
# Entry point
# =========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
