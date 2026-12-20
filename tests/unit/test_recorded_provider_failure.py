"""Provider diagnostics retain the failure category without retaining remote text."""

import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest
from httpx import ConnectError, ConnectTimeout, PoolTimeout, ReadTimeout, RemoteProtocolError, WriteTimeout
from llmcore.exceptions import NoTargetAvailableError, ProviderError, StreamCompletionUnconfirmed

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.provider_failure import (
    format_provider_failure,
    provider_failure_metadata,
    valid_provider_failure,
)
from wairu.sessions.recorded_provider import (
    _record,
    provider_outcomes_in,
    record_provider_outcomes,
    turn_attempt_rows,
    valid_provider_outcome,
)

PRIVATE = "private provider response and account information"


@pytest.mark.asyncio
@pytest.mark.parametrize("retain", [True, False])
async def test_ungrouped_provider_checkpoints_reuse_the_idle_receipt_writer(tmp_path, monkeypatch, retain):
    from wairu.sessions import recorded_provider as provider

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "", "coding")
    connections = []
    acquire = journal._acquire_write_transaction

    def observe(timeout, **options):
        db = acquire(timeout, **options)
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        connections.append((timeout, db))
        return db

    monkeypatch.setattr(journal, "_acquire_write_transaction", observe)
    async with journal.retain_wal(enabled=retain):
        start = await writer.record("start", "attempt.started", {"step": 0})
        result = {"step": 0, "attempt_sequence": start, "observed_routes": 1, "routes": [
            {"instance": "fixture", "model": "test-model", "outcome": "returned", "duration_ns": 1000},
        ]}
        args = journal, writer.workspace, writer.id, start
        await asyncio.to_thread(provider._record, *args, {**result, "capture_open": True})
        await asyncio.to_thread(provider._record_first_stream_text, *args, 100, category="coding")
        await asyncio.to_thread(provider._record, *args, result)
        await writer.record("settle", "attempt.settled", {"step": 0})
        assert [timeout for timeout, _ in connections[1:-1]] == [
            provider._OPEN_CHECKPOINT_TIMEOUT, provider._OPEN_CHECKPOINT_TIMEOUT, provider._FINAL_CHECKPOINT_TIMEOUT,
        ]
        assert len({id(connection) for _, connection in connections}) == (1 if retain else 5)
        with journal.transaction() as db:
            assert provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0) == result
            assert provider.read_first_stream_text_in(db, writer.id, [start]) == {start: 100}


@pytest.mark.parametrize(("error", "kind", "status"), [
    (ProviderError("fixture", PRIVATE, status_code=429), "rate_limit", 429),
    (ProviderError("fixture", PRIVATE, status_code=402), "quota", 402),
    (ProviderError("fixture", PRIVATE, original_exception=ReadTimeout(PRIVATE)), "transport_timeout", None),
    (ProviderError("fixture", PRIVATE, original_exception=ConnectError(PRIVATE)), "transport_connection", None),
    (ProviderError("fixture", PRIVATE, original_exception=RemoteProtocolError(PRIVATE)), "transport_connection", None),
    (StreamCompletionUnconfirmed(PRIVATE), "stream_unconfirmed", None),
    (NoTargetAvailableError(PRIVATE, last_error=ProviderError("fixture", PRIVATE, status_code=403)), "routes_exhausted", 403),
])
def test_provider_failure_diagnosis_uses_typed_fields(error, kind, status):
    result = provider_failure_metadata(error)
    assert result["kind"] == kind and result.get("status_code") == status
    assert PRIVATE not in json.dumps(result)
    assert provider_failure_metadata(RuntimeError(PRIVATE)) is None


def test_quota_error_uses_known_code_even_with_http_429():
    sdk_error = RuntimeError(PRIVATE)
    sdk_error.code = "insufficient_quota"
    error = ProviderError("fixture", PRIVATE, status_code=429, original_exception=sdk_error,
                          headers={"Retry-After": "30"})
    assert provider_failure_metadata(error) == {"kind": "quota", "status_code": 429}
    sdk_error.code = PRIVATE
    assert provider_failure_metadata(error)["kind"] == "rate_limit"


@pytest.mark.parametrize("status", [404, 429])
def test_saved_openrouter_reply_labels_the_accounting_lookup(status):
    from llmcore.routing.reservations import SpendUnconfirmed

    spending = pytest.importorskip("llmcore.providers.openrouter_spending")
    pending = getattr(spending, "OpenRouterAccountingPending", None)
    if pending is None:
        pytest.skip("Requires retained OpenRouter replies")
    error = ProviderError("fixture", PRIVATE, status_code=status, retry_after_seconds=30)
    diagnostic = provider_failure_metadata(pending(PRIVATE, provider_error=error))
    assert diagnostic == {"kind": "accounting_pending", "status_code": status}
    assert valid_provider_failure(diagnostic)
    assert f"accounting HTTP {status}" in format_provider_failure(diagnostic)
    assert PRIVATE not in format_provider_failure(diagnostic)
    assert provider_failure_metadata(SpendUnconfirmed(PRIVATE, provider_error=error))["kind"] == (
        "missing_endpoint_or_model" if status == 404 else "rate_limit"
    )


@pytest.mark.parametrize(("error", "scope"), [
    (ConnectTimeout, "connect"), (ReadTimeout, "read"), (WriteTimeout, "write"), (PoolTimeout, "pool"),
])
def test_timeout_specificity_is_typed_and_preserves_legacy_failure_records(error, scope):
    result = provider_failure_metadata(ProviderError("fixture", PRIVATE, original_exception=error(PRIVATE)))
    assert result == {"kind": "transport_timeout", "timeout_scope": scope}
    assert valid_provider_failure(result) and valid_provider_failure({"kind": "transport_timeout"})
    assert not valid_provider_failure({**result, "timeout_scope": PRIVATE})
    assert not valid_provider_failure({**result, "kind": "rate_limit"})
    assert PRIVATE not in format_provider_failure(result)


@pytest.mark.parametrize(("exception", "expected"), [
    ("RemoteProtocolError", {"kind": "transport_connection"}),
    ("ConnectError", {"kind": "transport_connection"}),
    ("ReadTimeout", {"kind": "transport_timeout", "timeout_scope": "read"}),
    ("PoolTimeout", {"kind": "transport_timeout", "timeout_scope": "pool"}),
])
def test_sdk_httpx2_failure_survives_spending_and_recording_wrappers(exception, expected):
    from llmcore.routing.reservations import SpendUnconfirmed

    from wairu.sessions.coding_receipts import UnsettledTurn

    httpx2 = pytest.importorskip("httpx2")
    interrupted = SpendUnconfirmed(PRIVATE)
    interrupted.__cause__ = getattr(httpx2, exception)(PRIVATE)
    recorded = UnsettledTurn("budget_unconfirmed", PRIVATE)
    recorded.__cause__ = interrupted
    assert provider_failure_metadata(recorded) == expected
    assert valid_provider_failure(expected)
    assert PRIVATE not in format_provider_failure(expected)


@pytest.mark.parametrize("interval", [True, -1, float("nan"), float("inf"), 10**9])
def test_failure_discards_invalid_retry_intervals(interval):
    error = ProviderError("fixture", PRIVATE, status_code=503, retry_after_seconds=interval)
    assert provider_failure_metadata(error) == {"kind": "service_error", "status_code": 503}


def test_saved_retry_interval_requires_matching_failure_type_and_status():
    error = ProviderError("fixture", PRIVATE, status_code=503, retry_after_seconds=0.1255)
    diagnosis = provider_failure_metadata(error)
    assert diagnosis == {"kind": "service_error", "status_code": 503, "retry_after_ms": 126}
    assert valid_provider_failure(diagnosis)
    assert "waiting 126.0 ms" in format_provider_failure(diagnosis)
    assert not valid_provider_failure({**diagnosis, "status_code": 401})
    assert not valid_provider_failure({**diagnosis, "retry_after_ms": True})
    assert valid_provider_failure({"kind": "service_error", "status_code": 503})


async def test_failure_before_route_resolution_has_a_standalone_request_diagnosis(tmp_path):
    journal, turn = SessionJournal(tmp_path / "journal"), uuid4().hex
    workspace = str(tmp_path)
    for sequence, kind, body in ((1, "turn.opened", {}), (2, "attempt.started", {"step": 0})):
        journal.append(workspace=workspace, parent="owner", stream=turn, category="coding", command=str(sequence),
                       expected_tail=sequence - 1, kind=kind, body=body)
    writer = SimpleNamespace(journal=journal, workspace=workspace, id=turn, category="coding")
    error = NoTargetAvailableError(PRIVATE, candidates=[("endpoint-name", PRIVATE)], last_error=ProviderError(
        "fixture", PRIVATE, status_code=503, headers={"Retry-After": "15"},
    ))
    with pytest.raises(NoTargetAvailableError) as raised:
        async with record_provider_outcomes(writer, 0, 2):
            raise error
    assert raised.value is error
    with journal.transaction() as db:
        result = provider_outcomes_in(db, turn, attempt_sequence=2, step=0)
    assert result == {"step": 0, "attempt_sequence": 2, "observed_routes": 0, "routes": [],
                      "failure": {"kind": "routes_exhausted", "status_code": 503, "retry_after_ms": 15_000}}
    report = {"turn_id": turn, "through_seq": 2, "next_before": None, "requests": [
        {"step": 0, "request_sequence": 2, "state": "unconfirmed", "provider_outcome": result},
    ]}
    rows = dict(turn_attempt_rows(report))
    assert rows["Provider diagnosis"].startswith("No usable route in the pool")
    assert "Last provider advised waiting 15.00 s" in rows["Provider diagnosis"]
    assert rows["Provider route"] == "No saved transport observation"
    assert rows["Step 1 · request #2"] == "unconfirmed"
    assert PRIVATE not in json.dumps(rows)
    assert not valid_provider_outcome({**result, "failure": {"kind": PRIVATE}}, attempt_sequence=2, step=0)


@pytest.mark.parametrize("with_route", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4])
async def test_first_visible_text_survives_a_contended_live_checkpoint(tmp_path, monkeypatch, with_route, batch_size):
    from contextlib import contextmanager

    from wairu.sessions import recorded_provider

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "operator", "coding")
    await writer.record("open", "turn.opened", {})
    start = await writer.record("start", "attempt.started", {"step": 0})
    ticks = iter((1_000_000, 11_000_000, 23_000_000))
    monkeypatch.setattr(recorded_provider, "monotonic_ns", lambda: next(ticks))
    transaction = journal.transaction
    loop, denied = asyncio.get_running_loop(), asyncio.Event()

    @contextmanager
    def track_busy_writer(*, write=False, timeout=5.0, **options):
        import sqlite3

        try:
            with transaction(write=write, timeout=timeout, **options) as db:
                yield db
        except sqlite3.OperationalError as exc:
            if timeout == 0.25 and "locked" in str(exc):
                loop.call_soon_threadsafe(denied.set)
            raise

    monkeypatch.setattr(journal, "transaction", track_busy_writer)
    async with (recorded_provider.batch_provider_checkpoints(journal, batch_size),
                record_provider_outcomes(writer, 0, start) as observation):
        with transaction(write=True):
            recorded_provider.record_first_stream_text()
            recorded_provider.record_first_stream_text()
            await asyncio.wait_for(denied.wait(), timeout=5)
        if with_route:
            fields = {"request_id": uuid4().hex, "attempt_id": uuid4().hex, "ordinal": 1,
                      "streaming": True, "dropped_before": 0, "provider": "fixture", "model": "used-model"}
            observation.observe(SimpleNamespace(**fields, sequence=1, elapsed_ns=0, phase="resolved"))
            observation.observe(SimpleNamespace(**fields, sequence=2, elapsed_ns=10, phase="finished", outcome="returned"))

    with journal.transaction() as db:
        assert recorded_provider.read_first_stream_text_in(db, writer.id, [start]) == {start: 10_000_000}
        outcome = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
        if with_route:
            assert outcome["routes"][0]["outcome"] == "returned"
        else:
            assert outcome is None


@pytest.mark.parametrize(("diagnosis", "scope", "label"), [
    ({"kind": "timeout", "timeout_scope": "read"}, None, "Provider read timed out"),
    ({"kind": "connection"}, "connect", "Provider connection failed during setup"),
    ({"kind": "connection"}, "protocol", "Provider connection failed at the HTTP protocol boundary"),
    ({"kind": "connection"}, PRIVATE, "Provider connection failed"),
])
async def test_failed_route_keeps_typed_diagnosis_after_the_same_request_returns(tmp_path, diagnosis, scope, label):
    from wairu.sessions.recorded_provider import batch_provider_checkpoints, provider_diagnostic_lines, provider_summary
    from wairu.sessions.trace import TraceRecorder, format_trace, inspect_trace
    from wairu.sessions.trace_export import export_shareable_trace

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "operator", "coding")
    await writer.record("open", "turn.opened", {})
    start = await writer.record("start", "attempt.started", {"step": 0})
    trace = tmp_path / "trace.jsonl"
    recorder = TraceRecorder(trace, provider_attempts=True)
    request = uuid4().hex
    recorded_scope = scope if scope in {"connect", "protocol"} else None

    def backend(*, attempt_observer=None):
        pass

    try:
        async with (batch_provider_checkpoints(journal, 4),
                    record_provider_outcomes(writer, 0, start) as observation):
            with recorder.attempt(0, 0, 0):
                emit = recorder.provider_options(backend)["attempt_observer"]
                for ordinal, (name, outcome) in enumerate((("primary", "failed"), ("retry", "returned")), 1):
                    fields = {"request_id": request, "attempt_id": uuid4().hex, "ordinal": ordinal,
                              "streaming": False, "dropped_before": 0, "provider": name, "model": "fixture"}
                    opened = SimpleNamespace(**fields, sequence=ordinal * 2 - 1, elapsed_ns=ordinal * 10,
                                             phase="resolved")
                    ended = SimpleNamespace(
                        **fields, sequence=ordinal * 2, elapsed_ns=ordinal * 10 + 5, phase="finished", outcome=outcome,
                        transport_failure=SimpleNamespace(**diagnosis, connection_scope=scope, message=PRIVATE)
                        if ordinal == 1 else None,
                    )
                    for event in opened, ended:
                        observation.observe(event)
                        assert emit(event)
    finally:
        recorder.close(0)

    reopened = SessionJournal(journal.path.parent)
    with reopened.transaction() as db:
        report = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
        raw = db.execute("SELECT result FROM coding_provider_outcomes").fetchone()[0]
    first, second = report["routes"]
    assert first["transport_failure"] == diagnosis and "transport_failure" not in second
    assert first.get("transport_connection_scope") == recorded_scope
    assert "transport_connection_scope" not in second
    assert [first["outcome"], second["outcome"]] == ["failed", "returned"] and "failure" not in report
    assert label in "\n".join(provider_diagnostic_lines(provider_summary(report)))
    assert "transport_failure" not in raw and PRIVATE not in json.dumps(report)

    capture = inspect_trace(trace)
    assert [route.get("transport_failure") for route in capture["provider_attempts"]] == [diagnosis, None]
    assert [route.get("transport_connection_scope") for route in capture["provider_attempts"]] == [recorded_scope, None]
    assert label in format_trace(capture) and PRIVATE not in trace.read_text()
    shared = tmp_path / "shared.json"
    export_shareable_trace(trace, shared)
    assert "transport_failure" not in shared.read_text() and "transport_connection_scope" not in shared.read_text()

    with reopened.transaction(write=True) as db:
        db.execute("UPDATE coding_provider_outcomes SET route_transport_failures=?",
                   (json.dumps({"basis": "stale", "routes": [diagnosis, None]}),))
        report = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
    assert [route["outcome"] for route in report["routes"]] == ["failed", "returned"]
    assert "transport_failure" not in report["routes"][0]
    assert "transport_connection_scope" not in report["routes"][0]


@pytest.mark.parametrize("request_scope", ["read", "seat"])
def test_rendering_folds_only_an_identical_terminal_route_diagnosis(request_scope):
    from wairu.sessions.recorded_provider import provider_diagnostic_lines, provider_outcome_lines, provider_summary

    result = {
        "step": 0, "attempt_sequence": 2, "observed_routes": 2,
        "failure": {"kind": "transport_timeout", "timeout_scope": request_scope},
        "routes": [
            {"instance": instance, "model": "fixture", "outcome": "failed",
             "transport_failure": {"kind": "timeout", "timeout_scope": "read"}}
            for instance in ("primary", "fallback")
        ],
    }
    assert valid_provider_outcome(result, attempt_sequence=2, step=0)
    summary = provider_summary(result)
    rows = turn_attempt_rows({"turn_id": "fixture", "through_seq": 2, "next_before": None, "requests": [
        {"step": 0, "request_sequence": 2, "state": "unconfirmed", "provider_outcome": result},
    ]})
    for lines in (provider_diagnostic_lines(summary), provider_outcome_lines(result),
                  (f"{label} · {value}" for label, value in rows)):
        rendered = "\n".join(lines)
        assert "primary:fixture · failed · Provider read timed out" in rendered
        assert ("fallback:fixture · failed · Provider read timed out" in rendered) is (request_scope == "seat")
        assert f"Provider diagnosis · {format_provider_failure(result['failure'])}" in rendered
        assert rendered.count("Provider read timed out") == 2
    assert all(route["transport_failure"]["timeout_scope"] == "read" for route in result["routes"])


@pytest.mark.parametrize("category", ["workflow", "coding"])
async def test_only_workflow_replaces_prior_closed_observation_on_new_dispatch(tmp_path, category):
    from wairu.sessions.recorded_provider import batch_provider_checkpoints

    writer = JournalWriter(SessionJournal(tmp_path / "journal"), str(tmp_path), "operator", category)
    start_kind = "step.started" if category == "workflow" else "attempt.started"
    with writer.claim():
        await writer.record("open", "workflow.opened" if category == "workflow" else "turn.opened", {})
        start = await writer.record("start", start_kind, {})
        async with batch_provider_checkpoints(writer.journal, 4):
            with pytest.raises(ProviderError):
                async with record_provider_outcomes(writer, 0, start, start_kind=start_kind):
                    raise ProviderError("fixture", PRIVATE, status_code=503)
            fields = {"request_id": uuid4().hex, "attempt_id": uuid4().hex, "ordinal": 1, "streaming": True,
                      "dropped_before": 0, "provider": "fixture", "model": "used-model"}
            async with record_provider_outcomes(writer, 0, start, start_kind=start_kind) as observation:
                observation.observe(SimpleNamespace(**fields, sequence=1, elapsed_ns=0, phase="resolved"))
                observation.observe(SimpleNamespace(**fields, sequence=2, elapsed_ns=10, phase="finished", outcome="returned"))

    with writer.journal.transaction() as db:
        latest = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
    if category == "workflow":
        assert "failure" not in latest and latest["routes"][0]["outcome"] == "returned"
    else:
        assert not latest["routes"] and latest["failure"]["status_code"] == 503
    assert PRIVATE not in json.dumps(latest)


async def test_grouped_open_checkpoints_keep_newest_evidence_and_preserve_final_rows(tmp_path, monkeypatch):
    import threading
    from contextlib import contextmanager

    from wairu.sessions import recorded_provider as provider

    journal = SessionJournal(tmp_path)
    first, second = [JournalWriter(journal, "repo", "parent", "coding") for _ in range(2)]
    one, two = [await writer.record("start", "attempt.started", {"step": 0}) for writer in (first, second)]
    keys = [provider._CheckpointKey("repo", writer.id, start, "coding", "attempt.started")
            for writer, start in ((first, one), (second, two))]
    ready, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    transactions = []
    transaction = journal.transaction

    @contextmanager
    def counted(**kwargs):
        with transaction(**kwargs) as db:
            if kwargs.get("timeout") == provider._OPEN_CHECKPOINT_TIMEOUT:
                transactions.append(db)
            yield db

    def hold_async_writer():
        loop.call_soon_threadsafe(ready.set)
        assert release.wait(10)

    def snapshot(model, *, final=False):
        return {"step": 0, "attempt_sequence": 1, "observed_routes": 1, "routes": [{
            "instance": "fixture", "model": model, "outcome": "returned" if final else "unconfirmed",
            **({"duration_ns": 10} if final else {}),
        }], **({} if final else {"capture_open": True})}

    monkeypatch.setattr(journal, "transaction", counted)
    blocker = asyncio.create_task(journal.run_write(hold_async_writer))
    await asyncio.wait_for(ready.wait(), timeout=5)
    async with journal.retain_wal():
        with journal.write_receipts() as retained:
            pass
        async with provider.batch_provider_checkpoints(journal, 4):
            try:
                queue = provider._checkpoint_batch.get()
                queue.publish(keys[0], snapshot("old"), None)
                queue.publish(keys[0], snapshot("new"), None)
                queue.publish(keys[0], None, 23)
                queue.publish(keys[1], snapshot("late"), None)
                await asyncio.to_thread(provider._record, journal, "repo", second.id, two, snapshot("final", final=True))
            finally:
                release.set()
    await blocker
    assert transactions == [retained]
    with journal.transaction() as db:
        assert provider_outcomes_in(db, first.id, attempt_sequence=one, step=0)["routes"][0]["model"] == "new"
        assert provider.read_first_stream_text_in(db, first.id, [one]) == {one: 23}
        assert provider_outcomes_in(db, second.id, attempt_sequence=two, step=0)["routes"][0]["model"] == "final"


async def test_ready_swarm_final_checkpoints_share_durable_transactions(tmp_path, monkeypatch):
    import threading
    from contextlib import contextmanager

    from wairu.sessions import recorded_provider as provider

    journal = SessionJournal(tmp_path)
    writers = [JournalWriter(journal, "repo", "owner", "swarm-turn") for _ in range(6)]
    starts = [await writer.record("start", "attempt.started", {"step": 0}) for writer in writers]
    loop = asyncio.get_running_loop()
    lock_held, queued, before_commit = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release_lock, release_commit = threading.Event(), threading.Event()
    transactions = []
    submissions = 0
    transaction = journal.transaction
    commit = provider._OpenCheckpointBatch.commit_swarm_final

    @contextmanager
    def count_transactions(**kwargs):
        with transaction(**kwargs) as db:
            yield db
            if kwargs.get("timeout") == provider._FINAL_CHECKPOINT_TIMEOUT:
                transactions.append(db.execute("SELECT COUNT(*) FROM coding_provider_outcomes").fetchone()[0])
                loop.call_soon_threadsafe(before_commit.set)
                assert release_commit.wait(10)

    def hold_writer():
        loop.call_soon_threadsafe(lock_held.set)
        assert release_lock.wait(10)

    async def mark_final(self, *args):
        nonlocal submissions
        submissions += 1
        if submissions == len(writers):
            queued.set()
        await commit(self, *args)

    async def observe(writer, start):
        route = dict(request_id=uuid4().hex, attempt_id=uuid4().hex, ordinal=1,
                     streaming=False, dropped_before=0, provider="fixture", model=writer.id)
        async with record_provider_outcomes(writer, 0, start) as observer:
            observer.observe(SimpleNamespace(**route, sequence=1, elapsed_ns=0, phase="resolved"))
            observer.observe(SimpleNamespace(**route, sequence=2, elapsed_ns=10, phase="finished", outcome="returned"))

    monkeypatch.setattr(journal, "transaction", count_transactions)
    monkeypatch.setattr(provider._OpenCheckpointBatch, "commit_swarm_final", mark_final)
    blocker = asyncio.create_task(journal.run_write(hold_writer))
    await asyncio.wait_for(lock_held.wait(), 5)
    async with provider.batch_provider_checkpoints(journal, 4):
        tasks = [asyncio.create_task(observe(writer, start)) for writer, start in zip(writers, starts, strict=True)]
        try:
            await asyncio.wait_for(queued.wait(), 5)
            release_lock.set()
            await asyncio.wait_for(before_commit.wait(), 5)
            assert not any(task.done() for task in tasks)
        finally:
            release_lock.set()
            release_commit.set()
        await asyncio.gather(*tasks)
    await blocker
    assert transactions == [4, 6]
    with journal.transaction() as db:
        for writer, start in zip(writers, starts, strict=True):
            result = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
            assert "capture_open" not in result
            assert result["routes"][0]["model"] == writer.id


@pytest.mark.parametrize("batch_size", [1, 8])
async def test_council_cancellation_waits_for_its_final_checkpoint(tmp_path, monkeypatch, batch_size):
    import threading
    from contextlib import contextmanager

    from wairu.sessions import recorded_provider as provider

    journal = SessionJournal(tmp_path)
    writer = JournalWriter(journal, "repo", "owner", "council")
    start = await writer.record("start", "seat.started", {"round": 1})
    loop = asyncio.get_running_loop()
    before_commit, release = asyncio.Event(), threading.Event()
    transaction = journal.transaction

    @contextmanager
    def defer_final_commit(**kwargs):
        with transaction(**kwargs) as db:
            yield db
            if kwargs.get("timeout") == provider._FINAL_CHECKPOINT_TIMEOUT:
                loop.call_soon_threadsafe(before_commit.set)
                assert release.wait(10)

    async def observe():
        route = dict(request_id=uuid4().hex, attempt_id=uuid4().hex, ordinal=1,
                     streaming=False, dropped_before=0, provider="fixture", model="seat")
        async with record_provider_outcomes(writer, 0, start, start_kind="seat.started") as observer:
            observer.observe(SimpleNamespace(**route, sequence=1, elapsed_ns=0, phase="resolved"))
            observer.observe(SimpleNamespace(**route, sequence=2, elapsed_ns=10, phase="finished", outcome="returned"))

    monkeypatch.setattr(journal, "transaction", defer_final_commit)
    async with journal.retain_wal(), provider.batch_provider_checkpoints(journal, batch_size):
        seat = asyncio.create_task(observe())
        try:
            await asyncio.wait_for(before_commit.wait(), 5)
            seat.cancel()
            await asyncio.sleep(0)
            assert not seat.done()
            with journal.transaction() as db:
                current = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
                assert current is None or current["capture_open"]
        finally:
            release.set()
            [outcome] = await asyncio.gather(seat, return_exceptions=True)
        assert isinstance(outcome, asyncio.CancelledError)

    with journal.transaction() as db:
        result = provider_outcomes_in(db, writer.id, attempt_sequence=start, step=0)
        assert "capture_open" not in result
        assert result["routes"][0]["outcome"] == "returned"


@pytest.mark.parametrize(("category", "start_kind"), [
    ("coding", "attempt.started"),
    ("swarm-turn", "attempt.started"),
    ("council", "seat.started"),
    ("council", "seat.phase_started"),
    ("council", "facilitator.started"),
])
def test_process_exit_preserves_final_provider_checkpoint_with_open_group_pending(tmp_path, category, start_kind):
    first_id, second_id = "a" * 32, "b" * 32
    child = """
import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.recorded_provider import batch_provider_checkpoints, record_provider_outcomes, _checkpoint_batch


def observe(observer, finish=False):
    route = dict(request_id=uuid4().hex, attempt_id=uuid4().hex, ordinal=1, streaming=True,
                 dropped_before=0, provider="fixture", model="model")
    observer.observe(SimpleNamespace(**route, sequence=1, elapsed_ns=0, phase="resolved"))
    if finish:
        observer.observe(SimpleNamespace(**route, sequence=2, elapsed_ns=10, phase="finished", outcome="returned"))


async def main():
    journal = SessionJournal(Path(sys.argv[1]))
    category, start_kind = sys.argv[4:6]
    first, second = [JournalWriter(journal, "repo", "parent", category, key) for key in sys.argv[2:4]]
    for writer in (first, second):
        await writer.record("start", start_kind, {"step": 0, "round": 1, "for_round": 1})
    run_write = journal.run_write

    async def hold_open_group(operation, *args, **kwargs):
        if operation.__name__ == "_write_open_batch":
            await asyncio.Event().wait()
        return await run_write(operation, *args, **kwargs)

    journal.run_write = hold_open_group
    async with journal.retain_wal(), batch_provider_checkpoints(journal, 4):
        async with record_provider_outcomes(first, 0, 1, start_kind=start_kind) as live:
            observe(live)
            async with record_provider_outcomes(second, 0, 1, start_kind=start_kind) as complete:
                observe(complete, finish=True)
            assert [key.stream for key in _checkpoint_batch.get().pending] == [first.id]
            os._exit(71)


asyncio.run(main())
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", child, str(tmp_path), first_id, second_id, category, start_kind],
        timeout=20, capture_output=True,
    )
    assert run.returncode == 71, run.stderr
    with SessionJournal(tmp_path).transaction() as db:
        assert provider_outcomes_in(db, first_id, attempt_sequence=1, step=0) is None
        final = provider_outcomes_in(db, second_id, attempt_sequence=1, step=0)
        assert "capture_open" not in final
        assert final["routes"][0]["outcome"] == "returned"


async def test_observation_sidecars_are_keyed_to_the_original_status_row(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "operator", "coding")
    await writer.record("open", "turn.opened", {})
    at = await writer.record("start", "attempt.started", {"step": 0})
    transfer = {"exchange": 1, "request_bytes": 42, "response_bytes": 21, "response_fragments": 1}
    route = {"instance": "fixture", "model": "model", "outcome": "unconfirmed", "http": {
        "state": "observed", "exchanges": [{"exchange": 1, "outcome": "unconfirmed", "status_code": 200}],
        "missing": 0, "limited": False,
    }, "http_transfers": [transfer], "dispatch_timing": {"resolved_ns": 11, "adapter_entered_ns": 23},
        "phases": [{"phase": "resolved", "elapsed_ns": 0}, {"phase": "adapter_entered", "elapsed_ns": 12},
                   {"phase": "sdk_entered", "elapsed_ns": 16}],
        "budget_admission": {"state": "admitted", "elapsed_ns": 3},
        "prepared_context": {"messages": 1},
        "stream_activity": {"chunks": 6, "reasoning_chunks": 3, "text_chunks": 1,
                            "tool_call_chunks": 1, "usage_chunks": 1, "latest_payload": "tool_call"},
        "stream_drain": {"at_ns": 29},
        "client_timing": {"queue_wait": {"state": "admitted", "queued_ns": 13, "end_ns": 19},
                          "first_payload": {"at_ns": 27, "kinds": ["reasoning"]}},
        "context_packing": {"estimated_budget": {"final_token_count": 17, "available_context_tokens": 99},
                            "preparation": {"source_counts": {"query": 1}, "changes": []}}}
    _record(journal, writer.workspace, writer.id, at, {
        "attempt_sequence": at, "step": 0, "observed_routes": 1, "routes": [route],
    })
    with journal.transaction(write=True) as db:
        current = provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0)
        assert current["routes"] == [route]
        [raw] = db.execute("SELECT result FROM coding_provider_outcomes WHERE turn_id=?", (writer.id,)).fetchone()
        core = json.loads(raw)
        assert {"http_transfers", "dispatch_timing", "context_packing", "stream_activity",
                "client_timing", "stream_drain", "budget_admission"}.isdisjoint(core["routes"][0])
        [budget] = db.execute("SELECT budget_admission FROM coding_provider_outcomes").fetchone()
        invalid = json.loads(budget)
        invalid["routes"][0]["state"] = "denied"
        db.execute("UPDATE coding_provider_outcomes SET budget_admission=?", (json.dumps(invalid),))
        checked = provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0)["routes"][0]
        assert "budget_admission" not in checked and checked["client_timing"] == route["client_timing"]
        db.execute("UPDATE coding_provider_outcomes SET budget_admission=?", (budget,))
        [drain] = db.execute("SELECT stream_drain FROM coding_provider_outcomes").fetchone()
        invalid = json.loads(drain)
        invalid["routes"][0]["at_ns"] = 7
        db.execute("UPDATE coding_provider_outcomes SET stream_drain=?", (json.dumps(invalid),))
        checked = provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0)["routes"][0]
        assert "stream_drain" not in checked and checked["stream_activity"] == route["stream_activity"]
        db.execute("UPDATE coding_provider_outcomes SET stream_drain=?", (drain,))
        [client] = db.execute("SELECT client_timing FROM coding_provider_outcomes").fetchone()
        invalid = json.loads(client)
        invalid["routes"][0]["first_payload"]["at_ns"] = 7
        db.execute("UPDATE coding_provider_outcomes SET client_timing=?", (json.dumps(invalid),))
        checked = provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0)["routes"][0]
        assert "client_timing" not in checked and checked["stream_activity"] == route["stream_activity"]
        db.execute("UPDATE coding_provider_outcomes SET client_timing=?", (client,))
        [attachment] = db.execute("SELECT context_packing FROM coding_provider_outcomes").fetchone()
        tampered = json.loads(attachment)
        tampered["routes"][0]["preparation"]["source_counts"]["query"] = 2
        db.execute("UPDATE coding_provider_outcomes SET context_packing=?", (json.dumps(tampered),))
        checked = provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0)["routes"][0]
        assert "context_packing" not in checked and checked["http_transfers"] == [transfer]
        db.execute("UPDATE coding_provider_outcomes SET context_packing=?", (attachment,))
        # Simulate a later checkpoint from a writer that only knows the status format.
        core["routes"][0]["http"]["exchanges"][0]["status_code"] = 503
        db.execute("UPDATE coding_provider_outcomes SET result=? WHERE turn_id=?", (json.dumps(core), writer.id))
        assert provider_outcomes_in(db, writer.id, attempt_sequence=at, step=0) == core


async def test_provider_latency_keeps_fallbacks_http_retries_and_gaps_scoped(tmp_path):
    from wairu.sessions.provider_latency import provider_latency_profile, provider_latency_rows
    from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in

    journal = SessionJournal(tmp_path / "journal")
    writer = JournalWriter(journal, str(tmp_path), "operator", "coding")
    await writer.record("open", "turn.opened", {})
    ms = 1_000_000
    resolved = {"phase": "resolved", "elapsed_ns": 0}
    entering = {"phase": "adapter_entered", "elapsed_ns": 3 * ms}
    response = {"instance": "primary", "model": "team/chess", "outcome": "failed", "duration_ns": 63 * ms,
                "phases": [resolved, entering, {"phase": "finished", "elapsed_ns": 63 * ms}],
                "dispatch_timing": {"resolved_ns": 7 * ms, "adapter_entered_ns": 10 * ms},
                "client_timing": {"queue_wait": {"state": "admitted", "queued_ns": 8 * ms, "end_ns": 9 * ms},
                                  "first_payload": {"at_ns": 51 * ms, "kinds": ["reasoning"]}},
                "stream_activity": {"chunks": 1, "reasoning_chunks": 1, "text_chunks": 0,
                                    "tool_call_chunks": 0, "usage_chunks": 0, "latest_payload": "reasoning"},
                "http": {"state": "observed", "missing": 1, "limited": True, "exchanges": [
                    {"exchange": 1, "outcome": "eof", "status_code": 429, "duration_ns": 20 * ms},
                    {"exchange": 2, "outcome": "unconfirmed", "status_code": 200},
                ]}, "http_transfers": [
                    {"exchange": 1, "headers_after_request_ns": 15 * ms},
                    {"exchange": 2, "headers_after_request_ns": 4 * ms, "body_sample_after_request_ns": 5 * ms},
                ]}
    second = {"instance": "fallback", "model": "team/chess", "outcome": "returned", "duration_ns": 73 * ms,
              "phases": [resolved, entering, {"phase": "sdk_entered", "elapsed_ns": 9 * ms},
                         {"phase": "finished", "elapsed_ns": 73 * ms}],
              "budget_admission": {"state": "admitted", "elapsed_ns": 4 * ms},
              "dispatch_timing": {"resolved_ns": 76 * ms, "adapter_entered_ns": 79 * ms},
              "stream_drain": {"at_ns": 120 * ms, "finish_ns": 149 * ms},
              "http": {"state": "observed", "missing": 0, "limited": False, "exchanges": [
                  {"exchange": 1, "outcome": "eof", "status_code": 200, "duration_ns": 35 * ms},
              ]}, "http_transfers": [
                  {"exchange": 1, "headers_after_request_ns": 8 * ms, "body_sample_after_request_ns": 10 * ms},
              ]}
    pending = {"instance": "primary", "model": "team/chess", "outcome": "unconfirmed", "phases": [resolved],
               "dispatch_timing": {"resolved_ns": 0}}
    clipped = {"instance": "older", "model": "team/chess", "outcome": "failed", "phases": [
        resolved, {"phase": "finished", "elapsed_ns": 1},
    ], "duration_ns": 1, "dispatch_timing": {"resolved_ns": 200 * ms}}
    requests = []
    for step, (observed, routes) in enumerate(((2, [response, second]), (1, [pending]), (9, [clipped] * 8), (0, []))):
        at = await writer.record(str(step), "attempt.started", {"step": step})
        requests.append({"request_sequence": at, "step": step})
        if observed:
            _record(journal, writer.workspace, writer.id, at, {
                "attempt_sequence": at, "step": step, "observed_routes": observed, "routes": routes,
            })

    with journal.transaction() as db:
        profile = provider_latency_profile(requests, provider_outcomes_for_turn_in(db, writer.id))
    assert profile["coverage"] == dict(requests=4, requests_with_routes=3, observed_routes=12, retained_routes=11,
                                       routes_with_http_observations=2, observed_http_exchanges=3,
                                       http_observation_gaps=1, routes_with_http_limit=1)
    stages = profile["stages"]
    assert stages["budget_admission"]["p50_ns"] == 4 * ms
    assert stages["budget_admission"]["measured"] == 1
    assert stages["budget_admission"]["longest"]["admission"] == "admitted"
    assert stages["adapter_to_stream_drain"]["p50_ns"] == 41 * ms
    assert stages["stream_drain_to_finish"]["p95_ns"] == 29 * ms
    assert stages["stream_drain_to_finish"]["measured"] == 1
    opening = stages["dispatch_to_first_resolution"]
    assert (opening["measured"], opening["possible"], opening["p50_ns"], opening["p95_ns"]) == (2, 4, 0, 7 * ms)
    assert opening["longest"]["request_sequence"] == 2 and opening["longest"]["route_position"] == 1
    adapter = stages["adapter_to_finish"]
    assert (adapter["measured"], adapter["possible"]) == (2, 12)
    assert adapter["longest"]["instance"] == "fallback" and adapter["p95_ns"] == 70 * ms
    wait = stages["route_queue_to_admission"]
    assert wait["measured"] == 1 and wait["p95_ns"] == ms
    assert stages["route_queue_to_exit"]["measured"] == 0
    payload = stages["adapter_to_first_payload"]
    assert payload["measured"] == 1 and payload["p95_ns"] == 41 * ms
    assert payload["longest"]["payload_kinds"] == ["reasoning"]
    headers = stages["http_to_headers"]
    assert headers["longest"]["status_code"] == 429 and headers["longest"]["exchange"] == 1
    assert (headers["measured"], headers["p50_ns"]) == (3, 8 * ms)
    body = stages["body_sample_to_end"]
    assert (body["measured"], body["possible"], body["p95_ns"]) == (1, 3, 25 * ms)
    assert body["longest"]["route_position"] == 2 and body["longest"]["http_outcome"] == "eof"
    rows = dict(provider_latency_rows(profile))
    assert "missing HTTP observations" in rows["Provider timing coverage"]
    assert rows["HTTP first observed body sample to end"].endswith("at request #2 route 2 exchange #1")


def test_coordination_timing_keeps_omitted_routes_and_open_waits_out_of_distributions():
    from wairu.sessions.provider_latency import coordination_provider_latency

    resolved = {"phase": "resolved", "elapsed_ns": 0}
    base = {"instance": "lab", "model": "text", "outcome": "unconfirmed", "phases": [resolved],
            "dispatch_timing": {"resolved_ns": 8}}
    waiting = {**base, "client_timing": {"queue_wait": {"state": "queued", "queued_ns": 10}}}
    peer = {**base, "instance": "other", "client_timing": {
        "queue_wait": {"state": "ended", "queued_ns": 10, "end_ns": 90},
    }}
    report = coordination_provider_latency([
        ({"turn_id": "one", "request_sequence": 2}, {"routes": [waiting, peer], "observed_routes": 3}),
        ({"turn_id": "two", "request_sequence": 2}, {"routes": [waiting], "observed_routes": 1}),
        ({"turn_id": "three", "request_sequence": 2}, None),
    ])
    assert report["coverage"]["requests"] == 3 and report["coverage"]["requests_with_routes"] == 2
    assert report["coverage"]["observed_routes"] == 4 and report["coverage"]["retained_routes"] == 3
    assert report["queue_outcomes"] == {"queued": 2, "ended": 1}
    timing = report["stages"]
    assert timing["dispatch_to_first_resolution"]["longest"]["turn_id"] == "two"
    assert timing["route_queue_to_admission"]["p95_ns"] is None
    assert timing["route_queue_to_exit"]["p50_ns"] == 80
    assert timing["route_queue_to_exit"]["longest"]["route_position"] == 2
    lab, other = report["by_route"]
    assert lab["coverage"]["requests"] == lab["coverage"]["observed_routes"] == 2
    assert other["coverage"]["requests"] == other["coverage"]["observed_routes"] == 1


async def test_prepared_comparison_uses_the_adjacent_request_and_matching_route(tmp_path):
    from wairu.sessions.recorded_provider import provider_activity_in

    writer = JournalWriter(SessionJournal(tmp_path / "journal"), str(tmp_path), "operator", "coding")
    await writer.record("open", "turn.opened", {})
    route = {"instance": "fixture", "model": "model", "outcome": "unconfirmed"}

    async def record(step, observation=None):
        sequence = await writer.record(f"step-{step}", "attempt.started", {"step": step})
        if observation:
            _record(writer.journal, writer.workspace, writer.id, sequence, {
                "attempt_sequence": sequence, "step": step, "observed_routes": 1, "routes": [observation],
            })
        with writer.journal.transaction() as db:
            return sequence, provider_activity_in(db, writer.id, attempt_sequence=sequence, step=step)

    _, first = await record(0, {**route, "prepared_context": {"messages": 3}})
    assert "context_change" not in first
    missing, _ = await record(1)
    before, after_gap = await record(2, {**route, "prepared_context": {"messages": 7, "tools": 2}})
    assert after_gap["context_change"] == {"from_request": missing, "state": "unavailable"}
    latest, compared = await record(3, {**route, "prepared_context": {"messages": 6, "estimated_input_tokens": 95}})
    assert compared["context_change"] == {
        "from_request": before, "state": "compared", "count_delta": {"messages": -1},
    }
    _, changed = await record(4, {**route, "model": "other", "prepared_context": {"messages": 8}})
    assert changed["context_change"] == {"from_request": latest, "state": "route_changed"}


async def test_cancellation_during_the_predecessor_read_leaves_no_live_observer(monkeypatch):
    from threading import Event

    from wairu.sessions import recorded_provider

    reading, release = Event(), Event()
    observers = []

    def hold_predecessor(writer, sequence):
        reading.set()
        release.wait(10)

    monkeypatch.setattr(recorded_provider, "_previous_prepared_request", hold_predecessor)

    async def dispatch():
        with recorded_provider.observe_request_activity(lambda *args: observers.append(args)):
            async with record_provider_outcomes(object(), 1, 9):
                pytest.fail("The cancelled request reached dispatch")

    running = asyncio.create_task(dispatch())
    try:
        assert await asyncio.to_thread(reading.wait, 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert not observers
    finally:
        release.set()


async def test_progress_burst_publishes_first_latest_and_final_snapshots(monkeypatch):
    from wairu.sessions import recorded_provider

    loop = asyncio.get_running_loop()
    received = asyncio.Event()
    writes = []

    def save(*args, **kwargs):
        result = args[-1]
        if transfers := result["routes"][-1].get("http_transfers"):
            if (size := transfers[0].get("response_bytes")) is not None:
                writes.append(size)
                if size == 240:
                    loop.call_soon_threadsafe(received.set)

    monkeypatch.setattr(recorded_provider, "_record", save)
    writer = SimpleNamespace(journal=None, workspace="/fixture", id="a" * 32, category="coding")
    common = {"request_id": "b" * 32, "attempt_id": "c" * 32, "dropped_before": 0}
    async with record_provider_outcomes(writer, 0, 2) as observer:
        for index, phase in enumerate(("resolved", "adapter_entered"), 1):
            observer.observe(SimpleNamespace(
                **common, sequence=index, elapsed_ns=index, ordinal=1, provider="fixture", model="model",
                phase=phase, streaming=True, http_observation="enabled" if index == 2 else None,
            ))
        observer.observe_http(SimpleNamespace(**common, sequence=1, elapsed_ns=3, exchange=1,
                                              phase="request", byte_count=36, fragments=1))
        for fragment in range(1, 25):
            observer.observe_http(SimpleNamespace(
                **common, sequence=fragment + 1, elapsed_ns=fragment + 3, exchange=1,
                phase="progress", byte_count=fragment * 10, fragments=fragment,
            ))
        await asyncio.wait_for(received.wait(), 5)
        assert writes == [10, 240]
    assert writes == [10, 240, 240]


def test_late_http_progress_advances_only_the_bound_open_exchange():
    from wairu.sessions.recorded_provider import ProviderObservation, provider_activity_fields

    publications = []
    observation = ProviderObservation(lambda summary, *, progress: publications.append(summary))
    origin = {"request_id": "b" * 32, "attempt_id": "c" * 32, "dropped_before": 0}
    for sequence, phase in enumerate(("resolved", "adapter_entered"), 1):
        observation.observe(SimpleNamespace(
            **origin, sequence=sequence, elapsed_ns=sequence, ordinal=1, provider="fixture", model="model",
            phase=phase, streaming=True, http_observation="enabled" if sequence == 2 else None,
        ))
    for sequence, phase, fields in (
        (1, "request", {"byte_count": 12, "fragments": 1}),
        (2, "headers", {"status_code": 200, "response_mode": "raw_stream"}),
        (3, "progress", {"byte_count": 240, "fragments": 24}),
    ):
        observation.observe_http(SimpleNamespace(**origin, sequence=sequence, elapsed_ns=sequence + 10,
                                                phase=phase, exchange=1, **fields))
    progress = {"request_id": origin["request_id"], "attempt_id": origin["attempt_id"], "exchange": 1,
                "elapsed_ns": 80, "byte_count": 4096, "fragments": 400}
    previous = len(publications)
    observation.observe_response_progress(SimpleNamespace(**{**progress, "attempt_id": "d" * 32}))
    observation.observe_response_progress(SimpleNamespace(**{**progress, "byte_count": 239}))
    assert len(publications) == previous
    observation.observe_response_progress(SimpleNamespace(**progress))
    transfer = provider_activity_fields(publications[-1])["http_transfer"]
    assert transfer["response_bytes"] == 4096 and transfer["response_fragments"] == 400
    assert transfer["body_sample_after_request_ns"] == 2
    observation.observe_http(SimpleNamespace(
        **origin, sequence=4, elapsed_ns=100, exchange=1, phase="end", byte_count=4100, fragments=401, outcome="eof",
    ))
    previous = len(publications)
    observation.observe_response_progress(SimpleNamespace(**{**progress, "fragments": 900}))
    assert len(publications) == previous
    assert provider_activity_fields(publications[-1])["http_transfer"]["response_bytes"] == 4100


def test_stream_drain_publishes_without_new_chunks_and_keeps_its_original_time(monkeypatch):
    from importlib.util import find_spec

    from wairu.sessions import recorded_provider

    published = []
    observation = recorded_provider.ProviderObservation(
        lambda summary, *, progress: published.append((summary, progress)), started_ns=0,
    )
    clock = 10
    monkeypatch.setattr(recorded_provider, "monotonic_ns", lambda: clock)
    origin = {"request_id": "b" * 32, "attempt_id": "c" * 32}
    route = {**origin, "ordinal": 1, "provider": "fixture", "model": "model", "streaming": True, "dropped_before": 0}
    observation.observe(SimpleNamespace(**route, sequence=1, elapsed_ns=0, phase="resolved"))
    clock = 20
    observation.observe(SimpleNamespace(**route, sequence=2, elapsed_ns=10, phase="adapter_entered"))
    sample = {**origin, "reasoning_chunks": 0, "text_chunks": 1, "tool_call_chunks": 0, "usage_chunks": 0,
              "chunks": 1, "latest_payload": "text"}
    clock = 30
    observation.observe_stream_activity(SimpleNamespace(**sample))
    clock = 40
    observation.observe_stream_activity(SimpleNamespace(**{**sample, "attempt_id": "d" * 32}, drained=True))
    assert "stream_drain" not in published[-1][0]["routes"][0]
    observation.observe_stream_activity(SimpleNamespace(**sample, drained=True))
    live, progress = published[-1]
    fields = recorded_provider.provider_activity_fields(live)
    assert progress is False and fields["stream_drain"] == {"at_ns": 40}
    assert recorded_provider.live_model_activity(fields) == "settling_reply"
    if find_spec("avui") is not None:
        from wairu.tui.avui_app import _ModelRequest

        request = _ModelRequest(step=0, sequence=2, started_ns=0)
        request.observe(live)
        assert "Provider stream drained · settling reply" in request.label()

    clock = 50
    observation.observe_stream_activity(SimpleNamespace(**{**sample, "chunks": 2, "usage_chunks": 1}, drained=True))
    clock = 90
    observation.observe(SimpleNamespace(**route, sequence=3, elapsed_ns=80, phase="finished", outcome="returned"))
    [finished] = published[-1][0]["routes"]
    assert finished["stream_drain"] == {"at_ns": 40, "finish_ns": 90}
    assert finished["stream_activity"]["usage_chunks"] == 1
    assert fields["stream_drain"] == {"at_ns": 40}


def test_input_comparison_uses_only_the_successful_native_exchange():
    from wairu.sessions.recorded_provider import compare_input_tokens, format_input_comparison

    usage = {"configured_instance": "route", "model": "fixture", "prompt_tokens": 200}
    failed = {"exchange": 1, "outcome": "closed", "status_code": 429}
    completed = {"exchange": 2, "outcome": "eof", "status_code": 200}
    wire = {"state": "observed", "missing": 0, "limited": False, "exchanges": [failed, completed]}
    native = {"version": 1, "exchange": 2, "input_bytes": 200, "input_tokens": 50}
    route = {"instance": "route", "model": "fixture", "outcome": "returned", "http": wire, "native_input": native}
    rejected_route = {**route, "instance": "fallback", "outcome": "error"}
    request = {"routes": [rejected_route, route]}
    pair = compare_input_tokens(request, usage)
    assert pair == {"exchange": 2, "input_bytes": 200, "estimated_input_tokens": 50, "reported_input_tokens": 200}
    assert "(4.00×)" in format_input_comparison(pair)
    assert compare_input_tokens(request, {**usage, "configured_instance": "fallback"}) is None
    assert compare_input_tokens({"routes": [route, rejected_route]}, usage) is None
    assert compare_input_tokens({"routes": [{**route, "native_input": {**native, "exchange": 1}}]}, usage) is None
    ambiguous = {**wire, "exchanges": [{**failed, "status_code": 200}, completed]}
    assert compare_input_tokens({"routes": [{**route, "http": ambiguous}]}, usage) is None
