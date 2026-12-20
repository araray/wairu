"""Admission is atomic across operator processes, even after unclean shutdown."""

import asyncio
import multiprocessing as mp
import signal
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger, batch_card_settlements, budget_denial, usd_limit, valid_budget_denial


@dataclass(frozen=True)
class Quote:
    model: str = "example"
    input_limit: int = 10
    output_limit: int = 5
    input_nusd: int = 2
    output_nusd: int = 3

    @property
    def ceiling_nusd(self):
        return 35


def ledger(path):
    return BudgetLedger(SessionJournal(path), "workspace")


async def test_ready_swarm_admissions_wait_for_commit_and_rollback_denials(tmp_path, monkeypatch):
    store = ledger(tmp_path)
    journal = store.journal
    quote = Quote()
    budget = store.create(2 * quote.ceiling_nusd, quote.output_limit)
    with journal.transaction(write=True) as db:
        db.execute("CREATE TABLE budget_fence (member INTEGER)")

    def bind(member):
        return store.bind(budget, f"swarm/branch-{member}/member/1",
                          check_admission=lambda db: db.execute("INSERT INTO budget_fence VALUES (?)", (member,)))

    guards = [bind(member) for member in range(3)]
    attempts = [f"attempt-{member}" for member in range(3)]
    original = journal.transaction
    finished_sql, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    commits = []

    @contextmanager
    def observe_transaction(**options):
        write = options.get("write", False)
        with original(**options) as db:
            yield db
            if write:
                loop.call_soon_threadsafe(finished_sql.set)
                assert release.wait(20)
        if write:
            commits.append(None)

    async def admit(guard, attempt):
        with batch_card_settlements(journal, 8):
            await guard.admit(attempt, quote)

    monkeypatch.setattr(journal, "transaction", observe_transaction)
    with batch_card_settlements(journal, 8):
        tasks = [asyncio.create_task(admit(guard, attempt)) for guard, attempt in zip(guards, attempts, strict=True)]
        try:
            await asyncio.wait_for(finished_sql.wait(), 20)
            assert not any(task.done() for task in tasks)
            assert store.status(budget)["held"] == 0
            tasks[0].cancel("worker stopped before dispatch")
        finally:
            release.set()
            await asyncio.wait(tasks)

    with pytest.raises(asyncio.CancelledError, match="worker stopped before dispatch"):
        tasks[0].result()
    assert tasks[1].result() is None
    with pytest.raises(ValueError, match="insufficient unreserved funds"):
        tasks[2].result()
    assert len(commits) == 1
    status = store.status(budget, attempts=True)
    assert [(row["id"], row["state"]) for row in status["attempts"]] == [(key, "started") for key in attempts[:2]]
    assert status["held"] == 2 * quote.ceiling_nusd
    with journal.transaction() as db:
        assert [row[0] for row in db.execute("SELECT member FROM budget_fence ORDER BY member")] == [0, 1]


@pytest.mark.parametrize("wait", [None, 3, 15], ids=["no-timeout", "fixed-wait", "default-budget-wait"])
async def test_ready_card_settlements_share_commits_without_losing_retained_replies(tmp_path, monkeypatch, wait):
    store = ledger(tmp_path)
    journal = store.journal
    budget = store.create(105, 5, settlement_wait_seconds=wait)
    quote = Quote()
    guards = [store.bind(budget, f"swarm/batch/generation/1/member/{member}") for member in (1, 2, 3)]
    keys = ("first", "second", "third")
    for guard, key in zip(guards, keys, strict=True):
        await guard.admit(key, quote)

    usage = {"prompt_tokens": 4, "completion_tokens": 2}
    drafts = [{"version": 1, "attempt": key, "key": key, "quote": asdict(quote), "usage": usage} for key in keys]

    async def stage(guard, key, draft):
        with batch_card_settlements(journal, 8):
            assert await guard.stage_card_native_completion(key, draft) is True
        assert await guard.read_card_native_completion([key]) == (draft, False)

    async def settle(guard, key, draft):
        with batch_card_settlements(journal, 8):
            await guard.finish(key, usage=usage, model=quote.model)
        assert await guard.read_card_native_completion([key]) == (draft, True)

    original = journal.transaction
    settlements = []
    staged = []

    @contextmanager
    def count_settlements(**options):
        statements = []
        with original(**options) as db:
            if options.get("write"):
                db.set_trace_callback(statements.append)
            try:
                yield db
            finally:
                if options.get("write"):
                    db.set_trace_callback(None)
        if count := sum(sql.startswith("UPDATE spend_attempts SET state=") for sql in statements):
            settlements.append((count, options["timeout"]))
        if any(sql.startswith("INSERT INTO card_native_completions") for sql in statements):
            staged.append(options["timeout"])

    monkeypatch.setattr(journal, "transaction", count_settlements)
    async with journal.retain_wal():
        with batch_card_settlements(journal, 8):
            await asyncio.gather(*(stage(guard, key, draft) for guard, key, draft in zip(guards, keys, drafts, strict=True)))
            results = await asyncio.gather(
                settle(guards[0], keys[0], drafts[0]),
                guards[2].finish(keys[2], usage=usage, model="wrong-model"),
                settle(guards[1], keys[1], drafts[1]),
                return_exceptions=True,
            )
            assert results[0] is results[2] is None
            assert isinstance(results[1], ValueError) and str(results[1]) == "Invalid provider usage receipt"
            assert settlements == [(2, wait)]
            assert staged and all(timeout == wait for timeout in staged)
            await asyncio.gather(*(guard.discard_card_native_completion(key) for guard, key in zip(guards, keys, strict=True)))
            assert await guards[0].read_card_native_completion([keys[0]]) is None
            assert await guards[1].read_card_native_completion([keys[1]]) is None
            assert await guards[2].read_card_native_completion([keys[2]]) == (drafts[2], False)
    balance = store.status(budget)
    assert balance["settled"] == 28 and balance["held"] == 35


async def test_ready_card_settlements_keep_different_waits_in_separate_transactions(tmp_path, monkeypatch):
    store = ledger(tmp_path)
    journal = store.journal
    quote = Quote()
    usage = {"prompt_tokens": 4, "completion_tokens": 2}
    waits = (3, 15)
    budgets = [store.create(70, 5, settlement_wait_seconds=wait) for wait in waits]
    guards = [store.bind(budget, f"swarm/batch/member/{member}") for member in (1, 2) for budget in budgets]
    for index, guard in enumerate(guards):
        await guard.admit(f"attempt-{index}", quote)

    original = journal.write_receipts
    groups = []

    @contextmanager
    def observe_commit(*, timeout=None, reuse_with_timeout=False):
        with original(timeout=timeout, reuse_with_timeout=reuse_with_timeout) as db:
            yield db
            settled = db.execute("SELECT count(*) FROM spend_attempts WHERE state='settled'").fetchone()[0]
        groups.append((timeout, settled))

    monkeypatch.setattr(journal, "write_receipts", observe_commit)
    with batch_card_settlements(journal, 8):
        await asyncio.gather(*(guard.finish(f"attempt-{index}", usage=usage, model=quote.model)
                               for index, guard in enumerate(guards)))

    assert [settled for _, settled in groups] == [2, 4]
    assert sorted(timeout for timeout, _ in groups) == list(waits)
    for budget in budgets:
        balance = store.status(budget)
        assert balance["settled"] == 28 and balance["held"] == 0


async def test_cancelled_card_staging_still_retains_the_verified_reply(tmp_path, monkeypatch):
    store = ledger(tmp_path)
    quote = Quote()
    budget = store.create(35, 5)
    guard = store.bind(budget, "swarm/batch/generation/1/member/1")
    await guard.admit("attempt", quote)
    draft = {"version": 1, "attempt": "attempt", "key": "request", "quote": asdict(quote)}
    encode = store._encode_card_native_completion
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    proceed = threading.Event()

    def hold_encoding(*args):
        loop.call_soon_threadsafe(started.set)
        assert proceed.wait(5)
        return encode(*args)

    monkeypatch.setattr(store, "_encode_card_native_completion", hold_encoding)
    with batch_card_settlements(store.journal, 8):
        request = asyncio.create_task(guard.stage_card_native_completion("attempt", draft))
        try:
            await asyncio.wait_for(started.wait(), 5)
            request.cancel()
        finally:
            proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert await guard.read_card_native_completion(["attempt"]) == (draft, False)


def contend(path, budget, attempt, start, results):
    start.wait(15)
    try:
        ledger(path).reserve(budget, "worker", attempt, Quote(), dispatch=True)
    except ValueError as exc:
        results.put((attempt, str(exc)))
        return
    results.put((attempt, "started"))
    signal.pause()


def test_one_winner_after_process_death(tmp_path):
    store = ledger(tmp_path)
    budget = store.create(35, 5)
    ctx = mp.get_context("spawn")
    start, results = ctx.Event(), ctx.Queue()
    processes = [
        ctx.Process(target=contend, args=(tmp_path, budget, str(i), start, results))
        for i in range(2)
    ]
    for p in processes:
        p.start()
    try:
        start.set()
        outcomes = dict(results.get(timeout=20) for _ in processes)
        assert sorted(outcomes.values()) == [
            "Shared budget has insufficient unreserved funds. This request needs $0.000000035 reserved. "
            "$0 available, $0.000000035 held, $0 settled, $0.000000035 total limit.",
            "started",
        ]
        winner = next(key for key, value in outcomes.items() if value == "started")
        processes[int(winner)].kill()
        processes[int(winner)].join(5)
        recovered = ledger(tmp_path)
        assert recovered.status(budget)["held"] == 35
        with pytest.raises(ValueError, match="already admitted"):
            recovered.reserve(budget, "worker", winner, Quote(), dispatch=True)
        with pytest.raises(ValueError, match="unstarted"):
            recovered.transition_reserved(budget, "worker", winner, release=True)
        with pytest.raises(ValueError, match="insufficient"):
            recovered.reserve(budget, "operator-retry", "fresh", Quote(), dispatch=True)
    finally:
        for p in processes:
            if p.is_alive():
                p.kill()
            p.join(5)


@pytest.mark.parametrize("outcome", ["settled", "settled-item", "reconciled", "unknown", "cancelled"])
async def test_spend_admission_only_waits_for_live_peer_holds(tmp_path, outcome):
    item = outcome == "settled-item"
    store = BudgetLedger(SessionJournal(tmp_path), "workspace", owner_limit=("seat/", 40) if item else None,
                         wait_for_peer_reservations=True)
    budget = store.create(100 if item else 40, 5)
    first, second = (store.bind(budget, f"seat/{name}", attempt_limit=1) for name in ("one", "two"))
    await first.admit("first", Quote())
    pending = asyncio.create_task(second.admit("second", Quote()))
    try:
        async with asyncio.timeout(5):
            while not second.reservation_waits and not pending.done():
                await asyncio.sleep(0.01)
        assert second.reservation_waits == 1 and not pending.done()
        assert store.attempt_state(budget, second.owner, "second") is None
        assert store.status(budget)["held"] == 35
        if outcome == "cancelled":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        usage = None if outcome == "unknown" else {"prompt_tokens": 0, "completion_tokens": 1}
        if outcome == "reconciled":
            await asyncio.to_thread(store.finish, budget, first.owner, "first", usage, "example")
            first.retire_peer_reservations()
        else:
            await first.finish("first", usage=usage, model="example" if usage else None)
        if outcome == "unknown":
            with pytest.raises(ValueError, match="insufficient unreserved funds"):
                await asyncio.wait_for(pending, 5)
            assert store.status(budget)["held"] == 35
            third = store.bind(budget, "seat/three")
            with pytest.raises(ValueError, match="insufficient unreserved funds"):
                await asyncio.wait_for(third.admit("third", Quote()), 5)
            assert third.reservation_waits == 0
        elif outcome != "cancelled":
            await asyncio.wait_for(pending, 5)
            assert second.admissions == 1 and store.status(budget)["held"] == 35
            await second.finish("second", usage=usage, model="example")
        balance = store.status(budget, attempts=True)
        states = {row["id"]: row["state"] for row in balance["attempts"]}
        expected = {"first": "unknown" if outcome == "unknown" else "settled"}
        if outcome not in {"unknown", "cancelled"}:
            expected["second"] = "settled"
        assert states == expected
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("stop", [False, True], ids=["pause-and-resume", "stop"])
async def test_peer_budget_wait_rechecks_dispatch_controls_before_charging(tmp_path, stop):
    import threading

    from wairu.sessions.spending import BudgetDispatchPaused
    from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch

    store = BudgetLedger(SessionJournal(tmp_path), "workspace", wait_for_peer_reservations=True)
    budget = store.create(40, 5)
    paused, observed = threading.Event(), threading.Event()

    def check(_db):
        if paused.is_set():
            observed.set()
            if stop:
                raise StopBeforeDispatch
            raise BudgetDispatchPaused

    first = store.bind(budget, "worker/one")
    second = store.bind(budget, "worker/two", check_admission=check)
    await first.admit("first", Quote())
    pending = asyncio.create_task(second.admit("second", Quote()))
    try:
        async with asyncio.timeout(5):
            while second.reservation_waits == 0:
                await asyncio.sleep(0.01)
        paused.set()
        usage = {"prompt_tokens": 0, "completion_tokens": 1}
        await first.finish("first", usage=usage, model="example")
        assert await asyncio.to_thread(observed.wait, 5)
        assert store.attempt_state(budget, second.owner, "second") is None
        if stop:
            with pytest.raises(asyncio.CancelledError) as stopped:
                await pending
            assert stopped.value.args == (MEMBER_STOP,)
        else:
            assert not pending.done()
            paused.clear()
            await asyncio.wait_for(pending, 20)
            await second.finish("second", usage=usage, model="example")
        assert store.status(budget)["held"] == 0
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


async def test_budget_guard_cannot_wait_on_its_own_hold(tmp_path):
    store = BudgetLedger(SessionJournal(tmp_path), "workspace", wait_for_peer_reservations=True)
    budget = store.create(40, 5)
    guard = store.bind(budget, "worker/one")
    await guard.admit("first", Quote())
    with pytest.raises(ValueError, match="insufficient unreserved funds"):
        await asyncio.wait_for(guard.admit("second", Quote()), 5)
    assert guard.reservation_waits == 0 and store.attempt_state(budget, guard.owner, "second") is None


def test_request_dispatch_receipts_match_the_owner_or_its_nested_phases(tmp_path):
    store = ledger(tmp_path)
    budget = store.create(100, 5)
    phase = "council/run/revision/1/round/1/seat/review-more/phase/1/"
    store.reserve(budget, phase, "phase", Quote(), dispatch=True)
    store.finish(budget, phase, "phase", {"prompt_tokens": 0, "completion_tokens": 1}, "example")
    with store.journal.transaction() as db:
        root = "council/run/revision/1/round/1/seat/"
        assert store.has_request_attempts_in(db, budget, root + "review-more")
        assert not store.has_request_attempts_in(db, budget, root + "review")
        assert not store.has_request_attempts_in(db, budget, root + "review-more/attempt/2")


def test_workspace_wait_requires_an_unsent_request_and_remaining_item_funds(tmp_path):
    store = ledger(tmp_path)
    budget = store.create(40, 5)
    item = BudgetLedger(store.journal, store.workspace, owner_limit=("council/", 65))
    store.reserve(budget, "council/first/phase/1", "paid", Quote(), dispatch=True)
    with pytest.raises(ValueError) as refusal:
        store.reserve(budget, "council/second", "unsent", Quote(), dispatch=True)
    denial = budget_denial(refusal.value)
    with store.journal.transaction() as db:
        assert store.can_wait_unadmitted_in(db, budget, "council/second", denial)
        assert not store.can_wait_unadmitted_in(db, budget, "council/first", denial)
        assert not item.can_wait_unadmitted_in(db, budget, "council/second", denial)


def test_workspace_wait_for_an_exact_model_resend_counts_the_original_hold(tmp_path):
    store = ledger(tmp_path)
    owner = "workflow/run/item"
    budget = store.create(40, 5)
    store.reserve(budget, owner, "original", Quote(), dispatch=True)
    with pytest.raises(ValueError) as refusal:
        store.reserve(budget, owner, "replacement", Quote(), dispatch=True)
    denial = budget_denial(refusal.value)

    fits = BudgetLedger(store.journal, store.workspace, owner_limit=(owner, 70))
    short = BudgetLedger(store.journal, store.workspace, owner_limit=(owner, 69))
    with store.journal.transaction() as db:
        assert fits.can_wait_unadmitted_in(db, budget, owner, denial, attempt="replacement")
        assert not fits.can_wait_unadmitted_in(db, budget, owner, denial, attempt="original")
        assert not short.can_wait_unadmitted_in(db, budget, owner, denial, attempt="replacement")


def test_saved_pool_ballot_must_match_the_charged_offer():
    from wairu.sessions.council_text_recovery import _check_reply

    def offer(instance, revision):
        return {"provider": "deepseek", "instance": instance, "model": "example",
                "destination_revision": revision,
                "quote": {"provider": "deepseek", "configured_instance": instance, "model": "example",
                          "price_revision": "published", "input_limit": 10, "output_limit": 5,
                          "input_nusd": 2, "output_nusd": 3}}

    primary, fallback = offer("primary", "a" * 64), offer("fallback", "b" * 64)
    seat = {"pool_name": "review", "pool": {"name": "review", "policy": "fixed", "offers": [primary, fallback]}}
    quote = {**fallback["quote"], "output_limit": 3}
    proof = {"destination_revision": fallback["destination_revision"], "model": "example",
             "text": "A verified ballot", "finish_reason": "stop", "prompt_tokens": 4, "completion_tokens": 2}
    assert _check_reply(proof, quote, seat) == fallback
    with pytest.raises(ValueError, match="destination and tariff"):
        _check_reply(proof, primary["quote"], seat)
    with pytest.raises(ValueError, match="recorded pool tariff"):
        _check_reply(proof, {**quote, "price_revision": "changed"}, seat)
    with pytest.raises(ValueError, match="recorded pool tariff"):
        _check_reply(proof, {**quote, "output_limit": 6}, seat)


def test_pool_settlement_accepts_a_tighter_openai_input_quote_only():
    from wairu.sessions.spending import require_pool_quote

    offer = {"provider": "openai", "configured_instance": "reasoning", "model": "example",
             "price_revision": "published", "input_limit": 400_000, "output_limit": 1200,
             "input_nusd": 2000, "output_nusd": 3000}
    actual = {**offer, "input_limit": 2048, "output_limit": 1000}
    require_pool_quote(actual, offer)
    for change in ({"input_limit": True}, {"input_limit": 0}, {"input_limit": 400_001}, {"input_nusd": 1000}):
        with pytest.raises(ValueError, match="recorded pool tariff"):
            require_pool_quote({**actual, **change}, offer)
    with pytest.raises(ValueError, match="recorded pool tariff"):
        require_pool_quote({**actual, "provider": "deepseek"}, {**offer, "provider": "deepseek"})


async def test_confirmed_settlement_wait_survives_a_journal_reopen(tmp_path, monkeypatch):
    from wairu.sessions import journal as journal_module

    store = ledger(tmp_path)
    legacy = store.create(100, 5, settlement_wait_seconds=0)
    configured = store.create(100, 5, settlement_wait_seconds=5)
    store = ledger(tmp_path)
    old_guard, guard = (store.bind(budget, "seat") for budget in (legacy, configured))
    for admission in (old_guard, guard):
        await admission.admit("attempt", Quote())
    assert "settlement_wait_seconds" not in store.status(legacy)
    assert store.status(configured)["settlement_wait_seconds"] == 5
    monkeypatch.setattr(journal_module, "_DEFAULT_WRITE_TIMEOUT", 0.15)
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    lock = sqlite3.connect(store.journal.path, isolation_level=None)
    try:
        lock.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError) as failure:
            await old_guard.finish("attempt", usage=usage, model="example")
        assert failure.value.sqlite_errorname == "SQLITE_BUSY"
        pending = asyncio.create_task(guard.finish("attempt", usage=usage, model="example"))
        try:
            await asyncio.sleep(0.4)
            assert not pending.done()
        finally:
            lock.execute("ROLLBACK")
            await pending
    finally:
        lock.close()
    await guard.finish("attempt", usage=usage, model="example")
    assert store.status(configured)["settled"] == 7 and store.status(configured)["held"] == 0
    assert store.attempt_state(legacy, "seat", "attempt") == "started"


@pytest.mark.parametrize("managed", [False, True], ids=["native", "managed-openrouter"])
@pytest.mark.parametrize("settlement_wait", [None, 15], ids=["journal-timeout", "budget-timeout"])
async def test_accounting_can_settle_when_only_the_retained_writer_is_available(
    tmp_path, monkeypatch, managed, settlement_wait,
):
    from decimal import Decimal

    from llmcore.providers.openrouter_generation import OpenRouterGenerationUsage
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote

    from wairu.sessions.journal import JournalWriter

    store = ledger(tmp_path)
    budget = store.create(100, 5, settlement_wait_seconds=settlement_wait)
    guard = store.bind(budget, "seat")
    quote = Quote()
    generation = "gen-settlement-test"
    if managed:
        quote = OpenRouterTextQuote(provider="openrouter", configured_instance="router", model="fixture/model",
                                   price_revision="a" * 64, input_limit=10, output_limit=5, input_nusd=2,
                                   output_nusd=3, endpoint="fixture/fp4", serving_provider="Fixture FP4")
    await guard.admit("attempt", quote)

    writer = JournalWriter(store.journal, "workspace", "owner", "coding")
    acquire = store.journal._acquire_write_transaction
    used = []

    def require_warm_writer(timeout, *, connection=None, **kwargs):
        if connection is None:
            raise sqlite3.OperationalError("Fixture prevents a fresh journal writer after dispatch")
        db = acquire(timeout, connection=connection, **kwargs)
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        used.append((db, timeout, kwargs["default_caller"]))
        return db

    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    options = {"usage": usage, "model": quote.model}
    with writer.claim():
        async with store.journal.retain_wal():
            await writer.record("request", "attempt.started", {})
            with monkeypatch.context() as fault:
                fault.setattr(store.journal, "_acquire_write_transaction", require_warm_writer)
                if managed:
                    await guard.bind_openrouter_generation("attempt", generation)
                    charge = OpenRouterGenerationUsage(
                        generation_id=generation, model=quote.model, provider_name=quote.serving_provider,
                        total_cost_usd=Decimal("0.000000007"), native_prompt_tokens=2, native_completion_tokens=1,
                        is_byok=False, cancelled=False,
                    )
                    options = {"usage": None, "model": None, "charge": charge}
                await guard.finish("attempt", **options)
                await guard.finish("attempt", **options)
                await writer.record("reply", "attempt.settled", {})
    assert len(used) == (4 if managed else 3)
    retained = used[0][0]
    assert all(db is retained for db, _, _ in used)
    for _, timeout, default_caller in used[-3:-1]:
        assert default_caller is (settlement_wait is None)
        if settlement_wait is not None:
            assert timeout == settlement_wait
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        retained.execute("SELECT 1")
    recovered = ledger(tmp_path)
    status = recovered.status(budget, attempts=True)
    [settlement] = status["attempts"]
    assert status["settled"] == 7 and status["held"] == 0
    assert settlement["state"] == "settled" and settlement["receipt"]["usage"] == usage
    if managed:
        assert recovered.openrouter_attempt(budget, "attempt")[1] is None


def test_receipt_idempotence_scope_and_overrun(tmp_path):
    s = ledger(tmp_path)
    b = s.create(100, 5)
    s.reserve(b, "seat", "1", Quote())
    s.reserve(b, "seat", "1", Quote())
    s.transition_reserved(b, "seat", "1", release=True)
    assert s.status(b)["available"] == 100
    s.reserve(b, "seat", "2", Quote(), dispatch=True)
    s.finish(b, "seat", "2", None, None)
    assert s.status(b)["held"] == 35
    counts = {"prompt_tokens": 2, "completion_tokens": 1}
    with pytest.raises(ValueError, match="matching within-budget settlement"):
        s.require_settled(b, "seat", "2", "example", counts)
    for _ in range(2):
        s.finish(b, "seat", "2", counts, "example")
    assert s.status(b)["available"] == 93
    s.require_settled(b, "seat", "2", "example", counts)
    with pytest.raises(ValueError, match="matching within-budget settlement"):
        s.require_settled(b, "other-seat", "2", "example", counts)
    with pytest.raises(ValueError, match="matching within-budget settlement"):
        s.require_settled(b, "seat", "2", "example", {**counts, "prompt_tokens": 1})
    with pytest.raises(ValueError, match="Conflicting"):
        s.finish(b, "seat", "2", {**counts, "prompt_tokens": 1}, "example")
    with pytest.raises(ValueError, match="Unknown budget"):
        BudgetLedger(s.journal, "elsewhere").bind(b, "seat")
    s.reserve(b, "seat", "3", Quote(), dispatch=True)
    s.finish(b, "seat", "3", {**counts, "completion_tokens": 6}, "example")
    assert s.status(b, attempts=True)["attempts"][-1]["state"] == "overrun"
    with pytest.raises(ValueError, match="matching within-budget settlement"):
        s.require_settled(b, "seat", "3", "example", {**counts, "completion_tokens": 6})
    assert s.status(b)["available"] == 0
    with pytest.raises(ValueError, match="earlier charge exceeded its quote"):
        s.reserve(b, "seat", "4", Quote(), dispatch=True)
    assert s.extend(b, 150)["available"] == 0
    with pytest.raises(ValueError, match="earlier charge exceeded its quote"):
        s.reserve(b, "seat", "4", Quote(), dispatch=True)


def test_budget_extension_preserves_held_attempts_and_only_records_each_increase_once(tmp_path):
    store = ledger(tmp_path)
    budget = store.create(60, 5, accounting_wait_seconds=20)
    store.reserve(budget, "worker", "original", Quote(), dispatch=True)
    store.finish(budget, "worker", "original", None, None)
    prior = store.status(budget, attempts=True, changes=True)
    assert prior["held"] == 35 and prior["changes"] == []
    with pytest.raises(ValueError, match="insufficient") as refusal:
        store.reserve(budget, "worker", "retry", Quote(), dispatch=True)
    wrapper = ValueError("Adapter rejected the reservation")
    wrapper.__cause__ = refusal.value
    denial = budget_denial(wrapper)
    assert denial == {
        "scope": "workspace", "required_nusd": 35, "available_nusd": 25,
        "held_nusd": 35, "settled_nusd": 0, "limit_nusd": 60,
    }
    assert valid_budget_denial(denial)
    assert not valid_budget_denial({**denial, "available_nusd": 35})
    assert budget_denial(ValueError(str(refusal.value))) is None

    with ThreadPoolExecutor(2) as pool:
        extensions = list(pool.map(lambda cap: ledger(tmp_path).extend(budget, cap), [85, 85]))

    reloaded = ledger(tmp_path)
    after = reloaded.status(budget, attempts=True, changes=True)
    [event] = after["changes"]
    assert {k: event[k] for k in ("seq", "previous_limit", "limit")} == {"seq": 1, "previous_limit": 60, "limit": 85}
    assert all(report["limit"] == 85 and report["changes"] == [event] for report in extensions)
    assert after["attempts"] == prior["attempts"]
    assert after["held"] == 35 and after["available"] == 50
    assert after["output_token_limit"] == 5 and after["accounting_wait_seconds"] == 20
    with pytest.raises(ValueError, match="current limit"):
        reloaded.extend(budget, 80)
    with pytest.raises(ValueError, match="Unknown budget"):
        BudgetLedger(store.journal, "elsewhere").extend(budget, 100)
    with pytest.raises(ValueError, match="operation-scoped"):
        BudgetLedger(store.journal, "workspace", owner_limit=("worker", 50)).extend(budget, 100)
    reloaded.reserve(budget, "worker", "retry", Quote(), dispatch=True)
    final = reloaded.status(budget, attempts=True, changes=True)
    assert final["attempts"][0] == prior["attempts"][0]
    assert final["held"] == 70 and final["available"] == 15


@pytest.mark.asyncio
async def test_council_output_extension_keeps_original_guards_and_spending(tmp_path):
    store = ledger(tmp_path)
    budget = store.create(105, 5)
    owner = "council/review/seat/reader"
    original = store.bind(budget, owner)
    await original.admit("original", Quote())
    await original.finish("original", usage=None, model=None)
    before = store.status(budget, attempts=True)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: ledger(tmp_path).extend(budget, council_output_limit=10), range(2)))
    assert results[0] == results[1]
    [change] = results[0]["changes"]
    assert (change["workload"], change["previous_output_token_limit"], change["output_token_limit"]) == ("council", 5, 10)
    with pytest.raises(ValueError, match="current limit"):
        store.extend(budget, 115, council_output_limit=9)
    with pytest.raises(ValueError, match="bound request"):
        await original.admit("too-large", Quote(output_limit=6))
    with pytest.raises(ValueError, match="output-token cap"):
        store.reserve(budget, "swarm/batch/member/1", "too-large", Quote(output_limit=6), dispatch=True)
    with pytest.raises(ValueError, match="recorded output-token cap"):
        store.bind(budget, owner, output_limit=11)
    after = store.status(budget, attempts=True)
    assert after["attempts"] == before["attempts"] and after["held"] == before["held"] == 35
    assert after["limit"] == before["limit"] == 105 and after["output_token_limit"] == 5
    assert store.bind(budget, owner, output_limit=5).output_limit == 5
    fresh = store.bind(budget, owner)
    assert fresh.output_limit == 10
    await fresh.admit("new-council", Quote(output_limit=10))
    assert store.status(budget)["held"] == 70


@pytest.mark.asyncio
async def test_spending_admission_waits_for_the_ledger_after_repeated_cancel(tmp_path, monkeypatch):
    store = ledger(tmp_path)
    budget = store.create(100, 5)
    guard = store.bind(budget, "seat")
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    reserve = store.reserve

    def delayed_reserve(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        reserve(*args, **kwargs)

    monkeypatch.setattr(store, "reserve", delayed_reserve)
    dispatch = asyncio.create_task(guard.admit("interrupted", Quote()))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        for reason in ("initial cancellation", "latest cancellation"):
            dispatch.cancel(reason)
            await asyncio.sleep(0)
            assert not dispatch.done()
        assert store.attempt_state(budget, "seat", "interrupted") is None
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError, match="latest cancellation"):
        await dispatch
    assert store.attempt_state(budget, "seat", "interrupted") == "started"


def test_coding_spend_joins_only_the_budget_at_the_recorded_turn_opening(tmp_path):
    s = ledger(tmp_path)
    first, second = s.create(500, 5), s.create(500, 5)

    def turn(identifier, budget, parent="owner", workspace="workspace", category="coding"):
        s.journal.append(workspace=workspace, parent=parent, stream=identifier, category=category,
                         expected_tail=0, command="open", kind="turn.opened", body={"budget_id": budget})
        return f"coding/{identifier}"

    old = turn("a" * 32, first)
    new = turn("b" * 32, second)
    other = turn("c" * 32, first, parent="other")
    worker = turn("d" * 32, first, category="swarm-turn")
    for budget, owner, attempt, dispatch in (
        (first, old, "settled", True), (first, old, "unknown", True),
        (second, new, "started", True), (second, new, "planned", False), (second, new, "released", False),
        (second, old, "wrong-budget", True), (first, other, "foreign-session", True),
        (first, worker, "worker", True), (first, f"handoff/{'a' * 32}", "handoff", True),
    ):
        s.reserve(budget, owner, attempt, Quote(), dispatch=dispatch)
    s.finish(first, old, "settled", {"prompt_tokens": 2, "completion_tokens": 1}, "example")
    s.finish(first, old, "unknown", None, None)
    s.transition_reserved(second, new, "released", release=True)

    report = s.coding_usage("owner")
    assert report["turns"] == 2 and report["attempts"] == 5
    assert report["held"] == 105 and report["settled"] == 7
    assert report["holds"] == {key: {"attempts": 1, "ceiling": 35} for key in ("reserved", "started", "unknown")}
    assert report["budgets"][first]["held"] == 35 and report["budgets"][second]["held"] == 70
    assert s.coding_usage("other")["attempts"] == 1 and s.coding_usage("missing") is None
    assert BudgetLedger(s.journal, "foreign").coding_usage("owner") is None
    assert s.status(first)["holds"] == {
        "reserved": {"attempts": 0, "ceiling": 0},
        "started": {"attempts": 3, "ceiling": 105},
        "unknown": {"attempts": 1, "ceiling": 35},
    }
    assert sum(row["ceiling"] for row in s.status(first)["holds"].values()) == s.status(first)["held"]


def test_usd_precision():
    assert usd_limit("0.000000001") == 1
    assert usd_limit("9223372036.854775807") == 2**63 - 1
    for bad in [
        "-1",
        "nan",
        "Infinity",
        "1.000000000000000000000000000000000000009",
        "1e-999999999",
        "9223372036.854775808",
    ]:
        with pytest.raises(ValueError):
            usd_limit(bad)


def test_guard_needs_explicit_support_on_usage_entrypoint():
    from wairu.sessions.spending import require_guarded_chat

    class LegacyMeter:
        async def chat(self, *, spend_guard):
            pass

        async def chat_with_usage(self, **kwargs):
            pass

    with pytest.raises(ValueError, match="lacks shared spending"):
        require_guarded_chat(LegacyMeter())
