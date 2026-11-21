"""Admission is atomic across operator processes, even after unclean shutdown."""

import multiprocessing as mp
import signal
from dataclasses import dataclass

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger, usd_limit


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
            "Shared budget has insufficient unreserved funds",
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
    with pytest.raises(ValueError, match="insufficient"):
        s.reserve(b, "seat", "4", Quote(), dispatch=True)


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
