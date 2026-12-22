"""Workspace-scoped SQLite reservations shared by council seats and swarm workers."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, InvalidOperation
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from wairu.sessions.journal import SessionJournal, UninitializedJournal, _is_contention, contract_digest, drain_write
from wairu.sessions.managed_accounting import (
    DEFAULT_ACCOUNTING_WAIT_SECONDS,
    LEGACY_ACCOUNTING_WAIT_SECONDS,
    MAX_ACCOUNTING_WAIT_SECONDS,
)

if TYPE_CHECKING:
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.swarm_routes import MemberRoute
    from wairu.sessions.swarm_scheduling import MemberSchedule

_MAX = 2**63 - 1
MAX_PENDING_NATIVE_REPLY_BYTES = 2 * 1024 * 1024
MAX_SETTLEMENT_WAIT_SECONDS = 900
DEFAULT_CARD_SETTLEMENT_BATCH_SIZE = 8
_HOLD_STATES = ("reserved", "started", "unknown")
BUDGET_CHANGES = "budget-changes"
BUDGET_ADMISSION_BUSY = "budget_admission_busy"
_RESERVATION_SCOPES = {"workspace": "Shared budget", "item": "Workflow item budget"}
_RESERVATION_AMOUNTS = ("required_nusd", "available_nusd", "held_nusd", "settled_nusd", "limit_nusd")
_OPENROUTER_ACCOUNTING: ContextVar[tuple[str, Callable | None, bool] | None] = ContextVar(
    "wairu_openrouter_accounting", default=None,
)
_CARD_SETTLEMENTS: ContextVar[_CardSettlementBatch | None] = ContextVar("swarm_card_settlements", default=None)
SPEND_WORKLOAD_LABELS = {
    "coding": "Coding turns",
    "darwin-parent": "Darwin parent turns",
    "swarm": "Swarm workers",
    "council": "Councils",
    "participant": "Conversation participants",
    "handoff": "Compaction",
    "btw": "Side questions",
    "prompt-prediction": "Prompt predictions",
    "session-title": "Conversation titles",
    "workflow": "Workflows",
    "tower-draft": "Tower drafts",
    "other": "Other attempts",
}


@contextmanager
def openrouter_accounting_scope(attempt, observer, *, defer=False):
    """Bind accounting options to one original reservation."""
    token = _OPENROUTER_ACCOUNTING.set((attempt, observer, defer))
    try:
        yield
    finally:
        _OPENROUTER_ACCOUNTING.reset(token)


@dataclass
class _CardSettlementBatch:
    journal: SessionJournal
    limit: int
    loop: asyncio.AbstractEventLoop
    writers: dict[int | None, Callable] = field(default_factory=dict)

    def writer(self, timeout: int | None):
        if timeout not in self.writers:
            self.writers[timeout] = self.journal.receipt_batch_writer(self.limit, timeout=timeout)
        return self.writers[timeout]


@contextmanager
def batch_card_settlements(journal: SessionJournal, limit: int):
    """Share ready card writes across a Swarm tree with the same batching policy."""
    batch = _CARD_SETTLEMENTS.get()
    if limit > 1:
        loop = asyncio.get_running_loop()
        if batch is not None and batch.journal is journal and batch.limit == limit and batch.loop is loop:
            yield
            return
        batch = _CardSettlementBatch(journal, limit, loop)
    else:
        batch = None
    token = _CARD_SETTLEMENTS.set(batch)
    try:
        yield
    finally:
        _CARD_SETTLEMENTS.reset(token)


@dataclass
class _SpendTotals:
    attempts: int = 0
    settled: int = 0
    quote_breached: bool = False
    holds: dict[str, dict[str, int]] = field(
        default_factory=lambda: {state: {"attempts": 0, "ceiling": 0} for state in _HOLD_STATES},
    )

    def add(self, state: str, ceiling: int, amount: str | None) -> None:
        self.attempts += 1
        if state in self.holds:
            self.holds[state]["attempts"] += 1
            self.holds[state]["ceiling"] += ceiling
        elif state in ("settled", "overrun"):
            self.settled += int(amount)
            self.quote_breached |= state == "overrun"

    @property
    def held(self) -> int:
        return sum(hold["ceiling"] for hold in self.holds.values())

    def report(self) -> dict:
        return {"held": self.held, "settled": self.settled, "holds": self.holds, "quote_breached": self.quote_breached}


@dataclass
class _RouteSpendTotals(_SpendTotals):
    prompt: int = 0
    completion: int = 0
    usage_receipts: int = 0

    def add_attempt(self, state: str, ceiling: int, amount: str | None, receipt: str | None) -> None:
        self.add(state, ceiling, amount)
        if state in {"settled", "overrun"} and receipt:
            usage = json.loads(receipt).get("usage") or {}
            prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
                self.prompt += prompt
                self.completion += completion
                self.usage_receipts += 1

    def record(self, provider, instance, model) -> dict:
        return {
            "provider": provider, "configured_instance": instance, "model": model,
            "attempts": self.attempts, **self.report(), "usage_receipts": self.usage_receipts,
            "prompt_tokens": self.prompt if self.usage_receipts else None,
            "completion_tokens": self.completion if self.usage_receipts else None,
        }


def usd_limit(text: str) -> int:
    try:
        dollars = Decimal(text)
        if not dollars.is_finite() or not Decimal("1e-9") <= dollars <= Decimal(
            "9223372036.854775807"
        ):
            raise ValueError
        numerator, denominator = dollars.as_integer_ratio()
        value, remainder = divmod(numerator * 10**9, denominator)
        if remainder:
            raise ValueError
        return value
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Use a positive USD amount with at most nine fractional digits") from exc


def format_usd(nanodollars: int) -> str:
    whole, fraction = divmod(nanodollars, 10**9)
    return f"${whole}.{fraction:09d}".rstrip("0").rstrip(".")


def require_pool_quote(actual: dict, expected: dict) -> None:
    """Confirm the member and tariff, allowing tighter native request limits."""
    output = actual.get("output_limit")
    inputs = actual.get("input_limit")
    if (type(output) is not int or not 0 < output <= expected["output_limit"]
            or type(inputs) is not int or not 0 < inputs <= expected["input_limit"]
            or (inputs != expected["input_limit"] and expected.get("provider") != "openai")
            or {**actual, "output_limit": expected["output_limit"], "input_limit": expected["input_limit"]} != expected):
        raise ValueError("The charge differs from the recorded pool tariff or configured instance")


class _ReservationFundsError(ValueError):
    def __init__(self, scope, limit, totals, required):
        available = limit - totals.held - totals.settled
        self.shortfall = required - available
        self.denial = {
            "scope": scope, "required_nusd": required, "available_nusd": max(0, available),
            "held_nusd": totals.held, "settled_nusd": totals.settled, "limit_nusd": limit,
        }
        super().__init__(format_budget_denial(self.denial))


def valid_budget_denial(value):
    if (not isinstance(value, dict) or value.keys() != {"scope", *_RESERVATION_AMOUNTS}
            or not isinstance(value["scope"], str) or value["scope"] not in _RESERVATION_SCOPES
            or any(type(value[key]) is not int or not 0 <= value[key] <= _MAX for key in _RESERVATION_AMOUNTS)):
        return False
    available = value["limit_nusd"] - value["held_nusd"] - value["settled_nusd"]
    return value["available_nusd"] == max(0, available) and value["required_nusd"] > available


def workspace_funds_changed(balance, denial):
    return balance["limit"] > denial["limit_nusd"] or balance["available"] >= denial["required_nusd"]


def budget_denial(error):
    """Recover only amounts produced by our ledger, including through an adapter error."""
    for _ in range(6):
        if isinstance(error, _ReservationFundsError):
            return error.denial.copy()
        if error is None:
            break
        error = error.__cause__
    return None


def format_budget_denial(denial):
    scope = _RESERVATION_SCOPES[denial["scope"]]
    required, available, held, settled, limit = (format_usd(denial[key]) for key in _RESERVATION_AMOUNTS)
    return (
        f"{scope} has insufficient unreserved funds. This request needs {required} reserved. "
        f"{available} available, {held} held, {settled} settled, {limit} total limit."
    )


class BudgetDispatchPaused(Exception):
    """A Swarm request is waiting for the operator to reopen dispatch."""


def _require_reservation_funds(scope: str, cap: int, totals: _SpendTotals, ceiling: int) -> None:
    if totals.quote_breached:
        raise ValueError(f"{_RESERVATION_SCOPES[scope]} is blocked because an earlier charge exceeded its quote")
    if ceiling > cap - totals.held - totals.settled:
        raise _ReservationFundsError(scope, cap, totals, ceiling)


def format_budget_choice(balance: dict) -> str:
    council = balance.get("council_output_token_limit")
    return (
        f"{balance['budget_id']} · {format_usd(balance['available'])} available of {format_usd(balance['limit'])}"
        f" · {balance['output_token_limit']:,} output tokens per call"
        + (f" · {council:,} for Council" if council is not None and council != balance["output_token_limit"] else "")
    )


def council_budget_output_limit(balance: dict) -> int:
    return balance.get("council_output_token_limit", balance["output_token_limit"])


def _attempt_record(row) -> dict:
    return {
        "id": row["attempt"],
        "owner": row["owner"],
        "state": row["state"],
        "ceiling": row["ceiling"],
        "quote": json.loads(row["quote"]),
        "receipt": json.loads(row["receipt"]) if row["receipt"] else None,
        "settled": int(row["amount"]) if row["amount"] is not None else None,
    }


def _has_table(db, name: str) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,),
    ).fetchone() is not None


def _budget_changes_stream(budget: str) -> str:
    return contract_digest({"category": BUDGET_CHANGES, "budget": budget})


def require_guarded_chat(client: Any, *, stream: bool = False, scheduled: bool = False) -> None:
    for method in ("chat", "chat_with_usage"):
        call = getattr(client, method, None)
        if not callable(call) or "spend_guard" not in inspect.signature(call).parameters:
            raise ValueError("This llmcore build lacks shared spending admission")
    if stream:
        preview = getattr(client, "preview_chat_target", None)
        if (
            not callable(preview) or "guarded_stream" not in inspect.signature(preview).parameters
            or "stream" not in inspect.signature(client.chat_with_usage).parameters
        ):
            raise ValueError("This llmcore build lacks metered guarded text streams")
    if scheduled and getattr(client, "supports_scheduled_guarded_streams", False) is not True:
        raise ValueError("This llmcore build lacks scheduled guarded text streams")


async def prepare_managed_coding_quote(provider, model, output_limit, effort):
    """Price a native tool route with the selected effort, if any."""
    quote = provider.prepare_managed_text_quote
    if effort is None:
        return await quote(model, output_limit, local_tools=True)
    if "reasoning_effort" not in inspect.signature(quote).parameters:
        raise ValueError("This llmcore build cannot quote a managed OpenRouter reasoning effort")
    return await quote(model, output_limit, local_tools=True, reasoning_effort=effort)


def supports_budgeted_coding_effort(provider, model) -> bool:
    if getattr(provider, "requires_explicit_managed_quote", False) is True:
        return True
    supports = getattr(provider, "supports_guarded_stream_for_model", None)
    return callable(supports) and supports(model or provider.default_model) is True


def preview_card_coding_quote(client, provider, model, output_limit):
    """Read the configured route's native tariff without starting a turn."""
    from llmcore.routing.reservations import SpendQuote

    active = client.get_provider(provider)
    if getattr(active, "requires_explicit_managed_quote", False) is True:
        return None  # An OpenRouter endpoint quote requires a separate live lookup.
    instance, model = provider or active.get_name(), model or active.default_model
    selected = client.preview_chat_target(f"{instance}:{model}#{instance}", guarded_output_tokens=output_limit,
                                          guarded_stream=True)
    if not selected.instance or client.get_provider(selected.instance) is not active or selected.model != model:
        raise ValueError("The quoted preview differs from the configured route")
    tariff = getattr(client, "get_chat_tariff_card", None) or client.get_chat_model_card
    card = tariff(active, model)
    quote = SpendQuote.from_card(card.provider if card else active.get_name(), model, card, output_limit)
    return replace(quote, configured_instance=selected.instance)


async def bind_coding_spend(client, receipts, budget_id: str, *, provider=None, model=None, effort=None, reactive=False):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_routes import MemberRoute, worker_grant

    if getattr(client, "supports_saved_guarded_streams", False) is not True:
        raise UnsettledTurn("contract_changed", "This llmcore build lacks saved guarded streams")
    require_guarded_chat(client, stream=True)
    ledger = BudgetLedger(receipts.journal, receipts.workspace)
    active = client.get_provider(provider)
    instance = provider or active.get_name()
    model = model or active.default_model
    target = f"{instance}:{model}#{instance}"
    managed = getattr(active, "requires_explicit_managed_quote", False) is True or receipts.managed_budget_route is not None
    if effort is not None and not supports_budgeted_coding_effort(active, model):
        raise UnsettledTurn("contract_changed", "The selected route cannot run a budgeted reasoning effort")

    def check_retry_admission(db):
        # A separate no-send recovery can follow a refused admission for this
        # same step. Keep the original throttle hold in force for all its retries.
        step = (receipts.provider_attempt or {}).get("step")
        for retry in receipts.provider_retries.values():
            if retry["step"] == step and (held := retry.get("held_attempt")) is not None:
                check_coding_throttle_hold(db, receipts, held)

    guard = await asyncio.to_thread(ledger.bind, budget_id, receipts.budget_owner,
                                    check_admission=check_retry_admission if managed else None)
    if managed:
        if (getattr(client, "supports_saved_managed_openrouter_streams", False) is not True
                or getattr(active, "requires_explicit_managed_quote", False) is not True):
            raise UnsettledTurn("contract_changed", "This route cannot save a managed OpenRouter tool stream")
        if reactive and getattr(client, "supports_managed_openrouter_context_recovery", False) is not True:
            raise UnsettledTurn("context_recovery_unavailable", "This llmcore build lacks managed OpenRouter context recovery")
        destination = client.preview_chat_destination(target)
        if not destination.revision or destination.instance != instance or destination.model != model:
            raise UnsettledTurn("contract_changed", "Managed OpenRouter requires its configured native destination")
        if pinned := receipts.managed_budget_route:
            if ((pinned.instance, pinned.model, pinned.destination_revision) != (instance, model, destination.revision)
                    or pinned.openrouter_quote["output_limit"] != guard.output_limit
                    or (effort is not None and effort != pinned.openrouter_quote.get("reasoning_effort"))):
                raise UnsettledTurn("contract_changed", "The managed OpenRouter budget route changed")
            return guard, pinned
        quote = await prepare_managed_coding_quote(active, model, guard.output_limit, effort)
        route = MemberRoute(worker_grant(instance, model, effort), destination.provider, instance, destination.revision,
                            openrouter_quote=quote.record())
        if receipts.opened and not (receipts.interactive or receipts.headless_context):
            await receipts.add("turn.managed_route_admitted", "", budget_route=route.record())
        return guard, route
    selected = client.preview_chat_target(
        target,
        guarded_output_tokens=guard.output_limit, guarded_stream=True,
    )
    if not selected.instance:
        raise UnsettledTurn("contract_changed", "The budgeted model has no configured instance")
    route = MemberRoute(worker_grant(selected.instance, selected.model, effort), selected.provider, selected.instance)
    saved = receipts.recorded_direct_budget_route
    # Before the first dispatch, a foreground turn can admit the native
    # destination needed to distinguish a verified cutoff from a lost reply.
    admit_cutoff = (
        saved is None and not receipts.steps and not receipts.provider_attempt and not receipts.provider_retries
        and (not receipts.opened or (receipts.reports_output_limit and receipts.response_schema is None))
        and route.supports_guarded_tool_cutoff(client)
    )
    if reactive or effort is not None or admit_cutoff or (saved and saved.destination_revision):
        from llmcore.exceptions import LLMCoreError

        from wairu.sessions.reactive_compaction import require_reactive_context

        if reactive:
            require_reactive_context(client, guarded=True)
        try:
            if reactive:
                client.preview_context_retry_target(selected.spec(), guarded=True)
            revision = client.preview_chat_destination(selected.spec()).revision
        except (LLMCoreError, ValueError) as exc:
            raise UnsettledTurn("context_recovery_unavailable" if reactive else "contract_changed",
                               "The budgeted route cannot pin its native destination") from exc
        if not revision:
            raise UnsettledTurn("context_recovery_unavailable" if reactive else "contract_changed",
                               "The budgeted route requires a pinned native destination")
        route = replace(route, destination_revision=revision)
    if saved is not None and saved != route:
        raise UnsettledTurn("contract_changed", "The configured budgeted route changed")
    if admit_cutoff and receipts.opened and not (receipts.interactive or receipts.headless_context):
        await receipts.add("turn.direct_budget_route_admitted", "", budget_route=route.record())
    return guard, route


def coding_charge_options(turn, spend) -> dict:
    if route := turn.managed_budget_route:
        return managed_charge_options(route, spend)
    return {"quote": turn.pool.quote(spend) if turn.pool else None}


def managed_charge_options(route, spend) -> dict:
    return {"quote": route.openrouter_quote, "generation_sha256": spend["generation_sha256"],
            "reported_fee_usd": spend["reported_fee_usd"]}


def valid_managed_charge_fields(spend) -> bool:
    generation, fee = spend.get("generation_sha256"), spend.get("reported_fee_usd")
    return bool(
        isinstance(generation, str) and re.fullmatch(r"[a-f0-9]{64}", generation)
        and isinstance(fee, str) and re.fullmatch(r"(0|[1-9][0-9]{0,23})(\.[0-9]{0,23}[1-9])?", fee)
    )


def check_coding_throttle_hold(db, turn, attempt: str) -> None:
    """Check the original managed rejection before admitting its separate retry."""
    ledger = BudgetLedger(turn.journal, turn.workspace)
    charge = ledger._dispatched_attempt(db, turn.budget_id, turn.budget_owner, attempt)
    route = turn.managed_budget_route
    if route is None or json.loads(charge["quote"]) != route.openrouter_quote:
        raise ValueError("The original OpenRouter throttle hold changed")
    record = json.loads(charge["receipt"] or "{}")
    if not isinstance(record, dict):
        raise ValueError("The original OpenRouter throttle hold changed")
    if charge["state"] == "unknown" and charge["amount"] is None and record == {"usage": None, "model": None}:
        return  # Legacy holds and providers that supplied no lookup ID.
    generation = record.get("openrouter_generation_sha256")
    if (record.get("openrouter_rejection_status") != 429
            or record.get("charge_basis") != route.openrouter_quote["charge_basis"]
            or not isinstance(generation, str) or re.fullmatch(r"[a-f0-9]{64}", generation) is None):
        raise ValueError("The original OpenRouter throttle hold changed")
    if charge["state"] == "unknown" and charge["amount"] is None and record.get("usage") is None and record.get("model") is None:
        return
    if (charge["state"] == "settled" and charge["amount"] is not None
            and record.get("model") == route.openrouter_quote["model"]
            and record.get("billed_model") == route.openrouter_quote.get("canonical_model")
            and valid_managed_charge_fields({"generation_sha256": generation, "reported_fee_usd": record.get("reported_fee_usd")})):
        return
    raise ValueError("The original OpenRouter throttle hold changed")


async def guarded_turn_schedule(
    client: Any, receipts: CodingReceipts, route: MemberRoute | CodingPool,
) -> MemberSchedule | None:
    """Queue constrained attempts while the recorded turn holds its existing lease."""
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_scheduling import RouteScheduler, bind_turn_schedule

    scheduler = RouteScheduler(receipts.journal, receipts.workspace)
    targets = (
        [(offer["instance"], offer["model"]) for offer in route.offers]
        if isinstance(route, CodingPool) else [(route.instance, route.model)]
    )
    scheduled = await asyncio.to_thread(lambda: any(scheduler.has_configured_limits(target) for target in targets))
    if scheduled:
        try:
            require_guarded_chat(client, stream=True, scheduled=True)
        except ValueError as exc:
            raise UnsettledTurn("contract_changed", str(exc)) from exc
    return await bind_turn_schedule(scheduler, receipts, scheduled=scheduled)


class _PeerReservations:
    """Wake admission waiters when a request in this live operation finishes."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self.active: dict[tuple[str, str], int] = {}

    def releasable(self, budget: str, excluding: set[str]) -> int:
        return sum(ceiling for (owner_budget, attempt), ceiling in self.active.items()
                   if owner_budget == budget and attempt not in excluding)

    def finished(self, budget: str, attempt: str) -> None:
        if self.active.pop((budget, attempt), None) is not None:
            changed, self.changed = self.changed, asyncio.Event()
            changed.set()


class BudgetLedger:
    def __init__(
        self, journal: SessionJournal, workspace: str, *, owner_limit: tuple[str, int] | None = None,
        wait_for_peer_reservations: bool = False,
    ) -> None:
        if owner_limit is not None:
            prefix, cap = owner_limit
            if not prefix or type(cap) is not int or not 0 < cap <= _MAX:
                raise ValueError("Invalid spending limit for this operation")
        self.journal = journal
        self.workspace = workspace
        self.owner_limit = owner_limit
        self._peer_reservations = _PeerReservations() if wait_for_peer_reservations else None

    def create(self, cap: int, output_limit: int, *, accounting_wait_seconds: int = DEFAULT_ACCOUNTING_WAIT_SECONDS,
               council_output_limit: int | None = None, settlement_wait_seconds: int | None = None) -> str:
        if (
            type(cap) is not int
            or not 0 < cap <= _MAX
            or type(output_limit) is not int
            or not 0 < output_limit <= _MAX
        ):
            raise ValueError("Invalid spending or output limit")
        if type(accounting_wait_seconds) is not int or not 0 <= accounting_wait_seconds <= MAX_ACCOUNTING_WAIT_SECONDS:
            raise ValueError(f"Accounting wait must be an integer from 0 to {MAX_ACCOUNTING_WAIT_SECONDS} seconds")
        if settlement_wait_seconds is not None and (
            type(settlement_wait_seconds) is not int or not 0 <= settlement_wait_seconds <= MAX_SETTLEMENT_WAIT_SECONDS
        ):
            raise ValueError(f"Settlement wait must be an integer from 0 to {MAX_SETTLEMENT_WAIT_SECONDS} seconds")
        self._validate_council_output(council_output_limit)
        budget = uuid.uuid4().hex
        with self.journal.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS budgets (
                id TEXT PRIMARY KEY, workspace TEXT NOT NULL, cap INTEGER NOT NULL, output_limit INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS spend_attempts (
                budget TEXT NOT NULL REFERENCES budgets(id), attempt TEXT NOT NULL, owner TEXT NOT NULL,
                quote TEXT NOT NULL, ceiling INTEGER NOT NULL, state TEXT NOT NULL, receipt TEXT, amount TEXT,
                PRIMARY KEY(budget, attempt))""")
            db.execute("""CREATE TABLE IF NOT EXISTS budget_native_accounting (
                budget TEXT PRIMARY KEY REFERENCES budgets(id), wait_seconds INTEGER NOT NULL)""")
            db.execute(
                "INSERT INTO budgets VALUES (?, ?, ?, ?)",
                (budget, self.workspace, cap, output_limit),
            )
            db.execute("INSERT INTO budget_native_accounting VALUES (?, ?)", (budget, accounting_wait_seconds))
            if settlement_wait_seconds:
                db.execute("""CREATE TABLE IF NOT EXISTS budget_settlement_waits (
                    budget TEXT PRIMARY KEY REFERENCES budgets(id), wait_seconds INTEGER NOT NULL)""")
                db.execute("INSERT INTO budget_settlement_waits VALUES (?, ?)", (budget, settlement_wait_seconds))
            if council_output_limit is not None:
                self._set_council_output(db, budget, council_output_limit)
        return budget

    @staticmethod
    def _validate_council_output(limit):
        if limit is not None and (type(limit) is not int or not 0 < limit <= _MAX):
            raise ValueError("The Council output-token limit must be a positive integer")

    @staticmethod
    def _set_council_output(db, budget, limit):
        db.execute("""CREATE TABLE IF NOT EXISTS budget_council_limits (
            budget TEXT PRIMARY KEY REFERENCES budgets(id), output_limit INTEGER NOT NULL)""")
        db.execute("""INSERT INTO budget_council_limits VALUES (?,?)
            ON CONFLICT(budget) DO UPDATE SET output_limit=excluded.output_limit""", (budget, limit))

    @staticmethod
    def _council_output(db, budget):
        if _has_table(db, "budget_council_limits"):
            row = db.execute("SELECT output_limit FROM budget_council_limits WHERE budget=?", (budget,)).fetchone()
            if row is not None:
                return row["output_limit"]
        return None

    @staticmethod
    def _settlement_wait(db, budget):
        if not _has_table(db, "budget_settlement_waits"):
            return None
        row = db.execute("SELECT wait_seconds FROM budget_settlement_waits WHERE budget=?", (budget,)).fetchone()
        return row["wait_seconds"] if row is not None else None

    def _limit_change(self, db, budget, command, kind, body):
        stream = _budget_changes_stream(budget)
        head = db.execute("SELECT tail FROM streams WHERE id=?", (stream,)).fetchone()
        self.journal.append_in_transaction(
            db, stream=stream, workspace=self.workspace, parent=budget, category=BUDGET_CHANGES,
            expected_tail=head["tail"] if head else 0, command=command, kind=kind, body=body,
        )

    def extend(self, budget: str, cap: int | None = None, *, council_output_limit: int | None = None) -> dict:
        """Raise an authorized ceiling while retaining the original attempt receipts."""
        if cap is not None and (type(cap) is not int or not 0 < cap <= _MAX):
            raise ValueError("Invalid spending limit")
        if cap is None and council_output_limit is None:
            raise ValueError("Set a new USD or Council output-token ceiling")
        self._validate_council_output(council_output_limit)
        if self.owner_limit is not None:
            raise ValueError("An operation-scoped ledger cannot extend a workspace budget")
        with self.journal.transaction(write=True) as db:
            row = self._budget(db, budget)
            current = row["cap"]
            council = self._council_output(db, budget) or row["output_limit"]
            if cap is not None and cap < current:
                raise ValueError(f"The new total must be at least the current limit of {format_usd(current)}")
            if council_output_limit is not None and council_output_limit < council:
                raise ValueError(f"The new Council cap must be at least its current limit of {council:,} tokens")
            if cap is not None and cap > current:
                self._limit_change(db, budget, f"extend/{cap}", "budget.extended",
                                   {"previous_limit": current, "limit": cap})
                db.execute("UPDATE budgets SET cap=? WHERE id=? AND workspace=?", (cap, budget, self.workspace))
            if council_output_limit is not None and council_output_limit > council:
                self._limit_change(db, budget, f"council-output/{council_output_limit}", "budget.council_output_extended",
                                   {"workload": "council", "previous_output_token_limit": council,
                                    "output_token_limit": council_output_limit})
                self._set_council_output(db, budget, council_output_limit)
            return self.status_in(db, budget, changes=True)

    def _output_limit(self, db, row, owner):
        if owner.startswith("council/") and (limit := self._council_output(db, row["id"])) is not None:
            return limit
        return row["output_limit"]

    def _budget(self, db, budget):
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='budgets'"
        ).fetchone():
            row = db.execute(
                "SELECT * FROM budgets WHERE id=? AND workspace=?", (budget, self.workspace)
            ).fetchone()
            if row:
                return row
        raise ValueError("Unknown budget in this workspace")

    @staticmethod
    def _accounting_wait(db, budget):
        if _has_table(db, "budget_native_accounting"):
            row = db.execute("SELECT wait_seconds FROM budget_native_accounting WHERE budget=?", (budget,)).fetchone()
            if row is not None:
                return row["wait_seconds"]
        return LEGACY_ACCOUNTING_WAIT_SECONDS

    @staticmethod
    def _totals(db, budget, owner_prefix=None, *, owner=None):
        totals = _SpendTotals()
        query = "SELECT state, ceiling, amount FROM spend_attempts WHERE budget=?"
        params = (budget,)
        if owner is not None:
            query += " AND owner=?"
            params += (owner,)
        elif owner_prefix is not None:
            query += " AND substr(owner,1,?)=?"
            params += (len(owner_prefix), owner_prefix)
        for state, ceiling, amount in db.execute(query, params):
            totals.add(state, ceiling, amount)
        return totals

    def status(
        self, budget: str, *, attempts: bool = False, owner_prefix: str | None = None, by_workload: bool = False,
        by_route: bool = False, changes: bool = False,
    ) -> dict:
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            return self.status_in(db, budget, attempts=attempts, owner_prefix=owner_prefix, by_workload=by_workload,
                                  by_route=by_route, changes=changes)

    def status_in(
        self, db, budget: str, *, attempts: bool = False, owner_prefix: str | None = None, by_workload: bool = False,
        by_route: bool = False, changes: bool = False,
    ) -> dict:
        """Read the shared balance and optionally project operation-scoped attempt receipts."""
        row = self._budget(db, budget)
        summary = self._balance(db, row, by_workload=by_workload, by_route=by_route)
        if changes:
            stream = _budget_changes_stream(budget)
            history = db.execute("""
                SELECT e.seq, e.at, e.body FROM streams s JOIN events e ON e.stream=s.id
                WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=?
                  AND e.kind IN ('budget.extended','budget.council_output_extended')
                ORDER BY e.seq
            """, (stream, self.workspace, BUDGET_CHANGES, budget))
            summary["changes"] = [{"seq": event["seq"], "at": event["at"], **json.loads(event["body"])} for event in history]
        if attempts:
            query = "SELECT * FROM spend_attempts WHERE budget=?"
            params = (budget,)
            if owner_prefix is not None:
                query += " AND substr(owner,1,?)=?"
                params += (len(owner_prefix), owner_prefix)
            records = [_attempt_record(row) for row in db.execute(query + " ORDER BY rowid", params)]
            saved = set()
            for table in ("openrouter_council_completions", "openrouter_native_completions",
                          "card_native_completions", "council_verified_text_replies"):
                if _has_table(db, table):
                    saved.update(row["attempt"] for row in db.execute(f"SELECT attempt FROM {table} WHERE budget=?", (budget,)))
            for record in records:
                if record["id"] in saved and record["state"] in {"started", "unknown", "settled"}:
                    record["completion_saved"] = True
            summary["attempts"] = records
        return summary

    def list_balances(self, *, limit: int | None = None) -> list[dict]:
        """Read this workspace's budgets and available balances from one snapshot."""
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='budgets'").fetchone():
                    rows = db.execute(
                        "SELECT * FROM budgets WHERE workspace=? ORDER BY rowid DESC LIMIT ?",
                        (self.workspace, -1 if limit is None else limit),
                    )
                    return [self._balance(db, row) for row in rows]
        except (FileNotFoundError, UninitializedJournal):
            pass
        return []

    def budget_refs(self, prefix: str) -> list[tuple[str, int]]:
        """Complete recent budget IDs and their caps without reading attempt data."""
        try:
            with self.journal.transaction() as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='budgets'").fetchone():
                    rows = db.execute(
                        """SELECT id,cap FROM budgets WHERE workspace=? AND substr(id,1,length(?))=?
                           ORDER BY rowid DESC LIMIT 20""",
                        (self.workspace, prefix, prefix),
                    )
                    return [(row["id"], row["cap"]) for row in rows]
        except (FileNotFoundError, UninitializedJournal):
            pass
        return []

    @staticmethod
    def _breakdown_totals(db, budget, *, by_workload, by_route):
        totals = _SpendTotals()
        workloads = {}
        routes = {}
        extra_columns = ",quote,receipt" if by_route else ""
        for row in db.execute(f"SELECT owner,state,ceiling,amount{extra_columns} FROM spend_attempts WHERE budget=?",
                              (budget,)):
            owner, state, ceiling, amount = row[:4]
            totals.add(state, ceiling, amount)
            if by_workload:
                kind, separator, _ = owner.partition("/")
                if owner.startswith("btw-"):
                    kind = "btw"
                elif not separator or kind not in SPEND_WORKLOAD_LABELS:
                    kind = "other"
                if kind not in workloads:
                    workloads[kind] = _SpendTotals()
                workloads[kind].add(state, ceiling, amount)
            if by_route:
                quote = json.loads(row["quote"])
                key = quote.get("provider"), quote.get("configured_instance"), quote.get("model")
                if key not in routes:
                    routes[key] = _RouteSpendTotals()
                routes[key].add_attempt(state, ceiling, amount, row["receipt"])
        breakdown = {}
        if by_workload:
            breakdown["workloads"] = {
                kind: {"attempts": subtotal.attempts, **subtotal.report()}
                for kind in SPEND_WORKLOAD_LABELS if (subtotal := workloads.get(kind)) is not None
            }
        if by_route:
            breakdown["routes"] = sorted(
                (subtotal.record(*route) for route, subtotal in routes.items()),
                key=lambda row: (-(row["settled"] + row["held"]), row["provider"] or "",
                                 row["configured_instance"] or "", row["model"] or ""),
            )
        return totals, breakdown

    def _balance(self, db, row, *, by_workload=False, by_route=False):
        if by_workload or by_route:
            totals, breakdown = self._breakdown_totals(db, row["id"], by_workload=by_workload, by_route=by_route)
        else:
            totals, breakdown = self._totals(db, row["id"]), {}
        council = self._council_output(db, row["id"])
        settlement_wait = self._settlement_wait(db, row["id"])
        return {
            "budget_id": row["id"],
            "unit": "nanoUSD",
            "limit": row["cap"],
            **totals.report(),
            "available": 0 if totals.quote_breached else max(0, row["cap"] - totals.held - totals.settled),
            "output_token_limit": row["output_limit"],
            **({"council_output_token_limit": council} if council is not None else {}),
            "accounting_wait_seconds": self._accounting_wait(db, row["id"]),
            **({"settlement_wait_seconds": settlement_wait} if settlement_wait is not None else {}),
            **breakdown,
        }

    def recovery_balance_in(self, db, budget, owner):
        """Summarize one turn's holds and the available workspace balance."""
        summary = self.status_in(db, budget)
        turn = self._totals(db, budget, owner=owner)
        return {
            "available": summary["available"], "quote_breached": summary["quote_breached"],
            "settled": turn.settled, "held": turn.held, "holds": turn.holds,
        }

    def has_unconfirmed(self, budget, owner):
        with self.journal.transaction() as db:
            return db.execute(
                "SELECT 1 FROM spend_attempts WHERE budget=? AND owner=? AND state IN ('started','unknown') LIMIT 1",
                (budget, owner),
            ).fetchone() is not None

    def coding_usage(self, parent: str) -> dict | None:
        """Read coding attempts joined to the opening of this conversation's guarded turns."""
        totals, turns, budgets = _SpendTotals(), set(), {}
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='spend_attempts'").fetchone() is None:
                    return None
                # Visit each budget's attempts once, then resolve each owner by the stream primary key.
                for turn, budget, state, ceiling, amount in db.execute(
                    """SELECT s.id,b.id,a.state,a.ceiling,a.amount FROM budgets b
                       CROSS JOIN spend_attempts a ON a.budget=b.id AND substr(a.owner,1,7)='coding/'
                       CROSS JOIN streams s ON s.id=substr(a.owner,8) AND s.workspace=b.workspace
                       CROSS JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='turn.opened'
                         AND b.id=json_extract(e.body,'$.budget_id')
                       WHERE b.workspace=? AND s.category='coding' AND s.parent=?""",
                    (self.workspace, parent),
                ):
                    turns.add(turn)
                    if budget not in budgets:
                        budgets[budget] = _SpendTotals()
                    budgets[budget].add(state, ceiling, amount)
                    totals.add(state, ceiling, amount)
        except (FileNotFoundError, UninitializedJournal):
            return None
        if not turns:
            return None
        return {"turns": len(turns), "attempts": totals.attempts, **totals.report(),
                "budgets": {budget: subtotal.report() for budget, subtotal in sorted(budgets.items())}}

    def bind(
        self, budget: str, owner: str, *, attempt_limit: int | None = None,
        check_admission: Callable[[sqlite3.Connection], None] | None = None,
        output_limit: int | None = None,
    ) -> BudgetGuard:
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            output = self._output_limit(db, self._budget(db, budget), owner)
            wait = self._accounting_wait(db, budget)
            settlement_wait = self._settlement_wait(db, budget)
        if output_limit is not None and (type(output_limit) is not int or not 0 < output_limit <= output):
            raise ValueError("The recorded output-token cap exceeds the budget's current limit")
        return BudgetGuard(self, budget, owner, output if output_limit is None else output_limit,
                           attempt_limit=attempt_limit, check_admission=check_admission,
                           accounting_wait_seconds=wait, settlement_wait_seconds=settlement_wait)

    def attempt_state(self, budget: str, owner: str, attempt: str) -> str | None:
        """Read one admission from a consistent workspace budget snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            return self.attempt_state_in(db, budget, owner, attempt)

    def attempt_state_in(self, db, budget: str, owner: str, attempt: str) -> str | None:
        self._budget(db, budget)
        row = db.execute(
            "SELECT owner,state FROM spend_attempts WHERE budget=? AND attempt=?", (budget, attempt),
        ).fetchone()
        if row is not None and row["owner"] != owner:
            raise ValueError("The spending attempt belongs to another operation")
        return row["state"] if row is not None else None

    def has_admission(self, db, budget: str, attempts: list[str]) -> bool:
        """Check exact charge IDs under the caller's read or write transaction."""
        self._budget(db, budget)
        placeholders = ",".join("?" for _ in attempts)
        return db.execute(
            f"SELECT 1 FROM spend_attempts WHERE budget=? AND attempt IN ({placeholders}) LIMIT 1",
            (budget, *attempts),
        ).fetchone() is not None

    def has_owner_attempts(self, db, budget: str, owner_prefix: str) -> bool:
        """Check for any prior attempt within the caller's transaction."""
        self._budget(db, budget)
        return db.execute(
            "SELECT 1 FROM spend_attempts WHERE budget=? AND substr(owner,1,?)=? LIMIT 1",
            (budget, len(owner_prefix), owner_prefix),
        ).fetchone() is not None

    def has_request_attempts_in(self, db, budget: str, owner: str) -> bool:
        """Check an exact request and its nested phase owners for any reservation."""
        self._budget(db, budget)
        descendants = owner + "/"
        return db.execute(
            """SELECT 1 FROM spend_attempts WHERE budget=?
               AND (owner=? OR substr(owner,1,?)=?) LIMIT 1""",
            (budget, owner, len(descendants), descendants),
        ).fetchone() is not None

    def can_wait_unadmitted_in(self, db, budget, owner, denial, *, attempt: str | None = None) -> bool:
        """Check whether a workspace refusal can be revisited without resending a paid request."""
        if not valid_budget_denial(denial) or denial["scope"] != "workspace":
            return False
        admitted = (self.has_request_attempts_in(db, budget, owner) if attempt is None
                    else self.attempt_state_in(db, budget, owner, attempt) is not None)
        if admitted:
            return False
        if self.owner_limit is None:
            return True
        prefix, cap = self.owner_limit
        totals = self._totals(db, budget, prefix)
        return owner.startswith(prefix) and denial["required_nusd"] <= cap - totals.held - totals.settled

    def reserve(self, budget, owner, attempt, quote, *, dispatch=False, check_admission=None, _db=None):
        """Check admission and reserve funds in one transaction or its caller's savepoint."""
        ceiling = quote.ceiling_nusd
        if type(ceiling) is not int or not 0 <= ceiling <= _MAX:
            raise ValueError("Invalid USD reservation")
        if hasattr(quote, "charge_basis"):
            from llmcore.providers.openrouter_spending import OpenRouterTextQuote

            if (not isinstance(quote, OpenRouterTextQuote) or not quote.configured_instance
                    or quote.provider != "openrouter" or not quote.endpoint or not quote.serving_provider):
                raise ValueError("A managed OpenRouter attempt requires a quote with a configured instance")
            fields = quote.record()
        else:
            fields = asdict(quote)
        if fields.get("configured_instance") is None:
            fields.pop("configured_instance", None)
        encoded = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        if self.owner_limit is not None and not owner.startswith(self.owner_limit[0]):
            raise ValueError("Spending attempt falls outside this operation")
        with (self.journal.transaction(write=True) if _db is None else nullcontext(_db)) as db:
            if check_admission is not None:
                check_admission(db)
            row = self._budget(db, budget)
            previous = db.execute(
                "SELECT * FROM spend_attempts WHERE budget=? AND attempt=?", (budget, attempt)
            ).fetchone()
            if previous:
                if (
                    not dispatch
                    and previous["state"] == "reserved"
                    and (previous["owner"], previous["quote"]) == (owner, encoded)
                ):
                    return
                raise ValueError("Attempt already admitted or changed")
            _require_reservation_funds("workspace", row["cap"], self._totals(db, budget), ceiling)
            if self.owner_limit is not None:
                prefix, cap = self.owner_limit
                _require_reservation_funds("item", cap, self._totals(db, budget, prefix), ceiling)
            if quote.output_limit > self._output_limit(db, row, owner):
                raise ValueError("Attempt exceeds the budget's output-token cap")
            state = "started" if dispatch else "reserved"
            db.execute(
                "INSERT INTO spend_attempts VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)",
                (budget, attempt, owner, encoded, ceiling, state),
            )

    def transition_reserved(self, budget, owner, attempt, *, release: bool):
        with self.journal.transaction(write=True) as db:
            self._budget(db, budget)
            destination = "released" if release else "started"
            updated = db.execute(
                "UPDATE spend_attempts SET state=? WHERE budget=? AND attempt=? AND owner=? AND state='reserved'",
                (destination, budget, attempt, owner),
            )
            if updated.rowcount != 1:
                raise ValueError("Only an unstarted reservation can be dispatched or released")

    def _dispatched_attempt(self, db, budget, owner, attempt):
        self._budget(db, budget)
        row = db.execute(
            "SELECT * FROM spend_attempts WHERE budget=? AND attempt=? AND owner=?",
            (budget, attempt, owner),
        ).fetchone()
        if not row or row["state"] in {"reserved", "released"}:
            raise ValueError("No dispatched attempt for this owner")
        return row

    def stage_card_native_completion(self, budget, owner, attempt, pending, *, write_timeout=None):
        """Keep one bounded private session delta for the actual dispatched card charge."""
        encoded = self._encode_card_native_completion(budget, owner, attempt, pending)
        if encoded is None:
            return False
        with self.journal.write_receipts(timeout=write_timeout, reuse_with_timeout=True) as db:
            return self._stage_card_native_completion_in(db, budget, owner, attempt, pending, encoded)

    @staticmethod
    def _encode_card_native_completion(budget, owner, attempt, pending):
        encoded = json.dumps(pending, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded) > MAX_PENDING_NATIVE_REPLY_BYTES:
            return None
        return encoded, contract_digest([budget, owner, attempt, pending])

    def _stage_card_native_completion_in(self, db, budget, owner, attempt, pending, encoded_reply):
        row = self._dispatched_attempt(db, budget, owner, attempt)
        quote = json.loads(row["quote"])
        if (row["state"] not in {"started", "unknown"} or "charge_basis" in quote
                or pending.get("version") != 1 or pending.get("attempt") != attempt
                or pending.get("quote") != quote):
            raise ValueError("The pending native reply differs from its card-priced attempt")
        encoded, fingerprint = encoded_reply
        db.execute("""CREATE TABLE IF NOT EXISTS card_native_completions (
            budget TEXT NOT NULL, attempt TEXT NOT NULL, request TEXT NOT NULL, draft TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(budget, attempt),
            FOREIGN KEY(budget, attempt) REFERENCES spend_attempts(budget, attempt) ON DELETE CASCADE)""")
        db.execute("""CREATE INDEX IF NOT EXISTS card_native_completion_request
            ON card_native_completions(budget,request)""")
        db.execute("INSERT INTO card_native_completions VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                   (budget, attempt, pending["key"], encoded, fingerprint))
        row = db.execute("SELECT digest FROM card_native_completions WHERE budget=? AND attempt=?",
                         (budget, attempt)).fetchone()
        if row["digest"] != fingerprint:
            raise ValueError("The attempt already has a different pending native reply")
        return True

    def read_card_native_completion(self, budget, owner, attempts):
        """Read the unique retained reply of the admitted route or pool in one snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self._budget(db, budget)
            if not _has_table(db, "card_native_completions"):
                return None
            rows = db.execute("""SELECT p.draft,p.digest,p.request,a.quote,a.state,a.attempt
                FROM card_native_completions p JOIN spend_attempts a USING (budget,attempt)
                WHERE p.budget=? AND a.owner=? AND a.attempt IN (SELECT value FROM json_each(?))
                LIMIT 2""", (budget, owner, json.dumps(attempts))).fetchall()
            if not rows:
                return None
            if len(rows) != 1:
                raise ValueError("More than one spending attempt retained a reply for this request")
            row = rows[0]
            pending = json.loads(row["draft"])
            if (contract_digest([budget, owner, row["attempt"], pending]) != row["digest"]
                    or pending.get("attempt") != row["attempt"] or pending.get("quote") != json.loads(row["quote"])
                    or pending.get("key") != row["request"]
                    or row["state"] not in {"started", "unknown", "settled"}):
                raise ValueError("The pending native reply no longer matches its admitted card charge")
            return pending, row["state"] == "settled"

    def discard_card_native_completion(self, budget, owner, attempt):
        with self.journal.write_receipts() as db:
            self._discard_card_native_completion_in(db, budget, owner, attempt)

    @staticmethod
    def _discard_card_native_completion_in(db, budget, owner, attempt):
        if _has_table(db, "card_native_completions"):
            db.execute("""DELETE FROM card_native_completions WHERE budget=? AND attempt=?
                AND EXISTS (SELECT 1 FROM spend_attempts WHERE budget=? AND attempt=? AND owner=? AND state='settled')""",
                (budget, attempt, budget, attempt, owner))

    def card_native_completion_state_in(self, db, budget, owner, key):
        """Inspect recovery metadata without reading the private reply."""
        if _has_table(db, "card_native_completions"):
            states = db.execute("""SELECT a.state FROM card_native_completions p
                JOIN spend_attempts a USING (budget,attempt)
                WHERE p.budget=? AND p.request=? AND a.owner=? LIMIT 2""", (budget, key, owner)).fetchall()
            if states:
                return states[0]["state"] if len(states) == 1 else "conflicting"
        return None

    def bind_openrouter_generation(self, budget, owner, attempt, generation_id):
        """Persist the exact completion generation before reading its account charge."""
        generation, _ = self._bind_openrouter_generation(budget, owner, attempt, generation_id)
        return generation

    def bind_openrouter_rejection(self, budget, owner, attempt, generation_id, status_code):
        """Bind the lookup ID of a failed generation without staging a reply."""
        if type(status_code) is not int or not 400 <= status_code <= 599:
            raise ValueError("OpenRouter rejection requires a failure status")
        self._bind_openrouter_generation(budget, owner, attempt, generation_id, rejection_status=status_code)

    def stage_openrouter_completion(self, budget, owner, attempt, generation_id, response, reported_model,
                                    destination_revision, *, finish_reason=None):
        """Bind a verified text completion to its original request before accounting."""
        completion = {"response": response, "reported_model": reported_model, "destination_revision": destination_revision}
        if finish_reason is not None:
            if finish_reason not in ("stop", "length"):
                raise ValueError("Unsupported OpenRouter text finish reason")
            completion["finish_reason"] = finish_reason
        return self._bind_openrouter_generation(budget, owner, attempt, generation_id, completion=completion)

    def stage_openrouter_native_completion(self, budget, owner, attempt, generation_id, pending):
        """Atomically bind a terminal native reply and its accounting lookup."""
        return self._bind_openrouter_generation(
            budget, owner, attempt, generation_id, native_completion=pending,
        )

    def _bind_openrouter_generation(self, budget, owner, attempt, generation_id, *, completion=None,
                                    native_completion=None, rejection_status=None):
        from llmcore.providers.openrouter_spending import OPENROUTER_MANAGED_BILLING, generation_fingerprint

        generation = generation_fingerprint(generation_id)
        staged = False
        with self.journal.write_receipts() as db:
            row = self._dispatched_attempt(db, budget, owner, attempt)
            quote = json.loads(row["quote"])
            if quote.get("charge_basis") != OPENROUTER_MANAGED_BILLING:
                raise ValueError("This attempt has no OpenRouter managed charge quote")
            saved = json.loads(row["receipt"] or "{}")
            known = saved.get("openrouter_generation_sha256")
            if known != generation and (known or row["state"] in {"settled", "overrun"}):
                raise ValueError("The attempt has a different recorded generation")
            if known and rejection_status is not None and saved.get("openrouter_rejection_status") != rejection_status:
                raise ValueError("The attempt already has a different OpenRouter outcome")
            if "openrouter_rejection_status" in saved and (completion is not None or native_completion is not None):
                raise ValueError("An OpenRouter rejection cannot stage a reply")
            if known is None:
                db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS spend_openrouter_generations
                    ON spend_attempts(json_extract(receipt, '$.openrouter_generation_sha256'))
                    WHERE json_extract(receipt, '$.openrouter_generation_sha256') IS NOT NULL""")
                record = {"usage": None, "model": None, "charge_basis": OPENROUTER_MANAGED_BILLING,
                          "openrouter_generation_sha256": generation}
                if rejection_status is not None:
                    record["openrouter_rejection_status"] = rejection_status
                try:
                    db.execute("UPDATE spend_attempts SET state='unknown', receipt=? WHERE budget=? AND attempt=?",
                               (json.dumps(record, sort_keys=True, separators=(",", ":")), budget, attempt))
                except sqlite3.IntegrityError:
                    raise ValueError("The OpenRouter generation belongs to another spending attempt") from None
            if row["state"] in {"started", "unknown"} and self.journal.path.stat().st_mode & 0o077 == 0:
                # Keep the lookup ID outside public attempt receipts and only while accounting is pending.
                db.execute("""CREATE TABLE IF NOT EXISTS openrouter_pending_charges (
                    budget TEXT NOT NULL, attempt TEXT NOT NULL, generation_id TEXT NOT NULL,
                    PRIMARY KEY(budget, attempt),
                    FOREIGN KEY(budget, attempt) REFERENCES spend_attempts(budget, attempt) ON DELETE CASCADE)""")
                db.execute("""INSERT INTO openrouter_pending_charges VALUES (?, ?, ?)
                    ON CONFLICT(budget, attempt) DO NOTHING""", (budget, attempt, generation_id))
                if completion is not None:
                    staged = self._stage_managed_text_completion(db, budget, owner, attempt, generation, completion)
                elif native_completion is not None:
                    staged = self._stage_openrouter_native(db, row, generation, native_completion)
        return generation, staged

    @staticmethod
    def _stage_openrouter_native(db, attempt_row, generation, pending):
        key = attempt_row["attempt"]
        quote = json.loads(attempt_row["quote"])
        if (pending.get("version") != 1 or pending.get("generation") != generation or pending.get("key") != key
                or pending.get("quote") != quote or quote.get("local_tools") is not True):
            raise ValueError("The pending native reply differs from its managed spending attempt")
        encoded = json.dumps(pending, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded) > MAX_PENDING_NATIVE_REPLY_BYTES:
            return False
        budget, owner = attempt_row["budget"], attempt_row["owner"]
        fingerprint = contract_digest([budget, owner, key, pending])
        db.execute("""CREATE TABLE IF NOT EXISTS openrouter_native_completions (
            budget TEXT NOT NULL, attempt TEXT NOT NULL, draft TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(budget, attempt),
            FOREIGN KEY(budget, attempt) REFERENCES spend_attempts(budget, attempt) ON DELETE CASCADE)""")
        db.execute("INSERT INTO openrouter_native_completions VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                   (budget, key, encoded, fingerprint))
        row = db.execute(
            "SELECT digest FROM openrouter_native_completions WHERE budget=? AND attempt=?", (budget, key),
        ).fetchone()
        if row["digest"] != fingerprint:
            raise ValueError("The attempt already has a different pending native reply")
        return True

    def read_openrouter_native_completion(self, budget, owner, key):
        """Read the unpublished reply and its scoped accounting state in one snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self._budget(db, budget)
            if not _has_table(db, "openrouter_native_completions"):
                return None
            row = db.execute("""SELECT p.draft,p.digest,a.receipt,a.quote,a.state,g.generation_id
                FROM openrouter_native_completions p JOIN spend_attempts a USING (budget,attempt)
                LEFT JOIN openrouter_pending_charges g USING (budget,attempt)
                WHERE p.budget=? AND p.attempt=? AND a.owner=?""", (budget, key, owner)).fetchone()
            if row is None:
                return None
            pending = json.loads(row["draft"])
            receipt = json.loads(row["receipt"])
            if (contract_digest([budget, owner, key, pending]) != row["digest"]
                    or pending.get("generation") != receipt.get("openrouter_generation_sha256")
                    or pending.get("quote") != json.loads(row["quote"])):
                raise ValueError("The pending native reply no longer matches its bound generation")
            if "openrouter_cancelled" in receipt:
                return None
            if row["state"] == "settled":
                return pending, None, receipt
            if row["state"] != "unknown" or not row["generation_id"]:
                raise ValueError("The pending native reply has no eligible accounting receipt")
            return pending, row["generation_id"], None

    def discard_openrouter_native_completion(self, budget, owner, key):
        with self.journal.transaction(write=True) as db:
            self._budget(db, budget)
            if _has_table(db, "openrouter_native_completions"):
                db.execute("""DELETE FROM openrouter_native_completions WHERE budget=? AND attempt=?
                    AND EXISTS (SELECT 1 FROM spend_attempts WHERE budget=? AND attempt=? AND owner=? AND state='settled')""",
                    (budget, key, budget, key, owner))

    def openrouter_native_completion_state_in(self, db, budget, owner, key):
        """Read the accounting state of a private native reply without opening its payload."""
        if _has_table(db, "openrouter_native_completions"):
            row = db.execute("""SELECT a.state FROM openrouter_native_completions p
                JOIN spend_attempts a USING (budget,attempt) JOIN budgets b ON b.id=p.budget
                WHERE b.workspace=? AND p.budget=? AND p.attempt=? AND a.owner=?
                AND json_type(a.receipt, '$.openrouter_cancelled') IS NULL""",
                (self.workspace, budget, key, owner)).fetchone()
            if row is not None:
                return row["state"]
        return None

    def native_request_reply_state_in(self, db, budget, owner, turn, attempt_at):
        """Locate a staged reply for the given journal cursor without opening its payload."""
        attempt = db.execute("""SELECT json_extract(body,'$.completion.key') AS completion_key
            FROM events WHERE stream=? AND seq=? AND kind='attempt.started'
            AND json_extract(body,'$.completion.spend')=1""", (turn, attempt_at)).fetchone()
        if attempt is not None and isinstance(key := attempt["completion_key"], str):
            if state := self.openrouter_native_completion_state_in(db, budget, owner, key):
                return {"openrouter_native_reply": state}
            if state := self.card_native_completion_state_in(db, budget, owner, key):
                return {"card_native_reply": state}
        return {}

    def _stage_managed_text_completion(self, db, budget, owner, attempt, generation, completion) -> bool:
        parts = owner.split("/", 2)
        if len(parts) != 3 or len(completion["response"].encode(errors="surrogatepass")) > 256 * 1024:
            return False
        kind, stream, request = parts
        if kind == "council":
            fence = db.execute(
                """SELECT kind FROM events WHERE stream=? AND kind IN ('owner.paused','owner.pause_resolved')
                ORDER BY seq DESC LIMIT 1""", (stream,),
            ).fetchone()
            if fence is not None and fence["kind"] == "owner.paused":
                return False
            opening = db.execute(
                """SELECT e.seq FROM events e JOIN streams s ON s.id=e.stream
                WHERE e.stream=? AND s.workspace=? AND s.category='council'
                AND e.kind IN ('seat.started','seat.phase_started','facilitator.started')
                AND json_extract(e.body,'$.budget_owner')=?
                ORDER BY e.seq DESC LIMIT 1""", (stream, self.workspace, owner),
            ).fetchone()
        elif kind == "participant":
            parent, phase_marker, ordinal = request.partition("/phase/")
            if phase_marker:
                ordinal = ordinal.removesuffix("/")
                command, event_kind = f"phase/{parent}/{ordinal}/started", "participant.phase_started"
            else:
                command, event_kind = request, "participant.asked"
            opening = db.execute(
                """SELECT e.seq FROM events e JOIN streams s ON s.id=e.stream
                WHERE e.stream=? AND s.workspace=? AND s.category='conversation-participants'
                AND e.kind=? AND e.command=?
                AND json_extract(e.body,'$.budget_owner')=?
                AND NOT EXISTS (SELECT 1 FROM events f WHERE f.stream=e.stream AND f.command IN (
                    'reply/' || ?, 'leave/' || json_extract(e.body,'$.membership_id')))""",
                (stream, self.workspace, event_kind, command, owner, parent),
            ).fetchone()
        else:
            return False
        if opening is None:
            return False
        encoded = json.dumps(completion, separators=(",", ":"), sort_keys=True)
        digest = contract_digest([generation, opening["seq"], completion])
        db.execute("""CREATE TABLE IF NOT EXISTS openrouter_council_completions (
            budget TEXT NOT NULL, attempt TEXT NOT NULL, start_seq INTEGER NOT NULL,
            completion TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(budget, attempt),
            FOREIGN KEY(budget, attempt) REFERENCES spend_attempts(budget, attempt) ON DELETE CASCADE)""")
        saved = db.execute(
            "SELECT start_seq,digest FROM openrouter_council_completions WHERE budget=? AND attempt=?",
            (budget, attempt),
        ).fetchone()
        if saved is None:
            db.execute("INSERT INTO openrouter_council_completions VALUES (?,?,?,?,?)",
                       (budget, attempt, opening["seq"], encoded, digest))
        elif (saved["start_seq"], saved["digest"]) != (opening["seq"], digest):
            raise ValueError("The OpenRouter attempt already has a different saved completion")
        return True

    def managed_text_completion(self, budget: str, owner: str, start_seq: int) -> tuple[dict, dict] | None:
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self._budget(db, budget)
            if not _has_table(db, "openrouter_council_completions"):
                return None
            rows = db.execute(
                """SELECT a.*, c.completion, c.digest FROM openrouter_council_completions c
                JOIN spend_attempts a USING (budget,attempt)
                WHERE c.budget=? AND a.owner=? AND c.start_seq=? LIMIT 2""",
                (budget, owner, start_seq),
            ).fetchall()
            if len(rows) > 1:
                raise ValueError("Multiple OpenRouter completions match this request")
            if rows:
                attempt = _attempt_record(rows[0])
                completion = json.loads(rows[0]["completion"])
                generation = (attempt["receipt"] or {}).get("openrouter_generation_sha256")
                if generation is None or contract_digest([generation, start_seq, completion]) != rows[0]["digest"]:
                    raise ValueError("The saved OpenRouter completion no longer matches its generation binding")
                return attempt, completion
        return None

    def discard_text_completions(self, db, budget: str, owner: str, *, by_prefix: bool = False) -> None:
        self._budget(db, budget)
        expression = "substr(owner,1,?)=?" if by_prefix else "owner=?"
        params = (len(owner), owner) if by_prefix else (owner,)
        for table in ("openrouter_council_completions", "council_verified_text_replies"):
            if not _has_table(db, table):
                continue
            db.execute(
                f"""DELETE FROM {table} WHERE budget=? AND attempt IN (
                    SELECT attempt FROM spend_attempts WHERE budget=? AND {expression})""", (budget, budget, *params),
            )

    def openrouter_attempt(self, budget: str, attempt: str) -> tuple[dict, str | None]:
        """Read a bound managed charge and its private recovery ID from one snapshot."""
        from llmcore.providers.openrouter_spending import OPENROUTER_MANAGED_BILLING

        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self._budget(db, budget)
            row = db.execute(
                "SELECT * FROM spend_attempts WHERE budget=? AND attempt=?", (budget, attempt),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown spending attempt in this budget")
            report = _attempt_record(row)
            if report["quote"].get("charge_basis") != OPENROUTER_MANAGED_BILLING:
                raise ValueError("This attempt has no OpenRouter managed charge quote")
            if not (report["receipt"] or {}).get("openrouter_generation_sha256"):
                raise ValueError("This attempt has no bound OpenRouter generation")
            if report["state"] == "unknown" and _has_table(db, "openrouter_pending_charges"):
                pending = db.execute(
                    "SELECT generation_id FROM openrouter_pending_charges WHERE budget=? AND attempt=?",
                    (budget, attempt),
                ).fetchone()
                if pending is not None:
                    return report, pending["generation_id"]
            return report, None

    def finish(self, budget, owner, attempt, usage, model, *, charge=None, write_timeout=None, allow_cancelled=False):
        with self.journal.write_receipts(timeout=write_timeout, reuse_with_timeout=True) as db:
            self._finish_in(db, budget, owner, attempt, usage, model, charge=charge, allow_cancelled=allow_cancelled)

    def _finish_in(self, db, budget, owner, attempt, usage, model, *, charge=None, allow_cancelled=False):
        row = self._dispatched_attempt(db, budget, owner, attempt)
        q = json.loads(row["quote"])
        record, amount = {"usage": usage, "model": model}, None
        if "charge_basis" in q or charge is not None:
            from llmcore.providers.openrouter_spending import OPENROUTER_MANAGED_BILLING, managed_charge_receipt

            if q.get("charge_basis") != OPENROUTER_MANAGED_BILLING or usage is not None or model is not None:
                raise ValueError("A managed OpenRouter attempt requires its verified charge")
            saved = json.loads(row["receipt"] or "{}")
            generation = saved.get("openrouter_generation_sha256")
            if charge is not None:
                if not generation:
                    raise ValueError("No OpenRouter generation is bound to this attempt")
                record, amount = managed_charge_receipt(
                    q, generation, charge, **({"allow_cancelled": True} if allow_cancelled else {}),
                )
            elif row["state"] in {"settled", "overrun"}:
                return
            elif generation:
                record.update(charge_basis=OPENROUTER_MANAGED_BILLING, openrouter_generation_sha256=generation)
            if "openrouter_rejection_status" in saved:
                record["openrouter_rejection_status"] = saved["openrouter_rejection_status"]
        elif usage is not None:
            if (
                model != q["model"]
                or set(usage) != {"prompt_tokens", "completion_tokens"}
                or any(type(v) is not int or v < 0 for v in usage.values())
            ):
                raise ValueError("Invalid provider usage receipt")
            amount = (
                usage["prompt_tokens"] * q["input_nusd"]
                + usage["completion_tokens"] * q["output_nusd"]
            )
        receipt = json.dumps(record, sort_keys=True, separators=(",", ":"))
        if receipt == row["receipt"]:
            return
        if row["state"] in {"settled", "overrun"}:
            raise ValueError("Conflicting settlement receipt")
        state = "unknown"
        if amount is not None:
            usage = record["usage"]
            state = ("overrun" if amount > row["ceiling"] or usage["prompt_tokens"] > q["input_limit"]
                     or usage["completion_tokens"] > q["output_limit"] else "settled")
        db.execute(
            "UPDATE spend_attempts SET state=?, receipt=?, amount=? WHERE budget=? AND attempt=?",
            (state, receipt, str(amount) if amount is not None else None, budget, attempt),
        )
        if charge is not None and _has_table(db, "openrouter_pending_charges"):
            db.execute("DELETE FROM openrouter_pending_charges WHERE budget=? AND attempt=?", (budget, attempt))



    def require_settled(self, budget, owner, attempt, model, usage, *, quote=None, generation_sha256=None, reported_fee_usd=None):
        """Verify a saved reply against its scoped, within-quote ledger receipt."""
        with self.journal.transaction() as db:
            self.check_settled(db, budget, owner, attempt, model, usage, quote=quote, generation_sha256=generation_sha256,
                               reported_fee_usd=reported_fee_usd)

    def check_settled(self, db, budget, owner, attempt, model, usage, *, quote=None, generation_sha256=None,
                      reported_fee_usd=None, configured_instance=None) -> int:
        """Verify within the caller's transaction and return the settled amount in nanoUSD."""
        if any(type(count) is not int or count < 0 for count in usage.values()):
            raise ValueError("Invalid saved provider usage")
        self._budget(db, budget)
        row = db.execute(
            "SELECT state, receipt, quote, amount FROM spend_attempts WHERE budget=? AND attempt=? AND owner=?",
            (budget, attempt, owner),
        ).fetchone()
        if not row or row["state"] != "settled":
            raise ValueError("The saved provider reply has no matching within-budget settlement")
        actual = json.loads(row["quote"])
        record = json.loads(row["receipt"] or "null")
        # Legacy card-priced direct charges lacked an instance. The host checks
        # their original request binding and the verified saved reply separately.
        if configured_instance is not None and (
            actual.get("configured_instance", configured_instance), actual.get("model")
        ) != (configured_instance, model):
            raise ValueError("The charge belongs to a different configured instance or model")
        managed = "charge_basis" in actual
        if managed:
            if (quote is None or not generation_sha256 or not record or record.get("charge_basis") != actual["charge_basis"]
                    or "openrouter_cancelled" in record
                    or "openrouter_rejection_status" in record
                    or record.get("openrouter_generation_sha256") != generation_sha256
                    or record.get("model") != model or record.get("usage") != usage or "reported_fee_usd" not in record
                    or record.get("billed_model") != actual.get("canonical_model")
                    or (reported_fee_usd is not None and record["reported_fee_usd"] != reported_fee_usd)):
                raise ValueError("The saved provider reply has no matching managed generation settlement")
        elif generation_sha256 is not None or reported_fee_usd is not None or record != {"model": model, "usage": usage}:
            raise ValueError("The saved provider reply has no matching within-budget settlement")
        if quote is not None and managed:
            if actual != quote:
                raise ValueError("The charge differs from the exact managed endpoint quote")
        elif quote is not None:
            require_pool_quote(actual, quote)
        return int(row["amount"])


class BudgetGuard:
    def __init__(self, ledger, budget, owner, output_limit, *, attempt_limit=None, check_admission=None,
                 accounting_wait_seconds=LEGACY_ACCOUNTING_WAIT_SECONDS, settlement_wait_seconds=None):
        self.ledger = ledger
        self.budget = budget
        self.owner = owner
        self.output_limit = output_limit
        self.accounting_wait_seconds = accounting_wait_seconds
        self._settlement_wait_seconds = settlement_wait_seconds
        self.admissions = 0
        self.reservation_waits = 0
        self.reservation_wait_seconds = 0.0
        self._peer_attempts: set[str] = set()
        self.openrouter_completion_staged = False
        self.verified_text_reply_staged = False
        self._staged_council_attempt = None
        self.attempt_limit = attempt_limit
        self._check_admission = check_admission
        self._slots_taken = 0

    @staticmethod
    def failure_status(exc: Exception) -> str | None:
        from llmcore.routing import reservations

        if isinstance(exc, reservations.SpendUnconfirmed):
            return "budget_unconfirmed"
        if isinstance(exc, reservations.SpendError):
            from wairu.sessions.council_search import RANKED_SEARCH_REVOKED, SearchGrantRevoked

            if (isinstance(exc, getattr(reservations, "SpendAdmissionUnavailable", ()))
                    or _is_contention(exc.__cause__)):
                return BUDGET_ADMISSION_BUSY
            return RANKED_SEARCH_REVOKED if isinstance(exc.__cause__, SearchGrantRevoked) else "budget_denied"
        return None

    @property
    def settlement_wait_seconds(self):
        return self._settlement_wait_seconds

    def _card_receipt_writer(self, timeout: int | None = None):
        batch = _CARD_SETTLEMENTS.get()
        if (batch is not None and batch.journal is self.ledger.journal and self.owner.startswith("swarm/")
                and batch.loop is asyncio.get_running_loop()):
            return batch.writer(timeout)
        return None

    @property
    def requires_admission_before_input(self) -> bool:
        return self._check_admission is not None or self.attempt_limit is not None

    async def has_unconfirmed(self):
        return bool(self.admissions) and await asyncio.to_thread(self.ledger.has_unconfirmed, self.budget, self.owner)

    async def admit(self, attempt, quote):
        if quote.output_limit > self.output_limit:
            raise ValueError("Attempt exceeds the bound request's output-token cap")
        if self.attempt_limit is not None and self._slots_taken >= self.attempt_limit:
            raise ValueError("This operation reached its spending attempt limit")
        self._slots_taken += 1
        reserve = partial(
            self.ledger.reserve, self.budget, self.owner, attempt, quote, dispatch=True,
            check_admission=self._check_admission,
        )
        peers = self.ledger._peer_reservations
        try:
            if peers is not None:
                cancelled = await self._admit_with_peers(peers, attempt, quote.ceiling_nusd, reserve)
            elif not hasattr(quote, "charge_basis") and (write := self._card_receipt_writer()):
                _, cancelled = await drain_write(write(lambda db: reserve(_db=db)))
            else:
                _, cancelled = await drain_write(self.ledger.journal.run_write(reserve))
        except sqlite3.OperationalError as exc:
            if _is_contention(exc):
                from llmcore.routing import reservations

                if unavailable := getattr(reservations, "SpendAdmissionUnavailable", None):
                    raise unavailable("The workspace journal is busy during budget admission") from exc
            raise
        self.admissions += 1
        if cancelled:
            raise cancelled

    async def _admit_with_peers(self, peers: _PeerReservations, attempt: str, ceiling: int, reserve):
        from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
        from wairu.sessions.swarm_scheduling import POLL_SECONDS, live_swarm_budget_ticket, set_peer_budget_wait_in

        journal = self.ledger.journal
        active = live_swarm_budget_ticket(journal, self.ledger.workspace, self.owner)
        published = False

        def clear_on_admission(db):
            if self._check_admission is not None:
                self._check_admission(db)
            if active is not None:
                set_peer_budget_wait_in(db, active[0], None)

        def try_reserve():
            try:
                if published:
                    reserve(check_admission=clear_on_admission)
                else:
                    reserve()
            except (_ReservationFundsError, BudgetDispatchPaused, StopBeforeDispatch) as denial:
                return denial
            return None

        def publish_wait(denial):
            ticket, (turn_id, sequence) = active
            evidence = {"turn_id": turn_id, "attempt_sequence": sequence, "denial": denial}
            try:
                with journal.write_receipts(timeout=0) as db:
                    set_peer_budget_wait_in(db, ticket, evidence)
            except (sqlite3.Error, OSError):
                # A live observation must never change the admission decision.
                return False
            return True

        clock = asyncio.get_running_loop().time
        while True:
            # Serialize the admission and its local registration. A later peer
            # must see peers whose hold SQLite already includes in its balance.
            async with peers.lock:
                changed = peers.changed
                denial, cancelled = await drain_write(self.ledger.journal.run_write(try_reserve))
                if denial is None:
                    if not cancelled:
                        peers.active[self.budget, attempt] = ceiling
                        self._peer_attempts.add(attempt)
                    return cancelled
                if cancelled:
                    raise cancelled
                if isinstance(denial, StopBeforeDispatch):
                    raise asyncio.CancelledError(MEMBER_STOP)
                if isinstance(denial, _ReservationFundsError):
                    if changed.is_set():
                        continue
                    if peers.releasable(self.budget, self._peer_attempts) < denial.shortfall:
                        raise denial
            if isinstance(denial, BudgetDispatchPaused):
                # The active slot is still waiting before dispatch. The views
                # use the hold to show why it cannot send, even after a peer settles.
                await asyncio.sleep(POLL_SECONDS)
                continue
            started = clock()
            self.reservation_waits += 1
            try:
                if active is not None and not published:
                    published = await journal.run_write(publish_wait, denial.denial)
                await changed.wait()
            finally:
                self.reservation_wait_seconds += clock() - started

    def retire_peer_reservations(self) -> None:
        """Stop counting this request's live holds when it leaves the coordinator."""
        if peers := self.ledger._peer_reservations:
            for attempt in self._peer_attempts:
                peers.finished(self.budget, attempt)
            self._peer_attempts.clear()

    async def bind_openrouter_generation(self, attempt, generation_id):
        generation, cancelled = await drain_write(self.ledger.journal.run_write(
            self.ledger.bind_openrouter_generation, self.budget, self.owner, attempt, generation_id,
        ))
        if cancelled:
            raise cancelled
        return generation

    async def bind_openrouter_rejection(self, attempt, generation_id, status_code):
        _, cancelled = await drain_write(self.ledger.journal.run_write(
            self.ledger.bind_openrouter_rejection, self.budget, self.owner, attempt, generation_id, status_code,
        ))
        if cancelled:
            raise cancelled

    def openrouter_lookup_observer(self, attempt):
        active = _OPENROUTER_ACCOUNTING.get()
        return active[1] if active and self._matches_accounting_scope(active[0], attempt) else None

    def defer_openrouter_accounting(self, attempt):
        active = _OPENROUTER_ACCOUNTING.get()
        return bool(active and active[2] and self._matches_accounting_scope(active[0], attempt))

    def _matches_accounting_scope(self, scope, attempt):
        return scope == attempt or (scope is self and self._staged_council_attempt == attempt)

    async def stage_openrouter_completion(self, attempt, generation_id, response, reported_model, destination_revision,
                                          *, finish_reason=None):
        result, cancelled = await drain_write(self.ledger.journal.run_write(
            self.ledger.stage_openrouter_completion, self.budget, self.owner,
            attempt, generation_id, response, reported_model, destination_revision, finish_reason=finish_reason,
        ))
        self.openrouter_completion_staged = result[1]
        self._staged_council_attempt = attempt if result[1] else None
        if cancelled:
            raise cancelled
        return result

    async def stage_openrouter_native_completion(self, key, generation_id, pending):
        result, cancelled = await drain_write(self.ledger.journal.run_write(
            self.ledger.stage_openrouter_native_completion, self.budget, self.owner, key, generation_id, pending,
        ))
        if cancelled:
            raise cancelled
        return result[1]

    async def read_openrouter_native_completion(self, key):
        return await asyncio.to_thread(self.ledger.read_openrouter_native_completion, self.budget, self.owner, key)

    async def discard_openrouter_native_completion(self, key):
        await asyncio.to_thread(self.ledger.discard_openrouter_native_completion, self.budget, self.owner, key)

    async def stage_card_native_completion(self, attempt, pending):
        journal = self.ledger.journal

        async def stage_batched(write):
            encoded = await asyncio.to_thread(
                self.ledger._encode_card_native_completion, self.budget, self.owner, attempt, pending,
            )
            if encoded is None:
                return False
            return await write(lambda db: self.ledger._stage_card_native_completion_in(
                db, self.budget, self.owner, attempt, pending, encoded,
            ))

        if write := self._card_receipt_writer(self._settlement_wait_seconds):
            operation = stage_batched(write)
        else:
            operation = journal.run_write(
                self.ledger.stage_card_native_completion, self.budget, self.owner, attempt, pending,
                write_timeout=self._settlement_wait_seconds,
            )
        retained, cancelled = await drain_write(operation)
        if cancelled:
            raise cancelled
        return retained

    async def read_card_native_completion(self, attempts):
        return await asyncio.to_thread(self.ledger.read_card_native_completion, self.budget, self.owner, attempts)

    async def discard_card_native_completion(self, attempt):
        journal = self.ledger.journal
        if write := self._card_receipt_writer():
            await write(lambda db: self.ledger._discard_card_native_completion_in(
                db, self.budget, self.owner, attempt,
            ))
        else:
            await journal.run_write(self.ledger.discard_card_native_completion, self.budget, self.owner, attempt)

    async def finish(self, attempt, *, usage, model, charge=None):
        options = {"charge": charge} if charge is not None else {}
        if self._settlement_wait_seconds is not None and (usage is not None or charge is not None):
            options["write_timeout"] = self._settlement_wait_seconds
        journal = self.ledger.journal
        try:
            if charge is None and usage is not None and (write := self._card_receipt_writer(self._settlement_wait_seconds)):
                operation = write(lambda db: self.ledger._finish_in(
                    db, self.budget, self.owner, attempt, usage, model,
                ))
            else:
                operation = journal.run_write(self.ledger.finish, self.budget, self.owner, attempt, usage, model, **options)
            _, cancelled = await drain_write(operation)
        finally:
            self._peer_attempts.discard(attempt)
            if peers := self.ledger._peer_reservations:
                peers.finished(self.budget, attempt)
        if cancelled:
            raise cancelled

    async def require_settled(self, *, attempt, model, prompt_tokens, completion_tokens, quote=None, generation_sha256=None,
                              reported_fee_usd=None):
        await asyncio.to_thread(
            self.ledger.require_settled, self.budget, self.owner, attempt, model,
            {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}, quote=quote, generation_sha256=generation_sha256,
            reported_fee_usd=reported_fee_usd,
        )
