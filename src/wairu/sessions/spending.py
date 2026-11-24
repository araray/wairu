"""Workspace-scoped SQLite reservations shared by council seats and swarm workers."""

from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from wairu.sessions.journal import SessionJournal

if TYPE_CHECKING:
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.swarm_routes import MemberRoute
    from wairu.sessions.swarm_scheduling import MemberSchedule

_MAX = 2**63 - 1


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


async def bind_coding_spend(client, receipts, budget_id: str, *, provider=None, model=None):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_routes import MemberRoute

    if getattr(client, "supports_saved_guarded_streams", False) is not True:
        raise UnsettledTurn("contract_changed", "This llmcore build lacks saved guarded streams")
    require_guarded_chat(client, stream=True)
    ledger = BudgetLedger(receipts.journal, receipts.workspace)
    guard = await asyncio.to_thread(ledger.bind, budget_id, receipts.budget_owner)
    active = client.get_provider(provider)
    instance = provider or active.get_name()
    selected = client.preview_chat_target(
        f"{instance}:{model or active.default_model}#{instance}",
        guarded_output_tokens=guard.output_limit, guarded_stream=True,
    )
    if not selected.instance:
        raise UnsettledTurn("contract_changed", "The budgeted model has no configured instance")
    return guard, MemberRoute(f"{selected.instance}/{selected.model}", selected.provider, selected.instance)


async def guarded_turn_schedule(
    client: Any, receipts: CodingReceipts, route: MemberRoute | CodingPool,
) -> MemberSchedule | None:
    """Queue grouped attempts while the recorded turn holds its existing lease."""
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_scheduling import RouteScheduler, SchedulePaused
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    scheduler = RouteScheduler(receipts.journal, receipts.workspace)
    instances = {offer["instance"] for offer in route.offers} if isinstance(route, CodingPool) else {route.instance}
    groups = await asyncio.to_thread(scheduler.capacities)
    scheduled = any(instances.intersection(group["instances"]) for group in groups)
    if scheduled:
        try:
            require_guarded_chat(client, stream=True, scheduled=True)
        except ValueError as exc:
            raise UnsettledTurn("contract_changed", str(exc)) from exc
    generation = receipts.tail
    if scheduled or receipts.provider_attempt:
        # A resumed turn may have lost its previous slot while the coordinator
        # was down, even if the owner removed the relevant group since then.
        await asyncio.to_thread(scheduler.start_generation, receipts.id, generation, recover_existing=True)
    if not scheduled:
        return None

    def check_admission(db):
        if cancellation_requested_in(db, receipts.workspace, receipts.id):
            raise SchedulePaused("Cancellation is queued for this turn")

    # An approval may remain open between requests. The turn's cancellation
    # and the provider's own timeouts govern its lifetime.
    return scheduler.bind(
        receipts.id, generation, 1, float("inf"), check_admission=check_admission, shared_only=True,
    )


class BudgetLedger:
    def __init__(
        self, journal: SessionJournal, workspace: str, *, owner_limit: tuple[str, int] | None = None,
    ) -> None:
        if owner_limit is not None:
            prefix, cap = owner_limit
            if not prefix or type(cap) is not int or not 0 < cap <= _MAX:
                raise ValueError("Invalid spending limit for this operation")
        self.journal = journal
        self.workspace = workspace
        self.owner_limit = owner_limit

    def create(self, cap: int, output_limit: int) -> str:
        if (
            type(cap) is not int
            or not 0 < cap <= _MAX
            or type(output_limit) is not int
            or not 0 < output_limit <= _MAX
        ):
            raise ValueError("Invalid spending or output limit")
        budget = uuid.uuid4().hex
        with self.journal.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS budgets (
                id TEXT PRIMARY KEY, workspace TEXT NOT NULL, cap INTEGER NOT NULL, output_limit INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS spend_attempts (
                budget TEXT NOT NULL REFERENCES budgets(id), attempt TEXT NOT NULL, owner TEXT NOT NULL,
                quote TEXT NOT NULL, ceiling INTEGER NOT NULL, state TEXT NOT NULL, receipt TEXT, amount TEXT,
                PRIMARY KEY(budget, attempt))""")
            db.execute(
                "INSERT INTO budgets VALUES (?, ?, ?, ?)",
                (budget, self.workspace, cap, output_limit),
            )
        return budget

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
    def _totals(db, budget, owner_prefix=None):
        held = spent = 0
        breached = False
        query = "SELECT state, ceiling, amount FROM spend_attempts WHERE budget=?"
        params = (budget,)
        if owner_prefix is not None:
            query += " AND substr(owner,1,?)=?"
            params += (len(owner_prefix), owner_prefix)
        for state, ceiling, amount in db.execute(query, params):
            if state in {"reserved", "started", "unknown"}:
                held += ceiling
            elif state in {"settled", "overrun"}:
                spent += int(amount)
                breached |= state == "overrun"
        return held, spent, breached

    def status(self, budget: str, *, attempts: bool = False, owner_prefix: str | None = None) -> dict:
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            return self.status_in(db, budget, attempts=attempts, owner_prefix=owner_prefix)

    def status_in(self, db, budget: str, *, attempts: bool = False, owner_prefix: str | None = None) -> dict:
        """Read the shared balance and optionally project operation-scoped attempt receipts."""
        row = self._budget(db, budget)
        held, spent, breached = self._totals(db, budget)
        summary = {
            "budget_id": budget,
            "unit": "nanoUSD",
            "limit": row["cap"],
            "held": held,
            "settled": spent,
            "available": 0 if breached else max(0, row["cap"] - held - spent),
            "output_token_limit": row["output_limit"],
            "quote_breached": breached,
        }
        if attempts:
            query = "SELECT * FROM spend_attempts WHERE budget=?"
            params = (budget,)
            if owner_prefix is not None:
                query += " AND substr(owner,1,?)=?"
                params += (len(owner_prefix), owner_prefix)
            summary["attempts"] = [
                {
                    "id": r["attempt"],
                    "owner": r["owner"],
                    "state": r["state"],
                    "ceiling": r["ceiling"],
                    "quote": json.loads(r["quote"]),
                    "receipt": json.loads(r["receipt"]) if r["receipt"] else None,
                    "settled": int(r["amount"]) if r["amount"] is not None else None,
                }
                for r in db.execute(query + " ORDER BY rowid", params)
            ]
        return summary

    def bind(self, budget: str, owner: str, *, attempt_limit: int | None = None) -> BudgetGuard:
        with self.journal.transaction() as db:
            output = self._budget(db, budget)["output_limit"]
        return BudgetGuard(self, budget, owner, output, attempt_limit=attempt_limit)

    def attempt_state(self, budget: str, owner: str, attempt: str) -> str | None:
        """Read one admission from a consistent workspace budget snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self._budget(db, budget)
            row = db.execute(
                "SELECT owner,state FROM spend_attempts WHERE budget=? AND attempt=?", (budget, attempt),
            ).fetchone()
            if row is not None and row["owner"] != owner:
                raise ValueError("The spending attempt belongs to another operation")
            return row["state"] if row is not None else None

    def reserve(self, budget, owner, attempt, quote, *, dispatch=False):
        ceiling = quote.ceiling_nusd
        if type(ceiling) is not int or not 0 <= ceiling <= _MAX:
            raise ValueError("Invalid USD reservation")
        fields = asdict(quote)
        if fields.get("configured_instance") is None:
            fields.pop("configured_instance", None)
        encoded = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        if self.owner_limit is not None and not owner.startswith(self.owner_limit[0]):
            raise ValueError("Spending attempt falls outside this operation")
        with self.journal.transaction(write=True) as db:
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
            held, spent, breached = self._totals(db, budget)
            if breached or ceiling + held + spent > row["cap"]:
                raise ValueError("Shared budget has insufficient unreserved funds")
            if self.owner_limit is not None:
                prefix, cap = self.owner_limit
                held, spent, breached = self._totals(db, budget, prefix)
                if breached or ceiling + held + spent > cap:
                    raise ValueError("Workflow item budget has insufficient unreserved funds")
            if quote.output_limit > row["output_limit"]:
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

    def finish(self, budget, owner, attempt, usage, model):
        with self.journal.transaction(write=True) as db:
            self._budget(db, budget)
            row = db.execute(
                "SELECT * FROM spend_attempts WHERE budget=? AND attempt=? AND owner=?",
                (budget, attempt, owner),
            ).fetchone()
            if not row or row["state"] in {"reserved", "released"}:
                raise ValueError("No dispatched attempt for this owner")
            receipt = json.dumps(
                {"usage": usage, "model": model}, sort_keys=True, separators=(",", ":")
            )
            if receipt == row["receipt"]:
                return
            if row["state"] in {"settled", "overrun"}:
                raise ValueError("Conflicting settlement receipt")
            q = json.loads(row["quote"])
            state, amount = "unknown", None
            if usage is not None:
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
                state = (
                    "overrun"
                    if amount > row["ceiling"]
                    or usage["prompt_tokens"] > q["input_limit"]
                    or usage["completion_tokens"] > q["output_limit"]
                    else "settled"
                )
            db.execute(
                "UPDATE spend_attempts SET state=?, receipt=?, amount=? WHERE budget=? AND attempt=?",
                (state, receipt, str(amount) if amount is not None else None, budget, attempt),
            )


    def require_settled(self, budget, owner, attempt, model, usage, *, quote=None):
        """Verify a saved reply against its scoped, within-quote ledger receipt."""
        with self.journal.transaction() as db:
            self.check_settled(db, budget, owner, attempt, model, usage, quote=quote)

    def check_settled(self, db, budget, owner, attempt, model, usage, *, quote=None):
        """Verify within the caller's transaction, including approval writes."""
        if any(type(count) is not int or count < 0 for count in usage.values()):
            raise ValueError("Invalid saved provider usage")
        self._budget(db, budget)
        row = db.execute(
            "SELECT state, receipt, quote FROM spend_attempts WHERE budget=? AND attempt=? AND owner=?",
            (budget, attempt, owner),
        ).fetchone()
        if (
            not row or row["state"] != "settled"
            or json.loads(row["receipt"] or "null") != {"model": model, "usage": usage}
        ):
            raise ValueError("The saved provider reply has no matching within-budget settlement")
        if quote is not None:
            actual = json.loads(row["quote"])
            limit = actual.pop("output_limit", None)
            expected = {key: value for key, value in quote.items() if key != "output_limit"}
            if actual != expected or type(limit) is not int or not 0 < limit <= quote["output_limit"]:
                raise ValueError("The charge differs from the recorded pool tariff or configured instance")


class BudgetGuard:
    def __init__(self, ledger, budget, owner, output_limit, *, attempt_limit=None):
        self.ledger = ledger
        self.budget = budget
        self.owner = owner
        self.output_limit = output_limit
        self.admissions = 0
        self.attempt_limit = attempt_limit
        self._slots_taken = 0

    @staticmethod
    def failure_status(exc: Exception) -> str | None:
        from llmcore.routing.reservations import SpendError, SpendUnconfirmed

        if isinstance(exc, SpendUnconfirmed):
            return "budget_unconfirmed"
        return "budget_denied" if isinstance(exc, SpendError) else None

    async def admit(self, attempt, quote):
        if self.attempt_limit is not None and self._slots_taken >= self.attempt_limit:
            raise ValueError("This operation reached its spending attempt limit")
        # Consume the slot before awaiting the writer. A reservation may still
        # commit if the caller is cancelled during that await.
        self._slots_taken += 1
        await asyncio.to_thread(
            self.ledger.reserve, self.budget, self.owner, attempt, quote, dispatch=True
        )
        self.admissions += 1

    async def finish(self, attempt, *, usage, model):
        await asyncio.to_thread(self.ledger.finish, self.budget, self.owner, attempt, usage, model)

    async def require_settled(self, *, attempt, model, prompt_tokens, completion_tokens, quote=None):
        await asyncio.to_thread(
            self.ledger.require_settled, self.budget, self.owner, attempt, model,
            {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}, quote=quote,
        )
