"""FIFO admission and adaptive concurrency for model calls."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from collections.abc import Set
from contextlib import asynccontextmanager, contextmanager
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from sqlite3 import Connection, Error as SQLiteError, OperationalError, Row
from threading import Lock
from typing import Callable, Generic, TypeVar
from weakref import WeakValueDictionary

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal, _is_contention, drain_write
from wairu.sessions.provider_failure import provider_failure_metadata, service_retry_after
from wairu.sessions.resilience import ErrorClass, classify, retry_after_hint
from wairu.sessions.swarm_capacity import (
    ACCOUNT_SCOPE,
    account_cooldown,
    account_for_slot,
    capacity_blockers,
    capacity_limits,
    cool_account,
    enable_capacity,
    list_capacity,
    remove_capacity,
    replace_capacity,
)
from wairu.sessions.swarm_control import (
    MEMBER_STOP,
    StopBeforeDispatch,
    dispatch_hold_in,
    ensure_dispatch_control,
    ensure_stop_table,
)
from wairu.sessions.swarm_overload import (
    RouteOverload,
    configure_overload,
    enable_overload,
    observe_overload,
    overload_gate,
    overload_status,
)

MAX_ROUTE_CALLS = 3
RECOVERY_SECONDS = 180
SHRINK_INTERVAL = 2
POLL_SECONDS = 0.15
logger = logging.getLogger(__name__)
_wait_observer: ContextVar[Callable[[str, str, str], None] | None] = ContextVar("route_wait_observer", default=None)
_active_ticket: ContextVar[tuple[MemberSchedule, str] | None] = ContextVar("swarm_active_ticket", default=None)
_worker_request: ContextVar[tuple[str, int] | None] = ContextVar("swarm_budget_observed_request", default=None)
_tree_scheduler: ContextVar[tuple[str, asyncio.AbstractEventLoop, RouteScheduler] | None] = ContextVar(
    "swarm_tree_scheduler", default=None,
)
_DISPATCH_REFUSED = "refused_before_dispatch"
_DISPATCH_CANCELLED = "cancelled_before_dispatch"
_SOURCE_REFUSED = "source_changed_before_dispatch"
_CHECK_ABORTS = {_DISPATCH_REFUSED, _DISPATCH_CANCELLED, _SOURCE_REFUSED}
_NO_DISPATCH_AFTER_GRANT = f"'expired_before_dispatch','{_DISPATCH_REFUSED}','{_DISPATCH_CANCELLED}','{_SOURCE_REFUSED}'"
_ADMISSION_COUNT = f"count(CASE WHEN state NOT IN ({_NO_DISPATCH_AFTER_GRANT}) THEN started_at END)"
_UNSENT_COUNT = f"sum(state IN ('queued','held','abandoned','cancelled','expired',{_NO_DISPATCH_AFTER_GRANT}))"


@contextmanager
def observe_schedule_wait(observer: Callable[[str, str, str], None] | None):
    token = _wait_observer.set(observer)
    try:
        yield
    finally:
        _wait_observer.reset(token)


@contextmanager
def observe_swarm_budget_request(request: tuple[str, int] | None):
    token = _worker_request.set(request)
    try:
        yield
    finally:
        _worker_request.reset(token)


def live_swarm_budget_ticket(
    journal: SessionJournal, workspace: str, owner: str,
) -> tuple[str, tuple[str, int]] | None:
    """Locate the active route ticket of this exact recorded worker request."""
    if (active := _active_ticket.get()) and (request := _worker_request.get()):
        schedule, token = active
        expected = f"swarm/{schedule.batch}/generation/{schedule.generation}/member/{schedule.member}"
        if owner == expected and schedule.scheduler.journal is journal and schedule.scheduler.workspace == workspace:
            return token, request
    return None


def set_peer_budget_wait_in(db: Connection, token: str, evidence: dict | None) -> None:
    db.execute("UPDATE swarm_slots SET peer_budget_wait=? WHERE id=? AND state='active'",
               (json.dumps(evidence) if evidence is not None else None, token))


class ScheduleDeadline(ValueError):
    """A provider attempt cannot start within this generation's wall deadline."""


class _ExpiredTicket(ScheduleDeadline):
    """The admission transaction already recorded this exact unsent expiry."""


class SchedulePaused(ValueError):
    """The coordinator fenced this request before dispatch."""


class _StoppedTicket(StopBeforeDispatch):
    """The operator's stop already retired the exact unsent ticket."""


def _ensure_scheduling(db: Connection) -> None:
    ensure_dispatch_control(db)
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_routes (
        workspace TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
        capacity INTEGER NOT NULL, strikes INTEGER NOT NULL DEFAULT 0,
        blocked_until REAL NOT NULL DEFAULT 0, last_shrink REAL,
        probe_after REAL NOT NULL DEFAULT 0, PRIMARY KEY(workspace,provider,model))""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_route_limits (
        workspace TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, ceiling INTEGER NOT NULL,
        PRIMARY KEY(workspace,provider,model))""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_slots (
        seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, workspace TEXT NOT NULL,
        provider TEXT NOT NULL, model TEXT NOT NULL, batch TEXT NOT NULL, generation INTEGER NOT NULL,
        member INTEGER NOT NULL, state TEXT NOT NULL, queued_at REAL NOT NULL,
        started_at REAL, ended_at REAL, request_start_seq INTEGER, request_stream TEXT, peer_budget_wait TEXT,
        source_refusal TEXT)""")
    columns = _slot_columns(db)
    if "request_start_seq" not in columns:
        db.execute("ALTER TABLE swarm_slots ADD COLUMN request_start_seq INTEGER")
    if "request_stream" not in columns:
        db.execute("ALTER TABLE swarm_slots ADD COLUMN request_stream TEXT")
    if "peer_budget_wait" not in columns:
        db.execute("ALTER TABLE swarm_slots ADD COLUMN peer_budget_wait TEXT")
    if "source_refusal" not in columns:
        db.execute("ALTER TABLE swarm_slots ADD COLUMN source_refusal TEXT")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_route
        ON swarm_slots(workspace,provider,model,state,seq)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_batch
        ON swarm_slots(workspace,batch,generation)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_request
        ON swarm_slots(workspace,batch,request_start_seq) WHERE request_start_seq IS NOT NULL""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_worker_request
        ON swarm_slots(request_stream,request_start_seq) WHERE request_stream IS NOT NULL""")
    enable_capacity(db)
    enable_overload(db)


def _configured_route_ceiling(db: Connection, key: tuple[str, str, str]) -> int | None:
    row = db.execute("SELECT ceiling FROM swarm_route_limits WHERE workspace=? AND provider=? AND model=?", key).fetchone()
    return row["ceiling"] if row is not None else None


def queued_before_dispatch(db: Connection, workspace: str, turn: str, attempt: int) -> bool:
    """Prove that this recorded attempt stopped before handing off to a provider."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_slots' AND type='table'").fetchone():
        return False
    row = db.execute(
        f"""SELECT {_ADMISSION_COUNT} AS admitted,{_UNSENT_COUNT} AS waited FROM swarm_slots
        WHERE workspace=? AND batch=? AND generation=?""",
        (workspace, turn, attempt),
    ).fetchone()
    return bool(row["waited"]) and row["admitted"] == 0


def _slot_columns(db: Connection) -> set[str]:
    return {row["name"] for row in db.execute("PRAGMA table_info('swarm_slots')")}


def queued_requests_before_dispatch_in(db: Connection, workspace: str, batch: str, members: dict[int, int]) -> set[int]:
    """Prove exact recorded request starts never handed off a ticket to a provider."""
    if not members or "request_start_seq" not in _slot_columns(db):
        return set()
    return {row["request_start_seq"] for row in db.execute(f"""
        SELECT request_start_seq,min(member) AS first,max(member) AS last
        FROM swarm_slots WHERE workspace=? AND batch=? AND request_start_seq IS NOT NULL
        AND request_start_seq IN (SELECT value FROM json_each(?))
        GROUP BY request_start_seq HAVING {_ADMISSION_COUNT}=0 AND {_UNSENT_COUNT}>0
    """, (workspace, batch, json.dumps(list(members))))
        if row["first"] == row["last"] == members[row["request_start_seq"]]}


def worker_request_waited_without_dispatch(db: Connection, workspace: str, batch: str, generation: int,
                                           member: int, turn: str, sequence: int) -> bool:
    if "request_stream" not in _slot_columns(db):
        return False
    row = db.execute(f"""SELECT {_ADMISSION_COUNT} AS admitted,{_UNSENT_COUNT} AS waited
        FROM swarm_slots WHERE workspace=? AND batch=? AND generation=? AND member=?
        AND request_stream=? AND request_start_seq=?""", (workspace, batch, generation, member, turn, sequence)).fetchone()
    return bool(row["waited"]) and row["admitted"] == 0


def _recorded_source_refusal(row):
    from wairu.sessions.live_native_sources import WORKTREE_RETRY_SOURCES
    from wairu.sessions.summary_live_sources import _relative_path, _revision
    from wairu.sessions.swarm_darwin_live_sources import LIVE_SOURCE_RECEIPT

    try:
        observation = json.loads(row["source_refusal"])
        attempt = json.loads(row["attempt"])
    except (TypeError, ValueError):
        return None
    if (not isinstance(observation, dict) or observation.keys() != {"path", "state"}
            or not _relative_path(path := observation["path"]) or not path.isprintable()
            or observation["state"] not in ("changed", "missing", "unavailable")
            or not isinstance(attempt, dict) or attempt.get("worker_generation") != row["generation"]):
        return None
    samples = attempt.get(LIVE_SOURCE_RECEIPT if "darwin_input" in attempt else WORKTREE_RETRY_SOURCES)
    revision = samples.get(path) if isinstance(samples, dict) else None
    if isinstance(revision, dict) and "darwin_input" not in attempt:
        revision = revision.get("revision")
    if revision == "missing" or _revision(revision):
        return {**observation, "expected_revision": revision}
    return None


def refused_worker_dispatches_in(db: Connection, workspace: str, batch: str, member: int, turn: str) -> dict[tuple[int, int], dict]:
    """Return the exact requests rejected by a local dispatch check before any route sent them."""
    from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED

    columns = _slot_columns(db)
    if "request_stream" not in columns:
        return {}
    detail = "max(source_refusal)" if "source_refusal" in columns else "NULL"
    rows = db.execute(f"""
        WITH refusals AS (
            SELECT generation,request_start_seq,max(state=?) AS source_refused,{detail} AS source_refusal
            FROM swarm_slots WHERE workspace=? AND batch=? AND member=? AND request_stream=? AND request_start_seq IS NOT NULL
            GROUP BY generation,request_start_seq HAVING {_ADMISSION_COUNT}=0 AND sum(state IN (?,?))>0
        )
        SELECT refusals.*,events.body AS attempt FROM refusals
        LEFT JOIN events ON refusals.source_refusal IS NOT NULL AND events.stream=?
                        AND events.seq=refusals.request_start_seq AND events.kind='attempt.started'
    """, (_SOURCE_REFUSED, workspace, batch, member, turn, _DISPATCH_REFUSED, _SOURCE_REFUSED, turn))
    refusals = {}
    for row in rows:
        reason = WORKER_RETRY_SOURCE_CHANGED if row["source_refused"] else "draft_check_changed"
        refusal = {"reason": reason}
        if row["source_refused"] and row["source_refusal"] and (source := _recorded_source_refusal(row)):
            refusal["source_refusal"] = source
        refusals[row["generation"], row["request_start_seq"]] = refusal
    return refusals


def worker_dispatch_refusal(error):
    """Read the local worktree verdict through the transport's scheduling exception."""
    from llmcore.exceptions import RequestScheduleError

    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED

    if isinstance(error, UnsettledTurn):
        error = error.__cause__
    if isinstance(error, RequestScheduleError) and not error.during_release:
        cause = error.__cause__
        if isinstance(cause, UnsettledTurn) and cause.state in {"draft_check_changed", WORKER_RETRY_SOURCE_CHANGED}:
            return cause
    return None


def live_route_slots_in(db: Connection, workspace: str, batch: str) -> dict[int, dict]:
    """Project the latest outstanding scheduler ticket for each member."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_slots' AND type='table'").fetchone():
        return {}
    rows = db.execute(
        """SELECT s.member,s.provider,s.model,s.state,s.queued_at,s.started_at,r.capacity
        FROM swarm_slots s JOIN swarm_routes r USING(workspace,provider,model)
        WHERE s.workspace=? AND s.batch=? AND s.state IN ('queued','active') ORDER BY s.seq""",
        (workspace, batch),
    )
    return {row["member"]: {
        "state": row["state"], "instance": row["provider"], "model": row["model"],
        "route_capacity": row["capacity"], "queued_at_ms": round(row["queued_at"] * 1000),
        **({"admitted_at_ms": round(row["started_at"] * 1000)} if row["started_at"] is not None else {}),
    } for row in rows}


def retire_cancelled_turn_slots(db: Connection, workspace: str, turn: str) -> None:
    """Retire the stopped turn's capacity tickets in its cancellation transaction."""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_slots' AND type='table'").fetchone():
        db.execute(
            """UPDATE swarm_slots SET state='cancelled', ended_at=?
            WHERE workspace=? AND batch=? AND state IN ('queued','held','active')""",
            (time.time(), workspace, turn),
        )


@dataclass(frozen=True)
class _Admission:
    token: str
    owner: MemberSchedule
    provider: str
    model: str
    context: Context


@dataclass(frozen=True)
class _Release:
    token: str
    state: str
    hint: float | None
    share_cooldown: bool
    observed_at: float
    source_refusal: dict | None
    context: Context


@dataclass(frozen=True)
class _WaitCheck:
    token: str
    owner: MemberSchedule
    provider: str
    model: str
    context: Context


_Request = TypeVar("_Request")
_Result = TypeVar("_Result")


class _RouteWrites(Generic[_Request, _Result]):
    """Collect ready tickets when the journal writer is available."""

    def __init__(self, journal: SessionJournal, limit: int) -> None:
        self.journal = journal
        self.limit = limit
        self.pending: list[tuple[_Request, asyncio.Future[_Result]]] = []
        self.lock = Lock()
        self.writer: asyncio.Task[None] | None = None

    async def submit(self, request: _Request, commit: Callable[[list[_Request]], list[_Result | Exception]]) -> _Result:
        ready = asyncio.get_running_loop().create_future()
        with self.lock:
            self.pending.append((request, ready))
        if self.writer is None:
            self.writer = asyncio.create_task(self._flush(commit))
        result, cancelled = await drain_write(ready)
        if cancelled:
            raise cancelled
        return result

    async def _flush(self, commit: Callable[[list[_Request]], list[_Result | Exception]]) -> None:
        selected: list[tuple[_Request, asyncio.Future[_Result]]] = []

        def flush():
            if not selected:
                # Retry the same selection after journal contention.
                with self.lock:
                    selected.extend(self.pending[:self.limit])
                    del self.pending[:self.limit]
            return commit([request for request, _ in selected])

        try:
            while True:
                with self.lock:
                    if not self.pending:
                        return
                selected = []
                try:
                    outcomes = await _write(self.journal, flush)
                except Exception as exc:
                    if not selected:
                        with self.lock:
                            selected, self.pending = self.pending, []
                    outcomes = [exc] * len(selected)
                for (_, ready), outcome in zip(selected, outcomes, strict=True):
                    if isinstance(outcome, Exception):
                        ready.set_exception(outcome)
                    else:
                        ready.set_result(outcome)
        finally:
            with self.lock:
                for _, ready in (*selected, *self.pending):
                    if not ready.done():
                        ready.cancel()
                self.pending.clear()
            self.writer = None


_CapacityKey = tuple[str, str | None, str | int | None]
_CapacityListener = tuple[int, asyncio.AbstractEventLoop, asyncio.Event]
_capacity_wakes = WeakValueDictionary()
_capacity_wakes_lock = Lock()


class _CapacityWakes:
    """Wake interested local waiters after a capacity change commits."""

    def __init__(self):
        self._lock = Lock()
        self._order = count()
        self._listeners: dict[_CapacityKey, set[_CapacityListener]] = {}

    @contextmanager
    def listen(self, workspace: str, provider: str, model: str, *, batch: str | None = None, member: int | None = None):
        event = asyncio.Event()
        loop = asyncio.get_running_loop()
        keys: set[_CapacityKey] = {
            (workspace, provider, model), (workspace, provider, None), (ACCOUNT_SCOPE, provider, None),
        }
        if batch is not None:
            keys.add((workspace, None, batch))
            if member is not None:
                keys.add((workspace, batch, member))
        with self._lock:
            listener = (next(self._order), loop, event)
            for key in keys:
                self._listeners.setdefault(key, set()).add(listener)
        try:
            yield event
        finally:
            with self._lock:
                for key in keys:
                    self._listeners[key].remove(listener)
                    if not self._listeners[key]:
                        del self._listeners[key]

    def release_keys(self, db: Connection, workspace: str, provider: str, model: str) -> set[_CapacityKey]:
        with self._lock:
            if not self._listeners:
                return set()
        peers = db.execute("""
            SELECT peer.workspace, peer.provider FROM swarm_capacity_instances group_member
            JOIN swarm_capacity_instances peer USING(workspace,name)
            WHERE group_member.workspace IN (?,?) AND group_member.provider=?
        """, (workspace, ACCOUNT_SCOPE, provider))
        keys: set[_CapacityKey] = {(workspace, provider, model)}
        keys.update((peer["workspace"], peer["provider"], None) for peer in peers)
        return keys

    @contextmanager
    def publish_after_commit(self):
        keys: set[_CapacityKey] = set()
        yield keys
        with self._lock:
            listeners = {listener for key in keys for listener in self._listeners.get(key, ())}
        events_by_loop: dict[asyncio.AbstractEventLoop, list[asyncio.Event]] = {}
        # Older local subscriptions check first. The SQLite ticket still governs admission.
        for _, loop, event in sorted(listeners):
            events_by_loop.setdefault(loop, []).append(event)
        for loop, events in events_by_loop.items():
            try:
                loop.call_soon_threadsafe(self._signal, events)
            except RuntimeError:
                # The owning loop can close before a committed release is published.
                continue

    @staticmethod
    def _signal(events: list[asyncio.Event]) -> None:
        for event in events:
            event.set()


def _local_capacity_wakes(journal: SessionJournal) -> _CapacityWakes:
    path = journal.path.parent.resolve() / journal.path.name
    with _capacity_wakes_lock:
        wakes = _capacity_wakes.get(path)
        if wakes is None:
            wakes = _capacity_wakes[path] = _CapacityWakes()
        return wakes


async def _wait_for_capacity(change: asyncio.Event, delay: float) -> None:
    try:
        async with asyncio.timeout(delay):
            await change.wait()
    except TimeoutError:
        return


class RouteScheduler:
    def __init__(self, journal: SessionJournal, workspace: str, *, clock: Callable = time.time,
                 admission_batch_size: int = 1, wait_batch_size: int = 1, release_batch_size: int = 1):
        self.journal = journal
        self.workspace = workspace
        self.clock = clock
        self._capacity_wakes = _local_capacity_wakes(journal)
        self._release_lock = Lock()
        self._pending_releases: dict[str, Callable[[], bool]] = {}
        self._release_drain: asyncio.Task[None] | None = None
        self.admission_batch_size = admission_batch_size
        self._admissions: _RouteWrites[_Admission, float | None] = _RouteWrites(journal, admission_batch_size)
        self._releases: _RouteWrites[_Release, bool] = _RouteWrites(journal, release_batch_size)
        self.wait_batch_size = wait_batch_size
        self._wait_checks: list[tuple[_WaitCheck, asyncio.Future[bool]]] = []
        self._wait_drain: asyncio.Task[None] | None = None

    async def admit(self, token: str, owner: MemberSchedule, provider: str, model: str) -> float | None:
        if self.admission_batch_size <= 1:
            return await _write(self.journal, self.poll, token, owner, provider, model)
        # A cancelled waiter must observe its durable ticket before retiring it.
        return await self._admissions.submit(_Admission(token, owner, provider, model, copy_context()), self._poll_group)

    def _poll_group(self, requests: list[_Admission]) -> list[float | None | Exception]:
        self.reconcile_releases()
        outcomes: list[float | None | Exception] = [None] * len(requests)
        with self._capacity_wakes.publish_after_commit() as wake, self.journal.write_receipts() as db:
            ordered = list(enumerate(requests))
            if len(ordered) > 1:
                queued = dict(db.execute("""
                    SELECT id,seq FROM swarm_slots WHERE workspace=? AND state='queued'
                    AND id IN (SELECT value FROM json_each(?))
                """, (self.workspace, json.dumps([request.token for request in requests]))))
                # A previously enrolled ticket keeps its SQLite queue position.
                ordered.sort(key=lambda item: queued.get(item[1].token, float("inf")))
            for index, request in ordered:
                outcomes[index] = self._poll_with_expiry(db, wake, request)
        return outcomes

    def _poll_with_expiry(self, db, wake, request: _Admission) -> float | None | Exception:
        db.execute("SAVEPOINT route_admission")
        try:
            outcome = request.context.run(self._poll_in, db, request.token, request.owner, request.provider, request.model)
        except SQLiteError:
            raise  # The complete transaction must settle before any grant is usable.
        except Exception as exc:
            outcome = exc
        if outcome is None or isinstance(outcome, Exception):
            # Discard any writes made while checking whether to grant this slot.
            db.execute("ROLLBACK TO route_admission")
        if outcome is None or isinstance(outcome, ScheduleDeadline):
            recorded = self._expire_ticket_in(db, wake, request.token, request.owner, request.provider, request.model)
            if recorded and isinstance(outcome, ScheduleDeadline):
                outcome = _ExpiredTicket(str(outcome))
            elif not recorded and outcome is None:
                outcome = ScheduleDeadline("Route cannot admit another call before the swarm deadline")
        db.execute("RELEASE route_admission")
        return outcome

    def defer_release(self, token: str, release: Callable[[], bool]) -> None:
        """Keep the active ticket counted until its terminal state is written."""
        with self._release_lock:
            self._pending_releases[token] = release
        if self._release_drain is None:
            self._release_drain = asyncio.create_task(self._drain_releases())
        logger.warning("Swarm route ticket release deferred after journal contention")

    async def _drain_releases(self) -> None:
        try:
            while True:
                with self._release_lock:
                    if not self._pending_releases:
                        return
                await asyncio.sleep(POLL_SECONDS)
                await self.journal.run_write(self.reconcile_releases)
        except Exception:
            logger.exception("Deferred Swarm route ticket release failed")
        finally:
            self._release_drain = None

    def reconcile_releases(self) -> None:
        """Resolve outstanding releases without re-entering any provider call."""
        with self._release_lock:
            pending = tuple(self._pending_releases.items())
        for token, release in pending:
            try:
                release()
            except OperationalError as exc:
                if not _is_contention(exc):
                    raise
                return
            with self._release_lock:
                self._pending_releases.pop(token, None)

    def start_generation(
        self, batch: str, generation: int, *, recover_existing: bool = False, dispatch_control: bool = False,
    ) -> None:
        """Retire abandoned tickets under the batch lease before enqueue."""
        with self.journal.write_receipts() as db:
            self.start_generation_in(db, batch, generation, recover_existing=recover_existing,
                                     dispatch_control=dispatch_control)

    def start_generation_in(
        self, db, batch: str, generation: int, *, recover_existing: bool = False, dispatch_control: bool = False,
    ) -> None:
        ensure_stop_table(db)
        _ensure_scheduling(db)
        if dispatch_control:
            db.execute(
                """INSERT INTO swarm_dispatch_control(batch,generation) VALUES(?,?)
                ON CONFLICT(batch) DO UPDATE SET generation=excluded.generation""",
                (batch, generation),
            )
        db.execute(
            """UPDATE swarm_slots SET state='abandoned', ended_at=?
            WHERE workspace=? AND batch=? AND generation<=? AND state IN ('queued','held','active')""",
            (self.clock(), self.workspace, batch, generation if recover_existing else generation - 1),
        )

    def set_capacity(self, name: str, limit: int, instances: list[str], *, account: bool = False) -> dict:
        with self.journal.transaction(write=True) as db:
            _ensure_scheduling(db)
            return replace_capacity(db, ACCOUNT_SCOPE if account else self.workspace, name, limit, instances)

    def set_route_limit(self, provider: str, model: str, limit: int | None, *, overload: RouteOverload | None = None) -> dict:
        """Set the workspace's route ceiling, preserving active calls and cooldowns."""
        from wairu.sessions.swarm_routes import split_route

        if split_route(f"{provider}/{model}") != (provider, model):
            raise ValueError("Choose a configured INSTANCE:MODEL for the route limit")
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 2**31 - 1):
            raise ValueError("Route capacity requires a positive concurrency limit")
        key = (self.workspace, provider, model)
        ceiling = MAX_ROUTE_CALLS if limit is None else limit
        with self.journal.transaction(write=True) as db:
            _ensure_scheduling(db)
            if limit is None:
                db.execute("DELETE FROM swarm_route_limits WHERE workspace=? AND provider=? AND model=?", key)
            else:
                db.execute(
                    """INSERT INTO swarm_route_limits VALUES(?,?,?,?)
                    ON CONFLICT(workspace,provider,model) DO UPDATE SET ceiling=excluded.ceiling""",
                    (*key, limit),
                )
            if limit is None or overload is not None:
                configure_overload(db, key, overload)
            db.execute(
                """UPDATE swarm_routes SET capacity=CASE WHEN strikes=0 THEN ? ELSE min(capacity,?) END
                WHERE workspace=? AND provider=? AND model=?""",
                (ceiling, ceiling, *key),
            )
            policy = overload_status(db, self.workspace, self.clock()).get((provider, model))
        return {"instance": provider, "model": model, "limit": ceiling, "explicit": limit is not None,
                **({"overload": policy} if policy is not None else {})}

    def route_limits(self) -> list[dict]:
        with self.journal.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='swarm_route_limits'").fetchone():
                return []
            limits = [dict(row) for row in db.execute(
                """SELECT l.provider AS instance,l.model,l.ceiling AS 'limit',
                coalesce(r.capacity,l.ceiling) AS capacity
                FROM swarm_route_limits l LEFT JOIN swarm_routes r USING(workspace,provider,model)
                WHERE l.workspace=? ORDER BY l.provider,l.model""",
                (self.workspace,),
            )]
            active = overload_status(db, self.workspace, self.clock())
            for route in limits:
                if policy := active.get((route["instance"], route["model"])):
                    route["overload"] = policy
                    if policy["probe_after"]:
                        route["capacity"] = 1
            return limits

    def capacities(self, *, account_only: bool = False) -> list[dict]:
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                local = [] if account_only else list_capacity(db, self.workspace)
                return local + list_capacity(db, ACCOUNT_SCOPE)
        except FileNotFoundError:
            return []

    def pool_account_cooldowns(self, instances: tuple[str, ...]) -> dict[str, float]:
        """Read the explicitly grouped account deadlines for a pool in one snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            now = self.clock()
            return {
                instance: deadline for instance in instances
                if (deadline := account_cooldown(db, instance)) > now
            }

    def has_configured_limits(self, route: tuple[str, str] | None = None) -> bool:
        """Check current route ceilings and capacity groups in one snapshot."""
        instance, model = route if route is not None else (None, None)
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                tables = {row["name"] for row in db.execute(
                    "SELECT name FROM sqlite_schema WHERE type='table' "
                    "AND name IN ('swarm_capacity_instances','swarm_route_limits')"
                )}
                if "swarm_route_limits" in tables and db.execute(
                    "SELECT 1 FROM swarm_route_limits WHERE workspace=? "
                    "AND (? IS NULL OR (provider=? AND model=?)) LIMIT 1",
                    (self.workspace, instance, instance, model),
                ).fetchone():
                    return True
                return "swarm_capacity_instances" in tables and db.execute(
                    "SELECT 1 FROM swarm_capacity_instances WHERE workspace IN (?,'') "
                    "AND (? IS NULL OR provider=?) LIMIT 1",
                    (self.workspace, instance, instance),
                ).fetchone() is not None
        except FileNotFoundError:
            return False

    def remove_capacity(self, name: str, *, account: bool = False) -> bool:
        if not self.journal.path.is_file():
            return False
        with self.journal.transaction(write=True) as db:
            return remove_capacity(db, ACCOUNT_SCOPE if account else self.workspace, name)

    def live_turn_capacity(self, db: Connection, turn: str) -> dict | None:
        """Read a recorded turn's current slot and counts from one journal snapshot."""
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_slots' AND type='table'").fetchone():
            return None
        ticket = db.execute(
            """SELECT s.provider,s.model,s.state,s.queued_at,s.started_at,r.capacity,r.blocked_until
            FROM swarm_slots s JOIN swarm_routes r USING(workspace,provider,model)
            WHERE s.workspace=? AND s.batch=? AND s.state IN ('queued','active') ORDER BY s.seq DESC LIMIT 1""",
            (self.workspace, turn),
        ).fetchone()
        if ticket is None:
            return None
        provider, model, state = ticket["provider"], ticket["model"], ticket["state"]
        counts = dict(db.execute(
            """SELECT state,count(*) FROM swarm_slots WHERE workspace=? AND provider=? AND model=?
            AND state IN ('queued','active') GROUP BY state""",
            (self.workspace, provider, model),
        ))
        now = self.clock()
        shared_until = account_cooldown(db, provider)
        overload = overload_status(db, self.workspace, now).get((provider, model))
        route_until = max(ticket["blocked_until"], overload["probe_after"] if overload else 0)
        return {
            "provider": provider, "model": model, "state": state,
            "seconds": max(0.0, now - ticket["started_at" if state == "active" else "queued_at"]),
            "cooldown": max(0.0, max(route_until, shared_until) - now) if state == "queued" else 0.0,
            **({"cooldown_scope": "account"} if state == "queued" and shared_until > max(now, route_until) else {}),
            **({"overload": overload} if overload else {}),
            "limit": 1 if overload and overload["probe_after"] else ticket["capacity"],
            "active": counts.get("active", 0), "queued": counts.get("queued", 0),
            "groups": [
                {key: value for key, value in group.items() if key != "instances"}
                for scope in (self.workspace, ACCOUNT_SCOPE) for group in list_capacity(db, scope)
                if provider in group["instances"]
            ],
        }

    def bind(
        self, batch: str, generation: int, member: int, deadline: float, *,
        check_admission: Callable[[Connection], None] | None = None,
        check_waiting: Callable[[Connection], None] | None = None,
        cancel_retires_ticket: Callable[[], bool] | None = None,
        shared_only: bool = False,
    ) -> MemberSchedule:
        return MemberSchedule(
            self, batch, generation, member, deadline, check_admission=check_admission,
            check_waiting=check_waiting, cancel_retires_ticket=cancel_retires_ticket, shared_only=shared_only,
        )

    def _reap_dead(self, db, batches, now):
        """Probe the same OS-released lease as resume, never infer death from elapsed time."""
        for workspace, batch in batches:
            writer = JournalWriter(self.journal, workspace, "", "swarm", batch)
            try:
                with writer.claim():
                    db.execute(
                        """UPDATE swarm_slots SET state='abandoned', ended_at=?
                        WHERE workspace=? AND batch=? AND state IN ('queued','held','active')""",
                        (now, workspace, batch),
                    )
            except CoordinatorBusy:
                continue

    def _capacity_blockers(
        self, db, key, seq, route_capacity, limits, now, *,
        planned: Set[int] = frozenset(),
        route_prefixes: dict[tuple[str, str, str], list[Row]] | None = None,
    ):
        route_slots = "SELECT batch,state,seq FROM swarm_slots WHERE workspace=? AND provider=? AND model=?"
        if route_prefixes is None:
            rows = db.execute(
                route_slots + " AND (state='active' OR (state='queued' AND seq<?))", (*key, seq),
            ).fetchall()
        else:
            if key not in route_prefixes:
                # Active tickets count first. The oldest queued tickets fill the rest
                # of the proof, and later tickets cannot change it in this snapshot.
                route_prefixes[key] = db.execute(
                    route_slots + " AND state IN ('active','queued') ORDER BY state,seq LIMIT ?",
                    (*key, route_capacity),
                ).fetchall()
            rows = [row for row in route_prefixes[key] if row["state"] == "active" or row["seq"] < seq]
        if len(rows) >= route_capacity or any(row["state"] == "queued" and row["seq"] not in planned for row in rows):
            return {(key[0], row["batch"]) for row in rows}
        for limit in limits:
            if blockers := capacity_blockers(db, *limit, seq, now, planned=planned):
                return blockers
        return set()

    def waits_on_capacity(self, token, owner, provider, model) -> bool:
        """Keep an enrolled ticket waiting during a capacity block or transient read contention."""
        [(_, outcome)] = self._check_wait_group([_WaitCheck(token, owner, provider, model, copy_context())])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def check_capacity_wait(self, token: str, owner: MemberSchedule, provider: str, model: str) -> bool:
        if self.wait_batch_size <= 1:
            return await asyncio.to_thread(self.waits_on_capacity, token, owner, provider, model)
        ready = asyncio.get_running_loop().create_future()
        self._wait_checks.append((_WaitCheck(token, owner, provider, model, copy_context()), ready))
        if self._wait_drain is None:
            self._wait_drain = asyncio.create_task(self._drain_wait_checks())
        return await ready

    async def _drain_wait_checks(self) -> None:
        pending: list[tuple[_WaitCheck, asyncio.Future[bool]]] = []
        try:
            while self._wait_checks:
                pending = self._wait_checks[:self.wait_batch_size]
                del self._wait_checks[:self.wait_batch_size]
                pending = [(check, future) for check, future in pending if not future.cancelled()]
                if not pending:
                    continue
                try:
                    outcomes = await asyncio.to_thread(self._check_wait_group, [check for check, _ in pending])
                except Exception as exc:
                    outcomes = [(index, exc) for index in range(len(pending))]
                for index, outcome in outcomes:
                    _, future = pending[index]
                    if future.done():
                        continue
                    if isinstance(outcome, Exception):
                        future.set_exception(outcome)
                    else:
                        future.set_result(outcome)
        finally:
            for _, future in (*pending, *self._wait_checks):
                future.cancel()
            self._wait_checks.clear()
            self._wait_drain = None

    def _check_wait_group(self, checks: list[_WaitCheck]) -> list[tuple[int, bool | Exception]]:
        now = self.clock()
        deadlines = [check.owner.deadline for check in checks if check.owner.deadline > now]
        if not deadlines:
            return [(index, False) for index in range(len(checks))]
        try:
            with self.journal.transaction(timeout=min(POLL_SECONDS, min(deadlines) - now)) as db:
                db.execute("BEGIN")
                tickets = [(index, self._wait_ticket(db, check)) for index, check in enumerate(checks)]
                tickets.sort(key=lambda item: item[1]["seq"] if item[1] is not None else float("inf"))
                # Earlier candidates in this snapshot still consume capacity in later checks.
                planned: set[int] | None = set() if len(checks) > 1 and self.admission_batch_size > 1 else None
                route_prefixes: dict[tuple[str, str, str], list[Row]] = {}
                blockers_by_check = [
                    (index, self._wait_blockers_in(db, checks[index], ticket, planned, route_prefixes))
                    for index, ticket in tickets
                ]
        except OperationalError as exc:
            if not _is_contention(exc):
                raise
            now = self.clock()
            return [(index, now < check.owner.deadline) for index, check in enumerate(checks)]
        # Probe foreign leases only after releasing the read snapshot.
        leases: dict[tuple[str, str], bool | Exception] = {}
        return [
            (index, self._still_waiting(checks[index], blockers, leases)) for index, blockers in blockers_by_check
        ]

    def _wait_ticket(self, db: Connection, check: _WaitCheck) -> Row | None:
        key = (self.workspace, check.provider, check.model)
        return db.execute(
            """SELECT t.seq,t.state,t.started_at,r.capacity,r.blocked_until,o.probe_after AS overload_probe_after,
            EXISTS(SELECT 1 FROM swarm_member_stops
                WHERE batch=t.batch AND member=t.member AND generation<=t.generation) AS stopped
            FROM swarm_slots t JOIN swarm_routes r USING(workspace,provider,model)
            LEFT JOIN swarm_route_overloads o USING(workspace,provider,model)
            WHERE t.id=? AND t.workspace=? AND t.provider=? AND t.model=?
            AND t.batch=? AND t.generation=? AND t.member=? AND t.state IN ('queued','held','cancelled')""",
            (check.token, *key, check.owner.batch, check.owner.generation, check.owner.member),
        ).fetchone()

    def _wait_blockers_in(
        self, db: Connection, check: _WaitCheck, ticket: Row | None, planned: set[int] | None,
        route_prefixes: dict[tuple[str, str, str], list[Row]],
    ) -> set[tuple[str, str]] | Exception | None:
        """An empty set proves a hold or cooldown. None asks the writer to check admission."""
        owner = check.owner
        now = self.clock()
        if ticket is None or now >= owner.deadline:
            return None
        if ticket["stopped"]:
            if ticket["state"] == "cancelled" and ticket["started_at"] is None:
                return _StoppedTicket()
            return StopBeforeDispatch()
        if ticket["state"] == "cancelled":
            return None
        held = dispatch_hold_in(db, owner.batch) is not None
        if held != (ticket["state"] == "held"):
            return None
        blockers = set()
        if not held:
            key = (self.workspace, check.provider, check.model)
            limits = capacity_limits(db, self.workspace, check.provider)
            if owner.shared_only and not limits and _configured_route_ceiling(db, key) is None:
                return None
            capacity, blocked_until = overload_gate(ticket)
            blocked_until = max(blocked_until, account_cooldown(db, check.provider))
            if blocked_until >= owner.deadline:
                return None
            if blocked_until <= now:
                blockers = self._capacity_blockers(
                    db, key, ticket["seq"], capacity, limits, now, planned=planned or frozenset(),
                    route_prefixes=route_prefixes,
                )
                if not blockers:
                    if planned is not None:
                        planned.add(ticket["seq"])
                    return None
        if owner.check_waiting is not None:
            try:
                check.context.run(owner.check_waiting, db)
            except SQLiteError:
                raise
            except Exception as exc:
                return exc
        return blockers

    def _still_waiting(
        self, check: _WaitCheck, blockers: set[tuple[str, str]] | None | Exception,
        leases: dict[tuple[str, str], bool | Exception],
    ) -> bool | Exception:
        if isinstance(blockers, Exception):
            return blockers
        if blockers is None or self.clock() >= check.owner.deadline:
            return False
        for workspace, batch in blockers - {(self.workspace, check.owner.batch)}:
            key = (workspace, batch)
            if key not in leases:
                try:
                    leases[key] = JournalWriter(self.journal, workspace, "", "swarm", batch).claimed()
                except Exception as exc:
                    # A contended read cannot distinguish a live lease from a released one.
                    leases[key] = True if _is_contention(exc) else exc
            if leases[key] is not True:
                return leases[key]
        return self.clock() < check.owner.deadline

    def poll(self, token, owner, provider, model) -> float | None:
        """Return a wait, a committed grant, or None for a cooldown that expired the ticket."""
        self.reconcile_releases()
        with self._capacity_wakes.publish_after_commit() as wake, self.journal.write_receipts() as db:
            outcome = self._poll_with_expiry(db, wake, _Admission(token, owner, provider, model, copy_context()))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _admission_time(self, owner: MemberSchedule) -> float:
        now = self.clock()
        if now >= owner.deadline:
            raise ScheduleDeadline("Request reached its scheduling deadline")
        return now

    def _poll_in(self, db, token, owner, provider, model) -> float | None:
        key = (self.workspace, provider, model)
        self._admission_time(owner)
        if owner.check_admission is not None:
            # Check the owner's fence in the same transaction as the grant.
            owner.check_admission(db)
        stopped = db.execute(
            """SELECT t.state,t.started_at FROM swarm_member_stops stop
            LEFT JOIN swarm_slots t ON t.id=? AND t.workspace=? AND t.batch=stop.batch
                AND t.member=stop.member AND t.generation=?
            WHERE stop.batch=? AND stop.member=? AND stop.generation<=? LIMIT 1""",
            (token, self.workspace, owner.generation, owner.batch, owner.member, owner.generation),
        ).fetchone()
        if stopped is not None:
            if stopped["state"] == "cancelled" and stopped["started_at"] is None:
                raise _StoppedTicket
            raise StopBeforeDispatch
        held = dispatch_hold_in(db, owner.batch) is not None
        limits = capacity_limits(db, self.workspace, provider)
        ceiling = _configured_route_ceiling(db, key)
        now = self._admission_time(owner)
        if owner.shared_only and not limits and ceiling is None and not held:
            # A route without configured limits can skip capacity after the dispatch fences pass.
            if owner.track_dispatch:
                # A request admitted without a limit still invalidates no-send proof.
                db.execute(
                    """INSERT INTO swarm_slots(id,workspace,provider,model,batch,generation,member,
                    state,queued_at,started_at,ended_at,request_start_seq,request_stream)
                    VALUES(?,?,?,?,?,?,?,'released',?,?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET state=excluded.state,
                    started_at=excluded.started_at,ended_at=excluded.ended_at
                    WHERE swarm_slots.state='queued'""",
                    (token, *key, owner.batch, owner.generation, owner.member, now, now, now,
                     owner.request_start_seq, owner.request_stream),
                )
            else:
                db.execute(
                    "UPDATE swarm_slots SET state='released',ended_at=? WHERE id=? AND state='queued'",
                    (now, token),
                )
            return 0.0
        db.execute(
            """INSERT INTO swarm_routes(workspace,provider,model,capacity)
            VALUES(?,?,?,?) ON CONFLICT DO NOTHING""",
            (*key, ceiling if ceiling is not None else MAX_ROUTE_CALLS),
        )
        db.execute(
            """INSERT INTO swarm_slots(id,workspace,provider,model,batch,generation,member,state,queued_at,
            request_start_seq,request_stream) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
            (token, *key, owner.batch, owner.generation, owner.member, "held" if held else "queued", now,
             owner.request_start_seq, owner.request_stream),
        )
        ticket = db.execute("SELECT seq,state FROM swarm_slots WHERE id=?", (token,)).fetchone()
        if held and ticket["state"] == "held":
            return min(1.0, owner.deadline - self._admission_time(owner))
        if ticket["state"] != "queued":
            raise ValueError("Swarm request is no longer queued")
        route = db.execute(
            """SELECT r.capacity,r.blocked_until,o.probe_after AS overload_probe_after
            FROM swarm_routes r LEFT JOIN swarm_route_overloads o USING(workspace,provider,model)
            WHERE r.workspace=? AND r.provider=? AND r.model=?""",
            key,
        ).fetchone()
        capacity, blocked_until = overload_gate(route)
        blocked_until = max(blocked_until, account_cooldown(db, provider))
        now = self._admission_time(owner)
        if blocked_until > now:
            if blocked_until >= owner.deadline:
                return None
            return min(blocked_until - now, POLL_SECONDS)
        if blockers := self._capacity_blockers(db, key, ticket["seq"], capacity, limits, now):
            self._reap_dead(db, blockers - {(self.workspace, owner.batch)}, now)
            return min(POLL_SECONDS, owner.deadline - self._admission_time(owner))
        # Compare the stop with the grant in the same write transaction.
        # A busy coordinator's polling interval cannot let a stopped waiter send.
        db.execute(
            "UPDATE swarm_slots SET state='active', started_at=? WHERE id=?", (self._admission_time(owner), token)
        )
        return 0.0

    def expire_before_dispatch(
        self, token: str, owner: MemberSchedule, provider: str, model: str, *, timeout: float | None = None,
    ) -> bool:
        """Record a local deadline fence before this invocation entered the provider call."""
        with (
            self._capacity_wakes.publish_after_commit() as wake,
            self.journal.transaction(write=True, timeout=timeout) as db,
        ):
            return self._expire_ticket_in(db, wake, token, owner, provider, model, allow_granted=True)

    def _expire_ticket_in(self, db, wake, token, owner, provider, model, *, allow_granted=False) -> bool:
        now = self.clock()
        row = db.execute(
            """INSERT INTO swarm_slots(id,workspace,provider,model,batch,generation,member,
            state,queued_at,ended_at,request_start_seq,request_stream)
            VALUES(?,?,?,?,?,?,?,'expired',?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
            state=CASE WHEN swarm_slots.started_at IS NULL THEN 'expired' ELSE 'expired_before_dispatch' END,
            ended_at=excluded.ended_at
            WHERE swarm_slots.workspace=excluded.workspace AND swarm_slots.provider=excluded.provider
            AND swarm_slots.model=excluded.model AND swarm_slots.batch=excluded.batch
            AND swarm_slots.generation=excluded.generation AND swarm_slots.member=excluded.member
            AND swarm_slots.request_start_seq IS excluded.request_start_seq
            AND swarm_slots.request_stream IS excluded.request_stream
            AND ((swarm_slots.state IN ('queued','held') AND swarm_slots.started_at IS NULL)
                 OR (? AND swarm_slots.state IN ('active','released')))
            RETURNING id""",
            (token, self.workspace, provider, model, owner.batch, owner.generation, owner.member,
             now, now, owner.request_start_seq, owner.request_stream, allow_granted),
        ).fetchone()
        if row is None:
            return False
        wake.update(self._capacity_wakes.release_keys(db, self.workspace, provider, model))
        return True

    async def settle(
        self, token: str, state: str, hint: float | None, *, share_cooldown: bool,
        observed_at: float | None = None, source_refusal: dict | None = None,
    ) -> bool:
        """Wait for the ticket's terminal update to commit."""
        if observed_at is None:
            observed_at = self.clock()
        if self._releases.limit <= 1:
            return await _write(
                self.journal, self.finish, token, state, hint, share_cooldown=share_cooldown, observed_at=observed_at,
                **({"source_refusal": source_refusal} if source_refusal is not None else {}),
            )
        request = _Release(token, state, hint, share_cooldown, observed_at, source_refusal, copy_context())
        return await self._releases.submit(request, self._finish_group)

    def _finish_group(self, releases: list[_Release]) -> list[bool | Exception]:
        with self._capacity_wakes.publish_after_commit() as wake, self.journal.write_receipts() as db:
            return [
                release.context.run(
                    self._finish_in, db, wake, release.token, release.state, release.hint,
                    release.share_cooldown, release.observed_at, release.source_refusal,
                )
                for release in releases
            ]

    def finish(
        self, token: str, state: str, hint: float | None = None, *, share_cooldown: bool = True,
        observed_at: float | None = None, timeout: float | None = None, source_refusal: dict | None = None,
    ) -> bool:
        """Retire a slot and report whether its ticket ended before admission."""
        if observed_at is None:
            observed_at = self.clock()
        with (
            self._capacity_wakes.publish_after_commit() as wake,
            self.journal.write_receipts(timeout=timeout) as db,
        ):
            return self._finish_in(db, wake, token, state, hint, share_cooldown, observed_at, source_refusal)

    def _finish_in(
        self, db: Connection, wake: set[_CapacityKey], token: str, state: str,
        hint: float | None, share_cooldown: bool, observed_at: float, source_refusal: dict | None,
    ) -> bool:
        now = self.clock()
        ticket = db.execute(
            "SELECT * FROM swarm_slots WHERE id=? AND workspace=?", (token, self.workspace)
        ).fetchone()
        if not ticket:
            return False
        if state == "cancelled" and ticket["state"] in {"cancelled", "expired", "expired_before_dispatch"}:
            # Cancellation can race delivery of a committed admission expiry.
            return ticket["started_at"] is None or ticket["state"] == "expired_before_dispatch"
        if state in _CHECK_ABORTS and ticket["state"] in {"active", "released", state}:
            detail = json.dumps(source_refusal) if state == _SOURCE_REFUSED and source_refusal is not None else None
            db.execute("UPDATE swarm_slots SET state=?,ended_at=?,source_refusal=coalesce(source_refusal,?) WHERE id=?",
                       (state, now, detail, token))
            wake.update(self._capacity_wakes.release_keys(db, self.workspace, ticket["provider"], ticket["model"]))
            return True
        if ticket["state"] not in {"active", "queued", "held"}:
            return False
        if ticket["state"] != "held":
            wake.update(self._capacity_wakes.release_keys(db, self.workspace, ticket["provider"], ticket["model"]))
        account = account_for_slot(db, token) if (
            share_cooldown and state == "throttled" and ticket["state"] == "active"
        ) else None
        durable_state = "failed" if state == "transport_failure" else state
        db.execute("UPDATE swarm_slots SET state=?,ended_at=? WHERE id=?", (durable_state, now, token))
        key = (self.workspace, ticket["provider"], ticket["model"])
        if ticket["state"] == "active" and state in {"completed", "transport_failure"}:
            observe_overload(db, key, state=state, started=ticket["started_at"], now=now)
        if ticket["state"] == "active" and state == "unavailable" and hint is not None:
            db.execute("""UPDATE swarm_routes SET blocked_until=max(blocked_until,?)
                WHERE workspace=? AND provider=? AND model=?""",
                (observed_at + hint, *key),
            )
        if ticket["state"] != "active" or state not in {"throttled", "completed"}:
            return ticket["started_at"] is None
        route = db.execute(
            """SELECT * FROM swarm_routes
            WHERE workspace=? AND provider=? AND model=?""",
            key,
        ).fetchone()
        if state == "throttled":
            last_shrink = route["last_shrink"]
            # Only requests admitted after the last reduction can trigger another one.
            shrink = last_shrink is None or (
                ticket["started_at"] > last_shrink and now - last_shrink >= SHRINK_INTERVAL
            )
            strikes = min(6, route["strikes"] + int(shrink))
            if not route["strikes"] and hint is not None and hint > 0:
                delay = hint
            else:
                backoff = min(60, 3 * 2 ** max(0, strikes - 1))
                delay = max(hint or 0.0, random.uniform(backoff / 2, backoff))
            cooldown = observed_at + delay
            until = max(route["blocked_until"], cooldown)
            if account:
                cool_account(db, account, cooldown)
            db.execute(
                """UPDATE swarm_routes SET capacity=?,strikes=?,blocked_until=?,
                last_shrink=?,probe_after=? WHERE workspace=? AND provider=? AND model=?""",
                (
                    max(1, route["capacity"] // 2) if shrink else route["capacity"],
                    strikes,
                    until,
                    now if shrink else last_shrink,
                    until + RECOVERY_SECONDS,
                    *key,
                ),
            )
        elif (
            route["strikes"]
            and now >= route["probe_after"]
            and ticket["started_at"] >= route["blocked_until"]
        ):
            ceiling = _configured_route_ceiling(db, key) or MAX_ROUTE_CALLS
            capacity = min(ceiling, route["capacity"] + 1)
            db.execute(
                """UPDATE swarm_routes SET capacity=?,strikes=?,probe_after=?
                WHERE workspace=? AND provider=? AND model=?""",
                (
                    capacity,
                    0 if capacity == ceiling else route["strikes"],
                    now + RECOVERY_SECONDS,
                    *key,
                ),
            )
        return False

    def snapshot(self, batch: str, generation: int) -> list[dict]:
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='swarm_slots' AND type='table'"
            ).fetchone():
                return []
            rows = db.execute(
                """SELECT s.provider,s.model,r.capacity,r.blocked_until,
                SUM(s.state='active') AS active,SUM(s.state='queued') AS queued,
                SUM(s.state='held') AS held,
                SUM(s.state='throttled') AS throttled,SUM(s.state='abandoned') AS abandoned,
                COUNT(*) AS requests,
                GROUP_CONCAT(CASE WHEN s.state='active' THEN s.member END) AS active_members,
                GROUP_CONCAT(CASE WHEN s.state='queued' THEN s.member END) AS queued_members,
                GROUP_CONCAT(CASE WHEN s.state='held' THEN s.member END) AS held_members
                FROM swarm_slots s JOIN swarm_routes r USING(workspace,provider,model)
                WHERE s.workspace=? AND s.batch=? AND s.generation=?
                GROUP BY s.provider,s.model ORDER BY s.provider,s.model""",
                (self.workspace, batch, generation),
            ).fetchall()
            result = [dict(row) for row in rows]
            budget_waits = self._peer_budget_waits_in(db, batch, generation)
            overload = overload_status(db, self.workspace, self.clock())
            for scope, field in ((self.workspace, "shared_capacity"), (ACCOUNT_SCOPE, "account_capacity")):
                capacity_by_instance = {
                    instance: {key: value for key, value in group.items() if key not in ("instances", "scope")}
                    for group in list_capacity(db, scope) for instance in group["instances"]
                }
                for route in result:
                    if capacity := capacity_by_instance.get(route["provider"]):
                        route[field] = capacity
            for route in result:
                if waiting := budget_waits.get((route["provider"], route["model"])):
                    route["peer_budget_waiters"] = waiting
                if policy := overload.get((route["provider"], route["model"])):
                    route["overload"] = policy
                    if policy["probe_after"]:
                        route["capacity"] = 1
                        route["blocked_until"] = max(route["blocked_until"], policy["probe_after"])
                for field in ("active_members", "queued_members", "held_members"):
                    csv = route[field]
                    route[field] = sorted(map(int, csv.split(","))) if csv else []
            return result

    def _peer_budget_waits_in(self, db, batch, generation):
        from wairu.sessions.spending import valid_budget_denial

        waits = {}
        if "peer_budget_wait" not in _slot_columns(db):
            return waits
        rows = db.execute(
            """SELECT provider,model,member,peer_budget_wait FROM swarm_slots
            WHERE workspace=? AND batch=? AND generation=? AND state='active'
              AND peer_budget_wait IS NOT NULL
            ORDER BY member,seq""", (self.workspace, batch, generation),
        ).fetchall()
        if not rows or not JournalWriter(self.journal, self.workspace, "", "swarm", batch).claimed():
            return waits
        for row in rows:
            try:
                evidence = json.loads(row["peer_budget_wait"])
            except (TypeError, ValueError):
                continue
            if (isinstance(evidence, dict) and evidence.keys() == {"turn_id", "attempt_sequence", "denial"}
                    and isinstance(evidence["turn_id"], str) and type(evidence["attempt_sequence"]) is int
                    and evidence["attempt_sequence"] > 0 and valid_budget_denial(evidence["denial"])):
                waits.setdefault((row["provider"], row["model"]), []).append({"member": row["member"], **evidence})
        return waits


@contextmanager
def swarm_tree_route_scheduler(journal, workspace, root, *, admission_batch_size, wait_batch_size, release_batch_size):
    """Share ready writes within one live review tree and effective batching policy."""
    loop = asyncio.get_running_loop()
    if active := _tree_scheduler.get():
        outer_root, outer_loop, scheduler = active
        if (root == outer_root and loop is outer_loop and journal is scheduler.journal and workspace == scheduler.workspace
                and admission_batch_size == scheduler.admission_batch_size
                and wait_batch_size == scheduler.wait_batch_size
                and release_batch_size == scheduler._releases.limit):
            yield scheduler
            return
    scheduler = RouteScheduler(
        journal, workspace, admission_batch_size=admission_batch_size,
        wait_batch_size=wait_batch_size, release_batch_size=release_batch_size,
    )
    token = _tree_scheduler.set((root, loop, scheduler))
    try:
        yield scheduler
    finally:
        _tree_scheduler.reset(token)


async def _write(journal: SessionJournal, operation, *args, **kwargs):
    for retry in (True, False):
        # A cancelled enqueue must finish before its cleanup can retire the ticket.
        task = asyncio.create_task(journal.run_write(operation, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await drain_write(task)
            raise
        except OperationalError as exc:
            # The failed journal transaction is closed before we retry it.
            # The caller keeps the same ticket, and no provider work runs here.
            if not retry or not _is_contention(exc):
                raise
            await asyncio.sleep(POLL_SECONDS)


async def shared_model_schedule(
    writer: JournalWriter, instance: str, model: str, wait_seconds: float, *, recovering: bool = False,
    workspace: str | None = None,
) -> MemberSchedule | None:
    """Bind a single model request under its existing coordinator lease."""
    scheduler = RouteScheduler(writer.journal, workspace if workspace is not None else writer.workspace)
    configured = await asyncio.to_thread(scheduler.has_configured_limits, (instance, model))
    if recovering or configured:
        await _write(writer.journal, scheduler.start_generation, writer.id, writer.tail, recover_existing=True)
    if configured:
        return scheduler.bind(writer.id, writer.tail, 1, scheduler.clock() + wait_seconds, shared_only=True)
    return None


async def bind_turn_schedule(scheduler: RouteScheduler, receipts, *, scheduled: bool) -> MemberSchedule | None:
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    generation = receipts.tail
    if scheduled or receipts.provider_attempt:
        # Reap the original turn's tickets under its lease, including when a group was removed.
        await _write(scheduler.journal, scheduler.start_generation, receipts.id, generation, recover_existing=True)
    if not scheduled:
        return None

    def check_admission(db):
        if cancellation_requested_in(db, receipts.workspace, receipts.id):
            raise SchedulePaused("Cancellation is queued for this turn")

    def cancelled_turn_retires_slot():
        try:
            with scheduler.journal.transaction(timeout=POLL_SECONDS) as db:
                return cancellation_requested_in(db, receipts.workspace, receipts.id)
        except OperationalError as exc:
            if not _is_contention(exc):
                raise
            return False

    return scheduler.bind(
        receipts.id, generation, 1, float("inf"), check_admission=check_admission, check_waiting=check_admission,
        cancel_retires_ticket=cancelled_turn_retires_slot if receipts.opened.get("headless_cancellation") else None,
        shared_only=True,
    )


async def recorded_capacity_schedule(client, receipts) -> MemberSchedule | None:
    """Enroll ordinary recorded Lite attempts in the resolved provider's quota."""
    from wairu.sessions.coding_receipts import UnsettledTurn

    scheduler = RouteScheduler(receipts.journal, receipts.workspace)
    scheduled = await asyncio.to_thread(scheduler.has_configured_limits)
    if scheduled and getattr(client, "supports_scheduled_recorded_streams", False) is not True:
        raise UnsettledTurn("contract_changed", "Recorded provider capacity requires llmcore scheduled native streams")
    return await bind_turn_schedule(scheduler, receipts, scheduled=scheduled)


@dataclass
class MemberSchedule:
    scheduler: RouteScheduler
    batch: str
    generation: int
    member: int
    deadline: float
    check_admission: Callable[[Connection], None] | None = None
    check_waiting: Callable[[Connection], None] | None = None
    cancel_retires_ticket: Callable[[], bool] | None = None
    shared_only: bool = False
    track_dispatch: bool = False
    request_start_seq: int | None = None
    request_stream: str | None = None
    check_dispatch: Callable[[], None] | None = None
    # A slot can expire after its grant, before the SDK takes control.
    ended_before_admission: bool = field(default=False, init=False)

    _delay_managed_error: Exception | None = None

    def for_request(self, stream: str, sequence: int, *, check_dispatch: Callable[[], None] | None = None) -> MemberSchedule:
        return replace(self, request_start_seq=sequence, request_stream=stream, track_dispatch=True,
                       check_dispatch=check_dispatch)

    def handles_retry_delay(self, exc: BaseException) -> bool:
        return exc is self._delay_managed_error

    async def pool_cooldowns(self, instances: tuple[str, ...]) -> dict[str, float]:
        return await asyncio.to_thread(self.scheduler.pool_account_cooldowns, instances)

    def _verify_dispatch_authority(self):
        # A local dispatch check can block on Git or file IO. Recheck controls
        # after that wait, before giving the granted slot to the transport.
        with self.scheduler.journal.transaction() as db:
            db.execute("BEGIN")
            if self.check_admission is not None:
                self.check_admission(db)
            if db.execute("""SELECT 1 FROM swarm_member_stops WHERE batch=? AND member=? AND generation<=?""",
                          (self.batch, self.member, self.generation)).fetchone():
                raise StopBeforeDispatch
            if dispatch_hold_in(db, self.batch) is not None:
                raise SchedulePaused("The owner paused dispatch during the local request check")

    @asynccontextmanager
    async def slot(self, provider: str, model: str):
        token = uuid.uuid4().hex
        state, hint = "failed", None
        source_refusal = None
        share_cooldown = True
        observer = _wait_observer.get()
        waiting = False
        provider_entered = False
        self.ended_before_admission = False
        try:
            with self.scheduler._capacity_wakes.listen(
                self.scheduler.workspace, provider, model, batch=self.batch, member=self.member,
            ) as change:
                while True:
                    change.clear()
                    delay = await self.scheduler.admit(token, self, provider, model)
                    if delay is None:
                        raise _ExpiredTicket("Route cannot admit another call before the swarm deadline")
                    if delay == 0:
                        break
                    if observer is not None and not waiting:
                        observer(provider, model, "queued")
                        waiting = True
                    interval = max(POLL_SECONDS, delay)
                    await _wait_for_capacity(change, delay)
                    while True:
                        change.clear()
                        if not await self.scheduler.check_capacity_wait(token, self, provider, model):
                            break
                        remaining = max(0.0, self.deadline - self.scheduler.clock())
                        await _wait_for_capacity(change, min(interval, remaining))
            if waiting and self.scheduler.clock() < self.deadline:
                observer(provider, model, "admitted")
                waiting = False
            if self.scheduler.clock() >= self.deadline:
                raise ScheduleDeadline("Request reached its scheduling deadline before provider dispatch")
            if self.check_dispatch is not None:
                try:
                    await asyncio.to_thread(self.check_dispatch)
                except asyncio.CancelledError:
                    state = _DISPATCH_CANCELLED
                    raise
                except Exception as exc:
                    from wairu.sessions.coding_receipts import UnsettledTurn
                    from wairu.sessions.live_native_sources import WorktreeSourceChanged
                    from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED

                    source_changed = isinstance(exc, UnsettledTurn) and exc.state == WORKER_RETRY_SOURCE_CHANGED
                    state = _SOURCE_REFUSED if source_changed else _DISPATCH_REFUSED
                    if isinstance(exc, WorktreeSourceChanged):
                        source_refusal = exc.refusal
                    raise
                try:
                    await asyncio.to_thread(self._verify_dispatch_authority)
                except (Exception, asyncio.CancelledError):
                    state = _DISPATCH_CANCELLED
                    raise
                if self.scheduler.clock() >= self.deadline:
                    raise ScheduleDeadline("Request reached its scheduling deadline before provider dispatch")
            self._delay_managed_error = None
            provider_entered = True
            context = _active_ticket.set((self, token))
            try:
                yield
            finally:
                _active_ticket.reset(context)
            state = "completed"
        except StopBeforeDispatch as exc:
            if state not in _CHECK_ABORTS:
                state = "cancelled"
            self.ended_before_admission = isinstance(exc, _StoppedTicket)
            raise asyncio.CancelledError(MEMBER_STOP) from None
        except (asyncio.CancelledError, GeneratorExit, SchedulePaused):
            if state not in _CHECK_ABORTS:
                state = "cancelled"
            raise
        except ScheduleDeadline as exc:
            state = "expired"
            if isinstance(exc, _ExpiredTicket):
                self.ended_before_admission = True
                raise ScheduleDeadline(str(exc)) from None
            raise
        except Exception as exc:
            if state in _CHECK_ABORTS:
                raise
            provider_error = getattr(exc, "provider_error", None) or exc
            if getattr(provider_error, "status_code", None) == 503:
                if (hint := service_retry_after(provider_error)) is not None:
                    self._delay_managed_error = exc
                    state = "unavailable"
                elif provider_entered:
                    state = "transport_failure"
            elif classify(provider_error) == ErrorClass.RATE_LIMIT:
                self._delay_managed_error = exc
                state, hint = "throttled", retry_after_hint(provider_error)
                share_cooldown = getattr(provider_error, "rate_limit_scope", None) != "route"
            elif provider_entered and (failure := provider_failure_metadata(provider_error)):
                if failure["kind"] == "transport_connection" or failure.get("status_code") in (502, 504):
                    state = "transport_failure"
            raise
        finally:
            observed_at = self.scheduler.clock()
            if waiting:
                observer(provider, model, "ended")
            if state == "expired" and not provider_entered:
                release = partial(self.scheduler.expire_before_dispatch, token, self, provider, model)
                settle = partial(_write, self.scheduler.journal, release)
            else:
                options = {"source_refusal": source_refusal} if source_refusal is not None else {}
                release = partial(
                    self.scheduler.finish, token, state, hint, share_cooldown=share_cooldown, observed_at=observed_at,
                    **options,
                )
                settle = partial(
                    self.scheduler.settle, token, state, hint, share_cooldown=share_cooldown, observed_at=observed_at,
                    **options,
                )
            try:
                already_retired = self.ended_before_admission or (
                    state == "cancelled" and self.cancel_retires_ticket is not None
                    and await asyncio.to_thread(self.cancel_retires_ticket)
                )
                if not already_retired:
                    self.ended_before_admission = await settle()
            except OperationalError as exc:
                if not _is_contention(exc):
                    raise
                # Keep counting the slot until settlement. Each deferred write
                # attempt leaves the writer queue immediately if SQLite is busy.
                self.scheduler.defer_release(token, partial(release, timeout=0))
