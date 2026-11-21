"""Journal and ledger authority for one scheduled worker's native coding turns."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.coding_receipts import BUDGETED_CODING_RECEIPT_VERSION, CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
from wairu.sessions.swarm_inbox import _scope, _stopped
from wairu.sessions.swarm_reads import confirm_guarded_reads, prepare_reads
from wairu.sessions.swarm_routes import MemberRoute

GUARDED_WORKER_TRANSPORT = "guarded-native-v1"


@dataclass(frozen=True)
class GuardedWorker:
    journal: SessionJournal
    workspace: str
    parent: str
    batch: str
    member: int
    generation: int
    origin: int
    budget: str
    route: MemberRoute
    retry_unknown: bool = False
    forked: bool = False

    @property
    def session(self) -> str:
        name = f"swarm-{self.batch}-{self.member}-{self.origin}"
        return str(uuid5(NAMESPACE_URL, f"wairu:{name}")) if self.forked else name

    def owner(self, generation: int) -> str:
        return f"swarm/{self.batch}/generation/{generation}/member/{self.member}"

    def require_current(self, db) -> None:
        admission = _scope(db, self.workspace, self.parent, self.batch, require_steering=False)
        if (
            admission["generation"] != self.generation
            or admission.get("worker_transport") != GUARDED_WORKER_TRANSPORT
            or time.time() >= admission["generation_deadline"]
        ):
            raise ValueError("This guarded worker no longer has the current generation")
        if _stopped(db, self.batch, self.member, self.generation):
            raise StopBeforeDispatch
        started = db.execute(
            "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
            (self.batch, f"{self.generation}:start-{self.member}"),
        ).fetchone()
        if not started or json.loads(started["body"]).get("stream_origin") != self.origin:
            raise ValueError("No matching guarded worker admission")
        if db.execute(
            "SELECT 1 FROM events WHERE stream=? AND command IN (?,?)",
            (self.batch, f"{self.generation}:result-{self.member}", f"{self.generation}:close"),
        ).fetchone():
            raise ValueError("This guarded member or its batch already finished")
        opened = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (self.batch,),
        ).fetchone()
        manifest = json.loads(opened["body"])
        if manifest.get("budget_id") != self.budget or manifest["member_routes"][self.member - 1] != self.route.record():
            raise ValueError("The guarded worker's budget or route differs from admission")

    def turn(self, iteration: int) -> GuardedWorkerTurn:
        return GuardedWorkerTurn(self, iteration)


class GuardedWorkerTurn(CodingReceipts):
    """Reuse the coding journal for a read-only worker without exposing a user turn."""

    stream_category = "swarm-turn"

    def __init__(self, worker: GuardedWorker, iteration: int) -> None:
        self.worker = worker
        self.iteration = iteration
        stream = uuid5(NAMESPACE_URL, f"wairu:swarm-turn:{worker.session}:{iteration}").hex
        super().__init__(worker.journal, worker.workspace, stream, parent=worker.parent)

    def _reset_projection(self) -> None:
        super()._reset_projection()
        self._attempt_generations: dict[str, int] = {}

    def _apply(self, kind, body, sequence):
        if kind == "turn.opened" and (
            body.get("version") != BUDGETED_CODING_RECEIPT_VERSION
            or body.get("budget_id") != self.worker.budget
            or body.get("llmcore_session_id") != self.worker.session
            or body.get("worker") != self._identity()
        ):
            raise ValueError("The guarded worker turn differs from its admitted identity")
        if kind == "attempt.started":
            generation = body.get("worker_generation")
            feedback = body.get("observe_results")
            if (
                type(generation) is not int or not self.worker.origin <= generation <= self.worker.generation
                or not isinstance(feedback, list) or any(not isinstance(key, str) or not key for key in feedback)
                or len(set(feedback)) != len(feedback)
            ):
                raise ValueError("Invalid guarded worker attempt scope")
        super()._apply("attempt.owner_retry" if kind == "attempt.undispatched_retry" else kind, body, sequence)
        if kind == "attempt.started":
            self._attempt_generations[body["completion"]["key"]] = generation

    def _identity(self) -> dict:
        return {
            "batch": self.worker.batch, "member": self.worker.member, "origin": self.worker.origin,
            "iteration": self.iteration, "route": self.worker.route.record(),
        }

    def load_if_started(self):
        with self.journal.transaction() as db:
            self.worker.require_current(db)
            exists = db.execute("SELECT 1 FROM streams WHERE id=?", (self.id,)).fetchone()
        if exists:
            self.load()
        return bool(exists)

    async def open(self, prompt, system_prompt, rounds, *, input_pin, send_system) -> None:
        await self.add(
            "turn.opened", "", version=BUDGETED_CODING_RECEIPT_VERSION,
            budget_id=self.worker.budget, llmcore_session_id=self.worker.session, worker=self._identity(),
            prompt=prompt, system_prompt=system_prompt, rounds=rounds,
            input_pin=input_pin, send_system=send_system,
        )

    async def add(self, kind, key, *, before_insert=None, **body):
        if kind == "attempt.started":
            body["worker_generation"] = self.worker.generation

        def authorize(db):
            self.worker.require_current(db)
            if before_insert is not None:
                before_insert(db)

        try:
            await super().add(kind, key, before_insert=authorize, **body)
        except StopBeforeDispatch:
            raise asyncio.CancelledError(MEMBER_STOP) from None

    def spend_owner(self, attempt: str) -> str:
        return self.worker.owner(self._attempt_generations[attempt])

    async def retry_unanswered(self) -> None:
        attempt = self.provider_attempt
        key = attempt["completion"]["key"]
        kind = "attempt.owner_retry"
        fence = None
        if not self.worker.retry_unknown:
            kind = "attempt.undispatched_retry"

            def exists(db):
                return db.execute(
                    "SELECT 1 FROM spend_attempts WHERE budget=? AND attempt=?", (self.budget_id, key),
                ).fetchone()

            def fence(db):
                if exists(db):
                    raise ValueError("The original worker attempt already has a spending receipt")

            def was_admitted():
                with self.journal.transaction() as db:
                    return bool(exists(db))

            if await asyncio.to_thread(was_admitted):
                return

        await self.add(
            kind, str(self.tail), step=attempt["step"], attempt_sequence=attempt["sequence"],
            replay_pin=attempt["replay_pin"], observed_sequence=self.tail, before_insert=fence,
        )

    def check_spend(self, ledger, spend, *, db=None) -> None:
        owner = self.spend_owner(spend["attempt"])
        usage = {field: spend[field] for field in ("prompt_tokens", "completion_tokens")}
        if db is None:
            ledger.require_settled(self.budget_id, owner, spend["attempt"], spend["model"], usage)
        else:
            ledger.check_settled(db, self.budget_id, owner, spend["attempt"], spend["model"], usage)

    def delivery(self, completion, spend):
        attempt = self.provider_attempt
        ledger = BudgetLedger(self.journal, self.workspace)

        def confirm(db):
            self.check_spend(ledger, spend, db=db)
            confirm_guarded_reads(db, self.worker, attempt["observe_results"], completion, spend["attempt"])

        return confirm

    def feedback(self, step, request, results, messages, *, observe):
        feedback = [
            message.model_copy(update={"id": uuid5(NAMESPACE_URL, f"wairu:{self.id}:{step}:{message.tool_call_id}").hex})
            for message in messages[1:]
        ]
        pending = prepare_reads(self.worker, self.worker.session, request, results, feedback, guarded=True) if observe else {}
        return [messages[0], *feedback], pending
