# src/wairu/subagents.py
"""
Subagents & fan-out (F10) — wairu-level orchestration of scoped workers.

A *subagent* is ONE short-lived, budget-bounded worker that runs its own
llmcore chat session and its own :class:`~wairu.sessions.tool_dispatch.ToolDispatcher`
with a **restricted** toolset.  The primary agent delegates a self-contained
task to a subagent (via the ``task`` tool), the subagent drives itself to
completion with the tools it was scoped to, and returns a structured summary
as the tool result.

Design guarantees (all enforced here, not merely advertised):

* **Depth-1 only.**  The subagent's toolset never includes the ``task`` /
  ``batch_task`` tools, so a worker can never fan out recursively.
* **No privilege escalation.**  A subagent can only receive tools the parent
  already had (:func:`scope_tool_entries` iterates the parent's tool entries),
  intersected with any requested subset and the parent persona's allowlist,
  and never an ``requires_approval`` tool (a worker runs autonomously with no
  human in the loop, so approval-gated tools are dropped).
* **Bounded.**  Each worker is guarded by an
  :class:`~llmcore.agents.resilience.circuit_breaker.AgentCircuitBreaker`
  (iteration / cost / repeated-error limits) so a failing worker trips instead
  of looping forever.
* **Attributed.**  Each worker runs under its own S-3 correlation child id
  (``<parent id>-sub<N>``) so its events/cost attribute to it, and its usage is
  folded back into the parent :class:`~wairu.sessions.usage.UsageTally`.

Backend seam: today a subagent is a wairu-driven ``run_turn`` loop.  When
llmcore Layer 3 (``agents/manager.py``) lands, :class:`SubagentRunner.run` can
delegate to it without changing the ``task`` tool contract or
:class:`SubagentResult`.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Iterable
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from wairu.plugins.line_reader import compact_numbered_feedback_from_config
from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.correlation import correlation_scope, current_correlation_id
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.coding_receipts import ResponseReserveOverflow
from wairu.sessions.provider_failure import format_provider_failure, provider_failure_metadata
from wairu.sessions.resilience import ErrorClass, classify
from wairu.sessions.signals import (
    GOAL_COMPLETE as _COMPLETE_MARKER,
)
from wairu.sessions.signals import (
    NEEDS_ESCALATION as _ESCALATE_MARKER,
)
from wairu.sessions.signals import (
    WORKER_ESCALATED,
    strip_worker_control_tokens,
    token_regex,
    worker_can_continue_after_hosted_limit,
    worker_can_continue_after_tool_limit,
    worker_escalation,
    worker_requested_file_edit_access,
)
from wairu.sessions.spending import BudgetGuard
from wairu.sessions.stream_idle import stream_idle_seconds_from_config
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
from wairu.sessions.swarm_findings import (
    finding_completion,
    finding_prompt,
    finding_repair_guidance,
    finding_summary,
    findings_pass,
)
from wairu.sessions.usage import WorkerSpendLimit, WorkerSpendStopped, nonnegative_usd
from wairu.sessions.swarm_inbox import SteeringError, WorkerInbox
from wairu.sessions.swarm_retry import (
    WORKER_ACCOUNTING_PENDING, WORKER_BUDGET_WAIT, WORKER_DRAFT_SNAPSHOT_CHANGED, WORKER_DRAFT_VERIFIER_UNAVAILABLE,
    WORKER_FEEDBACK_PENDING, WORKER_REPLY_PENDING, WORKER_RESTART_CHECKOUT_CHANGED, WORKER_RETRY_SOURCE_CHANGED,
)
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.swarm_routes import MemberRoute, RouteEvidenceError, RoutedWorkerSlots, WorkerRoute
from wairu.sessions.swarm_scheduling import MemberSchedule, ScheduleDeadline
from wairu.sessions.swarm_streams import DEFAULT_FEEDBACK_GUIDANCE_AFTER_BYTES, RecordedWorker
from wairu.sessions.swarm_worktrees import FRESH_EDIT_MISSING, REQUIRED_EDIT_MISSING, WORKTREE_EDITS
from wairu.sessions.tool_dispatch import (
    ToolDispatcher, ToolTurnResult, recorded_response_token_reserve, supports_request_guidance,
)
from wairu.sessions.tool_outcomes import (
    CONTINUABLE_WORKER_SYNTHESIS_POLICY, OUTPUT_LIMIT_NOTICE, TOOL_REJECTED, format_tool_proposal_issue,
    max_output_tokens_from_config, tool_outcome_ok,
)

logger = logging.getLogger(__name__)
DEFAULT_CHILD_TOOL_ROUNDS = 6
DEFAULT_MEMBER_SETTLE_GRACE_S = 5.0

__all__ = [
    "RESTRICTED_TOOL_NAMES",
    "ScopedToolSource",
    "SubagentResult",
    "SubagentRunner",
    "run_subagents_parallel",
    "scope_tool_entries",
    "subagent_continuation",
    "subagent_system_prompt",
]

#: Tools a subagent may NEVER receive — the delegation tools themselves.
#: Enforced so a worker cannot spawn further workers (depth-1 only).
RESTRICTED_TOOL_NAMES: frozenset[str] = frozenset({"task", "batch_task", "agent_swarm", "agent_council", "delegate_review"})

#: Risk levels a subagent may run unattended by default (no requested subset).
_DEFAULT_ALLOWED_RISK: frozenset[str] = frozenset({"low"})

def _focused_edit_guidance(read_rounds):
    serial = "Submit one edit tool call per round. Use patch_files for related changes if it is available."
    if read_rounds:
        return (
            f"{serial} The exact file reader is available for {read_rounds} opening tool round(s). "
            "Read only the missing anchor or revision. Use an editor in the remaining rounds."
        )
    return f"{serial} Use the retained source and revision with an editor. This turn has no read tools."


def subagent_system_prompt(*, nested_reviews: bool = False, runtime=None) -> str:
    """System prompt handed to every worker (W2, from the pack).

    The nested variant follows the recorded worker's exposed tool scope.
    The host renders and pins it when admitting a new review tree.
    """
    from wairu.integrations.grimoire_runtime import bundled_runtime

    spell = "wairu/subagents/nested_worker_system" if nested_reviews else "wairu/subagents/worker_system"
    return (runtime or bundled_runtime()).render_system(
        spell,
        goal_complete_token=_COMPLETE_MARKER,
        needs_escalation_token=_ESCALATE_MARKER,
    )


def subagent_continuation() -> str:
    """Per-turn nudge driving a worker toward completion (W2, from the pack)."""
    from wairu.integrations.grimoire_runtime import bundled_runtime

    return bundled_runtime().render(
        "wairu/subagents/continuation",
        goal_complete_token=_COMPLETE_MARKER,
        needs_escalation_token=_ESCALATE_MARKER,
    )

#: Callback surfacing a child's tool activity to the parent UI (F2 lines):
#: ``(child_index, tool_name, arguments, status)``.  Sync or async.
ChildActivityCallback = Callable[[int, str, dict[str, Any], str], Any]


@dataclass
class SubagentResult:
    """Structured outcome of one subagent run (the ``task`` tool result).

    Attributes:
        ok: ``True`` when the worker reported completion (GOAL_COMPLETE) within
            budget; ``False`` on a trip, escalation, error, or exhaustion.
        summary: The worker's final visible text (completion sentinel stripped).
        iterations: Number of worker turns executed.
        tools_used: Names of tools the worker actually executed, in order.
        error: A short failure reason when ``ok`` is ``False`` (else ``None``).
        correlation_id: The S-3 child correlation id this worker ran under.
        input_tokens / output_tokens / cost_usd: Best-effort usage totals.
        priced_calls: Calls included in the local cost estimate.
        reported_fees_usd / fee_calls: Provider fees and their observed coverage.
        output_truncated: The final native reply ended at the model's output limit.
    """

    ok: bool = False
    summary: str = ""
    iterations: int = 0
    tools_used: list[str] = field(default_factory=list)
    error: Optional[str] = None
    correlation_id: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    session_id: str | None = None
    metered_calls: int = 0
    unmetered_calls: int = 0
    last_service: dict[str, str] | None = None
    transcript: dict[str, Any] | None = None
    worktree_checkpoint: dict[str, Any] | None = None
    worktree_writes: int | None = None
    required_edits: dict[str, Any] | None = None
    failed_draft: dict[str, Any] | None = None
    verified_draft: dict[str, Any] | None = None
    incomplete_draft: dict[str, Any] | None = None
    cancelled: bool = False
    recovery_state: str | None = None
    replay_changes: tuple[str, ...] = ()
    timed_out: bool = False
    read_evidence: dict[str, Any] | None = None
    finding_evidence: dict[str, Any] | None = None
    output_truncated: bool = False
    lite_verified_draft_cutoff: bool = False
    darwin_verified_draft_stop: bool = False
    terminal_output_pin: dict | None = field(default=None, repr=False, compare=False)
    priced_calls: int = 0
    reported_fees_usd: float = 0.0
    fee_calls: int = 0
    budget_waits: int = 0
    budget_wait_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Render as the JSON-friendly tool-result payload."""
        payload: dict[str, Any] = {
            "ok": self.ok,
            "summary": self.summary,
            "iterations": self.iterations,
            "tools_used": list(self.tools_used),
        }
        if self.transcript is not None:
            payload["transcript"] = self.transcript
            if self.lite_verified_draft_cutoff:
                payload["lite_verified_draft_cutoff"] = True
            if self.darwin_verified_draft_stop:
                payload["darwin_verified_draft_stop"] = True
        if self.read_evidence is not None:
            payload["read_evidence"] = self.read_evidence
        if self.finding_evidence is not None:
            payload["finding_evidence"] = self.finding_evidence
        if self.worktree_checkpoint is not None:
            payload["worktree_checkpoint"] = self.worktree_checkpoint
        if self.worktree_writes is not None:
            payload["worktree_writes"] = self.worktree_writes
        if self.required_edits is not None:
            payload["required_edits"] = self.required_edits
        if self.failed_draft is not None:
            payload["failed_draft"] = self.failed_draft
        if self.verified_draft is not None:
            payload["verified_draft"] = self.verified_draft
        if self.incomplete_draft is not None:
            payload["incomplete_draft"] = self.incomplete_draft
        if self.last_service is not None:
            payload["last_service"] = self.last_service
        if self.cancelled:
            payload["cancelled"] = True
        if self.timed_out:
            payload["timed_out"] = True
        if self.output_truncated:
            payload["output_truncated"] = True
        if self.budget_waits:
            payload.update(budget_waits=self.budget_waits, budget_wait_ms=self.budget_wait_ms)
        if self.error:
            payload["error"] = self.error
        if self.recovery_state:
            payload["recovery_state"] = self.recovery_state
        if self.replay_changes:
            payload["replay_changes"] = list(self.replay_changes)
        if self.session_id:
            payload["session_id"] = self.session_id
        if self.correlation_id:
            payload["correlation_id"] = self.correlation_id
        usage: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
        if self.cancelled or self.timed_out:
            usage["partial"] = True
        if self.unmetered_calls or self.priced_calls or self.fee_calls:
            usage.update(metered_calls=self.metered_calls, unmetered_calls=self.unmetered_calls)
        if self.cost_usd:
            usage["cost_usd"] = round(self.cost_usd, 6)
        if self.priced_calls:
            usage.update(estimated_cost_usd=self.cost_usd, priced_calls=self.priced_calls)
        if self.fee_calls:
            usage.update(reported_fees_usd=self.reported_fees_usd, fee_calls=self.fee_calls)
        payload["usage"] = usage
        return payload


class ScopedToolSource:
    """A :class:`~wairu.plugins.sources.ToolSource` over a fixed entry set.

    Wraps a list of ``(tool_definition, origin_source)`` pairs so a subagent's
    dispatcher sees exactly — and only — the tools it was scoped to.  Execution
    routes to the original source (``origin_source.execute``) for source-backed
    tools, or calls the ``ToolDefinition.handler`` directly for registry tools
    (``origin_source is None``), mirroring the parent dispatcher's resolution.

    Args:
        entries: ``(tool_definition, origin_source)`` pairs, already scoped.
    """

    name = "subagent-scope"

    def __init__(self, entries: list[tuple[Any, Optional[Any]]]) -> None:
        self._entries = list(entries)
        self._by_name: dict[str, tuple[Any, Optional[Any]]] = {
            td.name: (td, src) for td, src in self._entries
        }

    def get_tool_definitions(self) -> list[Any]:
        """Return the scoped tool definitions."""
        return [td for td, _src in self._entries]

    def direct_handler(self, tool_name: str):
        """Return the bound handler only when this scope executes the tool directly."""
        pair = self._by_name.get(tool_name)
        return pair[0].handler if pair and pair[1] is None else None

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute a scoped tool, routing to its original source or handler."""
        pair = self._by_name.get(tool_name)
        if pair is None:
            raise LookupError(f"Tool {tool_name!r} not in this subagent's scope")
        tool_def, origin = pair
        if origin is None:
            return await tool_def.handler(**arguments)
        return await origin.execute(tool_name, arguments)

    def __repr__(self) -> str:
        return f"<ScopedToolSource tools={sorted(self._by_name)!r}>"


def scope_tool_entries(
    parent_entries: Iterable[tuple[Any, Optional[Any]]],
    *,
    requested: Optional[list[str]] = None,
    allow_default: Optional[Iterable[str]] = None,
    persona_allow: Optional[Iterable[str]] = None,
) -> list[tuple[Any, Optional[Any]]]:
    """Compute the tool entries a subagent may use (the security boundary, F10).

    Starting from the parent's own tool entries (so a subagent can never gain a
    tool the parent lacks), every candidate is filtered by, in order:

    1. **Restricted names** — delegation tools are dropped from inherited
       scopes. A recorded review can receive a separately admitted source.
    2. **Approval gate** — ``requires_approval`` tools are dropped (a worker
       runs unattended; there is no human to approve).
    3. **Parent persona allowlist** — when the parent runs under a persona tool
       allowlist, tools outside it are dropped.
    4. **Requested subset / default** — if ``requested`` names are given, only
       those survive; else if ``allow_default`` is configured, only those; else
       the conservative default keeps parent tools whose ``risk_level`` is low.

    Args:
        parent_entries: ``(tool_definition, origin_source)`` pairs from the
            parent dispatcher (:meth:`ToolDispatcher.list_tool_entries`).
        requested: Explicit tool names the caller asked for, or ``None``.
        allow_default: Configured default allowlist (``[wairu.subagents]
            allow_tools``), or ``None`` to use the low-risk default.
        persona_allow: The parent persona's tool allowlist, or ``None``.

    Returns:
        The scoped ``(tool_definition, origin_source)`` pairs (order preserved).
    """
    requested_set = {str(n) for n in requested} if requested else None
    default_set = {str(n) for n in allow_default} if allow_default else None
    persona_set = {str(n) for n in persona_allow} if persona_allow is not None else None

    scoped: list[tuple[Any, Optional[Any]]] = []
    for td, src in parent_entries:
        name = str(getattr(td, "name", ""))
        if not name or name in RESTRICTED_TOOL_NAMES:
            continue
        if getattr(td, "requires_approval", False):
            continue
        if persona_set is not None and name not in persona_set:
            continue
        if requested_set is not None:
            if name not in requested_set:
                continue
        elif default_set is not None:
            if name not in default_set:
                continue
        elif str(getattr(td, "risk_level", "low")) not in _DEFAULT_ALLOWED_RISK:
            continue
        scoped.append((td, src))
    return scoped


def _make_circuit_breaker(max_iterations: int) -> Any:
    """Build a started :class:`AgentCircuitBreaker`, or ``None`` if unavailable.

    Soft dependency on llmcore's resilience package: a missing/renamed module
    degrades to ``None`` and the runner falls back to a plain iteration cap.
    """
    try:
        from llmcore.agents.resilience.circuit_breaker import AgentCircuitBreaker
    except Exception as e:  # pragma: no cover - llmcore always present in-repo
        logger.debug("AgentCircuitBreaker unavailable (iteration cap only): %s", e)
        return None
    # Keep progress-stall from interfering: we lack a semantic progress signal,
    # so the authoritative guards here are iteration count and repeated error.
    stall_threshold = max(1, min(50, int(max_iterations) + 5))
    try:
        breaker = AgentCircuitBreaker(
            max_iterations=max(1, int(max_iterations)),
            max_same_errors=3,
            progress_stall_threshold=stall_threshold,
        )
        breaker.start()
        return breaker
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Circuit breaker construction failed (iteration cap only): %s", e)
        return None


_MEMBER_DEADLINE = "wairu-member-deadline"


class _MemberCutoff:
    """Fence new work and allow an admitted local turn close to finish."""

    def __init__(self, timeout: asyncio.Timeout, grace_s: float) -> None:
        self._timeout = timeout
        self._deadline = timeout.when()
        self._grace_s = grace_s
        self._loop = asyncio.get_running_loop()

    def received(self) -> None:
        deadline = self._deadline
        if deadline is not None and self._loop.time() < deadline:
            self._timeout.reschedule(deadline + self._grace_s)

    def admit(self) -> None:
        deadline = self._deadline
        if deadline is not None and self._loop.time() >= deadline:
            raise asyncio.CancelledError(_MEMBER_DEADLINE)
        self._timeout.reschedule(deadline)

    def begin_local_close(self) -> None:
        """Keep the batch deadline governing the admitted turn's publication."""
        until = self._timeout.when()
        if until is not None and self._loop.time() >= until:
            raise asyncio.CancelledError(_MEMBER_DEADLINE)
        self._timeout.reschedule(None)


class _CutoffSchedule:
    """Forward a member schedule, marking each complete provider reply for the cutoff."""

    def __init__(self, schedule: MemberSchedule, cutoff: _MemberCutoff) -> None:
        self._schedule = schedule
        self._cutoff = cutoff

    def __getattr__(self, name: str) -> Any:
        return getattr(self._schedule, name)

    def for_request(self, stream: str, sequence: int, **options) -> _CutoffSchedule:
        return _CutoffSchedule(self._schedule.for_request(stream, sequence, **options), self._cutoff)

    @asynccontextmanager
    async def slot(self, provider: str, model: str):
        self._cutoff.admit()
        async with self._schedule.slot(provider, model):
            yield
            # llmcore holds the slot through the complete reply (or its mapped error).
            self._cutoff.received()


class SubagentRunner:
    """Runs ONE scoped, budget-bounded worker to completion (F10).

    The worker gets its own llmcore chat session (a unique child session id) and
    its own :class:`ToolDispatcher` scoped to ``tool_entries`` (already filtered
    by :func:`scope_tool_entries`).  :meth:`run` drives the dispatcher's
    ``run_turn`` loop until the worker reports ``GOAL_COMPLETE``, requests
    escalation, exhausts its iteration budget, or the circuit breaker trips.

    Args:
        llmcore: The shared ``LLMCore`` instance.
        parent_session_id: The parent dispatcher's session id (basis for the
            unique child session id and the correlation child id fallback).
        tool_entries: The scoped ``(tool_definition, origin_source)`` pairs the
            worker may use.  Re-filtered defensively for the restricted /
            approval-gated tools so a mis-scoped caller cannot smuggle them in.
        max_iterations: Hard cap on worker turns (also the circuit breaker's
            iteration limit).
        max_cost: Optional observed USD threshold. Once reached, the worker
            cannot send another model request. ``None`` disables the threshold.
        provider / model: Optional provider/model overrides for the worker.
        child_index: 1-based ordinal used in the child session/correlation ids.
        escalation_manager: Optional llmcore ``EscalationManager``; used to
            escalate an unrecoverable failure.  ``None`` → the runner simply
            returns ``ok=False``.
        parent_usage_tally: Optional parent :class:`UsageTally`; the worker's
            usage is folded into it on completion.
        on_activity: Optional callback surfacing the worker's tool activity to
            the parent UI (F2 live child progress).
        max_tool_rounds: Inner tool-round cap per worker turn.
        system_prompt: Optional pre-rendered worker system prompt (a caller
            holding a session Grimoire runtime threads its own render so a
            user overlay applies).  ``None`` renders
            ``wairu/subagents/worker_system`` from the bundled pack (W2).
        continuation: Optional pre-rendered per-turn nudge; ``None`` renders
            ``wairu/subagents/continuation`` from the bundled pack.
    """

    def __init__(
        self,
        llmcore: Any,
        *,
        parent_session_id: str,
        tool_entries: list[tuple[Any, Optional[Any]]],
        max_iterations: int = 8,
        max_cost: Optional[float] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        child_index: int = 1,
        escalation_manager: Optional[Any] = None,
        parent_usage_tally: Optional[Any] = None,
        on_activity: Optional[ChildActivityCallback] = None,
        max_tool_rounds: int = DEFAULT_CHILD_TOOL_ROUNDS,
        member_settle_grace_s: float = DEFAULT_MEMBER_SETTLE_GRACE_S,
        coding_loop: bool = False,
        history: dict[str, Any] | None = None,
        spend_guard: BudgetGuard | None = None,
        request_schedule: MemberSchedule | None = None,
        member_route: MemberRoute | None = None,
        review: bool = False,
        inbox: WorkerInbox | None = None,
        system_prompt: Optional[str] = None,
        continuation: Optional[str] = None,
        recorded_worker: RecordedWorker | None = None,
        hooks: Any = None,
        delegation: Any = None,
    ) -> None:
        self._llmcore = llmcore
        self._member_route = member_route
        self._review = review
        self._inbox = inbox
        self._recorded_worker = recorded_worker
        self._delegation = delegation
        self._checkout = recorded_worker.checkout if recorded_worker else None
        self._request_schedule = request_schedule
        self._cutoff: _MemberCutoff | None = None
        self._member_settle_grace_s = member_settle_grace_s
        self._spend_guard = spend_guard
        self._hooks = hooks
        self._parent_session_id = str(parent_session_id)
        # Defense in depth: even if a caller passed unscoped entries, strip the
        # delegation tools and approval-gated tools here too.
        self._tool_entries = [
            (td, src)
            for td, src in tool_entries
            if str(getattr(td, "name", "")) not in RESTRICTED_TOOL_NAMES
            and (
                not getattr(td, "requires_approval", False)
                or (self._checkout and src is None
                    and getattr(getattr(td.handler, "__self__", None), "worker_checkout", None) is self._checkout)
            )
        ]
        self._max_iterations = max(1, int(max_iterations))
        self._max_cost = nonnegative_usd(max_cost) or None
        self._provider = provider
        self._model = model
        self._child_index = int(child_index)
        self._escalation_manager = escalation_manager
        self._parent_usage_tally = parent_usage_tally
        self._on_activity = on_activity
        # Peer discovery and delivery are separate native steps of one worker turn.
        self._coding_loop = coding_loop or recorded_worker is not None or (inbox is not None and inbox.peers is not None)
        self._fork_history = history
        self._max_tool_rounds = max(1, int(max_tool_rounds))
        self._admitted_review_system = system_prompt if review else None
        self._system_prompt = system_prompt if system_prompt is not None else subagent_system_prompt()
        self._continuation = continuation if continuation is not None else subagent_continuation()

    async def run(self, description: str, *, timeout_seconds: float | None = None) -> SubagentResult:
        """Drive the worker to completion and return its structured result.

        Never raises: any unrecoverable failure is captured into the returned
        :class:`SubagentResult` (``ok=False`` plus an ``error`` reason).
        """
        parent_cid = current_correlation_id() or self._parent_session_id
        child_cid = f"{parent_cid}-sub{self._child_index}"
        result = SubagentResult(correlation_id=child_cid)
        if timeout_seconds is not None and timeout_seconds <= 0:
            result.timed_out = True
            result.error = "Reviewer reached its wall-clock time limit."
            return result
        limit = asyncio.timeout(timeout_seconds)
        with correlation_scope(child_cid):
            try:
                async with limit:
                    if timeout_seconds is not None and self._recorded_worker and self._request_schedule:
                        self._cutoff = _MemberCutoff(limit, self._member_settle_grace_s)
                    await self._drive(description, result)
            except TimeoutError:
                result.ok = False
                result.timed_out = limit.expired()
                result.error = ("Reviewer reached its wall-clock time limit." if result.timed_out else
                                "Subagent operation timed out.")
                return result
            except asyncio.CancelledError as exc:
                if exc.args != (MEMBER_STOP,):
                    if exc.args != (_MEMBER_DEADLINE,):
                        raise
                    result.ok = False
                    result.timed_out = True
                    result.error = "Reviewer reached its wall-clock time limit."
                    return result
                result.ok = False
                result.cancelled = True
                result.error = "Stopped by operator"
                return result
            except Exception as e:  # pragma: no cover - defensive catch-all
                logger.warning("Subagent %s crashed: %s", self._child_index, e)
                result.ok = False
                result.error = f"subagent crashed: {e}"
            finally:
                self._cutoff = None
                if guard := self._spend_guard:
                    guard.retire_peer_reservations()
                    result.budget_waits = guard.reservation_waits
                    result.budget_wait_ms = round(guard.reservation_wait_seconds * 1000)
        await self._maybe_escalate(result)
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    async def _approve_worktree_edit(definition, arguments, context) -> bool:
        from wairu.sessions.batch_patch import bound_patch
        from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

        preview = context.preview
        if patch := bound_patch(definition):
            return patch.worker_checkout is not None and preview is not None and not preview.error and bool(preview.files)
        return (
            definition.name in WORKTREE_EDITS and preview is not None and preview.error is None
            and bool(preview.revision and preview.proposed_revision)
        )

    async def _drive(self, description: str, result: SubagentResult) -> None:
        """Run the worker loop, mutating ``result`` in place."""
        from wairu.sessions.tower_surveys import is_survey

        if not self._tool_entries and not is_survey(self._recorded_worker):
            result.ok = False
            result.error = "no tools available to the subagent after scoping"
            return
        if self._checkout:
            from wairu.sessions.worktrees import WorkerCheckoutChanged

            if self._recorded_worker:
                try:
                    await asyncio.to_thread(self._recorded_worker.check_worktree_input)
                except WorkerCheckoutChanged as exc:
                    if not self._checkout.restart_checkpoint:
                        raise
                    result.ok = False
                    result.error = str(exc)
                    result.recovery_state = WORKER_RESTART_CHECKOUT_CHANGED
                    return
            else:
                await asyncio.to_thread(self._checkout.worktrees.check_worker_checkout, self._checkout.binding)

        child_session_id = f"{self._parent_session_id}-sub{self._child_index}-{uuid.uuid4().hex[:8]}"
        instruction = self._system_prompt
        checkpoint = self._inbox.checkpoint if self._inbox else None
        history = checkpoint["history"] if checkpoint else self._fork_history
        prefix = None
        if self._recorded_worker:
            child_session_id, instruction, prefix = await self._open_recorded_worker_session(history, instruction)
        elif history is None:
            await self._ensure_session(child_session_id)
        else:
            from wairu.sessions.swarm_history import fork_worker, verify_review_prefix
            if checkpoint or "source_id" in history:
                instruction = await verify_review_prefix(self._llmcore, history)
                if self._admitted_review_system is not None and instruction != self._admitted_review_system:
                    raise ValueError("Saved worker instruction differs from its admitted system message")
            child_session_id = await fork_worker(
                self._llmcore, history, child_session_id, instruction
            )
        result.session_id = child_session_id

        source = ScopedToolSource(self._tool_entries)
        route = self._recorded_worker.route if self._recorded_worker else None
        pool = route if isinstance(route, CodingPool) else None
        protocol = (getattr(self._llmcore, "config", {}) or {}).get("wairu", {}).get("protocol", {})
        approved_idle = self._recorded_worker.workflow_stream_idle_seconds if self._recorded_worker else None
        idle_seconds = (stream_idle_seconds_from_config(protocol) if approved_idle is None
                        else stream_idle_seconds_from_config(None, override=approved_idle))
        local_tools = self._checkout or (self._recorded_worker and (self._recorded_worker.engine or {}).get("workflow_reader"))
        dispatcher = ToolDispatcher(
            self._llmcore,
            child_session_id,
            coding_loop=self._coding_loop,
            provider=None if pool else self._provider,
            model=None if pool else self._model,
            **({"tools": [td for td, _ in self._tool_entries]} if local_tools else {}),
            sources=([] if local_tools else [source]) + (
                [self._inbox.peers] if self._inbox and self._inbox.peers else []
            ) + ([self._delegation] if self._delegation else []),
            spend_guard=self._spend_guard,
            worker_spend=WorkerSpendLimit(self._max_cost) if self._max_cost is not None else None,
            # Only a recorded worker journals every later turn, request and tool round,
            # so only it may finish settling a reply received before its deadline.
            request_schedule=(
                _CutoffSchedule(self._request_schedule, self._cutoff)
                if self._request_schedule is not None and self._cutoff is not None and self._recorded_worker
                else self._request_schedule
            ),
            member_route=self._member_route,
            coding_pool=pool,
            hooks=self._hooks,
            stream_idle_seconds=idle_seconds,
            guarded_stream_idle=approved_idle is not None,
            # Autonomous worker: no human in the loop, so any approval-gated
            # tool that slips through is denied (and never fed back).
            approval_callback=self._approve_worktree_edit if self._checkout else None,
            defer_pending_approvals=not self._checkout,
            on_tool_activity=self._child_activity if self._on_activity else None,
        )

        iteration_limit = self._max_iterations
        if self._recorded_worker:
            if repair_turns := (self._recorded_worker.engine or {}).get("max_draft_repair_turns"):
                iteration_limit = max(iteration_limit, repair_turns + 1)
            try:
                repair_at = await asyncio.to_thread(self._recorded_worker.evidence_repair_iteration)
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            iteration_limit = max(iteration_limit, repair_at + 1)
        evidence_limit = max(
            iteration_limit,
            self._max_iterations + (self._recorded_worker.required_evidence_retry_turns if self._recorded_worker else 0),
        )
        breaker = _make_circuit_breaker(evidence_limit)
        message = checkpoint["prompt"] if checkpoint else self._initial_message(description)
        if checkpoint is None and self._fork_history and "dialogue" in self._fork_history:
            from wairu.sessions.swarm_history import validate_fork_dialogue

            dialogue = self._fork_history["dialogue"]
            validate_fork_dialogue(dialogue)
            message = ("Your parent shared these earlier Darwin exchanges as historical evidence.\n\n"
                       f"{dialogue['text']}\n\nCurrent worker assignment\n{message}")
        required_reads = self._recorded_worker.required_reads if self._recorded_worker else ()
        finding_policy = self._recorded_worker.finding_policy if self._recorded_worker else None
        finding_instruction = finding_prompt(finding_policy, required_reads) if finding_policy else ""
        batch_reads = any(td.name == "read_file_ranges" for td, _ in self._tool_entries)
        if required_reads and not checkpoint:
            from wairu.sessions.swarm_evidence import required_read_prompt

            message = f"{message}\n\n{required_read_prompt(required_reads, batch_reads=batch_reads)}"
        if finding_instruction and not checkpoint:
            message = f"{message}\n\n{finding_instruction}"
        if self._inbox and self._inbox.peers and not checkpoint:
            from wairu.integrations.grimoire_runtime import bundled_runtime

            peers = self._inbox.peers
            runtime = bundled_runtime()
            if peers.grant:
                variables = {
                    "member": str(self._inbox.member),
                    "positions": ", ".join(str(n) for n in peers.grant["members"] if n != self._inbox.member),
                    "assignment": message,
                }
                if self._recorded_worker:
                    message = runtime.render("wairu/subagents/guarded_peer_assignment", **variables)
                else:
                    message = runtime.render(
                        "wairu/subagents/peer_assignment", generation=str(self._inbox.generation), **variables,
                    )
            if peers.group:
                message = runtime.render(
                    "wairu/subagents/cross_peer_assignment", worker=peers.worker_id, assignment=message,
                )
        compaction = self._recorded_worker.compaction if self._recorded_worker else None
        focused_continuation = "continuation_threshold_tokens" in (compaction or {}).get("policy", {})
        has_worktree_editor = self._checkout is not None and any(
            tool.name in WORKTREE_EDITS or tool.name == PATCH_FILES for tool, _ in self._tool_entries
        )
        engine = (self._recorded_worker.engine or {}) if self._recorded_worker else {}
        scoped_darwin_continuation = bool(
            self._checkout and engine.get("scope_limit_continuation")
            and (self._checkout.edit_baseline or engine.get("apply_edit_tool_reserve"))
        )
        hard_cap = evidence_limit + 3
        turns = checkpoint["iteration"] if checkpoint else 0
        pending_error: Optional[str] = None
        worker_output = None
        repair_input = None
        finding_repair = ""
        repair_required_read = False
        repair_focus = False
        retrying_boundary_argument = False
        focus_darwin_edit = False
        darwin_argument_editor = None
        from wairu.sessions.swarm_required_paths import HOSTED_REQUIRED_PATH_PROGRESS, worker_progress_paths

        lite_worker = self._recorded_worker is not None and self._recorded_worker.engine is None
        required_paths = worker_progress_paths(self._recorded_worker) if has_worktree_editor else ()
        draft_paths = (
            self._checkout.required_edit_paths if has_worktree_editor and engine.get("focus_draft_repair_paths") else ()
        )
        tracked_paths = required_paths or draft_paths
        recorded_path_progress = bool(
            required_paths and self._checkout.required_edit_path_progress == HOSTED_REQUIRED_PATH_PROGRESS
        )
        edit_retry_limit = (
            self._recorded_worker.required_edit_retry_turns
            if has_worktree_editor and (lite_worker or required_paths)
            else 0
        )
        edit_retries = 0
        edit_recorded = False
        require_unchanged_checkout = False
        pending_paths = list(required_paths)
        path_images = []
        settled_paths = {}
        best_path_count = 0
        focused_path_retry = False
        read_limit = self._recorded_worker.required_edit_read_limit_turns if edit_retry_limit else 0
        count_uncapped_turns = read_limit and self._recorded_worker.required_edit_count_uncapped_turns
        read_limit_hits = 0
        focus_reads = self._recorded_worker.required_edit_focus_read_rounds if lite_worker and edit_retry_limit else None
        if focus_reads is not None:
            focus_reads = min(focus_reads, self._max_tool_rounds - 1)

        while True:
            if iteration_limit <= turns < evidence_limit:
                result.error = f"reached max_iterations={iteration_limit} without completion"
                break
            if breaker is not None:
                check = breaker.check(
                    iteration=turns,
                    progress=min(0.99, turns / float(iteration_limit)),
                    error=pending_error,
                )
                pending_error = None
                if check.tripped:
                    result.error = f"circuit breaker tripped: {check.message}"
                    break
            elif turns >= iteration_limit:
                result.error = f"reached max_iterations={iteration_limit} without completion"
                break
            if turns >= hard_cap:  # absolute safety net
                result.error = result.error or "subagent exceeded hard iteration cap"
                break
            if self._cutoff is not None:
                self._cutoff.admit()

            peers = self._inbox.peers if self._inbox else None
            last_peer_receipt = peers.last_receipt if peers else None
            turn_admission = {}
            result.finding_evidence = None
            focused_repair_turn = repair_focus
            path_retry_turn = focused_path_retry
            read_repair_turn = repair_required_read
            repair_required_read = False
            try:
                if self._recorded_worker:
                    turn, worker_output, turn_admission, turn_path_images = await self._run_recorded_worker_turn(
                        dispatcher, turns, message, instruction, worker_output, prefix=prefix, repair_input=repair_input,
                        assignment=description, finding_guidance=finding_repair,
                        repair_required_read=read_repair_turn,
                        protocol=protocol, iteration_limit=iteration_limit,
                        retrying_boundary_argument=retrying_boundary_argument,
                        previous_edit=edit_recorded if lite_worker and edit_retry_limit else None,
                        progress_paths=tracked_paths,
                        require_unchanged_checkout=require_unchanged_checkout,
                        focus_darwin_edit=focus_darwin_edit,
                        darwin_argument_editor=darwin_argument_editor,
                        edit_focus_read_rounds=(
                            focus_reads if focused_repair_turn or path_retry_turn
                            or (not required_paths and edit_retries and not edit_recorded) else None
                        ),
                    )
                    repair_input = None
                    repair_focus = False
                    finding_repair = ""
                    retrying_boundary_argument = False
                    require_unchanged_checkout = False
                    focus_darwin_edit = False
                    darwin_argument_editor = None
                    focused_path_retry = False
                else:
                    turn = await dispatcher.run_turn(
                        message, instruction,
                        max_tool_rounds=checkpoint["rounds"] if checkpoint else self._max_tool_rounds,
                        **({"worker_inbox": self._inbox, "iteration": turns} if self._inbox else {}),
                    )
                checkpoint = None
            except asyncio.CancelledError:
                if self._recorded_worker:
                    await self._retain_interrupted_tools(result, turns)
                result.iterations = turns
                self._fold_usage(dispatcher, result)
                raise
            except WorkerSpendStopped as exc:
                turns += 1
                result.error = str(exc)
                result.tools_used.extend(exc.tools)
                break
            except Exception as e:
                turns += 1
                failure = (provider_failure_metadata(e)
                           if self._recorded_worker and not isinstance(e, ResponseReserveOverflow) else None)
                pending_error = format_provider_failure(failure) if failure else str(e)
                result.error = pending_error
                if self._recorded_worker:
                    await self._retain_interrupted_tools(result, turns - 1)
                    if status := getattr(e, "state", None):
                        if status == RANKED_SEARCH_REVOKED:
                            result.error = status
                            break
                        result.error = f"{status}: {pending_error}"
                        if status == "provider_retry_changed":
                            result.replay_changes = getattr(e, "replay_changes", ())
                        if (
                            not self._recorded_worker.guarded
                            or self._recorded_worker.engine is not None
                            or status in (WORKER_ACCOUNTING_PENDING, WORKER_BUDGET_WAIT, WORKER_FEEDBACK_PENDING, WORKER_REPLY_PENDING,
                                          WORKER_DRAFT_SNAPSHOT_CHANGED, WORKER_DRAFT_VERIFIER_UNAVAILABLE, WORKER_RETRY_SOURCE_CHANGED,
                                          "context_recovery_stopped")
                            or (self._delegation and status == "swarm_pending")
                            or (self._recorded_worker.workflow_review_file and status == "provider_outcome_unknown")
                            or ((self._recorded_worker.nested_parent or self._recorded_worker.attached_retry)
                                and status in {"outcome_unknown", "provider_outcome_unknown"})
                        ):
                            result.recovery_state = status
                    break
                if self._spend_guard and (status := self._spend_guard.failure_status(e)):
                    result.error = f"{status}: {e}"
                    break
                if peers and peers.last_receipt != last_peer_receipt:
                    result.error = f"Turn failed after sending {peers.last_receipt}: {e}"
                    break
                if self._inbox and (self._inbox.inflight is not None or self._inbox.checkpoint
                                    or isinstance(e, SteeringError)):
                    break
                if isinstance(e, RouteEvidenceError) or (self._member_route and classify(e) == ErrorClass.FATAL):
                    break
                if self._request_schedule and (
                    isinstance(e, ScheduleDeadline) or classify(e) == ErrorClass.RATE_LIMIT
                    or getattr(e, "retryable", None) is False
                ):
                    break
                logger.debug("Subagent %s turn error: %s", self._child_index, e)
                continue

            turns += 1
            native_edit = False
            for executed in turn.tools_executed:
                name = executed.get("tool_name")
                if name:
                    result.tools_used.append(str(name))
                if name in WORKTREE_EDITS | {PATCH_FILES} and tool_outcome_ok(name, executed):
                    native_edit = True
            edit_recorded = (edit_recorded or native_edit) and not turn.required_edit_reverted
            path_progress = False
            if tracked_paths and turn.required_edit_reverted:
                path_images.clear()
                settled_paths.clear()
                pending_paths = list(required_paths)
            elif tracked_paths and turn_path_images:
                from wairu.sessions.required_edits import net_native_edits

                path_images.extend(turn_path_images)
                settled_paths = net_native_edits(self._checkout.root, tracked_paths, path_images)
                pending_paths = [path for path in required_paths if path not in settled_paths]
                if required_paths and len(settled_paths) > best_path_count:
                    path_progress = True
                    best_path_count = len(settled_paths)
                    read_limit_hits = 0
            still_needs_edit = bool(pending_paths) if required_paths else not edit_recorded

            retry_cutoff = (
                turn.output_truncated and not turn.tool_stop and still_needs_edit
                and turn_admission.get("record_buffered_finish_reason")
                and edit_retries < edit_retry_limit and turns < iteration_limit
            )
            repair_cutoff = bool(
                turn.output_truncated and turn.draft_repair and turn_admission.get("repair_failed_draft_after_cutoff")
            )
            text = "" if retry_cutoff or repair_cutoff else turn.response_text or ""
            if turn.output_truncated and not (retry_cutoff or repair_cutoff):
                result.summary = strip_worker_control_tokens(text)
                result.error = OUTPUT_LIMIT_NOTICE
                result.output_truncated = True
                result.read_evidence = turn.read_evidence
                result.terminal_output_pin = worker_output
                break
            if turn.tool_stop and not turn.draft_repair:
                result.summary = text
                if turn.boundary_argument_issue and turns < iteration_limit:
                    from wairu.integrations.grimoire_runtime import bundled_runtime

                    message = bundled_runtime().render(
                        "wairu/subagents/continue_after_argument_rejection",
                        continuation=self._continuation,
                        assignment=self._initial_message(description),
                        diagnosis=format_tool_proposal_issue(turn.boundary_argument_issue),
                    )
                    if finding_instruction:
                        message = f"{message}\n\n{finding_instruction}"
                    if (turn.darwin_argument_stop_at is not None and scoped_darwin_continuation and still_needs_edit
                            and not edit_recorded):
                        tool = turn.boundary_argument_issue.get("tool")
                        if tool in WORKTREE_EDITS | {PATCH_FILES} and any(
                            definition.name == tool for definition, _ in self._tool_entries
                        ):
                            darwin_argument_editor = {"tool": tool, "rejection": turn.darwin_argument_stop_at}
                    retrying_boundary_argument = True
                    continue
                if (
                    self._recorded_worker and self._checkout and turn.tool_stop == TOOL_REJECTED
                    and turn.tool_rejection_code == "output_limit" and turns < iteration_limit
                ):
                    message = (
                        f"{self._continuation}\n\nThe last tool proposal exceeded the output limit. "
                        "Continue with one small complete edit per tool call. Read or change only the lines needed "
                        "for that edit, then move to the next part and verify the result."
                    )
                    continue
                result.error = turn.tool_stop
                from wairu.sessions.tool_outcomes import TOOL_STALL_CONTINUATIONS

                if turn.tool_stop in TOOL_STALL_CONTINUATIONS:
                    result.terminal_output_pin = worker_output
                break
            completion = finding_completion(text, finding_policy)
            if turn.verified_draft_completion:
                completion = token_regex(_COMPLETE_MARKER).sub("", text).strip()
            summary_retried = turn.checked_summary_finish is not None
            final_answer = turn.checked_summary_finish in (None, "stop")
            complete = completion is not None and final_answer
            escalation = worker_escalation(text)
            escalate = escalation is not None and final_answer
            can_continue_after_cutoff = escalation is not None and worker_can_continue_after_tool_limit(escalation)
            reported_missing_editor = bool(
                escalation and has_worktree_editor and not can_continue_after_cutoff
                and worker_requested_file_edit_access(escalation)
            )
            continue_after_limit = (
                escalation is not None and turn.tool_round_limit_reached is not None
                and turn_admission.get("tool_limit_synthesis") == CONTINUABLE_WORKER_SYNTHESIS_POLICY
                and turns < iteration_limit
                and (can_continue_after_cutoff or reported_missing_editor)
            )
            continue_darwin = (
                not complete and turn.darwin_limit_reason and has_worktree_editor
                and turn_admission.get("darwin_continuation_admitted") and turns < iteration_limit
                and worker_can_continue_after_hosted_limit(text, allow_unmarked=scoped_darwin_continuation)
            )
            continue_after_limit = continue_after_limit or continue_darwin
            if continue_after_limit:
                escalate = False
            if required_reads and complete:
                result.read_evidence = turn.read_evidence
                if not result.read_evidence:
                    result.error = "required_read_evidence_unavailable"
                    break
                if not result.read_evidence["verified"]:
                    result.summary = completion
                    if turns >= evidence_limit:
                        result.error = "required_read_evidence_missing"
                        break
                    iteration_limit = max(iteration_limit, turns + 1)
                    message = required_read_prompt(required_reads, review=result.read_evidence, batch_reads=batch_reads)
                    if finding_instruction:
                        message = f"{message}\n\n{finding_instruction}"
                    repair_required_read = True
                    continue
            if finding_policy is not None and complete:
                if turn.finding_evidence is None:
                    result.error = "required_finding_evidence_unavailable"
                    break
                if not findings_pass(turn.finding_evidence):
                    result.finding_evidence = turn.finding_evidence
                    result.summary = finding_summary(result.finding_evidence)
                    if turns >= evidence_limit:
                        result.error = "required_findings_failed"
                        break
                    iteration_limit = max(iteration_limit, turns + 1)
                    retained = (turn_admission.get("finding_carry") or {}).get("accepted", ())
                    message = finding_prompt(finding_policy, required_reads, result.finding_evidence,
                                             retained_ids=(row["id"] for row in retained), assignment=description)
                    finding_repair = finding_repair_guidance(finding_policy, result.finding_evidence, text)
                    continue
            if turn.draft_repair:
                from wairu.sessions.swarm_draft_checks import draft_repair_prompt

                result.summary = completion if complete else text.strip()
                repair_input = turn.draft_repair
                repair_focus = turn.focus_draft_repair
                guidance = _focused_edit_guidance(focus_reads) if repair_focus else ""
                if unfinished := [path for path in draft_paths if path not in settled_paths]:
                    from wairu.sessions.required_edits import edit_reminder

                    guidance = (
                        edit_reminder(unfinished)
                        + " This is a continuation. Reuse the saved source and inspect only what the pending edits "
                          "or verifier diagnostics still require."
                    )
                message = draft_repair_prompt(
                    repair_input, guidance=guidance,
                )
                if self._recorded_worker.engine is not None or repair_input["evidence"]["state"] == "timed_out":
                    message = f"{self._initial_message(description)}\n\n{message}"
                continue
            missing_paths = []
            if complete and self._checkout and self._checkout.required_edit_paths:
                from wairu.sessions.required_edits import edit_reminder
                from wairu.sessions.swarm_required_paths import worker_path_edits

                if recorded_path_progress:
                    # A later edit can replace these bytes before a restart.
                    # Retry from the closed turn's receipts; settlement checks the live worktree.
                    missing_paths = pending_paths
                else:
                    report = await asyncio.to_thread(
                        worker_path_edits, self._recorded_worker, self._checkout.required_edit_paths, turns,
                    )
                    missing_paths = report["missing"]
                if missing_paths and edit_retries < edit_retry_limit and turns < iteration_limit:
                    edit_retries += 1
                    if required_paths:
                        pending_paths = missing_paths
                        focused_path_retry = True
                        read_limit_hits = 0
                    message = edit_reminder(missing_paths)
                    if focus_reads is not None:
                        message += " " + _focused_edit_guidance(focus_reads)
                    continue
            successful_tools = any(entry.get("success") is True for entry in turn.tools_executed)
            if read_limit and still_needs_edit and not path_progress and (
                turn.tool_round_limit_reached is not None or (count_uncapped_turns and successful_tools)
            ):
                read_limit_hits += 1
            read_limit_exhausted = bool(read_limit and read_limit_hits >= read_limit)
            stalled_edit = (
                not required_paths and edit_retry_limit > 0 and not edit_recorded and not escalate
                and (retry_cutoff or complete or turn.required_edit_reverted or read_limit_exhausted or edit_retries > 0
                     or not successful_tools)
            )
            stalled_paths = bool(pending_paths and not complete and not escalate and (
                retry_cutoff or turn.required_edit_reverted or read_limit_exhausted or not successful_tools
                or (path_retry_turn and not path_progress)
            ))
            stalled_repair = focused_repair_turn and not native_edit and not escalate
            if stalled_paths and edit_retries < edit_retry_limit and turns < iteration_limit:
                from wairu.sessions.required_edits import edit_reminder

                edit_retries += 1
                focused_path_retry = True
                require_unchanged_checkout = turn.required_edit_reverted
                read_limit_hits = 0
                message = edit_reminder(pending_paths)
                if retry_cutoff:
                    message += " The previous reply reached the model's output limit. Keep the next tool call small."
                if focus_reads is not None:
                    message += " " + _focused_edit_guidance(focus_reads)
                continue
            if stalled_edit and edit_retries < edit_retry_limit and turns < iteration_limit:
                edit_retries += 1
                require_unchanged_checkout = turn.required_edit_reverted
                cutoff_guidance = (
                    "The previous reply reached the model's output limit. Keep the next tool call small. "
                    if retry_cutoff else ""
                )
                progress_guidance = (
                    "The worktree matches its admitted checkout after the earlier edits. "
                    if require_unchanged_checkout else "Wairu has recorded no successful edit for this required-change assignment. "
                )
                message = (
                    f"{progress_guidance}"
                    f"{cutoff_guidance}"
                    "Make the next small authorized change with a native edit tool in this turn. "
                    f"Use the full worktree-relative path under {self._checkout.binding['owned_paths']!r}. "
                    "Use the file evidence already available and read the exact window only if its revision or anchor is missing. "
                    "Use the returned draft check when supplied. If you are blocked, give the specific reason with NEEDS_ESCALATION."
                )
                if focus_reads is not None:
                    message += " " + _focused_edit_guidance(focus_reads)
                continue
            finishing = complete or escalate or stalled_edit or stalled_paths or stalled_repair or summary_retried
            if self._recorded_worker and finishing:
                if self._recorded_worker.steering and await asyncio.to_thread(self._recorded_worker.turn(turns).started):
                    # A later closed or reserved turn already claimed the next instruction.
                    message = ""
                    continue
                pin = asdict(await self._llmcore.get_session_input_pin(result.session_id))
                if pin != worker_output:
                    result.error = "history_changed: The terminal recorded worker reply changed"
                    break
            if self._inbox and finishing:
                try:
                    closed = await asyncio.to_thread(self._inbox.close_if_empty)
                except (StopBeforeDispatch, asyncio.CancelledError) as exc:
                    result.iterations = turns
                    self._fold_usage(dispatcher, result)
                    if isinstance(exc, StopBeforeDispatch):
                        raise asyncio.CancelledError(MEMBER_STOP) from None
                    raise
                if not closed:
                    if dispatcher.last_service is None:
                        result.error = "Cannot steer without evidence of the worker's last service"
                        break
                    message = ""
                    continue
            if stalled_edit or stalled_paths or stalled_repair:
                if stalled_repair:
                    result.error = "The checked draft still fails. Its focused repair made no native edit."
                elif stalled_paths:
                    from wairu.sessions.swarm_required_paths import MISSING_REQUIRED_PATH_EDITS

                    result.error = MISSING_REQUIRED_PATH_EDITS
                else:
                    result.error = FRESH_EDIT_MISSING if self._checkout.edit_baseline else REQUIRED_EDIT_MISSING
                result.summary = completion if complete else text.strip()
                result.terminal_output_pin = worker_output
                break
            if complete:
                result.summary = finding_summary(turn.finding_evidence) if turn.finding_evidence else completion
                if missing_paths:
                    from wairu.sessions.swarm_required_paths import MISSING_REQUIRED_PATH_EDITS

                    result.error = MISSING_REQUIRED_PATH_EDITS
                    result.terminal_output_pin = worker_output
                else:
                    result.ok = True
                    result.error = None
                    result.finding_evidence = turn.finding_evidence
                    result.lite_verified_draft_cutoff = turn.lite_verified_draft_cutoff
                    result.darwin_verified_draft_stop = turn.darwin_verified_draft_stop
                break
            if escalate:
                result.ok = False
                result.summary = text.strip()
                result.error = WORKER_ESCALATED
                result.terminal_output_pin = worker_output
                break
            if summary_retried:
                result.summary = strip_worker_control_tokens(text)
                result.error = "The checked draft still lacks a complete delivery summary."
                result.terminal_output_pin = worker_output
                break
            if text.strip():
                result.summary = strip_worker_control_tokens(text) if continue_after_limit else text.strip()
            message = self._continuation
            if continue_darwin and scoped_darwin_continuation:
                message = ("Darwin reached its per-turn limit. Continue on the admitted worktree. "
                           "Use the settled source to make the next authorized edit before inspecting again. "
                           "Read a new page only if the required anchor or its current revision is missing. "
                           "Verify the change once applied.")
                focus_darwin_edit = not edit_recorded
            elif continue_after_limit or (turn.tool_round_limit_reached is not None and focused_continuation):
                from wairu.integrations.grimoire_runtime import bundled_runtime

                message = bundled_runtime().render(
                    "wairu/subagents/continue_after_tool_limit",
                    continuation=message, assignment=self._initial_message(description),
                )
                if continue_after_limit and reported_missing_editor:
                    message += ("\n\nThe tools for your original worktree are available in this iteration. "
                                "Use the saved evidence to make the next small edit within your assigned paths.")
                if turn.darwin_limit_reason:
                    message += ("\n\nDarwin reached its per-turn limit. Continue on the admitted worktree. "
                                "Use the settled source to make the next authorized change, then verify it.")
            if finding_instruction:
                message = f"{message}\n\n{finding_instruction}"

        result.iterations = turns
        self._fold_usage(dispatcher, result)

    async def _open_recorded_worker_session(self, history, instruction):
        from wairu.sessions.swarm_history import content_digest, conversation, fork_worker, read_review_prefix
        from wairu.sessions.swarm_history_inputs import inherit_input_occurrences

        session_id = self._recorded_worker.session
        client = self._llmcore
        source_prefix = None
        if history and "source_id" in history:
            instruction, source_prefix = await read_review_prefix(client, history)
            if self._admitted_review_system is not None and instruction != self._admitted_review_system:
                raise ValueError("Saved worker instruction differs from its admitted system message")
        pin = await client.get_session_input_pin(session_id)
        if pin.digest is None:
            if history:
                await fork_worker(client, history, session_id, instruction, destination=session_id)
            else:
                return session_id, instruction, None
        saved = await client.get_session(session_id)
        if [message.content for message in saved.messages if message.role == "system"] != [instruction]:
            raise ValueError("The recorded worker's saved system instruction changed")
        prefix = None
        if history:
            prefix = conversation(saved)[:history["messages"]]
            if content_digest(prefix) != history["digest"]:
                raise ValueError("The recorded worker's admitted conversation prefix changed")
            if source_prefix is not None:
                await asyncio.to_thread(inherit_input_occurrences, self._recorded_worker, history, source_prefix, prefix)
        return session_id, instruction, prefix

    async def _run_recorded_worker_turn(self, dispatcher, iteration, prompt, system, previous_output, *, prefix,
                                        iteration_limit, assignment, repair_input=None, protocol=None, edit_focus_read_rounds=None,
                                        retrying_boundary_argument=False, previous_edit: bool | None = None,
                                        require_unchanged_checkout: bool = False, focus_darwin_edit: bool = False,
                                        darwin_argument_editor=None, progress_paths=(), finding_guidance="",
                                        repair_required_read=False):
        from wairu.sessions.coding_archive import storage_binding
        from wairu.sessions.coding_receipts import UnsettledTurn
        from wairu.sessions.swarm_draft_checks import (
            base_check_prompt,
            checks_base,
            draft_repair_for_turn,
            draft_repair_pin,
            require_repair_checkpoint,
        )
        from wairu.sessions.swarm_required_paths import worker_turn_path_images
        from wairu.sessions.trace_capture import WorkerCapture

        receipts = self._recorded_worker.turn(iteration)
        def path_images():
            return tuple(worker_turn_path_images(receipts, self._checkout.root, progress_paths)) if progress_paths else ()

        generation = self._recorded_worker.generation_budget
        receipts.cutoff = self._cutoff
        receipts.repair_input = repair_input
        async with receipts.coordinate_interactive(keep_wal=None), AsyncExitStack() as opening_capture:
            try:
                exists = await asyncio.to_thread(receipts.load_if_started)
                if checks_base(receipts):
                    historical = bool(receipts.steps or receipts.inflight is not None or receipts.closed is not None)
                    prompt = await asyncio.to_thread(base_check_prompt, receipts, prompt, historical=historical)
                finding_carry = receipts.opened.get("finding_carry") if exists else None
                answer_only = bool(exists and receipts.opened.get("finding_correction_answer_only"))
                if not exists and iteration and self._recorded_worker.finding_policy is not None:
                    configured = (protocol or {}).get("worker_findings_answer_only", True)
                    if type(configured) is not bool:
                        raise ValueError("wairu.protocol.worker_findings_answer_only must be a boolean")
                    finding_carry, answer_only = await asyncio.to_thread(
                        receipts.read_finding_correction, allow_answer_only=configured,
                    )
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            turn_rounds = 0 if answer_only else self._max_tool_rounds
            retention = (
                "\n\nWairu retains the already verified findings from this assignment. "
                "Return the corrected entries for the remaining findings and end with GOAL_COMPLETE."
                if finding_carry else ""
            )
            if answer_only:
                retention += "\n\nComplete the correction from the verified excerpts. This request has no tools."
            if finding_guidance:
                # Existing correction requests keep their admitted input. The
                # refined prompt must reconstruct from the same verified report.
                corrected = prompt + finding_guidance
                if not exists or receipts.opened["prompt"] == corrected + retention:
                    prompt = corrected
            prompt += retention
            opening_reads = None
            if exists:
                opening_reads = receipts.opened.get("required_edit_opening_read_rounds")
            elif (iteration == 0 and self._recorded_worker.engine is None and self._checkout
                  and "checkpoint" not in self._checkout.binding
                  and (self._checkout.edit_baseline or self._recorded_worker.required_edit_retry_turns)):
                configured = (protocol or {}).get("required_edit_opening_read_rounds", False)
                if configured is not False:
                    if type(configured) is not int or configured < 0:
                        raise ValueError("wairu.protocol.required_edit_opening_read_rounds must be a nonnegative integer or false")
                    opening_reads = min(configured, self._max_tool_rounds - 1)
            if opening_reads is not None:
                prompt += (
                    "\n\nStart with the scoped file tools and make the requested edit in this turn. "
                    + _focused_edit_guidance(opening_reads)
                )
            if exists:
                if (receipts.opened["prompt"], receipts.opened["system_prompt"], receipts.opened["rounds"]) != (
                    prompt, system, turn_rounds,
                ) or receipts.opened.get("edit_focus_read_rounds") != edit_focus_read_rounds:
                    raise UnsettledTurn("contract_changed", "The recorded worker assignment or round limit changed")
                if generation is not None and (
                    receipts.opened.get("max_output_tokens") != generation["max_output_tokens"]
                    or receipts.opened.get("reasoning_tokens", 0) != generation["reasoning_tokens"]
                ):
                    raise UnsettledTurn("contract_changed", "The recorded worker generation settings changed")
                if receipts.closed is not None:
                    if self._cutoff is not None:
                        self._cutoff.begin_local_close()
                    repair = None
                    if saved_repair := receipts.closed.get("draft_repair"):
                        repair = await asyncio.to_thread(draft_repair_for_turn, receipts)
                        if not repair or draft_repair_pin(repair) != saved_repair:
                            raise UnsettledTurn("draft_check_changed", "The recorded repair evidence changed")
                        if not receipts.allows_draft_repair():
                            repair = None
                    dispatcher.usage_tally.begin_turn()
                    await dispatcher.restore_worker_usage(receipts)
                    final_step = receipts.steps.get(max(receipts.steps, default=-1), {})
                    issue = final_step.get("tool_rejection", {}).get("issue") or {}
                    return (ToolTurnResult(
                        response_text=receipts.closed["response"],
                        tools_executed=receipts.executed_tool_results(),
                        tool_stop=receipts.closed.get("tool_stop"),
                        tool_rejection_code=issue.get("code"),
                        boundary_argument_issue=receipts.boundary_argument_issue(),
                        tool_round_limit_reached=receipts.closed.get("tool_round_limit_reached"),
                        output_truncated=receipts.closed.get("output_truncated", False),
                        read_evidence=receipts.closed.get("read_evidence"),
                        finding_evidence=receipts.closed.get("finding_evidence"),
                        draft_repair=repair,
                        focus_draft_repair=bool(repair and receipts.opened.get("focus_failed_draft")),
                        required_edit_reverted=receipts.closed.get("required_edit_reverted", False),
                        checked_summary_finish=receipts.checked_summary_finish,
                        verified_draft_completion=receipts.closed.get("verified_draft_completion"),
                        darwin_host_handoff=receipts.closed.get("darwin_host_handoff", False),
                        darwin_limit_reason=receipts.closed.get("darwin_limit_reason"),
                        darwin_argument_stop_at=receipts.closed.get("darwin_argument_stop_at"),
                        darwin_verified_draft_stop=receipts.closed.get("darwin_verified_draft_stop", False),
                        lite_verified_draft_cutoff=receipts.closed.get("lite_verified_draft_cutoff", False),
                    ), receipts.closed["output_pin"], receipts.opened, path_images())
            if require_unchanged_checkout and not receipts.effects:
                if not await asyncio.to_thread(self._checkout.matches_required_edit_baseline):
                    raise UnsettledTurn("worktree_changed", "The required edit checkout changed before its focused retry")
            if repair_input is not None and not receipts.effects:
                await asyncio.to_thread(require_repair_checkpoint, self._recorded_worker, repair_input)
            capture = self._recorded_worker.capture
            recorder = None
            if not exists:
                pin = asdict(await self._llmcore.get_session_input_pin(self._recorded_worker.session))
                if previous_output is not None and pin != previous_output:
                    raise UnsettledTurn("history_changed", "The recorded worker history changed between turns")
                route = self._recorded_worker.route
                output_limit = generation["max_output_tokens"] if generation is not None else (
                    max_output_tokens_from_config(protocol) if isinstance(route, MemberRoute)
                    and not self._recorded_worker.guarded and route.openrouter_quote is None else None
                )
                defaults = ((self._recorded_worker.compaction or {}).get("policy", {}).get("context_reserves") or {})
                reserve = recorded_response_token_reserve(
                    self._llmcore, output_limit, protocol, default_reserve=defaults.get("reserved_response_tokens"),
                )
                retry_buffered = (protocol or {}).get("worker_retry_buffered_once", False)
                retry_unsent = (protocol or {}).get("worker_retry_unsent_once", True)
                if type(retry_unsent) is not bool:
                    raise ValueError("wairu.protocol.worker_retry_unsent_once must be a boolean")
                if retry_unsent and receipts.supports_buffered_retry():
                    instance = route.instance or route.provider
                    adapter = self._llmcore.get_provider(instance)
                    retry_unsent = getattr(adapter, "supports_buffered_request_not_sent", False) is True
                if retry_buffered is True and receipts.supports_buffered_retry():
                    from llmcore.providers.vllm_provider import VLLMProvider

                    instance = route.instance or route.provider
                    retry_buffered = isinstance(self._llmcore.get_provider(instance), VLLMProvider)
                require_opening_read = receipts.allows_required_read_opening(self._max_tool_rounds)
                page_defaults = False
                if not answer_only and receipts.allows_required_read_page_defaults():
                    page_defaults = (protocol or {}).get("required_read_page_defaults", True)
                    if type(page_defaults) is not bool:
                        raise ValueError("wairu.protocol.required_read_page_defaults must be a boolean")
                require_repair_read = False
                if repair_required_read and iteration > 0 and receipts.allows_required_read_tool(self._max_tool_rounds):
                    require_repair_read = (protocol or {}).get("required_read_tool_repair", True)
                    if type(require_repair_read) is not bool:
                        raise ValueError("wairu.protocol.required_read_tool_repair must be a boolean")
                required_reader = None
                if (require_opening_read or require_repair_read) and dispatcher.supports_required_read_tool():
                    from wairu.plugins.builtin.files import FilesPlugin

                    native_readers = {
                        tool.name
                        for tool, source in self._tool_entries
                        if source is None and tool.name in ("read_file_lines", "read_file_ranges")
                        and getattr(tool.handler, "__func__", None) is getattr(FilesPlugin, tool.name)
                    }
                    if "read_file_lines" in native_readers:
                        required_reader = "read_file_lines"
                    if (require_opening_read and "read_file_ranges" in native_readers
                            and receipts.allows_required_read_batch_opening(self._max_tool_rounds)):
                        batch_opening = (protocol or {}).get("required_read_tool_opening_batch", True)
                        if type(batch_opening) is not bool:
                            raise ValueError("wairu.protocol.required_read_tool_opening_batch must be a boolean")
                        if batch_opening:
                            required_reader = "read_file_ranges"
                scope_darwin_edit = False
                engine = self._recorded_worker.engine or {}
                darwin_opening_sources = None
                if iteration and self._checkout is not None and (history := engine.get("turn_history")):
                    from wairu.sessions.swarm_darwin_archive import snapshot_darwin_turn_sources
                    from wairu.sessions.swarm_darwin_live_sources import LIVE_SOURCE_LIMITS

                    if limits := engine.get(LIVE_SOURCE_LIMITS):
                        archive_readers = (
                            () if self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool) else self._tool_entries
                        )
                        try:
                            darwin_opening_sources = await asyncio.to_thread(
                                snapshot_darwin_turn_sources, self._recorded_worker, iteration,
                                history.get("max_turns", 1), limits, archive_readers,
                            )
                        except ValueError as exc:
                            raise UnsettledTurn("history_changed", str(exc)) from exc
                if darwin_argument_editor and (
                    len(self._checkout.owned) != 1 or len(darwin_opening_sources or {}) != 1
                    or (darwin_opening_sources or {}).get(self._checkout.owned[0].as_posix(), "missing") == "missing"
                ):
                    darwin_argument_editor = None
                if ((focus_darwin_edit or darwin_argument_editor) and engine.get("scope_limit_continuation")
                        and (self._checkout.edit_baseline or self._checkout.binding.get("checkpoint"))
                        and await asyncio.to_thread(self._checkout.matches_required_edit_baseline)):
                    from wairu.sessions.swarm_darwin_archive import darwin_turn_history

                    history = engine["turn_history"]
                    _, _, scope_darwin_edit = await asyncio.to_thread(
                        darwin_turn_history, self._recorded_worker, iteration, prompt, history["max_bytes"],
                        max_turns=history.get("max_turns", 1), source_revisions=darwin_opening_sources,
                        exact_numbered=darwin_opening_sources is not None,
                    )
                from wairu.sessions.deferred_tools import compact_tool_annotations_from_config

                guarded_context = (dispatcher.worker_guarded_context_policy(protocol)
                                   if self._recorded_worker.guarded and self._recorded_worker.engine is None else {})
                markerless = (protocol or {}).get("worker_findings_accept_unmarked_correction", True) if answer_only else False
                if type(markerless) is not bool:
                    raise ValueError("wairu.protocol.worker_findings_accept_unmarked_correction must be a boolean")
                read_stall_findings = ((protocol or {}).get("worker_findings_check_read_stall", True)
                                       if turn_rounds and receipts.allows_read_stall_findings() else False)
                if type(read_stall_findings) is not bool:
                    raise ValueError("wairu.protocol.worker_findings_check_read_stall must be a boolean")
                register_capture = None
                if isinstance(capture, WorkerCapture):
                    recorder, register_capture = await opening_capture.enter_async_context(capture.opening(receipts))
                await receipts.open(prompt, system, turn_rounds, input_pin={
                    "session": pin, "store": storage_binding(self._llmcore),
                }, send_system=pin["digest"] is None, can_continue=iteration + 1 < iteration_limit,
                    register_capture=register_capture,
                    feedback_assignment=assignment.strip() if prompt else "",
                    output_limit=output_limit, response_token_reserve=reserve,
                    edit_focus_read_rounds=edit_focus_read_rounds,
                    focused_edit_reminder=(protocol or {}).get("worker_focused_edit_reminder", True),
                    stop_on_unavailable_verifier=(protocol or {}).get("worker_stop_on_unavailable_verifier", True),
                    darwin_limit_edit_focus=scope_darwin_edit,
                    darwin_argument_editor=darwin_argument_editor if scope_darwin_edit else None,
                    darwin_opening_sources=darwin_opening_sources,
                    required_edit_opening_read_rounds=opening_reads,
                    required_read_tool_repair=require_repair_read and required_reader == "read_file_lines",
                    required_read_tool_opening=require_opening_read and required_reader is not None,
                    required_read_tool_opening_batch=required_reader == "read_file_ranges",
                    required_read_page_defaults=page_defaults,
                    finding_carry=finding_carry,
                    finding_correction_answer_only=answer_only,
                    markerless_findings=markerless,
                    read_stall_findings=read_stall_findings,
                    reasoning_tokens=generation["reasoning_tokens"] if generation is not None else 0,
                    compact_tool_annotations=(compact_tool_annotations_from_config(protocol)
                                              if self._recorded_worker.engine is None else None),
                    compact_numbered_feedback=(compact_numbered_feedback_from_config(protocol)
                                               if self._recorded_worker.engine is None else None),
                    **guarded_context,
                    retry_checked_summary=(protocol or {}).get("checked_draft_summary_retry", True),
                    complete_verified_lite_draft=(protocol or {}).get("complete_verified_lite_draft", False),
                    finish_after_verified_lite_cutoff=(protocol or {}).get("finish_after_verified_lite_cutoff", False),
                    repair_failed_draft_after_cutoff=(protocol or {}).get("repair_failed_draft_after_cutoff", True),
                    repair_timed_out_draft=(protocol or {}).get("repair_timed_out_draft", True),
                    native_argument_repair_hint=(protocol or {}).get("native_argument_repair_hint", True),
                    native_argument_nested_repair_hint=(protocol or {}).get("native_argument_nested_repair_hint", True),
                    native_argument_repair_scope=(protocol or {}).get("native_argument_repair_scope", "selected"),
                    focused_anchor_read_retry=(protocol or {}).get("focused_anchor_read_retry", True),
                    focused_batch_anchor_read_retry=(protocol or {}).get("focused_batch_anchor_read_retry", True),
                    focused_revision_read_retry=(protocol or {}).get("focused_revision_read_retry", True),
                    focused_batch_revision_read_retry=(protocol or {}).get("focused_batch_revision_read_retry", True),
                    focused_patch_repair_scope=(protocol or {}).get("focused_patch_repair_scope", True),
                    retry_buffered_once=retry_buffered,
                    retry_unsent_once=retry_unsent,
                    feedback_assignment_bytes=(protocol or {}).get("worker_feedback_assignment_bytes", 0),
                    feedback_guidance_after_bytes=(protocol or {}).get(
                        "worker_feedback_guidance_after_bytes",
                        DEFAULT_FEEDBACK_GUIDANCE_AFTER_BYTES if supports_request_guidance(self._llmcore) else 0,
                    ),
                    retry_argument_at_boundary=(False if retrying_boundary_argument else
                                                (protocol or {}).get("worker_retry_argument_at_boundary", True)))
                if isinstance(capture, WorkerCapture):
                    capture.announce(recorder)
                    capture = None
            async with capture(receipts) if capture else nullcontext(recorder) as recorder:
                if recorder and prefix:
                    recorder.select_worker_history(prefix)
                with dispatcher.capture(recorder) if recorder else nullcontext():
                    await receipts.admit_pool()
                    if self._recorded_worker.engine is not None:
                        from wairu.sessions.swarm_darwin import run_darwin_worker

                        dispatcher.usage_tally.begin_turn()
                        result = await run_darwin_worker(dispatcher, receipts)
                    else:
                        if receipts.pending_provider_retry:
                            await receipts.attach_pending_retry_timeout()
                        elif receipts.provider_retry_eligible and await dispatcher._lookup_saved_completion(receipts) is None:
                            await receipts.retry_unanswered()
                        result = await dispatcher.run_turn(
                            prompt, system, max_tool_rounds=turn_rounds, receipts=receipts, worker_inbox=self._inbox,
                        )
                    if receipts.context_retry:
                        from wairu.sessions.reactive_compaction import publish_recovered_handoff

                        await publish_recovered_handoff(self._llmcore, receipts)
                output = asdict(await self._llmcore.get_session_input_pin(self._recorded_worker.session))
                evidence = None
                report_from_stop = False
                finding_read_stall_at = None
                if not result.output_truncated and result.tool_stop and receipts.read_stall_finding_step is not None:
                    final = receipts.steps.get(max(receipts.steps, default=-1), {})
                    if (result.tool_stop == receipts.tool_stall["reason"]
                            and (stalled_answer := receipts.read_stall_finding_answer(final)) is not None):
                        candidate = await asyncio.to_thread(receipts.read_evidence)
                        if candidate["verified"]:
                            evidence = candidate
                            result.response_text = stalled_answer
                            result.tool_stop = None
                            finding_read_stall_at = receipts.tool_stall["sequence"]
                if not result.output_truncated and not result.tool_stop:
                    normalized = receipts.normalize_finding_answer(result.response_text)
                    report_from_stop = normalized != result.response_text
                    result.response_text = normalized
                complete = (not result.output_truncated and not result.tool_stop
                            and finding_completion(result.response_text, self._recorded_worker.finding_policy) is not None)
                if self._recorded_worker.required_reads and (complete or result.output_truncated):
                    if evidence is None:
                        evidence = await asyncio.to_thread(receipts.read_evidence)
                    result.read_evidence = evidence
                if self._recorded_worker.finding_policy is not None and complete and evidence and evidence["verified"]:
                    result.response_text, result.finding_evidence = await asyncio.to_thread(
                        receipts.checked_findings, result.response_text,
                    )
                capped = (receipts.tool_round_limit_reached is not None and not result.tool_stop
                          and not result.output_truncated)
                escalation = worker_escalation(result.response_text)
                if capped and escalation is not None:
                    capped = worker_can_continue_after_tool_limit(escalation)
                focus_partial = (
                    receipts.opened.get("focus_failed_draft") and not result.output_truncated and escalation is None
                    and (not result.tool_stop or (
                        result.tool_stop == TOOL_REJECTED and result.tool_rejection_code == "exclusive_tool"
                    ))
                )
                repair_cutoff = (result.output_truncated and not result.tool_stop
                                 and receipts.can_repair_output_cutoff())
                if (not result.darwin_host_handoff and receipts.allows_draft_repair() and iteration + 1 < iteration_limit
                        and (complete or capped or focus_partial or repair_cutoff
                             or (self._recorded_worker.engine is not None and not result.output_truncated))):
                    result.draft_repair = await asyncio.to_thread(draft_repair_for_turn, receipts)
                    result.focus_draft_repair = bool(result.draft_repair and receipts.opened.get("focus_failed_draft"))
                if (previous_edit is not None and escalation is None and not result.draft_repair
                        and not result.tool_stop and not result.output_truncated and iteration + 1 < iteration_limit
                        and (receipts.has_settled_worktree_edit or (complete and previous_edit))):
                    try:
                        result.required_edit_reverted = await asyncio.to_thread(
                            self._checkout.matches_required_edit_baseline,
                        )
                    except (OSError, sqlite3.Error, ValueError) as exc:
                        logger.debug("Required edit checkpoint unavailable (%s)", type(exc).__name__)
                if self._cutoff is not None:
                    self._cutoff.begin_local_close()
                if (not complete and not (result.verified_draft_completion or result.output_truncated or result.tool_stop or result.draft_repair
                                          or result.required_edit_reverted or result.darwin_host_handoff)
                        and ("verified_draft_baseline" in receipts.opened
                             or (self._recorded_worker.engine or {}).get("complete_verified_draft"))):
                    from wairu.sessions.swarm_draft_checks import draft_completion_proof

                    result.verified_draft_completion = await asyncio.to_thread(
                        draft_completion_proof, receipts, result.response_text, confirm_checkout=True,
                    )
                await receipts.add("turn.closed", "", response=result.response_text, output_pin=output,
                                   **({"tool_stop": result.tool_stop} if result.tool_stop else {}),
                                   **({"output_truncated": True} if result.output_truncated else {}),
                                   **({"truncated_tool_stream": True} if receipts.truncated_tool_stream else {}),
                                   **({"read_evidence": evidence} if evidence is not None else {}),
                                   **({"finding_evidence": result.finding_evidence} if result.finding_evidence else {}),
                                   **({"finding_report_from_stop": True} if report_from_stop else {}),
                                   **({"finding_report_after_read_stall": finding_read_stall_at}
                                      if finding_read_stall_at is not None else {}),
                                   **({"darwin_host_handoff": True} if result.darwin_host_handoff else {}),
                                   **({"darwin_limit_reason": result.darwin_limit_reason}
                                      if result.darwin_limit_reason else {}),
                                   **({"darwin_argument_stop_at": result.darwin_argument_stop_at}
                                      if result.darwin_argument_stop_at is not None else {}),
                                   **({"darwin_verified_draft_stop": True} if result.darwin_verified_draft_stop else {}),
                                   **({"lite_verified_draft_cutoff": True} if result.lite_verified_draft_cutoff else {}),
                                   **({"draft_repair": draft_repair_pin(repair)} if (repair := result.draft_repair) else {}),
                                   **({"required_edit_reverted": True} if result.required_edit_reverted else {}),
                                   **({"verified_draft_completion": proof} if (proof := result.verified_draft_completion) else {}),
                                   **({"tool_round_limit_reached": reached}
                                      if (reached := receipts.tool_round_limit_reached) is not None else {}))
                result.boundary_argument_issue = receipts.boundary_argument_issue()
            return result, output, receipts.opened, path_images()

    async def _ensure_session(self, child_session_id: str) -> None:
        """Best-effort ``LLMCore.create_session`` for the child (isolation).

        The dispatcher would create the session lazily on first ``chat`` anyway;
        this makes the "each subagent = its own llmcore session" contract
        explicit.  Feature-detected and never fatal (test doubles omit it).
        """
        factory = getattr(self._llmcore, "create_session", None)
        if not callable(factory):
            return
        try:
            maybe = factory(session_id=child_session_id)
            if inspect.isawaitable(maybe):
                await maybe
        except Exception as e:
            logger.debug("Child session pre-create skipped: %s", e)

    def _initial_message(self, description: str) -> str:
        """Frame the delegated task as the worker's first user message."""
        task = f"Task: {str(description).strip()}"
        worker = self._recorded_worker
        if worker and worker.continued_draft_check:
            task += (f"\n\nWairu runs the pinned draft check {worker.draft_check['check']} after successful edits. "
                     "If you edit files, report completion after a passing check.")
        elif worker and worker.draft_check and worker.checkout and "checkpoint" not in worker.checkout.binding:
            completion = (
                "Use the base result to diagnose any failure and the results after edits to verify your repair."
                if worker.draft_check.get("check_base") else
                "Use its result to repair the draft and report completion after a passing check."
            )
            task += f"\n\nWairu runs the pinned draft check {worker.draft_check['check']} after successful edits. {completion}"
        if self._fork_history and self._fork_history.get("source_id"):
            return f"Continue your previous review with this new assignment.\n\n{task}"
        if self._fork_history is not None:
            return f"The preceding conversation is reference material from your parent. Work independently on this assignment.\n\n{task}"
        return task

    async def _retain_interrupted_tools(self, result: SubagentResult, iteration: int) -> None:
        turn = self._recorded_worker.turn(iteration)
        try:
            executed = await asyncio.to_thread(turn.read_executed_tools)
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.debug("Interrupted worker tool receipts unavailable (%s)", type(exc).__name__)
            return
        result.tools_used.extend(tool["tool_name"] for tool in executed)

    def _fold_usage(self, dispatcher: ToolDispatcher, result: SubagentResult) -> None:
        """Record the worker's usage on the result and into the parent tally."""
        if self._inbox:
            result.session_id = dispatcher.session_id
        if self._member_route or self._review:
            result.last_service = getattr(dispatcher, "last_service", None)
            if self._recorded_worker and self._member_route and result.last_service:
                result.last_service = {**result.last_service, "adapter_provider": self._member_route.provider}
        tally = getattr(dispatcher, "usage_tally", None)
        if tally is None:
            return
        try:
            result.input_tokens = int(getattr(tally, "input_tokens", 0) or 0)
            result.output_tokens = int(getattr(tally, "output_tokens", 0) or 0)
            result.cost_usd = float(getattr(tally, "cost_usd", 0.0) or 0.0)
            result.metered_calls = int(getattr(tally, "calls", 0) or 0)
            result.unmetered_calls = int(getattr(tally, "unmetered_calls", 0) or 0)
            result.priced_calls = int(getattr(tally, "priced_calls", 0) or 0)
            result.reported_fees_usd = float(getattr(tally, "reported_fees_usd", 0.0) or 0.0)
            result.fee_calls = int(getattr(tally, "fee_calls", 0) or 0)
        except (TypeError, ValueError):
            return
        if self._parent_usage_tally is not None:
            merge = getattr(self._parent_usage_tally, "merge_session", None)
            if callable(merge):
                try:
                    merge(tally)
                except Exception as e:  # pragma: no cover - defensive
                    logger.debug("Parent usage merge skipped: %s", e)

    async def _child_activity(
        self, tool_name: str, arguments: dict[str, Any], status: str
    ) -> None:
        """Forward a child tool-activity event to the parent UI sink."""
        sink = self._on_activity
        if sink is None:
            return
        try:
            outcome = sink(self._child_index, tool_name, arguments, status)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception as e:  # pragma: no cover - UI callback must not kill worker
            logger.debug("Child activity callback failed: %s", e)

    async def _maybe_escalate(self, result: SubagentResult) -> None:
        """Escalate an unrecoverable worker failure, if a manager is wired.

        Best-effort and non-blocking (``wait_for_response=False``): a failed
        escalation never changes the returned result.
        """
        if result.ok or self._escalation_manager is None:
            return
        try:
            from llmcore.autonomous.escalation import EscalationLevel, EscalationReason

            await self._escalation_manager.escalate(
                level=EscalationLevel.ADVISORY,
                reason=EscalationReason.REPEATED_FAILURE,
                title=f"Subagent {self._child_index} failed",
                message=result.error or "subagent did not complete",
                details={
                    "iterations": result.iterations,
                    "tools_used": result.tools_used,
                    "correlation_id": result.correlation_id,
                },
                wait_for_response=False,
            )
        except Exception as e:
            logger.debug("Subagent escalation skipped: %s", e)


MemberStops = Callable[[], Awaitable[set[int]]]
MemberObserver = Callable[[int, SubagentResult | None], Awaitable[float | SubagentResult | None]]


async def run_subagents_parallel(
    runners: list[SubagentRunner],
    descriptions: list[str],
    *,
    max_parallel: int = 3,
    observe_member: MemberObserver | None = None,
    requested_stops: MemberStops | None = None,
    member_routes: list[WorkerRoute | None] | None = None,
) -> list[SubagentResult]:
    """Run several subagents concurrently, capped at ``max_parallel`` (F10).

    Fan-out helper for ``batch_task``: schedules ``len(runners)`` workers under
    an :class:`asyncio.Semaphore` so at most ``max_parallel`` run at once.
    Results preserve input order.  Each runner already captures its own
    failures into a :class:`SubagentResult`, so ``gather`` never propagates an
    exception here.

    Args:
        runners: The per-child :class:`SubagentRunner` instances.
        descriptions: The task descriptions, aligned 1:1 with ``runners``.
        max_parallel: Maximum concurrent workers (>= 1).

    Returns:
        One :class:`SubagentResult` per runner, in input order.
    """
    if len(runners) != len(descriptions):
        raise ValueError("runners and descriptions must be the same length")
    limit = max(1, int(max_parallel))
    semaphore = asyncio.Semaphore(limit)
    routed = RoutedWorkerSlots(member_routes, limit) if member_routes else None

    running: dict[int, asyncio.Task] = {}

    async def _guarded(ordinal: int, runner: SubagentRunner, description: str) -> SubagentResult:
        async with AsyncExitStack() as slot:
            try:
                await slot.enter_async_context(routed.slot(ordinal) if routed else semaphore)
                deadline = await observe_member(ordinal, None) if observe_member else None
                # Fence launch after committing the started event. A stop that was
                # already accepted for a queued child must precede its first send.
                if requested_stops and ordinal in await requested_stops():
                    raise asyncio.CancelledError(MEMBER_STOP)
                timeout = deadline - time.time() if isinstance(deadline, (float, int)) else None
                result = await runner.run(description, **({"timeout_seconds": timeout} if timeout is not None else {}))
            except asyncio.CancelledError as exc:
                if exc.args != (MEMBER_STOP,):
                    raise
                result = SubagentResult(cancelled=True, error="Stopped by operator")
            finally:
                # Once the worker returns, its real result wins a simultaneous stop.
                # A later stop must never interrupt the receipt commit.
                running.pop(ordinal, None)
            if observe_member:
                observed = await observe_member(ordinal, result)
                if isinstance(observed, SubagentResult):
                    return observed
            return result

    async def watch(stops: MemberStops) -> None:
        from wairu.sessions.journal import _is_contention

        while running:
            try:
                selected = await stops()
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
            else:
                for ordinal in selected:
                    task = running.pop(ordinal, None)
                    if task is not None:
                        task.cancel(MEMBER_STOP)
            await asyncio.sleep(0.15)

    async with asyncio.TaskGroup() as workers:
        tasks = [
            workers.create_task(_guarded(i, runner, description))
            for i, (runner, description) in enumerate(zip(runners, descriptions, strict=True), 1)
        ]
        if requested_stops:
            running.update(enumerate(tasks, 1))
            monitor = workers.create_task(watch(requested_stops))
            try:
                await asyncio.gather(*tasks)
            finally:
                monitor.cancel()
    return [task.result() for task in tasks]
