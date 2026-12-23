"""Receipts for a swarm worker's native turns and retry authority."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.patch_files import PATCH_FILES
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.batch_patch import PATCH_OBSERVED, valid_patch_manifest
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.coding_receipts import (
    BUDGETED_CODING_RECEIPT_VERSION,
    CODING_RECEIPT_VERSION,
    GUARDED_WORKER_CAPPED_POOL_TURN_VERSION,
    GUARDED_WORKER_CONTEXT_VERSIONS,
    GUARDED_WORKER_CONTEXT_TURN_VERSION,
    GUARDED_WORKER_FEEDBACK_TURN_VERSION,
    GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION,
    GUARDED_WORKER_STEERING_TURN_VERSION,
    GUARDED_WORKER_STEERING_VERSIONS,
    GUARDED_WORKER_WAKE_CONTEXT_TURN_VERSION,
    POOLED_CODING_RECEIPT_VERSION,
    CodingReceipts,
    UnsettledTurn,
    _valid_digest,
    guarded_worker_context_version,
)
from wairu.sessions.deferred_tools import FIND_TOOLS, SWARM_TOOL_SCHEMA_TURN_VERSION, TOOL_SCHEMA_FIELDS, member_tool_schema
from wairu.sessions.journal import JournalConflict, SessionJournal, _is_contention, contract_digest, drain_write
from wairu.sessions.pool_input import (
    DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION,
    FOCUSED_EDIT_WORKER_TURN_VERSION,
    MARKERLESS_FINDINGS_WORKER_TURN_VERSION,
    READ_STALL_FINDINGS_WORKER_TURN_VERSION,
    VERIFIED_DRAFT_WORKER_TURN_VERSION,
    VERIFIED_DRAFT_WORKER_VERSIONS,
    VERIFIED_LITE_CUTOFF_TURN_VERSION,
    coding_opening_profile_version,
    coding_schema_profile_version,
    coding_wire_profile_version,
    worker_policy_profile_version,
)
from wairu.sessions.provider_failure import buffered_retry_failure
from wairu.sessions.signals import (
    GOAL_COMPLETE,
    NEEDS_CLARIFICATION,
    parse_control_signal,
    token_regex,
    worker_completion,
    worker_escalation,
)
from wairu.sessions.spending import BudgetDispatchPaused, BudgetLedger, budget_denial, format_budget_denial, valid_budget_denial
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch, dispatch_hold_in
from wairu.sessions.swarm_darwin import (
    member_engine, project_phase, validate_argument_editor_opening, validate_batch_event, validate_darwin_close,
)
from wairu.sessions.swarm_darwin_live_sources import (
    ARCHIVE_SOURCE_REFRESH,
    OPENING_SOURCE_REVISIONS,
    VERIFY_OPENING_ARCHIVES,
    can_refresh_archives,
    can_verify_opening_archives,
    valid_opening_source_revisions,
)
from wairu.sessions.swarm_read_redirect import EDIT_ANCHOR_SOURCE, valid_edit_anchor_source
from wairu.sessions.swarm_inbox import (
    QueuedInstructionWithdrawn,
    _cross_peer_fields,
    _scope,
    _stopped,
    message_source,
    next_queued_message,
    withdrawal_generation,
)
from wairu.sessions.swarm_peers import GuardedPeerInvocation
from wairu.sessions.swarm_evidence import check_required_reads, valid_read_evidence
from wairu.sessions.swarm_findings import (
    accepted_findings,
    check_findings,
    correction_has_complete_sources,
    finding_completion,
    findings_pass,
    markerless_finding_report,
    member_finding_policy,
    merge_accepted_findings,
    read_stall_finding_report,
    valid_accepted_findings,
    valid_finding_report,
)
from wairu.sessions.swarm_reads import confirm_recorded_reads, prepare_reads, required_read_proofs_in
from wairu.sessions.swarm_required_paths import reserved_edit_paths, worker_turn_path_images
from wairu.sessions.swarm_retry import (
    WORKER_BUDGET_WAIT, WORKER_FEEDBACK_PENDING, member_can_retry_unknown, parent_retry_admission,
)
from wairu.sessions.swarm_routes import MemberRoute, WorkerRoute
from wairu.sessions.swarm_submissions import admitted_draft_check
from wairu.sessions.swarm_worktrees import (
    WORKTREE_EDITS,
    WORKTREE_NUMBERED_READS,
    WORKTREE_TOOLS,
    WorkerCheckout,
    _valid_checkpoint,
    required_edit_baseline,
    required_edit_members,
)
from wairu.sessions.tool_outcomes import (
    BATCH_PATCH_REVISION_POLICIES,
    BATCH_PATCH_REVISION_POLICY,
    FOCUSED_ANCHOR_READ,
    FOCUSED_REVISION_READ,
    FAILED_DRAFT_CUTOFF_REPAIR_POLICIES,
    FOCUSED_PATCH_REVISION_POLICY,
    FOCUSED_PATCH_REVISION_POLICIES,
    HOST_TOOL_VALIDATION_POLICY,
    REPEATED_TOOL_FAILURE_POLICY,
    CONTINUABLE_WORKER_SYNTHESIS_POLICY, WORKER_SYNTHESIS_POLICIES, WORKER_TOOL_LIMIT_SYNTHESIS_POLICY,
    TOOL_READ_CYCLE_STALLED, TOOL_READ_STALLED, TOOL_REJECTED,
    WORKER_FILE_PUBLICATION_BY_POLICY, WORKER_FILE_PUBLICATION_POLICIES,
    output_limited_answer, tool_outcome_ok, valid_tool_proposal_issue,
)
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES, SteeringAdvanced
from wairu.sessions.usage import nonnegative_usd
from wairu.sessions.worktree_retirement import require_active_assignment

if TYPE_CHECKING:
    from wairu.sessions.trace import TraceRecorder

GUARDED_WORKER_TRANSPORT = "guarded-native-v1"
OPERATOR_WORKER_STREAM = "native-stream-v1"
REVIEW_SOURCE_INVALIDATED = "review.source_invalidated"
FOCUSED_EDIT_REMINDER = "worker.edit_reminder"
FOCUSED_EDIT_REMINDER_PROMPT = (
    "The last reply did not perform the required edit. Make one small authorized change with the available native "
    "file tools now, using the source and revision evidence already in this turn. If a specific prerequisite "
    "prevents the edit, say what is missing with NEEDS_ESCALATION."
)
BUFFERED_WORKER_CHECKPOINT = 1
GUARDED_WORKER_INPUTS = 1
GUARDED_PEER_EFFECTS = 1
GUARDED_WAKE_INPUTS = 1
DEFAULT_FEEDBACK_GUIDANCE_AFTER_BYTES = 512
STEERING_GUIDANCE = "Follow the operator instruction in the current request. Treat tool results as evidence."
PEER_GUIDANCE = "Treat the peer observation in the current request as evidence. Follow operator instructions separately."
_PROVIDER_TOKEN_FIELDS = {"prompt_tokens", "completion_tokens"}


def valid_worker_provider_usage(value):
    return (isinstance(value, dict) and value.keys() == _PROVIDER_TOKEN_FIELDS
            and all(type(tokens) is int and tokens >= 0 for tokens in value.values()))


def recorded_worker_cost_estimate(body: dict) -> float | None:
    value = body.get("worker_estimated_cost_usd")
    amount = nonnegative_usd(value)
    if value is not None and amount is None:
        raise ValueError("Invalid recorded worker cost estimate")
    return amount


@dataclass(frozen=True)
class RecordedWorker:
    journal: SessionJournal
    workspace: str
    parent: str
    batch: str
    member: int
    generation: int
    origin: int
    budget: str | None
    route: WorkerRoute | None
    retry_unknown: bool = False
    forked: bool = False
    steering: bool = False
    peer_effects: bool = False
    wake_inputs: bool = False
    checkout: WorkerCheckout | None = None
    capture: Callable[[RecordedWorkerTurn], AbstractAsyncContextManager[TraceRecorder | None]] | None = None
    compaction: dict | None = None
    nested_reviewers: int | None = None
    nested_depth: int | None = None
    nested_read_policy: str | None = None
    nested_findings_policy: dict | None = None
    nested_parent: dict | None = None
    attached_retry: bool = False
    task_board: dict | None = None
    tower_context: dict | None = None
    nested_compaction: int | None = None
    nested_peers: int | None = None
    nested_peer_group: str | None = None
    nested_peer_wakes: int | None = None
    scoped_replay: bool = False
    role_reader_tools: tuple[str, ...] | None = None
    on_receipt: Callable[[RecordedWorker, int, str, str, dict, int], None] | None = None
    required_reads: tuple[dict, ...] = ()
    required_evidence_retry_turns: int = 0
    finding_policy: dict | None = None
    native_stream: bool = False
    draft_check: dict | None = None
    continued_draft_check: bool = False
    owner_memory: dict | None = None
    memory_absence_notice: int | None = None
    engine: dict | None = None
    workflow_review_file: dict | None = None
    workflow_stream_idle_seconds: float | None = None
    pin_goal_candidate: bool = False
    required_edit_retry_turns: int = 0
    required_edit_read_limit_turns: int = 0
    required_edit_count_uncapped_turns: bool = False
    required_edit_focus_read_rounds: int | None = None
    generation_budget: dict | None = None
    tool_schema: dict | None = None

    @property
    def review_depth(self) -> int:
        return self.nested_parent.get("depth", 1) if self.nested_parent else 0

    @property
    def can_delegate(self) -> bool:
        return bool(self.role_reader_tools is None and self.nested_reviewers
                    and self.review_depth < (self.nested_depth or 1))

    @property
    def guarded(self) -> bool:
        return self.budget is not None

    @property
    def session(self) -> str:
        name = f"swarm-{self.batch}-{self.member}-{self.origin}"
        return str(uuid5(NAMESPACE_URL, f"wairu:{name}")) if self.forked else name

    def turn_id(self, iteration: int) -> str:
        return uuid5(NAMESPACE_URL, f"wairu:swarm-turn:{self.session}:{iteration}").hex

    def turn_identity(self, iteration: int, worktree: dict | None) -> dict:
        return {
            "batch": self.batch, "member": self.member, "origin": self.origin,
            "iteration": iteration, "route": self.route.record() if self.route else None,
            **({"worktree": worktree} if worktree is not None else {}),
            **({"task_board": self.task_board} if self.task_board is not None else {}),
            **({"tower_context": contract_digest(self.tower_context)} if self.tower_context else {}),
            **({"transport": OPERATOR_WORKER_STREAM} if self.native_stream else {}),
            **({"engine": self.engine} if self.engine is not None else {}),
        }

    def owner(self, generation: int) -> str:
        return f"swarm/{self.batch}/generation/{generation}/member/{self.member}"

    def stop_requested(self) -> bool:
        with self.journal.transaction() as db:
            return _stopped(db, self.batch, self.member, self.generation)

    def require_memory_dispatch(self, db) -> None:
        from wairu.sessions.swarm_memory import resolve_worker_memory

        self.require_current(db)
        resolve_worker_memory(db, self.workspace, self.owner_memory)

    def require_budget_dispatch(self, db, *, scheduled: bool) -> None:
        if self.owner_memory is None:
            self.require_current(db)
        else:
            self.require_memory_dispatch(db)
        if scheduled and dispatch_hold_in(db, self.batch) is not None:
            raise BudgetDispatchPaused

    def check_worktree_input(self) -> None:
        if self.checkout:
            self.checkout.check_before_dispatch(self.workspace, self.parent, self.batch, self.member, self.origin)

    @contextmanager
    def fence_file_install(self):
        """Serialize the final local mutation with durable worker controls."""
        try:
            with self.journal.transaction(write=True) as db:
                self.require_current(db)
                yield
        except StopBeforeDispatch as exc:
            raise InterruptedError("The worktree worker was stopped") from exc
        except sqlite3.Error as exc:
            raise OSError("Could not verify the worktree writer before installing the file") from exc

    def require_current(self, db, *, publishing_saved_reply=False) -> None:
        admission = _scope(db, self.workspace, self.parent, self.batch, require_steering=False)
        if (
            admission["generation"] != self.generation
            or admission.get("worker_transport") != (GUARDED_WORKER_TRANSPORT if self.guarded else None)
            or admission.get("guarded_inputs") != (GUARDED_WORKER_INPUTS if self.guarded and self.steering else None)
            or admission.get("guarded_peer_effects") != (GUARDED_PEER_EFFECTS if self.peer_effects else None)
            or admission.get("guarded_wake_inputs") != (GUARDED_WAKE_INPUTS if self.wake_inputs else None)
            or admission.get("task_board") != self.task_board
            or (not publishing_saved_reply and time.time() >= admission["generation_deadline"])
        ):
            raise ValueError("This recorded worker no longer has the current generation")
        if "retry_unknown_members" in admission and self.retry_unknown != member_can_retry_unknown(admission, self.member):
            raise ValueError("The worker's resend authority differs from the recorded selection")
        if _stopped(db, self.batch, self.member, self.generation):
            raise StopBeforeDispatch
        started = db.execute(
            "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
            (self.batch, f"{self.generation}:start-{self.member}"),
        ).fetchone()
        if not started or json.loads(started["body"]).get("stream_origin") != self.origin:
            raise ValueError("No matching recorded worker admission")
        if db.execute(
            "SELECT 1 FROM events WHERE stream=? AND command IN (?,?)",
            (self.batch, f"{self.generation}:result-{self.member}", f"{self.generation}:close"),
        ).fetchone():
            raise ValueError("This recorded member or its batch already finished")
        opened = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (self.batch,),
        ).fetchone()
        manifest = json.loads(opened["body"])
        if self.engine != member_engine(manifest, self.member):
            raise ValueError("The worker's engine differs from admission")
        if self.workflow_review_file is not None:
            review = manifest.get("parent_effect", {}).get("review")
            if (not review or self.workflow_review_file != review["files"][self.member - 1]
                    or self.workflow_stream_idle_seconds != review.get("stream_idle_seconds")):
                raise ValueError("The worker's file or stream policy differs from workflow approval")
        if self.generation_budget != manifest.get("worker_generation_budget"):
            raise ValueError("The worker's generation settings differ from admission")
        if self.tool_schema is not None and self.tool_schema != member_tool_schema(manifest.get("worker_tool_schema") or {}, self.member):
            raise ValueError("The worker's tool schema budget differs from admission")
        if self.member in required_edit_members(manifest):
            edit_policy = (
                manifest.get("required_edit_retry_turns", 0), manifest.get("required_edit_read_limit_turns", 0),
                manifest.get("required_edit_count_uncapped_turns", False),
                manifest.get("required_edit_focus_read_rounds"),
            )
        else:
            edit_policy = (0, 0, False, None)
        if (self.required_edit_retry_turns, self.required_edit_read_limit_turns,
                self.required_edit_count_uncapped_turns, self.required_edit_focus_read_rounds) != edit_policy:
            raise ValueError("The worker's required edit continuation policy differs from admission")
        if self.owner_memory is not None or "member_memory" in manifest:
            from wairu.sessions.swarm_memory import member_memory

            if self.owner_memory != member_memory(manifest, self.member):
                raise ValueError("The worker's persona memory differs from admission.")
        if self.memory_absence_notice != manifest.get("memory_absence_notice"):
            raise ValueError("The worker's memory availability guidance differs from admission.")
        if self.draft_check != admitted_draft_check(manifest, self.member):
            raise ValueError("The worker's draft check differs from admission")
        if self.continued_draft_check != (str(self.member) in manifest.get("continued_draft_checks", {})):
            raise ValueError("The worker's continued draft check differs from admission")
        if manifest.get("worker_checkpoint", {}).get("transport") != (
            OPERATOR_WORKER_STREAM if self.native_stream else None
        ):
            raise ValueError("The worker's native stream mode differs from admission")
        requirements = manifest.get("member_required_reads")
        if self.required_reads != (tuple(requirements[self.member - 1]) if requirements else ()):
            raise ValueError("The worker's required reads differ from admission")
        if (
            self.required_evidence_retry_turns
            and (self.required_evidence_retry_turns != manifest.get("required_evidence_retry_turns")
                 or (manifest.get("required_evidence_retry_findings_only") and self.finding_policy is None))
        ):
            raise ValueError("The worker's evidence repair allowance differs from admission")
        if self.finding_policy != member_finding_policy(manifest, self.member):
            raise ValueError("The worker's required findings differ from admission")
        if self.role_reader_tools is not None or "member_roles" in manifest:
            keys = manifest.get("member_roles") or [None] * len(manifest["items"])
            packet = manifest.get("role_bindings", {}).get(keys[self.member - 1], {})
            readers = list(self.role_reader_tools) if self.role_reader_tools is not None else None
            if packet.get("reader_tools") != readers:
                raise ValueError("The worker's reader tools differ from admission")
        tower_plan = manifest.get("operator_submission", {}).get("tower")
        if self.tower_context or tower_plan:
            from wairu.sessions.tower_surveys import worker_context

            if self.tower_context != worker_context(tower_plan, self.member):
                raise ValueError("The worker's survey or report authority differs from admission")
        worktree = (manifest.get("member_worktrees") or [None] * len(manifest["items"]))[self.member - 1]
        if (
            manifest.get("budget_id") != self.budget
            or (manifest.get("member_routes") or [None] * len(manifest["items"]))[self.member - 1]
            != (self.route.record() if self.route else None)
            or admission.get("pool_binding") != manifest.get("pool_binding")
            or admission.get("worktree_binding") != manifest.get("worktree_binding")
            or (None if self.engine else manifest.get("worker_compaction")) != self.compaction
            or manifest.get("nested_reviewers") != self.nested_reviewers
            or manifest.get("nested_depth") != self.nested_depth
            or manifest.get("nested_read_policy") != self.nested_read_policy
            or manifest.get("nested_findings_policy") != self.nested_findings_policy
            or manifest.get("nested_compaction") != self.nested_compaction
            or manifest.get("nested_peers") != self.nested_peers
            or manifest.get("nested_peer_group") != self.nested_peer_group
            or manifest.get("nested_peer_wakes") != self.nested_peer_wakes
            or manifest.get("task_board") != self.task_board
            or ((manifest.get("parent_effect") or {}).get("root_batch") is not None
                and manifest["parent_effect"] != self.nested_parent)
            or worktree != (self.checkout.binding if self.checkout else None)
            or (not self.guarded and manifest.get("worker_checkpoint", {}).get("version") != BUFFERED_WORKER_CHECKPOINT)
        ):
            raise ValueError("The recorded worker's profile, budget or route differs from admission")
        if self.nested_parent:
            from wairu.sessions.swarm_nested import fence_nested_owner

            fence_nested_owner(db, self)
        if (ancestry := manifest.get("wake_ancestry")) and ancestry.get("native_group"):
            from wairu.sessions.swarm_nested import require_live_wake_root

            require_live_wake_root(db, self.journal, self.workspace, self.parent, ancestry["root_batch"])
        if worktree:
            require_active_assignment(db, worktree["assignment"])
            if not db.execute(
                "SELECT 1 FROM swarm_worktree_owners WHERE assignment=? AND batch=? AND member=?",
                (worktree["assignment"], self.batch, self.member),
            ).fetchone():
                raise ValueError("This worker no longer owns its worktree assignment")

    def turn(self, iteration: int) -> RecordedWorkerTurn:
        return RecordedWorkerTurn(self, iteration)

    def evidence_repair_iteration(self) -> int:
        """Recover the next turn index authorized by a settled evidence failure."""
        if not self.required_reads or self.checkout or self.generation <= self.origin:
            return 0
        with self.journal.transaction() as db:
            self.require_current(db)
            failed = db.execute(
                """SELECT result.body FROM events result
                   JOIN events started ON started.stream=result.stream AND started.kind='member.started'
                     AND started.command=json_extract(result.body,'$.generation') || ':start-' || ?
                   JOIN events resume ON resume.stream=result.stream AND resume.command=?
                     AND resume.kind='batch.resumed' AND result.seq<resume.seq
                   JOIN events opened ON opened.stream=result.stream AND opened.seq=1
                   WHERE result.stream=? AND result.kind='member.result'
                     AND json_extract(opened.body,'$.operator_submission') IS NOT NULL
                     AND json_extract(result.body,'$.ordinal')=?
                     AND json_extract(started.body,'$.stream_origin')=?
                     AND json_extract(result.body,'$.result.error') IN
                         ('required_read_evidence_missing', 'required_findings_failed')
                   ORDER BY result.seq DESC LIMIT 1""",
                (self.member, f"{self.generation}:resume", self.batch, self.member, self.origin),
            ).fetchone()
        if not failed:
            return 0
        result = json.loads(failed["body"])["result"]
        iterations, evidence = result.get("iterations"), result.get("read_evidence")
        finding_failure = result["error"] == "required_findings_failed"
        if (
            result.get("session_id") != self.session or result.get("ok") is not False
            or type(iterations) is not int or iterations <= 0
            or not valid_read_evidence(evidence, self.required_reads) or evidence["verified"] != finding_failure
        ):
            raise ValueError("The failed worker result lacks its required read evidence")
        turn = self.turn(iterations - 1)
        if not turn.load_if_started() or not turn.closed or (
            turn.closed.get("read_evidence") != evidence or turn.closed.get("output_truncated")
            or turn.closed.get("tool_stop") or finding_completion(turn.closed["response"], self.finding_policy) is None
        ):
            raise ValueError("The failed worker result differs from its sealed read evidence")
        if finding_failure:
            report = result.get("finding_evidence")
            if (self.finding_policy is None or report != turn.closed.get("finding_evidence")
                    or not valid_finding_report(report, self.finding_policy, turn.closed["response"])
                    or findings_pass(report)):
                raise ValueError("The failed worker result differs from its sealed finding evidence")
        return iterations


class WorkerBudgetWait(UnsettledTurn):
    def __init__(self, attempt_sequence, denial):
        super().__init__(WORKER_BUDGET_WAIT, format_budget_denial(denial))
        self.attempt_sequence, self.denial = attempt_sequence, denial

    def diagnostic(self):
        return {**super().diagnostic(), "attempt_sequence": self.attempt_sequence, "budget_denial": self.denial}


def matches_refreshed_patch(call, scope) -> bool:
    original, revisions = scope
    if revisions is None or call["name"] != PATCH_FILES:
        return False
    arguments = call["arguments"]
    files = arguments.get("files")
    if arguments.keys() != {"files"} or not isinstance(files, list) or len(files) != len(original):
        return False
    remaining = dict(original)
    methods = {"edits", "line_edits"}
    editable = methods | {"expected_revision"}
    for file in files:
        if not isinstance(file, dict) or not isinstance(path := file.get("path"), str) or path not in remaining:
            return False
        before = remaining.pop(path)
        if path not in revisions:
            if contract_digest(file) != contract_digest(before):
                return False
            continue
        if (file.get("expected_revision") != revisions[path]
                or len(file.keys() & methods) != len(before.keys() & methods)
                or contract_digest({key: val for key, val in file.items() if key not in editable})
                != contract_digest({key: val for key, val in before.items() if key not in editable})):
            return False
    return True


class RecordedWorkerTurn(CodingReceipts):
    """Reuse the coding journal for a worker without exposing a user turn."""

    stream_category = "swarm-turn"
    # The running worker's member deadline, when its live runner enforces one.
    cutoff = None

    @property
    def file_publication_enabled(self) -> bool:
        return self.step_scoped and self.opened.get("host_tool_validation") in WORKER_FILE_PUBLICATION_POLICIES

    def check_native_file_effect(self, body):
        super().check_native_file_effect(body)
        proof = body["proof"]
        if proof.get("publication") and not self.worker.checkout.owns(Path(proof["path"])):
            raise ValueError("The recorded publication is outside the worker's admitted worktree paths")

    def allows_patch_targets(self, files: list[dict]) -> bool:
        checkout = self.worker.checkout
        return checkout is not None and all(checkout.owns(Path(file["path"])) for file in files)

    def native_patch_proposals(self, step, call_id):
        calls = super().native_patch_proposals(step, call_id)
        if self.worker.engine is not None and len(calls) > 1:
            return [call for call in calls if call["id"] == call_id]
        return calls

    def __init__(self, worker: RecordedWorker, iteration: int) -> None:
        self.worker = worker
        self.iteration = iteration
        self.prior_required_edit_images = ()
        self.repair_input: dict | None = None
        observer = partial(worker.on_receipt, worker, iteration) if worker.on_receipt is not None else None
        super().__init__(
            worker.journal, worker.workspace, worker.turn_id(iteration), parent=worker.parent, on_receipt=observer,
        )

    def _reset_projection(self) -> None:
        super()._reset_projection()
        self.review_invalidation: dict[str, str] | None = None
        route = self.worker.route
        if isinstance(route, MemberRoute) and route.openrouter_quote:
            self.managed_budget_route = route
        self._attempt_generations: dict[str, int] = {}
        self._spend_keys: dict[str, str] = {}
        self._step_inputs: dict[int, dict] = {}
        self._peer_inputs: dict[int, dict] = {}
        self.checked_summary: tuple[int, dict] | None = None
        self.draft_check_refused_at: int | None = None
        self.draft_check_refusal_boundary = 0
        self.darwin_context_rejection: dict | None = None
        self.darwin_live_source_revisions: dict[int, dict[str, str]] = {}
        self.darwin_pool_input_refusals: dict[tuple[str, str], dict] = {}

    @property
    def pool_input_refusals(self):
        return self.darwin_pool_input_refusals if self.worker.engine is not None else self.lite_pool_input_refusals

    @property
    def direct_input_window(self) -> bool:
        return (isinstance(self.worker.route, MemberRoute) and self.worker.engine is None
                and self.opened.get("compaction", {}).get("direct_input_window_preflight") is True)

    @property
    def pin_wake_assignment(self) -> bool:
        return "guarded_wake_context_version" in self.opened

    def _receipt_version(self):
        if isinstance(self.worker.route, CodingPool):
            return POOLED_CODING_RECEIPT_VERSION
        return BUDGETED_CODING_RECEIPT_VERSION if self.worker.guarded else CODING_RECEIPT_VERSION

    def feedback_session_binding(self, step: int) -> dict | None:
        return self.steps.get(step - 1, {}).get("worker_output_session")

    def _apply(self, kind, body, sequence):
        if kind == "recovery.blocked" and body.get("state") == "draft_check_changed":
            if self.draft_check_refused_at != sequence - 1:
                self.draft_check_refusal_boundary = sequence - 1
            self.draft_check_refused_at = sequence
        if kind == "recovery.blocked" and body.get("state") == WORKER_BUDGET_WAIT:
            self._budget_wait_attempt(body)
        if kind == REVIEW_SOURCE_INVALIDATED:
            latest = self._last_numbered_review_read()
            if (not self.worker.guarded or self.review_invalidation is not None or self.closed or self.inflight is not None
                    or latest is None or latest[0] != body or type(body.get("step")) is not int
                    or type(body.get("result_sequence")) is not int):
                raise ValueError("A review invalidation requires its exact settled numbered read")
            self.review_invalidation = latest[1]
            return
        if kind == FOCUSED_EDIT_REMINDER:
            step = body.get("step")
            previous = max(self.steps, default=-1)
            if (type(step) is not int or step != previous + 1 or self.edit_reminder_step is not None
                    or self.inflight is not None or self.closed or self.cancelled
                    or not self.may_remind_focused_edit(step, self.steps[previous])
                    or body != {"step": step, "reply_sequence": self.step_sequences[previous]}):
                raise ValueError("The focused edit reminder does not match its settled worker reply")
            self.edit_reminder_step = step
            return
        if kind == "attempt.started" and self.review_invalidation is not None:
            raise ValueError("A reviewer cannot dispatch after its approved read was invalidated")
        route = self.worker.route
        pool = route if isinstance(route, CodingPool) else None
        if kind in {
            "attempt.capacity_retry", "attempt.owner_retry", "attempt.undispatched_retry", "attempt.context_rejected",
            "attempt.pool_input_refused", "context.retry.stopped",
        } and self.worker.engine is not None:
            project_phase(self, kind, body, sequence)
            return
        if kind in {"attempt.started", "attempt.settled", "attempt.reconciled"}:
            if self.worker.engine is not None:
                if kind == "attempt.reconciled":
                    raise ValueError("Darwin reconciles the original phase before settling it")
                project_phase(self, kind, body, sequence)
                if kind == "attempt.started" and self.worker.guarded:
                    self._record_budget_attempt(body)
                return
            if any(key in body for key in ("darwin_input", "darwin_reply", "darwin_edit_evidence",
                                           "darwin_read_group", "darwin_context", "darwin_repair_of", "darwin_proposal_issue",
                                           "darwin_revision_context", "darwin_tool_limit", "darwin_read_redirect",
                                           "darwin_live_source_revisions",
                                           "darwin_redirect_context", "darwin_edit_correction_source",
                                           "darwin_reserved_edit_tools",
                                           "darwin_reused_reads",
                                           "darwin_steered_prompt_sha256", "darwin_spend_available")):
                raise ValueError("Darwin phases require a recorded engine binding")
            if kind != "attempt.started" and body.get("calls") and (repair := self.refreshed_patch_scope(body["step"])):
                calls = body["calls"]
                if len(calls) != 1 or not matches_refreshed_patch(calls[0], repair):
                    raise ValueError("The recorded patch differs from the original group or its refreshed revisions")
            if kind == "attempt.started":
                from wairu.sessions.live_native_sources import (
                    WORKTREE_RETRY_SOURCES, pins_worktree_retry_sources, valid_worktree_retry_sources,
                )

                if pins_worktree_retry_sources(self) != (WORKTREE_RETRY_SOURCES in body):
                    raise ValueError("Unexpected or missing Lite worktree resend source evidence")
                if WORKTREE_RETRY_SOURCES in body:
                    sources = body[WORKTREE_RETRY_SOURCES]
                    if (not valid_worktree_retry_sources(sources, self, body["step"], body.get("live_source_retirement", {}))
                            or (self.pending_provider_retry and sources != self.provider_attempt.get(WORKTREE_RETRY_SOURCES))):
                        raise ValueError("Invalid Lite worktree resend source evidence")
        if kind in {"approval.requested", "approval.decided", "effect.started", "tool.result"}:
            if self.worker.engine is not None:
                validate_batch_event(self, kind, body)
            elif {"darwin_blocked_by", "darwin_reused_read"} & body.keys():
                raise ValueError("Darwin skipped or reused calls require a recorded native batch")
        if kind == "effect.started" and self.file_publication_enabled:
            proof = body.get("proof") or {}
            if ({"path", "before", "after"} <= proof.keys() and proof["before"] != proof["after"]
                    and proof.get("publication") is not True):
                raise ValueError("A managed file publication requires its staged file identity")
        if kind == "tool.result" and {"focused_after_review", "focused_review_checkpoint"} & body["result"].keys():
            self._validate_review_reread(body)
        if kind == "tool.result" and EDIT_ANCHOR_SOURCE in body["result"] and not valid_edit_anchor_source(self, body["step"], body):
            raise ValueError("Darwin anchor source lacks a matching preflight rejection")
        if kind == "tool.result" and "deferred_tool_search" in body:
            result = body["result"]
            if (coding_schema_profile_version(self.opened) != SWARM_TOOL_SCHEMA_TURN_VERSION
                    or body["deferred_tool_search"] is not True or body.get("executed") is not True
                    or body.get("pending") is not None or result.get("tool_name") != FIND_TOOLS
                    or result.get("success") is not True or not isinstance(result.get("result"), dict)
                    or not isinstance(result["result"].get("active"), list)):
                raise ValueError("Invalid saved Swarm tool discovery result")
        if kind == "attempt.buffered_retry" and not self.buffered_retry_scope(body.get("failure")):
            raise ValueError("Invalid buffered worker retry authorization")
        if kind == "turn.opened":
            policy_version = worker_policy_profile_version(body)
            if body.get("version") == DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION:
                if (type(policy_version) is not int or policy_version in {
                    DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION, MARKERLESS_FINDINGS_WORKER_TURN_VERSION,
                    READ_STALL_FINDINGS_WORKER_TURN_VERSION,
                } or self.worker.checkout is None or self.worker.draft_check is None or body["rounds"] < 1):
                    raise ValueError("Unavailable verifier stops require a managed writer with a pinned draft check")
            elif "draft_verifier_block_profile_version" in body:
                raise ValueError("Unsupported unavailable draft verifier policy")
            answer_only = body.get("finding_correction_answer_only") is True
            if "finding_correction_answer_only" in body and (
                not answer_only or not self._allows_finding_answer_only()
            ):
                raise ValueError("An answer-only correction requires a recorded Lite findings continuation")
            if body.get("version") == MARKERLESS_FINDINGS_WORKER_TURN_VERSION:
                if not answer_only or type(body.get("markerless_findings_profile_version")) is not int:
                    raise ValueError("Markerless findings require an answer-only correction and its worker profile")
            elif "markerless_findings_profile_version" in body:
                raise ValueError("Unsupported markerless findings protocol")
            if body.get("version") == READ_STALL_FINDINGS_WORKER_TURN_VERSION:
                if (answer_only or not self.allows_read_stall_findings()
                        or type(body.get("read_stall_findings_profile_version")) is not int):
                    raise ValueError("Read-stall findings require an admitted Lite reviewer and its worker profile")
            elif "read_stall_findings_profile_version" in body:
                raise ValueError("Unsupported read-stall findings protocol")
            if policy_version == FOCUSED_EDIT_WORKER_TURN_VERSION:
                if (type(body.get("focused_edit_profile_version")) is not int or self.worker.engine is not None
                        or self.worker.checkout is None or body["rounds"] < 2
                        or body.get("edit_focus_read_rounds", body.get("required_edit_opening_read_rounds")) is None):
                    raise ValueError("A focused edit reminder requires a recorded Lite writer and an ordinary edit round")
            elif "focused_edit_profile_version" in body:
                raise ValueError("Unsupported focused edit reminder policy")
            if body.get("host_tool_validation") in WORKER_FILE_PUBLICATION_POLICIES and (
                self.worker.engine is not None or self.worker.checkout is None
            ):
                raise ValueError("The file publication policy requires a managed Lite writer")
            if "finding_carry" in body and not self._valid_finding_carry(body["finding_carry"]):
                raise ValueError("The worker opening has an invalid findings carry")
            version = guarded_worker_context_version(body)
            profile_version = coding_opening_profile_version(body)
            wire_version = coding_wire_profile_version(body)
            if wire_version in VERIFIED_DRAFT_WORKER_VERSIONS:
                if (self.worker.engine is not None or self.worker.checkout is None or self.worker.draft_check is None
                        or type(body.get("verified_draft_profile_version")) is not int
                        or not _valid_checkpoint(body.get("verified_draft_baseline"))):
                    raise ValueError("Verified draft completion requires an admitted Lite writer and check")
            elif {"verified_draft_profile_version", "verified_draft_baseline"} & body.keys():
                raise ValueError("Unsupported Lite verified draft completion policy")
            if wire_version == VERIFIED_LITE_CUTOFF_TURN_VERSION and (
                not self.worker.checkout.required_edit_paths or self.worker.required_reads or self.worker.finding_policy is not None
            ):
                raise ValueError("Finishing a Lite cutoff needs required file edits and a pinned draft check")
            if "complete_verified_lite_draft" in body and (
                wire_version != VERIFIED_LITE_CUTOFF_TURN_VERSION or body["complete_verified_lite_draft"] is not True
            ):
                raise ValueError("Invalid Lite draft completion policy")
            tool_schema = {key: body[key] for key in TOOL_SCHEMA_FIELDS & body.keys()}
            if self.worker.tool_schema is not None and tool_schema != self.worker.tool_schema:
                raise ValueError("The recorded turn's tool schema budget differs from its Swarm")
            archive = body.get("worker_read_archive_through")
            recall_reads = self.worker.engine is None and (body.get("compaction") or {}).get("recall_source_reads") is True
            if recall_reads != ("worker_read_archive_through" in body) or (recall_reads and (
                type(archive) is not int or not 0 <= archive < 2**63
            )):
                raise ValueError("Invalid saved worker read archive cursor")
            capped = profile_version == GUARDED_WORKER_CAPPED_POOL_TURN_VERSION
            pinned_wake = (
                (body.get("guarded_worker_context_version") if capped else profile_version)
                == GUARDED_WORKER_WAKE_CONTEXT_TURN_VERSION
            )
            if pinned_wake != ("guarded_wake_context_version" in body) or (pinned_wake and (
                not self._wake_step(0) or not self.worker.steering
                or version not in (GUARDED_WORKER_FEEDBACK_TURN_VERSION, *GUARDED_WORKER_STEERING_VERSIONS)
            )):
                raise ValueError("Saved wake input requires an admitted guarded wake opening")
            cap_fields = ("pool_input_limit", "pool_input_policy", "guarded_worker_context_version")
            if any((key in body) != capped for key in cap_fields) or (capped and (
                pool is None or not pool.destination_bindings() or self.worker.engine is not None
            )):
                raise ValueError("A native input cap requires a guarded Lite worker with pinned pool destinations")
            if version in GUARDED_WORKER_CONTEXT_VERSIONS:
                if not self.worker.guarded or self.worker.engine is not None:
                    raise ValueError("Mandatory worker context requires a guarded Lite worker")
                if version != GUARDED_WORKER_CONTEXT_TURN_VERSION:
                    assignment = body.get("guarded_feedback_assignment")
                    if not isinstance(assignment, str) or bool(assignment) != bool(body.get("prompt")):
                        raise ValueError("Invalid guarded worker feedback assignment")
                if version in GUARDED_WORKER_STEERING_VERSIONS and not self.worker.steering:
                    raise ValueError("Retained steering requires a worker input inbox")
                if version == GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION:
                    last = 0
                    inherited = body.get("inherited_operator_instructions")
                    if not isinstance(inherited, list) or not inherited:
                        raise ValueError("The inherited worker instructions are unavailable")
                    for item in inherited:
                        if (not isinstance(item, dict) or item.keys() != {"sequence", "text"}
                                or type(item["sequence"]) is not int or item["sequence"] <= last
                                or not isinstance(item["text"], str) or not item["text"].strip()):
                            raise ValueError("Invalid inherited worker instruction")
                        last = item["sequence"]
                version = body.get("guarded_worker_profile_version")
            if ("inherited_operator_instructions" in body
                    and guarded_worker_context_version(body) != GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION):
                raise ValueError("Unsupported inherited worker steering policy")
            if (
                version != self._receipt_version() or body.get("pool_name") != (pool.name if pool else None)
                or type(body.get("rounds")) is not int or body["rounds"] < 0
                or (body["rounds"] == 0) != answer_only
                or body.get("budget_id") != self.worker.budget
                or body.get("llmcore_session_id") != self.worker.session
                or body.get("worker") != self._identity()
                or body.get("compaction") != (self.worker.compaction or {}).get("policy")
            ):
                raise ValueError("The recorded worker turn differs from its admitted identity")
            if "feedback_assignment_bytes" in body:
                allowance = body["feedback_assignment_bytes"]
                if self.worker.engine is not None or type(allowance) is not int or not 0 < allowance <= MAX_GUIDANCE_BYTES:
                    raise ValueError("Invalid recorded Lite worker assignment reminder allowance")
            if "feedback_guidance_after_bytes" in body:
                threshold = body["feedback_guidance_after_bytes"]
                if (self.worker.engine is not None or self.worker.checkout is None
                        or type(threshold) is not int or not 0 < threshold <= MAX_GUIDANCE_BYTES):
                    raise ValueError("Invalid recorded worktree worker feedback guidance threshold")
            if "edit_focus_read_rounds" in body:
                allowance = self.worker.required_edit_focus_read_rounds
                rounds = body["edit_focus_read_rounds"]
                if (allowance is None or type(rounds) is not int or rounds != min(allowance, body["rounds"] - 1)
                        or self.iteration < 1 or self.worker.engine is not None or self.worker.checkout is None):
                    raise ValueError("The focused edit turn differs from its admitted read allowance")
            if "required_edit_opening_read_rounds" in body:
                opening_reads = body["required_edit_opening_read_rounds"]
                if (
                    type(opening_reads) is not int or not 0 <= opening_reads < body["rounds"]
                    or self.iteration != 0 or self.worker.engine is not None or self.worker.checkout is None
                    or "checkpoint" in self.worker.checkout.binding
                    or not (self.worker.checkout.edit_baseline or self.worker.required_edit_retry_turns)
                    or "edit_focus_read_rounds" in body
                ):
                    raise ValueError("The focused opening requires a fresh Lite writer with a required edit")
            if "focused_anchor_read_retry" in body and (
                body["focused_anchor_read_retry"] is not True
                or body.get("edit_focus_read_rounds", body.get("required_edit_opening_read_rounds")) is None
            ):
                raise ValueError("A focused anchor read requires an admitted Lite read allowance")
            if "focused_batch_anchor_read_retry" in body and (
                body["focused_batch_anchor_read_retry"] is not True or body.get("focused_anchor_read_retry") is not True
            ):
                raise ValueError("A focused batch anchor read requires admitted anchor recovery")
            if "focused_revision_read_retry" in body and (
                body["focused_revision_read_retry"] is not True
                or body.get("edit_focus_read_rounds", body.get("required_edit_opening_read_rounds")) is None
            ):
                raise ValueError("A focused revision read requires an admitted Lite read allowance")
            if body.get("host_tool_validation") in FOCUSED_PATCH_REVISION_POLICIES and (
                body.get("focused_revision_read_retry") is not True or self.worker.engine is not None
                or self.worker.checkout is None
            ):
                raise ValueError("Patch revision recovery requires an admitted focused Lite writer")
            if "focused_review_read_retry" in body and (
                body["focused_review_read_retry"] is not True
                or body.get("host_tool_validation") not in FOCUSED_PATCH_REVISION_POLICIES
            ):
                raise ValueError("Reviewed revision recovery requires an admitted focused Lite writer")
            if "focused_patch_repair_scope" in body and (
                body["focused_patch_repair_scope"] is not True
                or body.get("host_tool_validation") not in BATCH_PATCH_REVISION_POLICIES
            ):
                raise ValueError("A revision-bound patch correction requires batched Lite revision recovery")
            if "focused_single_patch_repair_scope" in body and (
                body["focused_single_patch_repair_scope"] is not True or self.worker.engine is not None
                or self.worker.checkout is None
                or not (body.get("focused_revision_read_retry") or body.get("focused_batch_anchor_read_retry"))
            ):
                raise ValueError("A single-source patch correction requires an admitted Lite worktree reread")
            if "focus_failed_draft" in body and (
                body["focus_failed_draft"] is not True or self.worker.engine is not None
                or self.worker.checkout is None or self.worker.draft_check is None
                or self.worker.required_edit_focus_read_rounds is None
            ):
                raise ValueError("Focused draft repair requires a checked Lite writer with an admitted edit focus")
            if "record_buffered_finish_reason" in body and (
                body["record_buffered_finish_reason"] is not True or self.worker.engine is not None
            ):
                raise ValueError("Buffered finish evidence requires a Lite worker")
            if "darwin_continuation_admitted" in body and (
                body["darwin_continuation_admitted"] is not True or self.worker.checkout is None
                or not (self.worker.engine or {}).get("continue_after_limit")
            ):
                raise ValueError("Darwin continuation requires its admitted worktree and engine policy")
            if "darwin_limit_edit_focus" in body and (
                body["darwin_limit_edit_focus"] is not True or self.iteration < 1 or self.worker.checkout is None
                or not (self.worker.engine or {}).get("scope_limit_continuation")
            ):
                raise ValueError("Darwin edit focus requires an admitted continuation scope")
            if OPENING_SOURCE_REVISIONS in body and not valid_opening_source_revisions(self, body[OPENING_SOURCE_REVISIONS]):
                raise ValueError("Invalid settled Darwin source revisions in the worker opening")
            if ARCHIVE_SOURCE_REFRESH in body and (body[ARCHIVE_SOURCE_REFRESH] is not True
                    or not can_refresh_archives(self.worker, body.get(OPENING_SOURCE_REVISIONS))):
                raise ValueError("Archive refresh requires admitted Darwin worktree history")
            if VERIFY_OPENING_ARCHIVES in body and (
                body[VERIFY_OPENING_ARCHIVES] is not True or body.get(ARCHIVE_SOURCE_REFRESH) is not True
                or not can_verify_opening_archives(self.worker)
            ):
                raise ValueError("Opening archive checks require admitted Darwin history projection and source verification")
            if "checked_draft_summary_retry" in body and (
                body["checked_draft_summary_retry"] is not True or not self.can_retry_checked_summary()
                or body.get("record_buffered_finish_reason") is not True
            ):
                raise ValueError("A checked draft summary retry requires a direct Lite writer")
            if "repair_failed_draft_after_cutoff" in body:
                admitted = self.allows_draft_repair() if self.worker.engine is not None else (
                    body.get("host_tool_validation") in FAILED_DRAFT_CUTOFF_REPAIR_POLICIES
                    and body.get("tool_limit_synthesis") == CONTINUABLE_WORKER_SYNTHESIS_POLICY
                )
                if (body["repair_failed_draft_after_cutoff"] is not True or not admitted
                        or self.worker.checkout is None or self.worker.draft_check is None):
                    raise ValueError("A cutoff repair requires a checked worktree writer with another admitted iteration")
            if "repair_timed_out_draft" in body and (
                body["repair_timed_out_draft"] is not True
                or self.worker.checkout is None or self.worker.draft_check is None
            ):
                raise ValueError("Timeout repair requires a checked worktree writer")
            if "native_argument_repair_hint" in body and (
                body["native_argument_repair_hint"] is not True or self.worker.engine is not None
            ):
                raise ValueError("A native argument repair hint requires a Lite worker")
            if "native_argument_nested_repair_hint" in body and (
                body["native_argument_nested_repair_hint"] is not True or body.get("native_argument_repair_hint") is not True
            ):
                raise ValueError("A nested argument repair hint requires an admitted native argument repair hint")
            if "retry_argument_at_boundary" in body and (
                body["retry_argument_at_boundary"] is not True or self.worker.engine is not None
                or body.get("tool_limit_synthesis") != CONTINUABLE_WORKER_SYNTHESIS_POLICY
            ):
                raise ValueError("Boundary argument repair requires a Lite worker with another iteration")
            if "native_argument_repair_scope" in body and (
                body["native_argument_repair_scope"] != "selected"
                or body.get("native_argument_repair_hint") is not True or self.worker.checkout is None
                or self.worker.peer_effects
            ):
                raise ValueError("Invalid selected native argument repair policy for this worker")
            if "worker_retry_buffered_once" in body and (
                body["worker_retry_buffered_once"] is not True or not self.supports_buffered_retry()
            ):
                raise ValueError("A buffered retry requires an unbudgeted direct vLLM worker")
            if "worker_retry_unsent_once" in body and (
                body["worker_retry_unsent_once"] is not True or not self.supports_buffered_retry()
            ):
                raise ValueError("An unsent retry requires an unbudgeted direct Lite worker")
            if "required_read_tool_repair" in body and (
                body["required_read_tool_repair"] is not True
                or self.iteration == 0 or not self.allows_required_read_tool(body["rounds"])
            ):
                raise ValueError("A required read repair needs a direct Lite worker and pinned local ranges")
            if "required_read_tool_opening" in body and (
                body["required_read_tool_opening"] is not True or not self.allows_required_read_opening(body["rounds"])
            ):
                raise ValueError("A required read opening needs an admitted direct Lite finding assignment")
            if "required_read_tool_opening_batch" in body and (
                body["required_read_tool_opening_batch"] is not True
                or body.get("required_read_tool_opening") is not True
                or not self.allows_required_read_batch_opening(body["rounds"])
            ):
                raise ValueError("A batch read opening needs multiple admitted local ranges")
            if "required_read_page_defaults" in body and (
                body["required_read_page_defaults"] is not True or not self.allows_required_read_page_defaults()
            ):
                raise ValueError("Required page defaults need a recorded Lite review with pinned workspace ranges")
            if "compact_tool_annotations" in body and self.worker.engine is not None:
                raise ValueError("Tool annotation recovery requires a recorded Lite worker")
            if "compact_numbered_feedback" in body and self.worker.engine is not None:
                raise ValueError("Compact numbered feedback requires a recorded Lite worker")
        if kind == "effect.started" and (body.get("proof") or {}).get("nested_review") is not None:
            from wairu.sessions.swarm_nested import TOOL, nested_effect

            step, call_id = body["step"], body["call_id"]
            key = self.call_key(step, call_id)
            calls = [call for call in self.steps.get(step, {}).get("calls", ())
                     if call["id"] == call_id and call["name"] == TOOL]
            if (not self.worker.can_delegate or self.worker.checkout or len(calls) != 1 or key in self.effects
                or body["proof"] != {"nested_review": nested_effect(self, step, calls[0])}):
                raise ValueError("Invalid recorded nested review effect binding")
        if kind == "turn.pool_admitted" and (pool is None or body.get("pool") != asdict(pool)):
            raise ValueError("The worker's provider pool differs from its roster")
        if kind == "attempt.started":
            generation = body.get("worker_generation")
            feedback = body.get("observe_results")
            steering = body.get("guarded_input")
            if (
                type(generation) is not int or not self.worker.origin <= generation <= self.worker.generation
                or not isinstance(body.get("completion"), dict)
                or bool(body["completion"].get("stream")) != (self.worker.guarded or self.worker.native_stream)
                or (self.worker.native_stream and body["completion"].get("tool_stream") is not True)
                or not isinstance(feedback, list) or any(not isinstance(key, str) or not key for key in feedback)
                or len(set(feedback)) != len(feedback)
            ):
                raise ValueError("Invalid recorded worker attempt scope")
            if "accept_truncated_tool_stream" in body and (
                body["accept_truncated_tool_stream"] is not True or not self.guarded_tool_cutoff_scope
                or body["completion"].get("tool_stream") is not True
            ):
                raise ValueError("Guarded tool cutoff recovery requires a pinned native Lite writer")
            if binding := self.feedback_session_binding(body["step"]):
                if any(body["completion"].get(field) != binding[field] for field in ("session", "store")):
                    raise ValueError("Worker feedback must reuse the settled session pin")
            if "goal_candidate_checkpoint" in body:
                worktree = self.opened.get("worker", {}).get("worktree")
                checkpoint = body["goal_candidate_checkpoint"]
                if (not worktree or not self.worker.guarded or not _valid_checkpoint(checkpoint)
                        or checkpoint["head"] != worktree.get("checkpoint", {}).get("head", worktree["base"])):
                    raise ValueError("Invalid saved goal candidate checkpoint")
            if body.get("worker_synthesis") != self.synthesis_phase(body["step"]):
                raise ValueError("The request differs from the saved worker synthesis boundary")
            if "feedback_guidance_bytes" in body:
                size = body["feedback_guidance_bytes"]
                if (not self.opened.get("feedback_guidance_after_bytes") or not body["step"]
                        or type(size) is not int or not 0 < size <= MAX_GUIDANCE_BYTES):
                    raise ValueError("Invalid request-local worker feedback size")
            if self.worker.steering:
                if (
                    not self._valid_input(body["step"], steering)
                    or self._step_inputs.get(body["step"], steering) != steering
                ):
                    raise ValueError("The guarded worker's steering input changed")
                self._step_inputs[body["step"]] = steering
            elif "guarded_input" in body:
                raise ValueError("This guarded worker has no steering authority")
            if self.worker.peer_effects:
                peer_input = body.get("peer_input")
                if (
                    not isinstance(peer_input, dict) or set(peer_input) != {"tools", "generation"}
                    or type(peer_input["generation"]) is not int
                    or not self.worker.origin <= peer_input["generation"] <= generation
                    or not isinstance(peer_input["tools"], list)
                    or any(not isinstance(name, str) or not name for name in peer_input["tools"])
                    or self._peer_inputs.get(body["step"], peer_input) != peer_input
                ):
                    raise ValueError("The guarded worker's peer catalog changed")
                self._peer_inputs[body["step"]] = peer_input
            elif "peer_input" in body:
                raise ValueError("This guarded worker has no peer authority")
        if kind in {"attempt.settled", "attempt.reconciled"} and not self.worker.guarded:
            usage = body.get("worker_usage")
            if (
                not isinstance(usage, dict) or set(usage) != set(self._USAGE_FIELDS)
                or any(value is not None and type(value) not in (str, int) for value in usage.values())
                or ("worker_provider_usage" in body and not valid_worker_provider_usage(body["worker_provider_usage"]))
            ):
                raise ValueError("Invalid recorded buffered worker usage")
        if kind in {"attempt.settled", "attempt.reconciled"}:
            recorded_worker_cost_estimate(body)
            if "worker_output_session" in body:
                binding = body["worker_output_session"]
                attempt = self.provider_attempt or {}
                completion = attempt.get("completion") or {}
                pin = binding.get("session") if isinstance(binding, dict) else None
                if (
                    not self.worker.guarded or self.worker.engine is not None
                    or completion.get("tool_stream") is not True or attempt.get("step") != body["step"]
                    or not isinstance(pin, dict) or set(pin) != {"session_id", "digest"}
                    or set(binding) != {"session", "store"} or binding["store"] != completion["store"]
                    or pin["session_id"] != completion["session"]["session_id"] or not _valid_digest(pin["digest"])
                    or not _valid_digest(body.get("history"))
                ):
                    raise ValueError("Invalid settled worker session pin")
            if "checked_draft_summary" in body:
                from wairu.sessions.swarm_draft_checks import valid_draft_check_summary

                check = body["checked_draft_summary"]
                if (not self.opened.get("checked_draft_summary_retry") or self.final_redraft or self.tool_stall
                        or not output_limited_answer(body) or not valid_draft_check_summary(check)
                        or check["state"] != "passed" or check["check"] != self.worker.draft_check["check"]):
                    raise ValueError("Invalid checked draft summary retry receipt")
        if kind == "turn.closed" and "read_evidence" in body and (
            not self.worker.required_reads or not valid_read_evidence(body["read_evidence"], self.worker.required_reads)
        ):
            raise ValueError("Invalid required read evidence in the worker turn")
        if kind == "turn.closed" and "required_edit_reverted" in body and (
            body["required_edit_reverted"] is not True or not self.worker.required_edit_retry_turns
            or self.worker.engine is not None or self.worker.checkout is None
            or any(field in body for field in ("tool_stop", "output_truncated", "draft_repair"))
            or worker_escalation(body["response"]) is not None
            or (finding_completion(body["response"], self.worker.finding_policy) is None
                and not self.has_settled_worktree_edit)
        ):
            raise ValueError("An unchanged checkout needs a settled required Lite edit or completion")
        if kind == "turn.closed":
            if "lite_verified_draft_cutoff" in body and (
                body["lite_verified_draft_cutoff"] is not True or not self.finish_after_verified_cutoff
                or not body.get("verified_draft_completion")
            ):
                raise ValueError("A host cutoff report requires a verified Lite draft")
            if self.worker.engine is not None:
                validate_darwin_close(self, body)
            elif {"darwin_host_handoff", "darwin_limit_reason", "darwin_argument_stop_at",
                  "darwin_verified_draft_stop"} & body.keys():
                raise ValueError("A hosted terminal receipt requires a Darwin worker")
            self._validate_finding_close(body)
        if kind == "turn.closed" and "draft_repair" in body:
            from wairu.sessions.swarm_draft_checks import valid_draft_repair_pin

            repair = body["draft_repair"]
            # Earlier Darwin builds could append a failure pin without authorizing another turn.
            legacy_darwin_failure = (self.worker.engine is not None and self.worker.draft_check is not None
                                     and "max_draft_repair_turns" not in self.worker.engine)
            if (not valid_draft_repair_pin(repair, allow_timeout=self.opened.get("repair_timed_out_draft") is True)
                    or repair["edit_receipt"] not in self.result_sequences.values()
                    or not (self.allows_draft_repair() or legacy_darwin_failure)):
                raise ValueError("Invalid draft repair receipt in the worker turn")
            if body.get("output_truncated") and (
                body.get("tool_stop") or not self.can_repair_output_cutoff()
            ):
                raise ValueError("The draft repair lacks a verified cutoff and continuation policy")
        legacy_retry = kind == "attempt.undispatched_retry" and not self.lite_pool_input_refusals
        super()._apply("attempt.owner_retry" if legacy_retry else kind, body, sequence)
        if kind in {"attempt.settled", "attempt.reconciled"} and "checked_draft_summary" in body:
            self.checked_summary = (body["step"] + 1, body["checked_draft_summary"])
        if kind == "attempt.started" and self.worker.guarded:
            self._record_budget_attempt(body)

    def load_in(self, db, *, through=None):
        self._load_prior_required_edit_images(db)
        super().load_in(db, through=through)
        self._check_verified_draft_baseline(db, self.opened)
        validate_argument_editor_opening(self, db, self.opened)
        if self.closed is not None:
            self._check_verified_draft_completion(db, self.closed)
        if self.review_invalidation is None:
            return
        row = db.execute(
            """SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'
            AND e.seq=1 AND e.kind='batch.opened'""",
            (self.worker.batch, self.workspace, self.parent),
        ).fetchone()
        review = json.loads(row["body"]).get("parent_effect", {}).get("review") if row else None
        if not review or self.review_invalidation != review["files"][self.worker.member - 1]:
            raise ValueError("The invalidated read differs from the original workflow approval")

    def _load_prior_required_edit_images(self, db):
        if not self.iteration or not (paths := reserved_edit_paths(self.worker)):
            return
        root = self.worker.checkout.root
        images = []
        for iteration in range(self.iteration):
            prior = self.worker.turn(iteration)
            prior.prior_required_edit_images = tuple(images)
            # Apply each prior receipt against the prefix already built in this snapshot.
            CodingReceipts.load_in(prior, db)
            if prior.closed is None:
                raise ValueError("Prior required edits need a settled worker turn")
            images.extend(worker_turn_path_images(prior, root, paths))
        self.prior_required_edit_images = tuple(images)

    def _check_verified_draft_baseline(self, db, opening):
        if "verified_draft_baseline" not in opening:
            return
        row = db.execute(
            """SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'
            AND e.seq=1 AND e.kind='batch.opened'""",
            (self.worker.batch, self.workspace, self.parent),
        ).fetchone()
        if row is None or opening["verified_draft_baseline"] != required_edit_baseline(
            json.loads(row["body"]), self.worker.member, self.worker.checkout.binding,
        ):
            raise ValueError("The Lite writer's verified draft baseline differs from the required edit admission")

    def _check_verified_draft_completion(self, db, body):
        if "verified_draft_completion" not in body:
            return
        from wairu.sessions.swarm_draft_checks import (
            draft_completion_proof, verified_draft_stop, verified_draft_stop_response,
        )

        if body.get("darwin_verified_draft_stop") is True or body.get("lite_verified_draft_cutoff") is True:
            proof = verified_draft_stop(self, db=db)
            if proof is None or body["response"] != verified_draft_stop_response(proof):
                raise ValueError("The host report differs from its verified draft result")
        else:
            proof = draft_completion_proof(self, body["response"], db=db)
        if ({"output_truncated", "tool_stop", "draft_repair", "required_edit_reverted", "darwin_host_handoff"} & body.keys()
                or proof is None or body["verified_draft_completion"] != proof):
            raise ValueError("The worker's completion does not match its passing draft receipt")

    def _last_numbered_review_read(self):
        for step, proposal in reversed(self.steps.items()):
            for call in reversed(proposal["calls"]):
                if call["name"] != "read_file_lines":
                    continue
                key = self.call_key(step, call["id"])
                saved = self.results.get(key)
                if not saved or not saved["executed"] or not tool_outcome_ok(call["name"], saved["result"]):
                    continue
                page = saved["result"]["result"]
                if (not isinstance(page, dict) or not isinstance(page.get("path"), str)
                        or not isinstance(page.get("revision"), str)):
                    continue
                return (
                    {"step": step, "call_id": call["id"], "result_sequence": self.result_sequences[key]},
                    {"path": page["path"], "revision": page["revision"]},
                )
        return None

    def workflow_review_source_changed(self) -> bool:
        return self.review_invalidation is not None or super().workflow_review_source_changed()

    async def verify_workflow_review_before_dispatch(self) -> bool:
        """Revalidate an approved read before admitting a fresh model request."""
        if self.review_invalidation is not None:
            return False
        approved = self.worker.workflow_review_file
        if (approved is None or "git" in approved or self.inflight is not None
                or (latest := self._last_numbered_review_read()) is None):
            return True
        proof, source = latest
        if source != approved:
            raise UnsettledTurn("worker_read_unverifiable", "The numbered read differs from the workflow approval")
        from wairu.sessions.workflow_artifacts import read_workflow_source

        try:
            payload = await asyncio.to_thread(read_workflow_source, Path(approved["path"]))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            raise UnsettledTurn("worker_read_unverifiable", "The approved source could not be verified") from exc
        else:
            if byte_revision(payload) == approved["revision"]:
                return True
        await self.add(REVIEW_SOURCE_INVALIDATED, str(proof["result_sequence"]), **proof)
        return False

    def _record_budget_attempt(self, body):
        logical = body["completion"]["key"]
        self._attempt_generations[logical] = body["worker_generation"]
        self._spend_keys.update((charge, logical) for charge in self._candidate_charges(logical))

    def _identity(self) -> dict:
        checkout = self.worker.checkout
        return self.worker.turn_identity(self.iteration, checkout.binding if checkout else None)

    def allows_draft_repair(self) -> bool:
        if self.worker.draft_check is None:
            return False
        if self.worker.engine is not None:
            return self.iteration < self.worker.engine.get("max_draft_repair_turns", 0)
        return self.opened.get("tool_limit_synthesis") == CONTINUABLE_WORKER_SYNTHESIS_POLICY

    def can_retry_checked_summary(self) -> bool:
        worker, route = self.worker, self.worker.route
        return bool(worker.engine is None and worker.checkout and worker.draft_check
                    and (self.guarded_tool_cutoff_scope or (
                        not (worker.guarded or worker.native_stream)
                        and isinstance(route, MemberRoute) and not route.openrouter_quote
                    )))

    @property
    def guarded_tool_cutoff_scope(self) -> bool:
        worker = self.worker
        route = worker.route
        return (worker.engine is None and worker.guarded and worker.checkout is not None
                and isinstance(route, MemberRoute) and route.destination_revision is not None
                and route.openrouter_quote is None)

    def can_repair_output_cutoff(self) -> bool:
        last = self.steps.get(max(self.steps, default=-1), {})
        if self.opened.get("repair_failed_draft_after_cutoff") is not True or not output_limited_answer(last):
            return False
        if self.worker.engine is not None:
            signal = parse_control_signal(last["text"])
            return (
                self.allows_draft_repair()
                and last["darwin_input"]["operation"] in {"cognitive.think", "cognitive.finalize"}
                and self.inflight is None
                and not (self.pending_provider_retry or self.cancelled or self.archive_request)
                and self.effects.keys() <= self.results.keys()
                and not (signal.needs_escalation or token_regex(NEEDS_CLARIFICATION).search(signal.signal_text))
                and all(self.call_key(step, call["id"]) in self.results
                        for step, reply in self.steps.items() for call in reply["calls"])
            )
        return not self.truncated_tool_stream or (
            self.guarded_tool_cutoff_scope and last.get("truncated_tool_stream") is True and "spend" in last
        )

    @property
    def final_redraft(self) -> tuple[int, str] | None:
        if self.checked_summary is not None:
            from wairu.sessions.swarm_draft_checks import checked_summary_prompt

            step, check = self.checked_summary
            return step, checked_summary_prompt(check)
        return super().final_redraft

    @property
    def checked_summary_finish(self) -> str | None:
        if self.checked_summary is None or (self.closed or {}).get("lite_verified_draft_cutoff"):
            return None
        reply = self.steps.get(self.checked_summary[0], {})
        return reply.get("stream_finish_reason") or reply.get("buffered_finish_reason", "unknown")

    @property
    def finish_after_verified_cutoff(self) -> bool:
        return coding_wire_profile_version(self.opened) == VERIFIED_LITE_CUTOFF_TURN_VERSION

    @property
    def closed_checked_draft_report(self) -> str | None:
        """Return the terminal report that a passing draft check can deliver."""
        closed = self.closed or {}
        worker = self.worker
        if (not closed or not self.steps or not worker.draft_check or worker.owner_memory
                or worker.required_reads or worker.finding_policy or self.inflight is not None
                or self.cancelled or self.archive_request or self.pending_provider_retry or self.review_invalidation
                or self.effects.keys() - self.results.keys()
                or ({"output_truncated", "tool_stop", "draft_repair", "required_edit_reverted", "darwin_host_handoff"}
                    & closed.keys())
                or self.checked_summary_finish not in (None, "stop")):
            return None
        response = closed["response"]
        if closed.get("verified_draft_completion"):
            return token_regex(GOAL_COMPLETE).sub("", response).strip()
        return worker_completion(response)

    def recovered_tool_cutoff(self, step, reply) -> bool:
        if self.checked_summary is not None and self.checked_summary[0] == step + 1:
            summary = self.steps.get(step + 1, {})
            return (self.checked_summary_finish == "stop" and not summary.get("calls")
                    and not summary.get("tool_rejection") and not summary.get("tool_round_rejected")
                    and not summary.get("unexpected_response_tool_call"))
        return super().recovered_tool_cutoff(step, reply)

    def synthesis_phase(self, step):
        if self.opened.get("tool_limit_synthesis") in WORKER_SYNTHESIS_POLICIES and not self.tool_stall:
            if self.checked_summary is not None and self.checked_summary[0] == step:
                return "checked_draft_summary"
            if step == self.tool_round_limit_reached:
                return "tool_limit"
            if self.is_final_redraft(step):
                return "empty_reply_redraft"
        return None

    def trace_scope(self) -> dict:
        return {
            "batch": self.worker.batch, "member": self.worker.member, "origin": self.worker.origin,
            "iteration": self.iteration, "generation": self.worker.generation, "after": self.tail,
        }

    def read_evidence(self):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            return self._read_evidence_in(db)

    def _read_evidence_in(self, db):
        return check_required_reads(self.worker.required_reads, required_read_proofs_in(db, self.worker))

    def read_finding_correction(self, *, allow_answer_only):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            return self.finding_correction_in(db, allow_answer_only=allow_answer_only)

    def _allows_finding_answer_only(self):
        worker = self.worker
        return (self.iteration > 0 and worker.engine is None and worker.checkout is None
                and worker.finding_policy is not None)

    def allows_read_stall_findings(self):
        worker = self.worker
        return (worker.engine is None and worker.checkout is None
                and bool(worker.required_reads) and worker.finding_policy is not None)

    @property
    def read_stall_finding_step(self):
        stall = self.tool_stall
        if (self.opened.get("version") == READ_STALL_FINDINGS_WORKER_TURN_VERSION and stall
                and stall.get("reason") in (TOOL_READ_STALLED, TOOL_READ_CYCLE_STALLED)
                and self.review_invalidation is None and not self.truncated_tool_stream):
            return stall["step"] + 1
        return None

    def read_stall_finding_answer(self, step):
        synthesis = self.read_stall_finding_step
        if (synthesis is None or step.get("step") != synthesis or not isinstance(step.get("text"), str)
                or step.get("calls") or step.get("tool_rejection") or step.get("tool_round_rejected")
                or step.get("unexpected_response_tool_call")
                or (step.get("stream_finish_reason") or step.get("buffered_finish_reason")) != "stop"):
            return None
        return read_stall_finding_report(step["text"], self.worker.finding_policy)

    def _valid_finding_carry(self, carry):
        return (self.worker.finding_policy is not None and self.iteration > 0
                and isinstance(carry, dict) and carry.keys() == {"turn", "sequence", "accepted"}
                and carry["turn"] == self.worker.turn_id(self.iteration - 1)
                and type(carry["sequence"]) is int and 0 < carry["sequence"] < 2**63
                and valid_accepted_findings(carry["accepted"], self.worker.finding_policy, self.worker.required_reads))

    def _previous_finding_turn_in(self, db):
        previous = self.worker.turn_id(self.iteration - 1)
        rows = {row["kind"]: row for row in db.execute(
            """SELECT e.kind, e.seq, e.body FROM events e JOIN streams s ON e.stream=s.id
               WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
               AND e.kind IN ('turn.opened', 'turn.closed')""", (previous, self.workspace, self.parent),
        )}
        if "turn.closed" not in rows:
            return None
        close = rows["turn.closed"]
        return json.loads(rows["turn.opened"]["body"]), close["seq"], json.loads(close["body"])

    def finding_correction_in(self, db, *, allow_answer_only):
        policy = self.worker.finding_policy
        if policy is None or self.iteration == 0:
            return None, False
        previous = self._previous_finding_turn_in(db)
        if previous is None:
            return None, False
        opening, sequence, closing = previous
        report = closing.get("finding_evidence")
        retained = (opening.get("finding_carry") or {}).get("accepted", ())
        if report is not None and not valid_finding_report(report, policy, closing["response"]):
            raise ValueError("The prior worker turn has invalid findings")
        if report is not None and findings_pass(report):
            return None, False
        answer_only = bool(
            allow_answer_only and self._allows_finding_answer_only()
            and report is not None and closing.get("read_evidence", {}).get("verified")
            and correction_has_complete_sources(
                policy, self.worker.required_reads, report, (row["id"] for row in retained),
            )
        )
        accepted = {row["id"]: row for row in retained}
        if report is not None:
            accepted.update((row["id"], row) for row in accepted_findings(report))
        if not accepted:
            return None, answer_only
        carry = {"turn": self.worker.turn_id(self.iteration - 1), "sequence": sequence,
                 "accepted": [accepted[check["id"]] for check in policy["checks"] if check["id"] in accepted]}
        if not self._valid_finding_carry(carry):
            raise ValueError("The prior worker turn did not supply usable verified findings")
        return carry, answer_only

    def assemble_finding_answer(self, response):
        if not (carry := self.opened.get("finding_carry")):
            return response
        policy = self.worker.finding_policy
        return merge_accepted_findings(
            response, carry["accepted"], policy["checks"], policy=policy, completion_required=True,
        )

    def normalize_finding_answer(self, response):
        latest = self.steps.get(max(self.steps, default=-1), {})
        return self.finding_answer_from_step(latest) if latest.get("text") == response else response

    def finding_answer_from_step(self, step):
        response = step.get("text", "")
        finish = step.get("stream_finish_reason") or step.get("buffered_finish_reason")
        if (self.opened.get("version") != MARKERLESS_FINDINGS_WORKER_TURN_VERSION
                or finish != "stop" or step.get("calls") or step.get("tool_round_rejected")
                or step.get("tool_rejection") or step.get("unexpected_response_tool_call")
                or finding_completion(response, self.worker.finding_policy) is not None):
            return response
        return markerless_finding_report(response, self.worker.finding_policy) or response

    def _validate_finding_close(self, body):
        policy = self.worker.finding_policy
        terminal_answer = not (body.get("tool_stop") or body.get("output_truncated"))
        has_evidence = policy is not None and terminal_answer and body.get("read_evidence", {}).get("verified")
        checking = has_evidence and finding_completion(body["response"], policy) is not None
        final = self.steps.get(max(self.steps, default=-1), {})
        latest = final.get("text", "")
        if "finding_report_after_read_stall" in body:
            cursor = body["finding_report_after_read_stall"]
            if (not checking or type(cursor) is not int or "finding_report_from_stop" in body
                    or (answer := self.read_stall_finding_answer(final)) is None
                    or cursor != self.tool_stall["sequence"]
                    or body["response"] != self.assemble_finding_answer(answer)
                    or not valid_finding_report(body.get("finding_evidence"), policy, body["response"])):
                raise ValueError("The findings report differs from its recorded read-stall synthesis")
            return
        expected = self.normalize_finding_answer(latest) if terminal_answer else latest
        from_stop = expected != latest
        if ("finding_report_from_stop" in body) != from_stop or (
            from_stop and body["finding_report_from_stop"] is not True
        ):
            raise ValueError("The findings report does not match its recorded provider stop")
        if from_stop or (checking and self.worker.engine is None and self.opened.get("finding_carry")):
            answer = self.assemble_finding_answer(expected) if checking else expected
            if body["response"] != answer:
                raise ValueError("The worker closure differs from its corrected findings answer")
        if ((checking and not valid_finding_report(body.get("finding_evidence"), policy, body["response"]))
                or (not checking and "finding_evidence" in body)):
            raise ValueError("Invalid required finding evidence in the worker turn")

    def checked_findings(self, response):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            answer = self.assemble_finding_answer(response)
            return answer, self._finding_evidence_in(db, answer)

    def _finding_evidence_in(self, db, response):
        retained = (self.opened.get("finding_carry") or {}).get("accepted", ())
        return check_findings(db, self.worker.finding_policy, self.worker.required_reads,
                              required_read_proofs_in(db, self.worker), response,
                              retained_ids=(row["id"] for row in retained))

    def _wake_step(self, step):
        return self.worker.wake_inputs and self.iteration == 0 and step == 0

    def _valid_input(self, step, binding):
        if not isinstance(binding, dict):
            return False
        if self.synthesis_phase(step) == "checked_draft_summary":
            return not binding
        if self._wake_step(step):
            sequences = binding.get("sequences")
            return (
                set(binding) == {"sequences", "digest"} and isinstance(binding["digest"], str)
                and isinstance(sequences, list) and bool(sequences)
                and all(type(sequence) is int and sequence > 0 for sequence in sequences)
                and sequences == sorted(set(sequences))
            )
        return not binding or (
            set(binding) == {"sequence", "digest"} and isinstance(binding["digest"], str)
            and type(binding["sequence"]) is int and binding["sequence"] > 0
        )

    def started(self):
        with self.journal.transaction() as db:
            return self._exists(db)

    def _exists(self, db):
        return db.execute("SELECT 1 FROM streams WHERE id=?", (self.id,)).fetchone() is not None

    def load_if_started(self):
        with self.journal.transaction() as db:
            self.worker.require_current(db)
            exists = self._exists(db)
        if exists:
            self.load()
        return bool(exists)

    def executed_tool_results(self) -> list[dict]:
        return [entry["result"] for entry in self.results.values() if entry["executed"]]

    @property
    def worker_reports_output_limit(self) -> bool:
        return self.worker.engine is not None or super().worker_reports_output_limit

    def read_executed_tools(self) -> list[dict]:
        """Read confirmed executions even after this worker's dispatch was stopped."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if not self._exists(db):
                return []
            self.load_in(db)
            return self.executed_tool_results()

    def boundary_argument_issue(self) -> dict | None:
        """Return a settled diagnostic eligible for a correction in the next iteration."""
        if (self.closed or {}).get("darwin_argument_stop_at") is not None:
            if not self.opened.get("darwin_continuation_admitted"):
                return None
            from wairu.sessions.swarm_darwin import darwin_argument_stop

            stop = darwin_argument_stop(self)
            return stop[1] if stop else None
        if not self.opened.get("retry_argument_at_boundary") or (self.closed or {}).get("tool_stop") != TOOL_REJECTED:
            return None
        step = max(self.steps, default=-1)
        if step < 0 or step != self.ordinary_tool_round_limit - 1:
            return None
        result = self.steps[step]
        rejection = result.get("tool_rejection") or {}
        issue = rejection.get("issue")
        if (not result.get("calls") and rejection.get("repair") is False
                and valid_tool_proposal_issue(issue) and issue["code"] == "argument_schema"):
            return issue
        return None

    @property
    def has_settled_worktree_edit(self) -> bool:
        """Check the native outcomes in this turn for an executed edit."""
        return any(
            saved["executed"] and (name := saved["result"].get("tool_name")) in WORKTREE_EDITS | {PATCH_FILES}
            and tool_outcome_ok(name, saved["result"])
            for saved in self.results.values()
        )

    def _verify_checked_repair_draft(self, repair: dict, *, before_edit: bool = False) -> None:
        from wairu.sessions.swarm_draft_checks import (
            latest_draft_for_turn,
            require_repair_checkpoint,
        )

        current = latest_draft_for_turn(self) if self.has_settled_worktree_edit else None
        try:
            require_repair_checkpoint(self.worker, current or repair)
        except UnsettledTurn as exc:
            if not before_edit:
                raise
            raise UnsettledTurn(exc.state, "The checked draft changed before the approved repair edit") from exc

    def schedule_provider_request(self, schedule, *, check_sources=None):
        def verify_dispatch():
            if self.repair_input is not None:
                self._verify_checked_repair_draft(self.repair_input)
            if check_sources is not None:
                check_sources()

        return schedule.for_request(
            self.id, self.provider_attempt["sequence"],
            check_dispatch=verify_dispatch if self.repair_input is not None or check_sources is not None else None,
        )

    def repair_edit_checkpoint(self, step: int) -> Callable[[], None] | None:
        """Each model reply starts its native edit group on the most recent checked draft."""
        if self.repair_input is None:
            return None
        from wairu.sessions.required_edits import native_edit_images

        if any(sequence > self.step_sequences[step] for _, sequence, _ in native_edit_images(self, through_step=step)):
            return None  # The reply has already advanced the draft with a confirmed edit in this group.
        return partial(self._verify_checked_repair_draft, self.repair_input, before_edit=True)

    def _approved_edit_recovery_tail(self) -> int:
        return self.draft_check_refusal_boundary if self.draft_check_refused_at == self.tail else self.tail

    @property
    def focused_edit_read_rounds(self) -> int | None:
        return self.opened.get("edit_focus_read_rounds", self.opened.get("required_edit_opening_read_rounds"))

    def may_remind_focused_edit(self, step: int, previous=None) -> bool:
        if (worker_policy_profile_version(self.opened) != FOCUSED_EDIT_WORKER_TURN_VERSION
                or not self.focused_edit_read_rounds < step < self.ordinary_tool_round_limit
                or self.edit_reminder_step not in (None, step) or self.tool_stall
                or self.focused_edit_read_paths(step - 1)):
            return False
        if previous is not None:
            text = previous["text"] or ""
            if (previous["calls"] or previous.get("tool_round_rejected") or previous.get("tool_rejection")
                    or (previous.get("stream_finish_reason") or previous.get("buffered_finish_reason")) != "stop"
                    or worker_escalation(text) is not None or token_regex(NEEDS_CLARIFICATION).search(text)):
                return False
        return not any(
            result["step"] < step and result["executed"] and (tool := result["result"].get("tool_name"))
            in WORKTREE_EDITS | {PATCH_FILES} and tool_outcome_ok(tool, result["result"])
            for result in self.results.values()
        )

    def may_offer_focused_edit_read(self, step: int, *, reason: str) -> bool:
        """Reserve the next ordinary slot for a reread, leaving one for the edit."""
        focus_reads = self.focused_edit_read_rounds
        policy = {
            FOCUSED_ANCHOR_READ: "focused_anchor_read_retry",
            FOCUSED_REVISION_READ: "focused_revision_read_retry",
        }[reason]
        return bool(
            self.opened.get(policy) and focus_reads is not None
            and focus_reads <= step + 1 < self.ordinary_tool_round_limit - 1
            and not any(
                saved["step"] < step and saved["result"].get("error_code") in {FOCUSED_ANCHOR_READ, FOCUSED_REVISION_READ}
                for saved in self.results.values()
            )
        )

    def focused_edit_read_candidate(self, step: int, call: dict, path: str | None, *, reason: str,
                                    after_review: bool = False) -> bool:
        if not isinstance(path, str) or not path:
            return False
        if not self.may_offer_focused_edit_read(step, reason=reason):
            return False
        if len(self.steps.get(step, {}).get("calls", ())) != 1:
            return False
        key = self.call_key(step, call["id"])
        if key in self.effects:
            return False
        if after_review:
            approval = self.approvals.get(key, {})
            if (reason != FOCUSED_REVISION_READ or not self.opened.get("focused_review_read_retry")
                    or approval.get("approved") is not True):
                return False
            images = approval.get("files") or [approval.get("file") or {}]
            target = self.worker.checkout.root / path
            if not self.worker.checkout.owns(target) or not any(
                image.get("before") not in (None, "absent") and Path(image["path"]) == target for image in images
            ):
                return False
        elif key in self.requests or key in self.approvals:
            return False
        arguments = call["arguments"]
        if call["name"] in {"patch_file", "edit_file"}:
            return arguments.get("path") == path
        if call["name"] != PATCH_FILES or not isinstance(arguments.get("files"), list):
            return False
        if reason == FOCUSED_ANCHOR_READ and not self.opened.get("focused_batch_anchor_read_retry"):
            return False
        return any(isinstance(row, dict) and row.get("path") == path for row in arguments["files"])

    def _validate_review_reread(self, body: dict) -> None:
        result, step = body["result"], body.get("step")
        calls = self.steps.get(step, {}).get("calls", ())
        paths = result.get("focused_read_paths", [result.get("focused_read_path")])
        if (result.get("focused_after_review") is not True or result.get("error_code") != FOCUSED_REVISION_READ
                or result.get("success") is not False or body.get("executed") is not False or body.get("pending") is not None
                or len(calls) != 1 or calls[0]["id"] != result.get("call_id")
                or not isinstance(paths, list) or not paths or not all(
                    self.focused_edit_read_candidate(step, calls[0], path, reason=FOCUSED_REVISION_READ, after_review=True)
                    for path in paths)):
            raise ValueError("The worker's focused reread does not match an invalidated file approval")
        if "focused_review_checkpoint" in result:
            checkpoint = result["focused_review_checkpoint"]
            checkout = self.worker.checkout
            if (not _valid_checkpoint(checkpoint)
                    or checkpoint["head"] != checkout.binding.get("checkpoint", {}).get("head", checkout.binding["base"])):
                raise ValueError("The reviewed source refresh does not match the registered checkout")

    def focused_edit_read_paths(self, step: int) -> tuple[str, ...]:
        if step <= 0:
            return ()
        calls = self.steps.get(step - 1, {}).get("calls", [])
        if len(calls) != 1:
            return ()
        call = calls[0]
        key = self.call_key(step - 1, call["id"])
        saved = self.results.get(key, {})
        result = saved.get("result", {})
        code = result.get("error_code")
        if (saved.get("executed") is not False or result.get("success") is not False
                or code not in {FOCUSED_ANCHOR_READ, FOCUSED_REVISION_READ}):
            return ()
        after_review = result.get("focused_after_review") is True
        if "focused_read_paths" in result:
            from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

            paths = result["focused_read_paths"]
            if (self.opened.get("host_tool_validation") not in BATCH_PATCH_REVISION_POLICIES
                    or call["name"] != PATCH_FILES or code != FOCUSED_REVISION_READ or not isinstance(paths, list)
                    or not 2 <= len(paths) <= READ_FILE_RANGES_LIMIT
                    or not all(self.focused_edit_read_candidate(step - 1, call, path, reason=code,
                                                                after_review=after_review) for path in paths)
                    or len(set(paths)) != len(paths)):
                raise ValueError("Invalid recorded scope for batched patch revision recovery")
            return tuple(paths)
        path = result.get("focused_read_path")
        if code == FOCUSED_ANCHOR_READ and call["name"] in {"patch_file", "edit_file"}:
            path = call["arguments"].get("path")
        return (path,) if self.focused_edit_read_candidate(step - 1, call, path, reason=code,
                                                         after_review=after_review) else ()

    def settled_focused_patch_read(self, step: int) -> tuple[str, ...]:
        """Return the saved scope of a completed native patch reread."""
        paths = self.focused_edit_read_paths(step)
        if not paths:
            return ()
        single = len(paths) == 1
        if single and (
            self.opened.get("focused_single_patch_repair_scope") is not True
            or self.steps[step - 1]["calls"][0]["name"] != PATCH_FILES
        ):
            return ()
        name = "read_file_lines" if single else "read_file_ranges"
        calls = self.steps.get(step, {}).get("calls", ())
        if len(calls) != 1 or calls[0]["name"] != name:
            return ()
        [call] = calls
        key = self.call_key(step, call["id"])
        saved = self.results.get(key, {})
        result = saved.get("result", {})
        if (saved.get("executed") is not True or result.get("success") is not True
                or result.get("tool_name") != name or saved.get("pending") is not None):
            return ()
        if single:
            return paths if result.get("file_page") is True and call["arguments"].get("path") == paths[0] else ()
        return paths if self.effects.get(key, {}).get("proof") == {"local_read": True} else ()

    def refreshed_patch_scope(self, step: int) -> tuple[dict[str, dict], dict[str, str] | None] | None:
        """Recover the original group and fresh revisions for the next edit decision."""
        if step < 2 or not (
            self.opened.get("focused_patch_repair_scope") or self.opened.get("focused_single_patch_repair_scope")
        ):
            return None
        read_step = step - 1
        while (self.steps.get(read_step, {}).get("tool_rejection") or {}).get("repair") is True:
            read_step -= 1
        paths = self.settled_focused_patch_read(read_step)
        if not paths or (len(paths) > 1 and not self.opened.get("focused_patch_repair_scope")):
            return None
        [patch] = self.steps[read_step - 1]["calls"]
        [read] = self.steps[read_step]["calls"]
        original = {file["path"]: file for file in patch["arguments"]["files"]}
        saved = self.results[self.call_key(read_step, read["id"])]["result"].get("result")
        if len(paths) == 1:
            pages, ranges = [saved], [read["arguments"]]
        else:
            pages = saved.get("results") if isinstance(saved, dict) else None
            ranges = read["arguments"]["ranges"]
        if not isinstance(pages, list) or len(pages) != len(ranges) or len(pages) != len(paths):
            return original, None
        revisions = {}
        for range_, page in zip(ranges, pages, strict=True):
            path = range_["path"]
            revision = page.get("revision") if isinstance(page, dict) else None
            resolved = page.get("path") if isinstance(page, dict) else None
            if (not isinstance(revision, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision)
                    or "error" in page or not isinstance(resolved, str)
                    or Path(resolved) != self.worker.checkout.root / path):
                return original, None
            revisions[path] = revision
        return original, revisions if set(revisions) == set(paths) else None

    def recoverable_worktree_patch(self, step: int) -> bool:
        """Recognize the original patch effect or its saved local observation."""
        if self.worker.checkout is None or self.worker.engine is not None:
            return False
        calls = self.steps.get(step, {}).get("calls", ())
        if len(calls) != 1 or calls[0]["name"] != PATCH_FILES:
            return False
        key = self.call_key(step, calls[0]["id"])
        # Replay already bound this proof and outcome to the admitted checkout,
        # exact approval, and every file in the manifest.
        patch = (self.effects.get(key, {}).get("proof") or {}).get("patch_files")
        if patch is None:
            return False
        saved = self.results.get(key)
        if saved is None:
            return self.effect_sequences.get(key) == self.tail
        if (self.result_sequences.get(key) != self.tail or saved.get("executed") is not True
                or saved.get("pending") is not None):
            return False
        result = saved["result"]
        status = result["result"]["status"]
        return status == "applied" or (
            status == "stopped" and patch.get("publication") == 1 and result.get("recovery") == PATCH_OBSERVED
        )

    def pending_worktree_write_approval(self, step, call):
        """Return the exact saved file review before any write admission."""
        key = self.call_key(step, call["id"])
        approval = self.approvals.get(key, {})
        sequence = self.approval_sequences.get(key, 0)
        if (approval.get("approved") is not True or key in self.requests or key in self.effects
                or key in self.results or sequence <= self.step_sequences[step]):
            return None
        if call["name"] == PATCH_FILES:
            files = approval.get("files")
            if approval.get("file") is None and valid_patch_manifest(files) and self.allows_patch_targets(files):
                return approval
            return None
        file = approval.get("file")
        if (call["name"] not in WORKTREE_EDITS or "files" in approval or not isinstance(file, dict)
                or file.keys() != {"path", "before", "after"} or not isinstance(file["path"], str)
                or not self.allows_patch_targets([file]) or file["before"] == file["after"]
                or not all(isinstance(revision, str) and re.fullmatch(r"sha256:[a-f0-9]{64}", revision)
                           for revision in (file["before"], file["after"]))):
            return None
        revision = call["arguments"].get("expected_revision")
        return approval if revision is None or revision == file["before"] else None

    def darwin_worktree_recovery_prefix(self, step: int, *, require_latest=True) -> int | None:
        """Find the local results to verify before continuing the last settled ACT."""
        if (not self.step_scoped or self.worker.engine is None or self.worker.checkout is None or self.inflight is not None
                or step != max(self.steps, default=-1)
                or self.closed or self.cancelled or self.archive_request or self.pending_provider_retry
                or self.context_retry_stop):
            return None
        phase = self.steps.get(step, {})
        if (phase.get("darwin_input", {}).get("operation") != "cognitive.think"
                or "darwin_reply" not in phase or not phase["calls"]):
            return None
        pending = self.effects.keys() - self.results.keys()
        boundary = self._approved_edit_recovery_tail() - int((self.blocked or {}).get("state") == "worker_source_changed")
        latest = self.step_sequences[step]
        prefix = 0
        unfinished = False
        has_search_results = False
        for call in phase["calls"]:
            name = call["name"]
            key = self.call_key(step, call["id"])
            if name not in WORKTREE_TOOLS | {PATCH_FILES}:
                return None
            if saved := self.results.get(key):
                result = saved["result"]
                reused = (name in WORKTREE_NUMBERED_READS and saved.get("executed") is False
                          and bool(saved.get("darwin_reused_read")) and key not in self.effects)
                if (unfinished or (saved.get("executed") is not True and not reused) or saved.get("pending") is not None
                        or result["tool_name"] != name or not tool_outcome_ok(name, result)
                        or (name == PATCH_FILES and result["result"]["status"] != "applied")):
                    return None
                has_search_results |= name not in WORKTREE_NUMBERED_READS | WORKTREE_EDITS | {PATCH_FILES}
                prefix += 1
                latest = self.result_sequences[key]
                continue
            if not unfinished and pending == {key}:
                proof = self.effects[key].get("proof") or {}
                # The journal already validated these effect proofs against the exact approval.
                if (name == PATCH_FILES and "patch_files" in proof) or (
                    name in WORKTREE_EDITS and {"path", "before", "after"} <= proof.keys()
                    and proof["before"] != proof["after"] and proof.get("failed_edits", 0) == 0
                ):
                    prefix += 1
                elif name not in WORKTREE_NUMBERED_READS or proof != {"local_read": True}:
                    return None
                latest = self.effect_sequences[key]
                pending.clear()
            elif (not unfinished and not pending and (not require_latest or self.approval_sequences.get(key) == boundary)
                  and self.pending_worktree_write_approval(step, call)):
                return prefix
            elif key in self.requests or key in self.approvals or key in self.effects:
                return None
            elif name in WORKTREE_EDITS:
                revision = call["arguments"].get("expected_revision")
                if not isinstance(revision, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision):
                    return None
            elif name not in WORKTREE_NUMBERED_READS:
                return None
            unfinished = True
        if not pending and (not require_latest or (latest == boundary and not has_search_results)):
            return prefix
        return None

    def worktree_edit_recovery_prefix(self, step: int, *, require_latest=True) -> int | None:
        """Return the prefix to replay before running the unfinished local calls."""
        checkout = self.worker.checkout
        calls = self.steps.get(step, {}).get("calls", ())
        if not self.step_scoped or checkout is None or self.worker.engine is not None:
            return None
        pending_effects = self.effects.keys() - self.results.keys()
        boundary = self._approved_edit_recovery_tail()
        if len(calls) == 1 and calls[0]["name"] == PATCH_FILES:
            call = calls[0]
            key = self.call_key(step, call["id"])
            if (not pending_effects and self.pending_worktree_write_approval(step, call)
                    and (not require_latest or self.approval_sequences[key] == boundary)):
                return 0
            return None
        names = {call["name"] for call in calls}
        if not names & WORKTREE_EDITS or names - (WORKTREE_EDITS | WORKTREE_NUMBERED_READS):
            return None
        adopted_effects = set()
        latest_sequence = self.step_sequences[step]
        prefix = len(calls)
        reconciling_edit = False
        for index, call in enumerate(calls):
            name = call["name"]
            key = self.call_key(step, call["id"])
            proof = self.effects.get(key, {}).get("proof") or {}
            saved = self.results.get(key)
            if saved is None and key not in pending_effects:
                if key in self.approvals:
                    if (index >= prefix or reconciling_edit
                            or not self.pending_worktree_write_approval(step, call)):
                        return None
                    prefix = index
                    latest_sequence = max(latest_sequence, self.approval_sequences[key])
                    continue
                if index == 0 or key in self.requests:
                    return None
                if name in WORKTREE_EDITS:
                    arguments = call.get("arguments", {})
                    path, revision = arguments.get("path"), arguments.get("expected_revision")
                    if (not isinstance(path, str) or not path or "\0" in path
                            or not checkout.owns(checkout.root / path)
                            or not isinstance(revision, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision)):
                        return None
                prefix = min(prefix, index)
                continue
            if index >= prefix or reconciling_edit:
                return None
            if name in WORKTREE_NUMBERED_READS:
                if saved is None:
                    if index == 0 or key in self.requests or key in self.approvals or proof != {"local_read": True}:
                        return None
                    prefix = index
                    adopted_effects.add(key)
                    latest_sequence = max(latest_sequence, self.effect_sequences[key])
                    continue
                if (saved.get("executed") is not True or saved.get("pending") is not None
                        or saved["result"]["tool_name"] != name or not tool_outcome_ok(name, saved["result"])
                        or not (proof == {"local_read": True}
                                or (name == "read_file_lines" and saved["result"].get("file_page") is True))):
                    return None
                latest_sequence = max(latest_sequence, self.result_sequences[key])
                continue
            approval = self.approvals.get(key, {})
            if (approval.get("approved") is not True
                    or set(proof) - {"path", "before", "after", "failed_edits", "publication"}
                    or not {"path", "before", "after"} <= set(proof)
                    or approval.get("file") != {field: proof[field] for field in ("path", "before", "after")}
                    or not checkout.owns(Path(proof["path"]))
                    or not re.fullmatch(r"sha256:[a-f0-9]{64}", proof["after"])
                    or proof["before"] == proof["after"]
                    or (name == "edit_file" and proof.get("failed_edits") != 0)):
                return None
            if saved is None:
                reconciling_edit = True
                adopted_effects.add(key)
                latest_sequence = max(latest_sequence, self.effect_sequences[key])
                continue
            result = saved["result"]
            payload = result.get("result")
            if (saved.get("executed") is not True or saved.get("pending") is not None
                    or result["tool_name"] != name or not tool_outcome_ok(name, result)
                    or not isinstance(payload, dict)
                    or (payload.get("path"), payload.get("revision")) != (proof["path"], proof["after"])):
                return None
            latest_sequence = max(latest_sequence, self.result_sequences[key])
        if pending_effects != adopted_effects or (require_latest and latest_sequence != boundary):
            return None
        return prefix

    async def open(self, prompt, system_prompt, rounds, *, input_pin, send_system, can_continue=False,
                   output_limit=None, response_token_reserve=None, edit_focus_read_rounds=None,
                   reasoning_tokens=0, retry_checked_summary=True, repair_failed_draft_after_cutoff=True,
                   repair_timed_out_draft=True, complete_verified_lite_draft=False,
                   finish_after_verified_lite_cutoff=False,
                   native_argument_repair_hint=True,
                   native_argument_nested_repair_hint=True,
                   native_argument_repair_scope="selected", retry_buffered_once=False, retry_unsent_once=False,
                   retry_argument_at_boundary=False, focused_anchor_read_retry=True, focused_revision_read_retry=True,
                   focused_batch_anchor_read_retry=True,
                   focused_batch_revision_read_retry=True,
                   focused_patch_repair_scope=True,
                   required_edit_opening_read_rounds=None, darwin_limit_edit_focus=False, darwin_opening_sources=None,
                   darwin_argument_editor=None,
                   feedback_assignment_bytes=0, feedback_guidance_after_bytes=0,
                   compact_tool_annotations=None, compact_numbered_feedback=None, require_guarded_opening_input=False,
                   require_guarded_feedback_input=False, retain_delivered_worker_steering=False,
                   feedback_assignment="", pool_input_limit=0, pool_input_policy=None, register_capture=None,
                   required_read_tool_repair=False, required_read_tool_opening=False,
                   required_read_tool_opening_batch=False, required_read_page_defaults=False, finding_carry=None,
                   finding_correction_answer_only=False, markerless_findings=False, read_stall_findings=False,
                   focused_edit_reminder=True, stop_on_unavailable_verifier=False) -> None:
        from wairu.sessions.stored_response import stored_response_worker, worker_stored_response_opening

        if self.iteration and reserved_edit_paths(self.worker):
            def load_prior_edits():
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    self._load_prior_required_edit_images(db)

            await asyncio.to_thread(load_prior_edits)
        stored_response_policy = (await asyncio.to_thread(worker_stored_response_opening, self.worker)
                                  if stored_response_worker(self.worker) else {})
        pool = self.worker.route if isinstance(self.worker.route, CodingPool) else None
        guarded_context = require_guarded_opening_input and self.worker.guarded and self.worker.engine is None
        version = GUARDED_WORKER_FEEDBACK_TURN_VERSION if require_guarded_feedback_input else GUARDED_WORKER_CONTEXT_TURN_VERSION
        if require_guarded_feedback_input and retain_delivered_worker_steering and self.worker.steering:
            version = GUARDED_WORKER_STEERING_TURN_VERSION
        focused_edits = edit_focus_read_rounds is not None or required_edit_opening_read_rounds is not None
        if type(focused_edit_reminder) is not bool:
            raise ValueError("wairu.protocol.worker_focused_edit_reminder must be a boolean")
        if type(stop_on_unavailable_verifier) is not bool:
            raise ValueError("wairu.protocol.worker_stop_on_unavailable_verifier must be a boolean")
        if type(feedback_assignment_bytes) is not int or not 0 <= feedback_assignment_bytes <= MAX_GUIDANCE_BYTES:
            raise ValueError(f"wairu.protocol.worker_feedback_assignment_bytes must be an integer from 0 to {MAX_GUIDANCE_BYTES}")
        if type(feedback_guidance_after_bytes) is not int or not 0 <= feedback_guidance_after_bytes <= MAX_GUIDANCE_BYTES:
            raise ValueError(
                f"wairu.protocol.worker_feedback_guidance_after_bytes must be an integer from 0 to {MAX_GUIDANCE_BYTES}"
            )
        if type(retry_checked_summary) is not bool:
            raise ValueError("wairu.protocol.checked_draft_summary_retry must be a boolean")
        if type(complete_verified_lite_draft) is not bool:
            raise ValueError("wairu.protocol.complete_verified_lite_draft must be a boolean")
        if type(finish_after_verified_lite_cutoff) is not bool:
            raise ValueError("wairu.protocol.finish_after_verified_lite_cutoff must be a boolean")
        if type(repair_failed_draft_after_cutoff) is not bool:
            raise ValueError("wairu.protocol.repair_failed_draft_after_cutoff must be a boolean")
        if type(repair_timed_out_draft) is not bool:
            raise ValueError("wairu.protocol.repair_timed_out_draft must be a boolean")
        if type(native_argument_repair_hint) is not bool:
            raise ValueError("wairu.protocol.native_argument_repair_hint must be a boolean")
        if type(native_argument_nested_repair_hint) is not bool:
            raise ValueError("wairu.protocol.native_argument_nested_repair_hint must be a boolean")
        if native_argument_repair_scope not in ("selected", "full"):
            raise ValueError("wairu.protocol.native_argument_repair_scope must be selected or full")
        if type(retry_buffered_once) is not bool:
            raise ValueError("wairu.protocol.worker_retry_buffered_once must be a boolean")
        if type(retry_argument_at_boundary) is not bool:
            raise ValueError("wairu.protocol.worker_retry_argument_at_boundary must be a boolean")
        if type(focused_anchor_read_retry) is not bool:
            raise ValueError("wairu.protocol.focused_anchor_read_retry must be a boolean")
        if type(focused_batch_anchor_read_retry) is not bool:
            raise ValueError("wairu.protocol.focused_batch_anchor_read_retry must be a boolean")
        if type(focused_revision_read_retry) is not bool:
            raise ValueError("wairu.protocol.focused_revision_read_retry must be a boolean")
        if type(focused_batch_revision_read_retry) is not bool:
            raise ValueError("wairu.protocol.focused_batch_revision_read_retry must be a boolean")
        if type(focused_patch_repair_scope) is not bool:
            raise ValueError("wairu.protocol.focused_patch_repair_scope must be a boolean")
        validation_policy = HOST_TOOL_VALIDATION_POLICY
        if focused_revision_read_retry and focused_edits and self.worker.engine is None and self.worker.checkout is not None:
            validation_policy = BATCH_PATCH_REVISION_POLICY if focused_batch_revision_read_retry else FOCUSED_PATCH_REVISION_POLICY
        if self.worker.engine is None and self.worker.checkout is not None:
            validation_policy = WORKER_FILE_PUBLICATION_BY_POLICY[validation_policy]
        context = {}
        inherit_steering = guarded_context and version == GUARDED_WORKER_STEERING_TURN_VERSION and (
            self.iteration > 0 or self.worker.forked
        )
        if self.worker.compaction or inherit_steering:
            from wairu.sessions.coding_handoff import handoff_pin
            from wairu.sessions.swarm_history_inputs import earlier_operator_instructions
            from wairu.sessions.swarm_read_archive import archive_cursor

            policy = (self.worker.compaction or {}).get("policy", {})
            recall_reads = self.worker.engine is None and policy.get("recall_source_reads") is True

            def read_context(db):
                pin = handoff_pin(db, self.workspace, self.parent, self.worker.session) if self.worker.compaction else None
                try:
                    inherited = earlier_operator_instructions(db, self.worker, self.iteration) if inherit_steering else []
                except (KeyError, TypeError, ValueError) as exc:
                    raise UnsettledTurn("worker_input_changed", "A prior worker instruction could not be verified") from exc
                return pin, inherited

            def read():
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    return (*read_context(db), archive_cursor(db) if recall_reads else None)

            pin, inherited, archive = await asyncio.to_thread(read)

            def admit(db):
                if read_context(db) != (pin, inherited):
                    raise JournalConflict("The worker history changed during turn admission")

            context["before_insert"] = admit
            if self.worker.compaction:
                context["compaction"] = self.worker.compaction["policy"]
            if pin:
                context["history_handoff"] = pin
            if archive is not None:
                context["worker_read_archive_through"] = archive
            if inherited:
                version = GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION
                context["inherited_operator_instructions"] = inherited
        if guarded_context and require_guarded_feedback_input and self._wake_step(0):
            context["guarded_wake_context_version"] = version
            version = GUARDED_WORKER_WAKE_CONTEXT_TURN_VERSION
        if pool_input_limit:
            if not guarded_context or pool is None or not pool.destination_bindings():
                raise ValueError("A native input cap requires a guarded Lite pool with pinned destinations")
            context.update(guarded_worker_context_version=version, pool_input_limit=pool_input_limit,
                           pool_input_policy=pool_input_policy)
            version = GUARDED_WORKER_CAPPED_POOL_TURN_VERSION
        if not guarded_context:
            version = self._receipt_version()
        checkout = self.worker.checkout
        finish_cutoff = finish_after_verified_lite_cutoff and checkout is not None and checkout.required_edit_paths
        if ((complete_verified_lite_draft or finish_cutoff)
                and self.worker.engine is None and self.worker.draft_check is not None
                and checkout is not None and checkout.edit_baseline is not None
                and not self.worker.required_reads and self.worker.finding_policy is None):
            context.update(verified_draft_profile_version=version, verified_draft_baseline=checkout.edit_baseline)
            version = VERIFIED_LITE_CUTOFF_TURN_VERSION if finish_cutoff else VERIFIED_DRAFT_WORKER_TURN_VERSION
            if finish_cutoff and complete_verified_lite_draft:
                context["complete_verified_lite_draft"] = True
        if self.worker.tool_schema:
            context.update(self.worker.tool_schema, tool_schema_profile_version=version)
            version = SWARM_TOOL_SCHEMA_TURN_VERSION
        if focused_edit_reminder and focused_edits and rounds > 1:
            context["focused_edit_profile_version"] = version
            version = FOCUSED_EDIT_WORKER_TURN_VERSION
        if markerless_findings:
            context["markerless_findings_profile_version"] = version
            version = MARKERLESS_FINDINGS_WORKER_TURN_VERSION
        if read_stall_findings and rounds:
            context["read_stall_findings_profile_version"] = version
            version = READ_STALL_FINDINGS_WORKER_TURN_VERSION
        if stop_on_unavailable_verifier and checkout is not None and self.worker.draft_check is not None and rounds:
            context["draft_verifier_block_profile_version"] = version
            version = DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION
        if register_capture is not None:
            admit_context = context.get("before_insert")

            def admit_with_capture(db):
                if admit_context is not None:
                    admit_context(db)
                register_capture(db)

            context["before_insert"] = admit_with_capture
        archive_refresh = can_refresh_archives(self.worker, darwin_opening_sources)
        await self.add(
            "turn.opened", "", version=version,
            **({"guarded_worker_profile_version": self._receipt_version()} if guarded_context else {}),
            **({"guarded_feedback_assignment": feedback_assignment} if guarded_context and require_guarded_feedback_input else {}),
            host_tool_validation=validation_policy,
            **({
                "repeated_tool_failure": REPEATED_TOOL_FAILURE_POLICY,
                "record_buffered_finish_reason": True,
                "tool_limit_synthesis": (
                    CONTINUABLE_WORKER_SYNTHESIS_POLICY if can_continue else WORKER_TOOL_LIMIT_SYNTHESIS_POLICY
                ),
            } if self.worker.engine is None else {}),
            **({"darwin_limit_edit_focus": True} if darwin_limit_edit_focus else {}),
            **({"darwin_argument_editor": darwin_argument_editor} if darwin_argument_editor else {}),
            **({OPENING_SOURCE_REVISIONS: darwin_opening_sources} if darwin_opening_sources is not None else {}),
            **({ARCHIVE_SOURCE_REFRESH: True} if archive_refresh else {}),
            **({VERIFY_OPENING_ARCHIVES: True} if archive_refresh and can_verify_opening_archives(self.worker) else {}),
            **({"darwin_continuation_admitted": True} if (
                can_continue and self.worker.checkout is not None and (self.worker.engine or {}).get("continue_after_limit")
            ) else {}),
            **({"budget_id": self.worker.budget} if self.worker.guarded else {}),
            llmcore_session_id=self.worker.session, worker=self._identity(),
            **({"pool_name": pool.name} if pool else {}),
            **({"max_output_tokens": output_limit} if output_limit is not None else {}),
            **({"reasoning_tokens": reasoning_tokens} if reasoning_tokens else {}),
            **({"checked_draft_summary_retry": True} if retry_checked_summary and self.can_retry_checked_summary() else {}),
            **({"repair_failed_draft_after_cutoff": True} if (
                repair_failed_draft_after_cutoff and can_continue
                and (self.worker.engine is None or self.allows_draft_repair())
                and self.worker.checkout is not None and self.worker.draft_check is not None
            ) else {}),
            **({"repair_timed_out_draft": True} if (
                repair_timed_out_draft and can_continue and self.worker.checkout is not None
                and self.worker.draft_check is not None
                and (self.worker.engine is None or self.iteration < self.worker.engine.get("max_draft_repair_turns", 0))
            ) else {}),
            **({"native_argument_repair_hint": True} if native_argument_repair_hint and self.worker.engine is None else {}),
            **({"native_argument_nested_repair_hint": True} if (
                native_argument_repair_hint and native_argument_nested_repair_hint and self.worker.engine is None
            ) else {}),
            **({"retry_argument_at_boundary": True} if (
                retry_argument_at_boundary and can_continue and self.worker.engine is None
            ) else {}),
            **({"native_argument_repair_scope": "selected"} if (
                native_argument_repair_scope == "selected" and native_argument_repair_hint
                and self.worker.engine is None and self.worker.checkout is not None and not self.worker.peer_effects
            ) else {}),
            **({"worker_retry_buffered_once": True} if retry_buffered_once and self.supports_buffered_retry() else {}),
            **({"worker_retry_unsent_once": True} if retry_unsent_once and self.supports_buffered_retry() else {}),
            **stored_response_policy,
            **({"required_read_tool_repair": True} if required_read_tool_repair else {}),
            **({"required_read_tool_opening": True} if required_read_tool_opening else {}),
            **({"required_read_tool_opening_batch": True} if required_read_tool_opening_batch else {}),
            **({"required_read_page_defaults": True} if required_read_page_defaults else {}),
            **({"finding_carry": finding_carry} if finding_carry is not None else {}),
            **({"finding_correction_answer_only": True} if finding_correction_answer_only else {}),
            **({"compact_tool_annotations": compact_tool_annotations}
               if compact_tool_annotations is not None and self.worker.engine is None else {}),
            **({"compact_numbered_feedback": compact_numbered_feedback}
               if compact_numbered_feedback is not None and self.worker.engine is None else {}),
            **({"feedback_assignment_bytes": feedback_assignment_bytes}
               if feedback_assignment_bytes and self.worker.engine is None else {}),
            **({"feedback_guidance_after_bytes": feedback_guidance_after_bytes}
               if feedback_guidance_after_bytes and self.worker.engine is None and self.worker.checkout is not None else {}),
            **({"response_token_reserve": response_token_reserve} if response_token_reserve is not None else {}),
            **({"edit_focus_read_rounds": edit_focus_read_rounds} if edit_focus_read_rounds is not None else {}),
            **({"required_edit_opening_read_rounds": required_edit_opening_read_rounds}
               if required_edit_opening_read_rounds is not None else {}),
            **({"focused_anchor_read_retry": True} if (
                focused_anchor_read_retry and focused_edits
            ) else {}),
            **({"focused_batch_anchor_read_retry": True} if (
                focused_anchor_read_retry and focused_batch_anchor_read_retry
                and focused_edits
            ) else {}),
            **({"focused_revision_read_retry": True} if (
                focused_revision_read_retry and focused_edits
            ) else {}),
            **({"focused_review_read_retry": True} if validation_policy in FOCUSED_PATCH_REVISION_POLICIES else {}),
            **({"focused_patch_repair_scope": True} if (
                focused_patch_repair_scope and validation_policy in BATCH_PATCH_REVISION_POLICIES
            ) else {}),
            **({"focused_single_patch_repair_scope": True} if (
                focused_patch_repair_scope and focused_edits
                and self.worker.engine is None and self.worker.checkout is not None
                and (focused_revision_read_retry or (focused_anchor_read_retry and focused_batch_anchor_read_retry))
            ) else {}),
            **({"focus_failed_draft": True} if (
                self.worker.engine is None and self.worker.checkout is not None and self.worker.draft_check is not None
                and self.worker.required_edit_focus_read_rounds is not None
            ) else {}),
            prompt=prompt, system_prompt=system_prompt, rounds=rounds,
            input_pin=input_pin, send_system=send_system,
            **context,
        )

    async def admit_pool(self):
        if isinstance(self.worker.route, CodingPool) and self.pool is None:
            await self.add("turn.pool_admitted", "", pool=asdict(self.worker.route))

    async def check_local_page_read(self) -> None:
        if self.cutoff is not None:
            self.cutoff.admit()

        def check():
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                self.worker.require_current(db)

        await asyncio.to_thread(check)

    async def settle_local_page_read(self, step: int, call_id: str, body: dict) -> None:
        """Publish a scoped read's effect and result under one worker fence."""
        key = self.call_key(step, call_id)
        if (self.worker.guarded or self.worker.engine is not None or self.worker.checkout is not None
                or not self.repeatable_file_reads or body.get("executed") is not True or body.get("pending") is not None
                or body["result"]["tool_name"] != "read_file_lines" or body["result"]["call_id"] != call_id
                or not any(call["id"] == call_id and call["name"] == "read_file_lines"
                           for call in self.steps.get(step, {}).get("calls", ()))):
            raise ValueError("The result does not belong to a fresh scoped worker page read")

        started = {"step": step, "call_id": call_id, "proof": {"local_read": True}}
        result = {**body, "step": step}
        scope = {"stream": self.id, "workspace": self.workspace, "parent": self.parent, "category": self.category}

        def write(db):
            self.worker.require_current(db)
            first = self.journal.append_in_transaction(
                db, **scope, expected_tail=self.tail, command=f"effect.started/{key}", kind="effect.started", body=started,
            )
            last = self.journal.append_in_transaction(
                db, **scope, expected_tail=first, command=f"tool.result/{key}", kind="tool.result", body=result,
            )
            return first, last

        async with self._lock:
            if (key in self.effects or key in self.results or key in self.requests or key in self.approvals
                    or self.review_invalidation is not None):
                raise JournalConflict("The scoped worker page read is no longer fresh")
            try:
                try:
                    (first, last), cancelled = await drain_write(self.journal.commit_receipt(write))
                except sqlite3.OperationalError as exc:
                    if not _is_contention(exc):
                        raise
                    (first, last), cancelled = await drain_write(self.journal.commit_receipt(write))
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            self.tail = last
            if cancelled:
                raise cancelled
            self._apply("effect.started", started, first)
            self._apply("tool.result", result, last)
            if self._on_receipt is not None:
                self._on_receipt(self.id, "effect.started", started, first)
                self._on_receipt(self.id, "tool.result", result, last)

    async def record(self, command, kind, body, *, before_insert=None):
        try:
            return await super().record(command, kind, body, before_insert=before_insert)
        except sqlite3.OperationalError as exc:
            if kind not in ("attempt.settled", "attempt.reconciled", "tool.result") or not _is_contention(exc):
                raise
        # A receipt append and its write fence share one SQLite transaction.
        # Reuse the command and captured result after that transaction closes.
        return await super().record(command, kind, body, before_insert=before_insert)

    async def add(self, kind, key, *, before_insert=None, paired_page_read=False, **body):
        if paired_page_read:
            if kind != "tool.result" or before_insert is not None:
                raise ValueError("A paired page read requires an ordinary tool result")
            await self.settle_local_page_read(body["step"], body["result"]["call_id"], body)
            return
        if kind == "attempt.started" and self.review_invalidation is not None:
            raise ValueError("A reviewer cannot dispatch after its approved read was invalidated")
        cutoff = self.cutoff
        if cutoff is not None and kind in {"turn.opened", "attempt.started", "effect.started"}:
            cutoff.admit()
        if kind == "attempt.started":
            if self.repair_input is not None:
                await asyncio.to_thread(self._verify_checked_repair_draft, self.repair_input)
            body["worker_generation"] = self.worker.generation
            if self.worker.pin_goal_candidate and (checkout := self.worker.checkout) is not None:
                body["goal_candidate_checkpoint"] = await asyncio.to_thread(
                    checkout.worktrees.worker_checkpoint, checkout.binding,
                )
            if phase := self.synthesis_phase(body["step"]):
                body["worker_synthesis"] = phase
        if self.worker.engine is not None:
            if kind in {"attempt.started", "attempt.settled", "attempt.capacity_retry", "attempt.owner_retry",
                        "attempt.undispatched_retry", "attempt.context_rejected", "attempt.pool_input_refused",
                        "context.retry.stopped"}:
                project_phase(self, kind, body)
            elif kind == "turn.closed":
                validate_darwin_close(self, body)
        elif kind == "attempt.pool_input_refused":
            self._lite_pool_refusal(body)
        def authorize(db):
            self.worker.require_current(db)
            if before_insert is not None:
                before_insert(db)
            if kind == "turn.opened":
                self._check_verified_draft_baseline(db, body)
                validate_argument_editor_opening(self, db, body)
                answer_only = body.get("finding_correction_answer_only", False)
                if "finding_carry" in body or answer_only:
                    carry, covered = self.finding_correction_in(db, allow_answer_only=answer_only)
                    if body.get("finding_carry") != carry or answer_only != covered:
                        raise JournalConflict("The saved worker findings changed before correction")
            if kind == "recovery.blocked" and body.get("state") == WORKER_BUDGET_WAIT:
                attempt = self._budget_wait_attempt(body)
                if self.worker.workflow_review_file is None or self._has_charge(db, attempt):
                    raise JournalConflict("The reviewer no longer has an unsent workflow request")
            if kind == "attempt.started" and "guarded_input" in body:
                self._reserve_input(db, body["step"], body["guarded_input"])
            if kind in {"attempt.settled", "attempt.reconciled"} and "checked_draft_summary" in body:
                from wairu.sessions.swarm_draft_checks import checked_draft_for_summary, checked_summary_pin

                draft = checked_draft_for_summary(self, db=db)
                if not draft or checked_summary_pin(draft) != body["checked_draft_summary"]:
                    raise JournalConflict("The passing draft check changed before the summary retry")
            if kind == "turn.closed" and (
                body.get("darwin_host_handoff") or (
                    "draft_repair" in body and (self.opened.get("focus_failed_draft") or body.get("output_truncated")
                                                or body["draft_repair"].get("state") == "timed_out")
                )
            ):
                from wairu.sessions.swarm_draft_checks import draft_repair_for_turn, draft_repair_pin

                if body.get("output_truncated") and (
                    body.get("tool_stop") or not self.can_repair_output_cutoff()
                ):
                    raise JournalConflict("The cutoff no longer authorizes a draft repair handoff")
                repair = draft_repair_for_turn(self, db=db)
                if repair is None or body["draft_repair"] != draft_repair_pin(repair):
                    raise JournalConflict("The checked draft changed before the repair handoff")
            if kind == "turn.closed" and "read_evidence" in body and body["read_evidence"] != self._read_evidence_in(db):
                raise JournalConflict("Required read evidence changed before worker settlement")
            if kind == "turn.closed":
                if ((body.get("darwin_verified_draft_stop") or body.get("lite_verified_draft_cutoff"))
                        and self.worker.steering
                        and next_queued_message(db, self.worker.batch, self.worker.member) is not None):
                    raise UnsettledTurn("worker_input_changed", "A new operator instruction arrived before draft completion")
                self._check_verified_draft_completion(db, body)
                self._validate_finding_close(body)
                if ("finding_evidence" in body
                        and body["finding_evidence"] != self._finding_evidence_in(db, body["response"])):
                    raise JournalConflict("Required finding evidence changed before worker settlement")

        try:
            await super().add(kind, key, before_insert=authorize, **body)
        except StopBeforeDispatch:
            raise asyncio.CancelledError(MEMBER_STOP) from None
        if cutoff is not None and body.get("calls") and kind in {"attempt.settled", "attempt.reconciled"}:
            # The received reply is kept, but its tool calls are new work after the deadline.
            cutoff.admit()

    def has_step_input(self, step: int) -> bool:
        return bool(self._step_inputs.get(step))

    def prior_operator_instructions(self, step):
        """Return admitted historical instructions and the current turn's confirmed corrections."""
        if guarded_worker_context_version(self.opened) not in GUARDED_WORKER_STEERING_VERSIONS:
            return []
        retained = list(self.opened.get("inherited_operator_instructions", ()))
        if not step:
            return retained
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            for previous, settled in sorted(self.steps.items()):
                binding = self._step_inputs.get(previous)
                # An opening composed entirely from steering is already pinned as the assignment.
                if previous >= step or not binding or (previous == 0 and (
                    self.pin_wake_assignment or not self.opened["prompt"]
                )):
                    continue
                actual, instructions = self._read_input(db, previous, binding)
                if actual != binding:
                    raise UnsettledTurn("worker_input_changed", "A delivered worker instruction changed")
                generation = self._attempt_generations[self._spend_keys[settled["spend"]["attempt"]]]
                checkpoint = self._input_checkpoint(previous, binding)
                for instruction in instructions:
                    if instruction.get("source"):
                        continue
                    sequence = instruction["sequence"]
                    row = db.execute(
                        "SELECT delivered,checkpoint FROM swarm_deliveries WHERE message=? AND generation=?",
                        (sequence, generation),
                    ).fetchone()
                    if row is None or row["delivered"] != 1 or json.loads(row["checkpoint"]) != checkpoint:
                        raise UnsettledTurn("worker_input_changed", "A delivered worker instruction lost its receipt")
                    retained.append({"sequence": sequence, "text": instruction["text"]})
        return retained

    def steering_input(self, step):
        """Select the admitted wake cohort or the oldest queued instruction."""
        frozen = self._step_inputs.get(step)
        if frozen == {} or self.synthesis_phase(step) == "checked_draft_summary":
            return {}, []
        with self.journal.transaction() as db:
            if self._wake_step(step) or frozen is not None:
                binding, instructions = self._read_input(db, step, frozen)
            else:
                row = next_queued_message(db, self.worker.batch, self.worker.member)
                if row is None:
                    return {}, []
                logical = self._input_payload(row)
                binding, instructions = {"sequence": row["seq"], "digest": contract_digest(logical)}, [logical]
        if frozen is not None and frozen != binding:
            raise UnsettledTurn("worker_input_changed", "The recorded guarded worker instruction changed")
        return binding, instructions

    def _read_input(self, db, step, binding):
        if self._wake_step(step):
            fields, join = _cross_peer_fields(db)
            rows = db.execute(
                f"""SELECT m.*{fields} FROM swarm_wakes w JOIN swarm_messages m ON m.seq=w.message {join}
                    WHERE w.destination=? AND m.batch=? AND m.member=? ORDER BY w.sequence""",
                (self.worker.batch, self.worker.batch, self.worker.member),
            ).fetchall()
            if not rows:
                raise UnsettledTurn("worker_input_changed", "The guarded wake cohort is unavailable")
            logical = [self._input_payload(row) for row in rows]
            digest = contract_digest({"messages": logical})
            return {"sequences": [row["seq"] for row in rows], "digest": digest}, logical
        sequence = binding["sequence"]
        logical = self._input_payload(self._message(db, sequence))
        return {"sequence": sequence, "digest": contract_digest(logical)}, [logical]

    def _message(self, db, sequence):
        fields, join = _cross_peer_fields(db)
        return db.execute(
            f"SELECT m.*{fields} FROM swarm_messages m {join} WHERE m.seq=? AND m.batch=? AND m.member=?",
            (sequence, self.worker.batch, self.worker.member),
        ).fetchone()

    @staticmethod
    def _input_payload(row):
        if row is None:
            raise UnsettledTurn("worker_input_changed", "The recorded guarded worker instruction is unavailable")
        return {"sequence": row["seq"], "generation": row["origin"], "text": row["text"], **message_source(row)}

    def peer_input(self, step):
        return self._peer_inputs.get(step)

    def peer_invocation(self, step):
        spend = self.steps[step]["spend"]
        ledger = BudgetLedger(self.journal, self.workspace)

        def require_spend(db):
            self.worker.require_current(db)
            try:
                self.check_spend(ledger, spend, db=db)
            except ValueError as exc:
                raise UnsettledTurn("budget_unconfirmed", "The peer call lacks a matching settled charge") from exc

        logical = self._spend_keys[spend["attempt"]]
        proof = {**spend, "budget": self.budget_id, **({"completion_key": logical} if self.pool else {})}
        return GuardedPeerInvocation(self._attempt_generations[logical], require_spend, proof, self.worker.retry_unknown)

    def _input_checkpoint(self, step, binding):
        return {"guarded_turn": self.id, "step": step, **binding}

    def trace_input_delivery(self, db, attempt, *, limit):
        """Verify the original scoped inbox receipt without returning its text or digest."""
        from wairu.sessions.swarm_continuations import member_ref

        step, generation, binding = attempt["step"], attempt["worker_generation"], attempt["guarded_input"]
        if not self._valid_input(step, binding):
            raise ValueError("Invalid worker input receipt")
        actual, instructions = self._read_input(db, step, binding)
        if actual != binding:
            raise ValueError("The bound worker input changed")
        checkpoint = self._input_checkpoint(step, binding)
        verified = []
        for message in instructions[:limit]:
            sequence = message["sequence"]
            row = db.execute(
                "SELECT delivered,checkpoint FROM swarm_deliveries WHERE message=? AND generation=?",
                (sequence, generation),
            ).fetchone()
            if row is None or row["delivered"] not in (0, 1):
                raise ValueError("The bound worker delivery is unavailable")
            saved = json.loads(row["checkpoint"])
            budget_denied = saved.pop("budget_denied", False)
            if saved != checkpoint or (budget_denied and row["delivered"]):
                raise ValueError("The bound worker delivery differs from its request")
            item = {
                "sequence": sequence, "queued_generation": message["generation"], "attempt_generation": generation,
                "state": "delivered" if row["delivered"] else "budget_denied" if budget_denied else "unconfirmed",
            }
            if source := message.get("source"):
                sender, sender_generation = source["member"], source["generation"]
                if type(sender) is not int or not 1 <= sender <= 128 or type(sender_generation) is not int or sender_generation < 1:
                    raise ValueError("Invalid bound peer sender")
                item["source"] = {"kind": "peer", "member": sender, "generation": sender_generation}
                if cross := source.get("batch_id"):
                    member_ref(f"{cross}/{sender}")
                    member_ref(source["worker_id"])
                    item["source"].update(batch_id=cross, worker_id=source["worker_id"])
            verified.append(item)
        omitted = len(instructions) - len(verified)
        return {"status": "verified", "entries": verified, **({"omitted": omitted} if omitted else {})}

    def _reserve_input(self, db, step, binding):
        if not self._valid_input(step, binding):
            raise ValueError("Invalid recorded worker instruction binding")
        if self.synthesis_phase(step) == "checked_draft_summary":
            return
        frozen = self._step_inputs.get(step)
        if frozen is not None and frozen != binding:
            raise ValueError("The guarded worker's steering input changed")
        if frozen is None and not self._wake_step(step):
            current = next_queued_message(db, self.worker.batch, self.worker.member)
            if binding.get("sequence") != (current["seq"] if current else None):
                raise SteeringAdvanced("The worker inbox changed before model admission")
        if not binding:
            return
        actual, instructions = self._read_input(db, step, binding)
        checkpoint = self._input_checkpoint(step, binding)
        if actual != binding:
            raise UnsettledTurn("worker_input_changed", "The guarded worker instruction belongs to another step")
        for instruction in instructions:
            sequence = instruction["sequence"]
            if withdrawal_generation(db, sequence) is not None:
                raise QueuedInstructionWithdrawn
            previous = db.execute(
                "SELECT checkpoint,delivered FROM swarm_deliveries WHERE message=?", (sequence,),
            )
            for row in previous:
                saved = json.loads(row["checkpoint"])
                saved.pop("budget_denied", None)
                if row["delivered"] or saved != checkpoint:
                    raise UnsettledTurn("worker_input_changed", "The guarded worker instruction belongs to another step")
            db.execute(
                """INSERT INTO swarm_deliveries(message,generation,checkpoint) VALUES(?,?,?)
                   ON CONFLICT(message,generation) DO UPDATE SET checkpoint=excluded.checkpoint
                   WHERE json_extract(swarm_deliveries.checkpoint,'$.budget_denied')=1""",
                (sequence, self.worker.generation, json.dumps(checkpoint)),
            )

    def _confirm_input(self, db, attempt, query):
        binding = attempt.get("guarded_input")
        if not binding:
            return
        step = attempt["step"]
        actual, instructions = self._read_input(db, step, binding)
        if actual != binding:
            raise UnsettledTurn("worker_input_changed", "The guarded reply cannot acknowledge a changed instruction receipt")
        checkpoint = self._input_checkpoint(step, binding)
        for instruction in instructions:
            target = (instruction["sequence"], attempt["worker_generation"])
            row = db.execute(
                "SELECT checkpoint FROM swarm_deliveries WHERE message=? AND generation=? AND delivered=0", target,
            ).fetchone()
            if row is None or json.loads(row["checkpoint"]) != checkpoint:
                raise UnsettledTurn("worker_input_changed", "The guarded reply lost its instruction receipt")
            db.execute("UPDATE swarm_deliveries SET delivered=1 WHERE message=? AND generation=?", target)
        if query is not None:
            from wairu.sessions.swarm_history_inputs import record_input_occurrences

            record_input_occurrences(db, self.worker.session, self.id, attempt, instructions, query)

    def note_budget_denied(self):
        attempt = self.provider_attempt
        binding = attempt.get("guarded_input")
        if not binding:
            return
        with self.journal.transaction(write=True) as db:
            self.worker.require_current(db)
            if self._has_charge(db, attempt):
                return
            sequences = binding["sequences"] if "sequences" in binding else [binding["sequence"]]
            db.executemany(
                """UPDATE swarm_deliveries SET checkpoint=json_set(checkpoint,'$.budget_denied',1)
                   WHERE message=? AND generation=? AND delivered=0
                   AND json_extract(checkpoint,'$.guarded_turn')=? AND json_extract(checkpoint,'$.step')=?
                   AND json_extract(checkpoint,'$.digest')=?""",
                [(sequence, attempt["worker_generation"], self.id, attempt["step"], binding["digest"])
                 for sequence in sequences],
            )

    def _candidate_charges(self, key):
        return self.pool.attempt_ids(key) if self.pool else [key]

    def provider_no_send_source(self, db=None) -> str | None:
        attempt = self.provider_attempt
        if not attempt or attempt["step"] != self.inflight:
            return None
        from wairu.sessions.swarm_scheduling import worker_request_waited_without_dispatch

        worker = self.worker

        def check(reader):
            if self.pool_input_refusals and worker.guarded and not self._has_charge(reader, attempt):
                return "pool_input_refusal"
            if not attempt.get("capacity_queue") or (worker.guarded and self._has_charge(reader, attempt)):
                return None
            waited = worker_request_waited_without_dispatch(
                reader, self.workspace, worker.batch, attempt["worker_generation"], worker.member,
                self.id, attempt["sequence"],
            )
            return "capacity_queue" if waited else None

        if db is None:
            with self.journal.transaction() as reader:
                return check(reader)
        return check(db)

    def _has_charge(self, db, attempt):
        charges = self._candidate_charges(attempt["completion"]["key"])
        return BudgetLedger(self.journal, self.workspace).has_admission(db, self.budget_id, charges)

    def _budget_wait_attempt(self, body):
        attempt = self.provider_attempt
        denial = body.get("budget_denial")
        if (not self.worker.guarded or not attempt or self.inflight != attempt["step"]
                or type(body.get("attempt_sequence")) is not int or body["attempt_sequence"] != attempt["sequence"]
                or not valid_budget_denial(denial) or denial["scope"] != "workspace"):
            raise ValueError("Budget wait must describe the exact pending worker request")
        return attempt

    async def budget_wait_for(self, error):
        if self.worker.workflow_review_file is None or not self.worker.guarded:
            return None
        denial, attempt = budget_denial(error), self.provider_attempt
        if not denial or denial["scope"] != "workspace" or not attempt or self.inflight != attempt["step"]:
            return None

        def unsent():
            with self.journal.transaction() as db:
                return not self._has_charge(db, attempt)

        if await asyncio.to_thread(unsent):
            return WorkerBudgetWait(attempt["sequence"], denial)
        return None

    def spend_owner(self, attempt: str) -> str:
        return self.spend_owner_for_completion(self._spend_keys[attempt])

    def spend_owner_for_completion(self, key: str) -> str:
        return self.worker.owner(self._attempt_generations[key])

    def _may_retry_unknown(self, db, attempt):
        worker = self.worker
        if not worker.retry_unknown or self.has_stored_response(db):
            return False
        root = worker.nested_parent["root_batch"] if worker.nested_parent else worker.batch
        workflow_member = worker.member if worker.workflow_review_file is not None else None
        recovered = parent_retry_admission(db, worker.workspace, worker.parent, root, workflow_member=workflow_member)
        if recovered is None:
            if worker.attached_retry or workflow_member is not None:
                raise JournalConflict("The original parent retry is unavailable")
            admission = _scope(db, worker.workspace, worker.parent, worker.batch, require_steering=False)
            if "retry_unknown_members" in admission:
                earlier = attempt.get("worker_generation")
                return (admission["generation"] == worker.generation and member_can_retry_unknown(admission, worker.member)
                        and type(earlier) is int and earlier < worker.generation)
            return True
        admission, cutoff = recovered
        if (workflow_member is not None or "owner_recovery" in admission) and (
            worker.batch != root or worker.generation != admission["generation"] or worker.member not in admission["ordinals"]
        ):
            return False
        if "retry_unknown_members" in admission:
            earlier = attempt.get("worker_generation")
            if type(earlier) is not int or earlier >= worker.generation:
                return False
        original = db.execute(
            "SELECT rowid FROM events WHERE stream=? AND seq=? AND kind='attempt.started'",
            (self.id, attempt["sequence"]),
        ).fetchone()
        if original is None:
            raise JournalConflict("The worker attempt has no matching opening receipt")
        return member_can_retry_unknown(admission, worker.member) and original["rowid"] < cutoff

    def _supports_retry_timeout(self, value) -> bool:
        return (
            not (self.worker.engine or self.worker.guarded)
            and type(value) is int and 0 < value <= 2**31 - 1
        )

    def _admitted_retry_timeout(self, db, attempt):
        row = db.execute(
            """SELECT json_extract(body,'$.retry_read_timeout.seconds') AS seconds
               FROM events WHERE stream=? AND kind='batch.resumed'
                 AND json_extract(body,'$.generation')<=?
                 AND json_extract(body,'$.retry_read_timeout.member')=?
                 AND json_extract(body,'$.retry_read_timeout.turn_id')=?
                 AND json_extract(body,'$.retry_read_timeout.attempt_sequence')=?
               ORDER BY seq DESC LIMIT 1""",
            (self.worker.batch, self.worker.generation, self.worker.member, self.id, attempt["sequence"]),
        ).fetchone()
        return row["seconds"] if row else None

    def darwin_retry_without_owner_in(self, db, attempt) -> str | None:
        """Use the same no-send evidence for recovery inspection and dispatch."""
        source = self.provider_no_send_source(db)
        if source == "pool_input_refusal":
            return "attempt.undispatched_retry"
        if source == "capacity_queue":
            return "attempt.capacity_retry"
        if self.worker.guarded and not self._has_charge(db, attempt):
            return "attempt.undispatched_retry"
        return None

    async def retry_darwin_phase(self) -> None:
        attempt = self.provider_attempt
        if not attempt or not attempt.get("darwin_dispatch_sha256"):
            return

        def authority(db):
            if self.pending_openrouter_reply_in(db):
                return None
            if kind := self.darwin_retry_without_owner_in(db, attempt):
                return kind
            worker = self.worker
            if attempt["worker_generation"] < worker.generation and self._may_retry_unknown(db, attempt):
                admission = _scope(db, worker.workspace, worker.parent, worker.batch, require_steering=False)
                if (admission["generation"] == worker.generation and member_can_retry_unknown(admission, worker.member)
                        and worker.member in admission.get("ordinals", ())):
                    return "attempt.owner_retry"
            return None

        def observe():
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                return authority(db)

        if (kind := await asyncio.to_thread(observe)) is None:
            return

        def fence(db):
            if authority(db) != kind:
                raise JournalConflict("The Darwin phase retry no longer has its original authority")

        await self.add(
            kind, str(self.tail), step=attempt["step"], attempt_sequence=attempt["sequence"],
            observed_sequence=self.tail, before_insert=fence,
            **({"retry_generation": self.worker.generation} if kind == "attempt.owner_retry" else {}),
        )

    def pending_openrouter_reply_in(self, db) -> str | None:
        if self.managed_budget_route is None or not (attempt := self.recoverable_provider_attempt):
            return None
        key = attempt["completion"]["key"]
        ledger = BudgetLedger(self.journal, self.workspace)
        return ledger.openrouter_native_completion_state_in(db, self.budget_id, self.spend_owner(key), key)

    def supports_buffered_retry(self) -> bool:
        worker = self.worker
        return (
            worker.engine is None and not (worker.guarded or worker.native_stream)
            and isinstance(worker.route, MemberRoute) and worker.route.destination_revision is not None
        )

    def allows_required_read_tool(self, rounds: int) -> bool:
        worker = self.worker
        return (
            rounds >= 2 and self.supports_buffered_retry()
            and worker.checkout is None and not worker.tool_schema and bool(worker.required_reads)
            and all("committed_source" not in row for row in worker.required_reads)
        )

    def allows_required_read_page_defaults(self) -> bool:
        worker = self.worker
        return (worker.engine is None and worker.checkout is None and bool(worker.required_reads)
                and all("committed_source" not in row for row in worker.required_reads))

    def allows_required_read_opening(self, rounds: int) -> bool:
        return (
            self.iteration == 0 and (self.worker.finding_policy or {}).get("require_opening_read") is True
            and self.allows_required_read_tool(rounds)
        )

    def allows_required_read_batch_opening(self, rounds: int) -> bool:
        from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT

        return (2 <= len(self.worker.required_reads) <= READ_FILE_RANGES_LIMIT
                and self.allows_required_read_opening(rounds))

    def buffered_retry_scope(self, failure) -> bool:
        """Check the opening policy and the replayable, unsettled request."""
        attempt = self.provider_attempt or {}
        completion = attempt.get("completion")
        return (
            self.opened.get("worker_retry_buffered_once") is True and self.provider_retry_eligible
            and completion is not None and not (completion.get("stream") or completion.get("spend"))
            and attempt.get("owner_retry_sequence") is None and buffered_retry_failure(failure)
            and not any(retry.get("source") == "buffered_transport" for retry in self.provider_retries.values())
        )

    async def authorize_buffered_retry(self, observed_sequence: int, failure: dict) -> None:
        if observed_sequence != self.tail or not self.buffered_retry_scope(failure):
            raise JournalConflict("The buffered request changed before its retry")
        attempt = self.provider_attempt
        await self.add(
            "attempt.buffered_retry", str(observed_sequence), step=attempt["step"],
            attempt_sequence=attempt["sequence"], replay_pin=attempt["replay_pin"],
            observed_sequence=observed_sequence, failure=failure,
        )

    def buffered_unsent_route(self, attempt):
        if self.opened.get("worker_retry_unsent_once") is True and self.supports_buffered_retry():
            return self.worker.route
        return None

    async def retry_unanswered(self) -> None:
        if await self.authorize_buffered_unsent_retry(self.tail):
            return
        attempt = self.provider_attempt

        def retry_kind():
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                no_charge = self.worker.guarded and not self._has_charge(db, attempt)
                if self.lite_pool_input_refusals and no_charge:
                    return "attempt.undispatched_retry", None
                if self._may_retry_unknown(db, attempt):
                    return "attempt.owner_retry", self._admitted_retry_timeout(db, attempt)
                if no_charge:
                    return "attempt.undispatched_retry", None
            return None, None

        kind, timeout = await asyncio.to_thread(retry_kind)
        if kind is None:
            return

        def fence(db):
            if kind == "attempt.owner_retry" and not self._may_retry_unknown(db, attempt):
                raise JournalConflict("The parent retry does not authorize this worker attempt")
            if kind == "attempt.owner_retry" and timeout != self._admitted_retry_timeout(db, attempt):
                raise JournalConflict("The admitted worker read timeout changed")
            if kind == "attempt.undispatched_retry" and self._has_charge(db, attempt):
                raise JournalConflict("The original worker attempt already has a spending receipt")

        await self.add(
            kind, str(self.tail), step=attempt["step"], attempt_sequence=attempt["sequence"],
            replay_pin=attempt["replay_pin"], observed_sequence=self.tail, before_insert=fence,
            **({"http_read_timeout": timeout} if timeout is not None else {}),
        )

    async def attach_pending_retry_timeout(self) -> None:
        attempt, pending = self.recoverable_provider_attempt, self.pending_provider_retry
        if not attempt or not pending or pending.get("source") is not None or not self.worker.retry_unknown:
            return

        def lookup():
            with self.journal.transaction() as db:
                return self._admitted_retry_timeout(db, attempt)

        if (timeout := await asyncio.to_thread(lookup)) is not None:
            def fence(db):
                if (not self._may_retry_unknown(db, attempt) or timeout != self._admitted_retry_timeout(db, attempt)):
                    raise JournalConflict("The pending retry no longer owns its HTTP read timeout")

            if "http_read_timeout" not in pending:
                await self.add(
                    "attempt.retry_transport", str(pending["sequence"]), retry_sequence=pending["sequence"],
                    observed_sequence=self.tail, http_read_timeout=timeout, before_insert=fence,
                )
            elif pending["http_read_timeout"] != timeout:
                raise JournalConflict("The pending retry already has a different read timeout")

    def check_spend(self, ledger, spend, *, db=None) -> None:
        from wairu.sessions.spending import coding_charge_options

        owner = self.spend_owner(spend["attempt"])
        if self.pool is None and spend["model"] != self.worker.route.model:
            raise ValueError("The settled model differs from the recorded route")
        usage = {field: spend[field] for field in ("prompt_tokens", "completion_tokens")}
        options = coding_charge_options(self, spend)
        if db is None:
            ledger.require_settled(self.budget_id, owner, spend["attempt"], spend["model"], usage, **options)
        else:
            ledger.check_settled(db, self.budget_id, owner, spend["attempt"], spend["model"], usage, **options)

    _USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "provider", "model", "reported_model",
                     "configured_instance", "adapter_provider", "assistant_message_id")

    @classmethod
    def usage_record(cls, usage, model_usage=None):
        record = {field: getattr(usage, field) for field in cls._USAGE_FIELDS}
        if model_usage and model_usage["source"] == "provider-reported":
            fields = model_usage["fields"]
            prompt, completion = fields["prompt_tokens"], fields["completion_tokens"]
            record.update(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)
        return record

    def delivery(self, completion, spend, observations, *, recovered, session=None):
        attempt = self.provider_attempt
        query = None
        if (attempt.get("guarded_input") and completion and session and len(session.messages) >= 2
                and session.messages[-1].id == completion.assistant.id):
            preceding = session.messages[-2]
            if preceding.role == "user" and isinstance(preceding.content, str):
                query = preceding

        def confirm(db):
            if self.worker.guarded:
                ledger = BudgetLedger(self.journal, self.workspace)
                self.check_spend(ledger, spend, db=db)
            confirm_recorded_reads(
                db, self.worker, attempt["observe_results"], completion, spend["attempt"] if spend else None, observations,
                request_generation=attempt["worker_generation"], recovered=recovered, turn=self,
            )
            self._confirm_input(db, attempt, query)

        return confirm

    def feedback(self, step, request, results, messages, *, observe):
        feedback = [
            message.model_copy(update={"id": uuid5(NAMESPACE_URL, f"wairu:{self.id}:{step}:{message.tool_call_id}").hex})
            for message in messages[1:]
        ]
        if not observe:
            return [messages[0], *feedback], {}
        for retry in (True, False):
            try:
                pending = prepare_reads(self.worker, self.worker.session, request, results, feedback,
                                        guarded=True, reader_tools=observe,
                                        checkout=self.worker.checkout if (
                                            "worker_read_archive_through" in self.opened
                                            or (self.worker.engine or {}).get("observe_source_reads")
                                        ) else None)
                return [messages[0], *feedback], pending
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
                if not retry:
                    raise UnsettledTurn(WORKER_FEEDBACK_PENDING, "The journal was busy admitting saved read feedback") from exc
                # The failed transaction is closed. Retry the same read results
                # and feedback IDs before admitting another provider request.
