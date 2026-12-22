"""Durable receipts for one operator-authorized batch of local review workers."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections import deque
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.coding_receipts import WORKER_REPEATABLE_READS
from wairu.sessions.context_retry_evidence import saved_context_stop
from wairu.sessions.deferred_tools import FIND_TOOLS
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    JournalWriter,
    SessionJournal,
    _is_contention,
    contract_digest,
    drain_write,
)
from wairu.sessions.saved_text_reads import SAVED_TEXT_READ_TOOL, worker_saved_text_enabled
from wairu.sessions.pool_input import FOCUSED_EDIT_WORKER_TURN_VERSION, READ_STALL_FINDINGS_WORKER_TURN_VERSION
from wairu.sessions.spending import BUDGET_ADMISSION_BUSY, BudgetLedger, valid_budget_denial
from wairu.sessions.swarm_completed_members import (
    close_member_completions_in,
    discard_member_completions_in,
    is_foreground_swarm_effect,
    keeps_member_completions,
    require_published_completions_in,
    retain_completed_member_in,
    retained_member_positions_in,
    validate_member_result_in,
)
from wairu.sessions.swarm_continuations import claim_sources, continuation_records, member_ref, successors
from wairu.sessions.swarm_control import (
    dispatch_hold_in,
    ensure_stop_table,
    member_stops,
    member_stops_in,
    read_dispatch_control,
)
from wairu.sessions.swarm_inbox import (
    enable_inbox,
    message_receipts,
    outgoing_peer_receipts,
    restart_operator_input_pins,
    restart_operator_inputs_in,
)
from wairu.sessions.swarm_index import INDEX_READER, MOUNTED_SEARCH_PROOF, reviewed_index
from wairu.sessions.swarm_nested import (
    nested_binding,
    nested_parent_start,
    require_nested_message_target,
)
from wairu.sessions.swarm_member_limits import check_member_timeout
from wairu.sessions.swarm_evidence import valid_read_evidence
from wairu.sessions.swarm_findings import findings_pass, member_finding_policy, valid_finding_report
from wairu.sessions.swarm_history import public_fork_history
from wairu.sessions.swarm_memory import owner_swarm_feedback, validate_member_memory
from wairu.sessions.swarm_parent import recorded_swarm_result, require_parent_effect
from wairu.sessions.swarm_peer_groups import (
    PEER_BROADCAST_VERSION,
    bind_peer_broadcast,
    bind_peer_group,
    peer_group_active,
)
from wairu.sessions.swarm_peer_wakes import (
    BUFFERED_WAKE_TOOLS,
    GUARDED_WAKE_TOOLS,
    require_wake_tools_on_resume,
)
from wairu.sessions.swarm_peers import enable_peers, peer_grant, peer_revoked
from wairu.sessions.swarm_presets import manifest_worker_profiles
from wairu.sessions.swarm_darwin import RETRY_OMIT_CONFIRMED_READS, member_engine, validate_member_engines
from wairu.sessions.swarm_read_redirect import unapplied_anchor_rejection
from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY
from wairu.sessions.swarm_reads import read_counts
from wairu.sessions.swarm_search_archive import READ_WORKER_SEARCH
from wairu.sessions.swarm_retry import (
    SAVED_ACCOUNTING_REPLY,
    SAVED_ARGUMENT_REPAIR,
    SAVED_CAPACITY_REQUEST,
    SAVED_CONTEXT_PREFLIGHT,
    SAVED_CONTEXT_STOP,
    SAVED_DARWIN_PHASE,
    SAVED_DARWIN_TURN,
    SAVED_PROVIDER_RETRY,
    SAVED_OPENAI_RESPONSE,
    SAVED_DRAFT_CHECK,
    SAVED_DRAFT_FEEDBACK,
    SAVED_DRAFT_REPAIR,
    SAVED_FINDING_CHECK,
    SAVED_FOCUSED_EDIT_REMINDER,
    SAVED_READ_CHECK,
    SAVED_READ_FEEDBACK,
    SAVED_SYNTHESIS,
    SAVED_TOOL_REQUEST,
    SAVED_WORKER_COMPACTION,
    SAVED_WORKER_OPENING,
    SAVED_WORKER_TURN,
    SAVED_WORKTREE_FEEDBACK,
    WORKER_ACCOUNTING_PENDING,
    WORKER_BUDGET_WAIT,
    WORKER_DRAFT_SNAPSHOT_CHANGED,
    WORKER_RESTART_CHECKOUT_CHANGED,
    WORKER_RETRY_SOURCE_CHANGED,
    admit_retry,
    can_refresh_writer_restart,
    resumed_fresh_members,
    select_retry_members,
    settled_context_stop,
    supersede_queued_retries,
    validate_owner_recovery,
    validate_unknown_retry_members,
    worker_retry_timeout,
)
from wairu.sessions.swarm_roles import manifest_roles, public_role
from wairu.sessions.swarm_routes import SWARM_POOL_VERSION, MemberRoute, manifest_routes, pinned_route
from wairu.sessions.swarm_scheduling import RouteScheduler, refused_worker_dispatches_in
from wairu.sessions.swarm_streams import (
    BUFFERED_WORKER_CHECKPOINT,
    GUARDED_PEER_EFFECTS,
    GUARDED_WAKE_INPUTS,
    GUARDED_WORKER_INPUTS,
    GUARDED_WORKER_TRANSPORT,
    OPERATOR_WORKER_STREAM,
    RecordedWorker,
)
from wairu.sessions.swarm_submissions import admitted_draft_check, bound_verifications, operator_admission
from wairu.sessions.swarm_wake import admit_wake, public_wake_ancestry, require_wake_ancestry
from wairu.sessions.swarm_worktrees import (
    WorkerCheckout,
    deferred_worktree_members,
    recorded_worktree_restart,
    require_settled_writer_effects,
    writer_origin_has_turn,
    member_worktrees,
    required_edit_baseline,
    required_edit_members,
    reserve_worktrees,
    validate_required_edit_result,
    worker_settlement,
    worktree_progress,
)
from wairu.sessions.tool_outcomes import TOOL_REJECTED

if TYPE_CHECKING:
    from wairu.subagents import SubagentResult


class SwarmReceipts(JournalWriter):
    def __init__(
        self, journal: SessionJournal, workspace: str, parent: str, batch: str | None = None,
        *, goal_at: int | None = None, on_receipt=None,
    ) -> None:
        super().__init__(journal, workspace, parent, "swarm", batch)
        self.generation = 1
        self.goal_at = goal_at
        self._on_receipt = on_receipt
        self._member_starts: deque[tuple[dict, asyncio.Future[None]]] = deque()

    async def record(
        self, command: str, kind: str, body: dict[str, Any], *, retry_request=None,
    ) -> None:
        claim = None
        worktrees = []
        verifications = {}
        selected_check = None
        if kind == "batch.opened":
            if "member_timeout_seconds" in body:
                check_member_timeout(body["member_timeout_seconds"])
            reviewed_index(body)
            packets = manifest_roles(body)
            worktrees = member_worktrees(body)
            routes = manifest_routes(body)
            validate_member_engines(body, worktrees, routes)
            continued = len(continuation_records(body))
            profiles = manifest_worker_profiles(body, routes, packets, continued)
            validate_member_memory(body, profiles, packets, continued=continued, workspace=self.workspace)
            if "worker_transport" in body and (
                body["worker_transport"] != GUARDED_WORKER_TRANSPORT or not body.get("budget_id")
                or body.get("route_schedule") != 1 or body.get("member_control") != 1
                or not routes or not all(pinned_route(route) for route in routes)
            ):
                raise ValueError("Invalid scheduled guarded worker manifest")
            if (body.get("version") == SWARM_POOL_VERSION or "pool_binding" in body) and not body.get("worker_transport"):
                raise ValueError("Worker pools require guarded streaming")
            if "guarded_inputs" in body and (
                body.get("worker_transport") != GUARDED_WORKER_TRANSPORT or body.get("steering") != 1
                or body["guarded_inputs"] != GUARDED_WORKER_INPUTS
            ):
                raise ValueError("Invalid guarded worker steering admission")
            if body.get("worker_transport") and body.get("steering") and "guarded_inputs" not in body:
                raise ValueError("Guarded worker steering requires an input binding")
            operator = operator_admission(body, self.workspace) or {}
            verifications = bound_verifications(operator)
            selected_check = operator.get("resume_draft_check")
            _buffered_checkpoint(body)
            _worker_compaction(body)
            _nested_binding(body)
            _guarded_peer_protocol(body)
            _guarded_wake_protocol(body)
            _wake_tool_protocol(body)
        if kind == "batch.opened" and continuation_records(body):
            claim = partial(
                claim_sources,
                destination=self.id,
                workspace=self.workspace,
                parent=self.parent,
                sources=body["continuations"],
                effect=body.get("parent_effect"),
                engines=body.get("member_engines"),
                keep_engine="partial_draft" in body.get("operator_submission", {}),
            )

        def admit(db):
            if kind == "member.result":
                opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (self.id,)).fetchone()
                validate_member_result_in(db, self, json.loads(opening["body"]), body)
                discard_member_completions_in(db, self.id, self.generation, body["ordinal"])
            if kind == "batch.closed":
                close_member_completions_in(db, self, body["state"])
            if kind == "batch.opened" and (
                verifications or body.get("fresh_draft_checks") or body.get("continued_draft_checks")
            ):
                from wairu.sessions.worktree_verifiers import continue_profile_draft_pin, require_draft_verifier

                for position, pin in body.get("fresh_draft_checks", {}).items():
                    require_draft_verifier(db, self.journal, worktrees[int(position) - 1], pin)

                for position, pin in body.get("continued_draft_checks", {}).items():
                    i = int(position) - 1
                    binding = worktrees[i]
                    require_draft_verifier(db, self.journal, binding, pin)
                    if selected_check is not None or body.get("foreground_draft_checks") is True:
                        # The explicit foreground selection is checked against its parent grant below.
                        continue
                    batch, ordinal = member_ref(body["continuations"][i]["source_id"])
                    prior = db.execute(
                        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                           WHERE s.id=? AND s.workspace=? AND s.category='swarm' AND e.kind='batch.opened'""",
                        (batch, self.workspace),
                    ).fetchone()
                    source = admitted_draft_check(json.loads(prior["body"]), ordinal) if prior else None
                    if continue_profile_draft_pin(source, binding) != pin:
                        raise ValueError("The continued draft check differs from the source writer's check")

                for position, check in verifications.items():
                    i = int(position) - 1
                    pin = check["verification"]
                    require_draft_verifier(db, self.journal, worktrees[i], pin)
                    if seal := check.get("draft_failure"):
                        from wairu.sessions.swarm_draft_checks import read_failed_draft_in

                        publisher = member_ref(body["continuations"][i]["source_id"])
                        read_failed_draft_in(db, self.workspace, seal, pin, publisher=publisher)
            if kind == "batch.opened" and "parent_effect" in body:
                require_parent_effect(db, self, body["parent_effect"], opened=body)
            if kind == "batch.opened" and "spec_board" in body:
                from wairu.spec_board import offer_spec_board_launch

                if "board_tasks" not in body.get("parent_effect", {}):
                    raise ValueError("Spec board offers require an approved native parent")
                offer_spec_board_launch(self.journal, db, self.workspace, body["spec_board"], body, worktrees)
            if kind == "batch.opened" and body.get("operator_submission", {}).get("version") == 2:
                from wairu.sessions.tower_missions import require_launch_admission

                require_launch_admission(db, self.id, body["operator_submission"])
            if kind == "batch.opened" and (binding := body.get("operator_submission", {}).get("spec_board")):
                from wairu.spec_board import require_spec_board_launch

                require_spec_board_launch(db, self.workspace, binding, body, worktrees)
            if kind == "batch.resumed" or (kind == "batch.closed" and body.get("coding_result") is not None):
                opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (self.id,)).fetchone()
                manifest = json.loads(opening["body"]) if opening else {}
                effect = manifest.get("parent_effect") or {}
                if kind == "batch.closed" and manifest.get("member_memory"):
                    projection = body["coding_result"]
                    if projection != owner_swarm_feedback(projection):
                        raise ValueError("The parent result exposes an owner-only Swarm.")
                if kind == "batch.resumed":
                    validate_unknown_retry_members(body, manifest)
                    worker_retry_timeout(body, manifest)
                    deferred_worktree_members(manifest, body)
                    if "owner_recovery" in body:
                        require_parent_effect(db, self, validate_owner_recovery(body, manifest), opened=manifest)
                    fresh = resumed_fresh_members(body, manifest.get("worker_checkpoint", {}).get("version"),
                                                  guarded=manifest.get("worker_transport") == GUARDED_WORKER_TRANSPORT)
                    bindings = member_worktrees(manifest) if fresh else ()
                    restart = recorded_worktree_restart(manifest, {**body, "generation": self.generation}, bindings)
                    if restart:
                        _require_writer_restart_in(db, self, restart)
                        _install_checkpoint_resume_guard(db)
                    elif bindings and any(bindings[ordinal - 1] for ordinal in fresh):
                        raise ValueError("Writable members must recover their original recorded effects")
                    if "restart_members" in body:
                        _install_checkpoint_resume_guard(db)
                if kind == "batch.resumed" and "wake_ancestry" in manifest:
                    if body.get("wake_ancestry") != manifest["wake_ancestry"]:
                        raise ValueError("Wake recovery requires the original review ancestry")
                    require_wake_ancestry(db, self, manifest)
                if kind == "batch.resumed" and (manifest.get("operator_submission") or {}).get("tower"):
                    if any(body.get(key) != manifest.get(key) for key in ("peer_messages", "guarded_peer_effects")):
                        raise ValueError("A resumed Tower wave requires the original peer grant")
                if "workflow" in effect:
                    require_parent_effect(db, self, effect, opened=manifest)
                    if kind == "batch.resumed" and body.get("retry_unknown"):
                        from wairu.sessions.workflow_parent import require_workflow_review_retry

                        require_workflow_review_retry(db, self, effect, self.generation - 1, body["ordinals"])
                elif "darwin_invocation" in effect:
                    require_parent_effect(db, self, effect, opened=manifest)
                elif "goal" in effect:
                    require_parent_effect(db, self, effect, opened=manifest if kind == "batch.resumed" else None)
                    if kind == "batch.resumed" and "goal_deadline" in manifest and (
                        body["generation_deadline"] > manifest["goal_deadline"]
                    ):
                        raise ValueError("A resumed goal worker cannot extend its deadline")
                elif "root_batch" in effect and kind == "batch.resumed":
                    nested_parent_start(
                        db, self, effect, manifest, current=True, retry_unknown=body.get("retry_unknown", False),
                    )
                elif effect and retry_request is not None:
                    if retry_request.get("coding_turn") != effect["turn"]:
                        raise ValueError("Retry belongs to a different recorded coding turn")
                    require_parent_effect(db, self, effect, opened=manifest)
                if kind == "batch.closed":
                    supersede_queued_retries(db, self.id)
            if worktrees:
                reserve_worktrees(db, self.id, worktrees, body.get("continuations", []), body,
                                  goal_handoff=body.get("goal_worktree_handoff"),
                                  verifications=verifications,
                                  operator=body.get("operator_submission", {}).get("version") == 4)
            if kind == "batch.opened" and "worker_transport" in body:
                ensure_stop_table(db)
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_guarded_worker_transport BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.worker_transport') IS NOT NULL
                      AND json_extract(body,'$.worker_transport') != coalesce(json_extract(NEW.body,'$.worker_transport'),''))
                    BEGIN SELECT RAISE(ABORT,'This batch requires the original guarded worker transport'); END""")
            if kind == "batch.opened" and "worker_checkpoint" in body:
                _install_checkpoint_resume_guard(db)
            if kind == "batch.opened" and "member_timeout_seconds" in body:
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_member_timeout BEFORE INSERT ON events
                    WHEN NEW.kind IN ('batch.resumed','member.started') AND EXISTS(
                      SELECT 1 FROM events WHERE stream=NEW.stream AND kind='batch.opened'
                      AND json_extract(body,'$.member_timeout_seconds') IS NOT NULL AND
                      (CASE NEW.kind WHEN 'batch.resumed' THEN
                        json_extract(body,'$.member_timeout_seconds') IS NOT json_extract(NEW.body,'$.member_timeout_seconds')
                       ELSE coalesce(json_type(NEW.body,'$.deadline'),'') NOT IN ('real','integer') END))
                    BEGIN SELECT RAISE(ABORT,'This batch requires recorded reviewer deadlines'); END""")
            if kind == "batch.opened" and "code_index_grant" in body:
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_code_index BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.code_index_grant') IS NOT NULL
                      AND json_extract(body,'$.code_index_grant') IS NOT json_extract(NEW.body,'$.code_index_grant'))
                    BEGIN SELECT RAISE(ABORT,'This batch requires the original code index grant'); END""")
            if kind == "batch.opened" and "worker_compaction_binding" in body:
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_worker_compaction_binding BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.worker_compaction_binding') IS NOT NULL
                      AND json_extract(body,'$.worker_compaction_binding') IS NOT json_extract(NEW.body,'$.worker_compaction_binding'))
                    BEGIN SELECT RAISE(ABORT,'This batch requires the recorded worker compaction binding'); END""")
            if kind == "batch.opened" and "nested_binding" in body:
                db.execute("""CREATE INDEX IF NOT EXISTS swarm_nested_by_root
                    ON events(json_extract(body,'$.parent_effect.root_batch')) WHERE kind='batch.opened'""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_nested_review_binding BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.nested_binding') IS NOT NULL
                      AND json_extract(body,'$.nested_binding') IS NOT json_extract(NEW.body,'$.nested_binding'))
                    BEGIN SELECT RAISE(ABORT,'This batch requires the original nested review binding'); END""")
            if kind == "batch.opened" and "pool_binding" in body:
                db.execute("CREATE INDEX IF NOT EXISTS spend_attempts_by_owner ON spend_attempts(budget,owner)")
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_pool_binding BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.pool_binding') IS NOT NULL
                      AND json_extract(body,'$.pool_binding') IS NOT json_extract(NEW.body,'$.pool_binding'))
                    BEGIN SELECT RAISE(ABORT,'This batch requires its original provider pool binding'); END""")
            if kind == "batch.opened" and "peer_group" in body:
                if body.get("steering") != 1:
                    raise ValueError("A peer group requires native steering")
                inherited = body.get("nested_peer_group") and "root_batch" in (body.get("parent_effect") or {})
                bind_peer_group(db, self.workspace, self.parent, body["peer_group"], active=not inherited)
            if kind == "batch.opened" and "task_board" in body:
                from wairu.sessions.swarm_tasks import bind_board

                if body.get("worker_transport") != GUARDED_WORKER_TRANSPORT or not (
                    (body.get("parent_effect") or {}).keys() >= {"batch", "step", "call_id", "turn", "scope_sha256"}
                ) or "root_batch" in body["parent_effect"]:
                    raise ValueError("Task boards require a guarded batch joined to its recorded coding parent")
                bind_board(db, self.workspace, self.parent, body["task_board"])
                db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_task_board BEFORE INSERT ON events
                    WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                      AND kind='batch.opened' AND json_extract(body,'$.task_board')
                          IS NOT json_extract(NEW.body,'$.task_board'))
                    BEGIN SELECT RAISE(ABORT,'This batch requires the original task board'); END""")
            if kind == "batch.opened" and "peer_wake_tools" in body:
                require_wake_tools_on_resume(db)
            if kind == "batch.opened" and _broadcast_protocol(body):
                bind_peer_broadcast(db)
            if kind == "batch.opened" and body.get("steering") == 1:
                enable_inbox(db)
                if "guarded_inputs" in body:
                    db.execute("""CREATE TRIGGER IF NOT EXISTS require_guarded_worker_inputs BEFORE INSERT ON events
                        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                          AND kind='batch.opened' AND json_extract(body,'$.guarded_inputs') IS NOT NULL
                          AND json_extract(body,'$.guarded_inputs') != coalesce(json_extract(NEW.body,'$.guarded_inputs'),0))
                        BEGIN SELECT RAISE(ABORT,'This batch requires the original guarded input binding'); END""")
                if "guarded_peer_effects" in body:
                    db.execute("""CREATE TRIGGER IF NOT EXISTS require_guarded_peer_effects BEFORE INSERT ON events
                        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                          AND kind='batch.opened' AND json_extract(body,'$.guarded_peer_effects') IS NOT NULL
                          AND json_extract(body,'$.guarded_peer_effects') != coalesce(json_extract(NEW.body,'$.guarded_peer_effects'),0))
                        BEGIN SELECT RAISE(ABORT,'This batch requires the original guarded peer binding'); END""")
                if "guarded_wake_inputs" in body:
                    db.execute("""CREATE TRIGGER IF NOT EXISTS require_guarded_wake_inputs BEFORE INSERT ON events
                        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
                          AND kind='batch.opened' AND json_extract(body,'$.guarded_wake_inputs') IS NOT NULL
                          AND json_extract(body,'$.guarded_wake_inputs') IS NOT json_extract(NEW.body,'$.guarded_wake_inputs'))
                        BEGIN SELECT RAISE(ABORT,'This batch requires the original guarded wake inputs'); END""")
                if "peer_messages" in body or (
                    body.get("nested_peers") and "root_batch" not in (body.get("parent_effect") or {})
                ):
                    if "peer_messages" in body and body["peer_messages"] != peer_grant(range(1, len(body["items"]) + 1)):
                        raise ValueError("Invalid peer messaging grant")
                    enable_peers(db)
            if kind == "batch.opened" and "wake_request" in body:
                sources = continuation_records(body)
                if len(sources) != 1 or len(body["items"]) != 1 or body.get("steering") != 1:
                    raise ValueError("A wake requires one verified continuation with a native inbox")
                admit_wake(
                    db, self.journal, self.workspace, self.parent, self.id, body["wake_request"],
                    sources[0], body,
                )
            elif kind == "batch.opened" and "wake_ancestry" in body:
                raise ValueError("Recorded wake ancestry requires a wake request")
            if claim:
                claim(db)
            if kind == "batch.resumed":
                require_published_completions_in(db, self)
                if retry_request is not None:
                    current = read_swarm(self.journal, self.workspace, self.id)
                    select_retry_members(current, body["ordinals"], body["retry_unknown"])
                admit_retry(
                    db, batch=self.id, generation=self.generation, request=retry_request,
                    workspace=self.workspace, parent=self.parent, cursor=self.tail,
                    ordinals=body["ordinals"], retry_unknown=body.get("retry_unknown", False),
                )

        event = {**body, "generation": self.generation}
        sequence = await super().record(
            f"{self.generation}:{command}",
            kind,
            event,
            before_insert=admit if kind in {"batch.opened", "batch.resumed", "member.result", "batch.closed"} else None,
        )
        if self._on_receipt is not None:
            self._on_receipt(self.id, kind, event, sequence)

    def _commit_member_starts(self, events: list[dict], tail: int) -> list[int]:
        sequences = []
        with self.journal.transaction(write=True) as db:
            for event in events:
                sequence = self.journal.append_in_transaction(
                    db, stream=self.id, workspace=self.workspace, parent=self.parent, category=self.category,
                    expected_tail=tail, command=f"{event['generation']}:start-{event['ordinal']}",
                    kind="member.started", body=event,
                )
                sequences.append(sequence)
                tail = max(tail, sequence)
        return sequences

    async def _flush_member_starts(self, limit: int) -> None:
        """Commit a ready prefix under the ordinary stream lock and cursor fence."""
        selected = []
        while self._member_starts and len(selected) < limit:
            event, ready = self._member_starts.popleft()
            if not ready.cancelled():
                selected.append((event, ready))
        try:
            events = [event for event, _ in selected]
            sequences, cancelled = await drain_write(self.journal.run_write(self._commit_member_starts, events, self.tail))
        except Exception as exc:
            for _, ready in selected:
                if not ready.done():
                    ready.set_exception(exc)
            return
        self.tail = max(self.tail, *sequences)
        for (event, ready), sequence in zip(selected, sequences, strict=True):
            try:
                if self._on_receipt is not None:
                    self._on_receipt(self.id, "member.started", event, sequence)
            except Exception as exc:
                if not ready.done():
                    ready.set_exception(exc)
            else:
                if not ready.done():
                    ready.set_result(None)
        if cancelled:
            raise cancelled

    async def _record_grouped_member_start(self, body: dict, limit: int) -> None:
        ready = asyncio.get_running_loop().create_future()
        self._member_starts.append(({**body, "generation": self.generation}, ready))
        try:
            async with self._lock:
                while not ready.done():
                    await self._flush_member_starts(limit)
            ready.result()
        except asyncio.CancelledError:
            if not ready.cancel() and not ready.cancelled():
                ready.exception()
            raise

    async def member_event(self, ordinal: int, result: SubagentResult | None, *, stream_origin=None, deadline=None,
                           start_batch_size: int = 1, retain_completion: bool = False) -> None:
        if result is None:
            body = {"ordinal": ordinal}
            if stream_origin is not None:
                body["stream_origin"] = stream_origin
            if deadline is not None:
                body["deadline"] = deadline
            if start_batch_size > 1:
                await self._record_grouped_member_start(body, start_batch_size)
            else:
                await self.record(f"start-{ordinal}", "member.started", body)
        else:
            body = {"ordinal": ordinal, "result": result.to_dict()}
            retained = retain_completion and result.ok and not (result.cancelled or result.timed_out or result.recovery_state)
            if retained:
                _, cancelled = await drain_write(self.journal.commit_receipt(
                    partial(retain_completed_member_in, receipt=self, body={**body, "generation": self.generation}),
                ))
                if cancelled:
                    raise cancelled
            command = f"result-{ordinal}"
            try:
                await self.record(command, "member.result", body)
            except sqlite3.OperationalError as exc:
                if not retained or not _is_contention(exc):
                    raise
                # The identical command can acknowledge a commit or publish the saved result.
                await self.record(command, "member.result", body)

    def has_member_result(self, ordinal: int, result: SubagentResult) -> bool:
        """Confirm an exact result whose receipt acknowledgement failed."""
        with self.journal.transaction() as db:
            row = db.execute(
                """SELECT e.body FROM events e JOIN streams s ON e.stream=s.id
                   WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?
                     AND e.command=? AND e.kind='member.result'""",
                (self.id, self.workspace, self.parent, self.category, f"{self.generation}:result-{ordinal}"),
            ).fetchone()
        expected = {"ordinal": ordinal, "generation": self.generation, "result": result.to_dict()}
        return row is not None and contract_digest(json.loads(row["body"])) == contract_digest(expected)

    async def reconcile_parent(self, effect, *, generation=None, reviewed_at=None, open_sessions=None, refusals=None):
        """Publish an admitted parent's settled results without a provider request."""
        try:
            with self.claim():
                admitted, sealed = await asyncio.to_thread(
                    recorded_swarm_result, self.journal, self.workspace, self.parent, effect,
                )
                if not admitted or sealed is not None:
                    return sealed
                roster = await asyncio.to_thread(
                    read_swarm, self.journal, self.workspace, self.id, reconcile_stops=True,
                )
                if generation is not None and roster["generation"] != generation:
                    return None
                if reviewed_at is not None and roster["through_seq"] != reviewed_at:
                    raise ValueError("The reviewed Swarm roster changed.")
                if "dispatch_paused_at" not in roster:
                    roster = await self.publish_parent_completions(
                        effect, roster, open_sessions=open_sessions, refusals=refusals, defer_changed_drafts=refusals is not None,
                    )
                return await self.seal_ready_parent(effect, roster)
        except CoordinatorBusy:
            return None

    async def seal_ready_parent(self, effect, roster, *, settled_from=None):
        """Link a terminal roster to its parent while holding the batch lease."""
        if roster.get("coding_result_sealed"):
            return None
        result = swarm_parent_report(roster, {
            "description": roster["description"], "batch_id": self.id, "generation": roster["generation"],
        })
        if result is None:
            return None
        if budget := roster.get("budget_id"):
            ledger = BudgetLedger(self.journal, self.workspace)
            result["budget"] = await asyncio.to_thread(ledger.status, budget)
        if any(member.get("results_audience") == "owner" for member in roster["members"]):
            result = owner_swarm_feedback(result)
        self.tail, self.generation = roster["through_seq"], roster["generation"]
        await self.seal_recovered_parent(effect, result, settled_from=settled_from)
        return result

    async def publish_parent_completions(self, effect, roster, *, open_sessions=None, selection=(), refusals=None,
                                         defer_changed_drafts=False):
        """Publish saved worker results while holding the original batch lease."""
        from wairu.sessions.swarm_offline_settlement import commit_offline_swarm_settlement
        from wairu.sessions.swarm_saved_answers import retain_saved_worker_answers

        self.tail, self.generation = roster["through_seq"], roster["generation"]
        if open_sessions is not None and (
            is_foreground_swarm_effect(effect) or {"workflow", "goal", "root_batch"}.intersection(effect)
        ):
            if await retain_saved_worker_answers(
                self, roster, open_sessions=open_sessions, parent_effect=effect, selection=selection, refusals=refusals,
            ):
                roster = await asyncio.to_thread(read_swarm, self.journal, self.workspace, self.id, reconcile_stops=True)
        members = _retained_for_settlement(roster, selection, refusals)
        if not members:
            return roster
        published = await self.journal.run_write(
            commit_offline_swarm_settlement, self, "open", members, parent_effect=effect,
            deferred_drafts=refusals if defer_changed_drafts else None,
        )
        if not published:
            return roster
        if self._on_receipt is not None:
            for sequence, body in published:
                self._on_receipt(self.id, "member.result", body, sequence)
        return await asyncio.to_thread(read_swarm, self.journal, self.workspace, self.id, reconcile_stops=True)

    async def seal_recovered_parent(self, effect, result, *, settled_from=None) -> None:
        # A previous coordinator can have closed the generation without a parent result.
        state = "completed" if result["ok"] else "partial"

        def verify(db):
            opened = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (self.id,)).fetchone()
            manifest = json.loads(opened["body"])
            require_parent_effect(db, self, effect, opened=manifest if "goal" in effect else None)
            if settled_from is not None and dispatch_hold_in(db, self.id) is not None:
                raise JournalConflict("The Swarm dispatch hold changed. Inspect swarm recovery before settling.")
            if manifest.get("member_memory") and result != owner_swarm_feedback(result):
                raise ValueError("The parent result exposes an owner-only Swarm.")
            close_member_completions_in(db, self, state)
            supersede_queued_retries(db, self.id)

        event = {
            "generation": self.generation,
            "state": state,
            "coding_result": result,
            **({"parent_sealed_from": settled_from} if settled_from is not None else {}),
        }
        sequence = await super().record(f"{self.generation}:parent-seal", "batch.closed", event, before_insert=verify)
        if self._on_receipt is not None:
            self._on_receipt(self.id, "batch.closed", event, sequence)


def unresolved_parent_members(roster):
    # A validated context stop ends the worker's turn even if the provider
    # received and definitively rejected the last request.
    return [member["ordinal"] for member in roster["members"] if (
        member["state"] not in {"completed", "failed", "cancelled", "stop_unconfirmed"}
        or (member["state"] != "stop_unconfirmed"
            and (recovery := (member.get("result") or {}).get("recovery_state"))
            and not (recovery == "context_recovery_stopped" and settled_context_stop(member)))
    )]


def saved_worker_reply(member, generation):
    """A guarded Lite reply which settlement can check in the original store."""
    return (member["state"] == "started" and member.get("generation", 1) == generation
            and "stop_requested_at" not in member and not member.get("engine")
            and (not member.get("worktree") or member.get("draft_check"))
            and bool(member.get("saved_reply_charge_settled") or member.get("saved_card_reply")))


def swarm_parent_report(roster, result, *, allow_pending=False):
    unresolved = unresolved_parent_members(roster)
    if unresolved and not allow_pending:
        return None
    fields = ("ordinal", "id", "agent_id", "item", "role", "requested_route", "source_id", "source_generation",
              "worker_profile")
    members = []
    for member in roster["members"]:
        data = member.get("result")
        if member["state"] == "stop_unconfirmed":
            data = {
                "ok": False, "state": "stop_unconfirmed",
                "summary": "Stopped by operator. The outcome of the earlier worker attempt is unconfirmed.",
            }
        elif data is None and member["state"] in {"queued", "started"}:
            queued = member["state"] == "queued"
            data = {
                "ok": False, "state": "queued" if queued else "unconfirmed",
                "summary": ("The worker had not started when the generation ended." if queued else
                            "The worker started, and its final result is unconfirmed."),
            }
        elif data is None:
            data = {"ok": False, "cancelled": True, "summary": "Cancelled before dispatch."}
        worktree = member.get("worktree")
        members.append({
            **data, **{key: member[key] for key in fields if key in member},
            **({"worktree_assignment": worktree["assignment"]} if worktree else {}),
        })
    parent = {**result, "members": members, "count": len(members),
              "ok": not unresolved and all(member["ok"] for member in members)}
    if unresolved:
        parent["unresolved_members"] = unresolved
    for key in ("remaining_members", "unresolved_attempts"):
        parent.pop(key, None)
    return parent


def _require_unsent_writer_source_stop_in(db, receipt, ordinal, origin, stop):
    latest = db.execute("""
        SELECT s.id AS turn_id, tail.kind, tail.seq, json_extract(tail.body,'$.worker_generation') AS generation
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
        JOIN events tail ON tail.stream=s.id AND tail.seq=s.tail
        WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
          AND json_extract(opening.body,'$.worker.batch')=?
          AND json_extract(opening.body,'$.worker.member')=?
          AND json_extract(opening.body,'$.worker.origin')=?
        ORDER BY json_extract(opening.body,'$.worker.iteration') DESC LIMIT 1
    """, (receipt.workspace, receipt.parent, receipt.id, ordinal, origin)).fetchone()
    if (not latest or latest["kind"] != "attempt.started" or latest["turn_id"] != stop["turn_id"]
            or (latest["generation"], latest["seq"]) != (stop["generation"], stop["attempt_sequence"])):
        raise JournalConflict("The writer's recorded source stop changed before recovery")
    refusals = refused_worker_dispatches_in(db, receipt.workspace, receipt.id, ordinal, stop["turn_id"])
    refusal = refusals.get((stop["generation"], stop["attempt_sequence"]), {})
    if refusal.get("reason") != WORKER_RETRY_SOURCE_CHANGED:
        raise JournalConflict("The writer's provider request is no longer confirmed unsent")


def _require_writer_restart_in(db, receipt, restart):
    ordinal, origin = restart["member"], restart["previous_origin"]
    if any(member == ordinal for _, member in member_stops_in(db, receipt.workspace, receipt.id)):
        raise JournalConflict("The operator stopped this writer")
    prior = db.execute("""SELECT kind, body FROM events WHERE stream=?
        AND ((kind IN ('member.result','member.started') AND json_extract(body,'$.ordinal')=?)
          OR (kind='batch.resumed' AND ? IN (SELECT value FROM json_each(body,'$.ordinals'))))
        ORDER BY seq DESC LIMIT 1""", (receipt.id, ordinal, ordinal)).fetchone()
    if prior is None:
        raise JournalConflict("The writer's recovery admission is missing")
    saved = json.loads(prior["body"])
    if "supersedes_checkpoint" in restart:
        previous = db.execute("""SELECT body FROM events WHERE stream=? AND kind='batch.resumed'
            AND json_extract(body,'$.worktree_restart.member')=? ORDER BY seq DESC LIMIT 1""",
            (receipt.id, ordinal)).fetchone()
        admission = json.loads(previous["body"]) if previous else {}
        old = admission.get("worktree_restart", {})
        if (
            admission.get("generation") != origin or old.get("checkpoint") != restart["supersedes_checkpoint"]
            or old.get("operator_inputs", []) != restart.get("operator_inputs", [])
            or (prior["kind"] == "member.result"
                and saved["result"].get("recovery_state") != WORKER_RESTART_CHECKOUT_CHANGED)
            or (prior["kind"] == "member.started" and saved.get("stream_origin") != origin)
            or writer_origin_has_turn(db, receipt.workspace, receipt.parent, receipt.id, ordinal, origin)
        ):
            raise JournalConflict("Replace the checkout only before the restarted writer opens a turn")
    elif stop := restart.get("unsent_source_stop"):
        if (prior["kind"] != "member.started" or saved.get("stream_origin") != origin
                or saved.get("generation") != stop["generation"]):
            raise JournalConflict("The writer's recorded source stop changed before recovery")
        _require_unsent_writer_source_stop_in(db, receipt, ordinal, origin, stop)
        require_settled_writer_effects(db, receipt, ordinal, origin)
    else:
        start = db.execute("SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
                           (receipt.id, f"{saved['generation']}:start-{ordinal}")).fetchone()
        if (
            prior["kind"] != "member.result" or not start or json.loads(start["body"]).get("stream_origin") != origin
            or saved["result"].get("recovery_state") != WORKER_RETRY_SOURCE_CHANGED
        ):
            raise JournalConflict("The writer's recorded source stop changed before recovery")
        require_settled_writer_effects(db, receipt, ordinal, origin)
    inputs = restart_operator_inputs_in(db, receipt.id, ordinal, receipt.generation)
    if restart_operator_input_pins(inputs) != restart.get("operator_inputs", []):
        raise JournalConflict("The writer's operator instructions changed before recovery")


def _install_checkpoint_resume_guard(db):
    # Extend the checkpoint fence atomically when its protocol changes.
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_buffered_worker_checkpoint_v3 BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
          AND kind='batch.opened' AND json_extract(body,'$.worker_checkpoint.version') IS NOT NULL
          AND json_extract(body,'$.worker_checkpoint.version') IS NOT json_extract(NEW.body,'$.worker_checkpoint')
          AND NOT (json_extract(body,'$.worker_checkpoint.version')=1 AND (
              (json_extract(NEW.body,'$.worker_checkpoint') IS 2
                 AND json_type(NEW.body,'$.restart_members') IS 'array'
                 AND json_array_length(NEW.body,'$.restart_members')>0)
              OR (json_extract(NEW.body,'$.worker_checkpoint') IS 3
                 AND json_type(NEW.body,'$.worktree_restart') IS 'object'))))
        BEGIN SELECT RAISE(ABORT,'This batch requires the recorded buffered worker checkpoint'); END""")
    db.execute("DROP TRIGGER IF EXISTS require_buffered_worker_checkpoint_v2")
    db.execute("DROP TRIGGER IF EXISTS require_buffered_worker_checkpoint")


def _can_settle_saved_stop(member, generation):
    return (member["state"] == "started" and member.get("generation", 1) == generation and "stop_requested_at" not in member
            and (member.get("context_stop") or {}).get("request_not_sent") is True)


def operator_settlement_state(roster: dict) -> str | None:
    """Determine the terminal state from published results and recoverable completions."""
    if roster.get("submission") != "operator" or "dispatch_paused_at" in roster:
        return None
    members = roster["members"]
    if any(
        member["state"] not in {"completed", "failed", "cancelled"} or not (result := member.get("result"))
        or ((recovery := result.get("recovery_state")) and (
            recovery != "context_recovery_stopped" or not (member.get("context_stop") or {}).get("request_not_sent")
        ))
        or result.get("timed_out")
        for member in members
        if not member.get("retained_completion") and not _can_settle_saved_stop(member, roster["generation"])
    ):
        return None
    return "completed" if all(member["state"] == "completed" or member.get("retained_completion")
                              for member in members) else "partial"


def operator_settlement_offer(roster: dict) -> dict | None:
    """Describe the exact roster that a successor can close under the lease."""
    if roster["state"] != "open" or roster.get("submission") != "operator" or "dispatch_paused_at" in roster:
        return None
    state = operator_settlement_state(roster)
    recovered = [member["ordinal"] for member in roster["members"] if member.get("retained_completion")
                 or (state is not None and _can_settle_saved_stop(member, roster["generation"]))]
    if state is not None or recovered:
        return {"generation": roster["generation"], "through_seq": roster["through_seq"], "state": state or "open",
                **({"recover_members": recovered} if recovered else {})}
    return None


def operator_settlement_command(batch, generation, cursor, *, repl=False, selection=()):
    selected = "".join(f" --member {ordinal}" for ordinal in selection)
    if repl:
        return f"/swarm settle {batch} --generation {generation} --at {cursor}{selected}"
    return f"wairu swarm resume {batch} --generation {generation} --settle --at {cursor}{selected}"


def _settlement_refusal(refusals, fallback):
    if refusals:
        return "\n".join(f"Member {ordinal} · {reason}" for ordinal, reason in sorted(refusals.items()))
    return fallback


def _settlement_selection(roster, selection):
    if (any(type(ordinal) is not int or not 1 <= ordinal <= len(roster["members"]) for ordinal in selection)
            or len(set(selection)) != len(selection)):
        raise ValueError("Select each existing Swarm member at most once.")
    return tuple(sorted(selection))


def _retained_for_settlement(roster, selection, refusals):
    members = [member for member in roster["members"] if member.get("retained_completion")
               and (not selection or member["ordinal"] in selection)]
    if missing := set(selection) - {member["ordinal"] for member in members}:
        pending = {ordinal: (refusals or {}).get(ordinal, "This member has no saved result ready to publish.")
                   for ordinal in missing}
        raise ValueError(_settlement_refusal(pending, "Select workers with saved results."))
    return members


async def _replayed_member_publication(journal, workspace, batch, roster, reviewed_at, *, selection=()):
    cursor = roster["through_seq"]
    if not 0 < reviewed_at < cursor:
        return False
    later = await asyncio.to_thread(
        journal.events, workspace, "swarm", batch, after=reviewed_at, limit=len(roster["members"]) + 1,
    )
    if not later or later[-1]["seq"] != cursor:
        return False
    if later[-1]["kind"] == "batch.closed":
        closing = later[-1]["body"]
        if closing.get("parent_sealed_from", closing.get("settled_from")) != reviewed_at:
            return False
        later = later[:-1]
        if not later:
            return not selection
    return bool(later and all(
        row["kind"] == "member.result" and row["body"].get("retained_completion", {}).get("settled_from") == reviewed_at
        for row in later
    ) and (not selection or tuple(sorted(row["body"]["ordinal"] for row in later)) == selection))


async def settle_saved_swarm(journal, workspace, batch, generation, reviewed_at, *, config_path=None, selection=()):
    """Publish saved worker outcomes without starting a provider."""
    from wairu.sessions.coding_archive import session_store_client

    events = await asyncio.to_thread(journal.events, workspace, "swarm", batch, limit=1)
    opening = events[0]["body"] if events and events[0]["kind"] == "batch.opened" else {}
    effect = opening.get("parent_effect")
    if not (is_foreground_swarm_effect(effect) and keeps_member_completions(opening)):
        return await settle_operator_swarm(
            journal, workspace, batch, generation, reviewed_at, config_path=config_path, selection=selection,
        )

    receipt = SwarmReceipts(journal, workspace, opening["session_id"], batch)
    with receipt.claim():
        roster = await asyncio.to_thread(read_swarm, journal, workspace, batch, reconcile_stops=True)
        if roster["generation"] != generation:
            raise JournalConflict(f"Stale generation {generation}. This swarm is on generation {roster['generation']}")
        selection = _settlement_selection(roster, selection)
        cursor = roster["through_seq"]
        refusals = {}
        replayed = reviewed_at is not None and reviewed_at != cursor
        if replayed:
            if not await _replayed_member_publication(journal, workspace, batch, roster, reviewed_at, selection=selection):
                raise JournalConflict("The reviewed roster has changed")
            settled = roster
        else:
            settled = await receipt.publish_parent_completions(
                effect, roster, open_sessions=partial(session_store_client, config_path), selection=selection, refusals=refusals,
            )
        if "dispatch_paused_at" not in settled and await receipt.seal_ready_parent(
            effect, settled, settled_from=reviewed_at if replayed else cursor,
        ) is not None:
            return await asyncio.to_thread(read_swarm, journal, workspace, batch, reconcile_stops=True)
        if settled is roster and not replayed:
            raise ValueError(_settlement_refusal(
                refusals, "This recorded Swarm has no saved worker results to publish. Inspect swarm recovery.",
            ))
        return settled


async def settle_operator_swarm(journal, workspace, batch, generation, reviewed_at, *, config_path=None, selection=()):
    """Publish saved results and close a finished batch without starting workers."""
    from wairu.sessions.coding_archive import session_store_client
    from wairu.sessions.swarm_offline_settlement import commit_offline_swarm_settlement
    from wairu.sessions.swarm_saved_answers import retain_saved_worker_answers
    from wairu.sessions.swarm_submissions import operator_manifest

    opening = await asyncio.to_thread(operator_manifest, journal, workspace, batch)
    if opening is None or opening.get("parent_effect") or opening["operator_submission"].get("tower"):
        raise ValueError("Only a standalone operator Swarm can settle its saved results here")
    receipt = SwarmReceipts(journal, workspace, opening["session_id"], batch)
    with receipt.claim():
        roster = await asyncio.to_thread(read_swarm, journal, workspace, batch)
        if roster["generation"] != generation:
            raise JournalConflict(f"Stale generation {generation}. This swarm is on generation {roster['generation']}")
        selection = _settlement_selection(roster, selection)
        cursor = roster["through_seq"]
        state = operator_settlement_state(roster)
        if not selection and state is not None and roster["state"] == state:
            if reviewed_at in {None, cursor, cursor - 1}:
                return roster  # The final append may have committed before the caller saw it.
            [last] = await asyncio.to_thread(journal.events, workspace, "swarm", batch, after=cursor - 1, limit=1)
            if last["kind"] == "batch.closed" and last["body"].get("settled_from") == reviewed_at:
                return roster
        if reviewed_at is not None and reviewed_at != cursor:
            if await _replayed_member_publication(journal, workspace, batch, roster, reviewed_at, selection=selection):
                return roster
            raise JournalConflict("The reviewed roster has changed")
        receipt.generation, receipt.tail = generation, cursor
        refusals = {}
        if await retain_saved_worker_answers(
            receipt, roster, open_sessions=partial(session_store_client, config_path), selection=selection, refusals=refusals,
        ):
            roster = await asyncio.to_thread(read_swarm, journal, workspace, batch)
        if (offer := operator_settlement_offer(roster)) is None:
            raise ValueError(_settlement_refusal(
                refusals, "Swarm has unfinished results or cannot settle in its current state. Inspect swarm recovery.",
            ))
        recover = set(offer.get("recover_members", []))
        if selection:
            members = _retained_for_settlement(roster, selection, refusals)
        else:
            members = [member for member in roster["members"] if member["ordinal"] in recover]
        state = "open" if selection and set(selection) != recover else offer["state"]
        await journal.run_write(commit_offline_swarm_settlement, receipt, state, members)
        return await asyncio.to_thread(read_swarm, journal, workspace, batch)


def _buffered_checkpoint(body: dict[str, Any]) -> dict | None:
    if "worker_checkpoint" not in body:
        return None
    checkpoint = body["worker_checkpoint"]
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.keys() - {"transport", "recover_openai_stored_responses"} != {"version", "store", "system", "readers"}
        or type(checkpoint["version"]) is not int or checkpoint["version"] != BUFFERED_WORKER_CHECKPOINT
        or not isinstance(checkpoint["readers"], list)
        or not all(isinstance(checkpoint[key], str) and checkpoint[key] for key in ("store", "system"))
        or not (body.get("parent_effect") or body.get("operator_submission")) or body.get("route_schedule") != 1
        or any(field in body for field in ("worker_transport", "budget_id", "peer_messages", "peer_group", "wake_request"))
    ):
        raise ValueError("Invalid buffered worker checkpoint admission")
    if "transport" in checkpoint:
        routes = manifest_routes(body)
        if (
            checkpoint["transport"] != OPERATOR_WORKER_STREAM
            or body.get("operator_submission", {}).get("version") != 1
            or body.get("parent_effect") or continuation_records(body) or not routes
            or not all(isinstance(route, MemberRoute) and route.destination_revision for route in routes)
        ):
            raise ValueError("Invalid native streaming worker checkpoint")
    if "recover_openai_stored_responses" in checkpoint and (
        checkpoint["recover_openai_stored_responses"] is not True or checkpoint.get("transport") != OPERATOR_WORKER_STREAM
    ):
        raise ValueError("Stored OpenAI recovery requires a recorded native worker stream")
    return checkpoint


def _worker_compaction(body):
    if "worker_compaction" not in body:
        if "worker_compaction_binding" in body:
            raise ValueError("Worker compaction binding has no admission")
        return None
    from wairu.sessions.swarm_compaction import validate_worker_compaction

    if not (body.get("worker_transport") or body.get("worker_checkpoint")):
        raise ValueError("Worker compaction requires recorded native transport")
    admission = validate_worker_compaction(body["worker_compaction"])
    if body.get("worker_compaction_binding") != contract_digest(admission):
        raise ValueError("Worker compaction differs from its admitted binding")
    return admission


def _nested_binding(body):
    binding = nested_binding(body)
    effect = body.get("parent_effect") or {}
    if body.get("nested_binding") != binding or (binding and (
        not body.get("worker_transport") or not body.get("budget_id")
        or not isinstance(body.get("nested_reader_catalog"), list) or not body["nested_reader_catalog"]
        or (body.get("nested_peer_group") and not _broadcast_protocol(body))
        or ("nested_reviewers" in body and (
            not effect or "workflow" in effect or "member_worktrees" in body
        ))
    )):
        raise ValueError("Invalid recorded nested review binding")
    return binding


def _mark_worker_pre_dispatch(journal, workspace, batch, opened, members, source_count):
    with journal.transaction() as db:
        db.execute("BEGIN")
        for member in members:
            if member["state"] != "started":
                continue
            ordinal = member["ordinal"]
            worker = RecordedWorker(
                journal, workspace, opened["session_id"], batch, ordinal,
                member.get("generation", 1), member["stream_origin"], opened.get("budget_id"), None,
                forked=bool(opened.get("fork")) or ordinal <= source_count,
            )
            sent = db.execute(
                """SELECT 1 FROM streams s JOIN events e ON s.id=e.stream
                   WHERE s.id=? AND s.workspace=? AND s.category='swarm-turn' AND s.parent=?
                     AND e.kind='attempt.started' LIMIT 1""",
                (worker.turn_id(0), workspace, worker.parent),
            ).fetchone()
            if sent is None:
                member["dispatch_state"] = "before_first_request"


def _settled_worker_turn(db, turn):
    from llmcore.sessions.input_pin import SessionInputPin

    try:
        turn.load_in(db)
        pin = SessionInputPin(**turn.closed["output_pin"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        pin.session_id == turn.worker.session
        # Hosted Darwin can keep the entire worker conversation in the journal.
        and (pin.digest is not None or turn.worker.engine is not None)
        and isinstance(turn.closed.get("response"), str) and bool(turn.steps) and turn.inflight is None
        and not (turn.cancelled or turn.archive_request or turn.pending_provider_retry or turn.context_retry_stop)
        and all(
            turn.call_key(step, call["id"]) in turn.results
            for step, reply in turn.steps.items() for call in reply["calls"]
        )
    )


_SETTLED_READ_TOOLS = WORKER_REPEATABLE_READS | {SAVED_TEXT_READ_TOOL, READ_WORKER_HISTORY, READ_WORKER_SEARCH}


def _settled_read_feedback(turn):
    """Prove that saved native read or discovery feedback precedes an unopened model step."""
    if (turn.worker.engine is not None or not turn.step_scoped or not turn.steps or turn.inflight is not None
            or turn.cancelled or turn.closed or turn.archive_request or turn.pending_provider_retry or turn.context_retry_stop
            or turn.effects.keys() - turn.results.keys()):
        return False
    step = max(turn.steps)
    started = turn.provider_attempt or {}
    calls = turn.steps[step]["calls"]
    if started.get("step") != step or not calls:
        return False
    tail = turn.step_sequences[step]
    archive = {
        SAVED_TEXT_READ_TOOL: worker_saved_text_enabled(turn),
        READ_WORKER_HISTORY: "worker_read_archive_through" in turn.opened,
        READ_WORKER_SEARCH: (turn.opened.get("compaction") or {}).get("recall_search_hits") is True,
    }
    for call in calls:
        name = call["name"]
        key = turn.call_key(step, call["id"])
        saved = turn.results.get(key)
        if (name not in _SETTLED_READ_TOOLS and name != FIND_TOOLS) or (
                not saved or saved.get("executed") is not True
                or saved.get("pending") is not None or saved["result"]["tool_name"] != name):
            return False
        proof = turn.effects.get(key, {}).get("proof")
        if not (
            archive.get(name) is True
            or (name in WORKER_REPEATABLE_READS and proof == {"local_read": True})
            or (turn.worker.checkout is not None and name == INDEX_READER and proof == {MOUNTED_SEARCH_PROOF: True})
            or (name == "read_file_lines" and saved["result"].get("file_page") is True)
            or (name == FIND_TOOLS and saved.get("deferred_tool_search") is True)
        ):
            return False
        tail = max(tail, turn.result_sequences[key])
    return tail == turn.tail


def _saved_worker_boundary(db, worker, *, inspect_buffered_reply=False, preflight_only=False):
    from wairu.sessions.signals import worker_can_continue_after_hosted_limit
    from wairu.sessions.swarm_draft_checks import (
        draft_repair_for_turn, draft_repair_pin, passing_draft_in, settled_draft_edit_calls, settled_draft_feedback_in,
        verified_draft_stop,
    )
    from wairu.sessions.swarm_inbox import next_queued_message
    from wairu.sessions.swarm_streams import FOCUSED_EDIT_REMINDER

    pending = None
    closed_turn = None
    for iteration in count():
        turn = worker.turn(iteration)
        last = db.execute(
            """SELECT e.kind,json_extract(e.body,'$.read_evidence.verified') AS read_evidence_verified,
                      json_extract(e.body,'$.finding_evidence') AS finding_evidence,
                      json_extract(e.body,'$.tool_stop') AS tool_stop,
                      json_extract(e.body,'$.result.tool_name') AS tool_name,
                      json_type(e.body,'$.draft_repair') AS draft_repair,
                      json_extract(e.body,'$.state') AS blocked_state,
                      json_type(e.body,'$.checked_draft_summary') AS checked_draft_summary,
                      coalesce(json_extract(e.body,'$.stream_finish_reason'),
                               json_extract(e.body,'$.buffered_finish_reason')) AS finish_reason,
                      json_type(o.body,'$.verified_draft_baseline') AS verified_draft_baseline,
                      json_type(e.body,'$.darwin_limit_reason') AS darwin_limit_reason,
                      coalesce(json_extract(o.body,'$.draft_verifier_block_profile_version'),
                               json_extract(o.body,'$.version')) AS opening_version,
                      json_extract(o.body,'$.finding_correction_answer_only') AS answer_only_findings
               FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
               JOIN events o ON o.stream=s.id AND o.seq=1
               WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'""",
            (turn.id, worker.workspace, worker.parent),
        ).fetchone()
        if last is None:
            # Only classify a complete turn if no subsequent turn has opened.
            # Its final reply and effects are checked against the same snapshot.
            if pending is None and closed_turn is not None and _settled_worker_turn(db, closed_turn):
                pending = SAVED_DARWIN_TURN if worker.engine is not None else SAVED_WORKER_TURN
                if closed_turn.closed_checked_draft_report is not None:
                    receipt = JournalWriter(worker.journal, worker.workspace, worker.parent, "swarm", worker.batch)
                    if closed_turn.closed.get("verified_draft_completion") or passing_draft_in(
                        db, receipt, worker.member, worker.origin, worker.draft_check,
                    ):
                        return {"dispatch_state": pending, "saved_checked_draft": True,
                                **({"saved_lite_cutoff": True} if closed_turn.closed.get("lite_verified_draft_cutoff") else {})}
            return {"dispatch_state": pending} if pending else None
        if last["kind"] == "turn.closed":
            if preflight_only:
                continue
            closed_turn = turn
            pending = SAVED_READ_CHECK if worker.required_reads and last["read_evidence_verified"] == 0 else None
            if worker.finding_policy is not None and last["finding_evidence"] is not None:
                report = json.loads(last["finding_evidence"])
                if valid_finding_report(report, worker.finding_policy) and not findings_pass(report):
                    pending = SAVED_FINDING_CHECK
            if (last["tool_stop"] == TOOL_REJECTED or (worker.checkout and last["draft_repair"] == "object")
                    or (worker.engine and last["darwin_limit_reason"] == "text")):
                try:
                    turn.load_in(db)
                    if turn.closed.get("draft_repair") and turn.allows_draft_repair():
                        repair = draft_repair_for_turn(turn, db=db)
                        if not repair or draft_repair_pin(repair) != turn.closed["draft_repair"]:
                            return None
                        pending = SAVED_DRAFT_REPAIR
                except (KeyError, TypeError, ValueError):
                    return None
                if pending != SAVED_DRAFT_REPAIR and turn.boundary_argument_issue():
                    pending = SAVED_ARGUMENT_REPAIR
                if (pending is None and turn.opened.get("darwin_continuation_admitted")
                        and turn.closed.get("darwin_limit_reason")
                        and worker_can_continue_after_hosted_limit(
                            turn.closed["response"], allow_unmarked=bool(worker.engine.get("scope_limit_continuation")),
                        )):
                    pending = SAVED_DARWIN_PHASE
            continue
        read_feedback = last["kind"] == "tool.result" and (
            last["tool_name"] in _SETTLED_READ_TOOLS or last["tool_name"] == FIND_TOOLS
        )
        focused_reply = last["opening_version"] == FOCUSED_EDIT_WORKER_TURN_VERSION and last["kind"] in {
            "attempt.settled", "attempt.reconciled", FOCUSED_EDIT_REMINDER,
        }
        finding_opening = bool(last["answer_only_findings"] and last["kind"] in {"turn.opened", "context.pressure"})
        read_stall = last["opening_version"] == READ_STALL_FINDINGS_WORKER_TURN_VERSION and last["kind"] in {
            "tools.stalled", "attempt.settled", "attempt.reconciled",
        }
        checked_summary = last["kind"] in {"attempt.settled", "attempt.reconciled"} and last["checked_draft_summary"] == "object"
        checked_cutoff = (not worker.engine and last["kind"] in {"attempt.settled", "attempt.reconciled"}
                          and last["finish_reason"] == "length" and last["verified_draft_baseline"] == "object")
        draft_check_refused = (worker.draft_check and last["kind"] == "recovery.blocked"
                               and last["blocked_state"] == "draft_check_changed")
        draft_snapshot_refused = (worker.draft_check and last["kind"] == "recovery.blocked"
                                  and last["blocked_state"] == WORKER_DRAFT_SNAPSHOT_CHANGED)
        if worker.checkout and last["kind"] in {"attempt.started", "recovery.blocked"}:
            refused = refused_worker_dispatches_in(db, worker.workspace, worker.batch, worker.member, turn.id)
            if refused:
                latest_start = db.execute("""SELECT json_extract(body,'$.worker_generation'),seq FROM events
                    WHERE stream=? AND kind='attempt.started' ORDER BY seq DESC LIMIT 1""", (turn.id,)).fetchone()
                if latest_start is not None:
                    refusal = refused.get(tuple(latest_start), {})
                    reason = refusal.get("reason")
                    if reason == WORKER_RETRY_SOURCE_CHANGED:
                        return {"dispatch_state": SAVED_CAPACITY_REQUEST, "source_dispatch_refused": True,
                                **({"unsent_source_stop": {"generation": latest_start[0], "turn_id": turn.id,
                                                           "attempt_sequence": latest_start[1]}}
                                   if last["kind"] == "attempt.started" else {}),
                                **({"source_refusal": source} if (source := refusal.get("source_refusal")) else {})}
                    if worker.draft_check and reason == "draft_check_changed":
                        return {"dispatch_state": SAVED_CAPACITY_REQUEST, "draft_dispatch_refused": True}
        if preflight_only and not (read_feedback or focused_reply or finding_opening or read_stall or checked_summary or checked_cutoff
                                   or draft_check_refused or draft_snapshot_refused) and (
            worker.engine is not None or last["kind"] != "context.retry.stopped"
        ):
            # Check the request boundary before replaying a guarded worker's journal.
            latest = db.execute(
                """SELECT kind,seq,json_extract(body,'$.worker_generation') AS generation,
                          EXISTS(SELECT 1 FROM events refusal
                           WHERE refusal.stream=events.stream AND refusal.kind='attempt.pool_input_refused') AS pool_refused
                   FROM events WHERE stream=? AND kind IN ('attempt.started','attempt.not_sent')
                   ORDER BY seq DESC LIMIT 1""", (turn.id,),
            ).fetchone()
            if latest is None:
                return None
            if latest["kind"] != "attempt.not_sent" and not latest["pool_refused"]:
                # A staged reply can survive a process cut before any accounting event reaches this turn.
                generation = latest["generation"]
                if not (worker.budget and last["kind"] in {"attempt.started", "recovery.blocked"}
                        and type(generation) is int and worker.origin <= generation <= worker.generation
                        and BudgetLedger(worker.journal, worker.workspace).native_request_reply_state_in(
                            db, worker.budget, worker.owner(generation), turn.id, latest["seq"],
                        )):
                    return None
        try:
            turn.load_in(db)
            if (finding_opening and not turn.steps and turn.inflight is None and turn.provider_attempt is None
                    and not (turn.closed or turn.cancelled or turn.archive_request or turn.pending_provider_retry)
                    and not db.execute("SELECT 1 FROM events WHERE stream=? AND kind='attempt.started' LIMIT 1",
                                       (turn.id,)).fetchone()
                    and turn.finding_correction_in(db, allow_answer_only=True)[1]):
                return {"dispatch_state": SAVED_FINDING_CHECK}
            if (read_stall and turn.inflight is None
                    and not (turn.closed or turn.cancelled or turn.archive_request or turn.pending_provider_retry
                             or turn.context_retry_stop or turn.effects.keys() - turn.results.keys())
                    and (synthesis := turn.read_stall_finding_step) is not None
                    and (turn.provider_attempt or {}).get("step") == max(turn.steps, default=-1)
                    and max(turn.steps, default=-1) == (synthesis - 1 if last["kind"] == "tools.stalled" else synthesis)):
                return {"dispatch_state": SAVED_FINDING_CHECK}
        except (KeyError, TypeError, ValueError):
            return None
        if (focused_reply and turn.inflight is None and turn.steps
                and not (turn.closed or turn.cancelled or turn.archive_request or turn.pending_provider_retry)
                and not (turn.effects.keys() - turn.results.keys())):
            previous = max(turn.steps)
            if turn.may_remind_focused_edit(previous + 1, turn.steps[previous]):
                return {"dispatch_state": SAVED_FOCUSED_EDIT_REMINDER}
        if (worker.engine is None and turn.inflight is None and not (turn.cancelled or turn.closed or turn.archive_request)
                and not (turn.effects.keys() - turn.results.keys())
                and (stop := saved_context_stop(turn))):
            return {"dispatch_state": SAVED_CONTEXT_STOP, "context_stop": {
                **stop, "turn_id": turn.id, "turn_through_seq": turn.tail,
            }}
        attempt = turn.provider_attempt
        preflight = turn.last_preflight
        if (worker.engine is None and attempt and preflight and turn.inflight is None
                and not (turn.closed or turn.cancelled or turn.archive_request or turn.context_retry_stop
                         or turn.pending_provider_retry)
                and preflight["step"] == attempt["step"] and preflight["step"] not in turn.steps
                and turn.last_preflight_sequence > attempt["sequence"]):
            return {"dispatch_state": SAVED_CONTEXT_PREFLIGHT, "context_preflight": {
                "at": turn.last_preflight_sequence, **preflight,
            }}
        managed_reply = turn.pending_openrouter_reply_in(db)
        card_reply = turn.pending_card_reply_in(db) if not managed_reply else None
        if accounting := managed_reply or card_reply:
            return {"dispatch_state": SAVED_ACCOUNTING_REPLY,
                    **({"saved_card_reply": True} if card_reply else {}),
                    **({"saved_reply_charge_settled": True} if accounting == "settled" else {})}
        if turn.recoverable_provider_attempt and not turn.cancelled and turn.has_stored_response(db):
            return {"dispatch_state": SAVED_OPENAI_RESPONSE}
        no_send = (turn.provider_no_send_source(db)
                   if turn.provider_retry_eligible or (worker.engine and turn.inflight is not None) else None)
        resumed_pool = (
            attempt and turn.pool_input_refusals
            and (turn.pending_provider_retry or {}).get("source") == "spend_ledger"
            and not turn._has_charge(db, attempt)
        )
        if no_send == "pool_input_refusal" or resumed_pool:
            from wairu.sessions.pool_input import input_refusal_status

            refusal = next(reversed(turn.pool_input_refusals.values()))
            return {"dispatch_state": SAVED_PROVIDER_RETRY, "pool_input_preflight": input_refusal_status(refusal)}
        if read_feedback and _settled_read_feedback(turn):
            return {"dispatch_state": SAVED_READ_FEEDBACK}
        if checked_cutoff and turn.finish_after_verified_cutoff:
            try:
                proof = verified_draft_stop(turn, db=db)
            except (KeyError, OSError, sqlite3.Error, TypeError, ValueError):
                proof = None
            if proof and not (worker.steering and next_queued_message(db, worker.batch, worker.member)):
                return {"dispatch_state": SAVED_SYNTHESIS, "saved_verified_draft_cutoff": True}
        if (draft_snapshot_refused and turn.inflight is None and not (turn.effects.keys() - turn.results.keys())
                and not (turn.closed or turn.cancelled or turn.pending_provider_retry or turn.archive_request)):
            step = max(turn.steps, default=-1)
            if (attempt or {}).get("step") == step and settled_draft_edit_calls(turn, step):
                return {"dispatch_state": SAVED_DRAFT_CHECK, "draft_snapshot_refused": True}
        if (draft_check_refused and turn.inflight is None and turn.draft_check_refused_at == turn.tail
                and not (turn.closed or turn.cancelled or turn.pending_provider_retry or turn.archive_request)):
            step = max(turn.steps, default=-1)
            if (any(turn.pending_worktree_write_approval(step, call) for call in turn.steps.get(step, {}).get("calls", ()))
                    and (turn.darwin_worktree_recovery_prefix(step) is not None
                         or turn.worktree_edit_recovery_prefix(step) is not None)):
                return {"dispatch_state": SAVED_WORKTREE_FEEDBACK, "draft_edit_refused": True}
        if preflight_only:
            return None
        if (
            no_send == "capacity_queue"
            or (turn.pending_provider_retry or {}).get("source") == "capacity_queue"
        ):
            return {"dispatch_state": SAVED_CAPACITY_REQUEST}
        if scope := turn.buffered_unsent_scope_in(db):
            return {"dispatch_state": SAVED_PROVIDER_RETRY, "transport_no_send": scope}
        retry = turn.pending_provider_retry or {}
        if retry.get("source") in {"buffered_transport", "buffered_unsent", "spend_ledger", "darwin_context"} or (
            worker.engine and retry.get("retry_generation")
        ):
            return {"dispatch_state": SAVED_PROVIDER_RETRY}
        if (worker.engine and (darwin_attempt := turn.recoverable_provider_attempt)
                and turn.inflight == darwin_attempt["step"] and "darwin_dispatch_sha256" in darwin_attempt
                and not (turn.cancelled or turn.archived or turn.context_retry_stop)):
            if turn.darwin_retry_without_owner_in(db, darwin_attempt):
                return {"dispatch_state": SAVED_PROVIDER_RETRY}
            request = {"turn_id": turn.id, "step": darwin_attempt["step"], "attempt_sequence": darwin_attempt["sequence"]}
            if worker.guarded:
                return {"pending_guarded_reply": {**request, "generation": darwin_attempt["worker_generation"]}}
            return {"pending_buffered_reply": request}
        if inspect_buffered_reply and turn.provider_retry_eligible and (attempt := turn.recoverable_provider_attempt):
            binding = attempt["completion"]
            if not any(binding.get(key) for key in ("spend", "stream", "tool_stream")):
                return {"pending_buffered_reply": {
                    "turn_id": turn.id, "step": attempt["step"], "attempt_sequence": attempt["sequence"],
                }}
        if (last["kind"] == "turn.opened" and turn.tail == 1) or (
            last["kind"] == "turn.pool_admitted" and not turn.provider_attempt
        ):
            if pending == SAVED_ARGUMENT_REPAIR or worker.checkout or turn.supports_buffered_retry():
                return {"dispatch_state": SAVED_WORKER_OPENING}
        if (last["kind"] == "feedback.offloaded" and turn.inflight is None
                and not (turn.closed or turn.cancelled or turn.pending_provider_retry)
                and any(row["sequence"] == turn.tail and row.get("serving") for row in turn.offloaded_feedback.values())):
            return {"dispatch_state": SAVED_WORKER_COMPACTION}
        if worker.checkout:
            step = max(turn.steps, default=-1)
            if (worker.engine and turn.inflight is None and last["kind"] in {"attempt.settled", "tool.result"}
                    and not (turn.cancelled or turn.pending_provider_retry or turn.archive_request or turn.context_retry_stop)
                    and "darwin_reply" in (phase := turn.steps.get(step, {}))):
                calls = phase["calls"]
                if last["kind"] == "attempt.settled" and not calls:
                    return {"dispatch_state": SAVED_DARWIN_PHASE}
                if (last["kind"] == "tool.result" and len(calls) == 1 and worker.engine.get("anchor_repair_feedback")
                        and not (turn.effects.keys() - turn.results.keys())):
                    key = turn.call_key(step, calls[0]["id"])
                    if turn.result_sequences.get(key) == turn.tail and unapplied_anchor_rejection(turn, step, calls[0]):
                        return {"dispatch_state": SAVED_DARWIN_PHASE}
                if (calls and worker.engine.get("recall_source_reads")
                        and not (turn.effects.keys() - turn.results.keys())
                        and all(call["name"] == READ_WORKER_HISTORY for call in calls)):
                    return {"dispatch_state": SAVED_DARWIN_PHASE}
            if (last["kind"] in {"attempt.settled", "approval.decided", "effect.started", "tool.result", "recovery.blocked"}
                    and turn.inflight is None
                    and not (turn.cancelled or turn.pending_provider_retry or turn.archive_request or turn.context_retry_stop)):
                try:
                    if (worker.engine is None and last["kind"] == "attempt.settled"
                            and turn.step_sequences.get(step) == turn.tail
                            and step + 1 < turn.ordinary_tool_round_limit
                            and not (turn.effects.keys() - turn.results.keys())
                            and not (reply := turn.steps[step])["calls"]
                            and (reply.get("tool_rejection") or {}).get("repair") is True
                            and (scope := turn.refreshed_patch_scope(step + 1)) is not None and scope[1]):
                        return {"dispatch_state": SAVED_ARGUMENT_REPAIR}
                    if last["kind"] == "tool.result" and settled_draft_feedback_in(db, turn, step):
                        return {"dispatch_state": SAVED_DRAFT_FEEDBACK}
                    if turn.darwin_worktree_recovery_prefix(step) is not None:
                        return {"dispatch_state": SAVED_WORKTREE_FEEDBACK}
                    if (attempt or {}).get("step") == step and (
                        turn.recoverable_worktree_patch(step)
                        or turn.worktree_edit_recovery_prefix(step) is not None
                    ):
                        return {"dispatch_state": SAVED_WORKTREE_FEEDBACK}
                    if last["kind"] == "tool.result" and (
                        turn.focused_edit_read_paths(step + 1) or turn.settled_focused_patch_read(step)
                    ):
                        return {"dispatch_state": SAVED_TOOL_REQUEST}
                except (KeyError, TypeError, ValueError):
                    return None
            if (turn.checked_summary and turn.checked_summary[0] == step + 1
                    and turn.inflight is None and not (turn.cancelled or turn.pending_provider_retry
                                                       or turn.archive_request or turn.context_retry_stop)):
                return {"dispatch_state": SAVED_SYNTHESIS}
            # Replay validated that the prior feedback settled before this cut.
            # A later attempt can have reached the provider.
            if (turn.rolling_cut and turn.rolling_cut["sequence"] == turn.tail
                    and turn.inflight is None and not turn.pending_provider_retry):
                return {"dispatch_state": SAVED_WORKER_COMPACTION}
            return None
        if (turn.closed or turn.inflight is not None or turn.pending_provider_retry
                or turn.cancelled or turn.archive_request or turn.context_retry_stop or not turn.steps):
            return None
        step = max(turn.steps)
        if turn.synthesis_phase(step + 1) == "empty_reply_redraft":
            return {"dispatch_state": SAVED_SYNTHESIS}
        keys = [
            turn.call_key(step, call["id"]) for call in turn.steps[step]["calls"]
            if call["name"] in WORKER_REPEATABLE_READS
        ]
        started = [turn.effects[key].get("proof") for key in keys if key in turn.effects]
        if len(keys) == len(turn.steps[step]["calls"]) and started and all(
            proof == {"local_read": True} for proof in started
        ):
            return {"dispatch_state": SAVED_TOOL_REQUEST}
        return None


def recorded_worker_for_inspection(journal, workspace, batch, opened, member, route, source_count, compaction, binding):
    """Restore the immutable worker admission for reading a recorded turn."""
    from wairu.sessions.swarm_required_paths import assigned_required_paths, retained_path_edits
    from wairu.sessions.tower_surveys import worker_context

    ordinal = member["ordinal"]
    engine = member_engine(opened, ordinal)
    required_edit = member.get("required_edit") is True
    checkout = WorkerCheckout(
        None, binding, edit_baseline=required_edit_baseline(opened, ordinal, binding),
        required_edit_paths=assigned_required_paths(opened, ordinal),
        retained_edits=retained_path_edits(opened, ordinal),
    ) if binding else None
    return RecordedWorker(
        journal, workspace, opened["session_id"], batch, ordinal,
        member.get("generation", 1), member["stream_origin"], opened.get("budget_id"), route,
        forked=bool(opened.get("fork")) or ordinal <= source_count,
        compaction=None if engine else compaction, steering=opened.get("steering") == 1,
        wake_inputs=opened.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS,
        peer_effects=opened.get("guarded_peer_effects") == GUARDED_PEER_EFFECTS,
        required_reads=tuple(member.get("required_reads", ())),
        finding_policy=member_finding_policy(opened, ordinal),
        native_stream=opened.get("worker_checkpoint", {}).get("transport") == OPERATOR_WORKER_STREAM,
        checkout=checkout,
        task_board=opened.get("task_board"),
        tower_context=worker_context(opened.get("operator_submission", {}).get("tower"), ordinal),
        draft_check=admitted_draft_check(opened, ordinal),
        continued_draft_check=str(ordinal) in opened.get("continued_draft_checks", {}),
        engine=engine,
        required_edit_retry_turns=opened.get("required_edit_retry_turns", 0) if required_edit else 0,
        required_edit_read_limit_turns=opened.get("required_edit_read_limit_turns", 0) if required_edit else 0,
        required_edit_count_uncapped_turns=opened.get("required_edit_count_uncapped_turns", False) and required_edit,
        required_edit_focus_read_rounds=opened.get("required_edit_focus_read_rounds") if required_edit else None,
    )


def _mark_saved_worker_requests(
    journal, workspace, batch, opened, members, routes, source_count, compaction, worktrees, *, preflight_only=False,
):
    accounting_states = {WORKER_ACCOUNTING_PENDING, "budget_unconfirmed", BUDGET_ADMISSION_BUSY}
    context_states = {"context_feedback_overflow", "context_request_overflow", "context_instructions_overflow",
                      "context_images_overflow", "context_handoff_overflow"}
    checkpoint = opened.get("worker_checkpoint") or {}
    buffered = bool(checkpoint and not (checkpoint.get("transport") or opened.get("budget_id")))
    stored = checkpoint.get("recover_openai_stored_responses") is True
    candidates = [member for member in members if not member.get("dispatch_state")
                  and "stop_requested_at" not in member and (
                      member["state"] == "started" or (member["state"] == "failed"
                          and "stream_origin" in member and (
                              buffered or (stored and member["result"].get("recovery_state") == "provider_outcome_unknown")
                              or (member.get("engine") == "darwin" and member["result"].get("recovery_state")
                                  in {"host_dispatch_failed", "provider_outcome_unknown"})
                              or member["result"].get("timed_out") is True
                              or (opened.get("budget_id") and member["result"].get("recovery_state") in accounting_states)
                              or member["result"].get("recovery_state") in context_states
                              or member["result"].get("recovery_state") == "context_recovery_stopped"
                              or member["result"].get("recovery_state") == WORKER_DRAFT_SNAPSHOT_CHANGED
                              or member["result"].get("recovery_state") == WORKER_RETRY_SOURCE_CHANGED
                              or (member["result"].get("error") or "").startswith("context_recovery_stopped:")
                              or (member["result"].get("error") or "").startswith("draft_check_changed:")
                          ))
                  )]
    if not candidates:
        return
    with journal.transaction() as db:
        db.execute("BEGIN")
        for member in candidates:
            ordinal = member["ordinal"]
            binding = worktrees[ordinal - 1] if worktrees else None
            worker = recorded_worker_for_inspection(
                journal, workspace, batch, opened, member, routes[ordinal - 1] if routes else None,
                source_count, compaction, binding,
            )
            guarded_lite = bool(opened.get("worker_transport") and not worker.engine)
            result = member.get("result") or {}
            inspect_buffered_reply = (buffered and not worker.engine and member["state"] == "failed"
                                      and result.get("session_id") == worker.session and not result.get("timed_out"))
            if projection := _saved_worker_boundary(
                db, worker, inspect_buffered_reply=inspect_buffered_reply, preflight_only=preflight_only,
            ):
                boundary = projection.get("dispatch_state")
                if guarded_lite and boundary not in {
                    SAVED_ACCOUNTING_REPLY, SAVED_DRAFT_CHECK, SAVED_DRAFT_FEEDBACK, SAVED_DRAFT_REPAIR, SAVED_WORKER_TURN,
                    SAVED_CONTEXT_PREFLIGHT, SAVED_CONTEXT_STOP, SAVED_READ_FEEDBACK, SAVED_WORKTREE_FEEDBACK,
                    SAVED_FOCUSED_EDIT_REMINDER, SAVED_FINDING_CHECK, SAVED_SYNTHESIS,
                } and not ("pool_input_preflight" in projection or projection.get("draft_dispatch_refused")
                           or projection.get("source_dispatch_refused")):
                    continue
                settled_at_cutoff = result.get("timed_out") is True and boundary in {
                    SAVED_DARWIN_TURN, SAVED_WORKER_TURN,
                }
                pending_reply = "pending_buffered_reply" in projection or "pending_guarded_reply" in projection
                if pending_reply or member["state"] == "started" or boundary in {
                    SAVED_ACCOUNTING_REPLY, SAVED_OPENAI_RESPONSE, SAVED_CAPACITY_REQUEST, SAVED_PROVIDER_RETRY,
                    SAVED_DRAFT_REPAIR, SAVED_DRAFT_CHECK,
                    SAVED_CONTEXT_PREFLIGHT, SAVED_CONTEXT_STOP, SAVED_READ_FEEDBACK, SAVED_WORKTREE_FEEDBACK,
                    SAVED_FOCUSED_EDIT_REMINDER, SAVED_SYNTHESIS,
                } or settled_at_cutoff:
                    member.update(projection)


def _mark_worker_provider_failures(journal, workspace, batch, opened, members, routes, source_count, compaction, worktrees):
    from wairu.sessions.recorded_provider import provider_outcomes_in

    candidates = [member for member in members if member["state"] in {"started", "failed"} and "stream_origin" in member]
    if not candidates:
        return
    with journal.transaction() as db:
        db.execute("BEGIN")
        for member in candidates:
            ordinal = member["ordinal"]
            latest = db.execute(
                """SELECT s.id,json_extract(o.body,'$.worker.iteration') AS iteration
                   FROM streams s JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='turn.opened'
                   WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                     AND json_extract(o.body,'$.worker.batch')=? AND json_extract(o.body,'$.worker.member')=?
                     AND json_extract(o.body,'$.worker.origin')=?
                   ORDER BY iteration DESC LIMIT 1""",
                (workspace, opened["session_id"], batch, ordinal, member["stream_origin"]),
            ).fetchone()
            if not latest or type(latest["iteration"]) is not int or latest["iteration"] < 0:
                continue
            worker = recorded_worker_for_inspection(
                journal, workspace, batch, opened, member, routes[ordinal - 1] if routes else None,
                source_count, compaction, worktrees[ordinal - 1] if worktrees else None,
            )
            turn = worker.turn(latest["iteration"])
            if turn.id != latest["id"]:
                continue
            try:
                turn.load_in(db)
            except (KeyError, TypeError, ValueError):
                continue
            attempt = turn.provider_attempt
            if (not attempt or turn.closed or turn.cancelled or turn.archived or turn.archive_request
                    or turn.inflight != attempt["step"] or attempt["step"] in turn.steps
                    or type(generation := attempt.get("worker_generation")) is not int
                    or not worker.origin <= generation <= worker.generation):
                continue
            outcome = provider_outcomes_in(db, turn.id, attempt_sequence=attempt["sequence"], step=attempt["step"])
            if outcome and (diagnosis := outcome.get("failure")):
                last_route = outcome["routes"][-1] if outcome["routes"] else {}
                member["provider_failure"] = {
                    "turn_id": turn.id, "step": attempt["step"], "attempt_sequence": attempt["sequence"],
                    "generation": generation, "diagnosis": diagnosis,
                    **{key: last_route[key] for key in ("instance", "model", "outcome") if key in last_route},
                }


def _mark_saved_draft_checks(journal, workspace, batch, opened, members, source_count):
    candidates = [
        member for member in members
        if member["state"] == "failed" and member.get("worktree")
        and member["result"].get("recovery_state") == "draft_check_unavailable"
    ]
    if not candidates:
        return
    with journal.transaction() as db:
        db.execute("BEGIN")
        for member in candidates:
            ordinal = member["ordinal"]
            result = member["result"]
            iterations = result.get("iterations")
            if type(iterations) is not int or iterations <= 0:
                continue
            worker = RecordedWorker(
                journal, workspace, opened["session_id"], batch, ordinal,
                member.get("generation", 1), member["stream_origin"], None, None,
                forked=bool(opened.get("fork")) or ordinal <= source_count,
            )
            if result.get("session_id") != worker.session:
                continue
            turn = worker.turn_id(iterations - 1)
            saved = db.execute(
                """SELECT 1 FROM streams s JOIN events tail ON tail.stream=s.id AND tail.seq=s.tail
                   WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn' AND s.id=?
                     AND tail.kind='recovery.blocked' AND json_extract(tail.body,'$.state')=?
                     AND NOT EXISTS(SELECT 1 FROM streams WHERE id=?)""",
                (workspace, worker.parent, turn, "draft_check_unavailable", worker.turn_id(iterations)),
            ).fetchone()
            if not saved:
                continue
            attempts = db.execute(
                """SELECT kind, seq, json_extract(body,'$.step') AS step,
                          json_extract(body,'$.attempt_sequence') AS original
                   FROM events WHERE stream=? AND kind IN ('attempt.started','attempt.settled','attempt.reconciled')
                   ORDER BY seq""",
                (turn,),
            ).fetchall()
            if len(attempts) % 2 == 0 and all(
                start["kind"] == "attempt.started" and reply["kind"] in {"attempt.settled", "attempt.reconciled"}
                and start["step"] == reply["step"]
                and (reply["kind"] == "attempt.settled" or reply["original"] == start["seq"])
                for start, reply in zip(attempts[::2], attempts[1::2], strict=True)
            ):
                member["dispatch_state"] = SAVED_DRAFT_CHECK


def _unconfirmed_worker_charge(db, worker, generation, charge_ids):
    placeholders = ",".join("?" for _ in charge_ids)
    return db.execute(
        f"""SELECT 1 FROM spend_attempts WHERE budget=? AND owner=? AND state IN ('started','unknown','settled')
            AND attempt IN ({placeholders}) LIMIT 1""",
        (worker.budget, worker.owner(generation), *charge_ids),
    ).fetchone() is not None


def _unconfirmed_worker_retry_inputs(db, worker, iteration, step, replacement):
    """Read charged unanswered requests explicitly replaced at this logical step."""
    turn = worker.turn_id(iteration)
    rows = db.execute(
        """SELECT original.seq, original.body
           FROM events retry JOIN events original ON original.stream=retry.stream
             AND original.seq=json_extract(retry.body,'$.attempt_sequence') AND original.kind='attempt.started'
           WHERE retry.stream=? AND retry.kind='attempt.owner_retry' AND retry.seq<?
             AND json_extract(retry.body,'$.step')=? AND json_extract(original.body,'$.step')=?
           ORDER BY original.seq""",
        (turn, replacement, step, step),
    )
    prior = []
    for row in rows:
        body = json.loads(row["body"])
        key = (body.get("completion") or {}).get("key")
        generation = body.get("worker_generation")
        if not key or type(generation) is not int or not worker.origin <= generation <= worker.generation:
            continue
        charges = worker.route.attempt_ids(key) if isinstance(worker.route, CodingPool) else [key]
        if _unconfirmed_worker_charge(db, worker, generation, charges):
            prior.append({"ordinal": worker.member, "turn_id": turn, "attempt_sequence": row["seq"]})
    return prior


def _mark_pending_guarded_replies(
    journal, workspace, batch, opened, members, routes, source_count, *, inspect_interrupted=False,
):
    workflow_review = (opened.get("parent_effect") or {}).get("review")
    states = {"failed", "started"} if inspect_interrupted or workflow_review else {"failed"}
    candidates = [
        member for member in members
        if member["state"] in states and not member.get("stop_requested_at")
        and member.get("dispatch_state") != SAVED_ACCOUNTING_REPLY
    ]
    if not candidates:
        return
    ledger = BudgetLedger(journal, workspace)
    with journal.transaction() as db:
        db.execute("BEGIN")
        for member in candidates:
            interrupted = member["state"] == "started"
            result = member.get("result") or {}
            iterations = result.get("iterations")
            origin = member.get("stream_origin")
            if origin is None or (not interrupted and (type(iterations) is not int or iterations < 1)):
                continue
            ordinal = member["ordinal"]
            route = routes[ordinal - 1] if routes else None
            worker = RecordedWorker(
                journal, workspace, opened["session_id"], batch, ordinal, member.get("generation", 1), origin,
                opened["budget_id"], route, forked=bool(opened.get("fork")) or ordinal <= source_count,
            )
            if not interrupted and result.get("session_id") != worker.session:
                continue
            for iteration in count() if interrupted else (iterations - 1,):
                turn_id = worker.turn_id(iteration)
                attempt = db.execute(
                    """SELECT tail.kind, json_extract(tail.body,'$.state') AS state, started.seq, started.body,
                              json_extract(tail.body,'$.budget_denial') AS denial,
                              json_extract(tail.body,'$.attempt_sequence') AS blocked_attempt
                       FROM streams s JOIN events tail ON tail.stream=s.id AND tail.seq=s.tail
                       LEFT JOIN events started ON started.stream=s.id AND started.seq=(
                           SELECT max(seq) FROM events WHERE stream=s.id AND kind='attempt.started'
                       ) AND NOT EXISTS (
                           SELECT 1 FROM events WHERE stream=s.id AND seq>started.seq
                             AND kind IN ('attempt.settled','attempt.reconciled','attempt.owner_retry','attempt.capacity_retry',
                                          'attempt.undispatched_retry','attempt.context_rejected','attempt.not_sent')
                       )
                       WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'""",
                    (turn_id, workspace, worker.parent),
                ).fetchone()
                if attempt is None or attempt["kind"] != "turn.closed":
                    break
            if attempt is None or attempt["seq"] is None:
                continue
            waiting = workflow_review and attempt["kind"] == "recovery.blocked" and attempt["state"] == WORKER_BUDGET_WAIT
            if not waiting and not (
                (inspect_interrupted and interrupted and attempt["kind"] in {"attempt.started", "attempt.pool_input_refused"})
                or (attempt["kind"] == "recovery.blocked"
                    and (inspect_interrupted or not interrupted)
                    and attempt["state"] in ("budget_unconfirmed", BUDGET_ADMISSION_BUSY, "provider_outcome_unknown"))
            ):
                continue
            body = json.loads(attempt["body"])
            key = (body.get("completion") or {}).get("key")
            generation, step = body.get("worker_generation"), body.get("step")
            if not isinstance(key, str) or not key or type(generation) is not int or not worker.origin <= generation <= worker.generation:
                continue
            if type(step) is not int or step < 0:
                continue
            charge_ids = route.attempt_ids(key) if isinstance(route, CodingPool) else [key]
            if waiting:
                denial = json.loads(attempt["denial"]) if attempt["denial"] else None
                if (attempt["blocked_attempt"] == attempt["seq"] and valid_budget_denial(denial)
                        and denial["scope"] == "workspace"
                        and not ledger.has_admission(db, worker.budget, charge_ids)):
                    member["budget_wait"] = {"turn_id": turn_id, "step": step,
                                             "attempt_sequence": attempt["seq"], "denial": denial}
                    prior = _unconfirmed_worker_retry_inputs(db, worker, iteration, step, attempt["seq"])
                    if prior:
                        member["prior_unconfirmed"] = prior
                continue
            if not _unconfirmed_worker_charge(db, worker, generation, charge_ids):
                continue
            # The provider may stage the reply between the two roster reads.
            if staged := ledger.native_request_reply_state_in(
                db, worker.budget, worker.owner(generation), turn_id, attempt["seq"],
            ):
                member.pop("pending_guarded_reply", None)
                member["dispatch_state"] = SAVED_ACCOUNTING_REPLY
                if staged.get("card_native_reply"):
                    member["saved_card_reply"] = True
                if "settled" in staged.values():
                    member["saved_reply_charge_settled"] = True
            else:
                member["pending_guarded_reply"] = {
                    "generation": generation, "turn_id": turn_id, "attempt_sequence": attempt["seq"], "step": step,
                }


def _guarded_peer_protocol(body: dict[str, Any]) -> int | None:
    marker = body.get("guarded_peer_effects")
    has_peers = bool(body.get("peer_messages") or body.get("peer_group"))
    expected = GUARDED_PEER_EFFECTS if body.get("worker_transport") and has_peers else None
    if marker != expected or (marker and body.get("guarded_inputs") != GUARDED_WORKER_INPUTS):
        raise ValueError("Invalid guarded worker peer admission")
    return marker


def _guarded_wake_protocol(body: dict[str, Any]) -> int | None:
    marker = body.get("guarded_wake_inputs")
    expected = GUARDED_WAKE_INPUTS if body.get("worker_transport") and body.get("wake_request") else None
    if marker != expected or (marker and body.get("guarded_inputs") != GUARDED_WORKER_INPUTS):
        raise ValueError("Invalid guarded worker wake admission")
    return marker


def _wake_tool_protocol(body: dict[str, Any]) -> int | None:
    mode = body.get("peer_wake_tools")
    expected = GUARDED_WAKE_TOOLS if body.get("worker_transport") else BUFFERED_WAKE_TOOLS
    if mode is not None and (mode != expected or not body.get("peer_group")):
        raise ValueError("Native wake tools require the admitted transport and a bound peer group")
    return mode


def _broadcast_protocol(body: dict[str, Any]) -> int | None:
    version = body.get("peer_broadcast")
    if "peer_broadcast" in body and (
        type(version) is not int or version != PEER_BROADCAST_VERSION or not body.get("peer_group")
    ):
        raise ValueError("Peer broadcasts require a bound group and the original catalog version")
    return version


def _pool_attempts(journal, budget, batch, members, routes):
    recent = {ordinal: deque(maxlen=16) for ordinal, route in enumerate(routes, 1) if isinstance(route, CodingPool)}
    counts = dict.fromkeys(recent, 0)
    held = dict.fromkeys(recent, 0)
    with journal.transaction() as db:
        for row in db.execute(
            """SELECT attempt, owner, state, quote, ceiling FROM spend_attempts
               WHERE budget=? AND owner GLOB ? ORDER BY rowid""",
            (budget, f"swarm/{batch}/generation/*/member/*"),
        ):
            _, _, _, generation, _, ordinal = row["owner"].split("/")
            ordinal = int(ordinal)
            if ordinal not in recent:
                continue
            quote = json.loads(row["quote"])
            counts[ordinal] += 1
            if row["state"] in {"reserved", "started", "unknown"}:
                held[ordinal] += row["ceiling"]
            recent[ordinal].append({
                "id": row["attempt"], "generation": int(generation), "state": row["state"],
                "instance": quote.get("configured_instance") or "unconfirmed", "model": quote["model"],
            })
    for ordinal, attempts in recent.items():
        members[ordinal - 1]["pool_spending"] = {
            "attempt_count": counts[ordinal], "held_nusd": held[ordinal], "recent": list(attempts),
        }


def _unadmitted_review_resend(journal, workspace, batch, budget, event, members):
    if event is None or event["body"].get("retry_unknown") is not True:
        return None
    body = event["body"]
    if len(body["ordinals"]) != 1:
        return None
    [ordinal] = body["ordinals"]
    member = members[ordinal - 1]
    generation = body["generation"]
    deadline = member.get("deadline", body.get("generation_deadline"))
    if (member["state"] not in {"queued", "started"} or member["generation"] != generation
            or "stop_requested_at" in member or member.get("continued_as")
            or deadline is None or deadline <= time.time()):
        return None
    with journal.transaction() as db:
        owner = f"swarm/{batch}/generation/{generation}/member/{ordinal}"
        if BudgetLedger(journal, workspace).has_request_attempts_in(db, budget, owner):
            return None
    return {"ordinal": ordinal, "generation": generation, "sequence": event["seq"]}


def read_swarm(
    journal: SessionJournal, workspace: str, batch: str, *, reconcile_stops: bool = False,
    include_result_sequences: bool = False, inspect_interrupted: bool = False, include_provider_failures: bool = False,
) -> dict[str, Any]:
    """Project persisted evidence. A started member can still have an unknown outcome."""
    events = list(journal.replay(workspace, "swarm", batch))
    if not events or events[0]["kind"] != "batch.opened":
        raise ValueError("Missing swarm admission record")
    opened = events[0]["body"]
    member_timeout = opened.get("member_timeout_seconds")
    if "member_timeout_seconds" in opened:
        check_member_timeout(member_timeout)
    transport = opened.get("worker_transport")
    index = reviewed_index(opened)
    operator = operator_admission(opened, workspace)
    checkpoint = _buffered_checkpoint(opened)
    compaction = _worker_compaction(opened)
    nesting = _nested_binding(opened)
    guarded_inputs = opened.get("guarded_inputs")
    guarded_peers = _guarded_peer_protocol(opened)
    guarded_wake = _guarded_wake_protocol(opened)
    native_wakes = _wake_tool_protocol(opened)
    peer_broadcast = _broadcast_protocol(opened)
    board = opened.get("task_board")
    if transport is not None and transport != GUARDED_WORKER_TRANSPORT:
        raise ValueError("Unsupported swarm worker transport")
    if "wait_for_peer_reservations" in opened and (
        opened["wait_for_peer_reservations"] is not True or not transport or not opened.get("budget_id")
    ):
        raise ValueError("Swarm budget waits require an admitted guarded worker budget")
    if guarded_inputs is not None and (guarded_inputs != GUARDED_WORKER_INPUTS or not transport):
        raise ValueError("Unsupported guarded worker input binding")
    routes = manifest_routes(opened)
    pool_binding = opened.get("pool_binding")
    if pool_binding and not transport:
        raise ValueError("Worker pools require guarded streaming")
    packets = manifest_roles(opened)
    worktrees = member_worktrees(opened)
    validate_member_engines(opened, worktrees, routes)
    worktree_evidence = worktree_progress(journal, worktrees) if worktrees else {}
    members = [
        {"ordinal": i, "id": f"{batch}/{i}", "item": item, "state": "queued"}
        for i, item in enumerate(opened["items"], 1)
    ]
    requirements = opened.get("member_required_reads")
    required_edits = required_edit_members(opened)
    links = successors(journal, batch, workspace)
    sources = continuation_records(opened)
    profiles = manifest_worker_profiles(opened, routes, packets, len(sources))
    validate_member_memory(opened, profiles, packets, continued=len(sources), workspace=workspace)
    verifications = (operator or {}).get("member_verifications", {})
    for member in members:
        pos = member["ordinal"]
        if "member_engines" in opened:
            if engine := member_engine(opened, pos):
                descriptor = engine["descriptor"]
                member["engine"] = "darwin"
                member["engine_policy"] = {
                    **{key: value for key, value in engine.items()
                       if key not in {"descriptor", "post_edit_evidence", "revision_context", "follow_history",
                                      "tool_budget_guidance", "turn_history"}},
                    **({"show_tool_budget": True} if "tool_budget_guidance" in engine else {}),
                    **({"turn_history_bytes": history["max_bytes"], "turn_history_turns": history.get("max_turns", 1)}
                       if (history := engine.get("turn_history")) else {}),
                    **({"follow_history": {key: value for key, value in engine["follow_history"].items()
                                           if key in {"quoted_messages", "max_bytes", "recall_source_reads"}}}
                       if "follow_history" in engine else {}),
                    "reflection_mode": descriptor.get("reflection_mode", "on_action"),
                    "require_final_answer": descriptor.get("require_final_answer", False),
                    "compact_context": descriptor.get("compact_context", False),
                    "compact_observation_actions": descriptor.get("compact_observation_actions", False),
                    "revision_context_paths": engine.get("revision_context", {}).get("max_paths", 0),
                    "revision_context_ranges": engine.get("revision_context", {}).get("max_ranges", 0),
                    "repeated_read_excerpt_chars": engine.get("revision_context", {}).get("repeated_read_excerpt_chars", 0),
                    **({"read_redirect": {
                        key: engine["read_redirect"][key] for key in ("probe_bytes", "excerpt_chars")
                    }} if "read_redirect" in engine else {}),
                    "max_calls_per_reply": descriptor["native_calls_per_reply"],
                    "max_proposal_repairs": descriptor.get("max_proposal_repairs", 0),
                    "finalize_on_tool_limit": descriptor.get("finalize_on_tool_limit", False),
                    **({"history_limits": descriptor["history_limits"]} if "history_limits" in descriptor else {}),
                    **({"retry_history_iterations": descriptor["retry_history_iterations"]}
                       if "retry_history_iterations" in descriptor else {}),
                    **({"retry_excerpt_keep_tail": descriptor.get("retry_excerpt_keep_tail", False)}
                       if "retry_excerpt_chars" in descriptor.get("history_limits", {}) else {}),
                    **({RETRY_OMIT_CONFIRMED_READS: engine.get(RETRY_OMIT_CONFIRMED_READS, False)}
                       if descriptor.get("retry_history_iterations")
                       and (engine.get("workflow_reader") or engine.get("observe_source_reads")) else {}),
                    "post_edit_evidence_paths": engine.get("post_edit_evidence", {}).get("max_paths", 0),
                }
            else:
                member["engine"] = "lite"
        if draft_check := admitted_draft_check(opened, pos):
            member["draft_check"] = draft_check
        if check := verifications.get(str(pos)):
            member["verification_feedback"] = check["verification"]
            if check.get("recheck"):
                member["recheck"] = True
            if seal := check.get("draft_failure"):
                member["draft_failure_feedback"] = seal["failure"]
        if requirements and requirements[pos - 1]:
            member["required_reads"] = requirements[pos - 1]
        if finding_policy := member_finding_policy(opened, pos):
            member["required_findings"] = len(finding_policy["checks"])
        if pos in required_edits:
            member["required_edit"] = True
        if profiles and profiles[pos - 1]:
            member["worker_profile"] = profiles[pos - 1]
        if str(pos) in opened.get("member_memory", {}):
            member["results_audience"] = "owner"
            member["memory_selection"] = opened["member_memory"][str(pos)]
        if packets and packets[pos - 1]:
            member["role"] = public_role(packets[pos - 1])
        if worktrees and worktrees[pos - 1]:
            member["worktree"] = {key: value for key, value in worktrees[pos - 1].items() if key != "common"}
            member["worktree"].update(worktree_evidence.get(member["worktree"]["assignment"], {}))
        member["agent_id"] = member["id"]
        if pos in links:
            member["continued_as"] = links[pos]
        if pos <= len(sources):
            source = sources[pos - 1]
            member.update(
                agent_id=source["agent_id"],
                source_id=source["source_id"],
                source_generation=source["generation"],
            )
    if routes:
        for member, route in zip(members, routes, strict=True):
            if route is not None:
                member["requested_route"] = route.record()
    if pool_binding:
        _pool_attempts(journal, opened["budget_id"], batch, members, routes)
    state = "open"
    generation = 1
    owner_recovery = False
    coding_result_sealed = False
    controls = opened.get("member_control")
    deadline = opened.get("generation_deadline")
    last_resume = None
    deferred_worktrees = []
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "batch.resumed":
            validate_unknown_retry_members(body, opened)
            worker_retry_timeout(body, opened)
            deferred_worktrees = deferred_worktree_members(opened, body, bindings=worktrees)
            last_resume = event
            owner_recovery = "owner_recovery" in body
            if owner_recovery:
                validate_owner_recovery(body, opened)
            fresh = resumed_fresh_members(body, (checkpoint or {}).get("version"), guarded=transport == GUARDED_WORKER_TRANSPORT)
            restart = recorded_worktree_restart(opened, body, worktrees) if fresh else None
            if (
                body.get("worker_transport") != transport or body.get("guarded_inputs") != guarded_inputs
                or body.get("guarded_peer_effects") != guarded_peers
                or body.get("guarded_wake_inputs") != guarded_wake
                or (operator and operator.get("tower") and body.get("peer_messages") != opened.get("peer_messages"))
                or body.get("peer_wake_tools") != native_wakes
                or body.get("peer_broadcast") != peer_broadcast
                or body.get("pool_binding") != pool_binding
                or body.get("worktree_binding") != opened.get("worktree_binding")
                or body.get("code_index_grant") != index
                or body.get("worker_compaction_binding") != opened.get("worker_compaction_binding")
                or body.get("nested_binding") != nesting
                or body.get("task_board") != board
                or body.get("member_timeout_seconds") != member_timeout
            ):
                raise ValueError("The resumed batch changed its worker protocol")
            state = "open"
            generation = body["generation"]
            controls = body.get("member_control")
            deadline = body.get("generation_deadline")
            for ordinal in body["ordinals"]:
                member = members[ordinal - 1]
                prior = {"generation": member.get("generation", 1), "state": member["state"]}
                if ordinal in fresh:
                    if member.get("worktree"):
                        if not restart or restart["member"] != ordinal or restart["previous_origin"] != member.get("stream_origin"):
                            raise ValueError("A writable member restart requires its recorded origin")
                        if "supersedes_checkpoint" in restart:
                            if (not can_refresh_writer_restart(member)
                                    or member["restart_checkpoint"] != restart["supersedes_checkpoint"]
                                    or member.get("restart_operator_inputs", []) != restart.get("operator_inputs", [])):
                                raise ValueError("A replacement checkout requires its earlier restart admission")
                        elif stop := restart.get("unsent_source_stop"):
                            if member["state"] != "started" or prior["generation"] != stop["generation"]:
                                raise ValueError("A writer restart must match the interrupted worker's generation")
                            receipt = SwarmReceipts(journal, workspace, opened["session_id"], batch)
                            with journal.transaction() as db:
                                db.execute("BEGIN")
                                _require_unsent_writer_source_stop_in(db, receipt, ordinal, restart["previous_origin"], stop)
                            prior["unsent_source_stop"] = stop
                        elif (member["state"] != "failed" or (member.get("result") or {}).get("recovery_state")
                              != WORKER_RETRY_SOURCE_CHANGED):
                            raise ValueError("A writable member restart requires its recorded source stop")
                        member["restart_checkpoint"] = restart["checkpoint"]
                        if "operator_inputs" in restart:
                            member["restart_operator_inputs"] = restart["operator_inputs"]
                        else:
                            member.pop("restart_operator_inputs", None)
                    prior["stream_origin"] = member.pop("stream_origin", None)
                    member["stream_origin"] = generation
                if "result" in member:
                    prior["result"] = member.pop("result")
                if include_result_sequences and "result_sequence" in member:
                    prior["result_sequence"] = member.pop("result_sequence")
                if "deadline" in member:
                    prior["deadline"] = member.pop("deadline")
                if member.pop("result_settlement_pending", False):
                    prior["result_settlement_pending"] = True
                member.setdefault("history", []).append(prior)
                member.update(state="queued", generation=generation)
        elif kind == "batch.closed":
            state = body["state"]
            coding_result_sealed |= body.get("coding_result") is not None
            pending_results = body.get("pending_results", [])
            if (
                not isinstance(pending_results, list)
                or any(type(n) is not int or not 1 <= n <= len(members) for n in pending_results)
                or pending_results != sorted(set(pending_results))
                or (pending_results and (body["generation"] != generation or state == "completed"))
            ):
                raise ValueError("Invalid unsettled Swarm result positions")
            for ordinal in pending_results:
                member = members[ordinal - 1]
                if member.get("generation", 1) == generation and member["state"] in {"queued", "started"}:
                    member["result_settlement_pending"] = True
        elif kind in {"member.started", "member.result"}:
            member = members[body["ordinal"] - 1]
            if kind == "member.started":
                member["state"] = "started"
                if member_timeout is not None:
                    stop_at = body.get("deadline")
                    if type(stop_at) not in (int, float) or not 0 < stop_at <= deadline:
                        raise ValueError("Invalid recorded reviewer deadline")
                    member["deadline"] = stop_at
                if transport or checkpoint:
                    origin = body.get("stream_origin")
                    if type(origin) is not int or not 1 <= origin <= generation:
                        raise ValueError("Missing recorded worker origin")
                    if member.get("restart_checkpoint") and origin != member["stream_origin"]:
                        raise ValueError("The managed writer started outside its restarted origin")
                    member["stream_origin"] = origin
            else:
                result = body["result"]
                if "worktree_writes" in result and (
                    not worktrees or not worktrees[body["ordinal"] - 1]
                    or type(result["worktree_writes"]) is not int or result["worktree_writes"] < 0
                ):
                    raise ValueError("Invalid saved worktree write count")
                if required := member.get("required_reads"):
                    evidence = result.get("read_evidence")
                    if ((evidence is not None and not valid_read_evidence(evidence, required))
                            or (result["ok"] and not (evidence and evidence["verified"]))):
                        raise ValueError("The saved result differs from the member's required reads")
                finding_policy = member_finding_policy(opened, body["ordinal"])
                finding_report = result.get("finding_evidence")
                if (finding_report is not None or (finding_policy is not None and result["ok"])) and (
                    finding_policy is None or not valid_finding_report(finding_report, finding_policy)
                    or result["ok"] != findings_pass(finding_report)
                ):
                    raise ValueError("The saved result differs from the member's required findings")
                binding = worktrees[body["ordinal"] - 1] if worktrees else None
                validate_required_edit_result(opened, body["ordinal"], binding, result,
                                              restart_checkpoint=member.get("restart_checkpoint"))
                if "worktree_checkpoint" in result:
                    if not binding:
                        raise ValueError("A read-only member cannot settle a worktree")
                    if body["ordinal"] not in required_edits:
                        worker_settlement(binding, result, allow_incomplete=result.get("error") == TOOL_REJECTED)
                if "verified_draft" in result:
                    from wairu.sessions.swarm_draft_checks import valid_verified_draft

                    check = admitted_draft_check(opened, body["ordinal"])
                    verdict = result["verified_draft"]
                    if (not valid_verified_draft(verdict) or not check or verdict["check"] != check["check"]
                            or not result.get("worktree_checkpoint") or result.get("failed_draft")):
                        raise ValueError("Invalid saved writer verification")
                if "failed_draft" in result:
                    if not worktrees or not worktrees[body["ordinal"] - 1] or not admitted_draft_check(opened, body["ordinal"]):
                        raise ValueError("A failed draft requires an admitted writer recheck")
                    worker_settlement(worktrees[body["ordinal"] - 1], result, draft_failure=result["failed_draft"])
                if "incomplete_draft" in result:
                    check = admitted_draft_check(opened, body["ordinal"])
                    if not worktrees or not worktrees[body["ordinal"] - 1] or not check:
                        raise ValueError("An incomplete draft requires an admitted writer check")
                    worker_settlement(worktrees[body["ordinal"] - 1], result, allow_incomplete=True)
                    if result["incomplete_draft"]["verification"]["check"] != check["check"]:
                        raise ValueError("The incomplete draft differs from the admitted writer check")
                member["state"] = (
                    "cancelled"
                    if result.get("cancelled")
                    else "completed"
                    if result["ok"]
                    else "failed"
                )
                member["result"] = body["result"]
                if include_result_sequences:
                    member["result_sequence"] = event["seq"]
        else:
            raise ValueError("Unknown swarm state transition")
    if controls:
        stops = member_stops(journal, workspace, batch)
        if stops and state == "open" and inspect_interrupted and not reconcile_stops:
            reconcile_stops = not JournalWriter(journal, workspace, opened["session_id"], "swarm", batch).claimed()
        for member in members:
            for prior in member.get("history", []):
                requested_at = stops.get((prior["generation"], member["ordinal"]))
                if requested_at is not None:
                    prior["stop_requested_at"] = requested_at
            when = stops.get((member.get("generation", 1), member["ordinal"]))
            if when is not None:
                member["stop_requested_at"] = when
                if member["state"] in {"queued", "started"}:
                    if not reconcile_stops and member.get("generation", 1) == generation and state == "open":
                        member["state"] = "stop_requested"
                    elif member["state"] == "started":
                        member["state"] = "stop_unconfirmed"
                    else:
                        member["state"] = "cancelled"
                elif member["state"] == "failed" and member["result"].get("recovery_state"):
                    member["state"] = "stop_unconfirmed"
    if opened.get("steering") == 1 or transport:
        counts = read_counts(journal, workspace, batch)
        for member in members:
            for attempt in [member, *member.get("history", [])]:
                if found := counts.get((member["ordinal"], attempt.get("generation", 1))):
                    attempt["file_reads"] = found
    if compaction:
        _mark_worker_pre_dispatch(journal, workspace, batch, opened, members, len(sources))
    full_worker_projection = checkpoint or (transport and (opened.get("member_engines") or any(worktrees or ())))
    if checkpoint or transport:
        _mark_saved_worker_requests(
            journal, workspace, batch, opened, members, routes, len(sources), compaction, worktrees,
            preflight_only=not full_worker_projection,
        )
        if operator and full_worker_projection:
            _mark_saved_draft_checks(journal, workspace, batch, opened, members, len(sources))
    if transport and opened.get("budget_id"):
        _mark_pending_guarded_replies(
            journal, workspace, batch, opened, members, routes, len(sources), inspect_interrupted=inspect_interrupted,
        )
    if include_provider_failures:
        _mark_worker_provider_failures(journal, workspace, batch, opened, members, routes, len(sources), compaction, worktrees)
    if opened.get("steering") == 1:
        messages = message_receipts(journal, workspace, batch)
        accepts_messages = state == "open"
        if accepts_messages and "root_batch" in (opened.get("parent_effect") or {}) and messages:
            try:
                with journal.transaction() as db:
                    db.execute("BEGIN")
                    require_nested_message_target(db, journal, batch)
            except ValueError:
                accepts_messages = False
        for member in members:
            receipts = messages.get(member["ordinal"], [])
            if receipts:
                member["messages"] = receipts
                active = (accepts_messages and member.get("generation", 1) == generation
                          and member["state"] in {"queued", "started"})
                for receipt in receipts:
                    if receipt["state"] == "queued" and not active:
                        receipt["state"] = "parked"
                    source = receipt.get("source")
                    if source and "batch_id" not in source:
                        sender = members[source["member"] - 1]
                        sender.setdefault("sent_messages", []).append(
                            {"member": member["ordinal"], "sequence": receipt["sequence"],
                             "message_id": receipt["message_id"], "generation": source["generation"],
                             "state": receipt["state"]}
                        )
        if "peer_group" in opened:
            outgoing = outgoing_peer_receipts(journal, workspace, opened["session_id"], batch)
            for ordinal, records in outgoing.items():
                members[ordinal - 1].setdefault("sent_messages", []).extend(records)
        for member in members:
            if "sent_messages" in member:
                member["sent_messages"].sort(
                    key=lambda msg: (msg["sequence"] is None, msg["sequence"] or msg.get("wake_sequence", 0)),
                )
    effect = opened.get("parent_effect") or {}
    workflow = effect.get("workflow")
    resend = _unadmitted_review_resend(
        journal, workspace, batch, opened["budget_id"], last_resume, members,
    ) if state == "open" and transport and workflow and effect.get("review") else None
    dispatch = read_dispatch_control(journal, batch) if opened.get("route_schedule") == 1 else None
    if dispatch is not None and dispatch["generation"] != generation:
        dispatch = None
    dispatch_paused_at = dispatch["paused_at"] if dispatch is not None else None
    if state == "open" and keeps_member_completions(opened):
        with journal.transaction() as db:
            saved = retained_member_positions_in(db, batch, generation, events[-1]["seq"])
        for member in members:
            if (member["ordinal"] in saved and member["state"] == "started" and member.get("generation", 1) == generation
                    and "stop_requested_at" not in member and "continued_as" not in member):
                member["retained_completion"] = True
    return {
        **({"dispatch_control": True} if dispatch is not None else {}),
        **({"dispatch_paused_at": dispatch_paused_at} if dispatch_paused_at is not None else {}),
        **({"code_index_grant": index} if index else {}),
        **({"review_commits": opened["review_commits"]} if "review_commits" in opened else {}),
        **({"submission": "tower" if operator.get("tower") else "operator"} if operator else {}),
        **({"deferred_worktrees": deferred_worktrees} if deferred_worktrees else {}),
        **({"verification_feedback": operator["verification"]} if operator and "verification" in operator else {}),
        **({"draft_failure_feedback": operator["draft_failure"]["failure"]} if operator and "draft_failure" in operator else {}),
        **({"worker_preset": opened["worker_preset"]} if profiles else {}),
        **({"workflow": {"run": workflow, "step": opened["parent_effect"]["step"]}} if workflow else {}),
        **({"review_resend": resend} if resend else {}),
        **({"goal": {"id": effect["goal"], "round": effect["ordinal"], "at": effect["at"]}} if "goal" in effect else {}),
        **({"coding_result_sealed": True} if coding_result_sealed else {}),
        **({"owner_resume_after_parent_result": True} if (
            coding_result_sealed and effect.get("turn") and not operator
            and not {"darwin_invocation", "workflow", "goal", "root_batch"} & effect.keys()
        ) else {}),
        **({"peer_messages": opened["peer_messages"]} if "peer_messages" in opened else {}),
        **({"peer_messages_revoked": peer_revoked(
            journal, workspace, opened["session_id"], batch, generation
        )} if "peer_messages" in opened or (opened.get("nested_peers") and "root_batch" not in effect) else {}),
        **({"steering": 1} if opened.get("steering") == 1 else {}),
        **({"worker_transport": transport} if transport else {}),
        **({"wait_for_peer_reservations": True} if opened.get("wait_for_peer_reservations") else {}),
        **({"worker_checkpoint": checkpoint["version"]} if checkpoint else {}),
        **({"worker_stream": checkpoint["transport"]} if checkpoint and "transport" in checkpoint else {}),
        **({"worker_generation_budget": opened["worker_generation_budget"]} if "worker_generation_budget" in opened else {}),
        **({"required_evidence_retry_turns": opened["required_evidence_retry_turns"]}
           if "required_evidence_retry_turns" in opened else {}),
        **({"required_evidence_retry_findings_only": True} if opened.get("required_evidence_retry_findings_only") else {}),
        **({"worker_tool_schema": opened["worker_tool_schema"]} if "worker_tool_schema" in opened else {}),
        **({"owner_recovery": True} if owner_recovery and state == "open" else {}),
        **({"worker_compaction": compaction["policy"]["auto"]} if compaction else {}),
        **({"max_context_retries": compaction["policy"]["max_context_retries"]}
           if compaction and "max_context_retries" in compaction["policy"] else {}),
        **({"nested_reviewers": opened["nested_reviewers"]} if "nested_reviewers" in opened else {}),
        **({"nested_depth": opened["nested_depth"]} if "nested_depth" in opened else {}),
        **({"nested_read_targets": opened["nested_read_targets"]} if "nested_read_targets" in opened else {}),
        **({"peer_tree_root": effect.get("root_batch", batch)} if opened.get("nested_peer_group") else {}),
        **({"peer_tree_root": opened["wake_ancestry"]["root_batch"]}
           if (opened.get("wake_ancestry") or {}).get("native_group") else {}),
        **({"delegated_by": {key: opened["parent_effect"][key]
                            for key in ("root_batch", "parent_batch", "depth", "member", "origin")
                            if key in opened["parent_effect"]}}
           if "root_batch" in (opened.get("parent_effect") or {}) else {}),
        **({"guarded_inputs": guarded_inputs} if guarded_inputs else {}),
        **({"guarded_peer_effects": guarded_peers} if guarded_peers else {}),
        **({"guarded_wake_inputs": guarded_wake} if guarded_wake else {}),
        **({"peer_broadcast": peer_broadcast} if peer_broadcast else {}),
        **({"peer_wake_tools": native_wakes} if native_wakes else {}),
        **({"wake_request": opened["wake_request"]} if "wake_request" in opened else {}),
        **({"wake_ancestry": public_wake_ancestry(opened["wake_ancestry"])} if "wake_ancestry" in opened else {}),
        **({"peer_group": opened["peer_group"], "peer_group_revoked": not peer_group_active(
            journal, workspace, opened["session_id"], opened["peer_group"]
        )} if "peer_group" in opened else {}),
        **({"task_board": board} if board is not None else {}),
        **({"spec_board": operator["spec_board"]} if operator and "spec_board" in operator else {}),
        **({"spec_board": opened["spec_board"]} if "spec_board" in opened else {}),
        "batch_id": batch,
        "session_id": opened["session_id"],
        "description": opened["description"],
        **({"model_comparison": True} if opened.get("model_comparison") else {}),
        **({"member_control": controls} if controls else {}),
        **({"budget_id": opened["budget_id"]} if "budget_id" in opened else {}),
        **({"fork": public_fork_history(opened["fork"])} if "fork" in opened else {}),
        **(
            {"routes": RouteScheduler(journal, workspace).snapshot(batch, generation)}
            if opened.get("route_schedule") == 1
            else {}
        ),
        "state": state,
        "generation": generation,
        **({"generation_deadline": deadline} if deadline is not None else {}),
        **({"member_timeout_seconds": member_timeout} if member_timeout is not None else {}),
        "through_seq": events[-1]["seq"],
        "members": members,
    }
