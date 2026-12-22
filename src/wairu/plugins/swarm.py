"""Operator-enabled local review swarms for the lite tool dispatcher."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import sqlite3
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, ExitStack, nullcontext
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llmcore.exceptions import ConfigError

from wairu.plugins.base import ToolDefinition
from wairu.sessions.coding_pool import CodingPool, checked_destination
from wairu.sessions.deferred_tools import member_tool_schema, normalize_member_eager_tools, worker_tool_schema_from_config
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, SessionJournal, contract_digest, default_journal
from wairu.sessions.spending import (
    DEFAULT_CARD_SETTLEMENT_BATCH_SIZE, BudgetLedger, batch_card_settlements, format_usd, prepare_managed_coding_quote,
)
from wairu.sessions.swarm_addresses import inspect_worker_address, submit_worker_message
from wairu.sessions.swarm_broadcast import broadcast_message
from wairu.sessions.swarm_completed_members import is_foreground_swarm_effect, keeps_member_completions
from wairu.sessions.swarm_continuations import (
    continuation_records,
    continued_source_pins,
    current_member,
    member_ref,
)
from wairu.sessions.swarm_control import (
    StopBeforeDispatch,
    member_stops, read_dispatch_control, read_dispatch_hold, request_member_stop, request_members_stop, set_dispatch_hold,
)
from wairu.sessions.swarm_history import ParentHistory, WorkerTranscriptUnavailable
from wairu.sessions.recorded_provider import DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE, batch_provider_checkpoints
from wairu.sessions.swarm_index import (
    INDEX_READER,
    INDEX_READER_RUNE,
    bind_review_index,
    parse_review_index,
    preview_review_index,
    reviewed_index,
)
from wairu.sessions.swarm_evidence import (
    MISSING_FOREGROUND_READS, required_read_schema, validate_foreground_reads, validate_nested_read_targets,
)
from wairu.sessions.swarm_source import REVIEW_SOURCE_RECEIPTS, bind_review_files, reviewed_commits
from wairu.sessions.swarm_inbox import (
    WorkerInbox,
    restart_operator_input_pins,
    restart_operator_inputs_in,
    submit_message,
    withdraw_message,
)
from wairu.sessions.swarm_member_limits import MAX_MEMBERS, check_member_timeout
from wairu.sessions.swarm_parent import (
    SWARM_BATCH_LIMIT,
    board_draft_bindings,
    foreground_draft_bindings,
    recorded_swarm_result,
    require_parent_effect,
    swarm_batch_limit,
    validate_board_draft_grants,
    validate_foreground_draft_grants,
    validate_review_readers,
    validate_swarm_scope,
)
from wairu.sessions.swarm_nested import (
    TOOL as NESTED_REVIEW_TOOL,
)
from wairu.sessions.swarm_nested import (
    NESTED_COMPACTION_VERSION,
    NESTED_PEER_VERSION,
    NESTED_WAKE_VERSION,
    NESTED_WORKER_GUIDANCE_VERSION,
    has_nested_worker_guidance,
    nested_binding,
    nested_findings_from_config,
    nested_read_targets_from_config,
    nested_worker_system_from_config,
    validate_nested_depth,
    validate_nested_findings_policy,
    validate_nested_limit,
    validate_nested_read_policy,
)
from wairu.sessions.swarm_peer_groups import PEER_BROADCAST_VERSION, read_peer_group, revoke_peer_group
from wairu.sessions.swarm_peer_wakes import BUFFERED_WAKE_TOOLS, GUARDED_WAKE_TOOLS, next_peer_wake, revoke_peer_wake
from wairu.sessions.swarm_peers import PeerMessenger, peer_grant, revoke_peers
from wairu.sessions.coordination_roles import pinned_role_selector
from wairu.sessions.swarm_presets import preset_grants, preset_route_bindings, select_preset_workers, worker_profiles
from wairu.sessions.swarm_completed_members import RetainedSwarmResults
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm, swarm_parent_report
from wairu.sessions.swarm_retry import (
    MIXED_CHECKPOINT_RESUME,
    SCOPED_OWNER_RECOVERY,
    WORKTREE_CHECKPOINT_RESTART,
    can_refresh_writer_restart,
    can_restart_changed_writer,
    decline_retry,
    fresh_worker_selection,
    needs_replay_authority,
    next_retry,
    parent_retry_admission,
    read_retry,
    require_saved_worker_replies,
    retry_candidate,
    select_retry_members,
    unknown_retry_selection,
    validate_restart_checkout,
)
from wairu.sessions.swarm_roles import (
    WORKTREE_ROLE,
    admit_member_role,
    archive_worker_roles,
    bind_worker,
    check_role_assignment,
    freeze_readers,
    freeze_roles,
    manifest_roles,
    public_role,
    reader_catalog,
    read_worker_roles,
    role_packet,
    worker_info,
    worktree_instructions,
)
from wairu.sessions.swarm_routes import (
    OPERATOR_REPLAY_SCOPE,
    SWARM_POOL_VERSION,
    SWARM_SCOPED_ROLES_VERSION,
    SWARM_TOOL_SCHEMA_VERSION,
    SWARM_WRITER_ROLES_VERSION,
    MemberRoute,
    WorkerRoute,
    WorkerRouteChanged,
    canonical_worker_route,
    manifest_routes,
    pinned_route,
    pool_grant,
    read_member_route,
    split_worker_route,
    swarm_manifest_version,
    swarm_route_digest,
    verify_worker_efforts,
    worker_grant,
    workflow_review_route_records,
)
from wairu.sessions.swarm_scheduling import RouteScheduler, swarm_tree_route_scheduler
from wairu.sessions.swarm_streams import (
    BUFFERED_WORKER_CHECKPOINT,
    GUARDED_PEER_EFFECTS,
    GUARDED_WAKE_INPUTS,
    GUARDED_WORKER_INPUTS,
    GUARDED_WORKER_TRANSPORT,
    OPERATOR_WORKER_STREAM,
    RecordedWorker,
)
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    admitted_draft_check,
    bound_verifications,
    comparison_routes,
    operator_manifest,
    require_comparison_size,
    worker_generation_budget_from_config,
)
from wairu.sessions.swarm_required_paths import (
    ESCALATION_NEEDS_NEW_TURN, HOSTED_REQUIRED_PATH_PROGRESS, admitted_required_paths, admitted_retained_path_edits,
    partial_writer_edits, partial_writer_waits_for_owner, require_owned_edit_paths,
    validate_required_worktree_paths, worktree_paths_by_member,
)
from wairu.sessions.swarm_wake import block_wake, list_wakes, read_wake, request_wake, wake_ancestry, wake_compaction
from wairu.sessions.swarm_worktrees import (
    ASSIGNMENT_ID,
    FRESH_EDIT_GUIDANCE,
    FRESH_EDIT_MISSING,
    MISSING_REQUIRED_EDIT,
    REQUIRED_EDIT_MISSING,
    WorkerCheckout,
    bind_goal_handoff,
    count_worktree_writes,
    deferred_worktree_members,
    member_worktrees,
    required_edit_baseline,
    required_edit_members,
    required_worktree_positions,
    requires_exact_continuation,
    validate_required_edit_worktrees,
    worker_settlement,
    worktree_binding_digest,
)
from wairu.sessions.tool_routes import ToolRoute, current_tool_route, provider_tool_active, provider_tool_budgeted
from wairu.sessions.verified_goals import GoalConversationBusy, GoalRevisionChanged
from wairu.sessions.worktrees import WorkerCheckoutChanged, Worktrees

if TYPE_CHECKING:
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.sessions.swarm_view import ActiveSwarmProgress
    from wairu.sessions.tool_dispatch import ToolDispatcher


GENERATION_SECONDS = 2 * 60 * 60
ITEM = "{{item}}"
_OMITTED = object()
_SWARM_DESCRIPTION = (
    "Give independent code reviews to read-only workers. Send this call alone. "
    "Use {{item}} in the template for new reviews. Continue saved reviews by agent ID when offered. Continued results precede new items."
)


def expand_swarm_prompts(
    description: str, prompt_template: str, items: list[str], *, minimum: int = 2,
    worktrees: list[str | None] | None = None,
) -> list[str]:
    """Validate the whole new-member batch before admitting its first worker."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a nonempty string")
    if not isinstance(prompt_template, str) or ITEM not in prompt_template:
        raise ValueError("prompt_template must contain {{item}}")
    if not isinstance(items, list) or not minimum <= len(items) <= MAX_MEMBERS:
        raise ValueError(f"items must contain {minimum} to {MAX_MEMBERS} entries")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError("each item must be a nonempty string")
    prompts = [prompt_template.replace(ITEM, item) for item in items]
    normalized = [prompt.strip() for prompt in prompts]
    counts = Counter(normalized)
    if len(counts) != len(prompts):
        error = "expanded worker prompts must be distinct unless the repeated assignments have separate managed worktrees"
        if not isinstance(worktrees, list) or len(worktrees) != len(prompts):
            raise ValueError(error)
        repeated = [
            assignment for prompt, assignment in zip(normalized, worktrees, strict=True) if counts[prompt] > 1
        ]
        if any(not isinstance(assignment, str) or not ASSIGNMENT_ID.fullmatch(assignment) for assignment in repeated):
            raise ValueError(error)
        if len(set(repeated)) != len(repeated):
            raise ValueError(error)
    return prompts


def _review_inputs(description, template, items, resume_agent_ids, *, minimum=2, worktrees=None):
    items = [] if items is _OMITTED else items
    raw = {} if resume_agent_ids is _OMITTED else resume_agent_ids
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a nonempty string")
    if not isinstance(raw, dict) or not isinstance(items, list):
        raise ValueError("resume_agent_ids must be an object and items must be an array")
    if len(raw) + len(items) > MAX_MEMBERS:
        raise ValueError(f"A swarm accepts at most {MAX_MEMBERS} combined members")
    instructions = {}
    for key, prompt in raw.items():
        ref = key.strip() if isinstance(key, str) else key
        member_ref(ref)
        if ref in instructions:
            raise ValueError("Repeated agent ID")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Each continuation requires a nonempty instruction")
        instructions[ref] = prompt
    if items or not instructions:
        prompts = expand_swarm_prompts(
            description, template, items, minimum=1 if instructions else minimum, worktrees=worktrees,
        )
    else:
        if template is not None and (not isinstance(template, str) or ITEM not in template):
            raise ValueError("prompt_template must contain {{item}}")
        prompts = []
    return items, prompts, instructions


def _same_review_policy(opening, current) -> bool:
    saved = opening.get("policy")
    if saved == current:
        return True
    if not isinstance(saved, dict):
        return False
    inherited = opening.get("inherited_worker_route") or (
        any(source["authority"] == "inherited" for source in continuation_records(opening))
        and all(map(pinned_route, manifest_routes(opening)))
    )
    if not inherited:
        return False
    # The worker's verified route replaces the startup provider and model.
    fallback = {"provider", "model"}
    return {k: v for k, v in saved.items() if k not in fallback} == {
        k: v for k, v in current.items() if k not in fallback
    }


def _fresh_route_authority(route, fork, inherited) -> str:
    if fork:
        return "parent"
    if inherited:
        return "inherited"
    return "grant" if route else "session"


@dataclass(frozen=True)
class TerminalSwarmGrant:
    workspace: str
    session: str
    scope: dict = field(repr=False)
    accept_attached_retries: bool = False
    accept_worker_wakes: bool = False


@dataclass(frozen=True)
class ContinuedWriter:
    binding: dict
    checkpoint: dict
    manifest: dict
    exact_checkpoint: bool
    retained_edits: list[dict] | None
    darwin_engine: dict | None
    output_truncated: bool


class LocalSwarm:
    """A dynamic ToolSource owned by one Lite session."""

    name = "subagents"

    def __init__(
        self,
        dispatcher: ToolDispatcher,
        plugin: SubagentsPlugin,
        *,
        journal: SessionJournal | None = None,
        runtime=None,
        worker_capture=None,
        worker_compaction_config=None,
        worker_darwin_config=None,
        spec_config=None,
        worktree_catalog_digest=None,
        on_batch_receipt=None,
        on_worker_receipt=None,
        recorded_parent: Callable[[], bool] | None = None,
    ) -> None:
        self.runtime = runtime
        self.worker_capture = worker_capture
        self._on_batch_receipt = on_batch_receipt
        self._on_worker_receipt = on_worker_receipt
        self._recorded_parent = recorded_parent
        self._worker_compaction_config = worker_compaction_config or {}
        self._worker_darwin_config = worker_darwin_config or {}
        self._spec_config = spec_config or {}
        self._worktree_catalog_digest = worktree_catalog_digest
        self.worker_compaction = None
        self.member_timeout_seconds: int | None = None
        self.max_batches_per_turn = 0
        self.nested_reviewers: int | None = None
        self.nested_depth: int | None = None
        self.nested_read_policy: str | None = None
        self.nested_read_targets = False
        self.nested_findings_policy: dict | None = None
        self._nested_worker_system = _OMITTED
        self.nested_compaction: int | None = None
        self.nested_peers: int | None = None
        self.nested_peer_group: str | None = None
        self.nested_peer_wakes: int | None = None
        self.role_grants: tuple[str, ...] = ()
        self._worker_role_bindings: dict = {}
        self._archived_roles: dict = {}
        self.worker_preset: dict | None = None
        self._preset_routes: dict[str, WorkerRoute] = {}
        self.worktree_grants: tuple[str, ...] = ()
        self.required_edit_worktrees: tuple[str, ...] = ()
        self.required_worktree_paths: dict[str, list[str]] = {}
        self.review_readers: tuple[str, ...] = ()
        self.require_reads = False
        self._worker_tool_schema: dict = {}
        self.darwin_worker_policy: dict | None = None
        self.darwin_follow_history_bytes: int | None = None
        self.board_draft_checks: dict = {}
        self.foreground_draft_checks: dict = {}
        self.code_index: str | None = None
        self.dispatcher = dispatcher
        self.plugin = plugin
        self._keep_journal_open = getattr(plugin, "keep_journal_open", True)
        self._journal_append_batch_size = getattr(plugin, "journal_append_batch_size", 1)
        self._card_settlement_batch_size = getattr(plugin, "card_settlement_batch_size", DEFAULT_CARD_SETTLEMENT_BATCH_SIZE)
        self._provider_checkpoint_batch_size = getattr(
            plugin, "provider_checkpoint_batch_size", DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE,
        )
        self.journal = journal or default_journal()
        self._enabled_for: str | None = None
        self.allow_fork = False
        self.allow_peers = False
        self.peer_group: str | None = None
        self.task_board: dict | None = None
        self.task_proposals: int | None = None
        self.accept_attached_retries = False
        self.accept_worker_wakes = False
        self._peer_wake_task: asyncio.Task | None = None
        self._peer_wake_requested = False
        self._wake_parent: LocalSwarm | None = None
        self._active_peers = False
        self.route_grants: tuple[str, ...] = ()
        self.worker_default: WorkerRoute | None = None
        self.budget_id: str | None = None
        self.guarded_streams = False
        self._history: ParentHistory | None = None
        self._history_error = "No completed parent history was captured for this turn"
        self._running = False
        self._active_batch: tuple[SwarmReceipts, str | None] | None = None
        self._tool = ToolDefinition(
            name="agent_swarm",
            description=_SWARM_DESCRIPTION,
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "prompt_template", "items"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "prompt_template": {"type": "string", "pattern": r"\{\{item\}\}"},
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": MAX_MEMBERS,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
            handler=self._model_run,
            requires_approval=True,
            risk_level="high",
            exclusive=True,
        )

    @property
    def enabled(self) -> bool:
        parent = self._wake_parent
        return (
            self._enabled_for is not None and self._enabled_for == self.dispatcher.session_id
            and (parent is None or (
                parent.enabled and parent.peer_group == self.peer_group
                and parent.route_grants == self.route_grants and parent.allow_fork == self.allow_fork
                and (parent.worker_default and parent.worker_default.grant) == (self.worker_default and self.worker_default.grant)
            ))
        )

    def set_enabled(
        self,
        enabled: bool,
        *,
        allow_fork: bool = False,
        allow_peers: bool = False,
        peer_group: str | None = None,
        task_board: dict | None = None,
        task_proposals: int | None = None,
        accept_attached_retries: bool = False,
        accept_worker_wakes: bool = False,
        budget_id: str | None = None,
        routes: list[str] | None = None,
        roles: list[str] | None = None,
        archive_roles: bool = False,
        worker_role_bindings: dict | None = None,
        guarded_streams: bool = False,
        worktree_grants: list[str] | None = None,
        required_edit_worktrees: list[str] | None = None,
        required_worktree_paths: dict[str, list[str]] | None = None,
        review_readers: list[str] | None = None,
        require_reads: bool = False,
        board_draft_checks: dict | None = None,
        foreground_draft_checks: dict | None = None,
        nested_reviewers: int | None = None,
        nested_depth: int | None = None,
        nested_read_policy: object = _OMITTED,
        nested_read_targets: object = _OMITTED,
        nested_findings_policy: object = _OMITTED,
        nested_worker_system: object = _OMITTED,
        worker_preset: dict | None = None,
        worker_preset_routes: list[dict] | None = None,
        worker_default: str | dict | None = None,
        code_index: str | None = None,
        member_timeout_seconds: int | None = None,
        max_batches_per_turn: int = 0,
        worker_tool_schema: dict | None = None,
        allow_darwin_workers: bool = False,
        darwin_worker_policy: dict | None = None,
        darwin_follow_history_bytes: int | None = None,
    ) -> None:
        from wairu.sessions.swarm_compaction import worker_compaction_policy
        from wairu.sessions.swarm_task_proposals import SPEC_BOARD_TASKS

        swarm_batch_limit(max_batches_per_turn)
        if member_timeout_seconds is not None:
            check_member_timeout(member_timeout_seconds)
        if review_readers is not None:
            validate_review_readers(review_readers)
        if require_reads:
            if (require_reads is not True or worktree_grants or task_board or allow_peers or peer_group
                    or nested_reviewers):
                raise ValueError("Required reads need independent read-only Swarm assignments")
            review_readers = sorted(set(review_readers or ()) | {"read_file_lines"})
        schema_policy = {}
        if enabled and (guarded_streams or not (allow_peers or peer_group)):
            if worker_tool_schema is not None:
                schema_policy = worker_tool_schema
            elif self._recorded_parent is not None and self._recorded_parent():
                schema_policy = self._configured_worker_tool_schema()
        compaction = worker_compaction_policy(self._worker_compaction_config) if enabled else None
        if routes is not None:
            routes = [canonical_worker_route(route) for route in routes]
        if enabled and code_index is not None:
            parse_review_index(code_index)
            if not self.dispatcher.coding_loop or nested_reviewers:
                raise ValueError("Swarm code search requires independent recorded workers in the Lite coding loop")
        profiles = worker_profiles(worker_preset) if worker_preset is not None else {}
        memory_profiles = any("memory" in profile for profile in profiles.values())
        if profiles:
            preset_routes, preset_roles = preset_grants(profiles)
            if (not enabled or allow_fork or worktree_grants
                    or (routes is not None and routes != preset_routes) or (roles is not None and roles != preset_roles)):
                raise ValueError("A swarm preset supplies its own routes and roles for independent read-only workers")
            routes, roles = preset_routes, preset_roles
            if memory_profiles:
                from wairu.sessions.swarm_memory import require_separate_worker_storage
                from wairu.sessions.tool_dispatch import supports_request_guidance

                if (not guarded_streams or not budget_id or not self.dispatcher.coding_loop
                        or not supports_request_guidance(self.dispatcher._llmcore)
                        or any((allow_peers, peer_group, task_board, nested_reviewers, accept_worker_wakes, code_index))):
                    raise ValueError("Persona memory needs independent guarded Lite workers with a workspace budget.")
                workspace = str(Path.cwd().resolve())
                require_separate_worker_storage(self.journal, workspace, self.dispatcher._llmcore)
        elif worker_preset_routes is not None:
            raise ValueError("Saved worker routes require a swarm preset")
        default_route = None
        if enabled and worker_default is not None:
            saved = read_member_route(worker_default) if isinstance(worker_default, dict) else None
            grant = saved.grant if saved is not None else worker_default
            default_route = self._bind_worker_default(
                grant, routes or (), worker_preset, budget_id, guarded_streams,
                listed_effort=isinstance(saved, MemberRoute) and saved.listed_effort,
                pin_destination=isinstance(saved, MemberRoute) and saved.destination_revision is not None,
            )
            if saved is not None and default_route != saved:
                raise ValueError("The recorded default worker route changed after admission")
        if enabled and nested_reviewers is not None:
            validate_nested_limit(nested_reviewers)
            if not guarded_streams or not budget_id or worktree_grants:
                raise ValueError("Nested reviews require guarded read-only workers and a workspace budget")
            config = getattr(self.dispatcher._llmcore, "config", {}) or {}
            settings = config.get("wairu", {}).get("subagents", {})
            if nested_read_policy is _OMITTED:
                nested_read_policy = settings.get("nested_read_policy", "optional")
            if nested_read_policy is not None:
                nested_read_policy = validate_nested_read_policy(nested_read_policy)
            if nested_read_targets is _OMITTED:
                nested_read_targets = nested_read_targets_from_config(settings, nested_read_policy)
            if nested_read_policy == "required" and review_readers is not None and "read_file_lines" not in review_readers:
                raise ValueError("Required nested reads need the numbered workspace reader")
            if nested_findings_policy is _OMITTED:
                nested_findings_policy = nested_findings_from_config(
                    settings, nested_read_policy, config.get("wairu", {}).get("protocol", {}),
                ) if review_readers is None or "read_file_lines" in review_readers else None
            elif nested_findings_policy is not None:
                validate_nested_findings_policy(nested_findings_policy, nested_read_policy)
            if nested_worker_system is _OMITTED:
                nested_worker_system = nested_worker_system_from_config(settings, self.runtime)
        if enabled and nested_depth is not None:
            validate_nested_depth(nested_depth)
            if nested_reviewers is None:
                raise ValueError("Nested depth requires --nested-reviewers")
        if enabled and nested_reviewers is None and nested_read_policy is not _OMITTED and nested_read_policy is not None:
            raise ValueError("A nested read policy requires --nested-reviewers")
        if enabled and nested_reviewers is None and nested_findings_policy not in (_OMITTED, None):
            raise ValueError("A nested findings policy requires --nested-reviewers")
        if enabled and nested_read_targets is not _OMITTED and (
            type(nested_read_targets) is not bool
            or (nested_read_targets and (nested_reviewers is None or nested_read_policy != "required" or require_reads))
        ):
            raise ValueError("Nested source targets require a root Swarm grant with required nested reads.")
        if enabled and worktree_grants:
            if any(not isinstance(key, str) or not ASSIGNMENT_ID.fullmatch(key) for key in worktree_grants):
                raise ValueError("Supply managed worktree assignment IDs")
        if enabled and (required_edit_worktrees is not None or required_worktree_paths is not None):
            if not self.dispatcher.coding_loop:
                raise ValueError("Required worktree edits need the recorded Lite coding loop")
            if required_edit_worktrees is not None:
                validate_required_edit_worktrees(required_edit_worktrees, worktree_grants or ())
            if required_worktree_paths is not None:
                validate_required_worktree_paths(required_worktree_paths, worktree_grants or ())
                manager = Worktrees(self.journal, Path.cwd())
                for assignment, paths in required_worktree_paths.items():
                    require_owned_edit_paths(manager.show(assignment), paths)
        if enabled and guarded_streams:
            if not budget_id or not self._can_guard_workers() or not self._can_stop_members():
                raise ValueError("Guarded workers require a workspace budget and saved scheduled native streaming support")
        if enabled and (allow_darwin_workers or darwin_worker_policy is not None):
            if not worktree_grants:
                raise ValueError("Grant a managed worktree to enable Darwin workers")
            if allow_darwin_workers:
                from wairu.sessions.swarm_darwin import admit_darwin_binding
                from wairu.sessions.swarm_darwin_archive import DEFAULT_FOLLOW_HISTORY_BYTES

                if not self._recorded_parent or not self._recorded_parent():
                    raise ValueError("Enable turn recording before granting Darwin workers")
                if not guarded_streams and (budget_id or allow_peers or peer_group or not self.plugin.buffered_worker_store()):
                    raise ValueError("Darwin workers require recorded phases. Enable guarded streaming for budgeted or peer batches.")
                darwin_worker_policy = admit_darwin_binding(
                    self.dispatcher._llmcore, self._worker_darwin_config, self.runtime, guarded=guarded_streams,
                    pooled=isinstance(default_route, CodingPool) or any(pool_grant(route) for route in routes or ()),
                )
                darwin_follow_history_bytes = self._worker_darwin_config.get("follow_history_bytes", DEFAULT_FOLLOW_HISTORY_BYTES)
            if darwin_follow_history_bytes is not None or allow_darwin_workers:
                from wairu.sessions.swarm_darwin_archive import validate_follow_history_bytes

                validate_follow_history_bytes(darwin_follow_history_bytes)
        elif enabled and darwin_follow_history_bytes is not None:
            raise ValueError("A Darwin history limit requires a recorded Darwin worker grant")
        output_limit = None
        if enabled and budget_id is not None:
            balance = BudgetLedger(self.journal, str(Path.cwd().resolve())).status(budget_id)
            if profiles:
                output_limit = balance["output_token_limit"]
        for grant in routes or []:
            if pool_grant(grant):
                supports_pools = getattr(self.plugin, "supports_guarded_worker_pools", None)
                if not guarded_streams or not callable(supports_pools) or supports_pools() is not True:
                    raise ValueError("A swarm pool requires a budget and llmcore guarded pool streaming")
            else:
                split_worker_route(grant)
        if enabled and (allow_peers or peer_group) and not self._can_steer():
            raise ValueError("Peer messaging requires native steering support")
        if enabled and accept_worker_wakes and not self._can_steer():
            raise ValueError("Worker wakes require native steering support")
        if enabled and peer_group is not None:
            peer_group = read_peer_group(
                self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, peer_group,
            )["id"]
        if enabled and task_board is not None:
            from wairu.sessions.swarm_tasks import read_board, validate_binding

            validate_binding(task_board)
            if not guarded_streams or not self.dispatcher.coding_loop:
                raise ValueError("Task boards require a recorded Lite parent and guarded native workers")
            read_board(self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, task_board["id"])
        if enabled and task_proposals is not None:
            from wairu.sessions.swarm_task_proposals import SUPPORTED_PROTOCOLS

            if (not task_board or type(task_proposals) is not int or task_proposals not in SUPPORTED_PROTOCOLS
                or not self.dispatcher.supports_board_proposals()):
                raise ValueError("Task proposals require an enrolled board and native feedback without tool hooks")
        if enabled and board_draft_checks is not None:
            validate_board_draft_grants(board_draft_checks, worktree_grants, task_proposals)
        if enabled and foreground_draft_checks is not None:
            validate_foreground_draft_grants(foreground_draft_checks, worktree_grants)
            if not self.dispatcher.coding_loop or task_board:
                raise ValueError("Foreground draft checks require the recorded Lite coding loop outside a task board")
        pins = {}
        archived_roles = {}
        if enabled and archive_roles and roles and worker_role_bindings is None:
            worker_role_bindings = archive_worker_roles(self.runtime, roles, worktrees=worktree_grants)
            roles = list(worker_role_bindings)
        if enabled and worker_role_bindings is not None:
            archived_roles = read_worker_roles(roles, worker_role_bindings, worktrees=worktree_grants)
        for selector in roles or []:
            bound = archived_roles[selector] if archived_roles else bind_worker(self.runtime, selector)
            if bound.descriptor.output == WORKTREE_ROLE and not worktree_grants:
                raise ValueError("Grant a managed worktree before enabling a coding role")
            pinned = pinned_role_selector(bound)
            pins[pinned.partition("@")[0]] = pinned
        if memory_profiles:
            from wairu.sessions.swarm_memory import check_worker_memory_profiles

            check_worker_memory_profiles(self.journal, workspace, profiles, self.runtime, archived_roles=archived_roles)
        preset_pins = {}
        if profiles:
            saved_pins = preset_route_bindings(profiles, worker_preset_routes) if worker_preset_routes is not None else {}
            for grant in routes or ():
                saved_route = saved_pins.get(grant)
                pin_destination = guarded_streams or bool(
                    isinstance(saved_route, MemberRoute) and saved_route.destination_revision
                )
                preset_pins[grant] = self._preview_route(
                    grant, output_limit, guarded_streams, pin_destination=pin_destination,
                    listed_effort=isinstance(saved_route, MemberRoute) and saved_route.listed_effort,
                )
            if not saved_pins and not guarded_streams:
                preset_pins = dict(zip(preset_pins, self._pin_direct_worker_destinations(preset_pins.values()), strict=True))
        if profiles and not all(pinned_route(route) for route in preset_pins.values()):
            raise ValueError("Swarm presets require configured worker route identities")
        if worker_preset_routes is not None and [route.record() for route in preset_pins.values()] != worker_preset_routes:
            raise ValueError("The swarm preset's configured routes changed after admission")
        if self._active_peers and self._active_batch and not (allow_peers and enabled):
            receipt, _ = self._active_batch
            revoke_peers(self.journal, receipt.workspace, receipt.parent, receipt.id, receipt.generation)
        self.allow_peers = enabled and allow_peers
        self.worker_compaction = compaction
        self.member_timeout_seconds = member_timeout_seconds if enabled else None
        self.max_batches_per_turn = max_batches_per_turn if enabled else 0
        self.nested_reviewers = nested_reviewers if enabled else None
        self.nested_depth = nested_depth if enabled else None
        self.nested_read_policy = nested_read_policy if self.nested_reviewers else None
        self.nested_read_targets = enabled and nested_read_targets is True
        self.nested_findings_policy = nested_findings_policy if self.nested_reviewers else None
        self._nested_worker_system = nested_worker_system if self.nested_reviewers is not None else _OMITTED
        self.nested_compaction = NESTED_COMPACTION_VERSION if self.nested_reviewers and compaction else None
        self.nested_peers = NESTED_PEER_VERSION if self.nested_reviewers and self.allow_peers else None
        self.peer_group = peer_group if enabled else None
        self.nested_peer_group = self.peer_group if self.nested_reviewers else None
        self.nested_peer_wakes = NESTED_WAKE_VERSION if self.nested_peer_group else None
        self.task_board = task_board if enabled else None
        self.task_proposals = task_proposals if enabled else None
        self.accept_attached_retries = enabled and accept_attached_retries
        self.accept_worker_wakes = enabled and accept_worker_wakes
        self.route_grants = tuple(dict.fromkeys(routes or [])) if enabled else ()
        self.worker_default = default_route
        self.worker_preset = deepcopy(worker_preset)
        self._preset_routes = preset_pins
        self.budget_id = budget_id if enabled else None
        self.guarded_streams = enabled and guarded_streams
        self.worktree_grants = tuple(dict.fromkeys(worktree_grants or [])) if enabled else ()
        self.required_edit_worktrees = tuple(required_edit_worktrees or ()) if enabled else ()
        self.required_worktree_paths = deepcopy(required_worktree_paths or {}) if enabled else {}
        self.review_readers = tuple(review_readers or ()) if enabled else ()
        self.require_reads = enabled and require_reads
        self.board_draft_checks = deepcopy(board_draft_checks or {}) if enabled else {}
        self.foreground_draft_checks = deepcopy(foreground_draft_checks or {}) if enabled else {}
        self.code_index = code_index if enabled else None
        self._enabled_for = self.dispatcher.session_id if enabled else None
        self._worker_tool_schema = deepcopy(schema_policy)
        self.darwin_worker_policy = deepcopy(darwin_worker_policy) if enabled else None
        self.darwin_follow_history_bytes = darwin_follow_history_bytes if enabled else None
        self.allow_fork = enabled and allow_fork
        self._history = None
        properties = self._tool.parameters["properties"]
        if self.darwin_worker_policy:
            properties["member_engines"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                "items": {"enum": [None, "lite", "darwin"]},
                "description": "One engine per fresh item or board task. Use darwin for an item with a granted managed "
                               "worktree. Use lite or null for the normal Lite worker.",
            }
        else:
            properties.pop("member_engines", None)
        if self._worker_tool_schema:
            properties["member_tool_schema_eager"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                "items": {"anyOf": [
                    {"type": "array", "uniqueItems": True, "items": {"type": "string", "minLength": 1}},
                    {"type": "null"},
                ]},
                "description": "Initial permitted Lite tools per fresh item or board task in order. "
                               "Use null to inherit the profile or [] to start with tool discovery.",
            }
        else:
            properties.pop("member_tool_schema_eager", None)
        description = _SWARM_DESCRIPTION
        if self.review_readers:
            description += " Independent reviewers can use these workspace readers: " + ", ".join(self.review_readers) + "."
        if any("memory" in profile for profile in profiles.values()):
            description += (
                " Assignments using an owner-memory profile return an owner_review receipt. "
                "Their reports are available in the owner's Swarm results."
            )
        if self.member_timeout_seconds is not None:
            description += f" Each reviewer has an operator-set time limit of {self.member_timeout_seconds} seconds."
        if self.task_board:
            description += f" Workers can claim and submit tasks on the enrolled board {self.task_board['id']}."
        if self.task_proposals == SPEC_BOARD_TASKS:
            description += " Use board_tasks with imported IDs and revisions from team_task_board for pinned assignments."
            properties["board_tasks"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                "items": {"type": "object", "additionalProperties": False, "required": ["id", "expected_revision"],
                          "properties": {"id": {"type": "string", "pattern": r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"},
                                         "expected_revision": {"type": "integer", "minimum": 1}}},
                "description": "One ready imported task per worker. Omit items, resume_agent_ids and fork. "
                               "Omit prompt_template or use the literal {{item}}.",
            }
        else:
            properties.pop("board_tasks", None)
        if self.worktree_grants:
            description += " Assign a granted worktree to a fresh item to authorize scoped file edits."
            if self.required_edit_worktrees:
                description += (" These worktrees require a verified native edit before delivery: "
                                + ", ".join(self.required_edit_worktrees) + ".")
            if self.required_worktree_paths:
                description += (" A writer must edit every file named for its assigned worktree: "
                                + json.dumps(self.required_worktree_paths, ensure_ascii=True) + ".")
            properties["member_worktrees"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                "items": {"enum": [None, *self.worktree_grants]},
                "description": "One managed worktree ID per fresh item, or null for an ordinary reviewer.",
            }
        else:
            properties.pop("member_worktrees", None)
        if self.max_batches_per_turn:
            description += (
                f" The new batch limit for this turn is {self.max_batches_per_turn}. "
                "Read the saved results before asking for more workers."
            )
        self._tool.description = description
        support = getattr(self.plugin, "supports_continuations", None)
        if enabled and callable(support) and support() is True:
            self._tool.parameters["required"] = ["description"]
            properties["items"]["minItems"] = 0
            continuation = ("Map worker agent IDs to new instructions. Continued workers see their own prior conversation "
                            "and precede fresh items.")
            if self.required_worktree_paths:
                continuation += (" A saved writer can finish missing file edits under its original required file grant. "
                                 "Wairu preserves the already verified edits for that repair.")
            if self.darwin_worker_policy:
                continuation += " Continue an admitted Darwin writer to keep its recorded engine policy."
            properties["resume_agent_ids"] = {
                "type": "object",
                "maxProperties": MAX_MEMBERS,
                "additionalProperties": {"type": "string", "minLength": 1},
                "description": continuation,
            }
        else:
            self._tool.parameters["required"] = ["description", "prompt_template", "items"]
            properties["items"]["minItems"] = 2
            properties.pop("resume_agent_ids", None)
        if "board_tasks" in properties:
            self._tool.parameters["required"] = ["description"]
        if self.require_reads:
            self._tool.description += " Every item requires pinned numbered source ranges before its report can complete."
            properties.pop("resume_agent_ids", None)
            properties["items"]["minItems"] = 1
            properties["member_required_reads"] = required_read_schema(MAX_MEMBERS)
            self._tool.parameters["required"] = ["description", "prompt_template", "items", "member_required_reads"]
        else:
            properties.pop("member_required_reads", None)
        if self.nested_read_targets:
            properties["items"]["minItems"] = 1
            properties["nested_read_targets"] = {
                **required_read_schema(1)["items"],
                "description": "Approved workspace-relative inclusive source ranges for all child assignments in this batch. "
                               "For a findings follow-up, select ranges from required_findings_swarm_gaps.",
            }
        else:
            properties.pop("nested_read_targets", None)
        self.role_grants = tuple(pins.values()) if enabled else ()
        self._worker_role_bindings = deepcopy(worker_role_bindings) if archived_roles else {}
        self._archived_roles = archived_roles
        if self.role_grants and not profiles:
            role_description = "One role per fresh item in input order. Use null for the ordinary worker."
            if archived_roles:
                descriptions = []
                for selector, bound in archived_roles.items():
                    name = bound.persona.name if hasattr(bound, "persona") else bound.descriptor.name
                    kind = "managed writer" if bound.descriptor.output == WORKTREE_ROLE else "reviewer"
                    descriptions.append(f"{name} ({kind}): {selector}")
                role_description += "\n" + "\n".join(descriptions)
            properties["role"] = {
                "type": "string", "enum": list(self.role_grants),
                "description": "Use this granted review role for every fresh item.",
            }
            properties["member_roles"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                "items": {"anyOf": [{"type": "string", "enum": list(self.role_grants)}, {"type": "null"}]},
                "description": role_description,
            }
        else:
            properties.pop("role", None)
            properties.pop("member_roles", None)
        if self.route_grants and not profiles:
            choice = {"type": "string", "enum": list(self.route_grants)}
            route_description = "Use this route for every fresh member."
            if self.budget_id is not None and len(self.route_grants) == 1:
                route_description += " Independent fresh members use the only granted route when no route is specified."
            properties["model"] = {
                **choice,
                "description": route_description,
            }
            properties["member_models"] = {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_MEMBERS,
                "items": choice,
                "description": "One granted route per item in input order. Use without model or fork.",
            }
        else:
            properties.pop("model", None)
            properties.pop("member_models", None)
        if profiles:
            choice = {"type": "string", "enum": list(profiles)}
            properties["worker"] = {**choice, "description": f"Worker profile for every fresh item. The default is {worker_preset['default']}."}
            properties["member_workers"] = {
                "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS, "items": choice,
                "description": "One named worker profile per fresh item in order. Use without worker.",
            }
        else:
            properties.pop("worker", None)
            properties.pop("member_workers", None)
        if self.allow_fork:
            properties["fork"] = {
                "type": "boolean",
                "description": "Give each worker a private copy of the completed conversation before this turn.",
            }
        else:
            properties.pop("fork", None)

    def review_scope(self, *, workspace_only: str | None = None):
        scoped, policy = self.plugin.review_scope(
            **({"workspace_only": workspace_only} if workspace_only is not None else {}),
            **({"granted_readers": self.review_readers} if self.review_readers else {}),
        )
        if self.require_reads and not policy.get("readers", {}).get("read_file_lines"):
            raise ValueError("Required source ranges need read_file_lines in the worker's workspace policy")
        return scoped, policy

    def preview_code_index(self, reference):
        if self.dispatcher.tool_allowlist is not None and "search_code" not in self.dispatcher.tool_allowlist:
            raise ValueError("The active persona does not grant code search")
        scoped, _ = self.review_scope()
        return preview_review_index(self.journal, str(Path.cwd().resolve()), scoped, reference)

    def inspect_roles(self, selector=None, *, index_reader=_OMITTED):
        scoped, _ = self.review_scope()
        problem = None
        if index_reader is _OMITTED:
            index_reader = None
            if self.code_index:
                try:
                    index_reader = self.preview_code_index(self.code_index)
                except (OSError, ValueError, sqlite3.Error) as exc:
                    problem = str(exc)
        if index_reader:
            scoped = [*scoped, (index_reader.definition(), None)]
        try:
            writer_tools, _ = self.plugin.worktree_scope()
        except ValueError:
            writer_tools = ()
        info = worker_info(self.runtime, selector, scoped=scoped, writer_tools=writer_tools)
        for row in ([info] if selector else info):
            if index_reader and INDEX_READER in row.get("reader_tools", ()):
                row["code_index_grant"] = index_reader.grant.copy()
            elif problem and INDEX_READER_RUNE in (*row["required_runes"], *row["suggested_runes"]):
                row["code_index_error"] = problem
        return info

    async def board_status_text(self, board: str) -> str:
        from wairu.sessions.swarm_tasks import format_board, read_board

        view = await asyncio.to_thread(read_board, self.journal, str(Path.cwd().resolve()),
                                       self.dispatcher.session_id, board)
        return format_board(view)

    def active_batch_scope(self) -> tuple[SessionJournal, str, str] | None:
        if self._active_batch is None:
            return None
        receipt, _ = self._active_batch
        return self.journal, receipt.workspace, receipt.id

    async def active_progress(
        self, after: ActiveSwarmProgress | None = None,
    ) -> tuple[ActiveSwarmProgress | None, str | None]:
        """Follow worker receipts and refresh scheduler activity between receipt writes."""
        from wairu.sessions.swarm_view import ActiveSwarmProgress, format_swarm_progress

        active = self._active_batch
        if active is None:
            return None, ""
        receipt, _ = active
        generation = receipt.generation
        revision = (receipt.id, generation, receipt.tail)
        now = asyncio.get_running_loop().time()
        if after is not None and after.revision == revision:
            if after.recheck_at is None or now < after.recheck_at:
                return after, None
            routes, dispatch = await asyncio.to_thread(
                self._read_active_schedule, receipt.workspace, receipt.id, generation,
            )
            roster = {**after.roster, "routes": routes, "dispatch_control": dispatch is not None,
                      "dispatch_paused_at": dispatch["paused_at"] if dispatch is not None else None}
        else:
            saved = await asyncio.to_thread(read_swarm, self.journal, receipt.workspace, receipt.id)
            if saved["state"] != "open" or saved["generation"] != generation:
                return None, ""
            roster = {key: saved[key] for key in ("generation", "routes", "dispatch_control", "dispatch_paused_at") if key in saved}
            roster["members"] = [
                {
                    "ordinal": member["ordinal"], "state": member["state"], "generation": member.get("generation", 1),
                    **({"dispatch_state": member["dispatch_state"]} if "dispatch_state" in member else {}),
                    "retained_completion": member.get("retained_completion", False),
                    "result_settlement_pending": member.get("result_settlement_pending", False),
                    "result": {"timed_out": (member.get("result") or {}).get("timed_out") is True},
                }
                for member in saved["members"]
            ]
        if self._active_batch is not active or receipt.generation != generation:
            return None, ""
        recheck_at = asyncio.get_running_loop().time() + 1 if "routes" in roster else None
        return ActiveSwarmProgress(revision, roster, recheck_at), format_swarm_progress(roster)

    def _read_active_schedule(self, workspace, batch, generation):
        routes = RouteScheduler(self.journal, workspace).snapshot(batch, generation)
        dispatch = read_dispatch_control(self.journal, batch)
        return routes, dispatch if dispatch is not None and dispatch["generation"] == generation else None

    async def status_text(self) -> str:
        """Snapshot the active batch and workspace ledger without taking the coordinator lease."""
        from wairu.sessions.swarm_view import format_route_capacity, format_swarm_progress

        if not self.enabled:
            return "Local swarm off."
        lines = ["Local swarm on."]
        if self.max_batches_per_turn:
            lines.append(f"New batch limit per recorded turn · {self.max_batches_per_turn}.")
        if self.member_timeout_seconds is not None:
            lines.append(f"Reviewer time limit {self.member_timeout_seconds:,} seconds after start.")
        if self.worker_preset:
            lines.append(f"Worker preset {self.worker_preset['name']} (default {self.worker_preset['default']}).")
        if isinstance(self.worker_default, CodingPool):
            lines.append(f"Default worker route · {self.worker_default.grant}")
        elif self.worker_default:
            lines.append(f"Default worker route · {self.worker_default.instance}:{self.worker_default.model}")
        if self.role_grants:
            lines.append("Granted roles: " + ", ".join(self.role_grants))
        if self.darwin_worker_policy:
            lines.append("Darwin engine available for assignments with a granted worktree.")
        if self.required_edit_worktrees:
            lines.append("Required edits for worktrees " + ", ".join(self.required_edit_worktrees))
        if self.required_worktree_paths:
            lines.extend(f"Required files · {assignment} · {json.dumps(paths, ensure_ascii=True)}"
                         for assignment, paths in self.required_worktree_paths.items())
        if self.foreground_draft_checks:
            checks = ", ".join(f"{assignment}={pin['check']}" for assignment, pin in self.foreground_draft_checks.items())
            lines.append(f"Worktree draft checks {checks}")
        if self.allow_peers:
            lines.append("New batches can exchange peer observations.")
        if self.peer_group:
            lines.append(f"Peer group {self.peer_group}.")
        if self.task_board:
            lines.append(f"Enrolled task board {self.task_board['id']}.")
        if self.route_grants:
            lines.append("Granted routes: " + ", ".join(self.route_grants))
        if self.guarded_streams:
            lines.append("Guarded native streaming enabled for new batches.")
        if self.require_reads:
            lines.append("New read-only batches require numbered source evidence for every worker.")
        if self.allow_fork:
            lines.append("Parent-history forks are enabled for this session.")
        budget_id = self.budget_id
        workspace = str(Path.cwd().resolve())
        if self._active_batch is not None:
            receipt, budget_id = self._active_batch
            workspace = receipt.workspace
            roster = await asyncio.to_thread(read_swarm, self.journal, workspace, receipt.id)
            if roster.get("peer_messages_revoked"):
                lines.append("Peer messaging revoked for this generation.")
            if roster.get("peer_group_revoked"):
                lines.append("Cross-batch peer group revoked.")
            counts = Counter(member["state"] for member in roster["members"])
            summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
            lines.append(f"Batch {receipt.id}, generation {roster['generation']}: {summary}.")
            if roster.get("dispatch_control") or roster.get("routes"):
                lines.append(format_swarm_progress(roster))
            if "dispatch_paused_at" in roster:
                lines.append("Dispatch paused. Use /swarm continue to release held requests.")
            if roster.get("worker_transport") == GUARDED_WORKER_TRANSPORT:
                lines.append("Active batch uses guarded native streaming.")
            pending = [
                m
                for m in roster["members"]
                if m["state"] in {"started", "stop_requested", "queued"}
            ]
            for member in pending[:5]:
                item = repr(member["item"])
                preview = item if len(item) <= 65 else item[:64] + "…"
                grant = member.get("requested_route", {}).get("grant")
                detail = f" · {grant}" if grant else ""
                lines.append(f"Member {member['ordinal']} · {member['state']}{detail} · {preview}")
            if len(pending) > 5:
                lines.append(
                    f"See all {len(pending)} pending members with wairu swarm status {receipt.id}."
                )
            for member in roster["members"]:
                for msg in member.get("sent_messages", [])[-3:]:
                    target = msg.get("worker_id") or f"member {msg['member']}"
                    action = f"wake {msg['wake_id']}" if "wake_id" in msg else f"sent {msg['sequence']}"
                    lines.append(f"Member {member['ordinal']} · {action} to {target} · {msg['state']}")
                for msg in member.get("messages", [])[-3:]:
                    source = msg.get("source")
                    origin = f"from {source.get('worker_id') or 'member ' + str(source['member'])}" if source else "from operator"
                    lines.append(f"Member {member['ordinal']} · message {msg['sequence']} {origin} · {msg['state']}")
            for route in roster.get("routes", []):
                wait = max(0, math.ceil(route["blocked_until"] - time.time()))
                detail = f" · retry in {wait}s" if wait else ""
                detail += format_route_capacity(route)
                if peer_waiters := route.get("peer_budget_waiters"):
                    detail += f" · {len(peer_waiters)} waiting for budget"
                waiting = route["queued_members"]
                if waiting:
                    detail += " · waiting members " + ", ".join(map(str, waiting[:5]))
                    if len(waiting) > 5:
                        detail += f" (+{len(waiting) - 5})"
                lines.append(
                    f"{route['provider']}/{route['model']} · {route['active']} active route slots, "
                    f"{route['queued']} waiting · route limit {route['capacity']}{detail}"
                )
        if budget_id:
            balance = await asyncio.to_thread(
                BudgetLedger(self.journal, workspace).status, budget_id
            )
            lines.append(f"Budget {budget_id}")
            lines.append(
                f"{format_usd(balance['available'])} available · "
                f"{format_usd(balance['held'])} held · {format_usd(balance['settled'])} settled"
            )
            if balance["quote_breached"]:
                lines.append("New admissions frozen after a provider overrun.")
        return "\n".join(lines)

    def stop_active_member(self, ordinal: int) -> Awaitable[dict]:
        """Bind an operator action to the active batch and generation before yielding."""
        if self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(
            request_member_stop,
            self.journal,
            receipt.workspace,
            receipt.id,
            ordinal,
            receipt.generation,
        )

    def stop_active_members(self, ordinals: list[int] | None) -> Awaitable[dict]:
        if self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(request_members_stop, self.journal, receipt.workspace, receipt.id,
                                 receipt.generation, ordinals)

    def hold_active_dispatch(self, *, pause: bool) -> Awaitable[dict]:
        if self._active_batch is None:
            raise ValueError("No active swarm in this session. Select a batch and generation from /swarm watch.")
        receipt, _ = self._active_batch
        return asyncio.to_thread(set_dispatch_hold, self.journal, receipt.workspace, receipt.id,
                                 receipt.generation, pause=pause)

    def _require_active_roster(self, batch: str, generation: int) -> None:
        if self._active_batch is None:
            raise ValueError("This swarm is no longer active in this terminal")
        receipt, _ = self._active_batch
        if (receipt.id, receipt.generation) != (batch, generation):
            raise ValueError("The active swarm or its generation changed. Inspect the current roster and try again.")

    def stop_roster_members(self, batch: str, generation: int, members: list[int] | None) -> Awaitable[dict]:
        self._require_active_roster(batch, generation)
        return self.stop_active_members(members)

    def hold_roster_dispatch(self, batch: str, generation: int, *, pause: bool) -> Awaitable[dict]:
        self._require_active_roster(batch, generation)
        return self.hold_active_dispatch(pause=pause)

    def steer_roster_member(
        self, batch: str, generation: int, ordinal: int, text: str, *, message_id: str,
    ) -> Awaitable[dict]:
        self._require_active_roster(batch, generation)
        return self.steer_active_member(ordinal, text, message_id=message_id)

    def steer_active_member(self, ordinal: int, text: str, *, message_id: str | None = None) -> Awaitable[dict]:
        if not self.enabled or self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(submit_message, self.journal, receipt.workspace, receipt.parent,
                                 receipt.id, ordinal, receipt.generation,
                                 uuid.uuid4().hex if message_id is None else message_id, text)

    def withdraw_active_message(self, generation: int, ordinal: int, sequence: int) -> Awaitable[dict]:
        if not self.enabled or self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        self._require_active_roster(receipt.id, generation)
        return asyncio.to_thread(withdraw_message, self.journal, receipt.workspace, receipt.parent,
                                 receipt.id, ordinal, generation, sequence)

    def broadcast_active_members(self, text: str) -> Awaitable[dict]:
        if not self.enabled or self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(broadcast_message, self.journal, receipt.workspace, receipt.parent,
                                 receipt.id, receipt.generation, uuid.uuid4().hex, text)

    def worker_address(self, worker: str) -> Awaitable[dict]:
        return asyncio.to_thread(
            inspect_worker_address, self.journal, str(Path.cwd().resolve()),
            self.dispatcher.session_id, worker,
        )

    def steer_worker(self, worker: str, target: str, generation: int, text: str) -> Awaitable[dict]:
        if not self.enabled:
            raise ValueError("Enable this session's swarm with /swarm on.")
        return asyncio.to_thread(
            submit_worker_message, self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id,
            worker, target, generation, uuid.uuid4().hex, text,
        )

    def request_worker_wake(self, worker: str, target: str, generation: int, text: str) -> Awaitable[dict]:
        return asyncio.to_thread(
            request_wake, self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id,
            worker, target, generation, uuid.uuid4().hex, text,
        )

    def revoke_active_peers(self, generation: int) -> Awaitable[dict]:
        if not self.enabled or self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(
            revoke_peers, self.journal, receipt.workspace, receipt.parent, receipt.id, generation
        )

    def revoke_worker_group(self, group: str) -> Awaitable[dict]:
        return asyncio.to_thread(
            revoke_peer_group, self.journal, str(Path.cwd().resolve()),
            self.dispatcher.session_id, group,
        )

    def revoke_worker_wake(self, group: str, grant: str) -> Awaitable[dict]:
        return asyncio.to_thread(
            revoke_peer_wake, self.journal, str(Path.cwd().resolve()),
            self.dispatcher.session_id, group, grant,
        )

    async def prepare_parent_turn(self, provider: str | None, model: str | None) -> None:
        """Capture the cursor before the parent model can append the swarm request itself."""
        self._history = None
        if self.enabled and self.allow_fork:
            self.dispatcher.last_service = None
            try:
                self._history = await self.plugin.capture_parent_history(provider, model)
            except Exception as exc:
                self._history_error = f"Cannot fork this parent turn: {exc}"

    def admit_recorded_scope(self) -> dict | None:
        if self._worker_role_bindings:
            current = archive_worker_roles(self.runtime, self.role_grants, worktrees=self.worktree_grants)
            if current != self._worker_role_bindings:
                raise ValueError("Swarm roles changed. Grant the current revisions with /swarm on.")
        return self.recorded_scope()

    def recorded_scope(self) -> dict | None:
        if not self.enabled:
            return None
        history = None
        if self._history:
            history = {**asdict(self._history), "message_ids": list(self._history.message_ids)}
        return {
            "allow_fork": self.allow_fork, "allow_peers": self.allow_peers, "peer_group": self.peer_group,
            "budget_id": self.budget_id, "routes": list(self.route_grants), "roles": list(self.role_grants),
            "guarded_streams": self.guarded_streams, "history": history,
            **({"member_timeout_seconds": self.member_timeout_seconds} if self.member_timeout_seconds is not None else {}),
            **({SWARM_BATCH_LIMIT: self.max_batches_per_turn} if self.max_batches_per_turn else {}),
            **({"worker_role_bindings": deepcopy(self._worker_role_bindings)} if self._worker_role_bindings else {}),
            **({"worker_tool_schema": deepcopy(self._worker_tool_schema)} if self._worker_tool_schema else {}),
            **({"darwin_worker_policy": deepcopy(self.darwin_worker_policy)} if self.darwin_worker_policy else {}),
            **({"darwin_follow_history_bytes": self.darwin_follow_history_bytes} if self.darwin_follow_history_bytes is not None else {}),
            **({"code_index": self.code_index} if self.code_index else {}),
            **({"worker_preset": deepcopy(self.worker_preset),
                "worker_preset_routes": [route.record() for route in self._preset_routes.values()]} if self.worker_preset else {}),
            **({"worker_default": self.worker_default.record()} if self.worker_default else {}),
            **({"worktree_grants": list(self.worktree_grants)} if self.worktree_grants else {}),
            **({"required_edit_worktrees": list(self.required_edit_worktrees)} if self.required_edit_worktrees else {}),
            **({"required_worktree_paths": deepcopy(self.required_worktree_paths)} if self.required_worktree_paths else {}),
            **({"review_readers": list(self.review_readers)} if self.review_readers else {}),
            **({"require_reads": True} if self.require_reads else {}),
            **({"board_draft_checks": deepcopy(self.board_draft_checks)} if self.board_draft_checks else {}),
            **({"foreground_draft_checks": deepcopy(self.foreground_draft_checks)} if self.foreground_draft_checks else {}),
            **({"worker_compaction": self.worker_compaction} if self.worker_compaction else {}),
            **({"nested_reviewers": self.nested_reviewers} if self.nested_reviewers else {}),
            **({"nested_depth": self.nested_depth} if self.nested_depth is not None else {}),
            **({"nested_read_policy": self.nested_read_policy} if self.nested_read_policy is not None else {}),
            **({"nested_read_targets": True} if self.nested_read_targets else {}),
            **({"nested_findings_policy": self.nested_findings_policy} if self.nested_findings_policy is not None else {}),
            **({"nested_worker_system": self._nested_worker_system} if self._nested_worker_system is not _OMITTED else {}),
            **({"nested_compaction": self.nested_compaction} if self.nested_compaction is not None else {}),
            **({"nested_peers": self.nested_peers} if self.nested_peers is not None else {}),
            **({"nested_peer_group": self.nested_peer_group} if self.nested_peer_group else {}),
            **({"nested_peer_wakes": self.nested_peer_wakes} if self.nested_peer_wakes else {}),
            **({"task_board": self.task_board} if self.task_board else {}),
            **({"task_proposals": self.task_proposals} if self.task_proposals else {}),
        }

    def terminal_grant(self) -> TerminalSwarmGrant | None:
        scope = self.recorded_scope()
        if scope is None:
            return None
        scope["history"] = None
        return TerminalSwarmGrant(
            str(Path.cwd().resolve()), self.dispatcher.session_id, scope,
            self.accept_attached_retries, self.accept_worker_wakes,
        )

    def restore_terminal_grant(self, grant: TerminalSwarmGrant) -> None:
        if (grant.workspace, grant.session) != (str(Path.cwd().resolve()), self.dispatcher.session_id):
            raise ValueError("The Swarm grant belongs to a different workspace or conversation.")
        scope = grant.scope
        if bindings := scope.get("worker_role_bindings"):
            current = archive_worker_roles(self.runtime, scope["roles"], worktrees=scope.get("worktree_grants"))
            if current != bindings:
                raise ValueError("Swarm roles changed. Grant the current revisions with /swarm on.")
        self.restore_recorded_scope(
            scope, accept_attached_retries=grant.accept_attached_retries, accept_worker_wakes=grant.accept_worker_wakes,
        )

    def restore_recorded_scope(
        self, scope: dict, *, accept_attached_retries: bool = False, accept_worker_wakes: bool = False,
    ) -> None:
        validate_swarm_scope(scope, self.dispatcher.session_id)
        self.set_enabled(
            True, accept_attached_retries=accept_attached_retries, accept_worker_wakes=accept_worker_wakes,
            **{key: value for key, value in {
                "worker_tool_schema": {}, "nested_worker_system": None, "nested_read_policy": None,
                "nested_findings_policy": None, "nested_read_targets": False, **scope,
            }.items()
               if key not in {"history", "worker_compaction", "nested_compaction", "nested_peers",
                              "nested_peer_group", "nested_peer_wakes"}},
        )
        self.worker_compaction = scope.get("worker_compaction")
        self.nested_compaction = scope.get("nested_compaction")
        self.nested_peers = scope.get("nested_peers")
        self.nested_peer_group = scope.get("nested_peer_group")
        self.nested_peer_wakes = scope.get("nested_peer_wakes")
        self._nested_worker_system = scope.get("nested_worker_system", _OMITTED)
        if history := scope["history"]:
            self._history = ParentHistory(**{**history, "message_ids": tuple(history["message_ids"])})
        if self.recorded_scope() != scope:
            raise ValueError("The recorded swarm grant changed")

    def copy_for_recorded_scope(self, scope: dict) -> LocalSwarm:
        recovery = copy(self)
        recovery._tool = replace(self._tool, parameters=deepcopy(self._tool.parameters), handler=recovery._model_run)
        recovery._peer_wake_task = None
        recovery._peer_wake_requested = False
        recovery._active_peers = False
        recovery._active_batch = None
        recovery.restore_recorded_scope(scope)
        return recovery

    def _board_launch(self, selection, *, description, template, items, continuations, fork, worktrees):
        from wairu.sessions.swarm_task_proposals import SPEC_BOARD_TASKS
        from wairu.spec_board import native_board_prompts, read_native_board_assignments
        from wairu.spec_swarm import require_current_board_writers, require_spec_prompt_sizes
        from wairu.specflow import SpecSettings

        if not self.task_board or self.task_proposals != SPEC_BOARD_TASKS:
            raise ValueError("Enable an imported specification board in a recorded Lite conversation.")
        if (items is not _OMITTED or template not in (None, ITEM) or continuations is not _OMITTED or fork is not False
                or not isinstance(description, str) or not description.strip()):
            raise ValueError("Use board_tasks with a description for fresh workers receiving their own board assignments.")
        root = Path.cwd().resolve()
        packets, binding = read_native_board_assignments(self.journal, str(root), self.dispatcher.session_id,
                                                         self.task_board["id"], selection)
        framework, item = packets[0]["framework"], packets[0]["item"]
        if any((packet["framework"], packet["item"]) != (framework, item) for packet in packets):
            raise ValueError("Select board tasks from the same specification item.")
        assignments = [] if worktrees is _OMITTED else worktrees
        if worktrees is not _OMITTED and (not isinstance(assignments, list) or len(assignments) != len(packets)
                                         or any(value is not None and value not in self.worktree_grants for value in assignments)):
            raise ValueError("Use one granted worktree ID or null per selected board task.")
        settings = SpecSettings.from_config({"spec_workflows": self._spec_config})
        if not settings.enabled:
            raise ValueError("Enable Wairu's specification workflows for board-backed workers.")
        writers = [packet["task"]["id"] for packet, assignment in zip(packets, assignments) if assignment]
        if writers:
            require_current_board_writers(root, settings, framework, packets, writers)
        prompts = native_board_prompts(packets, binding, assignments)
        require_spec_prompt_sizes(settings, prompts)
        return binding, prompts

    def review_proposal(self, arguments: dict[str, Any]) -> dict | None:
        """Check fresh and continued inputs before asking the owner to approve."""
        edit_grants = {}
        if self.required_edit_worktrees:
            edit_grants["required_edit_worktrees"] = list(self.required_edit_worktrees)
        if self.required_worktree_paths:
            edit_grants["required_worktree_paths"] = deepcopy(self.required_worktree_paths)
        if "nested_read_targets" in arguments:
            self._review_nested_read_targets(arguments["nested_read_targets"], arguments.get("resume_agent_ids", _OMITTED))
        if "board_tasks" in arguments:
            binding, prompts = self._board_launch(
                arguments["board_tasks"], description=arguments.get("description"), template=arguments.get("prompt_template"),
                items=arguments.get("items", _OMITTED), continuations=arguments.get("resume_agent_ids", _OMITTED),
                fork=arguments.get("fork", False), worktrees=arguments.get("member_worktrees", _OMITTED),
            )
            self._review_member_options(arguments, len(prompts))
            checks = {key: self.board_draft_checks[key] for key in arguments.get("member_worktrees", ())
                      if key in self.board_draft_checks}
            return {**arguments, "board": binding["id"], "assignments": prompts,
                    **({"draft_checks": checks} if checks else {}),
                    **edit_grants}
        items, _, continued = _review_inputs(arguments.get("description"), arguments.get("prompt_template"),
                                             arguments.get("items", _OMITTED), arguments.get("resume_agent_ids", _OMITTED),
                                             minimum=1)
        if self.require_reads:
            if continued:
                raise ValueError("Use fresh Swarm items with required source ranges")
            validate_foreground_reads(arguments.get("member_required_reads"), len(items))
        elif "member_required_reads" in arguments:
            raise ValueError("The foreground Swarm grant must enable required source ranges")
        self._review_member_options(arguments, len(items))
        if edit_grants or self.foreground_draft_checks:
            return {
                **arguments,
                **edit_grants,
                **({"draft_checks": deepcopy(self.foreground_draft_checks)} if self.foreground_draft_checks else {}),
            }
        return None

    def _review_nested_read_targets(self, targets, continuations):
        if not self.nested_read_targets or continuations is not _OMITTED:
            raise ValueError("Use nested_read_targets with a granted root Swarm and fresh review items.")
        return validate_nested_read_targets(targets)

    def _configured_worker_tool_schema(self) -> dict:
        config = getattr(self.dispatcher._llmcore, "config", {}) or {}
        return worker_tool_schema_from_config(config.get("wairu", {}).get("subagents", {}))

    def _review_member_options(self, arguments: dict, fresh_count: int) -> None:
        engines = ()
        worktrees = arguments.get("member_worktrees")
        if "member_engines" in arguments:
            from wairu.sessions.swarm_darwin import fresh_worker_engines

            if not self.darwin_worker_policy:
                raise ValueError("Grant the Darwin worker engine before requesting member_engines")
            engines = fresh_worker_engines(arguments["member_engines"], fresh_count, worktrees)
        if worktrees is not None and (engines or self._archived_roles):
            if (not isinstance(worktrees, list) or len(worktrees) != fresh_count
                    or any(key is not None and key not in self.worktree_grants for key in worktrees)):
                raise ValueError("Grant each requested managed worktree before assigning its writer")
            selected = [key for key in worktrees if key is not None]
            if len(set(selected)) != len(selected) or (selected and arguments.get("fork")):
                raise ValueError("Use distinct managed worktrees without a parent history fork")
        if self._archived_roles and self.worker_preset:
            select_preset_workers(self.worker_preset, worker_profiles(self.worker_preset), fresh_count, arguments)
        elif self._archived_roles:
            roles = self._fresh_roles(arguments.get("role", _OMITTED), arguments.get("member_roles", _OMITTED),
                                      fresh_count, 0)
            for ordinal, (bound, checkout) in enumerate(zip(roles, worktrees or [None] * fresh_count, strict=True), 1):
                if bound:
                    check_role_assignment(bound.descriptor.output, checkout, ordinal)
        if "member_tool_schema_eager" in arguments:
            if not self._worker_tool_schema:
                raise ValueError("Enable wairu.subagents.tool_schema_budget for per-worker initial tool choices")
            eager = normalize_member_eager_tools(arguments["member_tool_schema_eager"], fresh_count)
            if any(engine == "darwin" and tools is not None for engine, tools in zip(engines, eager)):
                raise ValueError("Per-worker initial tool choices require Lite workers")

    def review_worker_routes(
        self, arguments: dict[str, Any], step: dict | None, *, parent_turn: str | None = None,
    ) -> tuple[list[dict], str] | None:
        """Resolve the destinations shown in a direct, unguarded Swarm approval."""
        if (self.budget_id is not None or self.worker_preset or arguments.get("fork") or "board_tasks" in arguments):
            return None
        items, _, requests = _review_inputs(
            arguments.get("description"), arguments.get("prompt_template"),
            arguments.get("items", _OMITTED), arguments.get("resume_agent_ids", _OMITTED),
            minimum=1 if self.require_reads else 2,
        )
        choices = self._fresh_model_choices(
            len(items), arguments.get("model", _OMITTED), arguments.get("member_models", _OMITTED),
        )
        if choices:
            fresh = self._pin_direct_worker_destinations(self._resolve_routes(choices, None))
        elif items:
            _, parent = self._parent_worker_route(step)
            if parent is None:
                return None
            fresh = [parent] * len(items)
        else:
            fresh = []

        workspace = str(Path.cwd().resolve())
        parent_id = self.dispatcher.session_id
        saved = {}
        routes, sources = [], []
        continued_darwin = set()
        for agent in requests:
            head = current_member(self.journal, workspace, parent_id, agent)
            batch, ordinal = member_ref(head)
            if batch not in saved:
                roster = read_swarm(self.journal, workspace, batch)
                if roster["session_id"] != parent_id:
                    raise ValueError("Source worker belongs to another parent session")
                if roster.get("budget_id") or roster.get("worker_transport"):
                    raise ValueError("Continue this worker under its original spending budget and transport")
                (opened,) = self.journal.events(workspace, "swarm", batch, limit=1)
                saved[batch] = opened["body"], roster["members"]
            manifest, members = saved[batch]
            if ordinal > len(members):
                raise ValueError("Unknown source member ordinal")
            member = members[ordinal - 1]
            if (parent_turn and parent_turn == (manifest.get("parent_effect") or {}).get("turn")
                    and partial_writer_waits_for_owner(member.get("result") or {})):
                raise ValueError(ESCALATION_NEEDS_NEW_TURN)
            if member.get("engine") == "darwin":
                if not self.darwin_worker_policy:
                    raise ValueError("Grant the Darwin worker engine before continuing its saved writer")
                continued_darwin.add(len(sources))
            route, _ = self._continuation_route(member, manifest, ordinal, None)
            routes.append(route)
            sources.append({"agent_id": member["agent_id"], "source_id": head, "generation": member.get("generation", 1)})
        routes = self._pin_direct_worker_destinations(routes) + fresh
        rows = []
        for index, route in enumerate(routes):
            instance, model, effort = split_worker_route(route.grant)
            rows.append({
                "position": index + 1,
                "route": f"{instance}:{model}",
                **({"effort": effort} if effort else {}),
                **({"continuing": sources[index]["agent_id"]} if index < len(sources) else {}),
                **({"engine": "darwin"} if index in continued_darwin else {}),
            })
        return rows, swarm_route_digest(routes, sources)

    def get_tool_definitions(self) -> list[ToolDefinition]:
        if not self.enabled:
            return []
        if self.code_index:
            collection, generation = parse_review_index(self.code_index)
            scope = f"generation {generation} from collection {collection}" if generation else (
                f"the batch's pinned keyword generation from collection {collection}"
            )
            return [replace(self._tool, description=(
                f"{self._tool.description} Independent reviewers whose roles allow search_review_index can search "
                f"{scope}."
            ))]
        return [self._tool]

    async def execute(self, tool_name: str, arguments: dict[str, Any], *, approved_routes: str | None = None) -> Any:
        if tool_name != self._tool.name:
            raise LookupError("Unknown swarm tool")
        if any(name.startswith("_") for name in arguments):
            raise ValueError("Internal swarm arguments are unavailable to the model")
        result = await self.run(**arguments, _approved_routes=approved_routes)
        if result.get("results_audience") == "owner":
            from wairu.sessions.swarm_memory import owner_swarm_feedback

            return owner_swarm_feedback(result)
        return result

    async def _model_run(self, **arguments):
        return await self.execute(self._tool.name, arguments)

    def _unavailable(self) -> str | None:
        if not self.enabled:
            return "Enable this session's swarm with /swarm on."
        if self._running:
            return "A swarm is already running in this session."
        return None

    def _resolve_routes(
        self, choices: list, budget_id: str | None, *, inherited: bool = False, guarded_stream: bool = False,
        output_cap: int | None = None,
    ) -> list[WorkerRoute]:
        default = self.worker_default
        choices = [canonical_worker_route(grant) for grant in choices]
        for grant in choices:
            if not inherited and grant not in self.route_grants and (default is None or grant != default.grant):
                raise ValueError(f"Swarm route is not granted: {grant!r}")
        limit = None
        if budget_id:
            limit = BudgetLedger(self.journal, str(Path.cwd().resolve())).status(budget_id)[
                "output_token_limit"
            ]
            if output_cap is not None:
                limit = min(limit, output_cap)
        resolved = {}
        for grant in dict.fromkeys(choices):
            expected = default if not inherited and default and grant == default.grant else self._preset_routes.get(grant)
            native = isinstance(expected, MemberRoute)
            route = self._preview_route(
                grant, limit, guarded_stream, pin_destination=bool(native and expected.destination_revision),
                listed_effort=native and expected.listed_effort,
            )
            if isinstance(route, CodingPool) and isinstance(expected, CodingPool) and expected.destination_bindings():
                route = route.bind_destinations(self.dispatcher._llmcore)
            if expected is not None and route != expected:
                raise ValueError(f"The admitted worker route changed for {grant}")
            resolved[grant] = route
        return [resolved[grant] for grant in choices]

    def _preview_route(self, grant, limit, guarded, *, pin_destination=False, listed_effort=False):
        route = self.plugin.preview_member_route(grant, limit, **({"guarded_stream": True} if guarded else {}))
        if listed_effort and isinstance(route, MemberRoute):
            route = replace(route, listed_effort=True)
        if pin_destination and isinstance(route, MemberRoute):
            return replace(route, destination_revision=checked_destination(self.dispatcher._llmcore, route.target))
        return route

    def _require_background_destinations(self, routes, destinations):
        for route in routes:
            if (not isinstance(route, MemberRoute) or route.grant not in destinations
                    or checked_destination(self.dispatcher._llmcore, route.target) != destinations[route.grant]):
                raise ValueError("The approved background reviewer destination changed")

    async def _prepare_managed_worker_routes(self, routes, budget_id, *, output_cap=None):
        selections = [route for route in routes if isinstance(route, MemberRoute) and route.provider == "openrouter"]
        if not selections:
            return routes
        client = self.dispatcher._llmcore
        ledger = BudgetLedger(self.journal, str(Path.cwd().resolve()))
        balance = await asyncio.to_thread(ledger.status, budget_id)
        limit = balance["output_token_limit"]
        if output_cap is not None:
            limit = min(limit, output_cap)

        async def prepare(route):
            provider = client.get_provider(route.instance)
            _, _, effort = split_worker_route(route.grant)
            quote = await prepare_managed_coding_quote(provider, route.model, limit, effort)
            return replace(route, openrouter_quote=quote.record())

        # Recovered and continued workers retain the tariff admitted on their
        # original route. Fresh workers price each distinct route once.
        for route in selections:
            if route.openrouter_quote and route.openrouter_quote["output_limit"] != limit:
                raise ValueError("The managed OpenRouter worker's admitted output cap changed")
        fresh = {route.grant: route for route in selections if route.openrouter_quote is None}
        prepared = dict(zip(fresh, await asyncio.gather(*(prepare(route) for route in fresh.values())), strict=True))
        return [prepared.get(route.grant, route) if isinstance(route, MemberRoute) and route.openrouter_quote is None else route
                for route in routes]

    def _pin_direct_worker_destinations(self, routes):
        preview = getattr(self.dispatcher._llmcore, "preview_chat_destination", None)
        if not callable(preview):
            return routes
        pinned = []
        for route in routes:
            if isinstance(route, MemberRoute) and route.instance and not route.destination_revision:
                destination = preview(route.target)
                if destination.status == "resolved" and destination.revision:
                    route = replace(route, destination_revision=destination.revision)
            pinned.append(route)
        return pinned

    def _inherited_tokenizer_route(self) -> MemberRoute | None:
        try:
            route = self.plugin.preview_inherited_worker_route()
            [pinned] = self._pin_direct_worker_destinations([route])
        except (ConfigError, ValueError):
            return None
        return pinned if isinstance(pinned, MemberRoute) and pinned.destination_revision else None

    def _parent_worker_route(self, step: dict | None) -> tuple[ToolRoute | None, MemberRoute | None]:
        if step is None:
            parent = current_tool_route()
        elif "tool_route" not in step:
            return None, None  # Existing recorded steps can predate provider evidence.
        else:
            if provider_tool_budgeted():
                raise ValueError("Choose an independently admitted worker route for this budgeted turn")
            parent = ToolRoute.from_receipt(step["tool_route"])
            if parent is None:
                raise ValueError("The parent provider and model for this swarm could not be confirmed")
        if parent is None:
            return None, None
        grant = worker_grant(parent.instance, parent.model, None)
        if self.route_grants and grant not in self.route_grants:
            raise ValueError("The parent route is outside the Swarm grant. Choose an allowed worker route.")
        return parent, self.plugin.preview_parent_worker_route(parent)

    def _fresh_model_choices(self, count, model, member_models, *, fork=False):
        if model is not _OMITTED or member_models is not _OMITTED:
            if not count:
                raise ValueError("Model overrides apply only to fresh items")
            if fork:
                raise ValueError("Forked members inherit their parent route")
            if model is not _OMITTED and member_models is not _OMITTED:
                raise ValueError("Choose either model or member_models")
            choices = [model] * count if model is not _OMITTED else member_models
            if not isinstance(choices, list) or len(choices) != count:
                raise ValueError("member_models requires one route per item")
            return choices
        if count and not fork and self.worker_default:
            return [self.worker_default.grant] * count
        if count and not fork and self.budget_id is not None and len(self.route_grants) == 1:
            return [self.route_grants[0]] * count
        return []

    def _bind_worker_default(
        self, grant, routes, preset, budget, guarded, *, listed_effort=False, pin_destination=False,
    ) -> WorkerRoute:
        grant = canonical_worker_route(grant)
        if preset:
            raise ValueError("This swarm uses the default profile from its preset. Set /swarm off to change it.")
        if routes and grant not in routes:
            raise ValueError("The current swarm grants exclude this route. Re-enable the swarm with a matching --route.")
        limit = BudgetLedger(self.journal, str(Path.cwd().resolve())).status(budget)["output_token_limit"] if budget else None
        route = self._preview_route(grant, limit, guarded, pin_destination=guarded or pin_destination,
                                    listed_effort=listed_effort)
        if isinstance(route, CodingPool):
            return route.bind_destinations(self.dispatcher._llmcore)
        instance, _, _ = split_worker_route(grant)
        if not isinstance(route, MemberRoute) or route.instance != instance:
            raise ValueError("The worker requires an exact configured model instance")
        return route

    def prepare_worker_default(self, grant: str) -> MemberRoute:
        """Inspect an operator selection under the current swarm grant."""
        if pool_grant(grant):
            raise ValueError("Choose an exact configured model instance.")
        enabled = self.enabled
        return self._bind_worker_default(
            grant, self.route_grants if enabled else (), self.worker_preset if enabled else None,
            self.budget_id if enabled else None, self.guarded_streams if enabled else False,
        )

    def _check_source_route(
        self, route: WorkerRoute, authority: str, budget_id: str | None, *, guarded_stream: bool = False,
        output_cap: int | None = None,
    ) -> WorkerRoute:
        if isinstance(route, MemberRoute) and route.openrouter_quote and not guarded_stream:
            raise ValueError("Continue this managed OpenRouter worker with a budget and guarded streaming")
        if authority == "parent" and not self.allow_fork:
            raise ValueError(
                "Enable /swarm on --fork to continue a worker with inherited parent history"
            )
        if authority == "inherited" and self.route_grants and route.grant not in self.route_grants:
            raise ValueError("The saved worker route is outside the current Swarm grant")
        (resolved,) = self._resolve_routes(
            [route.grant], budget_id, inherited=authority != "grant", guarded_stream=guarded_stream,
            output_cap=output_cap,
        )
        if isinstance(route, CodingPool):
            if isinstance(resolved, CodingPool) and route.destination_bindings() and not resolved.destination_bindings():
                resolved = resolved.bind_destinations(self.dispatcher._llmcore)
            if route != resolved:
                raise WorkerRouteChanged("The guarded worker pool membership, destinations, tariffs or routing policy changed")
        elif not isinstance(resolved, MemberRoute) or resolved.provider != route.provider or (
            route.instance and resolved.instance != route.instance
        ):
            raise WorkerRouteChanged(
                "The original configured route now resolves to a different provider or instance"
            )
        if isinstance(route, MemberRoute):
            if route.openrouter_policy_scope is not None and route.openrouter_policy_scope != resolved.openrouter_policy_scope:
                raise WorkerRouteChanged("The admitted OpenRouter routing policy changed")
            if resolved.listed_effort and not route.listed_effort:
                raise WorkerRouteChanged("The admitted worker effort no longer has its original parameter contract")
            if route.destination_revision:
                destination = resolved.destination_revision or checked_destination(self.dispatcher._llmcore, route.target)
                if destination != route.destination_revision:
                    raise WorkerRouteChanged("The admitted worker destination changed")
                return route
            if route.listed_effort:
                return replace(resolved, listed_effort=True)
        return resolved

    def _continuation_route(self, member, manifest, ordinal, budget_id):
        service = (member.get("result") or {}).get("last_service") or {}
        if not all(service.get(k) for k in ("provider", "model", "configured_instance")):
            raise ValueError("Source worker has no confirmed configured serving instance")
        requested = member.get("requested_route")
        observed = MemberRoute(
            f"{service['configured_instance']}/{service['model']}",
            service.get("adapter_provider", service["provider"]), service["configured_instance"],
        )
        route = read_member_route(requested) if requested else observed
        if isinstance(route, CodingPool):
            route.quote({"provider": observed.provider, "instance": observed.instance, "model": observed.model})
        elif (route.provider, route.model, route.instance or observed.instance) != (
            observed.provider, observed.model, observed.instance,
        ):
            raise ValueError("Source worker's observed service differs from its requested route")
        elif route.instance is None:
            route = MemberRoute(route.grant, route.provider, observed.instance)
        ancestry = continuation_records(manifest)
        authority = ancestry[ordinal - 1]["authority"] if ordinal <= len(ancestry) else _fresh_route_authority(
            requested, manifest.get("fork"), manifest.get("inherited_worker_route"),
        )
        resolved = self._check_source_route(route, authority, budget_id, guarded_stream=self.guarded_streams)
        return resolved, authority

    async def _continuations(self, receipt, requests, policy, budget_id, scoped, *, verifications=None,
                             operator=False, partial_draft=None, parent_turn=None):
        from wairu.sessions.swarm_darwin import member_engine

        sources, routes, items, packets = [], [], [], []
        writers = {}
        batches = {}
        seen = set()
        for position, ref in enumerate(requests, 1):
            head = await asyncio.to_thread(
                current_member, self.journal, receipt.workspace, receipt.parent, ref
            )
            batch, ordinal = member_ref(head)
            if batch not in batches:
                roster = await asyncio.to_thread(read_swarm, self.journal, receipt.workspace, batch)
                (opened,) = await asyncio.to_thread(
                    self.journal.events, receipt.workspace, "swarm", batch, limit=1
                )
                manifest = opened["body"]
                if roster["session_id"] != receipt.parent or not _same_review_policy(manifest, policy):
                    raise ValueError(
                        "Source worker belongs to another parent session or reader policy"
                    )
                if roster.get("budget_id") and roster["budget_id"] != budget_id:
                    raise ValueError("Continue this worker under its original spending budget")
                if roster.get("worker_transport") and not self.guarded_streams:
                    raise ValueError("Enable --guarded-stream to continue a guarded worker")
                catalog = (manifest.get("wake_ancestry") or {}).get("readers") or manifest.get(
                    "nested_reader_catalog", manifest.get("reader_catalog"),
                )
                if catalog is not None and catalog != reader_catalog(scoped):
                    raise ValueError("Source worker reader schemas differ from the admitted catalog")
                batches[batch] = roster, manifest_roles(manifest), manifest
            roster, archived, manifest = batches[batch]
            if ordinal > len(roster["members"]):
                raise ValueError("Unknown source member ordinal")
            member = roster["members"][ordinal - 1]
            original_engine = member_engine(manifest, ordinal)
            if original_engine and not operator and (not self.darwin_worker_policy or not member.get("worktree")):
                raise ValueError("Grant the Darwin worker engine and its managed worktree before continuing the writer")
            if member["agent_id"] in seen or member.get("continued_as"):
                raise ValueError("Repeated agent or stale continuation handle")
            seen.add(member["agent_id"])
            if member["state"] not in {"completed", "failed"} or member.get("stop_requested_at"):
                raise ValueError("Only a settled worker with a saved conversation can continue")
            if any(m["state"] not in ("delivered", "withdrawn") for m in member.get("messages", [])):
                raise ValueError("Resolve outstanding steering in the original worker before continuing")
            result = member["result"]
            if (parent_turn and parent_turn == (manifest.get("parent_effect") or {}).get("turn")
                    and partial_writer_waits_for_owner(result)):
                raise ValueError(ESCALATION_NEEDS_NEW_TURN)
            if member.get("worktree"):
                binding = member_worktrees(manifest)[ordinal - 1]
                if binding["assignment"] not in self.worktree_grants:
                    raise ValueError("Grant the original worktree assignment before continuing its writer")
                if (not operator and manifest.get("foreground_draft_checks") and admitted_draft_check(manifest, ordinal)
                        and binding["assignment"] not in self.foreground_draft_checks):
                    raise ValueError("Grant a draft check on the original worktree before continuing its checked writer")
                if roster.get("budget_id") != budget_id or bool(roster.get("worker_transport")) != self.guarded_streams:
                    raise ValueError("Continue a writer under its original transport and budget")
                draft = (verifications or {}).get(str(position), {}).get("draft_failure")
                retained_edits = None
                if partial_draft is not None:
                    retained_edits = partial_writer_edits(manifest, ordinal, result, partial_draft["paths"])
                    if retained_edits != partial_draft["edits"]:
                        raise ValueError("The writer's verified partial draft changed after approval")
                elif not operator and "operator_submission" not in manifest:
                    retained_edits = partial_writer_edits(
                        manifest, ordinal, result, self.required_worktree_paths.get(binding["assignment"], ()),
                    )
                checkpoint = worker_settlement(
                    binding, result, draft_failure=draft, allow_incomplete=operator or retained_edits is not None,
                    edit_baseline=required_edit_baseline(manifest, ordinal, binding)
                    if operator or "foreground_required_edits" in manifest else None,
                )
                writers[position] = ContinuedWriter(
                    binding, checkpoint, manifest, requires_exact_continuation(result, manifest), retained_edits,
                    original_engine, result.get("output_truncated") is True,
                )
            resolved, authority = await asyncio.to_thread(
                self._continuation_route, member, manifest, ordinal, budget_id,
            )
            if destinations := (manifest.get("operator_submission") or {}).get("destinations"):
                if roster.get("budget_id") != budget_id:
                    raise ValueError("Continue this reviewer under its original spending budget")
                await asyncio.to_thread(self._require_background_destinations, [resolved], destinations)
            prefix = await self.plugin.review_transcript(result)
            packet = archived[ordinal - 1] if archived else None
            if packet and prefix.get("instruction_digest") != contract_digest({"system": packet["system"]}):
                raise ValueError("Source worker instruction differs from its archived Grimoire role")
            packets.append(packet)
            sources.append(
                dict(
                    agent_id=member["agent_id"],
                    source_id=head,
                    generation=member.get("generation", 1),
                    through_seq=roster["through_seq"],
                    authority=authority,
                    history=prefix,
                )
            )
            routes.append(resolved)
            items.append(member["item"])
        return sources, routes, items, packets, writers

    async def _worktree_assignments(self, receipt, writers, fresh, count, continued, worker_store, *, target=None,
                                    goal_handoff=None, goal_baseline=None, operator_sources=None, required_edits=(),
                                    foreground_required_edits=(), foreground_required_paths=None):
        from wairu.subagents import subagent_system_prompt

        if not (self.guarded_streams or worker_store):
            raise ValueError("Writable worktrees require checkpointed native workers")
        manager = await asyncio.to_thread(Worktrees, self.journal, Path(receipt.workspace))
        prior = next(iter(writers.values()), None)
        worktree_scope = await asyncio.to_thread(
            self.plugin.worktree_scope, admitted=prior.manifest["worktree_catalog"] if prior else None,
            admitted_digest=self._worktree_catalog_digest,
        )
        catalog = worktree_scope[1]
        bindings = [None] * count
        for ordinal, writer in writers.items():
            if catalog != writer.manifest["worktree_catalog"]:
                raise ValueError("The continued writer's worktree tool catalog changed")
            if writer.manifest.get("worker_checkpoint", {}).get("store") != worker_store:
                raise ValueError("The continued writer's session store changed")
            continued_binding = await asyncio.to_thread(
                manager.continue_worker, writer.binding, writer.checkpoint,
                source=operator_sources[ordinal - 1] if operator_sources and not writer.exact_checkpoint else None,
            )
            if writer.exact_checkpoint and continued_binding["checkpoint"] != writer.checkpoint:
                raise ValueError("The incomplete draft changed before the follow-up")
            bindings[ordinal - 1] = continued_binding
        for ordinal, assignment in enumerate(fresh, continued + 1):
            if goal_handoff:
                bindings[ordinal - 1] = await asyncio.to_thread(
                    bind_goal_handoff, manager, receipt.workspace, receipt.parent, assignment, goal_handoff, catalog,
                )
            elif assignment is not None:
                bindings[ordinal - 1] = await asyncio.to_thread(manager.bind_worker, assignment, target=target)
        baselines = {}
        for ordinal in required_edits:
            binding = bindings[ordinal - 1]
            baselines[str(ordinal)] = await asyncio.to_thread(manager.worker_checkpoint, binding)
            if binding != await asyncio.to_thread(manager.bind_worker, binding["assignment"], target=target):
                raise ValueError("The required writer's clean baseline changed during admission")
        checkouts = {ordinal: WorkerCheckout(manager, binding, baseline=goal_baseline,
                                              edit_baseline=baselines.get(str(ordinal)))
                     for ordinal, binding in enumerate(bindings, 1) if binding}
        for ordinal, checkout in checkouts.items():
            checkout.require_tool_scope(catalog, ordinal)
        system = subagent_system_prompt() + (
            "\n\nUse paths relative to your assigned Git worktree. Leave changes in the worktree for review."
            " If patch_file is available, create an owned file with old_string=\"\", its contents in new_string,"
            " and expected_revision=\"absent\"."
            "\n\nIf the task names a pinned Wairu draft check, the host runs it after each successful edit group."
            " Its configuration is supplied outside the worktree. Do not search for or run the pinned verifier yourself."
            " Use draft_check in the edit tool feedback to see the result and repair any reported failure."
        )
        manifest = {
            "member_worktrees": bindings, "worktree_catalog": catalog, "worktree_system": system,
            **({"goal_worktree_handoff": goal_handoff} if goal_handoff else {}),
            **({"goal_worktree_baseline": goal_baseline} if goal_baseline else {}),
            **({"required_edit_baselines": baselines, "required_edit_guidance": FRESH_EDIT_GUIDANCE} if baselines else {}),
            **({"foreground_required_edits": list(foreground_required_edits)} if foreground_required_edits else {}),
            **({"foreground_required_edit_paths": foreground_required_paths} if foreground_required_paths else {}),
        }
        retained = {str(position): writer.retained_edits for position, writer in writers.items()
                    if writer.retained_edits is not None}
        if retained and foreground_required_paths:
            manifest["foreground_retained_path_edits"] = retained
        manifest["worktree_binding"] = worktree_binding_digest(manifest)
        return checkouts, worktree_scope, manifest

    def _fresh_roles(self, role, member_roles, count, offset):
        if role is _OMITTED and member_roles is _OMITTED:
            return [None] * count
        if not count or (role is not _OMITTED and member_roles is not _OMITTED):
            raise ValueError("Choose either role or member_roles for fresh items only")
        choices = [role] * count if role is not _OMITTED else member_roles
        if not isinstance(choices, list) or len(choices) != count:
            raise ValueError("member_roles requires one entry per fresh item")
        bound = {}
        selected = []
        for ordinal, selector in enumerate(choices, offset + 1):
            if selector is None and member_roles is not _OMITTED and self.role_grants:
                selected.append(None)
                continue
            if selector not in self.role_grants:
                raise ValueError(f"Member {ordinal} requested an ungranted worker role")
            if selector not in bound:
                try:
                    bound[selector] = self._archived_roles[selector] if self._archived_roles else bind_worker(self.runtime, selector)
                except ValueError as exc:
                    raise ValueError(f"Member {ordinal}: {exc}") from exc
            selected.append(bound[selector])
        return selected

    async def run(
        self,
        description: str,
        prompt_template: str | None = None,
        items: object = _OMITTED,
        fork: bool = False,
        model: object = _OMITTED,
        member_models: object = _OMITTED,
        resume_agent_ids: object = _OMITTED,
        role: object = _OMITTED,
        member_roles: object = _OMITTED,
        member_worktrees: object = _OMITTED,
        worker: object = _OMITTED,
        member_workers: object = _OMITTED,
        member_timeout_seconds: int | None = None,
        member_required_reads: list | None = None,
        member_required_findings: list | None = None,
        nested_read_targets: object = _OMITTED,
        board_tasks: object = _OMITTED,
        member_tool_schema_eager: object = _OMITTED,
        member_engines: object = _OMITTED,
        *,
        _wake_request: str | None = None,
        _parent_effect: dict | None = None,
        _parent_dialogue: dict | None = None,
        _goal_at: int | None = None,
        _goal_handoff: dict | None = None,
        _goal_baseline: dict | None = None,
        _goal_deadline: float | None = None,
        _goal_compaction: dict | None = None,
        _delegating_worker: RecordedWorker | None = None,
        _delegated_system: str | None = None,
        _operator_submission: OperatorSubmission | None = None,
        _operator_route_pins: dict[str, MemberRoute] | None = None,
        _tower_completed=None,
        _parent_tool_step: dict | None = None,
        _approved_routes: str | None = None,
    ) -> dict[str, Any]:
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        if member_timeout_seconds is not None:
            check_member_timeout(member_timeout_seconds)
            if _operator_submission is None:
                raise ValueError("Reviewer time limits must be set by the operator")
        else:
            member_timeout_seconds = self.member_timeout_seconds
        workflow_review = (_parent_effect or {}).get("review")
        goal_round = (_parent_effect or {}).get("goal")
        if not goal_round and any(value is not None for value in (_goal_handoff, _goal_baseline, _goal_deadline, _goal_compaction)):
            raise ValueError("Goal worktree options require a recorded goal round")
        tower_launch = _operator_submission is not None and _operator_submission.tower_plan is not None
        compare_models = _operator_submission is not None and _operator_submission.compare_models
        nested_parent = _parent_effect if _delegating_worker else None
        foreground_reads = self.require_reads and _operator_submission is None
        wake_scope = None
        if _wake_request:
            wake_scope = await asyncio.to_thread(
                wake_ancestry, self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, _wake_request,
            )
            if reason := self._unavailable():
                return {"ok": False, "error": reason}
            if wake_scope and wake_scope.get("native_group") and wake_scope["native_group"] != self.peer_group:
                return {"ok": False, "error": "Enable this wake's original review peer group"}
        task_board = None if wake_scope else self.task_board
        nested_limit = None if wake_scope else self.nested_reviewers
        if task_board and (not _parent_effect or "turn" not in _parent_effect or workflow_review
                           or goal_round or nested_parent or _wake_request):
            return {"ok": False, "error": "Task boards require an approved swarm call from the recorded parent"}
        if nested_limit and (_parent_effect is None or workflow_review or nested_parent or goal_round):
            return {"ok": False, "error": "Nested reviewers require a recorded coding parent and approved swarm request"}
        spec_board = None
        member_eager = []
        native_engines = None
        nested_worker_system = self._nested_worker_system if nested_limit and isinstance(self._nested_worker_system, str) else None
        try:
            if nested_read_targets is not _OMITTED:
                if not nested_limit:
                    raise ValueError("Nested source targets need a recorded root Swarm.")
                nested_read_targets = self._review_nested_read_targets(nested_read_targets, resume_agent_ids)
            if board_tasks is not _OMITTED:
                if not task_board or not _parent_effect or _parent_effect.get("board_tasks") != board_tasks:
                    raise ValueError("An approved recorded parent must select the exact board tasks.")
                spec_board, items = await asyncio.to_thread(
                    self._board_launch, board_tasks, description=description, template=prompt_template,
                    items=items, continuations=resume_agent_ids, fork=fork, worktrees=member_worktrees,
                )
                prompt_template = ITEM
            solo_allowed = (
                foreground_reads or spec_board is not None or _operator_submission is not None or goal_round
                or nested_parent or self.nested_read_targets or (workflow_review and workflow_review.get("discovery"))
            )
            items, prompts, requests = _review_inputs(
                description, prompt_template, items, resume_agent_ids,
                minimum=1 if solo_allowed else 2,
                worktrees=member_worktrees if _operator_submission is not None else None,
            )
            if _operator_submission and _operator_submission.member_tool_schema_eager is not None:
                member_eager = normalize_member_eager_tools(_operator_submission.member_tool_schema_eager, len(items))
            if member_tool_schema_eager is not _OMITTED:
                if (not _parent_effect or not self._worker_tool_schema
                        or _operator_submission or workflow_review or goal_round or nested_parent):
                    raise ValueError("Per-worker initial tool choices require an approved recorded Swarm call")
                member_eager = normalize_member_eager_tools(member_tool_schema_eager, len(items))
            if member_engines is not _OMITTED:
                from wairu.sessions.swarm_darwin import fresh_worker_engines

                if (not _parent_effect or not self.darwin_worker_policy or _operator_submission
                        or workflow_review or goal_round or nested_parent):
                    raise ValueError("The recorded parent must grant Darwin workers before choosing member engines")
                native_engines = fresh_worker_engines(member_engines, len(items), member_worktrees)
            if foreground_reads:
                if (not _parent_effect or "turn" not in _parent_effect or workflow_review or goal_round
                        or nested_parent or _wake_request or board_tasks is not _OMITTED or requests
                        or member_worktrees is not _OMITTED):
                    raise ValueError("Required source ranges need a recorded foreground call with fresh read-only items")
                member_required_reads = validate_foreground_reads(member_required_reads, len(items))
            elif nested_parent:
                read_policy = _delegating_worker.nested_read_policy
                if member_required_reads is not None or read_policy == "required":
                    if read_policy not in {"optional", "required"}:
                        raise ValueError("The recorded root did not enable nested source ranges")
                    member_required_reads = validate_foreground_reads(member_required_reads, len(items))
            elif member_required_reads is not None or (_operator_submission and _operator_submission.requires_reads):
                from wairu.sessions.swarm_evidence import align_member_evidence, validate_required_reads

                if not _operator_submission or not _operator_submission.requires_reads or tower_launch:
                    raise ValueError("Required reads need an operator submission")
                member_required_reads = validate_required_reads(
                    align_member_evidence(member_required_reads, len(items), len(requests), []),
                    len(items) + len(requests), commits=_operator_submission.review_commits,
                )
            if nested_parent and member_required_findings is not None:
                from wairu.sessions.council_sources import passage_type
                from wairu.sessions.swarm_findings import bind_nested_findings

                member_required_findings = bind_nested_findings(
                    member_required_findings, member_required_reads, _delegating_worker.nested_findings_policy,
                )
                passage_type()
            elif member_required_findings is not None or (_operator_submission and _operator_submission.requires_findings):
                from wairu.sessions.council_sources import passage_type
                from wairu.sessions.findings_source_guidance import DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES
                from wairu.sessions.swarm_evidence import align_member_evidence
                from wairu.sessions.swarm_findings import (
                    CALCULATION_CONTEXT_FINDING_PROMPT_VERSION,
                    DEFAULT_CALCULATION_ASSIGNMENT_BYTES,
                    MAX_EXCERPT_BYTES,
                    finding_prompt_version,
                    valid_calculation_assignment_bytes,
                    validate_member_findings,
                )

                if (not _operator_submission or not _operator_submission.requires_findings
                        or tower_launch or _operator_submission.worktrees or member_worktrees is not _OMITTED):
                    raise ValueError("Required findings need read-only operator assignments")
                member_required_findings = validate_member_findings(
                    align_member_evidence(member_required_findings, len(items), len(requests), None),
                    member_required_reads,
                )
                protocol = (getattr(self.dispatcher._llmcore, "config", None) or {}).get("wairu", {}).get("protocol", {})
                opening_read = protocol.get("required_read_tool_opening", True)
                if type(opening_read) is not bool:
                    raise ValueError("wairu.protocol.required_read_tool_opening must be a boolean")
                calculation_feedback = protocol.get("worker_findings_calculation_feedback", True)
                if type(calculation_feedback) is not bool:
                    raise ValueError("wairu.protocol.worker_findings_calculation_feedback must be a boolean")
                assignment_bytes = protocol.get("worker_findings_calculation_assignment_bytes", DEFAULT_CALCULATION_ASSIGNMENT_BYTES)
                if not valid_calculation_assignment_bytes(assignment_bytes):
                    raise ValueError("wairu.protocol.worker_findings_calculation_assignment_bytes must be an integer "
                                     f"from 0 to {MAX_EXCERPT_BYTES}")
                admitted_findings = []
                for policy in member_required_findings:
                    if policy is None:
                        admitted_findings.append(None)
                        continue
                    version = finding_prompt_version(
                        policy, calculation_feedback=calculation_feedback, assignment_bytes=assignment_bytes,
                    )
                    admitted = {"expand_literal_citations": True,
                                "synthesis_excerpt_bytes": DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES,
                                "require_opening_read": opening_read, **policy, "prompt_version": version}
                    if version == CALCULATION_CONTEXT_FINDING_PROMPT_VERSION:
                        admitted["correction_assignment_bytes"] = assignment_bytes
                    admitted_findings.append(admitted)
                member_required_findings = admitted_findings
                passage_type()
            if goal_round and items:
                prompts = [prompt_template.replace(ITEM, item, 1) for item in items]
            if compare_models:
                if (len(items) != 1 or requests or fork or self.worker_preset or _parent_effect is not None
                        or tower_launch or _operator_submission.readers is not None or model is not _OMITTED
                        or member_roles is not _OMITTED or member_worktrees is not _OMITTED):
                    raise ValueError("A model comparison requires one fresh read-only assignment and direct model routes.")
                member_models = comparison_routes(member_models)
                require_comparison_size(prompts[0], len(member_models))
                items = items * len(member_models)
                prompts = prompts * len(member_models)
                member_eager *= len(member_models)
                if member_required_reads:
                    member_required_reads = member_required_reads * len(member_models)
                if member_required_findings is not None:
                    member_required_findings = member_required_findings * len(member_models)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        worker_names = []
        profiles = {}
        memory_requested = False
        selected_workers = worker is not _OMITTED or member_workers is not _OMITTED
        if self.worker_preset:
            profiles = worker_profiles(self.worker_preset)
            selection = {
                key: value for key, value in (
                    ("worker", worker), ("member_workers", member_workers), ("model", model),
                    ("member_models", member_models), ("role", role), ("member_roles", member_roles),
                    ("member_worktrees", member_worktrees),
                ) if value is not _OMITTED
            }
            try:
                worker_names = select_preset_workers(self.worker_preset, profiles, len(items), selection)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            if worker_names:
                member_models = [profiles[name]["route"] for name in worker_names]
                role_choices = [profiles[name]["role"] for name in worker_names]
                if any(role_choices):
                    member_roles = role_choices
                memory_requested = any("memory" in profiles[name] for name in worker_names)
                if memory_requested and (requests or fork or workflow_review or goal_round or nested_parent or _wake_request):
                    return {"ok": False, "error": "Owner-taught memory needs a fresh independent Swarm assignment."}
        elif selected_workers:
            return {"ok": False, "error": "Select a swarm preset before requesting named workers"}
        if requests and "resume_agent_ids" not in self._tool.parameters["properties"]:
            return {"ok": False, "error": "This session lacks llmcore worker continuation support"}
        assignments = []
        if member_worktrees is not _OMITTED:
            if (
                not self.worktree_grants or not items or not isinstance(member_worktrees, list)
                or len(member_worktrees) != len(items)
                or any(key is not None and key not in self.worktree_grants for key in member_worktrees)
            ):
                return {"ok": False, "error": "Choose one granted worktree ID or null per fresh item"}
            assignments = [key for key in member_worktrees if key is not None]
            if len(set(assignments)) != len(assignments) or (assignments and fork):
                return {"ok": False, "error": "Use distinct worktree assignments without a parent history fork"}
        if requests and fork:
            return {
                "ok": False,
                "error": "Parent forks and worker continuations cannot share a batch",
            }
        if type(fork) is not bool:
            return {"ok": False, "error": "fork must be a boolean"}
        if _parent_dialogue is not None and (not _parent_effect or not fork):
            return {"ok": False, "error": "Parent dialogue requires a recorded fork"}
        try:
            choices = self._fresh_model_choices(len(items), model, member_models, fork=fork)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if fork and not self.allow_fork:
            return {"ok": False, "error": "Enable parent history with /swarm on --fork"}
        if fork and (not self._history or self._history.session != self.dispatcher.session_id):
            return {"ok": False, "error": self._history_error}
        budget_id = self.budget_id
        guarded = self.guarded_streams
        wait_for_peer_reservations = bool(guarded and budget_id and (
            workflow_review.get("wait_for_peer_reservations", False) if workflow_review else
            getattr(self.plugin, "wait_for_peer_reservations", False)
        ))
        if guarded and items and not fork and not choices:
            return {"ok": False, "error": "Choose a granted route for every fresh guarded worker"}
        self._running = True
        inherited_route = None
        try:
            try:
                routes = []
                if nested_parent:
                    routes = [_delegating_worker.route] * len(items)
                elif fork and self.plugin.supports_pinned_forks():
                    service = self.dispatcher.last_service or {}
                    instance, model_id = service.get("configured_instance"), service.get("model")
                    if not instance or not model_id:
                        raise ValueError(
                            "Cannot fork without the parent call's configured serving instance"
                        )
                    routes = await asyncio.to_thread(
                        self._resolve_routes,
                        [f"{instance}/{model_id}"] * len(items),
                        budget_id,
                        inherited=True,
                        guarded_stream=guarded,
                    )
                    if (
                        routes[0].provider != service.get("provider")
                        or routes[0].instance != instance
                    ):
                        raise ValueError("Parent route changed before fork admission")
                elif choices:
                    routes = await asyncio.to_thread(
                        self._resolve_routes, choices, budget_id, guarded_stream=guarded,
                        output_cap=workflow_review["output_limit"] if workflow_review else None,
                    )
                    if goal_round or tower_launch:
                        routes = [replace(route, destination_revision=checked_destination(self.dispatcher._llmcore, route.target))
                                  for route in routes]
                    if workflow_review:
                        pinned = [read_member_route(record) for record in workflow_review_route_records(workflow_review)]
                        if len(pinned) != len(routes) or any(
                            not isinstance(route, MemberRoute) or not isinstance(bound, MemberRoute)
                            or replace(bound, destination_revision=route.destination_revision, openrouter_quote=None) != route
                            or (route.destination_revision and route.destination_revision != bound.destination_revision)
                            for route, bound in zip(routes, pinned, strict=True)
                        ):
                            raise ValueError("The workflow review route changed")
                        routes = pinned
                elif items and (_parent_tool_step is not None or (
                    _parent_effect is None and _operator_submission is None and not _wake_request
                    and provider_tool_active()
                )):
                    inherited_route, route = await asyncio.to_thread(self._parent_worker_route, _parent_tool_step)
                    if route is not None:
                        routes = [route] * len(items)
            except (ConfigError, ValueError) as exc:
                return {"ok": False, "error": str(exc)}
            selected_roles = await asyncio.to_thread(
                self._fresh_roles, role, member_roles, len(items), len(requests)
            )
            fresh_checkouts = member_worktrees if assignments else [None] * len(items)
            for ordinal, (bound, assignment) in enumerate(zip(selected_roles, fresh_checkouts, strict=True), len(requests) + 1):
                if bound:
                    check_role_assignment(bound.descriptor.output, assignment, ordinal)
            receipt = SwarmReceipts(
                self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id,
                _operator_submission.batch if _operator_submission else _parent_effect["batch"] if _parent_effect else None,
                goal_at=_goal_at, on_receipt=self._on_batch_receipt,
            )
            async with AsyncExitStack() as batch_scope:
                batch_scope.enter_context(receipt.claim())
                if _operator_submission and await asyncio.to_thread(
                    operator_manifest, self.journal, receipt.workspace, receipt.id, submission=_operator_submission,
                ):
                    return {"ok": True, "batch_id": receipt.id, "reused": True}
                scoped, policy = await asyncio.to_thread(
                    self.review_scope, workspace_only=receipt.workspace if memory_requested else None,
                )
                if (_operator_submission and _operator_submission.readers is not None
                        and policy["readers"] != _operator_submission.readers):
                    raise ValueError("The approved background reader scope changed")
                worker_store = None
                if (_parent_effect or assignments or _operator_submission or self.code_index) and not (
                    budget_id or self.allow_peers or self.peer_group or _wake_request
                ):
                    worker_store = self.plugin.buffered_worker_store()
                if _operator_submission and not (guarded or worker_store):
                    raise ValueError("Operator swarms require a persistent llmcore session store for recovery")
                if foreground_reads and not (guarded or worker_store):
                    raise ValueError("Required foreground reads need a persistent llmcore session store or guarded transport")
                if (worker_store and _parent_effect and not routes and not requests
                        and (self.worker_compaction or {}).get("rolling_tokenizer") == "provider"):
                    inherited = await asyncio.to_thread(self._inherited_tokenizer_route)
                    if inherited is not None:
                        routes = [inherited] * len(items)
                index_reader = None
                if self.code_index:
                    if not (guarded or worker_store) or workflow_review or nested_parent or _wake_request:
                        raise ValueError("Swarm code search requires recoverable independent workers")
                    if self.dispatcher.tool_allowlist is not None and "search_code" not in self.dispatcher.tool_allowlist:
                        raise ValueError("The active persona does not grant code search")
                    collection, selected_generation = parse_review_index(self.code_index)
                    index_reader = await batch_scope.enter_async_context(bind_review_index(
                        self.journal, receipt.workspace, scoped, collection=collection, generation=selected_generation,
                    ))
                    scoped = [*scoped, (index_reader.definition(), None)]
                commits, git_reader = None, None
                if _operator_submission:
                    from wairu.sessions.swarm_follow_up import follow_review_commits

                    inherited = await asyncio.to_thread(
                        follow_review_commits, self.journal, receipt.workspace, _operator_submission,
                    )
                    commits = inherited or _operator_submission.review_commits
                    if commits:
                        if assignments:
                            raise ValueError("Reviewers with committed source require a read-only batch")
                        git_reader = bind_review_files(receipt.workspace, scoped, commits)
                        if git_reader:
                            scoped = [*scoped, (git_reader.definition(), None)]
                        elif inherited:
                            raise ValueError("The original Git review requires its numbered file reader")
                        else:
                            commits = None
                checkout_mounts, worktree_scope, worktree_manifest = {}, None, {}
                if any(selected_roles) or requests or worker_store or nested_limit or nested_parent:
                    scoped = freeze_readers(scoped)
                sources, packets, writers = [], [], {}
                verifications = bound_verifications(_operator_submission.record()) if _operator_submission else {}
                if requests:
                    try:
                        sources, prior_routes, prior_items, packets, writers = await self._continuations(
                            receipt, requests, policy, budget_id, scoped,
                            verifications=verifications, operator=_operator_submission is not None,
                            partial_draft=_operator_submission.partial_draft if _operator_submission else None,
                            parent_turn=(_parent_effect or {}).get("turn"),
                        )
                    except (ValueError, OSError, sqlite3.Error) as exc:
                        return {"ok": False, "error": str(exc)}
                    routes = prior_routes + (routes or [None] * len(items))
                    items = prior_items + items
                    prompts = list(requests.values()) + prompts
                operator_marker = _operator_submission.record() if _operator_submission else {}
                foreground_required_edits, foreground_required_paths = (), {}
                if (self.required_edit_worktrees or self.required_worktree_paths) and not _operator_submission:
                    continued_ids = [
                        writers[position].binding["assignment"] if position in writers else None
                        for position in range(1, len(sources) + 1)
                    ]
                    selected_worktrees = [*continued_ids, *fresh_checkouts]
                    foreground_required_edits = required_worktree_positions(
                        selected_worktrees, set(self.required_edit_worktrees) | self.required_worktree_paths.keys(),
                    )
                    foreground_required_paths = worktree_paths_by_member(selected_worktrees, self.required_worktree_paths)
                    if foreground_required_edits and (
                        not _parent_effect or "turn" not in _parent_effect or workflow_review or goal_round or nested_parent
                    ):
                        raise ValueError("Required worktree edits need a recorded foreground Lite call")
                required_edits = foreground_required_edits or required_edit_members({"operator_submission": operator_marker})
                required_paths = operator_marker.get("member_required_edit_paths", foreground_required_paths)
                edit_retries = (
                    min(self.plugin.required_edit_retry_turns, policy["iterations"] - 1) if required_edits else 0
                )
                path_progress_policy = HOSTED_REQUIRED_PATH_PROGRESS if required_paths and edit_retries else False
                read_limit_turns = self.plugin.required_edit_read_limit_turns if edit_retries else 0
                focus_read_rounds = self.plugin.required_edit_focus_read_rounds if edit_retries else None
                if read_limit_turns >= policy["iterations"]:
                    read_limit_turns = 0
                count_uncapped_turns = bool(read_limit_turns and self.plugin.required_edit_count_uncapped_turns)
                if operator_marker.get("require_edit") is True and not required_paths:
                    prompts[0] += ("\n\nThe owner requires a real change to an owned file in this follow-up. "
                                   "Check the current file and use a native edit tool before reporting delivery.")
                else:
                    for ordinal in required_edits:
                        if str(ordinal) not in required_paths:
                            prompts[ordinal - 1] += FRESH_EDIT_GUIDANCE
                if required_paths:
                    from wairu.sessions.required_edits import edit_requirement

                    for position, paths in required_paths.items():
                        prior_writer = writers.get(int(position))
                        retained = [edit["path"] for edit in prior_writer.retained_edits or ()] if prior_writer else []
                        if retained:
                            prompts[int(position) - 1] += (
                                "\n\nVerified edits from your partial draft remain in these files: "
                                + json.dumps(retained, ensure_ascii=True) + ". Preserve them and finish the remaining files."
                            )
                            if prior_writer.output_truncated:
                                prompts[int(position) - 1] += (
                                    " The previous reply was truncated at the output limit. Use the saved tool receipts "
                                    "as the record of delivered changes."
                                )
                        prompts[int(position) - 1] += "\n\n" + edit_requirement([path for path in paths if path not in retained])
                if (_operator_submission
                        and (_operator_submission.source_pins is not None or _operator_submission.destinations is not None)
                        and continued_source_pins(sources) != (_operator_submission.source_pins or [])):
                    raise ValueError("A reviewer changed after the follow-up was approved")
                if _operator_submission and _operator_submission.destinations is not None:
                    destinations = _operator_submission.destinations
                    if (any(not isinstance(route, MemberRoute) for route in routes)
                            or {route.grant for route in routes} != destinations.keys()
                            or (_operator_route_pins is not None and any(
                                replace(_operator_route_pins[route.grant], destination_revision=None)
                                != replace(route, destination_revision=None) for route in routes
                            ))):
                        raise ValueError("The approved background reviewer routes changed")
                    await asyncio.to_thread(self._require_background_destinations, routes, destinations)
                    routes = [replace(route, destination_revision=destinations[route.grant]) for route in routes]
                elif not guarded and routes and len(sources) < len(routes) and not (self.worker_preset or _wake_request):
                    fresh_routes = await asyncio.to_thread(self._pin_direct_worker_destinations, routes[len(sources):])
                    routes = routes[:len(sources)] + fresh_routes
                if _approved_routes is not None:
                    routes = await asyncio.to_thread(self._pin_direct_worker_destinations, routes)
                    if swarm_route_digest(routes, sources) != _approved_routes:
                        raise ValueError("Worker routes changed after approval. Propose the swarm again for review.")
                native_stream = bool(_operator_submission and _operator_submission.stream)
                if native_stream:
                    await asyncio.to_thread(self._require_streaming_workers, routes)
                if _operator_submission:
                    resumed_engines = _operator_submission.resume_engines or {}
                    engine_names = [resumed_engines.get(source["agent_id"]) for source in sources]
                else:
                    engine_names = ["darwin" if position in writers and writers[position].darwin_engine else None
                                    for position in range(1, len(sources) + 1)]
                fresh_engines = _operator_submission.member_engines if _operator_submission else native_engines
                workflow_engines = workflow_review.get("member_engines") if workflow_review else None
                if workflow_engines is not None:
                    fresh_engines = ["darwin" if binding else None for binding in workflow_engines]
                engine_names.extend(fresh_engines or [None] * (len(items) - len(sources)))
                worker_tool_schema = {}
                if (guarded or worker_store) and any(name != "darwin" for name in engine_names):
                    worker_tool_schema = dict(self._worker_tool_schema or self._configured_worker_tool_schema())
                if any(entry is not None for entry in member_eager):
                    if not worker_tool_schema:
                        raise ValueError("Set wairu.subagents.tool_schema_budget for recorded Lite initial tool choices")
                    eager_by_member = [None] * len(sources) + member_eager
                    if any(eager is not None and engine == "darwin"
                           for eager, engine in zip(eager_by_member, engine_names, strict=True)):
                        raise ValueError("Per-worker initial tool choices require Lite workers")
                    worker_tool_schema["member_tool_schema_eager"] = eager_by_member
                expected = (_operator_submission.expected_destinations or {}) if _operator_submission else {}
                pool_reviews = (_operator_submission.expected_pool_reviews or {}) if _operator_submission else {}
                if any(isinstance(route, CodingPool) for route in routes):
                    client = self.dispatcher._llmcore
                    protocol = client.config.get("wairu", {}).get("protocol", {})
                    capped_lite = bool(protocol.get("worker_pool_input_limit", 0))
                    routes = await asyncio.to_thread(lambda: [
                        route.bind_destinations(client)
                        if isinstance(route, CodingPool) and not route.destination_bindings()
                        and (engine_names[index] == "darwin" or route.grant in expected
                             or route.grant in pool_reviews or capped_lite)
                        else route for index, route in enumerate(routes)
                    ])
                if expected:
                    observed = {route.grant: route.destination_bindings() for route in routes if route is not None}
                    if any(observed.get(grant) != bindings for grant, bindings in expected.items()):
                        raise ValueError("A saved worker destination changed. Choose the worker's route again.")
                if pool_reviews:
                    observed_pools = {route.grant: route.review_digest for route in routes
                                      if isinstance(route, CodingPool) and route.grant in pool_reviews}
                    if observed_pools != pool_reviews:
                        raise ValueError("A reviewed pool changed. Preview the worker's pool again before launching.")
                if guarded:
                    routes = await self._prepare_managed_worker_routes(
                        routes, budget_id, output_cap=workflow_review["output_limit"] if workflow_review else None,
                    )
                await verify_worker_efforts(self.dispatcher._llmcore, routes)
                if assignments or writers:
                    target = None
                    if tower_launch:
                        plan = _operator_submission.tower_plan
                        target = plan["base"], plan["head"]
                    checkout_mounts, worktree_scope, worktree_manifest = await self._worktree_assignments(
                        receipt, writers, member_worktrees if assignments else [], len(items), len(sources), worker_store,
                        target=target, goal_handoff=_goal_handoff, goal_baseline=_goal_baseline,
                        operator_sources=sources if _operator_submission and not tower_launch else None,
                        required_edits=tuple(ordinal for ordinal in required_edits if ordinal > len(sources)),
                        foreground_required_edits=foreground_required_edits,
                        foreground_required_paths=foreground_required_paths,
                    )
                if required_paths:
                    from wairu.sessions.swarm_required_paths import validate_required_path_grants

                    bindings = [checkout_mounts[ordinal].binding if ordinal in checkout_mounts else None
                                for ordinal in range(1, len(items) + 1)]
                    validate_required_path_grants(required_paths, bindings, required_edits)
                    for position, paths in required_paths.items():
                        checkout = checkout_mounts[int(position)]
                        for path in paths:
                            checkout.resolve(path, [str(checkout.root)], write=True)
                opening_sources = {}
                if _operator_submission and (_operator_submission.opening_sources or _operator_submission.opening_queries
                                             or _operator_submission.opening_symbols):
                    from wairu.sessions.swarm_opening_sources import (
                        capture_opening_sources,
                        find_opening_sources,
                        opening_source_prompt,
                    )

                    selections = _operator_submission.opening_sources or {}
                    if _operator_submission.opening_queries:
                        selections = await find_opening_sources(
                            selections, _operator_submission.opening_queries, checkout_mounts, len(sources),
                            self.plugin.config, index_reader, worktree_manifest["worktree_catalog"],
                        )
                    opening_sources = await capture_opening_sources(
                        selections, checkout_mounts, len(sources), self.plugin.config, worktree_manifest["worktree_catalog"],
                        symbols=_operator_submission.opening_symbols,
                    )
                    for position, excerpts in opening_sources.items():
                        prompts[int(position) - 1] += opening_source_prompt(excerpts)
                fresh_draft_checks = (board_draft_bindings(worktree_manifest.get("member_worktrees", ()), self.board_draft_checks)
                                      if spec_board else {})
                continued_draft_checks = {}
                if self.foreground_draft_checks and not _operator_submission:
                    fresh_draft_checks, continued_draft_checks = foreground_draft_bindings(
                        worktree_manifest.get("member_worktrees", ()), self.foreground_draft_checks,
                    )
                    if fresh_draft_checks or continued_draft_checks:
                        if not _parent_effect or "turn" not in _parent_effect or workflow_review or goal_round or nested_parent:
                            raise ValueError("Worktree draft checks require a recorded foreground Lite call")
                        from wairu.sessions.worktree_verifiers import pin_profile_draft_check

                        for position, expected in fresh_draft_checks.items():
                            checkout = checkout_mounts[int(position)]
                            pin = await asyncio.to_thread(pin_profile_draft_check, checkout.worktrees, checkout.binding,
                                                         expected["check"])
                            if pin != expected:
                                raise ValueError("The approved foreground draft check changed before launch")
                        worktree_manifest["foreground_draft_checks"] = True
                        worktree_manifest["worktree_binding"] = worktree_binding_digest({
                            **worktree_manifest, "fresh_draft_checks": fresh_draft_checks,
                            "continued_draft_checks": continued_draft_checks,
                        })
                if _operator_submission and checkout_mounts:
                    from wairu.sessions.worktree_verifiers import pin_profile_draft_check

                    selections = dict(enumerate(_operator_submission.member_draft_checks or (), len(sources) + 1))
                    for ordinal, checkout in checkout_mounts.items():
                        check = selections.get(ordinal)
                        if ordinal <= len(sources) or (check is None and str(ordinal) in fresh_draft_checks):
                            continue
                        pin = await asyncio.to_thread(pin_profile_draft_check, checkout.worktrees, checkout.binding,
                                                     check, check_base=_operator_submission.check_base)
                        if pin is not None:
                            fresh_draft_checks[str(ordinal)] = pin
                if _operator_submission and writers:
                    from wairu.sessions.worktree_verifiers import continue_profile_draft_pin, select_continued_draft_check

                    for ordinal, writer in writers.items():
                        position = str(ordinal)
                        if position in verifications:
                            continue
                        checkout = checkout_mounts[ordinal]
                        if name := _operator_submission.resume_draft_check:
                            continued_draft_checks[position] = await asyncio.to_thread(
                                select_continued_draft_check, checkout.worktrees, checkout.binding, name,
                            )
                            continue
                        _, prior_ordinal = member_ref(sources[ordinal - 1]["source_id"])
                        prior_pin = admitted_draft_check(writer.manifest, prior_ordinal)
                        pin = continue_profile_draft_pin(prior_pin, checkout.binding)
                        if pin:
                            continued_draft_checks[position] = pin
                if verifications:
                    from wairu.sessions.swarm_follow_up import verifier_feedback_prompt

                    for position, check in verifications.items():
                        ordinal = int(position)
                        if ordinal > len(sources) or not (checkout := checkout_mounts.get(ordinal)):
                            raise ValueError("Verifier feedback requires a continued writable worker")
                        prompts[ordinal - 1] = await asyncio.to_thread(
                            verifier_feedback_prompt, checkout.worktrees, checkout.binding, check["verification"],
                            prompts[ordinal - 1], recheck=check.get("recheck", False), draft_failure=check.get("draft_failure"),
                            workspace=receipt.workspace,
                        )
                role_manifest = {}
                if workflow_review and (approved_roles := workflow_review.get("role_manifest")):
                    scoped = freeze_readers(scoped)
                    if reader_catalog(scoped) != approved_roles["reader_catalog"]:
                        raise ValueError("Worker reader schemas differ from the approved workflow catalog")
                    packets = [
                        admit_member_role(packet, scoped, ordinal) if packet else None
                        for ordinal, packet in enumerate(manifest_roles({**approved_roles, "items": items}), 1)
                    ]
                    role_manifest = freeze_roles(packets, workflow_review["system"], scoped)
                elif any(packets) or any(selected_roles):
                    from wairu.subagents import subagent_system_prompt

                    base = nested_worker_system or subagent_system_prompt()
                    for ordinal, bound in enumerate(selected_roles, len(packets) + 1):
                        checkout = checkout_mounts.get(ordinal)
                        if bound and checkout:
                            instruction = worktree_instructions(worktree_manifest["worktree_system"], checkout.binding)
                            packet = role_packet(bound, instruction)
                            packet["worktree_assignment"] = checkout.binding["assignment"]
                            packets.append(packet)
                        else:
                            packets.append(role_packet(bound, base) if bound else None)
                    for ordinal, packet in enumerate(packets, 1):
                        if packet:
                            checkout = checkout_mounts.get(ordinal)
                            packets[ordinal - 1] = admit_member_role(
                                packet, scoped, ordinal, checkout=checkout.binding if checkout else None,
                                writer_tools=worktree_scope[0] if worktree_scope else (),
                            )
                    role_manifest = freeze_roles(packets, base, scoped)
                member_memory_pins = {}
                if memory_requested:
                    from wairu.sessions.swarm_memory import select_worker_memory

                    member_memory_pins = await asyncio.to_thread(
                        select_worker_memory, self.journal, receipt.workspace, profiles, worker_names, packets, prompts,
                    )
                required_reads = None
                native_reader_roots = policy.get("readers", {}).get("read_file_lines")
                if member_required_reads:
                    from wairu.sessions.swarm_evidence import bind_committed_required_reads, bind_required_reads

                    if _operator_submission and _operator_submission.review_commits:
                        required_reads = await bind_committed_required_reads(member_required_reads, git_reader, packets)
                    else:
                        # An empty native reader grant allows the workspace. Pin only workspace-relative bytes.
                        roots = [receipt.workspace] if nested_parent and native_reader_roots == [] else native_reader_roots
                        required_reads = await asyncio.to_thread(
                            bind_required_reads, receipt.workspace, member_required_reads,
                            roots, packets, checkout_mounts,
                        )
                if nested_limit and self.nested_read_policy == "required" and native_reader_roots is None:
                    raise ValueError("Required nested reads need the numbered workspace reader")
                worker_checkpoint = None
                if worker_store:
                    from wairu.subagents import subagent_system_prompt
                    from wairu.sessions.stored_response import stored_response_opening

                    config = getattr(self.dispatcher._llmcore, "config", {}) or {}
                    protocol = config.get("wairu", {}).get("protocol", {})

                    worker_checkpoint = {
                        "version": BUFFERED_WORKER_CHECKPOINT, "store": worker_store,
                        "system": role_manifest.get("default_system") or subagent_system_prompt(),
                        "readers": reader_catalog(scoped),
                        **({"transport": OPERATOR_WORKER_STREAM} if native_stream else {}),
                        **(stored_response_opening(protocol) if native_stream else {}),
                    }
                evidence_retries = 0
                evidence_retries_findings_only = False
                requested_evidence_retries = _operator_submission.evidence_retry_turns if _operator_submission else None
                if (required_reads and any(required_reads) and not (_parent_effect or checkout_mounts)
                        and "darwin" not in engine_names and (worker_checkpoint or guarded)):
                    if requested_evidence_retries is not None:
                        evidence_retries = requested_evidence_retries
                    elif self.plugin.required_evidence_retry_turns is not None:
                        evidence_retries = self.plugin.required_evidence_retry_turns
                    elif (worker_checkpoint and not (budget_id or guarded or native_stream)
                          and member_required_findings and any(member_required_findings)
                          and all(isinstance(route, MemberRoute) and not route.openrouter_quote for route in routes)):
                        evidence_retries = self.plugin.default_checked_evidence_retry_turns
                        evidence_retries_findings_only = bool(evidence_retries)
                elif requested_evidence_retries is not None:
                    raise ValueError("Evidence retry turns require a recorded read-only Lite swarm")
                schedule = self._can_schedule()
                compaction = None
                compaction_policy = self.worker_compaction
                worker_generation_budget = None
                if _operator_submission and not tower_launch:
                    requested_generation = _operator_submission.worker_generation_budget
                    direct_lite = (worker_checkpoint and not budget_id and not any(engine_names) and routes
                                   and all(isinstance(route, MemberRoute) and not route.openrouter_quote for route in routes))
                    if direct_lite:
                        config = getattr(self.dispatcher._llmcore, "config", {}) or {}
                        worker_generation_budget = worker_generation_budget_from_config(
                            config.get("wairu", {}).get("protocol", {}), requested_generation,
                        )
                    elif requested_generation:
                        if budget_id:
                            raise ValueError(
                                "Budgeted Swarm uses the output limit set by wairu budget create. "
                                "Omit --max-output-tokens and --reasoning-tokens from swarm run."
                            )
                        raise ValueError(
                            "--max-output-tokens and --reasoning-tokens require a recorded direct Lite roster."
                        )
                if worker_generation_budget is not None:
                    for route in set(routes):
                        self.dispatcher.recorded_output_options(
                            worker_generation_budget["max_output_tokens"], route.instance or route.provider,
                            route.model, None,
                            reasoning_tokens=worker_generation_budget["reasoning_tokens"],
                        )
                operator_worktree = bool(_operator_submission and checkout_mounts and (guarded or worker_checkpoint))
                from wairu.sessions.swarm_compaction import WORKTREE_LIVE_SETTINGS, default_worker_compaction_policy

                if engine_names and all(name == "darwin" for name in engine_names):
                    compaction_policy = None
                elif ((native_stream or operator_worktree)
                      and not self._worker_compaction_config.keys() - WORKTREE_LIVE_SETTINGS):
                    compaction_policy = default_worker_compaction_policy(
                        self.dispatcher._llmcore, worktree=operator_worktree,
                        routes=tuple(route for route, engine in zip(routes, engine_names) if engine != "darwin"),
                        source_settings=self._worker_compaction_config,
                    )
                elif (operator_worktree and compaction_policy and compaction_policy["auto"] == "literal"
                        and "continuation_threshold_tokens" not in self._worker_compaction_config):
                    from wairu.sessions.swarm_compaction import DEFAULT_CONTINUATION_TOKENS

                    compaction_policy = {**compaction_policy, "continuation_threshold_tokens": DEFAULT_CONTINUATION_TOKENS}
                if nested_parent:
                    compaction = _delegating_worker.compaction if _delegating_worker.nested_compaction else None
                elif _wake_request:
                    if wake_scope and (wake_scope["policy"] != policy or wake_scope["readers"] != reader_catalog(scoped)):
                        raise ValueError("Wake requires the original nested reader catalog")
                    compaction = await asyncio.to_thread(
                        wake_compaction, self.journal, receipt.workspace, receipt.parent, _wake_request,
                    )
                elif goal_round:
                    compaction = _goal_compaction
                elif compaction_policy and (_parent_effect or guarded or worker_checkpoint):
                    from wairu.sessions.swarm_compaction import admit_worker_compaction

                    if not (guarded or worker_checkpoint):
                        raise ValueError("Swarm compaction requires recorded native workers")
                    compaction = await asyncio.to_thread(
                        admit_worker_compaction, self.dispatcher._llmcore, receipt, compaction_policy,
                    )
                if guarded and (not routes or not all(pinned_route(route) for route in routes)):
                    raise ValueError("Guarded workers require a configured route or pool for every member")
                admitted_compaction = (compaction or {}).get("policy", {})
                pin_recovery_destination = admitted_compaction.get("direct_input_window_preflight") is True or (
                    guarded and admitted_compaction.get("reactive") is True
                )
                if pin_recovery_destination or nested_limit or "darwin" in engine_names or (guarded and checkout_mounts):
                    def pin_destination(index, route):
                        if not isinstance(route, MemberRoute) or route.destination_revision:
                            return route
                        if not (pin_recovery_destination or nested_limit or engine_names[index] == "darwin" or (
                            guarded and index >= len(sources) and index + 1 in checkout_mounts
                            and route.supports_guarded_tool_cutoff(self.dispatcher._llmcore)
                        )):
                            return route
                        preview = self.dispatcher._llmcore.preview_chat_destination(route.target)
                        if (preview.status != "resolved" or not preview.revision
                                or (preview.provider, preview.instance, preview.model) !=
                                (route.provider, route.instance, route.model)):
                            raise ValueError("The worker route cannot pin its native destination")
                        return replace(route, destination_revision=preview.revision)

                    routes = await asyncio.to_thread(
                        lambda: [pin_destination(index, route) for index, route in enumerate(routes)],
                    )
                engines = workflow_engines
                if engines is not None:
                    from wairu.sessions.swarm_darwin import require_darwin_descriptor

                    for binding in {contract_digest(binding): binding for binding in engines if binding}.values():
                        require_darwin_descriptor(self.dispatcher._llmcore, binding)
                elif "darwin" in engine_names:
                    from wairu.sessions.swarm_darwin import (
                        admit_darwin_binding,
                        darwin_writer_binding,
                        require_darwin_descriptor,
                    )
                    from wairu.sessions.swarm_darwin_archive import DEFAULT_FOLLOW_HISTORY_BYTES, darwin_follow_history
                    from wairu.sessions.swarm_darwin_live_sources import ARCHIVED_GREP_SOURCE_POLICY, LIVE_SOURCE_LIMITS

                    if not (guarded or worker_checkpoint):
                        raise ValueError("Darwin workers require recorded model phases")
                    client = self.dispatcher._llmcore
                    fresh_pooled_darwin = any(isinstance(route, CodingPool) and engine_names[index] == "darwin"
                                              for index, route in enumerate(routes) if index >= len(sources))
                    fresh_binding = None
                    if "darwin" in engine_names[len(sources):]:
                        if native_engines is not None:
                            fresh_binding = self.darwin_worker_policy
                            require_darwin_descriptor(client, fresh_binding)
                        else:
                            fresh_binding = admit_darwin_binding(
                                client, self._worker_darwin_config, self.runtime, guarded=guarded, pooled=fresh_pooled_darwin,
                            )
                    engines = [None] * len(items)
                    for ordinal, name in enumerate(engine_names, 1):
                        if name != "darwin":
                            continue
                        engine = fresh_binding
                        if ordinal <= len(sources):
                            source = sources[ordinal - 1]
                            writer = writers.get(ordinal)
                            prior_engine = writer.darwin_engine if writer else None
                            if prior_engine is None:
                                raise ValueError("A Darwin follow-up needs a saved Darwin worktree result")
                            require_darwin_descriptor(client, prior_engine)
                            history_limit = (self._worker_darwin_config.get("follow_history_bytes", DEFAULT_FOLLOW_HISTORY_BYTES)
                                             if _operator_submission else self.darwin_follow_history_bytes or DEFAULT_FOLLOW_HISTORY_BYTES)
                            engine = {
                                **prior_engine,
                                "follow_history": await darwin_follow_history(
                                    client, source["history"], history_limit,
                                    self.runtime, recall_source_reads=prior_engine.get("recall_source_reads") is True,
                                    checkout=checkout_mounts.get(ordinal),
                                    source_limits=prior_engine.get(LIVE_SOURCE_LIMITS),
                                    exact_grep=prior_engine.get(ARCHIVED_GREP_SOURCE_POLICY) is True,
                                ),
                            }
                        position = str(ordinal)
                        checked = (position in fresh_draft_checks or position in continued_draft_checks
                                   or (verifications.get(position) or {}).get("recheck"))
                        if checked:
                            if not getattr(self.dispatcher._llmcore, "supports_portable_session_imports", False):
                                raise ValueError("Checked Darwin writers require llmcore portable session imports")
                        engines[ordinal - 1] = darwin_writer_binding(
                            engine, pooled=isinstance(routes[ordinal - 1], CodingPool), checked=checked,
                            required_edit=ordinal in required_edits, iterations=policy["iterations"],
                        )
                pooled = any(isinstance(route, CodingPool) for route in routes)
                history = None
                if fork:
                    try:
                        history = await self.plugin.freeze_parent_history(self._history, receipt.id)
                        if _parent_dialogue is not None:
                            history["dialogue"] = _parent_dialogue
                        if routes:
                            history.update(
                                provider=routes[0].provider,
                                model=routes[0].model,
                                instance=routes[0].instance,
                            )
                    except Exception as exc:
                        return {"ok": False, "error": f"Cannot freeze parent history: {exc}"}
                duration = workflow_review["timeout_seconds"] if workflow_review else GENERATION_SECONDS
                if goal_round:
                    from wairu.sessions.goal_rounds import ROUND_SECONDS

                    duration = ROUND_SECONDS
                deadline = time.time() + duration
                if _goal_deadline is not None:
                    deadline = min(deadline, _goal_deadline)
                controls = self._can_stop_members()
                steering = not (workflow_review or goal_round or memory_requested) and (guarded or self._can_steer())
                ordinals = list(range(1, len(items) + 1))
                peers = peer_grant(ordinals) if self.allow_peers and len(ordinals) > 1 else None
                group = wake_scope.get("native_group") if wake_scope else self.peer_group
                nested_group = None
                if group and not wake_scope:
                    nested_group = _delegating_worker.nested_peer_group if nested_parent else self.nested_peer_group
                nested_wakes = None
                if nested_group:
                    nested_wakes = _delegating_worker.nested_peer_wakes if nested_parent else self.nested_peer_wakes
                tree_wakes = bool(nested_wakes or (wake_scope and group))
                guarded_peers = bool(guarded and (peers or group))
                wake_tools = None
                if group and (not nested_group or tree_wakes):
                    wake_tools = GUARDED_WAKE_TOOLS if guarded else BUFFERED_WAKE_TOOLS
                if group and not steering:
                    raise ValueError("Peer group requires native steering")
                if _wake_request and not steering:
                    raise ValueError("Worker wakes require native steering support")
                inboxes = self._worker_inboxes(
                    receipt, ordinals, policy, routes, sources, history, budget_id, peers, group,
                    wake=bool(_wake_request), native_wakes=bool(wake_tools), broadcast=bool(group), tree_wakes=tree_wakes,
                    inherited=inherited_route is not None,
                ) if steering else None
                route_records = [route.record() if route else None for route in routes]
                scoped_replay = bool(_operator_submission and not tower_launch and routes and all(map(pinned_route, routes)))
                nested = {}
                if nested_limit or nested_parent:
                    nested["nested_reader_catalog"] = reader_catalog(scoped)
                    read_policy = _delegating_worker.nested_read_policy if nested_parent else self.nested_read_policy
                    if read_policy is not None:
                        nested["nested_read_policy"] = read_policy
                    findings_policy = (_delegating_worker.nested_findings_policy if nested_parent
                                       else self.nested_findings_policy)
                    if findings_policy is not None:
                        nested["nested_findings_policy"] = findings_policy
                    if nested_limit:
                        nested["nested_reviewers"] = nested_limit
                        if nested_read_targets is not _OMITTED:
                            nested["nested_read_targets"] = nested_read_targets
                        if nested_worker_system:
                            nested["nested_worker_system"] = nested_worker_system
                            nested["nested_worker_guidance"] = NESTED_WORKER_GUIDANCE_VERSION
                    if nested_parent:
                        nested["nested_system"] = _delegated_system
                        if _delegating_worker.nested_depth is not None:
                            nested["nested_reviewers"] = _delegating_worker.nested_reviewers
                            nested["nested_depth"] = _delegating_worker.nested_depth
                    elif self.nested_depth is not None:
                        nested["nested_depth"] = self.nested_depth
                    compaction_version = _delegating_worker.nested_compaction if nested_parent else self.nested_compaction
                    if compaction_version is not None:
                        nested["nested_compaction"] = compaction_version
                    peer_version = _delegating_worker.nested_peers if nested_parent else self.nested_peers
                    if peer_version is not None:
                        nested["nested_peers"] = peer_version
                    if nested_group:
                        nested["nested_peer_group"] = nested_group
                    if nested_wakes:
                        nested["nested_peer_wakes"] = nested_wakes
                    nested["nested_binding"] = nested_binding({
                        **nested, **({"member_required_reads": required_reads} if required_reads else {}),
                        **({"member_required_findings": member_required_findings}
                           if member_required_findings is not None else {}),
                        "parent_effect": _parent_effect, "worker_compaction": compaction, "peer_group": group,
                        "peer_wake_tools": wake_tools,
                    })
                preset_admission = {
                    "worker_preset": self.worker_preset,
                    "member_profiles": [None] * len(sources) + worker_names,
                    "worker_preset_routes": [route.record() for route in self._preset_routes.values()],
                } if self.worker_preset else {}
                if any(packet and packet["output"] == WORKTREE_ROLE for packet in packets):
                    version = SWARM_WRITER_ROLES_VERSION
                elif any(packet and "reader_tools" in packet for packet in packets):
                    version = SWARM_SCOPED_ROLES_VERSION
                else:
                    version = SWARM_POOL_VERSION if pooled else 4 if role_manifest else 3 if sources else 2 if routes else 1
                submission = {
                    **({"parent_effect": _parent_effect} if _parent_effect else {}),
                    **({"operator_submission": _operator_submission.record()} if _operator_submission else {}),
                }
                launch_manifest = {
                    **role_manifest, **preset_admission,
                    **({"member_memory": member_memory_pins} if member_memory_pins else {}),
                    **({"member_engines": engines} if engines else {}),
                }
                if member_memory_pins and self.plugin.memory_absence_notice:
                    from wairu.sessions.swarm_memory import MEMORY_ABSENCE_NOTICE_VERSION

                    launch_manifest["memory_absence_notice"] = MEMORY_ABSENCE_NOTICE_VERSION
                await batch_scope.enter_async_context(self.journal.retain_wal(enabled=self._keep_journal_open))
                await receipt.record(
                    "open",
                    "batch.opened",
                    {
                        "version": SWARM_TOOL_SCHEMA_VERSION if worker_tool_schema else version,
                        **({"worker_tool_schema_profile": version, "worker_tool_schema": worker_tool_schema}
                           if worker_tool_schema else {}),
                        **launch_manifest,
                        **({"code_index_grant": index_reader.grant} if index_reader else {}),
                        **({"review_commits": commits, "review_source_receipts": REVIEW_SOURCE_RECEIPTS} if commits else {}),
                        **worktree_manifest,
                        **({"opening_sources": opening_sources} if opening_sources else {}),
                        **({"fresh_draft_checks": fresh_draft_checks} if fresh_draft_checks else {}),
                        **({"continued_draft_checks": continued_draft_checks} if continued_draft_checks else {}),
                        **nested,
                        **(
                            {"continuations": sources, "member_prompts": prompts} if sources else {}
                        ),
                        **(
                            {"member_routes": route_records}
                            if routes
                            else {}
                        ),
                        **({"pool_binding": contract_digest({"member_routes": route_records})} if pooled else {}),
                        **({"inherited_worker_route": inherited_route.receipt()} if inherited_route else {}),
                        "generation_deadline": deadline,
                        **({"member_timeout_seconds": member_timeout_seconds} if member_timeout_seconds is not None else {}),
                        **({"goal_deadline": _goal_deadline} if _goal_deadline is not None else {}),
                        **({"steering": 1} if steering else {}),
                        **({"peer_messages": peers} if peers else {}),
                        **({"peer_group": group} if group else {}),
                        **({"peer_broadcast": PEER_BROADCAST_VERSION} if group else {}),
                        **({"task_board": task_board} if task_board else {}),
                        **({"spec_board": spec_board} if spec_board is not None else {}),
                        **({"peer_wake_tools": wake_tools} if wake_tools else {}),
                        **({"wake_request": _wake_request} if _wake_request else {}),
                        **({"wake_ancestry": wake_scope} if wake_scope else {}),
                        **submission,
                        **({"model_comparison": True} if compare_models else {}),
                        **({"member_required_reads": required_reads} if required_reads else {}),
                        **({"foreground_required_reads": True} if foreground_reads else {}),
                        **({"required_evidence_retry_turns": evidence_retries} if evidence_retries else {}),
                        **({"required_evidence_retry_findings_only": True} if evidence_retries_findings_only else {}),
                        **({"member_required_findings": member_required_findings}
                           if member_required_findings is not None else {}),
                        **({"worker_replay_scope": OPERATOR_REPLAY_SCOPE} if scoped_replay else {}),
                        **({"worker_checkpoint": worker_checkpoint} if worker_checkpoint else {}),
                        **({"worker_generation_budget": worker_generation_budget}
                           if worker_generation_budget is not None else {}),
                        **({"required_edit_retry_turns": edit_retries} if edit_retries else {}),
                        **({"required_edit_read_limit_turns": read_limit_turns} if read_limit_turns else {}),
                        **({"required_edit_count_uncapped_turns": True} if count_uncapped_turns else {}),
                        **({"required_edit_focus_read_rounds": focus_read_rounds} if focus_read_rounds is not None else {}),
                        **({"required_edit_path_progress": path_progress_policy} if path_progress_policy else {}),
                        **({"worker_compaction": compaction, "worker_compaction_binding": contract_digest(compaction)}
                           if compaction else {}),
                        **({"member_control": 1} if controls else {}),
                        **({"route_schedule": 1} if schedule else {}),
                        **({"worker_transport": GUARDED_WORKER_TRANSPORT} if guarded else {}),
                        **({"guarded_inputs": GUARDED_WORKER_INPUTS} if guarded and steering else {}),
                        **({"guarded_peer_effects": GUARDED_PEER_EFFECTS} if guarded_peers else {}),
                        **({"guarded_wake_inputs": GUARDED_WAKE_INPUTS} if guarded and _wake_request else {}),
                        "session_id": receipt.parent,
                        "description": description,
                        "items": items,
                        "prompt_template": prompt_template,
                        "policy": policy,
                        **({"budget_id": budget_id} if budget_id else {}),
                        **({"wait_for_peer_reservations": True} if wait_for_peer_reservations else {}),
                        **({"fork": history} if history else {}),
                    },
                )
                batch_scope.enter_context(self.journal.batch_appends(self._journal_append_batch_size))
                batch_scope.enter_context(batch_card_settlements(self.journal, self._card_settlement_batch_size))
                await batch_scope.enter_async_context(
                    batch_provider_checkpoints(self.journal, self._provider_checkpoint_batch_size)
                )
                return await self._launch(
                    receipt,
                    description,
                    items,
                    prompts,
                    scoped,
                    ordinals,
                    history=history,
                    sources=sources,
                    packets=packets if role_manifest else None,
                    member_profiles=preset_admission.get("member_profiles"),
                    memory_manifest=launch_manifest if member_memory_pins else None,
                    default_system=(worker_checkpoint["system"] if worker_checkpoint else
                                    _delegated_system or role_manifest.get("default_system") or nested_worker_system),
                    routes=routes,
                    deadline=deadline,
                    member_timeout_seconds=member_timeout_seconds,
                    controls=controls,
                    inboxes=inboxes,
                    schedule=schedule,
                    budget_id=budget_id,
                    wait_for_peer_reservations=wait_for_peer_reservations,
                    stream_origins=dict.fromkeys(ordinals, receipt.generation) if guarded or worker_checkpoint else None,
                    buffered_checkpoint=bool(worker_checkpoint),
                    native_stream=native_stream,
                    scoped_replay=scoped_replay,
                    worker_compaction=compaction,
                    member_engines=engines,
                    worker_generation_budget=worker_generation_budget,
                    worker_tool_schema=worker_tool_schema,
                    member_required_reads=required_reads,
                    foreground_required_reads=foreground_reads,
                    member_required_findings=member_required_findings,
                    required_evidence_retry_turns=evidence_retries,
                    evidence_retries_findings_only=evidence_retries_findings_only,
                    nested_reviewers=nested.get("nested_reviewers"),
                    nested_read_policy=nested.get("nested_read_policy"),
                    nested_findings_policy=nested.get("nested_findings_policy"),
                    nested_depth=nested.get("nested_depth"),
                    nested_parent=nested_parent,
                    nested_compaction=nested.get("nested_compaction"),
                    nested_peers=nested.get("nested_peers"),
                    nested_peer_group=nested_group,
                    nested_peer_wakes=nested_wakes,
                    guarded_steering=guarded and steering,
                    guarded_peers=guarded_peers,
                    task_board=task_board,
                    workflow_review=workflow_review,
                    guarded_wake=bool(guarded and _wake_request),
                    parent_effect=_parent_effect,
                    retain_completions=keeps_member_completions(submission),
                    checkouts=checkout_mounts,
                    worktree_scope=worktree_scope,
                    worktree_system=worktree_manifest.get("worktree_system"),
                    verifications=verifications,
                    fresh_draft_checks=fresh_draft_checks,
                    continued_draft_checks=continued_draft_checks,
                    required_edits=required_edits,
                    required_paths=required_paths,
                    retained_path_edits=admitted_retained_path_edits({**worktree_manifest, **submission}),
                    required_edit_retry_turns=edit_retries,
                    required_edit_read_limit_turns=read_limit_turns,
                    required_edit_count_uncapped_turns=count_uncapped_turns,
                    required_edit_focus_read_rounds=focus_read_rounds,
                    required_edit_path_progress=path_progress_policy,
                    tower_plan=_operator_submission.tower_plan if tower_launch else None,
                    tower_completed=_tower_completed if tower_launch else None,
                )
        except (GoalConversationBusy, GoalRevisionChanged):
            raise
        except WorkerCheckoutChanged as exc:
            return {"ok": False, "error": str(exc), "error_code": "stale_target"}
        except (OSError, ValueError, sqlite3.Error) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self._running = False

    async def reconcile_recorded_parent(self, effect, *, generation=None, reviewed_at=None):
        """Seal settled or owner-stopped members without opening a worker generation."""
        receipt = SwarmReceipts(
            self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, effect["batch"],
            on_receipt=self._on_batch_receipt,
        )
        return await receipt.reconcile_parent(
            effect, generation=generation, reviewed_at=reviewed_at,
            open_sessions=partial(nullcontext, self.dispatcher._llmcore),
        )

    async def resume(
        self,
        batch: str,
        *,
        retry_unknown: bool = False,
        retry_unknown_members: list[int] | None = None,
        retry_read_timeout: int | None = None,
        members: list[int] | None = None,
        generation: int | None = None,
        reviewed_at: int | None = None,
        retry_request: dict | None = None,
        restart: bool = False,
        restart_members: list[int] | None = None,
        checkout_sha256: str | None = None,
        workflow_effect: dict | None = None,
        workflow_resend: dict | None = None,
        nested_effect: dict | None = None,
        recover_effect: dict | None = None,
        owner_recovery_effect: dict | None = None,
        goal_effect: dict | None = None,
        goal_at: int | None = None,
        defer_changed_worktrees: bool = False,
        _tower_completed=None,
    ) -> dict[str, Any]:
        """Operator-only recovery. Finished members retain their original receipts."""
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        self._running = True
        try:
            receipt = SwarmReceipts(
                self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, batch,
                goal_at=goal_at, on_receipt=self._on_batch_receipt,
            )
            first = await asyncio.to_thread(
                self.journal.events, receipt.workspace, "swarm", receipt.id, limit=1
            )
            manifest = first[0]["body"]
            if manifest["session_id"] != receipt.parent:
                raise ValueError("Attach to the original parent session before resuming the batch")
            retry_members = unknown_retry_selection(members, retry_unknown, retry_unknown_members)
            operator = manifest.get("operator_submission")
            parent = manifest.get("parent_effect") or {}
            standalone = operator and not operator.get("tower") and not parent
            recorded_owner = (owner_recovery_effect == parent and parent.get("turn")
                              and not {"goal", "workflow", "root_batch"} & parent.keys())
            if retry_members and (not (standalone or recorded_owner) or generation is None or retry_request
                                  or retry_read_timeout is not None or defer_changed_worktrees):
                raise ValueError("Per-member resend authority requires an explicit operator recovery selection")
            if "darwin_invocation" in parent and owner_recovery_effect != parent and recover_effect != parent:
                raise ValueError("Recover this Swarm through its recorded Darwin conversation.")
            if owner_recovery_effect is not None and (
                owner_recovery_effect != manifest.get("parent_effect") or retry_request or recover_effect
            ):
                raise ValueError("The owner recovery belongs to a different coding effect")
            async with AsyncExitStack() as batch_scope:
                batch_scope.enter_context(receipt.claim())
                roster = await asyncio.to_thread(
                    read_swarm, self.journal, receipt.workspace, receipt.id,
                    inspect_interrupted=not retry_unknown,
                )
                attached = None
                if recover_effect is not None:
                    if roster["state"] != "open":
                        return {"ok": False}
                    attached = await asyncio.to_thread(self._open_parent_retry, receipt, manifest, recover_effect)
                    if attached is None:
                        return {"ok": False}
                    generation = attached["generation"]
                    retry_unknown = attached["retry_unknown"]
                    retry_members = set(attached.get("retry_unknown_members", ()))
                if workflow_resend is not None:
                    if (attached is not None or not workflow_effect or retry_request or retry_unknown
                            or workflow_resend != roster.get("review_resend")
                            or members != [workflow_resend["ordinal"]]):
                        raise ValueError("The workflow reviewer resend changed before recovery")
                    attached = await asyncio.to_thread(
                        self._open_parent_retry, receipt, manifest, workflow_effect, workflow_member=members[0],
                    )
                    if attached is None or attached["generation"] != roster["generation"]:
                        raise ValueError("The workflow reviewer resend has no matching authorization")
                    if generation is None:
                        generation = attached["generation"]
                    retry_unknown = True
                if generation is not None and (
                    type(generation) is not int or generation != roster["generation"]
                ):
                    raise ValueError(
                        f"Stale generation {generation}. This swarm is on generation {roster['generation']}"
                    )
                if "dispatch_paused_at" in roster:
                    raise ValueError(
                        f"Dispatch is paused. Use /swarm continue {batch} --generation {roster['generation']} before recovery."
                    )
                reviewed_at = retry_request["reviewed_at"] if retry_request is not None else reviewed_at
                if reviewed_at is not None and reviewed_at != roster["through_seq"]:
                    raise ValueError("The reviewed roster has changed")
                if manifest.get("member_memory"):
                    from wairu.sessions.swarm_memory import require_separate_worker_storage

                    require_separate_worker_storage(self.journal, receipt.workspace, self.dispatcher._llmcore)
                scoped, policy = await asyncio.to_thread(
                    self.review_scope, workspace_only=receipt.workspace if manifest.get("member_memory") else None,
                )
                if index_grant := reviewed_index(manifest):
                    if self.dispatcher.tool_allowlist is not None and "search_code" not in self.dispatcher.tool_allowlist:
                        raise ValueError("The active persona does not grant code search")
                    index_reader = await batch_scope.enter_async_context(bind_review_index(
                        self.journal, receipt.workspace, scoped, collection=index_grant["collection"], saved=index_grant,
                    ))
                    scoped = [*scoped, (index_reader.definition(), None)]
                if commits := reviewed_commits(manifest):
                    git_reader = bind_review_files(receipt.workspace, scoped, commits)
                    if not git_reader:
                        raise ValueError("The admitted Git review requires its numbered file reader")
                    scoped = [*scoped, (git_reader.definition(), None)]
                checkpoint = manifest.get("worker_checkpoint")
                if checkpoint:
                    scoped = freeze_readers(scoped)
                    if (checkpoint["store"] != self.plugin.buffered_worker_store()
                        or checkpoint["readers"] != reader_catalog(scoped)):
                        raise ValueError("The buffered worker session store or reader catalog changed")
                fresh_members = fresh_worker_selection(members, restart, restart_members)
                validate_restart_checkout(checkout_sha256, generation, reviewed_at, members, fresh_members,
                                          retry_unknown or retry_members)
                guarded = manifest.get("worker_transport") == GUARDED_WORKER_TRANSPORT
                if (restart or fresh_members) and (not (checkpoint or guarded) or generation is None
                                                    or not members or retry_request or attached):
                    raise ValueError("A fresh worker restart requires recorded workers, a generation and individual members")
                if "reader_catalog" in manifest:
                    scoped = freeze_readers(scoped)
                    if manifest["reader_catalog"] != reader_catalog(scoped):
                        raise ValueError("Worker reader schemas differ from the admitted catalog")
                if "nested_binding" in manifest:
                    scoped = freeze_readers(scoped)
                    if manifest["nested_reader_catalog"] != reader_catalog(scoped):
                        raise ValueError("Nested review reader schemas differ from the admitted catalog")
                if wake_scope := manifest.get("wake_ancestry"):
                    scoped = freeze_readers(scoped)
                    if wake_scope["readers"] != reader_catalog(scoped) or wake_scope["policy"] != policy:
                        raise ValueError("Wake recovery requires the original nested reader catalog")
                inherited = bool(manifest.get("inherited_worker_route"))
                if not _same_review_policy(manifest, policy):
                    raise ValueError(
                        "The original reader, route or budget policy differs from this session"
                    )
                schedule = manifest.get("route_schedule")
                if schedule is not None and (schedule != 1 or not self._can_schedule()):
                    raise ValueError(
                        "This batch requires supported llmcore request scheduling to resume"
                    )
                budget_id = manifest.get("budget_id")
                guarded_steering = manifest.get("guarded_inputs") == GUARDED_WORKER_INPUTS
                guarded_peers = manifest.get("guarded_peer_effects") == GUARDED_PEER_EFFECTS
                guarded_wake = manifest.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS
                parent_effect = manifest.get("parent_effect")
                nested_parent = parent_effect if "root_batch" in (parent_effect or {}) else None
                if nested_parent and (nested_effect != nested_parent or retry_request or fresh_members):
                    raise ValueError("Recover this review through its original delegating worker")
                workflow_review = (parent_effect or {}).get("review")
                if workflow_review and (
                    workflow_effect != parent_effect or retry_request or fresh_members
                    or (retry_unknown and (not members or len(members) != 1 or retry_read_timeout is not None))
                ):
                    raise ValueError("Resume this review through its original workflow")
                if workflow_review and retry_unknown and not attached and not any(
                    row["ordinal"] == members[0]
                    and (row.get("result") or {}).get("recovery_state") == "provider_outcome_unknown"
                    for row in roster["members"]
                ):
                    raise ValueError("The selected reviewer no longer has an unconfirmed provider request")
                goal_round = (parent_effect or {}).get("goal")
                if goal_round and (goal_effect != parent_effect or retry_unknown or retry_request or fresh_members or recover_effect):
                    raise ValueError("Resume this writer through its original goal runner")
                if parent_effect:
                    _, previous = await asyncio.to_thread(
                        recorded_swarm_result, self.journal, receipt.workspace, receipt.parent, parent_effect,
                    )
                    parent_effect = parent_effect if previous is None else None
                if guarded and not self._can_guard_workers():
                    raise ValueError("This batch requires supported llmcore guarded worker streaming to resume")
                if self.budget_id is not None and self.budget_id != budget_id:
                    raise ValueError("This batch was admitted under a different budget")
                if budget_id is not None:
                    ledger = BudgetLedger(self.journal, receipt.workspace)
                    await asyncio.to_thread(ledger.status, budget_id)
                if manifest.get("fork") and not self.allow_fork:
                    raise ValueError("Enable /swarm on --fork to reuse this batch's parent history")
                steering = manifest.get("steering")
                if steering is not None and (steering != 1 or not (guarded_steering or self._can_steer())):
                    raise ValueError("This batch requires compatible worker steering support")
                if attached:
                    selected = [
                        row for row in roster["members"]
                        if row["ordinal"] in attached["ordinals"] and row["state"] in {"queued", "started"}
                    ]
                    if not selected:
                        return {"ok": False}
                    if not (guarded or checkpoint) and any(row["state"] == "started" for row in selected):
                        raise ValueError("Inspect the interrupted worker before authorizing another retry")
                else:
                    selected = select_retry_members(roster, members, retry_unknown,
                                                    fresh_members=fresh_members, retry_unknown_members=retry_members)
                prior_stops = any(
                    "stop_requested_at" in m or m["state"] == "cancelled"
                    for m in roster["members"]
                )
                ordinals = [m["ordinal"] for m in selected]
                bindings = member_worktrees(manifest)
                deferred_worktrees: list[int] = []
                checkouts, worktree_scope = {}, None
                writer_restart = None
                carried_inputs = {}
                selected_bindings = [(n, bindings[n - 1]) for n in ordinals if bindings and bindings[n - 1]]
                restarting_writer = any(ordinal in fresh_members for ordinal, _ in selected_bindings)
                if fresh_members and not checkpoint and not restarting_writer:
                    raise ValueError("Use the reviewed recovery command to restart a guarded writer")
                if checkout_sha256 is not None and not restarting_writer:
                    raise ValueError("A reviewed checkout requires a managed writer restart.")
                if selected_bindings:
                    if restarting_writer and (
                        not standalone or manifest.get("continuations") or reviewed_at is None or len(selected) != 1
                        or retry_unknown or retry_members or not can_restart_changed_writer(roster, selected[0])
                    ):
                        raise ValueError("Select one managed writer with an eligible source stop or a pending restart. "
                                         "Use the reviewed command from swarm recovery without resend authorization.")
                    worktree_scope = await asyncio.to_thread(self.plugin.worktree_scope, admitted=manifest["worktree_catalog"])
                    if worktree_scope[1] != manifest["worktree_catalog"]:
                        raise ValueError("The admitted worktree tool catalog changed")
                    manager = await asyncio.to_thread(Worktrees, self.journal, Path(receipt.workspace))

                    def restart_inputs(ordinal, origin):
                        with self.journal.transaction() as db:
                            db.execute("BEGIN")
                            return restart_operator_inputs_in(db, receipt.id, ordinal, origin)

                    for ordinal, binding in selected_bindings:
                        if binding["assignment"] not in self.worktree_grants:
                            raise ValueError("Reattach the original worktree grant before resuming")
                        member = roster["members"][ordinal - 1]
                        origin = member.get("stream_origin", 1)
                        restart_checkpoint = member.get("restart_checkpoint")
                        replacing_restart = restarting_writer and can_refresh_writer_restart(member)
                        if restarting_writer:
                            previous_checkpoint = restart_checkpoint
                            restart_checkpoint = await asyncio.to_thread(manager.worker_checkpoint, binding)
                            if checkout_sha256 is not None and restart_checkpoint["content_sha256"] != checkout_sha256:
                                raise WorkerCheckoutChanged("The checkout changed since review. Run swarm recovery again.")
                            writer_restart = {
                                "member": ordinal, "previous_origin": origin, "checkpoint": restart_checkpoint,
                            }
                            if replacing_restart:
                                if restart_checkpoint == previous_checkpoint:
                                    raise ValueError("The checkout matches its pending restart. Resume that origin.")
                                writer_restart["supersedes_checkpoint"] = previous_checkpoint
                            elif member["state"] == "started" and (stop := member.get("unsent_source_stop")):
                                writer_restart["unsent_source_stop"] = stop
                            origin = roster["generation"] + 1
                        if restarting_writer or "restart_operator_inputs" in member:
                            inputs = await asyncio.to_thread(restart_inputs, ordinal, origin)
                            pins = restart_operator_input_pins(inputs)
                            if (replacing_restart or not restarting_writer) and pins != member.get("restart_operator_inputs", []):
                                raise JournalConflict("The restarted writer's operator instructions changed")
                            if writer_restart is not None:
                                if pins:
                                    writer_restart["operator_inputs"] = pins
                            if inputs:
                                carried_inputs[ordinal] = inputs
                        checkout = WorkerCheckout(
                            manager, binding, baseline=manifest.get("goal_worktree_baseline"),
                            edit_baseline=manifest.get("required_edit_baselines", {}).get(str(ordinal)),
                            restart_checkpoint=restart_checkpoint,
                        )
                        try:
                            await asyncio.to_thread(
                                checkout.check_before_dispatch, receipt.workspace, receipt.parent, receipt.id, ordinal, origin,
                            )
                        except WorkerCheckoutChanged:
                            if not defer_changed_worktrees or attached:
                                raise
                            deferred_worktrees.append(ordinal)
                        else:
                            checkouts[ordinal] = checkout
                    if deferred_worktrees:
                        deferred = set(deferred_worktrees)
                        selected = [member for member in selected if member["ordinal"] not in deferred]
                        if not selected:
                            raise WorkerCheckoutChanged("The selected workers' checkouts changed after admission")
                        ordinals = [member["ordinal"] for member in selected]
                if not (attached or retry_unknown):
                    await require_saved_worker_replies(
                        self.dispatcher._llmcore, receipt, [
                            m for m in selected if m["ordinal"] not in retry_members
                            and not (writer_restart and m["ordinal"] == writer_restart["member"])
                        ],
                        guarded_budget=budget_id if guarded and parent_effect is None and owner_recovery_effect is None else None,
                    )
                pending = [
                    m
                    for m in roster["members"]
                    if m["ordinal"] not in ordinals
                    and retry_candidate(m)
                ]
                has_unknown = any(
                    needs_replay_authority(m)
                    for m in pending
                )
                archived = manifest_roles(manifest)
                packets = [archived[n - 1] for n in ordinals] if archived else None
                for member, packet in zip(ordinals, packets or []):
                    if packet:
                        checkout = checkouts.get(member)
                        admit_member_role(
                            packet, scoped, member, checkout=checkout.binding if checkout else None,
                            writer_tools=worktree_scope[0] if worktree_scope else (),
                        )
                routes = []
                sources = continuation_records(manifest)
                selected_sources = [sources[n - 1] if n <= len(sources) else None for n in ordinals]
                if swarm_manifest_version(manifest) >= 2:
                    for member, source in zip(selected, selected_sources, strict=True):
                        requested = member.get("requested_route")
                        authority = source["authority"] if source else _fresh_route_authority(
                            requested, manifest.get("fork"), inherited,
                        )
                        route = (
                            await asyncio.to_thread(
                                self._check_source_route,
                                read_member_route(requested),
                                authority,
                                budget_id,
                                guarded_stream=guarded,
                                output_cap=workflow_review["output_limit"] if workflow_review else None,
                            )
                            if requested
                            else None
                        )
                        routes.append(route)
                        if source:
                            await self.plugin.verify_review_prefix(source["history"])
                if destinations := (manifest.get("operator_submission") or {}).get("destinations"):
                    await asyncio.to_thread(self._require_background_destinations, routes, destinations)
                native_stream = bool(checkpoint and checkpoint.get("transport") == OPERATOR_WORKER_STREAM)
                if native_stream:
                    await asyncio.to_thread(self._require_streaming_workers, routes)
                timeout_pin = None
                if retry_read_timeout is not None:
                    from wairu.sessions.swarm_retry import bind_worker_retry_timeout
                    from wairu.sessions.tool_dispatch import supports_retry_read_timeout

                    if (len(selected) != 1 or not retry_unknown or attached or fresh_members or retry_request
                            or generation is None or not isinstance(route := routes[0] if routes else None, MemberRoute)
                            or not supports_retry_read_timeout(self.dispatcher._llmcore, route.instance)):
                        raise ValueError("The selected worker cannot retry with a different HTTP read timeout")
                    timeout_pin = await asyncio.to_thread(
                        bind_worker_retry_timeout, self.journal, receipt.workspace, receipt.id, selected[0],
                        retry_read_timeout,
                    )
                await verify_worker_efforts(self.dispatcher._llmcore, routes)
                from wairu.sessions.swarm_assignments import recorded_worker_prompt

                items = [m["item"] for m in selected]
                prompts = []
                for item, ordinal in zip(items, ordinals, strict=True):
                    prompt = recorded_worker_prompt(manifest, item, ordinal)
                    if instructions := carried_inputs.get(ordinal):
                        prompt += (
                            "\n\nPreviously confirmed operator instructions for this assignment, in original order. "
                            "Apply them to the task. New operator instructions take precedence.\n"
                            + json.dumps(instructions, ensure_ascii=False)
                        )
                    prompts.append(prompt)
                receipt.tail = roster["through_seq"]
                receipt.generation = generation if attached else roster["generation"] + 1
                duration = workflow_review["timeout_seconds"] if workflow_review else GENERATION_SECONDS
                if goal_round:
                    from wairu.sessions.goal_rounds import ROUND_SECONDS

                    duration = ROUND_SECONDS
                deadline = attached["generation_deadline"] if attached else time.time() + duration
                if goal_round and "goal_deadline" in manifest:
                    deadline = min(deadline, manifest["goal_deadline"])
                if deadline <= time.time():
                    raise ValueError("The admitted swarm generation deadline elapsed")
                controls = self._can_stop_members()
                version = roster.get("member_control")
                if version is not None and (version != 1 or not controls):
                    raise ValueError("This batch requires selected-member stop support to resume")
                peers = manifest.get("peer_messages")
                if peers is not None:
                    if peers != peer_grant(range(1, len(manifest["items"]) + 1)) or not steering:
                        raise ValueError("Unsupported peer messaging grant")
                    if not self.allow_peers:
                        raise ValueError("Resume this peer-enabled batch with /swarm on --peer-messages")
                group = manifest.get("peer_group")
                if group and (not steering or self.peer_group != group):
                    raise ValueError("Resume this batch with its original /swarm on --peer-group ID")
                task_board = manifest.get("task_board")
                if task_board and (not guarded or self.task_board != task_board):
                    raise ValueError("Resume this batch with its original task board enrollment")
                inboxes = None
                wake = manifest.get("wake_request")
                wake_tools = manifest.get("peer_wake_tools")
                broadcast = manifest.get("peer_broadcast")
                tree_wakes = bool(manifest.get("nested_peer_wakes") or (wake_scope and wake_scope.get("native_group")))
                if steering:
                    inboxes = self._worker_inboxes(
                        receipt, ordinals, policy, routes, selected_sources, manifest.get("fork"), budget_id, peers, group,
                        wake=bool(wake), native_wakes=bool(wake_tools), broadcast=bool(broadcast), tree_wakes=tree_wakes,
                        inherited=inherited,
                    )
                    if not (guarded or checkpoint or attached):
                        for inbox in inboxes:
                            await self.plugin.prepare_steering_retry(inbox)
                owner_recovery = None
                selection = {"ordinals": ordinals}
                if deferred_worktrees:
                    selection["deferred_worktrees"] = sorted(deferred_worktrees)
                if not attached:
                    checkpoint_resume = {}
                    if writer_restart:
                        checkpoint_resume = {"worker_checkpoint": WORKTREE_CHECKPOINT_RESTART, "restart": True,
                                             "worktree_restart": writer_restart}
                    elif checkpoint:
                        if fresh_members and len(fresh_members) < len(ordinals):
                            checkpoint_resume = {"worker_checkpoint": MIXED_CHECKPOINT_RESUME,
                                                 "restart_members": sorted(fresh_members)}
                            if owner_recovery_effect is not None:
                                owner_recovery = {"version": 1, "effect_sha256": contract_digest(owner_recovery_effect)}
                        else:
                            checkpoint_resume = {"worker_checkpoint": checkpoint["version"], "restart": bool(fresh_members)}
                    if retry_members and recorded_owner:
                        owner_recovery = {"version": SCOPED_OWNER_RECOVERY, "effect_sha256": contract_digest(owner_recovery_effect)}
                    await receipt.record(
                        "resume",
                        "batch.resumed",
                        {
                            **selection,
                            "retry_unknown": retry_unknown,
                            **({"retry_unknown_members": sorted(retry_members)} if retry_members else {}),
                            **({"retry_read_timeout": timeout_pin} if timeout_pin else {}),
                            "generation_deadline": deadline,
                            **({"member_timeout_seconds": manifest["member_timeout_seconds"]}
                               if "member_timeout_seconds" in manifest else {}),
                            **({"steering": 1} if steering else {}),
                            **({"peer_messages": peers} if peers else {}),
                            **({"peer_group": group} if group else {}),
                            **({"peer_broadcast": broadcast} if broadcast else {}),
                            **({"task_board": task_board} if task_board else {}),
                            **({"peer_wake_tools": wake_tools} if wake_tools else {}),
                            **({"wake_request": wake, "wake_protocol": 1} if wake else {}),
                            **({"wake_ancestry": wake_scope} if wake_scope else {}),
                            **({"member_control": 1} if controls else {}),
                            **({"worker_transport": GUARDED_WORKER_TRANSPORT} if guarded else {}),
                            **checkpoint_resume,
                            **({"owner_recovery": owner_recovery} if owner_recovery else {}),
                            **({"code_index_grant": index_grant} if index_grant else {}),
                            **({"worker_compaction_binding": manifest["worker_compaction_binding"]}
                               if "worker_compaction_binding" in manifest else {}),
                            **({"nested_binding": manifest["nested_binding"]} if "nested_binding" in manifest else {}),
                            **({"guarded_inputs": GUARDED_WORKER_INPUTS} if guarded_steering else {}),
                            **({"guarded_peer_effects": GUARDED_PEER_EFFECTS} if guarded_peers else {}),
                            **({"guarded_wake_inputs": GUARDED_WAKE_INPUTS} if guarded_wake else {}),
                            **({"pool_binding": manifest["pool_binding"]} if "pool_binding" in manifest else {}),
                            **({"worktree_binding": manifest["worktree_binding"]} if bindings else {}),
                            **({"retry_request": retry_request["id"]} if retry_request else {}),
                        },
                        **({"retry_request": retry_request} if retry_request else {}),
                    )
                await batch_scope.enter_async_context(self.journal.retain_wal(enabled=self._keep_journal_open))
                batch_scope.enter_context(self.journal.batch_appends(self._journal_append_batch_size))
                batch_scope.enter_context(batch_card_settlements(self.journal, self._card_settlement_batch_size))
                await batch_scope.enter_async_context(
                    batch_provider_checkpoints(self.journal, self._provider_checkpoint_batch_size)
                )
                result = await self._launch(
                    receipt,
                    manifest["description"],
                    items,
                    prompts,
                    scoped,
                    ordinals,
                    prior_continuations=[
                        m["ordinal"]
                        for m in roster["members"]
                        if m.get("continued_as") and m["state"] == "failed"
                    ],
                    has_unknown=has_unknown,
                    remaining_members=[m["ordinal"] for m in pending],
                    prior_stops=prior_stops,
                    deadline=deadline,
                    member_timeout_seconds=manifest.get("member_timeout_seconds"),
                    controls=controls,
                    inboxes=inboxes,
                    history=manifest.get("fork"),
                    sources=selected_sources if sources else None,
                    packets=packets,
                    member_profiles=[member.get("worker_profile") for member in selected] if "worker_preset" in manifest else None,
                    memory_manifest=manifest if manifest.get("member_memory") else None,
                    default_system=(checkpoint["system"] if checkpoint else
                                    manifest.get("nested_system") or manifest.get("default_system")
                                    or manifest.get("nested_worker_system")),
                    routes=routes,
                    schedule=schedule == 1,
                    budget_id=budget_id,
                    wait_for_peer_reservations=manifest.get("wait_for_peer_reservations", False),
                    stream_origins={
                        m["ordinal"]: receipt.generation if m["ordinal"] in fresh_members else m.get("stream_origin", receipt.generation)
                        for m in selected
                    } if guarded or checkpoint else None,
                    buffered_checkpoint=bool(checkpoint),
                    native_stream=native_stream,
                    scoped_replay=manifest.get("worker_replay_scope") == OPERATOR_REPLAY_SCOPE,
                    worker_compaction=manifest.get("worker_compaction"),
                    member_engines=manifest.get("member_engines"),
                    worker_generation_budget=manifest.get("worker_generation_budget"),
                    worker_tool_schema=manifest.get("worker_tool_schema"),
                    member_required_reads=manifest.get("member_required_reads"),
                    foreground_required_reads=manifest.get("foreground_required_reads", False),
                    member_required_findings=manifest.get("member_required_findings"),
                    required_evidence_retry_turns=manifest.get("required_evidence_retry_turns", 0),
                    evidence_retries_findings_only=manifest.get("required_evidence_retry_findings_only", False),
                    nested_reviewers=manifest.get("nested_reviewers"),
                    nested_read_policy=manifest.get("nested_read_policy"),
                    nested_findings_policy=manifest.get("nested_findings_policy"),
                    nested_depth=manifest.get("nested_depth"),
                    nested_parent=nested_parent,
                    nested_compaction=manifest.get("nested_compaction"),
                    nested_peers=manifest.get("nested_peers"),
                    nested_peer_group=manifest.get("nested_peer_group"),
                    nested_peer_wakes=manifest.get("nested_peer_wakes"),
                    checkouts=checkouts,
                    worktree_scope=worktree_scope,
                    worktree_system=manifest.get("worktree_system"),
                    verifications=bound_verifications(manifest.get("operator_submission", {})),
                    fresh_draft_checks=manifest.get("fresh_draft_checks"),
                    continued_draft_checks=manifest.get("continued_draft_checks"),
                    required_edits=required_edit_members(manifest),
                    required_paths=admitted_required_paths(manifest),
                    retained_path_edits=admitted_retained_path_edits(manifest),
                    required_edit_retry_turns=manifest.get("required_edit_retry_turns", 0),
                    required_edit_read_limit_turns=manifest.get("required_edit_read_limit_turns", 0),
                    required_edit_count_uncapped_turns=manifest.get("required_edit_count_uncapped_turns", False),
                    required_edit_focus_read_rounds=manifest.get("required_edit_focus_read_rounds"),
                    required_edit_path_progress=manifest.get("required_edit_path_progress", False),
                    retry_unknown=retry_unknown,
                    retry_unknown_members=retry_members,
                    attached_retry=bool(attached or owner_recovery or (retry_request and parent_effect)),
                    recover_existing=attached is not None,
                    guarded_steering=guarded_steering,
                    guarded_peers=guarded_peers,
                    task_board=task_board,
                    guarded_wake=guarded_wake,
                    parent_effect=parent_effect,
                    retain_completions=(keeps_member_completions(manifest)
                                        and (parent_effect is not None or not manifest.get("parent_effect"))),
                    workflow_review=workflow_review,
                    tower_plan=manifest.get("operator_submission", {}).get("tower"),
                    tower_completed=_tower_completed,
                )
                if deferred_worktrees:
                    result["deferred_worktrees"] = deferred_worktree_members(manifest, selection, bindings=bindings)
                return result
        except CoordinatorBusy as exc:
            if workflow_effect is not None:
                raise
            return {"ok": False, "error": str(exc), **({"retry_pending": True} if retry_request else {})}
        except WorkerRouteChanged as exc:
            if workflow_effect is not None:
                raise
            return {"ok": False, "error": str(exc)}
        except (GoalConversationBusy, GoalRevisionChanged):
            raise
        except (ValueError, OSError, sqlite3.IntegrityError) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self._running = False

    @staticmethod
    def _open_parent_retry(receipt, manifest, effect, *, workflow_member=None):
        with receipt.journal.transaction() as db:
            db.execute("BEGIN")
            admission = parent_retry_admission(
                db, receipt.workspace, receipt.parent, receipt.id, workflow_member=workflow_member,
            )
            if admission is None:
                return None
            if manifest.get("parent_effect") != effect:
                raise ValueError("The admitted retry belongs to a different parent effect")
            require_parent_effect(db, receipt, effect, opened=manifest)
            return admission[0]

    async def queued_retry(self):
        return await asyncio.to_thread(
            next_retry, self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id,
        )

    async def queued_wake(self):
        rows = await asyncio.to_thread(
            list_wakes, self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id,
            pending=True,
            transport=GUARDED_WORKER_TRANSPORT if self.guarded_streams else None,
            budget=self.budget_id,
        )
        return rows[0] if rows else None

    def start_peer_wakes(self) -> None:
        if not self.enabled or not self.peer_group:
            return
        if self._wake_parent:
            self._wake_parent.start_peer_wakes()
            return
        self._peer_wake_requested = True
        if self._peer_wake_task is None or self._peer_wake_task.done():
            self._peer_wake_task = asyncio.create_task(self._drain_peer_wakes(
                str(Path.cwd().resolve()), self.dispatcher.session_id, self.peer_group,
            ))
            self._peer_wake_task.add_done_callback(self._peer_wake_finished)

    def _peer_wake_finished(self, task):
        if not task.cancelled() and task.exception():
            logging.getLogger(__name__).error("Native wake queue failed", exc_info=task.exception())
        if self._peer_wake_requested:
            self.start_peer_wakes()

    async def _drain_peer_wakes(self, workspace, parent, group):
        try:
            while (self.enabled and self.peer_group == group and self.dispatcher.session_id == parent
                   and str(Path.cwd().resolve()) == workspace):
                self._peer_wake_requested = False
                transport = GUARDED_WORKER_TRANSPORT if self._can_guard_workers() and self._can_stop_members() else None
                request = await asyncio.to_thread(
                    next_peer_wake, self.journal, workspace, parent, group, guarded_transport=transport,
                )
                if request is None:
                    if self._peer_wake_requested:
                        continue
                    return
                if (not self.enabled or self.peer_group != group or self.dispatcher.session_id != parent
                        or str(Path.cwd().resolve()) != workspace):
                    return
                coordinator = LocalSwarm(
                    self.dispatcher, self.plugin, journal=self.journal, runtime=self.runtime,
                    worker_capture=self.worker_capture,
                )
                coordinator._wake_parent = self
                coordinator.set_enabled(
                    True, allow_fork=self.allow_fork, peer_group=group,
                    budget_id=request["budget"], routes=list(self.route_grants),
                    guarded_streams=request["transport"] == GUARDED_WORKER_TRANSPORT,
                    worker_default=self.worker_default.grant if self.worker_default else None,
                )
                await coordinator.accept_wake(request["id"])
        except (ValueError, OSError, sqlite3.Error) as exc:
            logging.getLogger(__name__).warning("Native wake queue interrupted: %s", exc)

    async def stop_peer_wakes(self) -> None:
        self._peer_wake_requested = False
        if self._peer_wake_task and not self._peer_wake_task.done():
            self._peer_wake_task.cancel()
            await asyncio.gather(self._peer_wake_task, return_exceptions=True)

    async def accept_wake(self, request_id):
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        workspace, parent = str(Path.cwd().resolve()), self.dispatcher.session_id
        request = await asyncio.to_thread(read_wake, self.journal, workspace, parent, request_id)
        if request["destination"]:
            return {"ok": True, "wake": request}
        transport = GUARDED_WORKER_TRANSPORT if self.guarded_streams else None
        if request.get("worker_transport") != transport:
            option = "with --guarded-stream" if request.get("worker_transport") else "in the buffered profile"
            return {"ok": False, "error": f"Enable the wake coordinator {option}", "wake": request}
        if request.get("budget_id") != self.budget_id:
            return {"ok": False, "error": "Enable the wake coordinator with the original spending budget", "wake": request}
        result = await self.run(
            "Wake parked reviewer",
            resume_agent_ids={request["worker_id"]: (
                "Continue your saved review. Consider the operator instructions and peer observations below."
            )},
            _wake_request=request["id"],
        )
        if "error" in result:
            await asyncio.to_thread(
                block_wake, self.journal, workspace, parent, request_id, result["error"],
            )
        disposition = await asyncio.to_thread(read_wake, self.journal, workspace, parent, request_id)
        if disposition["destination"] and "batch_id" not in result:
            return {"ok": True, "wake": disposition}
        return {**result, "wake": disposition}

    async def _complete_tree_wake(self, request_id, *, retry_unknown):
        from wairu.sessions.coding_receipts import UnsettledTurn

        workspace, parent = str(Path.cwd().resolve()), self.dispatcher.session_id
        request = await asyncio.to_thread(read_wake, self.journal, workspace, parent, request_id)
        if request["state"] == "blocked":
            return request
        ancestry = await asyncio.to_thread(wake_ancestry, self.journal, workspace, parent, request_id)
        if not ancestry or ancestry.get("native_group") != self.peer_group:
            raise ValueError("The wake is outside this review group's recorded scope")
        coordinator = LocalSwarm(
            self.dispatcher, self.plugin, journal=self.journal, runtime=self.runtime, worker_capture=self.worker_capture,
        )
        coordinator.set_enabled(
            True, peer_group=self.peer_group, budget_id=ancestry["budget_id"], guarded_streams=True,
            routes=[read_member_route(ancestry["route"]).grant],
        )
        destination = request["destination"]
        recovering = destination is not None
        if not recovering:
            outcome = await coordinator.accept_wake(request_id)
            request = outcome["wake"]
            destination = request["destination"]
            if destination is None:
                return request
        activation = SwarmReceipts(self.journal, workspace, parent, destination)
        # A companion process can own this activation lease.
        while await asyncio.to_thread(activation.claimed):  # noqa: ASYNC110
            await asyncio.sleep(.05)
        roster = await asyncio.to_thread(read_swarm, self.journal, workspace, destination)
        if roster["state"] == "open" or (roster["members"][0].get("result") or {}).get("recovery_state"):
            # An existing activation may be replayed with the sender's approved recovery.
            if recovering:
                await coordinator.resume(destination, members=[1], generation=roster["generation"], retry_unknown=retry_unknown)
                roster = await asyncio.to_thread(read_swarm, self.journal, workspace, destination)
            if roster["state"] == "open" or (roster["members"][0].get("result") or {}).get("recovery_state"):
                raise UnsettledTurn("swarm_pending", f"Peer wake {destination} needs recovery through the original review root")
        return await asyncio.to_thread(read_wake, self.journal, workspace, parent, request_id)

    async def accept_retry(self, request_id):
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        workspace = str(Path.cwd().resolve())
        parent = self.dispatcher.session_id
        request = await asyncio.to_thread(read_retry, self.journal, workspace, parent, request_id)
        if request["state"] != "queued":
            return {"ok": True, "request": request}
        if request.get("coding_turn"):
            return {"ok": False, "error": "Accept this retry from its recorded coding turn", "request": request}
        result = await self.resume(
            request["batch"], generation=request["generation"], members=request["members"],
            retry_unknown=request["retry_unknown"], retry_request=request,
        )
        if "error" in result and not result.get("retry_pending"):
            await asyncio.to_thread(decline_retry, self.journal, request, result["error"])
        disposition = await asyncio.to_thread(
            read_retry, self.journal, workspace, parent, request_id,
        )
        if "generation" not in result and disposition["state"] in {"admitted", "superseded"}:
            return {"ok": True, "request": disposition}
        result["request"] = disposition
        return result

    def _can_stop_members(self) -> bool:
        return "requested_stops" in inspect.signature(self.plugin.review_items).parameters

    def _worker_inboxes(
        self, receipt, ordinals, policy, routes, sources, history, budget_id, peers=None, group=None,
        *, wake=False, native_wakes=False, broadcast=False, tree_wakes=False, inherited=False,
    ):
        def active():
            return (self.enabled and self.dispatcher.session_id == receipt.parent
                    and self._active_batch is not None and self._active_batch[0] is receipt)

        inboxes = []
        for i, ordinal in enumerate(ordinals):
            source = sources[i] if sources and i < len(sources) else None
            route = routes[i] if routes else None
            authority = source["authority"] if source else _fresh_route_authority(route, history, inherited)
            check = partial(self._steering_route, policy, authority, route, budget_id, self.budget_id)
            inbox = WorkerInbox(self.journal, receipt.workspace, receipt.parent, receipt.id, ordinal,
                                receipt.generation, check)
            if wake:
                if not pinned_route(route):
                    raise ValueError("Wake requires its confirmed configured route")
                if isinstance(route, MemberRoute):
                    inbox.initial_route = route
            if peers or group:
                inbox.peers = PeerMessenger(
                    inbox, peers, lambda: active() and self.allow_peers, group=group,
                    worker_id=source["agent_id"] if source else f"{receipt.id}/{ordinal}",
                    group_enabled=lambda: active() and self.peer_group == group,
                    on_wake=self.start_peer_wakes if native_wakes and not tree_wakes else None,
                    on_tree_wake=self._complete_tree_wake if tree_wakes else None,
                    broadcast=broadcast,
                )
            inboxes.append(inbox)
        return inboxes

    def _can_steer(self) -> bool:
        check = getattr(self.plugin, "supports_steering", None)
        return callable(check) and check() is True and "inboxes" in inspect.signature(
            self.plugin.review_items
        ).parameters

    def _steering_route(self, policy, authority, requested, budget_id, active_budget, service) -> MemberRoute:
        if not self.enabled or self.review_scope()[1] != policy:
            raise ValueError("The worker's current reader or route policy changed")
        if self.budget_id != active_budget:
            raise ValueError("The worker's active budget changed")
        if not all(service.get(k) for k in ("provider", "model", "configured_instance")):
            raise ValueError("Worker lacks a confirmed serving instance")
        actual = MemberRoute(f"{service['configured_instance']}/{service['model']}",
                             service.get("adapter_provider", service["provider"]), service["configured_instance"])
        if requested:
            if not isinstance(requested, MemberRoute) or (requested.provider, requested.model, requested.instance) != (
                actual.provider, actual.model, actual.instance,
            ):
                raise ValueError("Worker service differs from its admitted route")
            return self._check_source_route(requested, authority, budget_id)
        return self._check_source_route(actual, authority, budget_id)

    def _can_schedule(self) -> bool:
        check = getattr(self.plugin, "supports_request_scheduling", None)
        return callable(check) and check() is True

    def _can_guard_workers(self) -> bool:
        check = getattr(self.plugin, "supports_guarded_workers", None)
        return callable(check) and check() is True

    def _require_streaming_workers(self, routes) -> None:
        client = self.dispatcher._llmcore
        supports = getattr(client, "can_observe_scheduled_stream_results", None)
        if (
            getattr(client, "supports_scheduled_recorded_streams", False) is not True
            or getattr(client, "supports_saved_text_streams", False) is not True
            or getattr(client, "supports_saved_stream_tool_results", False) is not True
            or not callable(supports) or not routes
            or not all(isinstance(route, MemberRoute) and route.destination_revision
                       and supports(route.target) is True for route in routes)
        ):
            raise ValueError("Native worker streaming requires pinned routes with saved native tool-result evidence")

    async def _launch(
        self,
        receipt: SwarmReceipts,
        description: str,
        items: list[str],
        prompts: list[str],
        scoped: list,
        ordinals: list[int],
        *,
        deadline: float,
        controls: bool,
        member_timeout_seconds: int | None = None,
        inboxes: list[WorkerInbox] | None = None,
        prior_stops: bool = False,
        prior_continuations: list[int] | None = None,
        has_unknown: bool = False,
        remaining_members: list[int] | None = None,
        routes: list[WorkerRoute | None] | None = None,
        sources: list[dict | None] | None = None,
        packets: list[dict | None] | None = None,
        member_profiles: list[str | None] | None = None,
        memory_manifest: dict | None = None,
        default_system: str | None = None,
        schedule: bool = False,
        history: dict[str, Any] | None = None,
        budget_id: str | None = None,
        wait_for_peer_reservations: bool = False,
        stream_origins: dict[int, int] | None = None,
        buffered_checkpoint: bool = False,
        native_stream: bool = False,
        scoped_replay: bool = False,
        worker_compaction=None,
        member_engines: list[dict | None] | None = None,
        worker_generation_budget: dict | None = None,
        worker_tool_schema: dict | None = None,
        member_required_reads: list | None = None,
        foreground_required_reads: bool = False,
        member_required_findings: list | None = None,
        required_evidence_retry_turns: int = 0,
        evidence_retries_findings_only: bool = False,
        nested_reviewers: int | None = None,
        nested_read_policy: str | None = None,
        nested_findings_policy: dict | None = None,
        nested_depth: int | None = None,
        nested_parent: dict | None = None,
        nested_compaction: int | None = None,
        nested_peers: int | None = None,
        nested_peer_group: str | None = None,
        nested_peer_wakes: int | None = None,
        retry_unknown: bool = False,
        retry_unknown_members: set[int] | None = None,
        attached_retry: bool = False,
        recover_existing: bool = False,
        guarded_steering: bool = False,
        guarded_peers: bool = False,
        task_board: dict | None = None,
        guarded_wake: bool = False,
        parent_effect: dict | None = None,
        retain_completions: bool = False,
        checkouts: dict[int, WorkerCheckout] | None = None,
        worktree_scope: tuple[list, list[dict]] | None = None,
        worktree_system: str | None = None,
        verifications: dict | None = None,
        fresh_draft_checks: dict | None = None,
        continued_draft_checks: dict | None = None,
        required_edits: tuple[int, ...] = (),
        required_paths: dict | None = None,
        retained_path_edits: dict | None = None,
        required_edit_retry_turns: int = 0,
        required_edit_read_limit_turns: int = 0,
        required_edit_count_uncapped_turns: bool = False,
        required_edit_focus_read_rounds: int | None = None,
        required_edit_path_progress: bool | int = False,
        workflow_review: dict | None = None,
        tower_plan: dict | None = None,
        tower_completed=None,
    ) -> dict[str, Any]:
        from wairu.sessions.swarm_memory import member_memory, owner_swarm_feedback
        from wairu.sessions.trace_capture import WorkerCapture

        for position, paths in (required_paths or {}).items():
            if checkout := (checkouts or {}).get(int(position)):
                checkout.required_edit_paths = tuple(paths)
                checkout.retained_edits = tuple((retained_path_edits or {}).get(position, ()))
                checkout.required_edit_path_progress = required_edit_path_progress
        memories = {
            ordinal: binding for ordinal in ordinals
            if memory_manifest and (binding := member_memory(memory_manifest, ordinal))
        }
        state = "failed"
        parent_result = None
        pending_results = set()
        pending_checked_draft_publication = False
        recorded_parent = parent_effect is not None
        scheduler = None
        route_scope = ExitStack()
        member_deadlines = {}
        if member_timeout_seconds is not None and recover_existing:
            roster = await asyncio.to_thread(read_swarm, self.journal, receipt.workspace, receipt.id)
            member_deadlines = {
                row["ordinal"]: row["deadline"] for row in roster["members"]
                if "deadline" in row and row.get("generation", 1) == receipt.generation
            }
        self._active_batch = (receipt, budget_id)
        draft_checks = {int(position): check["verification"] for position, check in (verifications or {}).items()
                        if check.get("recheck")}
        draft_checks.update({int(position): pin for position, pin in (fresh_draft_checks or {}).items()})
        continued_checks = {int(position): pin for position, pin in (continued_draft_checks or {}).items()}
        draft_checks.update(continued_checks)
        self._active_peers = bool(
            (nested_peers and not nested_parent) or (inboxes and inboxes[0].peers and inboxes[0].peers.grant)
        )
        commit_lock = asyncio.Lock() if tower_plan and any(m.get("auto_commit") for m in tower_plan["missions"]) else None
        if self._wake_parent is None:
            self.start_peer_wakes()

        async def member_event(position, result):
            nonlocal pending_checked_draft_publication
            from wairu.sessions.signals import WORKER_ESCALATED
            from wairu.sessions.swarm_required_paths import (
                MISSING_REQUIRED_PATH_EDITS, checked_worker_path_edits, missing_partial_paths,
            )
            from wairu.sessions.tool_outcomes import TOOL_REJECTED
            from wairu.subagents import SubagentResult

            ordinal = ordinals[position - 1]
            if result is None:
                stop_at = None
                if member_timeout_seconds is not None:
                    stop_at = member_deadlines.setdefault(ordinal, min(deadline, time.time() + member_timeout_seconds))
                await receipt.member_event(
                    ordinal, None, stream_origin=stream_origins[ordinal] if stream_origins else None, deadline=stop_at,
                    start_batch_size=self._journal_append_batch_size,
                )
                return stop_at
            require_edit = ordinal in required_edits
            draft_check = draft_checks.get(ordinal)
            worker = recorded_workers[position - 1] if recorded_workers else None
            if ((foreground_required_reads or (nested_parent and member_required_reads))
                    and not (result.read_evidence or {}).get("verified")):
                result.ok = False
                result.summary = MISSING_FOREGROUND_READS
            darwin_archive = (
                worker is not None and worker.engine is not None
                and getattr(self.dispatcher._llmcore, "supports_portable_session_imports", False)
            )
            rejected_archive = (
                result and result.error == TOOL_REJECTED and worker is not None and result.iterations > 0
                and getattr(self.dispatcher._llmcore, "supports_portable_session_imports", False)
            )
            partial_stop_pinned = False
            checkout = (checkouts or {}).get(ordinal)
            if result and checkout:
                result.worktree_writes = await asyncio.to_thread(
                    count_worktree_writes, self.journal, receipt.workspace, receipt.parent, receipt.id,
                    ordinal, stream_origins[ordinal], checkout.binding["assignment"],
                )
            if (
                result
                and ordinal not in memories
                and not result.cancelled
                and (result.last_service or {}).get("configured_instance")
                and (not darwin_archive or result.error != "required_read_evidence_missing")
            ):
                try:
                    session_id = result.session_id
                    output_pin = result.terminal_output_pin
                    if darwin_archive:
                        from wairu.sessions.swarm_darwin_archive import publish_darwin_transcript

                        source = sources[position - 1] if sources and position <= len(sources) else None
                        session_id, output_pin = await publish_darwin_transcript(
                            self.dispatcher._llmcore, worker, result, source=source["history"] if source else None,
                            include_output_pin=True,
                        )
                    elif rejected_archive:
                        from wairu.sessions.swarm_rejected_proposal import publish_rejected_transcript

                        session_id = await publish_rejected_transcript(self.dispatcher._llmcore, worker, result)
                    elif result.lite_verified_draft_cutoff:
                        from wairu.sessions.swarm_rejected_proposal import publish_lite_cutoff_transcript

                        session_id = await publish_lite_cutoff_transcript(self.dispatcher._llmcore, worker, result)
                    result.transcript = await self.plugin.review_transcript(
                        {**result.to_dict(), "session_id": session_id}, output_pin=output_pin,
                    )
                    partial_stop_pinned = output_pin is not None and (
                        result.error == WORKER_ESCALATED or result.output_truncated
                    )
                    result.session_id = session_id
                except (ValueError, OSError, sqlite3.Error) as exc:
                    if (result.ok and worker is not None and (draft_check or require_edit or darwin_archive)
                            and isinstance(exc, (WorkerTranscriptUnavailable, OSError, sqlite3.OperationalError))):
                        pending_results.add(ordinal)
                        if (draft_check and not (worker.owner_memory or worker.required_reads or worker.finding_policy)
                                and retain_completions and not tower_plan
                                and (not recorded_parent or is_foreground_swarm_effect(parent_effect))):
                            pending_checked_draft_publication = True
                        return SubagentResult(
                            error="The worker finished, but its transcript store is unavailable. Resume from the saved result.",
                            recovery_state="result_settlement_pending",
                        )
                    logging.getLogger(__name__).debug(
                        "No closed worker history: %s", type(exc).__name__
                    )
            if (result and (result.ok or result.error in MISSING_REQUIRED_EDIT) and not result.transcript
                    and (draft_check or require_edit or darwin_archive)):
                result.ok = False
                if darwin_archive:
                    result.recovery_state = "worker_transcript_unavailable"
                    result.error = "The Darwin writer could not publish its settled transcript"
                else:
                    result.error = ("The required edit has no settled worker transcript" if require_edit
                                    else "The checked writer has no settled transcript")
            path_checkpoint = None
            if result and checkout and checkout.required_edit_paths and not result.cancelled:
                try:
                    path_checkpoint, result.required_edits = await asyncio.to_thread(
                        checked_worker_path_edits, worker, checkout.required_edit_paths, result.iterations,
                    )
                    if result.ok and result.required_edits["missing"]:
                        result.ok = False
                        result.error = MISSING_REQUIRED_PATH_EDITS
                except (OSError, ValueError, sqlite3.Error) as exc:
                    if result.ok or result.error == MISSING_REQUIRED_PATH_EDITS:
                        result.ok = False
                        result.error = "The writer could not confirm the required file edits"
                    logging.getLogger(__name__).debug("No required file verification: %s", exc)
            if (ordinal in continued_checks and sources and sources[position - 1] and result and result.transcript
                    and not result.worktree_writes and not result.recovery_state and not result.cancelled
                    and not result.timed_out):
                from wairu.sessions.swarm_draft_checks import inherited_incomplete_draft

                try:
                    result.incomplete_draft = await asyncio.to_thread(
                        inherited_incomplete_draft, checkout, receipt.workspace, sources[position - 1],
                    )
                    if result.incomplete_draft and result.ok:
                        result.ok = False
                        result.error = "The incomplete draft needs a new passing edit before it can be delivered"
                except (OSError, ValueError, sqlite3.Error) as exc:
                    result.ok = False
                    result.error = "The writer could not retain its checked draft"
                    logging.getLogger(__name__).debug("No inherited checked draft: %s", exc)
            if result and (result.ok or result.error in MISSING_REQUIRED_EDIT) and result.transcript and checkout:
                try:
                    checkpoint = None
                    if require_edit:
                        baseline = checkout.edit_baseline or checkout.binding["checkpoint"]
                        checkpoint = await asyncio.to_thread(checkout.worktrees.worker_checkpoint, checkout.binding)
                        if checkpoint == baseline:
                            result.ok = False
                            result.error = FRESH_EDIT_MISSING if checkout.edit_baseline else REQUIRED_EDIT_MISSING
                            result.worktree_checkpoint = checkpoint
                        elif not result.worktree_writes:
                            raise ValueError("The writer's checkout changed without a recorded edit")
                    if result.ok and draft_check and (ordinal not in continued_checks or result.worktree_writes):
                        from wairu.sessions.swarm_draft_checks import verified_checkpoint

                        checkpoint, verification = await asyncio.to_thread(
                            verified_checkpoint, checkout, receipt, ordinal, stream_origins[ordinal], draft_check,
                        )
                        if path_checkpoint is not None and checkpoint != path_checkpoint:
                            result.required_edits = None
                            raise ValueError("The verified draft differs from the required edits checkpoint")
                        if require_edit and checkpoint == baseline:
                            raise ValueError("The check covers the unchanged baseline")
                        result.worktree_checkpoint = checkpoint
                        result.verified_draft = verification
                    elif result.ok:
                        checkpoint = checkpoint or await asyncio.to_thread(checkout.worktrees.worker_checkpoint, checkout.binding)
                        if ordinal in continued_checks and checkpoint != checkout.binding["checkpoint"]:
                            raise ValueError("The continued writer's draft changed without a recorded edit")
                        if path_checkpoint is not None and checkpoint != path_checkpoint:
                            result.required_edits = None
                            raise ValueError("The final worktree differs from the required edits checkpoint")
                        result.worktree_checkpoint = checkpoint
                except (OSError, ValueError) as exc:
                    if require_edit:
                        result.ok = False
                        result.error = "The writer could not verify the required change"
                    elif draft_check:
                        result.ok = False
                        result.error = "The writer could not seal a passing draft check"
                    logging.getLogger(__name__).debug("No settled writer checkout: %s", exc)
            incomplete_paths = path_checkpoint is not None and (
                result.error == MISSING_REQUIRED_PATH_EDITS or (partial_stop_pinned and missing_partial_paths(result.to_dict()))
            )
            if (incomplete_paths and result.transcript and not draft_check and not result.timed_out
                    and not result.recovery_state):
                result.worktree_checkpoint = path_checkpoint
            inherited = (verifications or {}).get(str(ordinal), {}).get("draft_failure")
            unchanged_failure = (inherited and result and result.worktree_writes == 0
                                 and result.worktree_checkpoint == inherited["checkpoint"])
            if (draft_check and result and not result.ok and result.transcript and not result.recovery_state
                    and not result.incomplete_draft
                    and not result.cancelled and not result.timed_out
                    and (result.error not in MISSING_REQUIRED_EDIT or unchanged_failure)):
                from wairu.sessions.swarm_draft_checks import seal_failed_draft, verified_checkpoint

                try:
                    result.failed_draft = await asyncio.to_thread(
                        seal_failed_draft, recorded_workers[position - 1], result.iterations, inherited=inherited,
                    )
                    if result.failed_draft is not None:
                        result.worktree_checkpoint = None
                    elif result.worktree_writes:
                        checkpoint, verification = await asyncio.to_thread(
                            verified_checkpoint, checkout, receipt, ordinal, stream_origins[ordinal], draft_check,
                        )
                        result.incomplete_draft = {"checkpoint": checkpoint, "verification": verification}
                except (OSError, ValueError, sqlite3.Error, StopBeforeDispatch) as exc:
                    logging.getLogger(__name__).debug("No continuable checked draft: %s", exc)
            if (checkout and rejected_archive and result.transcript and result.worktree_writes == 0
                    and not result.failed_draft and not result.incomplete_draft
                    and not result.recovery_state and not result.timed_out):
                try:
                    checkpoint = await asyncio.to_thread(checkout.worktrees.worker_checkpoint, checkout.binding)
                    baseline = checkout.edit_baseline or checkout.baseline or checkout.binding.get("checkpoint")
                    if baseline is None:
                        if checkout.binding != await asyncio.to_thread(
                            checkout.worktrees.bind_worker, checkout.binding["assignment"],
                        ):
                            raise ValueError("The rejected worker's clean checkout changed")
                    elif checkpoint != baseline:
                        raise ValueError("The rejected worker's checkout differs from its admitted baseline")
                    result.worktree_checkpoint = checkpoint
                except (OSError, ValueError) as exc:
                    logging.getLogger(__name__).debug("No unchanged rejected writer checkout: %s", exc)
            try:
                await receipt.member_event(
                    ordinal, result, retain_completion=retain_completions and worker is not None,
                )
            except Exception:
                logger = logging.getLogger(__name__)
                logger.exception("Swarm %s member %s result acknowledgement failed", receipt.id, ordinal)
                try:
                    recorded = await asyncio.to_thread(receipt.has_member_result, ordinal, result)
                except (OSError, ValueError, sqlite3.Error):
                    logger.exception("Could not confirm the recorded Swarm member result")
                    recorded = False
                if not recorded:
                    pending_results.add(ordinal)
                    return SubagentResult(
                        error="The worker result could not be recorded. Use swarm recovery to recover its saved work.",
                        recovery_state="result_settlement_pending",
                    )
            if tower_plan and result and result.ok and not result.cancelled and not result.recovery_state:
                mission = tower_plan["missions"][ordinal - 1]
                if commit_lock is not None and mission.get("auto_commit"):
                    from wairu.sessions.tower import Tower
                    from wairu.sessions.tower_auto_commit import publish_automatically

                    async with commit_lock:
                        await publish_automatically(Tower(checkouts[ordinal].worktrees), receipt.id, ordinal)
                if tower_completed is not None and mission.get("auto_review"):
                    tower_completed(receipt.id, ordinal)

        async def requested_stops() -> set[int]:
            requests = await asyncio.to_thread(
                member_stops, self.journal, receipt.workspace, receipt.id
            )
            # Older accepted stops also fence automatic resume if the operator
            # races the successor between roster inspection and generation commit.
            stopped = {member for (gen, member) in requests if gen <= receipt.generation}
            return {i for i, member in enumerate(ordinals, 1) if member in stopped}

        try:
            from wairu.sessions.tower_surveys import worker_context

            histories = None
            if sources:
                histories = [
                    {**src["history"], "source_id": src["source_id"]} if src else None
                    for src in sources
                ]
                histories.extend([None] * (len(items) - len(histories)))
            reader_tools = [
                tuple(packet["reader_tools"]) if packet and "reader_tools" in packet else None
                for packet in (packets or [None] * len(items))
            ]
            recorded_workers = [
                RecordedWorker(
                    self.journal, receipt.workspace, receipt.parent, receipt.id, ordinal,
                    receipt.generation, stream_origins[ordinal], budget_id, route,
                    retry_unknown=retry_unknown or ordinal in (retry_unknown_members or ()),
                    forked=prefix is not None, attached_retry=attached_retry,
                    steering=guarded_steering or (buffered_checkpoint and inboxes is not None),
                    peer_effects=guarded_peers, wake_inputs=guarded_wake,
                    task_board=task_board,
                    checkout=(checkouts or {}).get(ordinal),
                    pin_goal_candidate=receipt.goal_at is not None,
                    tower_context=worker_context(tower_plan, ordinal),
                    capture=(self.worker_capture if ordinal not in memories or (
                        isinstance(self.worker_capture, WorkerCapture) and self.worker_capture.context
                    ) else None),
                    owner_memory=memories.get(ordinal),
                    memory_absence_notice=(memory_manifest or {}).get("memory_absence_notice"),
                    compaction=None if member_engines and member_engines[ordinal - 1] else worker_compaction,
                    required_reads=tuple(member_required_reads[ordinal - 1]) if member_required_reads else (),
                    required_evidence_retry_turns=(
                        required_evidence_retry_turns if member_required_reads and member_required_reads[ordinal - 1]
                        and (not evidence_retries_findings_only or member_required_findings[ordinal - 1]) else 0
                    ),
                    finding_policy=(member_required_findings[ordinal - 1] if member_required_findings is not None else None),
                    nested_reviewers=nested_reviewers,
                    nested_read_policy=nested_read_policy,
                    nested_findings_policy=nested_findings_policy,
                    nested_depth=nested_depth,
                    nested_parent=nested_parent,
                    nested_compaction=nested_compaction,
                    nested_peers=nested_peers,
                    nested_peer_group=nested_peer_group,
                    nested_peer_wakes=nested_peer_wakes,
                    scoped_replay=scoped_replay,
                    role_reader_tools=reader_tools[index],
                    on_receipt=self._on_worker_receipt,
                    native_stream=native_stream,
                    draft_check=draft_checks.get(ordinal),
                    continued_draft_check=ordinal in continued_checks,
                    engine=member_engines[ordinal - 1] if member_engines else None,
                    workflow_review_file=workflow_review["files"][ordinal - 1] if workflow_review else None,
                    workflow_stream_idle_seconds=workflow_review.get("stream_idle_seconds") if workflow_review else None,
                    generation_budget=worker_generation_budget,
                    tool_schema=(None if member_engines and member_engines[ordinal - 1]
                                 else member_tool_schema(worker_tool_schema, ordinal)),
                    required_edit_retry_turns=required_edit_retry_turns if ordinal in required_edits else 0,
                    required_edit_read_limit_turns=required_edit_read_limit_turns if ordinal in required_edits else 0,
                    required_edit_count_uncapped_turns=required_edit_count_uncapped_turns and ordinal in required_edits,
                    required_edit_focus_read_rounds=required_edit_focus_read_rounds if ordinal in required_edits else None,
                )
                for index, (ordinal, route, prefix) in enumerate(zip(
                    ordinals, routes or [None] * len(items), histories or [history] * len(items), strict=True,
                ))
            ] if stream_origins else None
            guards = None
            if budget_id:
                from wairu.sessions.council_search import require_search_grant

                grant = (workflow_review or {}).get("discovery", {}).get("index", {}).get("search_id")

                def check_ranked_dispatch(db, *, prior):
                    require_search_grant(db, receipt.workspace, grant)
                    if prior is not None:
                        prior(db)

                ledger = BudgetLedger(self.journal, receipt.workspace, wait_for_peer_reservations=wait_for_peer_reservations)
                guards = []
                for index, ordinal in enumerate(ordinals):
                    worker = recorded_workers[index] if recorded_workers else None
                    route = worker.route if worker else None
                    check = None
                    if worker and wait_for_peer_reservations:
                        check = partial(worker.require_budget_dispatch, scheduled=schedule)
                    elif worker and worker.owner_memory is not None:
                        check = worker.require_memory_dispatch
                    elif isinstance(route, MemberRoute) and route.openrouter_quote:
                        check = worker.require_current
                    guard = await asyncio.to_thread(
                        ledger.bind, budget_id, f"swarm/{receipt.id}/generation/{receipt.generation}/member/{ordinal}",
                        check_admission=partial(check_ranked_dispatch, prior=check) if grant else check,
                    )
                    if workflow_review:
                        guard.output_limit = min(guard.output_limit, workflow_review["output_limit"])
                    guards.append(guard)
            schedules = None
            if schedule:
                admission_batch_size = getattr(self.plugin, "route_admission_batch_size", 8)
                scheduler = route_scope.enter_context(swarm_tree_route_scheduler(
                    self.journal, receipt.workspace, nested_parent["root_batch"] if nested_parent else receipt.id,
                    admission_batch_size=admission_batch_size,
                    wait_batch_size=getattr(self.plugin, "route_wait_batch_size", admission_batch_size),
                    release_batch_size=getattr(self.plugin, "route_release_batch_size", admission_batch_size),
                ))
                await self.journal.run_write(
                    scheduler.start_generation, receipt.id, receipt.generation,
                    recover_existing=recover_existing, dispatch_control=True,
                )
                schedules = [
                    scheduler.bind(
                        receipt.id, receipt.generation, ordinal, deadline,
                        check_admission=recorded_workers[index].require_current if recorded_workers else None,
                    )
                    for index, ordinal in enumerate(ordinals)
                ]
            systems = []
            if workflow_review:
                default_system = workflow_review["system"]
            use_default_system = bool(checkouts or workflow_review)
            if default_system and (nested_reviewers or nested_parent):
                root = nested_parent["root_batch"] if nested_parent else receipt.id
                use_default_system |= await asyncio.to_thread(has_nested_worker_guidance, receipt, root)
            for pos, packet in enumerate(packets or ([None] * len(items) if use_default_system else [])):
                if packet:
                    systems.append(packet["system"])
                elif histories and histories[pos]:
                    systems.append(None)  # A continuation verifies its stored system.
                elif checkouts and ordinals[pos] in checkouts:
                    checkout = checkouts[ordinals[pos]]
                    systems.append(worktree_instructions(worktree_system, checkout.binding))
                else:
                    systems.append(default_system)
            result = await asyncio.wait_for(
                self.plugin.review_items(
                    description,
                    items,
                    prompts,
                    observe_member=member_event,
                    **({"requested_stops": requested_stops} if controls else {}),
                    scoped=scoped,
                    **({"inboxes": inboxes} if inboxes else {}),
                    **({"request_schedules": schedules} if schedules else {}),
                    **({"member_routes": routes} if routes else {}),
                    **({"member_systems": systems} if systems else {}),
                    **({"member_reader_tools": reader_tools} if any(reader_tools) else {}),
                    **({"spend_guards": guards} if guards else {}),
                    **({"member_histories": histories} if histories else {}),
                    **({"history": history} if history else {}),
                    **({"recorded_workers": recorded_workers} if recorded_workers else {}),
                    **({"worktree_scope": worktree_scope} if worktree_scope else {}),
                    **({"review_files": [workflow_review["files"][n - 1] for n in ordinals]} if workflow_review else {}),
                ),
                timeout=max(0, deadline - time.time()),
            )
            if prior_stops:
                result["ok"] = False
                result["prior_member_stops"] = True
            if prior_continuations:
                result["ok"] = False
                result["continued_failed_members"] = prior_continuations
            if remaining_members:
                result["ok"] = False
                result["remaining_members"] = remaining_members
            if has_unknown:
                result["ok"] = False
                result["unresolved_attempts"] = True
            state = (
                "completed" if result["ok"] else "partial" if result.get("members") else "failed"
            )
            for member in result.get("members", []):
                position = member["ordinal"] - 1
                ordinal = ordinals[position]
                if packets and packets[position]:
                    member["role"] = public_role(packets[position])
                if member_profiles and member_profiles[position]:
                    member["worker_profile"] = member_profiles[position]
                if routes and routes[position]:
                    member["requested_route"] = routes[position].record()
                if checkouts and ordinal in checkouts:
                    member["worktree_assignment"] = checkouts[ordinal].binding["assignment"]
                source = sources[position] if sources and position < len(sources) else None
                member_id = f"{receipt.id}/{ordinal}"
                member.update(
                    ordinal=ordinal,
                    id=member_id,
                    agent_id=source["agent_id"] if source else member_id,
                )
                if source:
                    member.update(
                        source_id=source["source_id"], source_generation=source["generation"]
                    )
            if budget_id:
                result["budget"] = await asyncio.to_thread(ledger.status, budget_id)
            result = {"batch_id": receipt.id, "generation": receipt.generation, **result}
            if memory_manifest:
                result["results_audience"] = "owner"
            if recorded_parent:
                if receipt.generation == 1 and not any(row.get("recovery_state") for row in result.get("members", [])):
                    parent_result = result
                else:
                    roster = await asyncio.to_thread(
                        read_swarm, self.journal, receipt.workspace, receipt.id, reconcile_stops=True,
                    )
                    parent_result = swarm_parent_report(roster, result)
            return owner_swarm_feedback(result) if memory_manifest and recorded_parent else result
        except TimeoutError:
            state = "timed_out"
            held = schedule and await asyncio.to_thread(read_dispatch_hold, self.journal, receipt.id) is not None
            roster = await asyncio.to_thread(
                read_swarm, self.journal, receipt.workspace, receipt.id, reconcile_stops=True,
            )
            result = swarm_parent_report(roster, {
                "description": description, "batch_id": receipt.id, "generation": receipt.generation,
            }, allow_pending=True)
            if result["ok"]:
                state = "completed"
            else:
                result["timed_out"] = True
                result["error"] = (
                    "Swarm reached its generation deadline while dispatch was paused. Clear the hold before recovery."
                    if held else "Swarm reached its generation deadline."
                )
            if budget_id:
                result["budget"] = await asyncio.to_thread(ledger.status, budget_id)
            if recorded_parent and receipt.goal_at is None and not held and not result.get("unresolved_members"):
                parent_result = result
            if memory_manifest:
                result["results_audience"] = "owner"
            return owner_swarm_feedback(result) if memory_manifest and recorded_parent else result
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        finally:
            try:
                if parent_result is not None and memory_manifest:
                    parent_result = owner_swarm_feedback(parent_result)
                try:
                    if not pending_checked_draft_publication or state == "cancelled":
                        await receipt.record("close", "batch.closed", {
                            "state": state,
                            **({"coding_result": parent_result} if parent_result is not None else {}),
                            **({"pending_results": sorted(pending_results)} if pending_results else {}),
                        })
                except RetainedSwarmResults:
                    # Leave this generation available for offline result settlement.
                    pass
                if scheduler is not None:
                    try:
                        await self.journal.run_write(scheduler.reconcile_releases)
                    except (OSError, sqlite3.Error) as exc:
                        logging.getLogger(__name__).warning("Swarm route release remains pending: %s", type(exc).__name__)
            finally:
                route_scope.close()
                self._active_peers = False
                self._active_batch = None


class NestedReviewSource:
    """A worker-local native tool whose only execution path uses recorded receipts."""

    name = "nested-review"

    def __init__(self, plugin, worker: RecordedWorker) -> None:
        self.plugin = plugin
        self.worker = worker
        self.tool = ToolDefinition(
            name=NESTED_REVIEW_TOOL,
            description="Delegate separate read-only review assignments for this task. "
                        "The workers share this batch's configured route, reader scope and budget. Send this call alone.",
            parameters={
                "type": "object", "additionalProperties": False,
                "required": ["description", "prompt_template", "items"],
                "properties": {
                    "description": {"type": "string", "minLength": 1, "maxLength": 512},
                    "prompt_template": {"type": "string", "pattern": r"\{\{item\}\}", "maxLength": 4096},
                    "items": {
                        "type": "array", "minItems": 1, "maxItems": worker.nested_reviewers, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1, "maxLength": 2048},
                    },
                },
            },
            handler=self.execute,
            requires_approval=False,
            risk_level="high",
            exclusive=True,
        )
        if worker.nested_read_policy in {"optional", "required"}:
            self.tool.parameters["properties"]["member_required_reads"] = required_read_schema(worker.nested_reviewers)
            if worker.nested_read_policy == "required":
                self.tool.parameters["required"].append("member_required_reads")
                self.tool.description += " Supply the exact required source ranges for every reviewer."
            else:
                self.tool.description += " When the assignment names exact ranges, include member_required_reads."
        if worker.nested_findings_policy is not None:
            from wairu.sessions.swarm_findings import nested_finding_schema

            self.tool.parameters["properties"]["member_required_findings"] = nested_finding_schema(worker.nested_reviewers)
            self.tool.description += " Use member_required_findings to check quotes or literals against those ranges."

    def get_tool_definitions(self):
        return [self.tool]

    async def execute(self, _tool_name, _arguments):
        raise ValueError("Nested reviews require the recorded native worker invocation")

    async def run_recorded(self, turn, step, call):
        from wairu.sessions.coding_receipts import UnsettledTurn
        from wairu.sessions.swarm_nested import (
            nested_effect, nested_reader_grant, nested_review_feedback, require_nested_read_targets,
        )

        worker = self.worker
        if turn.worker is not worker or not worker.can_delegate or not worker.guarded or worker.checkout:
            raise UnsettledTurn("contract_changed", "The nested review lost its admitted worker grant")
        ledger = BudgetLedger(worker.journal, worker.workspace)
        spend = turn.steps[step]["spend"]
        effect = nested_effect(turn, step, call)
        proof = {"nested_review": effect}
        key = turn.call_key(step, call["id"])
        if key not in turn.effects:
            await turn.add_call(
                "effect.started", step, call["id"], call_id=call["id"], proof=proof,
                before_insert=lambda db: turn.check_spend(ledger, spend, db=db),
            )
        elif turn.effects[key].get("proof") != proof:
            raise UnsettledTurn("contract_changed", "The nested review invocation changed")

        async def observe():
            return await asyncio.to_thread(
                recorded_swarm_result, worker.journal, worker.workspace, worker.parent, effect,
            )

        checks = call["arguments"].get("member_required_findings")
        admitted, sealed = await observe()
        if sealed is not None:
            return nested_review_feedback(sealed, checks)
        readers, targets = await asyncio.to_thread(nested_reader_grant, worker, effect["root_batch"])
        if not admitted and targets is not None:
            arguments = call["arguments"]
            try:
                reads = validate_foreground_reads(arguments.get("member_required_reads"), len(arguments["items"]))
                require_nested_read_targets(reads, targets)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
        swarm = LocalSwarm(self.plugin._parent_dispatcher, self.plugin, journal=worker.journal, worker_capture=worker.capture)
        swarm.set_enabled(
            True, budget_id=worker.budget, routes=[worker.route.grant], guarded_streams=True,
            allow_peers=worker.nested_peers is not None,
            peer_group=worker.nested_peer_group,
            review_readers=readers,
        )
        swarm.nested_peer_wakes = worker.nested_peer_wakes
        if admitted:
            if result := await swarm.reconcile_recorded_parent(effect):
                return nested_review_feedback(result, checks)
            outcome = await swarm.resume(effect["batch"], nested_effect=effect, retry_unknown=worker.retry_unknown)
        else:
            outcome = await swarm.run(
                **call["arguments"], _parent_effect=effect, _delegating_worker=worker,
                _delegated_system=turn.opened["system_prompt"],
            )
        admitted, sealed = await observe()
        if sealed is not None:
            return nested_review_feedback(sealed, checks)
        if not admitted:
            return outcome
        raise UnsettledTurn("swarm_pending", f"Nested review {effect['batch']} has unsettled child requests")
