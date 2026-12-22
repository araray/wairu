# src/wairu/sessions/tool_dispatch.py
"""
Tool Dispatch — Bridges wairu plugin tools to LLMCore tool-calling.

Provides the ReAct-style tool execution loop that was missing from the
original autonomous session implementation.  Converts wairu
``ToolDefinition`` objects to ``llmcore.models.Tool`` objects, detects
tool-call responses from the LLM, executes tool handlers (with
HITL approval for ``requires_approval=True`` tools), and feeds results
back to the LLM for continued reasoning.

Tools reach the dispatcher over the unified tool bus (PR-1): a direct
``tools`` list of ``ToolDefinition`` objects (legacy path, unchanged)
and/or any number of :class:`~wairu.plugins.sources.ToolSource` objects
(plugin registry, MCP servers, grimoire runes, subagents, ...), all with
identical ``risk_level`` / ``requires_approval`` semantics.

Architecture::

    ┌──────────────┐   tools=  ┌──────────┐
    │ Autonomous   │──────────→│ LLMCore  │
    │  Session     │           │ .chat()  │
    │              │←──────────│          │
    │              │  str +    └──────────┘
    │              │  raw_resp
    │              │
    │ToolDispatcher│──execute──→ PluginTool.handler()
    │              │←──result──
    │              │
    │              │──follow-up→ LLMCore.chat()
    └──────────────┘

This module intentionally keeps the AutonomousSession clean by
encapsulating all tool-related logic here.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sqlite3
import time
import uuid
from collections.abc import Iterable
from contextlib import aclosing, contextmanager, nullcontext

from wairu.sessions.stream_idle import DEFAULT_STREAM_IDLE_SECONDS
from wairu.sessions.context_retry_evidence import record_context_rejection
from wairu.sessions.pool_input import coding_opening_version, configured_pool_input_limit, native_input_limit_options
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import partial, wraps
from hashlib import sha256
from itertools import chain, groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Optional

if TYPE_CHECKING:
    from grimoire.models import SkillDoc

    from wairu.plugins.sources import ToolSource
    from wairu.plugins.swarm import LocalSwarm
    from wairu.repl.provider_attempt import LastProviderAttempt
    from wairu.sessions.hooks import HookRunner
    from wairu.sessions.moderation import ModerationGuard
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.undo import UndoManager

from wairu.agent_skills import SKILL_TOOL, AgentSkills
from wairu.credentials import DetachedReviewCredentialsError
from wairu.plugins.council_consult import COUNCIL_CONSULT_TOOL, LocalCouncilConsult
from wairu.sessions.private_council import council_effect, recorded_council_result
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE, compact_line_feedback
from wairu.plugins.mcp_bridge import MCPCallUnconfirmed, MCPToolSource, MCPToolUnavailable, observe_mcp_progress
from wairu.plugins.patch_files import MAX_BYTES as MAX_UNDO_IMAGE_BYTES
from wairu.plugins.patch_files import (
    PatchAnchorMismatch, PatchRevisionRequired, PatchSourceRevisions, guard_directory_retry, guard_file_install,
    observe_file_publication, observe_write_images,
)
from wairu.plugins.text_edits import REVISIONED_TEXT_FEEDBACK, StaleProposalRevision, ambiguous_replacement_error
from wairu.plugins.workspace import WORKSPACE_PATH_PREFIX, read_path_hint_scope
from wairu.sessions import correlation
from wairu.sessions.coding_receipts import (
    EDITOR_HANDOFF_DIFF_LIMIT,
    GRIMOIRE_SKILLDOC_PROFILE,
    OUTPUT_READER_TOOL,
    SAVED_EDIT_DIFF_LIMIT,
    WORKER_RECHECKED_READS,
    WORKER_REPEATABLE_READS,
    CodingReceipts,
    RecordedOutputReader,
    RecordedOutputUnavailable,
    ResponseReserveOverflow,
    SavedAnswerNeedsReview,
    UnsettledTurn,
    editor_handoff_result,
    history_receipt,
    local_edit,
    reconcile_edit,
    request_fingerprint,
    saved_history,
)
from wairu.sessions.context_observation import context_observation, read_live_context
from wairu.sessions.file_effect import FileEffectAdmission
from wairu.sessions.context_window import (
    ContextWindowPolicy,
    HistoryTurn,
    build_history_window,
    count_text_tokens,
    elision_marker,
)
from wairu.sessions.deferred_tools import (
    EAGER_CODING_TOOLS, FEEDBACK_TOOL_COMPACTION, FIND_TOOLS, REQUEST_TOOL_COMPACTION,
    DeferredTools, compact_tool_descriptions, is_deferred_tool_search, tool_schema_budget_from_config,
)
from wairu.sessions.saved_commands import (
    SAVED_COMMAND_TOOL, SavedCommandReader, saved_commands_enabled, shell_evidence_allowed, shell_receipt_allowed,
)
from wairu.sessions.saved_text_reads import (
    MAX_SAVED_TEXT_READS, SAVED_TEXT_READ_TOOL, SavedTextReader,
    has_saved_text_selector, offloaded_file_feedback, searchable_file_feedback,
    retains_whole_file_source, saved_batch_reads_enabled, saved_grep_reads_enabled, saved_numbered_reads_enabled,
    saved_text_reads_enabled,
    saved_text_root, worker_saved_batch_reads_enabled, worker_saved_text_enabled,
    saved_text_tool_definition,
)
from wairu.sessions.editor_edit import EDITOR_EDIT_CONFLICT, prepare_editor_apply
from wairu.sessions.editor_line_reader import (
    EDITOR_READER_VERSION,
    READ_EDITOR_TOOL,
    EditorLineReader,
    is_editor_line_reader,
)
from wairu.sessions.hooks import HookRunner, check_pre_tool_hook, observe_post_tool_hook
from wairu.sessions.mcp_output import (
    MCP_OUTPUT_VERSION, READ_MCP_OUTPUT, RecordedMCPOutputReader, compact_mcp_feedback, retain_mcp_output,
)
from wairu.sessions.coding_pool import CodingPool, checked_destination
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, contract_bytes, contract_digest
from wairu.sessions.journal import keep_coding_journal_open_from_config as keep_coding_journal_open_from_config
from wairu.sessions.research_recovery import (
    RESEARCH_CLAIM_RECOVERED,
    RESEARCH_JOB_RECOVERED,
    RESEARCH_RECOVERABLE_TOOLS,
    bind_research_job,
)
from wairu.sessions.live_response import (
    live_response_supported,
    publish_live_response,
    publish_mcp_progress,
    record_live_text,
)
from wairu.sessions.batch_patch import PATCH_FILES, PATCH_OBSERVED, BatchPatch, bound_patch, patch_execution_proof
from wairu.sessions.managed_jobs import (
    MANAGED_ADOPTED,
    MANAGED_ARTIFACT_TOOLS,
    MANAGED_JOB_READS,
    MANAGED_JOB_TOOLS,
    MANAGED_SOURCE_READ,
    START_MANAGED_JOB,
    ManagedJobError,
    review_arguments,
)
from wairu.sessions.mutation_preview import (
    MUTATING_FILE_TOOLS,
    MutationPreview,
    bind_mutation_revision,
    compute_mutation_preview,
    edit_rejection_feedback,
    edit_rejection_reads,
    literal_replacement_diff,
    matches_mutation_revision,
    mutation_preview_is_current,
    mutation_target_path,
)
from wairu.sessions.process_jobs import (
    JOB_START_TOOLS,
    JOB_WAIT_TOOLS,
    MAX_JOB_WAIT_SECONDS,
    COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES,
    FOREGROUND_SWARM_RESULT_SOURCES,
    GROUPED_COUNCIL_ARCHIVE_SOURCES,
    PAGED_SWARM_RESULT_SOURCES,
    PROPOSE_COUNCIL_READS,
    ProcessJobs,
    READ_SWARM_RESULT,
    START_CODE_INDEX,
    START_JOB,
    START_TERMINAL,
    STEER_SWARM,
    SWARM_JOB_APPROVAL_TOOLS,
    SWARM_JOB_START_TOOLS,
    SWARM_REVIEW_TOOLS,
    SWARM_ARCHIVE_READERS,
    SWARM_REVIEW_RECONCILED,
    TERMINAL_ADOPTED,
    TERMINAL_CONTROL_ADOPTED,
    TERMINAL_CONTROL_TOOLS,
    TERMINAL_TOOLS,
    WAIT_SWARM,
    recorded_job_id,
    terminal_control_proof,
    terminal_control_result,
    valid_job_wait_seconds,
)
from wairu.sessions.provider_replay import differing_replay_parts, replay_change_labels, replay_parts
from wairu.sessions.required_edits import LAST_EDIT_WHOLE_FILE_READS, observes_verifier_edits, verifier_edit_plan
from wairu.sessions.resilience import RetryPolicy, retry_call
from wairu.sessions.response_schema import OUTPUT_LIMIT_REASON, OUTPUT_LIMIT_REPAIR_GUIDANCE, AnswerCheck, ResponseSchema
from wairu.sessions.spending import (
    BUDGET_ADMISSION_BUSY, BudgetGuard, check_coding_throttle_hold, coding_charge_options,
    openrouter_accounting_scope, require_guarded_chat,
)
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
from wairu.sessions.swarm_inbox import QueuedInstructionWithdrawn, SteeringError, WorkerInbox
from wairu.sessions.swarm_job_notices import notice_tip, review_notice_guidance, select_review_notices
from wairu.sessions.swarm_parent import (
    SWARM_BATCH_LIMIT_MESSAGE,
    coding_swarm_batch_usage,
    recorded_swarm_result,
    swarm_effect,
)
from wairu.sessions.swarm_peers import PeerMessenger
from wairu.sessions.swarm_task_proposals import lead_tools, record_lead_call
from wairu.sessions.swarm_tasks import BOARD_TOOLS, record_board_call
from wairu.sessions.swarm_reads import (
    confirm_reads,
    prepare_reads,
    verify_buffered_feedback,
    verify_resumed_worktree_feedback,
    verify_worktree_feedback,
)
from wairu.sessions.swarm_streams import (
    FOCUSED_EDIT_REMINDER,
    FOCUSED_EDIT_REMINDER_PROMPT,
    PEER_GUIDANCE,
    STEERING_GUIDANCE,
    RecordedWorkerTurn,
    matches_refreshed_patch,
)
from wairu.sessions.swarm_routes import (
    MemberRoute, RouteEvidenceError, read_member_route, verify_worker_efforts, worker_replay_config,
)
from wairu.sessions.swarm_scheduling import MemberSchedule, worker_dispatch_refusal
from wairu.sessions.source_read_advice import (
    CAT_ADVICE_VERSION,
    SED_GREP_ADVICE_VERSION,
    SOURCE_READ_ADVICE_VERSION,
    SOURCE_READ_SUGGESTED,
    shell_workspace_feedback,
    source_read_calls,
)
from wairu.sessions.shell_grants import ShellGrantExpired, require_current_shell_grant
from wairu.spec_scope import (
    scoped_spec_turn,
    spec_call_error,
    spec_tool_allowed,
    spec_tool_definition,
    spec_workflow_revision_error,
)
from wairu.sessions.tool_artifacts import (
    MODEL_SPILL_MINIMUM,
    ShellOutputSpill,
    WorkspaceOutputQuota,
    read_artifact,
)
from wairu.sessions.tool_outcomes import (
    SWARM_BATCH_LIMIT_CODE,
    RESEARCH_EVIDENCE_FEEDBACK,
    format_research_evidence,
    BRIEF_ENUM_ARGUMENT_REPAIR,
    CAPTURED_TEST_COUNTS_POLICIES,
    COMPACT_RANGE_FEEDBACK_POLICIES,
    COMPILER_ERROR_LOCATIONS_POLICIES,
    DEFAULT_TOOL_ROUNDS,
    EMPTY_SYNTHESIS_NOTICE,
    EXCLUSIVE_TOOL_REPAIR_POLICIES,
    EXPLICIT_EDIT_REPLACEMENT_POLICIES,
    FLAT_TOOL_REPAIR_POLICIES,
    FOREGROUND_OUTPUT_ARTIFACT_POLICIES,
    EDIT_ANCHOR_MISMATCH,
    FOCUSED_ANCHOR_READ,
    BATCH_PATCH_REVISION_POLICIES,
    FOCUSED_PATCH_REVISION_POLICIES,
    FOCUSED_REVISION_READ,
    HOST_TOOL_REJECTION,
    HOST_TOOL_VALIDATION_POLICY,
    NAMED_EDIT_FIELDS_POLICIES,
    OUTPUT_LIMIT_REDRAFT_POLICIES,
    ObservedToolArguments,
    PYTEST_COLLECTION_FAILURE_POLICY, PYTEST_FAILURE_DETAILS_POLICIES, PYTEST_TARGET_FAILURE_POLICY,
    REPEATED_TOOL_FAILURE_POLICIES,
    RETAINED_PYTEST_COLLECTION_FAILURE_POLICY,
    SHELL_TEST_FEEDBACK_POLICIES,
    SHELL_TEST_RETRY_POLICIES,
    SHELL_WORKSPACE_FEEDBACK_POLICIES,
    SHELL_WORKSPACE_PATH_POLICIES,
    SOURCE_RANGE_OUTCOME_POLICIES,
    SYMBOL_SUGGESTION_POLICIES,
    TOOL_APPROVAL_PENDING,
    TOOL_DIAGNOSIS_POLICIES,
    TOOL_SCHEMA_BOUND_RULES,
    TOOL_SCHEMA_STRING_RULES,
    TOOL_SCHEMA_FIELD_POLICIES,
    TOOL_POLICY_BINDING_POLICIES,
    TOOL_SCHEMA_POLICIES,
    TOOL_LIMIT_SYNTHESIS,
    TOOL_LIMIT_SYNTHESIS_POLICIES,
    TOOL_LIMIT_SYNTHESIS_POLICY,
    TOOL_MIXED_STALLED,
    TOOL_REJECTED,
    TOOL_STALLED,
    TOOL_STALL_CONTINUATIONS,
    TOOL_SYNTHESIS_EMPTY,
    TRUNCATED_TOOL_RETRY_PROMPT,
    TYPED_HOST_TOOL_VALIDATION_POLICY,
    WORKSPACE_PATH_POLICIES,
    allow_tool_proposal_repair,
    compact_search_feedback,
    cycle_round,
    empty_tool_synthesis,
    failed_tool_round,
    final_redraft_prompt,
    format_nested_tool_argument_contract,
    format_tool_argument_contract,
    format_tool_proposal_issue,
    local_read_round,
    mixed_failed_tool_round,
    output_limited_answer,
    repeated_failure_cycle,
    repeated_local_reads,
    shell_activity_details,
    shell_detached,
    source_range_summary,
    stalled_tool_response,
    worker_synthesis_signal,
    successful_shell_feedback,
    tool_effect_ok,
    tool_error_summary,
    tool_failure,
    shell_test_summary_policy,
    tool_outcome_ok,
    valid_local_text_result,
    valid_tool_proposal_issue,
)
from wairu.sessions.tool_routes import (
    ToolRoute,
    capture_provider_tool_usage,
    provider_tool_budgeted,
    provider_tool_problem,
    provider_tool_scope,
)
from wairu.sessions.tower_findings import (
    FINDING_INBOX,
    FINDING_TOOL,
    PLAN_FINDINGS,
    allows_findings,
    file_finding,
    read_inbox,
    read_plan_findings,
)
from wairu.sessions.tower_surveys import record_survey_call, survey_tools
from wairu.sessions.turn_cancellation import CancellationQueued
from wairu.sessions.turn_pausing import HeadlessPauseQueued, require_effect_continuation, require_no_pause
from wairu.sessions.turn_steering import (
    CONTINUE_STEERED_TURN,
    MAX_GUIDANCE_BYTES,
    MAX_STEERS_PER_TURN,
    SteeringAdvanced,
    bind_steering,
    has_queued_steering,
    queued_steering,
    with_steering_guidance,
)
from wairu.sessions.usage import UsageRoute, UsageTally, WorkerSpendLimit, WorkerSpendStopped, estimate_usage_cost
from wairu.sessions.user_questions import (
    BACKGROUND_QUESTION_TOOL,
    QUESTION_FORM_TOOL,
    QUESTION_TOOL,
    question_spec,
    recorded_question_tools,
    wait_for_question,
)

try:
    from llmcore.exceptions import RequiredFeedbackOverflow
except ImportError:
    RequiredFeedbackOverflow = ()  # type: ignore[assignment,misc]

try:
    from llmcore.exceptions import RequiredContextOverflow
except ImportError:
    RequiredContextOverflow = RequiredFeedbackOverflow  # type: ignore[misc,assignment]

logger = logging.getLogger(__name__)
_PARALLEL_FILE_READ_LIMIT = 4

# Tool handlers are NOT retried unless the caller explicitly opts in with a
# policy (R-1 hardening): a handler that raised after producing a side effect
# (e.g. a POST whose response timed out) must not be silently re-executed.
_NO_RETRY_POLICY = RetryPolicy(max_attempts=1)

# Async callback that decides whether a ``requires_approval`` tool may run.
# Returns True to execute now, False to defer/deny.  Callbacks may declare a
# third positional parameter to additionally receive an
# :class:`ApprovalContext` (F3 diff previews); two-parameter callbacks keep
# working unchanged — the dispatcher inspects the signature and only passes
# the context when the callback can accept it.
ApprovalCallback = Callable[..., Awaitable[bool]]

# Called with each text delta of a streamed response (F2).  May be sync or
# async; return values are ignored (awaited when awaitable).
TokenCallback = Callable[[str], Any]

# Called as tool calls move through the dispatcher (F2 activity lines):
# ``(tool_name, arguments, status)`` with status one of ``"start"``,
# ``"success"``, ``"error"``, ``"denied"``.  Sync or async.
ToolActivityCallback = Callable[[str, dict[str, Any], str], Any]

def default_tool_results_continuation() -> str:
    """The default (autonomous/fly) tool-results continuation instruction.

    Rendered from the ``wairu/fly/continuation_tool_results`` spell of the
    bundled pack with the control tokens from :mod:`wairu.sessions.signals`
    (W2 — the old ``TOOL_RESULTS_CONTINUATION`` constant is retired).  Used
    when a dispatcher is constructed without an explicit
    ``continuation_instruction``; session surfaces pass their own render
    (which honors a user overlay).
    """
    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.sessions import signals

    return bundled_runtime().render(
        "wairu/fly/continuation_tool_results",
        goal_complete_token=signals.GOAL_COMPLETE,
        needs_escalation_token=signals.NEEDS_ESCALATION,
    )

#: F7: error returned when a tool call is blocked by the active persona's
#: tool allowlist.  Enforced at EXECUTION (not just advertisement): the tool
#: is hidden from the advertised list, but a model that calls it anyway
#: (hallucination, replayed history) is stopped here with this typed error.
TOOL_NOT_ALLOWED_ERROR = "Tool {name!r} is not permitted by the active persona"
APPROVAL_REQUIRED_ERROR = "Tool execution denied — awaiting user approval"
DEFERRED_APPROVAL_MESSAGE = "Execution awaits the operator's approval of this exact call."
OPERATOR_DENIED_ERROR = "The operator denied this tool invocation"


def _mutation_succeeded(exec_result: dict[str, Any]) -> bool:
    """Whether a mutating tool execution actually changed its target file.

    ``execute_tool`` reports ``success=True`` whenever the handler returned
    without raising — but the file tools signal their own failures by
    RETURNING an ``{"error": ...}`` payload (e.g. ``old_string`` not found)
    or, for ``edit_file``, ``applied == 0`` — in which case nothing was
    written.
    """
    if not exec_result.get("success"):
        return False
    result = exec_result.get("result")
    if not isinstance(result, dict):
        return True
    if "error" in result:
        return False
    return result.get("applied") != 0


def _render_model_output(response_text: str, tool_calls: list[dict[str, Any]]) -> str:
    """Render the model's output of one round for moderation (SF-1).

    Combines the assistant's visible text with a compact rendering of the
    tool calls it wants to make (``name(json-args)``), so post-flight
    moderation still has content to classify even when the assistant message
    is empty (a pure tool-call response) — the tool call and its arguments
    ARE the actionable output being gated.
    """
    parts: list[str] = []
    if response_text and response_text.strip():
        parts.append(response_text)
    for call in tool_calls:
        name = str(call.get("name", ""))
        try:
            args = json.dumps(call.get("arguments", {}), default=str, sort_keys=True)
        except (TypeError, ValueError):
            args = str(call.get("arguments", {}))
        parts.append(f"{name}({args})")
    return "\n".join(parts)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Whether ``fn`` explicitly declares a parameter called ``name``.

    ``**kwargs`` catch-alls do NOT count — a pre-R-2 llmcore ``chat`` accepts
    arbitrary ``**provider_kwargs`` and would silently swallow an
    ``extra_messages`` keyword it does not understand.  Callables whose
    signature cannot be inspected (plain mock doubles) also return ``False``
    — the safe fallback is the legacy text path.
    """
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters


def supports_request_guidance(client) -> bool:
    """Check that both chat entry points accept per-request instructions."""
    with_usage = getattr(client, "chat_with_usage", None)
    return _accepts_kwarg(getattr(client, "chat", None), "request_guidance") and (
        with_usage is None or _accepts_kwarg(with_usage, "request_guidance")
    )


def supports_retry_read_timeout(client, instance) -> bool:
    from llmcore.exceptions import ConfigError

    if not instance or not all(_accepts_kwarg(getattr(client, name, None), "http_read_timeout")
                               for name in ("chat", "chat_with_usage")):
        return False
    try:
        return getattr(client.get_provider(instance), "supports_chat_read_timeout", False) is True
    except (ConfigError, ValueError):
        return False


def _usage_method(client):
    # A dynamic attribute alone cannot establish a dispatch capability.
    if inspect.getattr_static(client, "chat_with_usage", None) is None:
        return None
    method = client.chat_with_usage
    return method if callable(method) else None


def _supports_chat_field(client, field: str) -> bool:
    with_usage = _usage_method(client)
    return _accepts_kwarg(getattr(client, "chat", None), field) and (
        with_usage is None or _accepts_kwarg(with_usage, field)
    )


def recorded_response_token_reserve(client, output_limit, protocol, *, default_reserve=None):
    """Choose the context reserve before admitting a capped direct turn."""
    if output_limit is None:
        return None
    enabled = (protocol or {}).get("reserve_output_context", True)
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.reserve_output_context must be a boolean")
    default = default_reserve if default_reserve is not None else getattr(client, "default_response_token_reserve", None)
    if enabled and type(default) is int and _supports_chat_field(client, "response_token_reserve"):
        return max(output_limit, default)
    return None


def native_tool_feedback_supported(client, mode: str = "auto") -> bool:
    """Check that the client can carry native call and result messages."""
    if mode in ("off", "legacy"):
        return False
    try:
        from llmcore.models import Message
    except Exception:
        return False
    fields = getattr(Message, "model_fields", None)
    if isinstance(fields, dict):
        if "tool_call_id" not in fields or "tool_calls" not in fields:
            return False
    elif not (hasattr(Message, "tool_call_id") and hasattr(Message, "tool_calls")):
        return False
    chat = getattr(client, "chat", None)
    with_usage = _usage_method(client)
    return _accepts_kwarg(chat, "extra_messages") and (
        with_usage is None or _accepts_kwarg(with_usage, "extra_messages")
    )


def coding_loop_from_config(section: Any, *, schema_budget: int | None = None) -> bool:
    """Enable dependent tool rounds for the coding loop or a configured schema budget."""
    return (isinstance(section, dict) and section.get("tool_loop") == "coding"
            or bool(tool_schema_budget_from_config(section, override=schema_budget)))


def tool_role_mode_from_config(section: Any) -> str:
    """Select native when available, flattened coding feedback, or legacy text."""
    if not isinstance(section, dict):
        return "auto"
    value = str(section.get("tool_role", "auto")).strip().lower()
    if value in ("auto", "off", "legacy"):
        return value
    logger.warning("[wairu.protocol] tool_role=%r not recognized — using 'auto'", value)
    return "auto"


def stream_text_from_config(section: Any) -> bool:
    value = section.get("stream_text", True) if isinstance(section, dict) else True
    if type(value) is not bool:
        raise ValueError("Set wairu.protocol.stream_text to true or false")
    return value


def _callback_accepts_context(callback: Callable[..., Any]) -> bool:
    """Whether an approval callback can take the third ``context`` argument.

    True for callables declaring at least three positional parameters or a
    ``*args`` catch-all; false for legacy two-parameter callbacks and
    whenever the signature cannot be inspected (safe fallback).
    """
    try:
        parameters = inspect.signature(callback).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in parameters:
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 3


def convert_tools_to_llmcore(
    tool_definitions: list[Any],
) -> list[Any]:
    """Convert wairu ``ToolDefinition`` objects to ``llmcore.models.Tool``.

    Performs a lazy import of ``llmcore.models.Tool`` to avoid hard
    coupling at module level.

    Args:
        tool_definitions: List of
            :class:`~wairu.plugins.base.ToolDefinition` objects.

    Returns:
        List of ``llmcore.models.Tool`` objects suitable for passing
        to ``LLMCore.chat(tools=...)``.
    """
    from llmcore.models import Tool

    return [
        Tool(name=tool.name, description=tool.description, parameters=tool_argument_schema(tool))
        for tool in tool_definitions
    ]


def tool_argument_schema(tool: Any) -> dict[str, Any]:
    """Build the argument schema used in the provider's tool declaration."""
    schema = _parameters_to_json_schema(tool.parameters)
    handler = getattr(tool, "handler", None)
    if hasattr(handler, "_tool_definition") and inspect.ismethod(handler):
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(handler).parameters.values()):
            schema.setdefault("additionalProperties", False)
    return schema


def _catalog_before_tail_reads(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import FORWARD_LINE_READER_DESCRIPTION, FilesPlugin

    catalog = []
    for td in definitions:
        if (
            td.name == "read_file_lines"
            and getattr(getattr(td, "handler", None), "__func__", None) is FilesPlugin.read_file_lines
            and td.description == FilesPlugin.read_file_lines._tool_definition.description
            and isinstance(td.parameters, dict)
            and td.parameters.get("tail_lines") == {"type": "integer", "default": 0}
        ):
            td = replace(
                td, description=FORWARD_LINE_READER_DESCRIPTION,
                parameters={k: v for k, v in td.parameters.items() if k != "tail_lines"},
            )
        catalog.append(td)
    return catalog


def _catalog_before_character_cap(definitions: list[Any]) -> list[Any]:
    """Reconstruct the revision-aware reader shipped without a per-call cap."""
    from wairu.plugins.builtin.files import FORWARD_LINE_READER_DESCRIPTION, REVISION_LINE_READER_DESCRIPTION, FilesPlugin

    catalog = []
    for td in _catalog_before_tail_reads(definitions):
        if (
            td.name == "read_file_lines"
            and getattr(getattr(td, "handler", None), "__func__", None) is FilesPlugin.read_file_lines
            and td.description == FORWARD_LINE_READER_DESCRIPTION
            and isinstance(td.parameters, dict)
            and td.parameters.get("max_chars") == {"type": "integer", "default": 0}
        ):
            td = replace(
                td, description=REVISION_LINE_READER_DESCRIPTION,
                parameters={k: v for k, v in td.parameters.items() if k != "max_chars"},
            )
        catalog.append(td)
    return catalog


def _catalog_before_column_reads(definitions: list[Any]) -> list[Any]:
    """Reconstruct the reader shipped before revision and column arguments."""
    from wairu.plugins.builtin.files import REVISION_LINE_READER_DESCRIPTION, FilesPlugin

    catalog = []
    for td in _catalog_before_character_cap(definitions):
        if (
            td.name == "read_file_lines"
            and getattr(getattr(td, "handler", None), "__func__", None) is FilesPlugin.read_file_lines
            and td.description == REVISION_LINE_READER_DESCRIPTION
            and isinstance(td.parameters, dict)
            and td.parameters.get("column_offset") == {"type": "integer", "default": 0}
            and td.parameters.get("expected_revision") == {"type": "string", "default": ""}
        ):
            td = replace(
                td,
                description=(
                    "Read a text file with optional line offset and limit. Returns lines numbered "
                    "from 1. Use offset/limit to paginate large files instead of reading the whole file at once."
                ),
                parameters={
                    k: v for k, v in td.parameters.items()
                    if k not in {"column_offset", "expected_revision"}
                },
            )
        catalog.append(td)
    return catalog


def _catalog_before_search_pages(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import (
        PRE_IGNORE_GLOB_DESCRIPTION,
        PRE_IGNORE_GREP_DESCRIPTION,
        PRE_PAGE_GLOB_DESCRIPTION,
        PRE_PAGE_GREP_DESCRIPTION,
        FilesPlugin,
    )

    prior = {
        "glob": (FilesPlugin.glob, PRE_IGNORE_GLOB_DESCRIPTION, PRE_PAGE_GLOB_DESCRIPTION, {"cursor", "max_results"}),
        "grep": (FilesPlugin.grep, PRE_IGNORE_GREP_DESCRIPTION, PRE_PAGE_GREP_DESCRIPTION, {"cursor"}),
    }
    catalog = []
    for td in _catalog_before_search_ignores(definitions):
        if td.name in prior:
            handler, paged_description, description, added = prior[td.name]
            if (
                getattr(getattr(td, "handler", None), "__func__", None) is handler
                and td.description == paged_description
                and isinstance(td.parameters, dict)
                and td.parameters.get("cursor") == {"type": "string", "default": ""}
            ):
                td = replace(td, description=description, parameters={
                    key: value for key, value in td.parameters.items() if key not in added
                })
        catalog.append(td)
    return catalog


def _catalog_before_search_ignores(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import (
        FILE_GLOB_DESCRIPTION,
        FLAT_GREP_DESCRIPTION,
        PRE_IGNORE_GLOB_DESCRIPTION,
        PRE_IGNORE_GREP_DESCRIPTION,
        FilesPlugin,
    )

    prior = {
        "glob": (FilesPlugin.glob, FILE_GLOB_DESCRIPTION, PRE_IGNORE_GLOB_DESCRIPTION),
        "grep": (FilesPlugin.grep, FLAT_GREP_DESCRIPTION, PRE_IGNORE_GREP_DESCRIPTION),
    }
    catalog = []
    for td in _catalog_before_grouped_grep(definitions):
        if td.name in prior:
            handler, current, description = prior[td.name]
            if (
                getattr(getattr(td, "handler", None), "__func__", None) is handler
                and td.description == current
                and isinstance(td.parameters, dict)
                and td.parameters.get("include_ignored") == {"type": "boolean", "default": True}
            ):
                td = replace(td, description=description, parameters={
                    key: value for key, value in td.parameters.items() if key != "include_ignored"
                })
        catalog.append(td)
    return catalog


def _catalog_before_grouped_grep(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import FLAT_GREP_DESCRIPTION, PRE_CONTEXT_GREP_DESCRIPTION, FilesPlugin

    catalog = []
    for td in _catalog_before_grouped_grep_default(definitions):
        if (
            td.name == "grep"
            and getattr(getattr(td, "handler", None), "__func__", None) is FilesPlugin.grep
            and td.description == PRE_CONTEXT_GREP_DESCRIPTION
            and isinstance(td.parameters, dict)
            and td.parameters.get("view") == FilesPlugin.grep._tool_definition.parameters["view"]
        ):
            td = replace(td, description=FLAT_GREP_DESCRIPTION, parameters={
                key: value for key, value in td.parameters.items() if key != "view"
            })
        catalog.append(td)
    return catalog


def _is_builtin_grep(tool) -> bool:
    return getattr(tool, "name", None) == "grep" and _is_builtin_lexical_search(tool)


def _is_builtin_lexical_search(tool) -> bool:
    name = getattr(tool, "name", None)
    if name not in ("glob", "grep"):
        return False
    from wairu.plugins.builtin.files import FilesPlugin

    handler = getattr(tool, "handler", None)
    return (type(getattr(handler, "__self__", None)) is FilesPlugin
            and getattr(handler, "__func__", None) is getattr(FilesPlugin, name))


def _with_dependency_filter_default(tool):
    if not _is_builtin_lexical_search(tool) or "include_dependencies" not in tool.parameters:
        return tool
    return replace(tool, parameters={
        **tool.parameters, "include_dependencies": {
            **tool.parameters["include_dependencies"], "default": False,
            "description": "Include installed dependency and cache trees in recursive discovery. Omit for source discovery.",
        },
    })


def _catalog_before_dependency_filter(definitions: list[Any]) -> list[Any]:
    return [
        replace(td, parameters={key: value for key, value in td.parameters.items() if key != "include_dependencies"})
        if _is_builtin_lexical_search(td) and "include_dependencies" in td.parameters else td
        for td in definitions
    ]


def _catalog_before_grep_context(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import GREP_CONTEXT_HELP

    return [
        replace(td, description=td.description.removesuffix(GREP_CONTEXT_HELP), parameters={
            name: schema for name, schema in td.parameters.items() if name not in {"before", "after"}
        }) if _is_builtin_grep(td) and td.description.endswith(GREP_CONTEXT_HELP) else td
        for td in definitions
    ]


def _with_grouped_grep_default(tool):
    if not _is_builtin_grep(tool):
        return tool
    from wairu.plugins.builtin.files import (
        AGENT_GREP_DESCRIPTION,
        GREP_CONTEXT_HELP,
        PRE_CONTEXT_GREP_DESCRIPTION,
        FilesPlugin,
    )

    stock = FilesPlugin.grep._tool_definition
    if (tool.description not in (stock.description, PRE_CONTEXT_GREP_DESCRIPTION)
            or tool.parameters.get("view") != stock.parameters["view"]):
        return tool
    suffix = GREP_CONTEXT_HELP if tool.description == stock.description else ""
    return replace(tool, description=AGENT_GREP_DESCRIPTION + suffix, parameters={
        **tool.parameters, "view": {
            **tool.parameters["view"], "default": "grouped",
            "description": "Omit for grouped results with exact read coordinates. Select lines for flat output.",
        },
    })


def _catalog_before_grouped_grep_default(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import AGENT_GREP_DESCRIPTION, PRE_CONTEXT_GREP_DESCRIPTION, FilesPlugin

    return [
        replace(td, description=PRE_CONTEXT_GREP_DESCRIPTION, parameters={
            **td.parameters, "view": FilesPlugin.grep._tool_definition.parameters["view"],
        }) if _is_builtin_grep(td) and td.description == AGENT_GREP_DESCRIPTION else td
        for td in _catalog_before_dependency_filter(_catalog_before_grep_context(definitions))
    ]


def _with_atomic_edit_default(tool):
    if tool.name != "edit_file" or not local_edit(tool) or "atomic" not in tool.parameters:
        return tool
    return replace(tool, parameters={
        **tool.parameters, "atomic": {
            "type": "boolean", "default": True, "enum": [True],
            "description": "Apply every replacement or leave the file unchanged. This is the default.",
        },
    })


def _catalog_before_atomic_edits(definitions: list[Any]) -> list[Any]:
    return [
        replace(td, parameters={key: value for key, value in td.parameters.items() if key != "atomic"})
        if td.name == "edit_file" and local_edit(td) and "atomic" in td.parameters else td
        for td in definitions
    ]


def _with_named_edit_fields(tool, *, explicit_replacement=False):
    if tool.name != "edit_file" or not local_edit(tool):
        return tool
    replacement = {"type": "string", "description": "Replacement text. Use an empty string to delete."}
    required = ["old", "new"]
    if not explicit_replacement:
        replacement.update(default="", description="Replacement text. Omit or leave empty to delete.")
        required = ["old"]
    return replace(
        tool,
        description=(
            'Edit one file with ordered exact-text replacements. Supply path once at the top level and use old '
            'and new inside each edit. Each old string must match once when applied. For example, use '
            '{"path":"example.txt","edits":[{"old":"before","new":"after"}]}. '
            'Use an empty new string to delete the matched text.'
        ),
        parameters={
            **tool.parameters,
            "path": {**tool.parameters["path"], "description": "Path of the single target file, outside the edits array."},
            "edits": {
                **tool.parameters["edits"], "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "old": {"type": "string", "description": "Unique, nonempty text to find."},
                        "new": replacement,
                    },
                    "required": required,
                    "additionalProperties": {"type": "string"},
                },
            },
        },
    )


def _with_workspace_read_paths(tool):
    if not _foreground_file_read(tool):
        return tool
    description = "Relative paths start at the active workspace or assigned worktree. Omit the workspace folder name."
    if tool.name != "read_file_lines":
        description += ' Use "." to start at the workspace root.'
    parameters = {**tool.parameters, "path": {**tool.parameters["path"], "description": description}}
    if tool.name == "glob":
        parameters["pattern"] = {**parameters["pattern"], "description": "Glob relative to the selected path."}
    return replace(tool, parameters=parameters)


def _coding_builtin_defaults(tool, source, validation_policy):
    if source is None:
        tool = _with_atomic_edit_default(tool)
        if validation_policy in NAMED_EDIT_FIELDS_POLICIES:
            tool = _with_named_edit_fields(
                tool, explicit_replacement=validation_policy in EXPLICIT_EDIT_REPLACEMENT_POLICIES,
            )
        if validation_policy in WORKSPACE_PATH_POLICIES:
            tool = _with_workspace_read_paths(tool)
        if (validation_policy in SHELL_WORKSPACE_PATH_POLICIES and _is_builtin_shell(tool)
                and tool.execution_target != "remote"):
            tool = replace(tool, description=tool.description + " The command starts inside the active workspace. "
                           "Use paths relative to that directory without repeating the workspace folder name.")
    return _with_dependency_filter_default(_with_grouped_grep_default(tool))


def _bind_recovered_tool_definitions(entries, definitions):
    """Keep native execution on the same default as the recovered catalog."""
    restored = {id(td.handler): td for td in definitions
                if _is_builtin_lexical_search(td) or _is_builtin_range_reader(td) or _is_builtin_shell(td)
                or (td.name == "edit_file" and local_edit(td))}
    return [(restored.get(id(td.handler), td), source) for td, source in entries]


def _lexical_search_arguments(tool, arguments):
    if not _is_builtin_lexical_search(tool):
        return arguments
    if ("include_dependencies" not in arguments and not arguments.get("cursor")
            and tool.parameters.get("include_dependencies", {}).get("default") is False):
        arguments = {**arguments, "include_dependencies": False}
    if ("view" not in arguments and _is_builtin_grep(tool)
            and tool.parameters.get("view", {}).get("default") == "grouped"):
        return {**arguments, "view": "grouped"}
    return arguments


def _catalog_before_anchored_ranges(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import PRE_ANCHORED_RANGE_DESCRIPTION, file_range_parameters

    return [replace(td, description=PRE_ANCHORED_RANGE_DESCRIPTION, parameters=file_range_parameters(anchored=False))
            if _is_builtin_range_reader(td)
            and "anchor" in td.parameters.get("ranges", {}).get("items", {}).get("properties", {}) else td
            for td in definitions]


def _catalog_before_cpp_symbol_description(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import (
        CPP_PYTHON_SYMBOL_RANGE_DESCRIPTION,
        CPP_SYMBOL_RANGE_DESCRIPTION,
        ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION,
        SYMBOL_PROPERTY_DESCRIPTION,
        SYMBOL_RANGE_DESCRIPTION,
        file_range_parameters,
    )

    return [replace(td, description=SYMBOL_RANGE_DESCRIPTION,
                    parameters=file_range_parameters(symbol=True))
            if _is_builtin_range_reader(td) and td.description == CPP_PYTHON_SYMBOL_RANGE_DESCRIPTION
            else replace(td, description=ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION,
                         parameters=file_range_parameters(symbol=True, symbol_description=SYMBOL_PROPERTY_DESCRIPTION))
            if _is_builtin_range_reader(td) and td.description == CPP_SYMBOL_RANGE_DESCRIPTION
            else td
            for td in definitions]


def _catalog_before_ecmascript_symbol_description(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import (
        ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION,
        SYMBOL_RANGE_DESCRIPTION,
        file_range_parameters,
    )

    return [replace(td, description=SYMBOL_RANGE_DESCRIPTION, parameters=file_range_parameters(symbol=True))
            if _is_builtin_range_reader(td) and td.description == ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION else td
            for td in definitions]


def _catalog_before_symbol_description(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import PRE_SYMBOL_RANGE_GUIDANCE, SYMBOL_RANGE_DESCRIPTION

    return [replace(td, description=PRE_SYMBOL_RANGE_GUIDANCE)
            if _is_builtin_range_reader(td) and td.description == SYMBOL_RANGE_DESCRIPTION else td
            for td in definitions]


def _catalog_before_symbol_ranges(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import ANCHORED_RANGE_DESCRIPTION, file_range_parameters

    return [replace(td, description=ANCHORED_RANGE_DESCRIPTION, parameters=file_range_parameters())
            if _is_builtin_range_reader(td)
            and "symbol" in td.parameters.get("ranges", {}).get("items", {}).get("properties", {}) else td
            for td in definitions]


def _catalog_before_shell_output_tail(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.shell import PRE_OUTPUT_TAIL_SHELL_DESCRIPTION

    return [
        replace(td, description=PRE_OUTPUT_TAIL_SHELL_DESCRIPTION,
                parameters={name: schema for name, schema in td.parameters.items() if name != "output_tail_lines"})
        if _is_builtin_shell(td) and "output_tail_lines" in td.parameters else td
        for td in definitions
    ]


def _historical_local_tool_catalogs(definitions: list[Any]) -> Iterable[list[Any]]:
    yield from _historical_file_catalogs(definitions)
    old_shell = _catalog_before_shell_output_tail(definitions)
    if any(current is not old for current, old in zip(definitions, old_shell, strict=True)):
        yield old_shell
        yield from _historical_file_catalogs(old_shell)


def _historical_file_catalogs(definitions: list[Any]) -> Iterable[list[Any]]:
    shapes = [definitions]
    cpp_description = _catalog_before_cpp_symbol_description(definitions)
    if any(current is not old for current, old in zip(definitions, cpp_description, strict=True)):
        shapes.append(cpp_description)
        yield cpp_description
    ecmascript_description = _catalog_before_ecmascript_symbol_description(shapes[-1])
    if any(current is not old for current, old in zip(definitions, ecmascript_description, strict=True)):
        shapes.append(ecmascript_description)
        yield ecmascript_description
    symbol_description = _catalog_before_symbol_description(shapes[-1])
    if any(current is not old for current, old in zip(definitions, symbol_description, strict=True)):
        shapes.append(symbol_description)
        yield symbol_description
    anchored = _catalog_before_symbol_ranges(shapes[-1])
    if any(current is not old for current, old in zip(shapes[-1], anchored, strict=True)):
        yield anchored
        shapes.append(anchored)
    numbered = _catalog_before_anchored_ranges(shapes[-1])
    if any(current is not old for current, old in zip(shapes[-1], numbered, strict=True)):
        yield numbered
        shapes.append(numbered)
    for shape in shapes:
        old_edits = _catalog_before_atomic_edits(shape)
        yield from _historical_search_and_read_catalogs(shape)
        if any(current is not old for current, old in zip(shape, old_edits, strict=True)):
            yield old_edits
            yield from _historical_search_and_read_catalogs(old_edits)


def _catalog_before_glob_kind(definitions: list[Any]) -> list[Any]:
    from wairu.plugins.builtin.files import FILE_GLOB_DESCRIPTION

    return [
        replace(td, description=FILE_GLOB_DESCRIPTION, parameters={
            key: value for key, value in td.parameters.items() if key != "kind"
        }) if td.name == "glob" and _is_builtin_lexical_search(td) and "kind" in td.parameters else td
        for td in definitions
    ]


def _historical_search_and_read_catalogs(definitions: list[Any]) -> Iterable[list[Any]]:
    old_glob = _catalog_before_glob_kind(definitions)
    old_grep = _catalog_before_grep_context(old_glob)
    search_catalogs = (
        definitions, old_glob, old_grep, _catalog_before_dependency_filter(old_grep),
        _catalog_before_grouped_grep_default(old_glob), _catalog_before_grouped_grep(old_glob),
        _catalog_before_search_ignores(old_glob), _catalog_before_search_pages(old_glob),
    )
    for search_catalog in search_catalogs:
        if search_catalog is not definitions and all(
            current is old for current, old in zip(definitions, search_catalog, strict=True)
        ):
            continue
        if search_catalog is not definitions:
            yield search_catalog
        yield _catalog_before_tail_reads(search_catalog)
        yield _catalog_before_character_cap(search_catalog)
        yield _catalog_before_column_reads(search_catalog)


def _legacy_search_names(tools) -> set[str]:
    from wairu.plugins.builtin.files import PRE_PAGE_GLOB_DESCRIPTION, PRE_PAGE_GREP_DESCRIPTION

    descriptions = {"glob": PRE_PAGE_GLOB_DESCRIPTION, "grep": PRE_PAGE_GREP_DESCRIPTION}
    return {
        tool.name for tool in tools or ()
        if tool.name in descriptions and descriptions[tool.name] == tool.description
        and "cursor" not in tool.parameters.get("properties", {})
    }


def _match_coding_runtime(runtime, expected, *, budgeted, seen=None):
    current = contract_digest(runtime)
    if expected == current:
        return runtime, current
    if seen is not None:
        if current in seen:
            return None
        seen.add(current)

    versions = [runtime]
    if runtime.get("native_read_advice") == SOURCE_READ_ADVICE_VERSION:
        versions.extend({**runtime, "native_read_advice": version}
                        for version in (CAT_ADVICE_VERSION, SED_GREP_ADVICE_VERSION))
    if "literal_edit_feedback" in runtime:
        versions += [{key: value for key, value in version.items() if key != "literal_edit_feedback"}
                     for version in versions]
    if "verifier_preflight" in runtime:
        versions += [{key: value for key, value in version.items() if key != "verifier_preflight"}
                     for version in versions]
    if runtime["native_feedback"] is False:
        # A pending flat turn keeps the renderer that produced its recorded prefix.
        versions += [{key: value for key, value in version.items() if key != "paired_flat_feedback"}
                     if "paired_flat_feedback" in version else {**version, "paired_flat_feedback": 1}
                     for version in versions]
    if len(versions) == 1:
        if not budgeted and "retain_tool_requests" in runtime and expected == contract_digest({
            key: value for key, value in runtime.items() if key != "retain_tool_requests"
        }):
            return runtime, current
        return None

    # Reuse the canonical fields shared by these variants, especially the
    # system prompt and tool schemas. Sorted fields reproduce contract_bytes.
    encoded = {}
    for candidate in versions:
        parts = []
        keys = sorted(candidate)
        for key in keys:
            value = candidate[key]
            field = (key, id(value))
            if field not in encoded:
                encoded[field] = contract_bytes({key: value})[1:-1]
            parts.append(encoded[field])
        digest = current if candidate is runtime else sha256(b"{" + b",".join(parts) + b"}").hexdigest()
        if expected == digest:
            return candidate, digest
        if not budgeted and "retain_tool_requests" in candidate:
            del parts[keys.index("retain_tool_requests")]
            if expected == sha256(b"{" + b",".join(parts) + b"}").hexdigest():
                return candidate, digest
    return None


def _historical_coding_catalogs(advertised, system_prompt, job_waits):
    from wairu.plugins.builtin.jobs import PRE_KEYWORD_START_INDEX_DESCRIPTION, PRE_MIXED_SWARM_DESCRIPTION
    from wairu.plugins.builtin.managed_jobs import PRE_ARTIFACT_START_DESCRIPTION, PRE_WORKSPACE_START_DESCRIPTION
    from wairu.plugins.builtin.semantiscan import PRE_KEYWORD_INDEX_DESCRIPTION
    from wairu.plugins.registry import format_tool_for_prompt
    from wairu.sessions.process_jobs import START_SWARM_REVIEW

    catalogs = [(advertised, system_prompt)]
    new_jobs = [td for td in advertised if td.name in SWARM_JOB_APPROVAL_TOOLS | {START_CODE_INDEX}
                and _native_job_plugin(td, td.name)]
    terminal = tuple(td for td in advertised if td.name in TERMINAL_TOOLS and _native_job_plugin(td, td.name))
    managed = tuple(td for td in advertised if td.name in MANAGED_JOB_TOOLS and _native_managed_plugin(td))
    additions = [(tool,) for tool in (*job_waits, *new_jobs)]
    additions.extend(group for group in (terminal, managed) if group)
    # The implicit wairu-next range reader joins the additive groups: catalogs
    # recorded before it existed (or after an explicit opt-out) are valid
    # variants.  The active per-step catalog still enforces visibility.
    if range_reader := next((td for td in advertised if _implicit_builtin_range_reader(td)), None):
        additions.append((range_reader,))
    for added in additions:
        names = {td.name for td in added}
        for active, prompt in tuple(catalogs):
            prior = [definition for definition in active if definition.name not in names]
            for td in added:
                before, line, after = prompt.rpartition("\n" + format_tool_for_prompt(td))
                if line:
                    prompt = before + after
            catalogs.append((prior, prompt))
            yield prior, prompt
    for active, prompt in tuple(catalogs):
        start = next((td for td in active if td.name == START_SWARM_REVIEW and _native_job_plugin(td, td.name)), None)
        if start is None or "resume_agent_ids" not in start.parameters:
            continue
        old = replace(start, description=PRE_MIXED_SWARM_DESCRIPTION, parameters={
            name: schema for name, schema in start.parameters.items()
            if name not in {"resume_agent_ids", "role", "member_roles"}
        })
        prior = [old if td is start else td for td in active]
        prompt = prompt.replace(format_tool_for_prompt(start), format_tool_for_prompt(old))
        catalogs.append((prior, prompt))
        yield prior, prompt
    for active, prompt in tuple(catalogs):
        start = next((td for td in active if td.name == START_MANAGED_JOB and _native_managed_plugin(td)), None)
        if start is None or "artifacts" not in start.parameters:
            continue
        old = replace(start, description=PRE_ARTIFACT_START_DESCRIPTION, parameters={
            name: schema for name, schema in start.parameters.items() if name != "artifacts"
        })
        artifact_tools = [td for td in active if td.name in MANAGED_ARTIFACT_TOOLS and _native_managed_plugin(td)]
        prior = [old if td is start else td for td in active if td not in artifact_tools]
        for td in artifact_tools:
            prompt = prompt.replace("\n" + format_tool_for_prompt(td), "")
        prompt = prompt.replace(format_tool_for_prompt(start), format_tool_for_prompt(old))
        catalogs.append((prior, prompt))
        yield prior, prompt
    for active, prompt in tuple(catalogs):
        start = next((td for td in active if td.name == START_MANAGED_JOB and _native_managed_plugin(td)), None)
        source = next((td for td in active if td.name == MANAGED_SOURCE_READ and _native_managed_plugin(td)), None)
        if start is not None and source is not None and "git_ref" in start.parameters and "artifacts" not in start.parameters:
            old = replace(start, description=PRE_WORKSPACE_START_DESCRIPTION, parameters={
                name: schema for name, schema in start.parameters.items() if name != "git_ref"
            })
            prior = [old if td is start else td for td in active if td is not source]
            prompt = prompt.replace("\n" + format_tool_for_prompt(source), "").replace(
                format_tool_for_prompt(start), format_tool_for_prompt(old),
            )
            catalogs.append((prior, prompt))
            yield prior, prompt
    for active, prompt in tuple(catalogs):
        without_patch = [td for td in active if (patch := bound_patch(td)) is None
                         or patch.worker_checkout is not None or patch.workspace_only]
        if len(without_patch) != len(active):
            legacy_patch = [BatchPatch(patch.files, patch.workspace, legacy=True, workspace_only=patch.workspace_only).definition()
                            if (patch := bound_patch(td)) and patch.worker_checkout is None and not patch.workspace_only
                            else td for td in active]
            catalogs.append((legacy_patch, prompt))
            yield legacy_patch, prompt
            catalogs.append((without_patch, prompt))
            yield without_patch, prompt
    for active, prompt in tuple(catalogs):
        prior = []
        prior_prompt = prompt
        for tool in active:
            description = None
            if tool.name == START_CODE_INDEX and _native_job_plugin(tool, START_CODE_INDEX):
                description = PRE_KEYWORD_START_INDEX_DESCRIPTION
            elif tool.name == "index_code" and _is_builtin_code_tool(tool, "index_code"):
                description = PRE_KEYWORD_INDEX_DESCRIPTION
            if description and "keyword_only" in tool.parameters:
                old = replace(tool, description=description, parameters={
                    name: schema for name, schema in tool.parameters.items() if name != "keyword_only"
                })
                prior_prompt = prior_prompt.replace(format_tool_for_prompt(tool), format_tool_for_prompt(old))
                prior.append(old)
            else:
                prior.append(tool)
        if any(current is not old for current, old in zip(active, prior, strict=True)):
            catalogs.append((prior, prior_prompt))
            yield prior, prior_prompt
    for active, prompt in catalogs:
        for prior in _historical_local_tool_catalogs(active):
            prior_prompt = prompt
            for current, older in zip(active, prior, strict=True):
                if older is not current:
                    prior_prompt = prior_prompt.replace(format_tool_for_prompt(current), format_tool_for_prompt(older))
            yield prior, prior_prompt


def _tool_policy_binding(td: Any) -> dict[str, Any]:
    """Bind the host policy and input schema of the dispatched definition."""

    def _tags(value: Any) -> list[str]:
        if not isinstance(value, (list, tuple, set)):
            return []
        return sorted({item for item in value if isinstance(item, str)})

    policy: dict[str, Any] = {
        "permissions": _tags(getattr(td, "permissions", None)),
        "owasp": _tags(getattr(td, "owasp", None)),
        "execution_target": getattr(td, "execution_target", None),
        "idempotent": getattr(td, "idempotent", False) is True,
        "exclusive": getattr(td, "exclusive", False) is True,
        "rune_id": getattr(td, "rune_id", None),
        "name": getattr(td, "name", None),
        "parameters": getattr(td, "parameters", None),
        "risk_level": str(getattr(td, "risk_level", None)),
        "requires_approval": getattr(td, "requires_approval", False) is True,
    }
    handler = getattr(td, "handler", None)
    owner = getattr(handler, "__self__", None)
    if type(owner) is LocalCouncilConsult:
        policy["council_activation"] = owner.activation_id
    module = getattr(handler, "__module__", None)
    qualname = getattr(handler, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        policy["callable"] = f"{module}.{qualname}"
    return policy


def _tool_policy_digest(td: Any) -> str:
    """Versioned digest of a dispatched definition's policy binding."""

    return contract_digest(
        {"version": "tool-policy-19", "policy": _tool_policy_binding(td)},
    )


def _runtime_tool_contract(definitions: list[Any], *, host_validation_policy: int | None = None,
                           policy_digests: dict | None = None) -> list[tuple]:
    contracts = []
    for td in definitions:
        fields = (td.name, td.parameters, str(td.risk_level), td.requires_approval)
        mcp_contract = getattr(getattr(td, "handler", None), "mcp_contract", None)
        if isinstance(mcp_contract, str):
            fields = (*fields, mcp_contract)
        if host_validation_policy in TOOL_POLICY_BINDING_POLICIES:
            if policy_digests is None:
                digest = _tool_policy_digest(td)
            else:
                key = id(td)
                if key not in policy_digests:
                    # Keep the definition alive for the duration of this search.
                    policy_digests[key] = (td, _tool_policy_digest(td))
                digest = policy_digests[key][1]
            fields = (*fields, digest)
        contracts.append(fields)
    return sorted(contracts, key=lambda item: item[0])


def _matches_reviewed_tool_call(call, request):
    return "tool" not in request or (
        request["tool"] == call["name"] and request["arguments_sha256"] == contract_digest(call["arguments"])
    )


def _stale_edit_targets(definition, call, request) -> tuple[str, ...] | None:
    """Return the unconfirmed batch paths, or an empty tuple for a stale single-file review."""
    if not _matches_reviewed_tool_call(call, request):
        return None
    if (batch := bound_patch(definition)) is not None and (files := request.get("files")):
        return batch.unconfirmed_preimages(files) or None
    if local_edit(definition) and (file := request.get("file")) and file["before"] and file["after"]:
        preview = MutationPreview(path=file["path"], revision=file["before"])
        if not mutation_preview_is_current(call["name"], call["arguments"], definition, preview):
            return ()
    return None


def _ambiguous_reviewed_replacement(definition, call, request) -> str | None:
    if call["name"] != "edit_file" or not local_edit(definition):
        return None
    if not _matches_reviewed_tool_call(call, request):
        return None
    edits = call["arguments"].get("edits")
    if not isinstance(edits, list):
        return None
    return next((error for index, edit in enumerate(edits) if (error := ambiguous_replacement_error(edit, index))), None)


def _reviewed_tool_denial(decision):
    reason = decision.get("denial_reason")
    if veto := decision.get("participant_veto"):
        return {**tool_failure("denied", "The selected participant vetoed this patch."), "denial_reason": reason,
                "participant_reviewer": {"alias": veto["alias"], "review_request": veto["review_request"]}}
    return {**tool_failure("denied", OPERATOR_DENIED_ERROR), **({"denial_reason": reason} if reason is not None else {})}


def _reviewed_stale_sources(definition, call, review, stale_targets, checkout) -> dict[str, str]:
    """Match changed pre-images to existing source operands in the approved checkout."""
    batch = bound_patch(definition)
    if batch is not None:
        if batch.worker_checkout is not checkout:
            return {}
        resolve = batch.resolve
        wanted = {checkout.root / path for path in stale_targets}
        images = {Path(image["path"]): image for image in review["files"]}
        proposed = [row["path"] for row in call["arguments"]["files"]]
    else:
        owner = definition.handler.__self__
        if getattr(owner, "worker_checkout", None) is not checkout:
            return {}
        resolve = owner._resolve
        image = review["file"]
        target = Path(image["path"])
        wanted = {target}
        images = {target: image}
        proposed = [call["arguments"]["path"]]
    sources = {}
    for path in proposed:
        target = checkout.root / path
        if target not in wanted:
            continue
        before = (images.get(target) or {}).get("before")
        if before in (None, "absent"):
            return {}
        try:
            if resolve(path, write=True) != target or not target.is_file():
                return {}
        except (OSError, ValueError):
            return {}
        sources[path] = before
    # A changed destination or new-file operand needs a different proposal.
    return sources if len(sources) == len(wanted) else {}


def _with_literal_edit_feedback(receipts, step, call, result):
    if call["name"] not in {"edit_file", "patch_file"} or result.get("success") is not True:
        return result
    key = receipts.call_key(step, call["id"])
    proof = receipts.effects.get(key, {}).get("proof") or {}
    payload = result.get("result")
    if (not isinstance(payload, dict) or not proof.get("path") or not proof.get("after")
            or payload.get("path") != proof["path"] or payload.get("revision") != proof["after"]
            or proof.get("before") in {None, "absent", proof["after"]} or proof.get("failed_edits")
            or payload.get("failed")):
        return result
    arguments = call["arguments"]
    if call["name"] == "patch_file" and not arguments["old_string"]:
        return result
    if diff := literal_replacement_diff(call["name"], arguments):
        return {**result, "result": {**payload, "replacement_diff": diff}}
    return result


def _is_builtin_shell(tool) -> bool:
    from wairu.plugins.builtin.shell import ShellPlugin

    handler = getattr(tool, "handler", None)
    return (
        type(getattr(handler, "__self__", None)) is ShellPlugin
        and getattr(handler, "__func__", None) is ShellPlugin.run_command
    )


def _is_builtin_whole_file_reader(tool) -> bool:
    from wairu.plugins.builtin.shell import ShellPlugin

    handler = tool.handler
    owner = getattr(handler, "__self__", None)
    return (type(owner) is ShellPlugin and getattr(handler, "__func__", None) is ShellPlugin.read_file
            and getattr(owner, "worker_checkout", None) is None and tool.execution_target != "remote"
            and not tool.requires_approval)


def _is_repeatable_whole_file_reader(tool, source) -> bool:
    return (source is None and tool is not None and tool.name == "read_file" and tool.idempotent is True
            and tool.risk_level == "low" and _is_builtin_whole_file_reader(tool))


def _revisioned_file_tool(tool, source):
    if _is_repeatable_whole_file_reader(tool, source):
        return replace(tool, description=tool.description +
                       " A complete editable read returns a byte revision. Use read_file_lines for bounded pages.")
    if source is None and local_edit(tool) and "expected_revision" in tool.parameters:
        revision = {**tool.parameters["expected_revision"],
                    "description": ('Copy the complete byte revision returned for this file by read_file or '
                                    'read_file_lines. Use "absent" for creation.')}
        return replace(tool, parameters={**tool.parameters, "expected_revision": revision})
    return tool


def _prepare_whole_file_read(owner, workspace, arguments, *, revisioned=False):
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.spec_scope import spec_revisioned_reads

    limit = owner.max_read_size
    if limit < 0 or not isinstance(path := arguments.get("path"), str):
        return None, None
    try:
        roots = sorted({resolve_workspace_path(root, []) for root in owner.allowed_dirs})
        target = resolve_workspace_path(path, [])
    except (OSError, RuntimeError, TypeError, ValueError):
        return None, None  # The ordinary reader handles path and input errors.
    if roots and not any(target.is_relative_to(root) for root in roots):
        return None, None
    scope = {
        "workspace": workspace, "path": str(target), "roots": list(map(str, roots)),
        "max_read_size": limit, "revisioned": revisioned or spec_revisioned_reads(),
    }
    return (target, limit), {"local_whole_file_read": {
        "scope_sha256": contract_digest(scope), "arguments_sha256": contract_digest(arguments),
    }}


def _shell_advises_native_reads(tool, source) -> bool:
    return (source is None and getattr(tool, "name", None) == "run_command" and _is_builtin_shell(tool)
            and tool.handler.__self__.config.get("native_read_advice") is True)


def _is_builtin_file_reader(tool) -> bool:
    from wairu.plugins.builtin.files import FilesPlugin

    handler = getattr(tool, "handler", None)
    return (
        type(getattr(handler, "__self__", None)) is FilesPlugin
        and getattr(handler, "__func__", None) is FilesPlugin.read_file_lines
    )


def _direct_numbered_reader(tool, source, *, worker):
    if not _is_builtin_file_reader(tool) or tool.execution_target == "remote" or tool.requires_approval:
        return False
    if source is None:
        return True
    if not worker:
        return False
    from wairu.subagents import ScopedToolSource

    return type(source) is ScopedToolSource and source.direct_handler(tool.name) is tool.handler


def _is_builtin_range_reader(tool) -> bool:
    if getattr(tool, "name", None) != "read_file_ranges":
        return False
    from wairu.plugins.builtin.files import FilesPlugin

    handler = getattr(tool, "handler", None)
    return (type(getattr(handler, "__self__", None)) is FilesPlugin
            and getattr(handler, "__func__", None) is FilesPlugin.read_file_ranges)


def _implicit_builtin_range_reader(tool) -> bool:
    """True for the native FilesPlugin range reader added by batch_reads_default."""
    if not _is_builtin_range_reader(tool):
        return False
    config = getattr(tool.handler.__self__, "config", None)
    return isinstance(config, dict) and config.get("_implicit_batch_reads") is True


def _foreground_file_read(tool) -> bool:
    from wairu.plugins.builtin.files import FilesPlugin

    handler = tool.handler
    return type(getattr(handler, "__self__", None)) is FilesPlugin and getattr(handler, "__func__", None) in (
        FilesPlugin.read_file_lines, FilesPlugin.list_dir, FilesPlugin.glob, FilesPlugin.grep,
    )


def _is_builtin_code_tool(tool, method) -> bool:
    from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

    handler = tool.handler
    return (
        type(getattr(handler, "__self__", None)) is SemantiscanPlugin
        and getattr(handler, "__func__", None) is getattr(SemantiscanPlugin, method)
    )


def _native_job_plugin(definition, method):
    from wairu.plugins.builtin.jobs import ProcessJobsPlugin

    handler = getattr(definition, "handler", None)
    plugin = getattr(handler, "__self__", None)
    if (type(plugin) is ProcessJobsPlugin and getattr(handler, "__func__", None) is getattr(ProcessJobsPlugin, method)
            and plugin.enabled and getattr(definition, "execution_target", None) == "local"):
        return plugin
    return None


def _recorded_job_store(definition, receipts, method):
    if not receipts.step_scoped or receipts.stream_category != "coding" or receipts.planning:
        return None
    plugin = _native_job_plugin(definition, method)
    jobs = plugin.jobs if plugin else None
    owner = receipts.parent or f"headless-{receipts.id}"
    if jobs and jobs.workspace == receipts.workspace and jobs.owner == owner:
        return jobs
    return None


def _swarm_review_admitted(definition, receipts):
    name = definition.name
    if name == PROPOSE_COUNCIL_READS:
        return (receipts.opened.get("swarm_result_sources") == GROUPED_COUNCIL_ARCHIVE_SOURCES
                and _recorded_job_store(definition, receipts, name) is not None)
    if name not in SWARM_REVIEW_TOOLS or not (plugin := _native_job_plugin(definition, name)):
        return True
    if name == READ_SWARM_RESULT and not receipts.opened.get("swarm_result_reader"):
        return False
    return plugin.commands_enabled or receipts.opened.get("default_swarm_reviews") is True


def _recorded_swarm_result_definition(definition, receipts):
    profile = receipts.opened.get("swarm_result_sources")
    if (definition.name != READ_SWARM_RESULT or not _native_job_plugin(definition, READ_SWARM_RESULT)
            or profile in (FOREGROUND_SWARM_RESULT_SOURCES, GROUPED_COUNCIL_ARCHIVE_SOURCES)):
        return definition
    from wairu.plugins.builtin.jobs import (
        COUNCIL_ARCHIVE_SWARM_RESULT_DESCRIPTION,
        PAGED_SWARM_RESULT_DESCRIPTION,
        PRE_PAGED_SWARM_RESULT_DESCRIPTION,
        PRE_SOURCE_SWARM_RESULT_DESCRIPTION,
    )

    omitted = {"batch_id"}
    if profile == COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES:
        description = COUNCIL_ARCHIVE_SWARM_RESULT_DESCRIPTION
    else:
        omitted.update(("council_read_id", "council_seats"))
        if profile == PAGED_SWARM_RESULT_SOURCES:
            description = PAGED_SWARM_RESULT_DESCRIPTION
        elif profile is True:
            description = PRE_PAGED_SWARM_RESULT_DESCRIPTION
            omitted.add("source_cursor")
        else:
            description = PRE_SOURCE_SWARM_RESULT_DESCRIPTION
            omitted.update(("read_bytes", "source_cursor"))
    parameters = {name: schema for name, schema in definition.parameters.items() if name not in omitted}
    parameters["job_id"] = {"type": "string", "required": True}
    return replace(definition, description=description, parameters=parameters)


def _recorded_swarm_job_store(definition, receipts, hooks):
    if (receipts is None or not receipts.interactive or definition is None or not definition.requires_approval
            or (hooks and (hooks.has_pre_tool or hooks.has_post_tool))):
        return None
    jobs = _recorded_job_store(definition, receipts, definition.name)
    expected = receipts.journal.path.parent / "process-jobs" / receipts.journal.path.name
    return jobs if jobs and jobs.journal.path == expected else None


def _native_managed_plugin(definition):
    from wairu.plugins.builtin.managed_jobs import ManagedJobsPlugin

    handler = getattr(definition, "handler", None)
    plugin = getattr(handler, "__self__", None)
    if (type(plugin) is ManagedJobsPlugin and definition.name in MANAGED_JOB_TOOLS
            and getattr(handler, "__func__", None) is getattr(ManagedJobsPlugin, definition.name)
            and definition.execution_target == "sandbox"):
        return plugin
    return None


def _recorded_managed_scope(definition, receipts):
    if not receipts or not receipts.step_scoped or receipts.stream_category != "coding" or receipts.planning:
        return None
    plugin = _native_managed_plugin(definition)
    scope = plugin.scope if plugin else None
    if scope and scope.workspace == receipts.workspace and scope.owner == (receipts.parent or f"headless-{receipts.id}"):
        return scope
    return None


def _instruction_file_tool(definition, source) -> bool:
    return (
        source is None and getattr(definition, "execution_target", None) != "remote"
        and (_is_builtin_file_reader(definition) or local_edit(definition))
    )


def _parameters_to_json_schema(parameters: Any) -> dict[str, Any]:
    """Normalize Wairu tool parameters into an object JSON Schema."""
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}}

    if _is_object_schema(parameters):
        schema = dict(parameters)
        properties, required = _normalize_schema_properties(
            schema.get("properties", {}),
            schema.get("required", []), full=True,
        )
        schema["type"] = schema.get("type") or "object"
        schema["properties"] = properties
        if required:
            schema["required"] = required
        else:
            schema.pop("required", None)
        return schema

    properties, required = _normalize_schema_properties(parameters, [])
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema


def _is_object_schema(parameters: dict[str, Any]) -> bool:
    return parameters.get("type") == "object" or isinstance(parameters.get("properties"), dict)


def _normalize_schema_properties(
    raw_properties: Any,
    raw_required: Any, *, full: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    if isinstance(raw_required, list):
        required = [str(item) for item in raw_required]

    if not isinstance(raw_properties, dict):
        return properties, list(dict.fromkeys(required))

    for param_name, param_info in raw_properties.items():
        name = str(param_name)
        if full and isinstance(param_info, bool):
            properties[name] = param_info
            continue
        if isinstance(param_info, dict):
            prop = dict(param_info)
        else:
            prop = {"type": "string", "description": str(param_info)}

        if not full and set(prop) <= {"description", "default", "required"}:
            prop.setdefault("type", "string")
        if isinstance(prop.get("required"), bool) and prop.pop("required"):
            required.append(name)
        properties[name] = prop

    return properties, list(dict.fromkeys(required))


class _ArgumentSchemaError(ValueError):
    def __init__(self, message, violations):
        super().__init__(message)
        self.violations = violations


def _declared_schema_path(path):
    segments = []
    for segment in path:
        segments.extend(("items",) if type(segment) is int else ("properties", segment))
    return segments


def _argument_schema_violations(errors, *, fields, strings, enums):
    if strings:
        from llmcore.context.tool_feedback import supports_schema_issue_pattern
    if enums:
        from llmcore.context.tool_feedback import supports_schema_issue_enum

    for error in errors:
        rule, constraint = error.validator, error.validator_value
        path = list(error.absolute_path)
        schema_path = list(error.absolute_schema_path)
        if schema_path == [*_declared_schema_path(path), rule]:
            if rule in TOOL_SCHEMA_BOUND_RULES and type(constraint) is int:
                yield {"path": path, "rule": rule, "bound": constraint}
            elif strings and rule in ("minLength", "maxLength") and type(constraint) is int:
                yield {"path": path, "rule": rule, "bound": constraint}
            elif strings and rule == "pattern" and supports_schema_issue_pattern(constraint):
                yield {"path": path, "rule": rule}
            elif enums and rule == "enum" and supports_schema_issue_enum(constraint):
                yield {"path": path, "rule": rule}
            elif fields and rule == "type" and type(constraint) is str:
                yield {"path": path, "rule": rule, "expected": constraint}
            elif fields and rule == "required":
                declared = error.schema.get("properties", {})
                for prop in constraint:
                    if prop in declared and prop not in error.instance:
                        yield {"path": [*path, prop], "rule": rule}
        elif (fields and rule == "type" and type(constraint) is str and path and isinstance(path[-1], str)
              and schema_path == [*_declared_schema_path(path[:-1]), "additionalProperties", "type"]):
            # The actual dictionary key came from an invalid argument. Report the declared container.
            yield {"path": path[:-1], "rule": "additional_type", "expected": constraint}


def validate_tool_arguments(
    arguments: dict[str, Any], schema: dict[str, Any], *, label: str, schema_limits: bool = False,
    schema_fields: bool = False,
    schema_strings: bool = False, schema_enums: bool = False,
) -> None:
    """Validate JSON arguments without network lookups or echoing argument values."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    from jsonschema.validators import validator_for
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    try:
        cls = validator_for(schema, default=Draft202012Validator)
        # A schema reference cannot trigger a network request.
        cls.check_schema(schema)
        errors = cls(schema, registry=Registry()).iter_errors(arguments)
        if error := next(errors, None):
            message = f"{label} violates its argument schema ({error.validator})"
            violations = []
            if schema_limits:
                try:
                    from llmcore.context.tool_feedback import MAX_TOOL_SCHEMA_VIOLATIONS
                except ImportError:
                    raise _ArgumentSchemaError(message, violations) from None

                by_path = {
                    (json.dumps(item["path"]), item["rule"]): item
                    for item in _argument_schema_violations(chain((error,), errors), fields=schema_fields,
                                                            strings=schema_strings, enums=schema_enums)
                }
                violations = [by_path[key] for key in sorted(by_path)[:MAX_TOOL_SCHEMA_VIOLATIONS]]
            raise _ArgumentSchemaError(message, violations)
        json.dumps(arguments, allow_nan=False)
    except _ArgumentSchemaError:
        raise
    except (SchemaError, Unresolvable, RecursionError, TypeError, ValueError):
        raise ValueError(f"{label} has an invalid schema or non-JSON arguments") from None


class _ToolProposalError(ValueError):
    def __init__(self, message, code, call):
        super().__init__(message)
        self.issue = {"code": code, "call": call}


def _invalid_patch_group_array(issue: dict) -> bool:
    violation = {"path": ["files"], "rule": "type", "expected": "array"}
    return issue.get("tool") == PATCH_FILES and violation in issue.get("violations", ())


def _read_recovery_editor(tool, target):
    if tool.name == PATCH_FILES:
        schema = deepcopy(tool.parameters)
        files = schema["properties"]["files"]
        targets = target["targets"]
        files.update(minItems=len(targets), maxItems=len(targets))
        item = files["items"]
        props = item["properties"]
        props["path"]["enum"] = [row["path"] for row in targets]
        props["expected_revision"]["enum"] = sorted({row["revision"] for row in targets})
        props["edits"]["items"]["properties"]["old"]["minLength"] = 1
        fields = ["path", "expected_revision"]
        methods = ["edits"]
        description = "Apply exact literal replacements to all named files in one reviewed patch."
        if "line_edits" in props:
            methods.append("line_edits")
            item["oneOf"] = [{"required": [method]} for method in methods]
            description = "Apply literal replacements or exact-revision line ranges to all named files in one reviewed patch."
        item["required"] = fields if len(methods) > 1 else fields + methods
        item["properties"] = {name: props[name] for name in fields + methods}
        return tool.model_copy(update={
            "description": description,
            "parameters": schema,
        })
    schema = tool.parameters
    properties = schema["properties"]
    return tool.model_copy(update={"parameters": {
        **schema,
        "properties": {
            **properties,
            "path": {**properties["path"], "enum": [target["path"]]},
            "expected_revision": {**properties["expected_revision"], "enum": [target["revision"]]},
            "old_string": {**properties["old_string"], "minLength": 1},
        },
        "required": list(dict.fromkeys([*schema.get("required", ()), "expected_revision"])),
    }})


def _refreshed_patch_editor(tool, scope):
    original, revisions = scope
    schema = deepcopy(tool.parameters)
    files = schema["properties"]["files"]
    files.update(minItems=len(original), maxItems=len(original))
    properties = files["items"]["properties"]
    properties["path"]["enum"] = list(original)
    properties["expected_revision"]["enum"] = sorted({
        revisions[path] if path in revisions else operand["expected_revision"] for path, operand in original.items()
    })
    return tool.model_copy(update={"parameters": schema})


def argument_schema_issue(error: ValueError, tool: str, *, call: int = 1) -> dict:
    """Project declared schema constraints without retaining proposed arguments."""
    issue = {"code": "argument_schema", "call": call}
    if isinstance(error, _ArgumentSchemaError) and error.violations:
        detailed = {**issue, "tool": tool, "violations": error.violations}
        if valid_tool_proposal_issue(detailed):
            return detailed
    return issue


def _validate_exclusive_group(calls, exclusive):
    if len(calls) > 1 and exclusive:
        for position, call in enumerate(calls, 1):
            if call["name"] in exclusive:
                raise _ToolProposalError(
                    "an exclusive tool must be the only call in its round", "exclusive_tool", position,
                )


def _validate_coding_group(
    calls: list[dict[str, Any]], catalog: dict[str, Any], *, schema_limits: bool = False,
    schema_fields: bool = False, schema_strings: bool = False, schema_enums: bool = False,
    verifier_opening: dict | None = None, patch_revision_preflight: bool = False,
    patch_read_paths: tuple[str, ...] = (), patch_repair=None,
) -> None:
    """Validate every invocation against the advertised schema before permitting effects."""
    if calls and patch_repair and (len(calls) != 1 or not matches_refreshed_patch(calls[0], patch_repair)):
        raise _ToolProposalError(
            "resubmit the whole patch with the refreshed revisions and the other file entries unchanged",
            "argument_schema", 1,
        )
    for position, call in enumerate(calls, 1):
        schema = catalog.get(call["name"])
        if schema is None:
            raise _ToolProposalError(
                f"call {position} requested a tool outside the advertised catalog", "unadvertised_tool", position,
            )
        arguments = call["arguments"]
        if patch_revision_preflight and len(calls) == 1 and call["name"] == PATCH_FILES:
            # The local patch preflight still receives the original arguments and
            # rejects an unpinned operand before producing an approval or write.
            if isinstance(files := arguments.get("files"), list) and any(
                isinstance(operand, dict) and "expected_revision" not in operand for operand in files
            ):
                arguments = {**arguments, "files": [
                    {"expected_revision": "", **operand} if isinstance(operand, dict) else operand for operand in files
                ]}
        try:
            validate_tool_arguments(arguments, schema, label=f"call {position}",
                                    schema_limits=schema_limits, schema_fields=schema_fields, schema_strings=schema_strings,
                                    schema_enums=schema_enums)
        except ValueError as exc:
            error = _ToolProposalError(str(exc), "argument_schema", position)
            error.issue = argument_schema_issue(exc, call["name"], call=position)
            raise error from exc
        if len(patch_read_paths) > 1 and call["name"] == "read_file_ranges":
            ranges = arguments["ranges"]
            if len(ranges) != len(patch_read_paths) or {row["path"] for row in ranges} != set(patch_read_paths):
                raise _ToolProposalError("read one range for each rejected patch source", "argument_schema", position)
        if verifier_opening is not None and call["name"] == "run_command":
            from wairu.sessions.required_check import matches_scoped_verifier_call

            if not matches_scoped_verifier_call(verifier_opening, call):
                raise _ToolProposalError(
                    f"call {position} must use the exact arguments of a configured verification command",
                    "argument_schema", position,
                )


def _unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate tool argument fields")
    return fields


def _valid_retained_proposal(
    calls, *, catalog, exclusive, typed=False, schema_limits=False, schema_fields=False, schema_strings=False, schema_enums=False,
    verifier_opening=None,
    patch_revision_preflight=False,
    patch_read_paths=(),
    patch_repair=None,
):
    try:
        group = extract_tool_calls({"message": {"tool_calls": calls}}, strict=True)
        _validate_exclusive_group(group, exclusive)
        _validate_coding_group(group, catalog, schema_limits=schema_limits, schema_fields=schema_fields,
                               schema_strings=schema_strings, schema_enums=schema_enums,
                               verifier_opening=verifier_opening, patch_revision_preflight=patch_revision_preflight,
                               patch_read_paths=patch_read_paths, patch_repair=patch_repair)
    except _ToolProposalError as exc:
        if typed and valid_tool_proposal_issue(exc.issue):
            from llmcore.context.tool_feedback import ToolProposalIssue, ToolProposalIssueCode

            code, call = ToolProposalIssueCode(exc.issue["code"]), exc.issue["call"]
            if violations := exc.issue.get("violations"):
                from llmcore.context.tool_feedback import (
                    ToolProposalSchemaIssue,
                    ToolSchemaViolation,
                )

                return ToolProposalSchemaIssue(code, call, exc.issue["tool"], tuple(
                    ToolSchemaViolation(tuple(item["path"]), item["rule"],
                                        **{key: item[key] for key in ("bound", "expected") if key in item})
                    for item in violations
                ))
            return ToolProposalIssue(code, call)
        return False
    except ValueError:
        return False
    return bool(group)


_TOOL_PROPOSAL_REJECTION = "llmcore_tool_proposal_rejection"
_TOOL_PROPOSAL_ISSUE = "llmcore_tool_proposal_issue"
# [wairu.protocol] tools_disabled_stream_rejection: plain host diagnostic
# published instead of any unsolicited native proposal or its prose when a
# tools-disabled summary stream ends in a verified rejection receipt.
_TOOLS_DISABLED_REJECTION_DIAGNOSTIC = (
    "The recorded model proposed a native tool call after the tools were disabled. "
    "The unsolicited proposal was rejected without approval, execution, or feedback."
)
_TRUNCATED_NATIVE_TOOL_STREAM = "llmcore_truncated_native_tool_stream"
_TOOL_REPAIR_PROMPT = (
    "Your last native tool proposal was rejected before any call was executed. "
    "Use only the available tools, with distinct call IDs and arguments matching each schema, or explain the blocker."
)


def extract_tool_calls(
    raw_response: dict[str, Any] | None, *, strict: bool = False
) -> list[dict[str, Any]]:
    """Extract tool-call requests from a raw LLM provider response.

    Supports the Ollama response format::

        {
          "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
              {
                "function": {
                  "name": "run_command",
                  "arguments": {"command": "ls -la", "timeout": 10}
                }
              }
            ]
          }
        }

    Also handles the OpenAI format where ``tool_calls`` live inside
    ``choices[0].message`` and ``arguments`` may be a JSON string::

        {
          "choices": [
            {
              "message": {
                "tool_calls": [
                  {
                    "id": "call_abc",
                    "function": {
                      "name": "run_command",
                      "arguments": "{\"command\": \"ls\"}"
                    }
                  }
                ]
              }
            }
          ]
        }

    Args:
        raw_response: The raw response dict from the provider,
            obtained via ``LLMCore.get_last_raw_response()``.

    Returns:
        List of normalised tool-call dicts, each with keys:
        ``name``, ``arguments`` (dict), ``id`` (str or generated).
    """
    if not isinstance(raw_response, dict):
        return []

    # Ollama / flat format: tool_calls in top-level "message"
    message = raw_response.get("message", {})
    choices_envelope = False

    # OpenAI / choices format: tool_calls in choices[0].message
    if not isinstance(message, dict) or not message:
        choices = raw_response.get("choices")
        if isinstance(choices, list) and choices:
            choices_envelope = True
            message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}

    if isinstance(message, dict):
        tool_calls_raw = message.get("tool_calls")
    else:
        return []

    if tool_calls_raw is None:
        return []

    if not isinstance(tool_calls_raw, list):
        if strict:
            raise ValueError("tool_calls must be an array")
        return []
    if strict and tool_calls_raw and message.get("role", "assistant") != "assistant":
        raise ValueError("only an assistant message may propose tool calls")
    calls: list[dict[str, Any]] = []
    for i, tc in enumerate(tool_calls_raw):
        # Normalise from different formats
        func = tc.get("function", tc) if isinstance(tc, dict) else None
        if not isinstance(func, dict):
            if strict:
                raise ValueError("invalid tool call envelope")
            continue
        if strict and (tc.get("type", "function") != "function" or (choices_envelope and "function" not in tc)):
            raise ValueError("a tool call requires a native function envelope")

        name = func.get("name", "")
        arguments = func.get("arguments", None if strict else {})

        # OpenAI sometimes returns arguments as a JSON string
        if isinstance(arguments, str):
            try:
                arguments = json.loads(
                    arguments, object_pairs_hook=_unique_json_fields if strict else None
                )
            except (ValueError, TypeError, RecursionError):
                if strict:
                    raise ValueError("invalid tool argument JSON") from None
                arguments = {"raw": arguments}

        # The flat Ollama envelope can omit IDs. A choices envelope must
        # supply its wire ID when the host is validating a coding proposal.
        call_id = tc.get("id")
        if not call_id and (not strict or (not choices_envelope and call_id is None)):
            call_id = f"call_{uuid.uuid4().hex[:12]}_{i}"

        if strict and (
            not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict)
            or not isinstance(call_id, str) or not call_id.strip()
        ):
            raise ValueError("a tool call requires a name, a string ID and an argument object")
        if name:
            calls.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )

    return calls


def find_tool_handler(
    tool_name: str,
    tool_definitions: list[Any],
) -> Optional[Any]:
    """Find the ``ToolDefinition`` for a given tool name.

    Args:
        tool_name: The name of the tool to find.
        tool_definitions: List of
            :class:`~wairu.plugins.base.ToolDefinition` objects.

    Returns:
        The matching ``ToolDefinition``, or ``None`` if not found.
    """
    for td in tool_definitions:
        if td.name == tool_name:
            return td
    return None


async def execute_tool(
    tool_def: Any,
    arguments: dict[str, Any],
    *,
    retry_policy: Optional[RetryPolicy] = None,
) -> dict[str, Any]:
    """Execute a tool handler and return the result.

    Calls the tool's async handler with the provided arguments.
    Returns handler failures as error results. Recorded pause signals
    propagate to the coordinator.

    Retries are strictly opt-in: when ``retry_policy`` is given and the
    handler RAISES an exception that classifies as transient (network
    blip, timeout, rate limit — see :mod:`wairu.sessions.resilience`),
    the call is retried with backoff.  Without an explicit policy the
    handler runs exactly once — re-executing a handler that may already
    have produced a side effect is never safe by default.  Only pass a
    policy for tools known to be idempotent (see
    ``ToolDefinition.idempotent``).  A handler that *returns* an
    ``{"error": ...}`` payload is a successful call and is never retried.

    Args:
        tool_def: The :class:`~wairu.plugins.base.ToolDefinition`.
        arguments: Keyword arguments parsed from the LLM's tool call.
        retry_policy: Backoff parameters for transient handler failures;
            ``None`` (default) disables retries (single attempt).

    Returns:
        Dict with ``success`` (bool), ``result`` (Any), and optionally
        ``error`` and ``error_code`` keys.
    """
    handler = tool_def.handler
    if not _accepts_arguments(handler, arguments):
        return _invalid_handler_arguments(tool_def, arguments)
    return await _run_tool_invocation(
        lambda: handler(**arguments),
        tool_def.name,
        retry_policy=retry_policy,
    )


async def execute_source_tool(
    source: Any,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    private_council_effect: dict | None = None,
    retry_policy: Optional[RetryPolicy] = None,
) -> dict[str, Any]:
    """Execute a tool through a :class:`~wairu.plugins.sources.ToolSource`.

    Same result-dict contract and retry/error semantics as
    :func:`execute_tool`, but the invocation is delegated to
    ``source.execute(tool_name, arguments)`` instead of calling a
    ``ToolDefinition.handler`` directly.

    Args:
        source: A :class:`~wairu.plugins.sources.ToolSource`.
        tool_name: Name of the tool to execute.
        arguments: Keyword arguments parsed from the LLM's tool call.
        retry_policy: Backoff parameters for transient failures;
            ``None`` (default) disables retries (single attempt).

    Returns:
        Dict with ``success`` (bool), ``result`` (Any), and optionally
        ``error`` and ``error_code`` keys.
    """
    return await _run_tool_invocation(
        lambda: source.execute(
            tool_name, arguments, **({"effect": private_council_effect} if private_council_effect is not None else {}),
        ),
        tool_name,
        retry_policy=retry_policy,
    )


def _accepts_arguments(callable_obj, arguments):
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    try:
        signature.bind(**arguments)
    except TypeError:
        return False
    return True


def _invalid_handler_arguments(tool, arguments):
    parameters = inspect.signature(tool.handler).parameters.values()
    named = {
        param.name: param for param in parameters
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    }
    required = [name for name, param in named.items() if param.default is param.empty and name not in arguments]
    detail = f"Invalid arguments for {tool.name}."
    if required:
        detail += " Missing required fields: " + ", ".join(required) + "."
    if arguments.keys() - named.keys() and not any(param.kind is param.VAR_KEYWORD for param in parameters):
        detail += " Accepted fields: " + (", ".join(named) or "none") + "."
    if any(param.kind is param.POSITIONAL_ONLY and param.default is param.empty for param in parameters):
        detail += " The handler requires positional arguments."
    return tool_failure("invalid_args", detail)


def _unconfirmed_mcp_tool(name):
    return UnsettledTurn("outcome_unknown", f"MCP tool {name!r} has no confirmed result. The remote action may already have run.")


def _can_retry_patch_directory(receipts):
    from wairu.sessions.turn_cancellation import CancellationQueued, require_no_cancel

    try:
        with receipts.journal.transaction() as db:
            if receipts.cancellation_enabled:
                require_no_cancel(db, receipts.workspace, receipts.id, "effect.started")
            if receipts.opened.get("headless_pause"):
                require_no_pause(db, receipts.workspace, receipts.id)
            if isinstance(receipts, RecordedWorkerTurn):
                receipts.worker.require_current(db)
    except (CancellationQueued, HeadlessPauseQueued, StopBeforeDispatch, ValueError):
        return False
    return True


async def _run_tool_invocation(
    invoke: Callable[[], Awaitable[Any]],
    tool_name: str,
    *,
    retry_policy: Optional[RetryPolicy] = None,
) -> dict[str, Any]:
    """Shared invocation core for :func:`execute_tool` / :func:`execute_source_tool`."""
    async def invoke_once():
        try:
            return {"success": True, "result": await invoke()}
        except RecordedOutputUnavailable:
            return tool_failure("unavailable", "Stored tool output is unavailable")
        except MCPToolUnavailable as exc:
            return tool_failure("unavailable", str(exc))
        except MCPCallUnconfirmed as exc:
            return tool_failure("outcome_unknown", str(exc))

    try:
        # No explicit policy → single attempt.  Tool retries are opt-in
        # (idempotent tools only); retry_call's own default would retry.
        policy = retry_policy if retry_policy is not None else _NO_RETRY_POLICY
        return await retry_call(invoke_once, policy=policy)
    except HeadlessPauseQueued:
        raise  # The coordinator owns this boundary, so there is no tool result.
    except TimeoutError:
        logger.warning("Tool %s timed out", tool_name)
        return tool_failure("timeout", f"Tool {tool_name} timed out while executing.")
    except Exception as e:
        logger.error("Tool %s raised %s", tool_name, type(e).__name__)
        return tool_failure("execution_failed", f"Tool {tool_name} failed while executing.")


def format_tool_results_as_message(
    tool_results: list[dict[str, Any]],
    continuation: Optional[str] = None,
    *,
    include_error_code: bool = False,
    output_reader: bool = False,
) -> str:
    """Format tool execution results into a user-message string.

    This is used to feed tool results back to the LLM as a follow-up
    message.  The format is optimised for clarity with small models:
    structured plain text rather than nested JSON, with stdout/stderr
    extracted and presented verbatim for command results.

    Args:
        tool_results: List of dicts, each with ``tool_name``,
            ``call_id``, ``success``, ``result``, and optionally
            ``error``.
        continuation: The continuation instruction appended after the
            results block.  The dispatcher ALWAYS threads its resolved
            continuation here so the legacy text path carries the exact
            same instruction as the native tool-role path (risk register
            #4 — no unconditional constant append).  ``None`` appends
            nothing (bare formatting).
        include_error_code: Include the recorded host classification in failure text.
        output_reader: Include retained output references when the reader is callable.

    Returns:
        Formatted string describing all tool results.
    """
    parts: list[str] = []

    for tr in tool_results:
        tool_name = tr.get("tool_name", "unknown")
        success = tr.get("success", False)
        result = tr.get("result")

        if success:
            status = "executed successfully" if tool_outcome_ok(tool_name, tr) else "FAILED"
            if (counts := source_range_summary(tool_name, tr).get("source_ranges")) and counts["succeeded"] and counts["failed"]:
                status = "partially succeeded"
            if shell_detached(tool_name, tr):
                status = "detached"
            parts.append(f"=== {tool_name} {status} ===")
            result_str = _format_result_value(tool_name, result)
            if output_reader:
                result_str = _append_output_references(result_str, tr.get("output_artifacts", {}))
            parts.append(result_str)
            parts.append(f"=== end of {tool_name} output ===")
        else:
            status = "awaiting approval" if tr.get("error_code") == TOOL_APPROVAL_PENDING else "FAILED"
            parts.append(f"=== {tool_name} {status} ===")
            parts.append(format_tool_result_content(tr, include_error_code=include_error_code))
            parts.append(f"=== end of {tool_name} output ===")

        parts.append("")  # blank line separator

    if continuation is not None:
        parts.append(continuation)
    elif parts:
        parts.pop()  # drop the trailing blank-line separator

    return "\n".join(parts)


def format_tool_result_content(tool_result: dict[str, Any], *, include_error_code: bool = False) -> str:
    """Format ONE tool result as the content of a ``role="tool"`` message (R-2).

    Same rendering as the matching block of
    :func:`format_tool_results_as_message`, minus the ``=== ... ===`` framing
    — on the native tool-role path the pairing comes from ``tool_call_id``,
    not from text markers.

    Args:
        tool_result: Dict with ``tool_name``, ``success``, ``result``, and
            optionally ``error`` keys (one entry of a dispatch round).

    Returns:
        The message content string.
    """
    tool_name = tool_result.get("tool_name", "unknown")
    if tool_result.get("success", False):
        if tool_name == "read_file_lines" and tool_result.get("compact_line_json") is True:
            return json.dumps(tool_result["result"], ensure_ascii=False, separators=(",", ":"))
        if tool_name == "read_file_ranges" and tool_result.get("compact_range_feedback") is True:
            return json.dumps(tool_result["result"], separators=(",", ":"))
        return _format_result_value(tool_name, tool_result.get("result"))
    if tool_result.get("error_code") == TOOL_APPROVAL_PENDING:
        return DEFERRED_APPROVAL_MESSAGE
    code = tool_error_summary(tool_result).get("error_code") if include_error_code else None
    prefix = f"[{code}] " if code else ""
    if reason := tool_result.get("denial_reason"):
        if participant := tool_result.get("participant_reviewer"):
            return (f"Error: {prefix}Patch vetoed by @{participant['alias']}.\nParticipant reason: {reason}\n"
                    "Revise the proposal or choose another approach.")
        return (
            f"Error: {prefix}{OPERATOR_DENIED_ERROR}\nOperator reason: {reason}\n"
            "Revise the proposal or choose another approach."
        )
    return f"Error: {prefix}{tool_result.get('error') or 'unknown error'}"


def _format_paired_flat_feedback(calls, results, continuation, *, include_error_code, output_reader):
    if len(calls) != len(results):
        raise UnsettledTurn("tool_feedback_mismatch", "A tool batch must have one result per call")
    exchanges = []
    for call, result in zip(calls, results):
        if call["id"] != result["call_id"] or call["name"] != result["tool_name"]:
            raise UnsettledTurn("tool_feedback_mismatch", "Tool feedback differs from its original call")
        content = format_tool_result_content(result, include_error_code=include_error_code)
        if output_reader:
            content = _append_output_references(content, result.get("output_artifacts", {}))
        exchanges.append({
            "call_id": call["id"], "tool": call["name"], "arguments": call["arguments"],
            "ok": tool_outcome_ok(call["name"], result),
            "content": content,
        })
    payload = json.dumps(exchanges, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"Tool call results in proposal order (JSON):\n{payload}\n\n{continuation}"


def _append_output_references(content, artifacts):
    for name, record in artifacts.items():
        if artifact_id := record.get("artifact_id"):
            content += (
                f"\n[Use read_tool_output with artifact {artifact_id} for {name}. "
                f"{_retained_output_label(record)}]"
            )
    return content


def _retained_output_label(record):
    label = f"Retained {record['retained_bytes']} of {record['observed_bytes']} bytes."
    if offset := record.get("source_offset"):
        label += f" Artifact offset 0 starts at stream byte {offset}."
    return label


def _format_result_value(tool_name: str, result: Any) -> str:
    """Format a single tool result for LLM consumption.

    Formats text command streams as plain text. Structured streams remain
    in their original JSON envelope.

    Args:
        tool_name: Name of the tool that produced the result.
        result: The raw result value from the tool handler.

    Returns:
        Human-readable string representation.
    """
    if isinstance(result, dict):
        if tool_name == "read_file" and result.get("feedback_format") == REVISIONED_TEXT_FEEDBACK:
            fields = ("revision", "revision_status", "size", "content")
            return json.dumps({key: result.get(key) for key in fields}, ensure_ascii=False, separators=(",", ":"))
        if (
            tool_name in {"web_fetch", "research_read", "research_report_page", "research_claim", "research_read_claim"}
            and result.get("feedback_format") == RESEARCH_EVIDENCE_FEEDBACK
        ):
            return format_research_evidence(result)
        # Command-like results: extract stdout/stderr directly
        if "stdout" in result or "stderr" in result:
            stdout, stderr = result.get("stdout"), result.get("stderr")
            if any(value is not None and not isinstance(value, str) for value in (stdout, stderr)):
                return json.dumps(result, indent=2, default=str)
            lines: list[str] = []
            if tool_name == "run_command" and result.get("source") == "operator_observation":
                lines.append("Operator observation of the original shell command.")
            if tool_name == "run_command" and "job_id" in result:
                lines.append(f"Job ID: {result['job_id']}")
            returncode = result.get("returncode", None)
            if returncode is not None:
                lines.append(f"Exit code: {returncode}")
            if tool_name == "run_command" and result.get("compiler_locations"):
                from wairu.sessions.compiler_feedback import compiler_location_lines, valid_compiler_locations

                rows = result["compiler_locations"]
                if valid_compiler_locations(rows):
                    lines.extend(compiler_location_lines(rows))
            if tool_name == "run_command" and (details := result.get("pytest_failure_details")):
                from wairu.sessions.pytest_output import pytest_failure_detail_lines, valid_pytest_failure_details

                if valid_pytest_failure_details(details):
                    lines.extend(pytest_failure_detail_lines(details))
            if tool_name == "run_command" and (sites := result.get("python_failure_sites")):
                from wairu.sessions.python_failure_sites import valid_python_failure_sites

                if valid_python_failure_sites(sites):
                    lines.append("Observed Python failure locations (inspect current source): "
                                 + json.dumps(sites, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            if tool_name == "run_command" and (regression := result.get("repair_regression")):
                lines.append("Repair regression evidence: "
                             + json.dumps(regression, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            if tool_name == "run_command" and (target_failure := result.get("pytest_target_failure")):
                from wairu.sessions.pytest_output import pytest_target_failure_hint

                if hint := pytest_target_failure_hint(target_failure):
                    lines.append(hint)
            if tool_name == "run_command" and ("test_summary_conflicts" in result or "test_pipeline_runner" in result):
                from wairu.sessions.test_output import shell_test_result_hint

                if hint := shell_test_result_hint(result):
                    lines.append(hint)
            if tool_name == "run_command" and "captured_test_counts" in result:
                from wairu.sessions.test_output import format_test_output_rows, observed_test_output

                evidence = observed_test_output(tool_name, {"success": True, "result": result})
                lines.extend(format_test_output_rows(evidence, include_conflicts=False))
            if tool_name == "run_command" and result.get("error_code") == WORKSPACE_PATH_PREFIX:
                hints, guidance = result.get("workspace_path_hints"), result.get("path_guidance")
                if isinstance(hints, list) and hints and isinstance(guidance, str):
                    lines.append(f"[{WORKSPACE_PATH_PREFIX}] {guidance}")
                    lines.append("Workspace path hints: " + json.dumps(hints, ensure_ascii=False))

            if stdout and stdout.strip():
                lines.append("--- stdout ---")
                lines.append(stdout.rstrip())
            else:
                lines.append("(no stdout output)")

            if stderr and stderr.strip():
                lines.append("--- stderr ---")
                lines.append(stderr.rstrip())

            if result.get("timed_out"):
                lines.append("WARNING: Command timed out")

            return "\n".join(lines)

        # File-like results: extract content directly
        if "content" in result and isinstance(result["content"], str):
            lines = []
            if "size" in result:
                lines.append(f"File size: {result['size']} bytes")
            lines.append("--- content ---")
            lines.append(result["content"].rstrip())
            return "\n".join(lines)

        # Generic dict result: compact JSON
        return json.dumps(result, indent=2, default=str)

    if isinstance(result, (list, tuple)):
        return json.dumps(result, indent=2, default=str)

    return str(result) if result is not None else "(no output)"


@dataclass
class ApprovalContext:
    """Extra detail handed to approval callbacks that opt in to it (F3).

    Passed as an optional third positional argument to
    :data:`ApprovalCallback` implementations that declare a third parameter;
    legacy two-parameter callbacks never see it.

    Attributes:
        tool_name: Name of the tool requesting approval.
        risk_level: The tool's declared risk level.
        preview: Diff preview for mutating file tools
            (``patch_file``/``edit_file``/``write_file``), or ``None`` for
            every other tool or when no preview could be computed.
        review_arguments: Canonical argument display for a prepared effect.
            The original model arguments still identify the approval.
        pending_offer: Exact review offer supplied by a deferred approval callback.
        approved_arguments_sha256: One-use grant's argument digest, checked after hooks.
        recorded_review: Whether the callback can return a durable denial reason.
        denial_reason: Text supplied by the operator with this specific denial.
        can_remember_shell: Whether this review can create an exact local shell grant.
        remember_shell: Whether the operator chose to approve and remember the command.
        recorded_number: Approval offer number in the recorded conversation, stable across restarts.
        workflow_approval: Exact workflow offer ID for a native program review.
    """

    tool_name: str
    risk_level: str = "unknown"
    preview: Optional[MutationPreview] = None
    review_arguments: dict[str, Any] | None = None
    pending_offer: dict[str, Any] | None = None
    approved_arguments_sha256: str | None = None
    recorded_review: bool = False
    denial_reason: str | None = None
    can_remember_shell: bool = False
    remember_shell: bool = False
    recorded_number: int | None = None
    workflow_approval: str | None = None


@dataclass
class ToolTurnResult:
    """Outcome of one :meth:`ToolDispatcher.run_turn` call.

    Attributes:
        response_text: The final visible assistant text after all tool rounds.
        tools_executed: Result dicts for tools that were actually executed
            (``tool_name``, ``call_id``, ``success``, ``result``/``error``).
        pending_approvals: Tool calls that required approval and were denied
            (each ``tool_name``, ``risk_level``, ``arguments``).  Only populated
            when the approval callback returns ``False``.
    """

    response_text: str = ""
    tools_executed: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)
    #: SF-1: the blocking ``ModerationDecision`` when the turn was stopped by
    #: pre-flight input moderation (``response_text`` then carries the
    #: user-visible block message and no LLM call was made); ``None`` on every
    #: other turn.  Typed as ``Any`` to avoid importing llmcore at module load.
    moderation: Optional[Any] = None
    structured_output: dict[str, Any] | None = None
    tool_stop: str | None = None
    tool_round_limit_reached: int | None = None
    output_truncated: bool = False
    read_evidence: dict[str, Any] | None = None
    finding_evidence: dict[str, Any] | None = None
    draft_repair: dict[str, Any] | None = None
    verified_draft_completion: dict[str, Any] | None = None
    focus_draft_repair: bool = False
    required_edit_reverted: bool = False
    checked_summary_finish: str | None = None
    darwin_host_handoff: bool = False
    darwin_limit_reason: str | None = None
    darwin_argument_stop_at: int | None = None
    darwin_verified_draft_stop: bool = False
    lite_verified_draft_cutoff: bool = False
    tool_rejection_code: str | None = None
    boundary_argument_issue: dict[str, Any] | None = None


def direct_output_token_options(llmcore, instance, model, output_limit, *, reasoning_tokens=0) -> dict[str, Any]:
    """Translate an admitted token split into parameters supported by its route."""
    supported = llmcore.get_provider(instance).get_supported_parameters(model)
    option = next((key for key in ("max_tokens", "max_completion_tokens", "max_output_tokens") if key in supported), None)
    if option is None:
        raise UnsettledTurn("output_limit_unavailable", "The selected route cannot send an output-token limit")
    options = {option: output_limit}
    if reasoning_tokens:
        if "thinking_token_budget" not in supported:
            raise UnsettledTurn("reasoning_limit_unavailable", f"{instance}:{model} cannot set a separate reasoning limit")
        options["thinking_token_budget"] = reasoning_tokens
    return options


def _retain_coding_journal(function):
    @wraps(function)
    async def run(dispatcher, *args, **kwargs):
        receipts = kwargs.get("receipts")
        if receipts is None or receipts.stream_category != "coding":
            return await function(dispatcher, *args, **kwargs)
        async with receipts.journal.retain_wal(enabled=dispatcher._keep_coding_journal_open):
            return await function(dispatcher, *args, **kwargs)

    return run


class ToolDispatcher:
    """Reusable ReAct-style tool-dispatch loop shared by fly and REPL modes.

    Encapsulates the ``chat → extract tool_calls → (approve) → execute →
    feed results back`` loop that previously lived inline in
    :meth:`AutonomousSession._run_llmcore_iteration`.  A single dispatcher
    instance is meant to live for the lifetime of a session so it can track
    whether the system message has already been sent (see the ``P5`` fix).

    Args:
        llmcore: The shared ``LLMCore`` instance.
        session_id: The chat session id passed to ``LLMCore.chat`` and
            ``get_last_raw_response`` (e.g. ``f"fly-{sid}"`` for fly mode).
        provider: Optional provider name override.
        model: Optional model name override.
        tools: List of wairu :class:`~wairu.plugins.base.ToolDefinition`.
        sources: Optional list of :class:`~wairu.plugins.sources.ToolSource`
            objects (PR-1 unified tool bus).  Their tool definitions are
            aggregated with ``tools`` on every turn — ``tools`` first, then
            each source in order.  On a name collision the first definition
            wins and a warning is logged once per shadowed tool.  Tools
            resolved from a source are executed via ``source.execute(...)``;
            ``requires_approval`` / ``risk_level`` semantics come from the
            :class:`~wairu.plugins.base.ToolDefinition` identically for
            every source.
        approval_callback: Async ``(tool_def, arguments) -> bool`` invoked for
            tools whose ``requires_approval`` is set.  Returning ``True``
            executes the tool now; ``False`` records it as pending.  If
            ``None``, approval-required tools are always denied.
        defer_pending_approvals: When ``True`` (Fly), a round wholly awaiting
            approval returns to the operator without another model request.
            A mixed round with a deferred offer saves the completed feedback
            in a tools-disabled summary before the operator decides.
            Interactive approval callbacks can return a decision within a turn.
        retry_policy: Backoff parameters applied to ``LLMCore.chat`` calls
            and to transient handler failures of tools that declare
            ``idempotent=True`` (R-1).  Non-idempotent tools always run
            exactly once per approval/call — a handler that raised after
            producing a side effect must not be silently re-executed.
            ``None`` uses the
            :class:`~wairu.sessions.resilience.RetryPolicy` defaults.
        context_window: Optional sliding-window policy bounding what the
            dispatcher replays per iteration (C-1).  When set, the dispatcher
            keeps its own bounded ``(role, content)`` history and passes the
            window explicitly to ``LLMCore.chat`` via
            ``explicitly_staged_items`` with ``save_session=False``, under a
            uniquely suffixed session id (see :attr:`session_id`) so llmcore
            never finds stored history to replay — prompt tokens are then
            provably bounded by the policy caps.  Older turns are replaced
            with a single ``"[N older turns elided]"`` marker.  When ``None``
            (default, REPL mode), the legacy persistent-session behaviour is
            unchanged.
        initial_history: Completed text messages to seed an in-memory context
            window. The window policy selects the history sent on each call.
        on_token: Optional callback receiving each text delta of a streamed
            response (F2).  Streaming is only used for chats issued WITHOUT
            tool schemas — llmcore's tool-call plumbing is non-streaming
            only (``get_last_raw_response`` is populated by non-streaming
            ``chat()`` calls and streamed chunks carry text deltas only), so
            the tool-carrying chat of each turn stays non-streaming while
            the tool-result feedback chat (the final visible answer of a
            tool-using turn) streams.  When the backend rejects or ignores
            ``stream=True``, the dispatcher falls back to non-streaming
            transparently.  Callback errors are swallowed (logged) — a UI
            bug must not kill the turn.
        on_tool_activity: Optional callback receiving
            ``(tool_name, arguments, status)`` as tool calls move through
            the dispatcher — ``"start"`` just before execution, then
            ``"success"``/``"error"``, or ``"denied"`` for approval-denied
            calls.  Sync or async; errors are swallowed (logged).
        on_provider_wait: Optional callback for a recorded provider cooldown.
        undo_manager: Optional :class:`~wairu.sessions.undo.UndoManager`
            (F3).  When set, the pre-image of every executed mutating file
            tool (``patch_file``/``edit_file``/``write_file``) is
            snapshotted before the write so the mutation can be reverted
            (REPL ``/undo``); a failed execution's snapshot is discarded
            only when the target is verifiably unchanged (a handler can
            fail after partially writing).  ``None`` (default) disables
            snapshots.
        hooks: Optional :class:`~wairu.sessions.hooks.HookRunner` (F3).
            When set, its ``pre_tool`` hook runs before EVERY tool
            execution (non-zero exit blocks the tool with
            ``{"error": "blocked by pre_tool hook"}``) and its
            ``post_tool`` hook runs after each execution with a result
            summary (exit ignored).  ``None`` (default) disables hooks.
        tool_role: ``[wairu.protocol] tool_role`` guard (R-2).  ``"auto"``
            (default) feeds tool results back as an assistant message
            carrying the round's ``tool_calls`` plus one ``role="tool"``
            message per result — paired by ``tool_call_id`` — whenever the
            llmcore backend supports the tool-role protocol (feature-
            detected once: ``Message.tool_call_id``/``.tool_calls`` fields
            AND chat entries explicitly accepting ``extra_messages``).
            ``"off"`` uses a user-role message, retaining paired call IDs
            and arguments for coding batches. ``"legacy"`` selects the
            original tool-name text blocks. Automatic fallback uses the
            same format as ``"off"``.
        moderation: Optional :class:`~wairu.sessions.moderation.ModerationGuard`
            (SF-1).  When set, the dispatcher moderates the turn input BEFORE
            the first ``chat()`` (a BLOCK returns a :class:`ToolTurnResult`
            whose ``response_text`` is a user-visible block message and whose
            ``moderation`` field carries the decision — no LLM call is made),
            and moderates the model output BEFORE executing any tool of a
            round (a BLOCK replaces every tool result of that round with
            ``{"error": "blocked by moderation: <reason>"}`` and skips
            execution).  One seam covers the legacy and R-2 native tool-role
            feedback paths.  Fail-safe (enabled + gateway error ⇒ BLOCK) is
            preserved by the llmcore ``moderate()`` helper the guard wraps.
            ``None`` (default) disables moderation — the path is byte-
            identical to pre-SF-1 behavior.
    """

    def __init__(
        self,
        llmcore: Any,
        session_id: str,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tools: Optional[list[Any]] = None,
        sources: Optional[list["ToolSource"]] = None,
        approval_callback: Optional[ApprovalCallback] = None,
        tool_catalog_permission: Callable[[Any], bool] | None = None,
        workspace_edit_permission: Callable[[str, str], bool] | None = None,
        participant_check: Callable[[dict], None] | None = None,
        defer_pending_approvals: bool = True,
        retry_policy: Optional[RetryPolicy] = None,
        context_window: Optional[ContextWindowPolicy] = None,
        initial_history: Iterable[HistoryTurn] = (),
        on_token: Optional[TokenCallback] = None,
        on_stream_preview: Callable[[str], None] | None = None,
        on_tool_activity: Optional[ToolActivityCallback] = None,
        on_provider_wait: Callable[[str], None] | None = None,
        undo_manager: Optional["UndoManager"] = None,
        hooks: Optional["HookRunner"] = None,
        tool_role: str = "auto",
        coding_loop: bool = False,
        stream_tools: bool = False,
        stream_text: bool = True,
        stream_idle_seconds: float | None = DEFAULT_STREAM_IDLE_SECONDS,
        guarded_stream_idle: bool = False,
        keep_coding_journal_open: bool = True,
        tool_schema_budget: int = 0,
        tool_schema_eager: frozenset[str] | None = None,
        tool_search_exact_names: bool = False,
        max_tool_rounds: int = DEFAULT_TOOL_ROUNDS,
        tool_limit_synthesis: bool = False,
        recorder: Optional["TraceRecorder"] = None,
        provider_attempts: LastProviderAttempt | None = None,
        moderation: Optional["ModerationGuard"] = None,
        tool_allow: Optional[Iterable[str]] = None,
        tool_scope: Iterable[str] | None = None,
        continuation_instruction: Optional[str] = None,
        rune_catalog: Optional[Any] = None,
        spend_guard: BudgetGuard | None = None,
        worker_spend: WorkerSpendLimit | None = None,
        request_schedule: MemberSchedule | None = None,
        member_route: MemberRoute | None = None,
        coding_pool: CodingPool | None = None,
        program_config: dict | None = None,
        local_skills: bool = False,
        skilldocs: Callable[[], list[tuple[SkillDoc, str]]] | None = None,
        tool_inventory_sources: Callable[[list[dict]], list[dict]] | None = None,
        detached_review_check: Callable[[Iterable[MemberRoute]], None] | None = None,
        launch_recovered_council: Callable[[CodingReceipts, dict], Awaitable[dict]] | None = None,
    ) -> None:
        self._launch_recovered_council = launch_recovered_council
        self._spend_guard = spend_guard
        self._worker_spend = worker_spend
        self._request_schedule = request_schedule
        self._recorded_capacity: MemberSchedule | None = None
        self._member_route = member_route
        self._coding_pool = coding_pool
        self._program_config = program_config
        self._local_skills = local_skills
        self._skilldocs = skilldocs
        self._tool_inventory_sources = tool_inventory_sources
        self._detached_review_check = detached_review_check
        self._keep_coding_journal_open = keep_coding_journal_open
        self._observe_result_ids: tuple[str, ...] = ()
        self._suppress_model_text = False
        self._tool_proposal_validator = None
        self._observed_results: tuple = ()
        self.last_service: dict | None = None
        self._assistant_message_id: str | None = None
        if spend_guard is not None:
            require_guarded_chat(llmcore)
        self.coding_loop = coding_loop
        self.tool_schema_budget = tool_schema_budget
        self.tool_schema_eager = tool_schema_eager
        self.tool_search_exact_names = tool_search_exact_names
        self.max_tool_rounds = max_tool_rounds
        self._tool_limit_synthesis = tool_limit_synthesis
        self._recorder = recorder
        self._provider_attempts = provider_attempts
        self._llmcore = llmcore
        # W3: optional RuneCatalog — the single tool-registration path.
        # When set, _aggregate_tools stamps catalog policy (rune_id +
        # requires_approval/risk_level/owasp) onto the direct tool list and
        # syncs each source's lazily-discovered definitions on first sight.
        self._rune_catalog = rune_catalog
        # The instruction of the tool-results feedback turn, resolved ONCE
        # at construction and threaded to BOTH feedback paths (native
        # tool-role follow-up message AND the legacy flattened text block).
        # Session surfaces pass their runtime's render: fly passes
        # "wairu/fly/continuation_tool_results" (GOAL_COMPLETE /
        # NEEDS_ESCALATION completion scaffolding), REPL/headless pass
        # "wairu/turn/continuation_direct_answer" (answer directly).  The
        # default renders the fly spell from the bundled pack.
        self._continuation = (
            continuation_instruction
            if continuation_instruction is not None
            else default_tool_results_continuation()
        )
        # C-1: windowed mode requires an llmcore session with NO stored
        # history — llmcore's load_or_create_session otherwise loads any
        # session persisted under this id (e.g. by a pre-windowing run via
        # the legacy save_session=True path), replays ALL stored turns on
        # top of the explicitly staged window, and ignores the per-iteration
        # system prompt.  A unique per-dispatcher suffix guarantees a fresh
        # session id; with save_session=False nothing is ever stored under
        # it either.
        if context_window is not None:
            import uuid

            session_id = f"{session_id}-w{uuid.uuid4().hex[:8]}"
        self._session_id = session_id
        self._provider = provider
        self._model = model
        self._tools = list(tools or [])
        # PR-1: additional tool sources aggregated with the direct tool list.
        self._sources: list[Any] = list(sources or [])
        self._approval_callback = approval_callback
        self._tool_catalog_permission = tool_catalog_permission
        self._workspace_edit_permission = workspace_edit_permission
        self._participant_check = participant_check
        self._defer_pending_approvals = defer_pending_approvals
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        # P5: only send the system message on the first chat() of the session.
        self._system_message_sent = False
        # C-1: dispatcher-managed bounded history (windowed mode only).
        self._context_window = context_window
        self._history: list[HistoryTurn] = list(initial_history)
        if self._history and context_window is None:
            raise ValueError("Initial history requires an in-memory context window")
        self._dropped_turns = 0
        # PR-1: collisions already warned about (one warning per shadowed tool).
        self._collision_warned: set[str] = set()
        # F2: streaming + tool-activity callbacks.
        self._on_token = on_token
        self._on_stream_preview = on_stream_preview
        self._on_tool_activity = on_tool_activity
        self._on_provider_wait = on_provider_wait
        self.start_shell_output = None
        self.observe_foreground_shell = None
        self.editor_buffer_check = None
        self.editor_document_reader = None
        self.editor_handoff = None
        self.program_editor = None
        self.reference_dirs: tuple[str, ...] = ()
        # F3: pre-image snapshots for mutating file tools (None = disabled).
        self._undo_manager = undo_manager
        # F3: user-configured [wairu.hooks] pre/post-tool commands.
        self._hooks = hooks
        # F12: per-session usage accounting.  Every chat call records into
        # the tally — via llmcore's chat_with_usage when available, else
        # best-effort from the per-session introspection cache.  The tally
        # deliberately survives attach_session(): it meters THIS process
        # run, not any one llmcore session.
        self._usage_tally = UsageTally()
        # R-2: [wairu.protocol] tool_role guard ("auto" uses native tool-role
        # feedback when llmcore supports it). Support detection runs once and is cached.
        self._tool_role_mode = tool_role_mode_from_config({"tool_role": tool_role})
        self._tool_role_support_cache: Optional[bool] = None
        # F12: whether the llmcore backend accepts ``extra_messages`` — the
        # channel image attachments ride on (an inline_images-carrying user
        # message submitted ahead of the turn text).  Detected once, cached.
        # A backend without it silently drops attachments (never crashes).
        self._extra_messages_support_cache: Optional[bool] = None
        # True when the most recent chat() was consumed as a stream; a
        # streamed response never carries tool calls (tools=None) and the
        # raw-response cache is stale after it, so run_turn must not
        # re-inspect get_last_raw_response() (it would re-execute the
        # previous round's tool calls).
        self._last_response_streamed = False
        self._stream_tools = stream_tools
        self._stream_text = stream_text
        self._stream_idle_seconds = stream_idle_seconds
        self._guarded_stream_idle = guarded_stream_idle
        # [wairu.protocol] headless_retry_idle_once: nonempty output actually
        # drained this attempt — set immediately in ``_consume_stream`` so the
        # no-visible-output fence does not depend on llmcore's batched
        # activity samples.
        self._attempt_stream_text = 0
        self._stream_completion = None
        self._pending_recorded_usage = None
        # SF-1: optional two-stage moderation guard (None = disabled, the
        # default byte-identical path).  When set, run_turn moderates the turn
        # input BEFORE the first chat() and the model output BEFORE executing
        # any tool of a round — one seam covering both the legacy and the R-2
        # native tool-role feedback paths.  Fail-safe is delegated to the
        # llmcore moderate() helper the guard wraps.
        self._moderation = moderation
        # F7: active persona tool allowlist (None = all tools allowed).  A set
        # of tool names restricts BOTH what is advertised to the model and
        # what may execute — the latter is the security boundary (a hidden
        # tool called anyway is blocked at dispatch, not merely unadvertised).
        # Mutable at runtime via set_tool_allowlist (/persona use|off).
        self._tool_allowlist: Optional[set[str]] = (
            None if tool_allow is None else {str(name) for name in tool_allow}
        )
        self._tool_scope = None if tool_scope is None else frozenset(tool_scope)

    @property
    def session_id(self) -> str:
        """The effective llmcore session id used for ``chat()`` calls.

        In windowed mode (C-1) this differs from the constructor argument:
        a unique suffix keeps the dispatcher clear of any session history
        persisted under the plain id by pre-windowing runs.  Callers that
        query llmcore per-session state (e.g. cost/context info) must use
        this id.
        """
        return self._session_id

    @property
    def persists_history(self) -> bool:
        """Whether completed turns are saved as llmcore session messages."""
        return self._context_window is None

    @property
    def system_message_sent(self) -> bool:
        """True once the one-shot system message went out on this session (P5).

        Non-windowed mode sends ``system_prompt`` only on the FIRST chat of
        the dispatcher's lifetime, and llmcore ignores ``system_message``
        for an existing session anyway — so once this flips True, callers
        with per-turn dynamic prompt content (e.g. F6 memory recall) must
        deliver it via the user message to reach the model at all.
        Windowed mode (C-1) resends the system prompt every call and never
        sets this; :meth:`attach_session` resets it.
        """
        return self._system_message_sent

    @property
    def usage_tally(self) -> UsageTally:
        """Accumulated token/cost usage for this dispatcher's LLM calls (F12).

        Best-effort: calls whose usage llmcore cannot report count as
        ``unmetered_calls`` only.  UIs read this for the per-turn footer,
        ``/cost``, and budget warnings.
        """
        return self._usage_tally

    def set_tools(self, tools: list[Any]) -> None:
        """Replace the direct tool set (e.g. after a plugin is enabled/disabled)."""
        self._tools = list(tools or [])

    def set_tool_allowlist(self, names: Optional[Iterable[str]]) -> None:
        """Set (or clear) the active persona tool allowlist (F7).

        Args:
            names: Tool names the model may see and call.  ``None`` clears the
                restriction (all tools allowed again); an empty iterable
                denies every tool.  Takes effect on the next
                :meth:`run_turn`.
        """
        self._tool_allowlist = None if names is None else {str(name) for name in names}

    @property
    def tool_allowlist(self) -> Optional[set[str]]:
        """The effective tool allowlist for this dispatcher and inherited delegation."""
        if self._tool_scope is None:
            return self._tool_allowlist
        if self._tool_allowlist is None:
            return set(self._tool_scope)
        return self._tool_allowlist & self._tool_scope

    def permits_tool_before_scope(self, tool_name: str) -> bool:
        """Check the persona and workflow ceilings before applying a task's tool list."""
        return spec_tool_allowed(tool_name) and (self._tool_allowlist is None or tool_name in self._tool_allowlist)

    def _is_tool_allowed(self, tool_name: str) -> bool:
        return self.permits_tool_before_scope(tool_name) and (self._tool_scope is None or tool_name in self._tool_scope)

    def _tool_is_advertisable(self, definition) -> bool:
        return self._is_tool_allowed(definition.name) and (
            self._tool_catalog_permission is None or self._tool_catalog_permission(definition)
        )

    @contextmanager
    def capture(self, recorder: "TraceRecorder"):
        """Use a single recorder for the current turn while the host owns the dispatcher."""
        previous = self._recorder
        self._recorder = recorder
        try:
            yield
        finally:
            self._recorder = previous

    @contextmanager
    def recorded_capacity(self, schedule: MemberSchedule | None):
        """Gate ordinary recorded dispatches without changing their pinned transport."""
        previous = self._recorded_capacity
        self._recorded_capacity = schedule
        try:
            yield
        finally:
            self._recorded_capacity = previous

    @contextmanager
    def recorded_spending(
        self, guard: BudgetGuard, route: MemberRoute | CodingPool, *, schedule: MemberSchedule | None = None,
    ):
        """Scope financial and route authority to the leased recorded turn."""
        if self._spend_guard is not None or self._member_route is not None or self._coding_pool is not None:
            raise UnsettledTurn("contract_changed", "The dispatcher already has a bound model route")
        previous_schedule = self._request_schedule
        if schedule is not None:
            self._request_schedule = schedule
        self._spend_guard = guard
        if isinstance(route, CodingPool):
            self._coding_pool = route
        else:
            self._member_route = route
        try:
            yield
        finally:
            self._spend_guard = self._member_route = self._coding_pool = None
            self._request_schedule = previous_schedule

    def attach_session(self, session_id: str) -> None:
        """Re-attach the dispatcher to a different llmcore session (F2 /resume).

        Mirrors a fresh dispatcher construction against ``session_id``: the
        system prompt is sent again on the next chat (the newly attached
        session may not contain one), and in windowed mode (C-1) the bounded
        history is cleared and a fresh unique suffix is applied — exactly as
        the constructor would.

        Args:
            session_id: The llmcore session id to attach to (un-suffixed).
        """
        if self._context_window is not None:
            import uuid

            session_id = f"{session_id}-w{uuid.uuid4().hex[:8]}"
            self._history = []
            self._dropped_turns = 0
        self._session_id = session_id
        self._system_message_sent = False
        self._last_response_streamed = False

    def list_tool_entries(self) -> list[tuple[Any, Optional["ToolSource"]]]:
        """All tools currently visible to the dispatcher (F2 /tools).

        Returns:
            Ordered ``(tool_definition, source)`` pairs exactly as the
            dispatch loop resolves them — direct ``tools`` first (``source``
            is ``None``), then each source's tools, with name collisions
            already dropped (first definition wins).
        """
        return self._aggregate_tools()

    def inspect_tool_catalog(self):
        """Project known tools and their current policy without activating sources."""
        omissions = []
        entries = self._aggregate_tools(preview_omissions=omissions, cached_only=True)
        projected = self._tool_catalog_permission is not None and self._rune_catalog is not None
        if projected:
            entries = [(td if type(source) is LocalCouncilConsult else self._rune_catalog.inspect_policy(td), source)
                       for td, source in entries]
        deferred = {tool.name for tool in self._deferred_candidates(
            entries, self.max_tool_rounds, schema_budget=self.tool_schema_budget, schema_eager=self.tool_schema_eager,
        )}
        return self._tool_inventory_rows(entries, deferred, inspect_policy=not projected), omissions

    def _tool_inventory_rows(self, entries, deferred, *, inspect_policy=False):
        from wairu.plugins.base import WairuPlugin
        from wairu.plugins.swarm import LocalSwarm

        direct = self._rune_catalog.entries if self._rune_catalog is not None else {}
        tools = []
        observed = set()
        for definition, source in entries:
            if definition.name in observed:
                continue
            observed.add(definition.name)
            if inspect_policy and self._rune_catalog is not None and type(source) is not LocalCouncilConsult:
                definition = self._rune_catalog.inspect_policy(definition)
            if type(source) is LocalSwarm:
                origin = "swarm"
            elif source is not None:
                origin = getattr(source, "name", None) or type(source).__name__
            elif definition.name in direct:
                origin = direct[definition.name].source_label
            elif "read_file_lines" in direct and _is_builtin_range_reader(definition):
                origin = direct["read_file_lines"].source_label
            else:
                owner = getattr(definition.handler, "__self__", None)
                origin = owner.name if isinstance(owner, WairuPlugin) else "plugins"
            exposure = "on demand" if definition.name in deferred else "eligible"
            if self._tool_scope is not None and definition.name not in self._tool_scope:
                exposure = "outside task scope"
            elif not self._is_tool_allowed(definition.name):
                exposure = "persona blocked"
            elif not self._tool_is_advertisable(definition):
                exposure = "approval blocked"
            tools.append({
                "name": definition.name, "source": origin, "risk": definition.risk_level,
                "approval": "ask" if definition.requires_approval else "no per-call prompt",
                "exposure": exposure,
                "rune": definition.rune_id, "permissions": tuple(definition.permissions),
                "description": definition.description, "execution_target": definition.execution_target,
            })
        return sorted(tools, key=lambda row: row["name"])

    def _restore_recorded_range_reader(self, entries, attempt):
        """Recover a launcher default without changing the live plugin catalog."""
        inventory = attempt.get("tool_inventory", {})
        if any(td.name == "read_file_ranges" for td, _ in entries):
            return
        origin = next((row["source"] for row in inventory.get("catalog", ())
                       if row["name"] == "read_file_ranges" and row["source"] in {"files", "wairu"}
                       and row["exposure"] in {"prepared", "withheld", "on demand"}), None)
        if origin is None:
            return
        for index, (reader, source) in enumerate(entries):
            if reader.name == "read_file_lines" and source is None and _foreground_file_read(reader):
                files = reader.handler.__self__
                if definition := files.recorded_range_tool():
                    if self._rune_catalog is not None:
                        definition = self._rune_catalog.inspect_plugin_tool(origin, definition, version=files.version)
                    entries.insert(index + 1, (definition, None))
                return

    def local_tool_snapshot(self) -> list[Any]:
        """Copy the permitted direct tools without listing or changing live sources."""
        direct = {}
        for definition in self._tools:
            if self._is_tool_allowed(definition.name):
                direct.setdefault(definition.name, definition)
        selected = [
            replace(definition, parameters=deepcopy(definition.parameters))
            for definition in direct.values()
        ]
        if self._rune_catalog is not None:
            self._rune_catalog.apply_catalog_policy(selected)
        return selected

    def recorded_task_policy(self, entries=None):
        from wairu.sessions.session_tasks import TASK_READ, TASK_WRITE, task_policy

        if (not self.supports_planning()
            or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
            or not any(self._is_tool_allowed(tool.name) for tool in (TASK_READ, TASK_WRITE))):
            return None
        if entries is None:
            entries = self._aggregate_tools(local_only=True)
        return task_policy(tool for tool, source in entries if source is None)

    def add_source(self, source: "ToolSource") -> None:
        """Append a :class:`~wairu.plugins.sources.ToolSource` to the bus.

        The source's tools become visible on the next :meth:`run_turn`.
        Earlier sources (and the direct ``tools`` list) keep precedence on
        name collisions.
        """
        self._sources.append(source)

    def remove_source(self, source: "ToolSource") -> None:
        """Remove a specific session-owned source from future turns."""
        self._sources = [entry for entry in self._sources if entry is not source]

    def replace_mcp_sources(self, sources: list[MCPToolSource]) -> None:
        """Publish the MCP source list at the owning session's idle boundary."""
        self._sources = [*sources, *(source for source in self._sources if not isinstance(source, MCPToolSource))]

    def _aggregate_tools(
        self, *, guarded_peers: bool = False, local_only: bool = False,
        preview_omissions: list[str] | None = None, cached_only: bool = False,
        swarm_recovery: tuple[LocalSwarm, LocalSwarm] | None = None,
    ) -> list[tuple[Any, Optional["ToolSource"]]]:
        """Aggregate tool definitions from the direct list and all sources.

        W3 seam: when a :class:`~wairu.plugins.rune_catalog.RuneCatalog` is
        wired, the direct list gets catalog policy stamped
        (``apply_catalog_policy``) and each source's definitions go through
        ``catalog.sync`` — register-on-first-sight for lazily-discovered
        (MCP) tools, idempotent afterwards. A private Council uses its own
        session grant and stays out of the shared RuneCatalog.

        Returns:
            Ordered ``(tool_definition, source)`` pairs, where ``source`` is
            ``None`` for tools from the direct ``tools`` list.  On a name
            collision the first definition wins; shadowed definitions are
            dropped with a single warning per (source, tool-name) pair.
        """
        preview = preview_omissions is not None
        if self._rune_catalog is not None and not preview:
            try:
                self._rune_catalog.apply_catalog_policy(self._tools)
            except Exception as e:
                logger.warning("Rune catalog policy stamp failed: %s", e)
        entries: list[tuple[Any, Optional[Any]]] = [(td, None) for td in self._tools]
        if local_only:
            return entries
        seen: set[str] = {td.name for td in self._tools}

        for live_source in self._sources:
            recovery = swarm_recovery[1] if swarm_recovery and live_source is swarm_recovery[0] else None
            source = recovery or live_source
            label = getattr(source, "name", None) or type(source).__name__
            try:
                if preview:
                    from wairu.plugins.grimoire_runes import RuneToolSource
                    from wairu.plugins.sources import RegistryToolSource
                    from wairu.plugins.swarm import LocalSwarm

                    definitions = None
                    if isinstance(source, MCPToolSource):
                        definitions = source.cached_tool_definitions()
                    elif cached_only and type(source) is RuneToolSource:
                        definitions = source.cached_tool_definitions()
                    elif type(source) in (LocalSwarm, LocalCouncilConsult) or (
                        not cached_only and type(source) in (RuneToolSource, RegistryToolSource)
                    ):
                        definitions = source.get_tool_definitions()
                    if definitions is None:
                        preview_omissions.append(f"Tool source {label} has no current local catalog")
                        continue
                elif guarded_peers and isinstance(source, PeerMessenger):
                    definitions = source.admitted_tool_definitions()
                else:
                    definitions = source.get_tool_definitions()
            except Exception as e:
                if preview:
                    preview_omissions.append(f"Tool source {label} could not be inspected locally")
                    continue
                logger.warning("Tool source %s failed to list tools: %s", label, e)
                continue
            if (self._rune_catalog is not None and definitions and not preview
                    and type(source) is not LocalCouncilConsult):
                try:
                    if recovery is not None:
                        definitions = [self._rune_catalog.inspect_plugin_tool(label, td, version="1.0.0")
                                       for td in definitions]
                    else:
                        definitions = self._rune_catalog.sync(label, definitions)
                except Exception as e:
                    logger.warning("Rune catalog sync failed for %s: %s", label, e)
            for td in definitions:
                if td.name in seen:
                    key = f"{label}:{td.name}"
                    if not preview and key not in self._collision_warned:
                        self._collision_warned.add(key)
                        logger.warning(
                            "Tool name collision: %r from source %s is shadowed by an "
                            "earlier definition — first one wins",
                            td.name,
                            label,
                        )
                    continue
                seen.add(td.name)
                entries.append((td, source))

        return entries

    @staticmethod
    def _resolve_tool(
        tool_name: str,
        entries: list[tuple[Any, Optional["ToolSource"]]],
    ) -> tuple[Optional[Any], Optional["ToolSource"]]:
        """Resolve a tool name to its ``(definition, source)`` pair.

        Args:
            tool_name: Name from an LLM tool call.
            entries: Aggregated pairs from :meth:`_aggregate_tools`.

        Returns:
            The first matching ``(tool_definition, source)`` pair
            (``source`` is ``None`` for direct-list tools), or
            ``(None, None)`` when unknown.
        """
        for td, source in entries:
            if td.name == tool_name:
                return td, source
        return None, None

    def _output_reader(self, receipts: CodingReceipts | None, entries: list) -> RecordedOutputReader | None:
        if not receipts or not receipts.output_reader_enabled:
            return None
        allowed = self._output_reader_guard(entries, allow_flat=receipts.flat_output_reader_enabled)
        return RecordedOutputReader(receipts, allowed) if allowed else None

    def _can_bind_saved_text_reader(self, entries):
        return (self._retains_tool_requests() and self._supports_required_feedback()
                and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
                and all(tool.name != SAVED_TEXT_READ_TOOL for tool, _ in entries))

    def _allows_live_source_read(self, entries, root, name, path):
        from wairu.plugins.workspace import resolve_workspace_path

        tool, source = self._resolve_tool(name, entries)
        if (tool is None or source is not None or tool.execution_target == "remote" or tool.requires_approval
                or not self._tool_is_advertisable(tool)
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
            return False
        if name == "search_code":
            return (_is_builtin_code_tool(tool, name)
                    and self._allows_live_source_read(entries, root, "read_file_lines", path)
                    and tool.handler.__self__.allows_saved_workspace_excerpt(root, path))
        native = {
            "read_file": _is_builtin_whole_file_reader,
            "read_file_lines": _is_builtin_file_reader,
            "read_file_ranges": _is_builtin_range_reader,
            "grep": _is_builtin_grep,
        }
        if not native[name](tool) or getattr(tool.handler.__self__, "worker_checkout", None) is not None:
            return False
        if name == "grep" and not self._allows_live_source_read(entries, root, "read_file_lines", path):
            return False
        target = root / path
        try:
            return Path.cwd().resolve() == root and resolve_workspace_path(str(target), tool.handler.__self__.allowed_dirs) == target
        except (OSError, RuntimeError, ValueError):
            return False

    def _reserved_edit_read_limit(self, receipts, entries, root, name, path):
        if (name in receipts.opened.get("headless_review_only", ())
                or not self._allows_live_source_read(entries, root, name, path)):
            return 0
        reader, _ = self._resolve_tool(name, entries)
        return reader.handler.__self__.max_read_size

    def dialogue_file_authority(self, workspace, entries=None):
        if entries is None:
            entries = [(tool, None) for tool in self._tools]
        return partial(self._allows_live_source_read, entries, Path(workspace))

    def _allows_worktree_live_read(self, entries, checkout, name, path):
        from wairu.subagents import ScopedToolSource

        tool, source = self._resolve_tool(name, entries)
        if (tool is None or tool.execution_target == "remote" or tool.requires_approval
                or not self._tool_is_advertisable(tool)
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
                or (source is not None and (type(source) is not ScopedToolSource
                                           or source.direct_handler(name) is not tool.handler))
                or not ((name == "read_file_lines" and _is_builtin_file_reader(tool))
                        or _is_builtin_range_reader(tool) or _is_builtin_grep(tool))):
            return False
        if name == "grep" and not self._allows_worktree_live_read(entries, checkout, "read_file_lines", path):
            return False
        reader = tool.handler.__self__
        target = checkout.root / path
        try:
            return reader.worker_checkout is checkout and reader._resolve(str(target)) == target
        except (AttributeError, OSError, RuntimeError, ValueError):
            return False

    def _live_source_checker(self, receipts, entries):
        from wairu.sessions.live_native_sources import live_native_source_limits

        if not (receipts.opened.get("summary_live_limits") or live_native_source_limits(receipts.opened)):
            return None
        if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.checkout:
            return partial(self._allows_worktree_live_read, entries, receipts.worker.checkout)
        return partial(self._allows_live_source_read, entries, Path(receipts.workspace))

    def _saved_text_reader(self, receipts, entries, *, archive=None):
        policy = receipts.coding_rolling_policy if receipts else None
        worker = isinstance(receipts, RecordedWorkerTurn) and (archive or worker_saved_text_enabled(receipts))
        if not receipts or not (worker or retains_whole_file_source(receipts)):
            return None
        from wairu.plugins.workspace import resolve_workspace_path
        from wairu.sessions.swarm_index import (
            INDEX_READER,
            is_mounted_index_reader,
            is_review_index_reader,
        )
        from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY, WorkerReadArchive
        from wairu.sessions.swarm_search_archive import READ_WORKER_SEARCH, WorkerSearchArchive

        tool_name = archive or SAVED_TEXT_READ_TOOL
        searches = tool_name == READ_WORKER_SEARCH

        if (not self._can_bind_saved_text_reader(entries)
                or (archive and any(tool.name == tool_name for tool, _ in entries))):
            if searches:
                return None
            if worker or saved_text_reads_enabled(policy):
                raise UnsettledTurn("saved_text_reader_unavailable", "Saved text requires the direct native file reader without hooks")
            return None
        reader_types = {} if worker else {"read_file": _is_builtin_whole_file_reader}
        if not worker and saved_grep_reads_enabled(receipts):
            reader_types["grep"] = _is_builtin_grep
        if worker or saved_numbered_reads_enabled(policy):
            reader_types["read_file_lines"] = _is_builtin_file_reader
        if (tool_name == READ_WORKER_HISTORY or worker_saved_batch_reads_enabled(receipts)
                or saved_batch_reads_enabled(policy)):
            reader_types["read_file_ranges"] = _is_builtin_range_reader
        readers = {}
        for name, is_direct in reader_types.items():
            reader, source = self._resolve_tool(name, entries)
            if worker and name == "read_file_ranges":
                direct = is_direct(reader) and self._local_read_eligible(reader, source, receipts)
            elif worker:
                direct = _direct_numbered_reader(reader, source, worker=True)
            else:
                direct = source is None and reader is not None and is_direct(reader) and reader.execution_target != "remote"
            if direct:
                readers[name] = (reader, source)
        session, root = self._session_id, Path(saved_text_root(receipts))
        checkout = receipts.worker.checkout if worker else None
        search, search_source = self._resolve_tool("search_code", entries)
        index, index_source = self._resolve_tool(INDEX_READER, entries)

        def allowed(name, path):
            if name == INDEX_READER:
                if searches and checkout is None:
                    if (index is None or not is_review_index_reader(index) or not self._tool_is_advertisable(index)
                            or not self._local_read_eligible(index, index_source, receipts)):
                        return False
                    owner = index.handler.__self__
                    indexed_root = owner.index.root
                    if path is None:
                        return owner.source_view is None and allowed("read_file_lines", None)
                    target = indexed_root / path
                    return (target.is_relative_to(root) and target.is_relative_to(indexed_root / owner.grant["source_root"])
                            and owner.index._allowed(target) and allowed("read_file_lines", target.relative_to(root).as_posix()))
                if (index is None or index_source is not None or not is_mounted_index_reader(index, checkout)
                        or not self._tool_is_advertisable(index) or not allowed("read_file_lines", path)
                        or next((tool for tool in self._tools if tool.name == INDEX_READER), None) is not index):
                    return False
                owner = index.handler.__self__
                target = root / path if path is not None else root
                return path is None or (
                    target.is_relative_to(root / owner.grant["source_root"]) and owner.source_view._allowed(target)
                )
            if name == "search_code":
                return bool(
                    not worker and search is not None and search_source is None and search.execution_target != "remote"
                    and _is_builtin_code_tool(search, "search_code") and self._tool_is_advertisable(search)
                    and next((tool for tool in self._tools if tool.name == "search_code"), None) is search
                    and search.handler.__self__.allows_saved_workspace_excerpt(root, path)
                    and allowed("read_file_lines", path)
                )
            reader, source = readers.get(name, (None, None))
            if (reader is None or self._session_id != session or not self._is_tool_allowed(name)
                    or not self._is_tool_allowed(tool_name) or reader.execution_target == "remote"
                    or (name == "grep" and (reader.requires_approval or not self._tool_is_advertisable(reader)))
                    or (archive and not self._tool_is_advertisable(reader))
                    or (source is None and next((tool for tool in self._tools if tool.name == name), None) is not reader)
                    or (source is not None and (source not in self._sources or source.direct_handler(name) is not reader.handler))
                    or not reader_types[name](reader)
                    or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                return False
            owner = reader.handler.__self__
            if worker and getattr(owner, "worker_checkout", None) is not checkout:
                return False
            if path is None:
                return True
            target = root / path
            try:
                if checkout is not None:
                    return checkout.resolve(str(target), owner.allowed_dirs) == target
                return Path.cwd().resolve() == root and resolve_workspace_path(str(target), owner.allowed_dirs) == target
            except (OSError, RuntimeError, ValueError):
                return False

        if searches:
            if not allowed(INDEX_READER, None):
                return None
            owner = index.handler.__self__
            source_root = owner.index.root if checkout is None else checkout.root
            return WorkerSearchArchive(receipts, allowed, owner.grant, source_root)
        if not any(allowed(name, None) for name in readers):
            if saved_text_reads_enabled(policy):
                raise UnsettledTurn("saved_text_reader_unavailable", "The saved and live file readers require the active persona grant")
            return None
        if tool_name == READ_WORKER_HISTORY:
            if receipts.worker.engine is not None:
                from wairu.sessions.swarm_darwin_archive import DarwinReadArchive

                return DarwinReadArchive(receipts, allowed, self._llmcore)
            return WorkerReadArchive(receipts, allowed)
        return SavedTextReader(receipts, allowed)

    def _saved_command_reader(self, receipts, entries):
        if not receipts or not saved_commands_enabled(receipts.coding_rolling_policy):
            return None
        shell, source = self._resolve_tool("run_command", entries)
        if (source is not None or not _is_builtin_shell(shell) or shell.execution_target == "remote"
                or not self._retains_tool_requests() or not self._supports_required_feedback()
                or any(tool.name == SAVED_COMMAND_TOOL for tool, _ in entries)):
            raise UnsettledTurn("saved_command_reader_unavailable", "Saved commands require the direct native local shell")
        session, workspace = self._session_id, Path(receipts.workspace)

        def allowed():
            return (self._session_id == session and Path.cwd().resolve() == workspace
                    and self._is_tool_allowed("run_command") and self._is_tool_allowed(SAVED_COMMAND_TOOL)
                    and next((tool for tool in self._tools if tool.name == "run_command"), None) is shell
                    and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)))

        if not allowed():
            raise UnsettledTurn("saved_command_reader_unavailable", "Saved commands require the active shell grant without hooks")
        return SavedCommandReader(receipts, allowed, lambda text: shell_evidence_allowed(self._llmcore, text))

    def _mcp_output_sources(self, entries):
        if not self._is_tool_allowed(READ_MCP_OUTPUT) or any(td.name == READ_MCP_OUTPUT for td, _ in entries):
            return {}
        return {td.name: source for td, source in entries
                if isinstance(source, MCPToolSource) and self._is_tool_allowed(td.name)}

    def _editor_line_reader(self, entries, workspace, *, darwin=False):
        if (not (self.coding_loop or darwin) or not callable(self.editor_document_reader)
                or not self._is_tool_allowed("read_file_lines") or not self._is_tool_allowed(READ_EDITOR_TOOL)
                or any(tool.name == READ_EDITOR_TOOL for tool, _ in entries)):
            return None
        tool, source = self._resolve_tool("read_file_lines", entries)
        if source is not None or not _is_builtin_file_reader(tool):
            return None
        files = tool.handler.__self__
        if getattr(files, "worker_checkout", None) is not None:
            return None
        return EditorLineReader(files, workspace, self.editor_document_reader)

    def editor_reader_admission(self, workspace):
        if self.editor_document_reader is None:
            return None
        entries = self._aggregate_tools(local_only=True)
        return EDITOR_READER_VERSION if self._editor_line_reader(entries, workspace) else None

    def darwin_editor_reader(self, workspace):
        entries = self._aggregate_tools(local_only=True)
        if reader := self._editor_line_reader(entries, workspace, darwin=True):
            return reader.definition()

    def _uses_paired_flat_feedback(self) -> bool:
        return self.coding_loop and self._tool_role_mode != "legacy" and not self.supports_native_tool_feedback()

    def _output_reader_guard(self, entries: list, *, allow_flat: bool) -> Callable[[], bool] | None:
        if not (self._retains_tool_requests() or allow_flat and self._uses_paired_flat_feedback()):
            return None
        if any(tool.name == OUTPUT_READER_TOOL for tool, _ in entries):
            return None
        shell, source = self._resolve_tool("run_command", entries)
        if source is not None or not _is_builtin_shell(shell):
            return None
        session = self._session_id

        def allowed() -> bool:
            return (
                self._session_id == session
                and self._is_tool_allowed("run_command") and self._is_tool_allowed(OUTPUT_READER_TOOL)
                and next((tool for tool in self._tools if tool.name == "run_command"), None) is shell
            )

        return allowed if allowed() else None

    def _local_skill_catalog(self, entries, workspace, skilldocs):
        if not self._local_skills or not self._is_tool_allowed(SKILL_TOOL):
            return None
        if any(td.name == SKILL_TOOL for td, _ in entries):
            return None
        catalog = AgentSkills.discover(workspace, skilldocs=skilldocs)
        return catalog if catalog.visible(model=True) else None

    def _patch_tool(self, entries, workspace, *, editor_mode=None, line_edits=False):
        if not self.coding_loop or not self._retains_tool_requests() or any(td.name == PATCH_FILES for td, _ in entries):
            return None
        if patch := self._local_patch_binding(entries, workspace, editor_mode=editor_mode, line_edits=line_edits):
            return patch.definition()
        return None

    def _local_patch_binding(self, entries, workspace, *, editor_mode=None, recorded_terminal=False, line_edits=False):
        from wairu.plugins.builtin.files import FilesPlugin

        if (not self._is_tool_allowed(PATCH_FILES) or not self._is_tool_allowed("edit_file")
                or (not recorded_terminal and self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
            return None
        if editor_mode is None and (self.editor_buffer_check is not None or self.editor_handoff is not None):
            return None
        edit, source = self._resolve_tool("edit_file", entries)
        if source is not None or not local_edit(edit):
            return None
        files = edit.handler.__self__
        if type(files) is not FilesPlugin or getattr(files, "worker_checkout", None):
            return None
        return BatchPatch(files, Path(workspace), workspace_only=recorded_terminal or editor_mode is not None,
                          line_edits=line_edits)

    def _editor_patch_mode(self):
        if callable(getattr(self.program_editor, "check_editor_patch", None)):
            return self.program_editor.program_editor_mode
        return None

    def _recorded_patch_editor_mode(self, receipts):
        mode = receipts.opened.get("editor_patch")
        if (mode is None and receipts.interactive and not receipts.opened.get("editor_buffer_guard")
                and self._editor_patch_mode() == "buffer"):
            # Keep a terminal turn's patch schema when an editor takes over.
            # Its writes must now also pass the editor's buffer checks.
            return "buffer"
        return mode

    def editor_patch_admission(self, workspace):
        mode = self._editor_patch_mode()
        if mode in ("buffer", "handoff") and self._patch_tool(self.list_tool_entries(), workspace, editor_mode=mode):
            return mode
        return None

    def darwin_patch(self, workspace, *, editor: bool):
        mode = self._editor_patch_mode() if editor else None
        if editor and mode not in ("buffer", "handoff"):
            return None
        entries = self._aggregate_tools(local_only=True)
        if any(tool.name == PATCH_FILES for tool, _ in entries):
            return None
        if patch := self._local_patch_binding(entries, workspace, editor_mode=mode, recorded_terminal=not editor):
            return patch.definition()

    async def undo_last(self):
        return await asyncio.to_thread(
            self._undo_manager.undo_last, resolve_patch=self._undo_resolver(PATCH_FILES),
            resolve_single=self._undo_resolver,
        )

    async def undo_patch_at(self, turn_id, *, operation=None, expected=None, all_edits=False):
        return await asyncio.to_thread(
            self._undo_manager.undo_patch_at, turn_id, operation=operation, expected=expected,
            resolve_tool=self._undo_resolver, all_edits=all_edits,
        )

    def _undo_resolver(self, tool):
        workspace = self._undo_manager.workspace
        entries = self._aggregate_tools(local_only=True)
        if tool == PATCH_FILES:
            patch = self._local_patch_binding(entries, workspace)
            return patch.resolve if patch else None
        if (not self._is_tool_allowed(tool) or self.editor_buffer_check is not None or self.editor_handoff is not None
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
            return None
        definition, source = self._resolve_tool(tool, entries)
        if source is not None or not local_edit(definition):
            return None

        def resolve(path, *, write):
            if not (target := mutation_target_path(tool, {"path": path}, definition=definition)):
                raise PermissionError("The current workspace grant does not allow restoring the selected file")
            return Path(target)

        return resolve

    def _deferred_candidates(self, entries, max_tool_rounds, *, schema_budget, schema_eager=None):
        if (self.coding_loop and max_tool_rounds > 1 and self._is_tool_allowed(FIND_TOOLS)
                and all(td.name != FIND_TOOLS for td, _ in entries)):
            eager = EAGER_CODING_TOOLS if schema_eager is None else schema_eager
            return [
                td for td, source in entries if self._tool_is_advertisable(td) and (
                    (isinstance(source, MCPToolSource) and source.deferred)
                    or (schema_budget and td.name not in eager)
                )
            ]
        return []

    def _deferred_catalog(self, entries, max_tool_rounds, *, schema_budget=0, schema_eager=None, exact_names=False):
        deferred, budget_error = self._plan_deferred_catalog(
            entries, max_tool_rounds, schema_budget=schema_budget, schema_eager=schema_eager, exact_names=exact_names,
        )
        if budget_error:
            raise budget_error
        return deferred

    def _plan_deferred_catalog(self, entries, max_tool_rounds, *, schema_budget, schema_eager=None, exact_names=False):
        """Build a catalog for contract matching and report an eager schema overflow."""
        if max_tool_rounds == 0:
            return None, None
        candidates = self._deferred_candidates(entries, max_tool_rounds, schema_budget=schema_budget, schema_eager=schema_eager)
        if not schema_budget:
            return (DeferredTools(candidates, self._is_tool_allowed) if candidates else None), None

        from llmcore.context.budgeting import estimate_tool_schema_tokens
        from llmcore.tokens import EstimateCounter

        hidden = {td.name for td in candidates}
        eager = convert_tools_to_llmcore([
            td for td, _ in entries if td.name not in hidden and self._tool_is_advertisable(td)
        ])
        available = {tool.name: tool for tool in convert_tools_to_llmcore(candidates)}
        counter = EstimateCounter()

        def fits(names):
            return estimate_tool_schema_tokens([*eager, *(available[name] for name in names)], counter=counter) <= schema_budget

        deferred = DeferredTools(candidates, self._is_tool_allowed, fits=fits, exact_names=exact_names) if candidates else None
        if deferred:
            eager.extend(convert_tools_to_llmcore([deferred.definition()]))
        floor = estimate_tool_schema_tokens(eager, counter=counter)
        if floor > schema_budget:
            return deferred, UnsettledTurn(
                "tool_schema_budget_exceeded", f"The required tool schemas need {floor} estimated tokens. "
                f"The configured tool schema budget is {schema_budget}.",
            )
        return deferred, None

    async def preview_context(
        self, message, system_prompt, *, workspace, recorded, planning, questions, swarm_scope,
        provider, model, attachments, handoff, guidance, omissions, automatic_handoff=False, pool=None, routes=(),
        fresh=False, pressure_preview=None, draft_context=None, guarded_input_limit=None, durable_tasks=True,
        host_validation_policy=HOST_TOOL_VALIDATION_POLICY, offload_file_feedback=False,
        dialogue_tool=None, pool_input_limit=0, revisioned_line_patches=False, response_token_reserve=None,
    ):
        """Build the opening Lite request with a local, inspection-only catalog."""
        from wairu.sessions.pool_input import pool_input_forecast
        from wairu.sessions.session_plans import CRITERIA_PLAN_TURN_VERSION, plan_proposal_tool, trusted_plan_read
        from wairu.sessions.session_tasks import TASK_READ, TASK_WRITE

        preview = getattr(self._llmcore, "preview_context_for_chat", None)
        if not _accepts_kwarg(preview, "local_only") or self._context_window is not None:
            raise ValueError("Draft preview requires llmcore local context preparation and native history")
        if response_token_reserve is not None and not _accepts_kwarg(preview, "response_token_reserve"):
            raise ValueError("Draft preview requires llmcore support for the recorded response-token reserve")
        entries = await asyncio.to_thread(
            self._aggregate_tools, local_only=bool(planning), preview_omissions=omissions,
        )
        if dialogue_tool is not None:
            if any(td.name == dialogue_tool.name for td, _ in entries):
                raise ValueError("A plugin conflicts with the conversation reader.")
            entries.append((dialogue_tool, None))
        registered_tools = ({id(td) for td, source in entries if type(source) is not LocalCouncilConsult}
                            if self._tool_catalog_permission is not None and self._rune_catalog is not None else set())
        plan_tool = None
        if planning:
            if not self.supports_planning():
                raise ValueError("Planning requires native tool feedback from the configured route")
            plan_tool = plan_proposal_tool(CRITERIA_PLAN_TURN_VERSION)
            entries = [(td, source) for td, source in entries if trusted_plan_read(td)]
            entries.append((plan_tool, None))
        else:
            skills = await asyncio.to_thread(self._local_skill_catalog, entries, workspace, self._skilldocs)
            if skills:
                entries.append((skills.definition(), None))
            if swarm_scope and (version := swarm_scope.get("task_proposals")):
                entries.extend((td, None) for td in lead_tools(version))
            if recorded and durable_tasks and self.recorded_task_policy(entries):
                tasks = {td.name: td for td in (TASK_READ, TASK_WRITE)}
                entries = [(tasks.get(td.name, td) if source is None else td, source) for td, source in entries]
        entries.extend((td, None) for td in questions)
        if recorded and (editor_reader := self._editor_line_reader(entries, workspace)):
            entries.append((editor_reader.definition(), None))
        if recorded and not planning:
            if self._output_reader_guard(entries, allow_flat=not (handoff or automatic_handoff)):
                entries.append((RecordedOutputReader.tool_definition(
                    RecordedOutputReader.read, handoff=bool(handoff or automatic_handoff), searchable=True,
                ), None))
            if self._mcp_output_sources(entries):
                entries.append((RecordedMCPOutputReader.tool_definition(RecordedMCPOutputReader.read), None))
            if self._program_config is not None:
                omissions.append("The program tool requires sandbox admission at send time")
            if offload_file_feedback and self._can_bind_saved_text_reader(entries):
                reader, source = self._resolve_tool("read_file", entries)
                if (reader is not None and source is None and _is_builtin_whole_file_reader(reader)
                        and self._is_tool_allowed("read_file") and self._is_tool_allowed(SAVED_TEXT_READ_TOOL)):
                    entries.append((saved_text_tool_definition(
                        SavedTextReader.read, file_feedback=True,
                        searchable=searchable_file_feedback(offload_file_feedback),
                    ), None))
            if (patch := self._patch_tool(entries, workspace, editor_mode=self._editor_patch_mode(),
                                          line_edits=revisioned_line_patches)) is not None:
                entries.append((patch, None))
        if registered_tools:
            entries = [(self._rune_catalog.inspect_policy(td) if id(td) in registered_tools else td, source)
                       for td, source in entries]
        if self.coding_loop:
            entries = [(_coding_builtin_defaults(td, source, host_validation_policy), source) for td, source in entries]
        schema_budget = 0 if planning else self.tool_schema_budget
        if schema_budget and self.tool_schema_eager is None:
            # A pinned schema budget preserves the user's budgeted catalog:
            # only the implicitly added local range reader is dropped here.
            entries = [(td, source) for td, source in entries if not _implicit_builtin_range_reader(td)]
        deferred = self._deferred_catalog(
            entries, self.max_tool_rounds, schema_budget=schema_budget, schema_eager=self.tool_schema_eager,
            exact_names=self.tool_search_exact_names,
        )
        definitions = ([td for td, _ in entries if td is plan_tool or self._tool_is_advertisable(td)]
                       if self.max_tool_rounds else [])
        if deferred:
            definitions = [td for td in definitions if td.name not in deferred.definitions]
            definitions.append(deferred.definition())
        request = {
            "current_user_query": message, "session_id": None if fresh else self._session_id,
            "system_message": None if self.system_message_sent else system_prompt,
            "local_only": True, "tools": convert_tools_to_llmcore(definitions),
            "extra_messages": self._build_attachment_messages(attachments),
            "history_handoff": handoff, "request_guidance": guidance,
            **({"response_token_reserve": response_token_reserve} if response_token_reserve is not None else {}),
        }
        tool_names = [td.name for td in definitions]
        provider, model = provider or self._provider, model or self._model
        check_pin = not fresh and (pressure_preview is not None or len(routes) > 1 or (pool and len(pool.offers) > 1))
        inspect_input = getattr(self._llmcore, "get_session_input_pin", None)
        pin = await inspect_input(self._session_id) if check_pin and callable(inspect_input) else None
        pressure = None
        if pressure_preview is not None:
            pressure = await pressure_preview(
                provider=provider, model=model, tools=request["tools"], prompt=message, guidance=guidance,
                attachments=request["extra_messages"], handoff=handoff, pool=pool,
            )
        if pool is None and not routes:
            if guarded_input_limit is not None and _accepts_kwarg(preview, "guarded_input_limit"):
                request["guarded_input_limit"] = guarded_input_limit
            details = await preview(provider_name=provider, model_name=model, **request)
            if pin is not None and pin != await inspect_input(self._session_id):
                raise ValueError("Conversation history changed during preview. Run /context again.")
            if draft_context is not None:
                draft_context.capture(details, request["tools"])
            return details, tool_names, pressure

        from llmcore.exceptions import ConfigError, RequiredContextOverflow

        offers = pool.offers if pool is not None else [{"instance": name, "model": model} for name, model in routes]
        loaded = self._llmcore.get_available_providers() if routes else ()
        candidates = []
        quoted_preparation = pool is not None and _accepts_kwarg(preview, "guarded_input_limit")
        forecast_input = quoted_preparation and pool_input_limit and _accepts_kwarg(preview, "guarded_output_limit")
        for offer in offers:
            candidate = {"offer": offer}
            candidates.append(candidate)
            route_request = request
            if quoted_preparation:
                route_request = dict(request, guarded_input_limit=offer["quote"]["input_limit"])
                candidate["preparation_basis"] = "guarded_input_limit"
            elif pool is not None:
                candidate["preparation_basis"] = "adapter_local_limit"
            if forecast_input:
                route_request["guarded_output_limit"] = offer["quote"]["output_limit"]
            if routes and offer["instance"] not in loaded:
                candidate["unavailable"] = f"Provider {offer['instance']} is unavailable. Check /auth or its configuration."
                continue
            try:
                details = await preview(provider_name=offer["instance"], model_name=offer["model"], **route_request)
            except RequiredContextOverflow as exc:
                candidate["context_overflow"] = {
                    "required_input_tokens": exc.required_input, "available_input_tokens": exc.available_input,
                }
                candidate["unavailable"] = (
                    f"Required input needs {exc.required_input:,} tokens with {exc.available_input:,} available locally."
                )
            except ConfigError:
                candidate["unavailable"] = "Local context preparation is unavailable for this route."
            else:
                if any(details.get(actual) != offer[expected] for actual, expected in (
                    ("configured_instance", "instance"), ("model", "model"), ("provider", "provider"),
                ) if expected in offer):
                    raise ValueError("Draft preparation resolved a different configured route")
                candidate["context"] = details
                if forecast_input:
                    candidate["native_input_forecast"] = pool_input_forecast(details, pool_input_limit)
                if draft_context is not None:
                    draft_context.capture(details, request["tools"])
        if pin is not None and pin != await inspect_input(self._session_id):
            raise ValueError("Conversation history changed during preview. Run the comparison again.")
        return candidates, tool_names, pressure

    async def _program_host(self, workspace, entries):
        mode = getattr(self.program_editor, "program_editor_mode", None)
        if (
            self._program_config is None or not self.coding_loop
            or ((self.editor_buffer_check is not None or self.editor_handoff is not None) and mode is None)
            or not self._retains_tool_requests()
        ):
            return None
        from wairu.sessions.coding_program import prepare_program_host

        return await prepare_program_host(
            self._program_config, workspace, entries, self._is_tool_allowed, self._hooks, editor_mode=mode,
        )

    async def program_admission(self, workspace):
        if self._program_config is None:
            return None
        from wairu.sessions.coding_program import enroll_program_profile

        entries = await asyncio.to_thread(self._aggregate_tools)
        host = await self._program_host(workspace, entries)
        return await enroll_program_profile(host) if host else None

    @scoped_spec_turn
    @_retain_coding_journal
    async def run_turn(
        self,
        message: str,
        system_prompt: str,
        *,
        max_tool_rounds: int | None = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        manual_route: bool = False,
        effort: str | None = None,
        listed_effort: bool = False,
        attachments: Optional[list[dict[str, Any]]] = None,
        attachment_references: bool = False,
        require_attachments: bool = False,
        receipts: CodingReceipts | None = None,
        history_handoff: Any = None,
        worker_inbox: WorkerInbox | None = None,
        iteration: int = 0,
        swarm_retry: tuple[str, dict[str, Any]] | None = None,
        swarm_recovery: tuple[LocalSwarm, LocalSwarm] | None = None,
        question_prompt=None,
        response_schema: ResponseSchema | None = None,
        response_repair_instruction: str = "",
        native_response_repair: bool = False,
        request_guidance: str | None = None,
        spec_workflow_scope: dict | None = None,
        research_response_reserve: int | None = None,
    ) -> ToolTurnResult:
        """Run one user/assistant turn, executing any tool calls.

        Args:
            message: The user-role message to send.
            system_prompt: The system prompt; only actually sent on the first
                ``chat()`` call of the dispatcher's lifetime (P5 fix).
            max_tool_rounds: Override the dispatcher's cap. Recorded turns use their admitted limit.
            provider: Per-turn provider override (F5 smart router).  Applies
                to EVERY ``chat()`` call of this turn (including tool-result
                feedback rounds); ``None`` keeps the dispatcher default.
            model: Per-turn model override (F5), same scope as ``provider``.
            attachments: Optional inline media (F12) — a list of image dicts
                (``{"data": base64, "media_type": ...}`` or ``{"url": ...}``)
                attached to THIS turn only, via the ``inline_images``
                convention on a user message submitted ahead of the turn text
                (so a vision model sees the image). Rides the first ``chat()``
                of the turn; silently dropped (with a warning) if the llmcore
                backend cannot carry ``extra_messages``. ``None`` = text-only,
                byte-identical to before.

        Returns:
            A :class:`ToolTurnResult`.
        """
        worker_turn = receipts if isinstance(receipts, RecordedWorkerTurn) else None
        required_read_choice = None
        if worker_turn and (worker_turn.opened.get("required_read_tool_opening")
                            or worker_turn.opened.get("required_read_tool_repair")):
            required_read_choice = ("read_file_ranges" if worker_turn.opened.get("required_read_tool_opening_batch")
                                    else "read_file_lines")
        live_advice = receipts.opened.get("participant_guidance", {}).get("live") if receipts else None
        owner_inbox = bool(receipts and receipts.steering_enabled)
        follow_input = owner_inbox or bool(live_advice)

        async def participant_pending():
            from wairu.sessions.participant_inbox import queued_participant_input

            return bool(live_advice and await asyncio.to_thread(queued_participant_input, receipts))

        host_validation_policy = receipts.opened.get("host_tool_validation") if receipts else HOST_TOOL_VALIDATION_POLICY
        from wairu.plugins.builtin.files import symbol_suggestion_scope
        from wairu.sessions.required_edits import (
            LAST_EDIT_BEFORE_VERIFIER,
            LAST_EDIT_GROUP_BEFORE_VERIFIER,
            LAST_EDIT_GROUP_LIMIT,
            LAST_EDIT_GROUP_REQUEST_LOCAL,
            LAST_EDIT_SOURCE_BYTES,
            NATIVE_EDIT_TOOLS,
            READ_EDIT_RECOVERY,
            READ_EDIT_REFRESHED,
            REQUIRED_EDIT_CHECK_GUIDANCE_VERSION,
            can_refresh_reserved_edit,
            capture_reserved_edit_refresh,
            edit_reminder,
            edit_reminder_paths,
            edit_requirement,
            last_edit_group_source,
            last_edit_source,
            matches_read_edit_recovery_call,
            observe_final_check_edits,
            read_recovery_editor,
            read_recovery_targets,
            required_edits_report,
        )
        from wairu.sessions.required_check import (
            CHECK_FINISH_PROMPT,
            CHECK_REMINDER_PROMPT,
            CHECK_REMINDER_VERSIONS,
            CHECKPOINT_NO_RESULT_PROMPT,
            CHECKPOINT_PROMPT,
            LOCAL_VERIFIER_FEEDBACK,
            REJECTED_PROPOSAL_CHECK_GUIDANCE,
            SMOKE_CHECK_FEEDBACK,
            STALL_CHECK_GUIDANCE,
            check_collection_guidance,
            check_conflict_detail,
            check_follows_rejected_proposal,
            check_follows_tool_stall,
            check_reminder_needed,
            check_still_needs_repair,
            check_summary_guidance,
            checkpoint_repair_prompt,
            focused_correction_editor,
            readiness_guidance,
            reserved_round_notice,
            required_check_report,
            scoped_verifier_schema,
            smoke_check_report,
            verifier_arguments,
            verifier_input_schema,
            verified_completion_evidence,
        )

        check_reminder_enabled = bool(
            self.coding_loop and receipts and coding_opening_version(receipts.opened) in CHECK_REMINDER_VERSIONS
        )
        edit_paths = receipts.opened.get("required_edit_paths") if receipts else None
        if edit_paths:
            system_prompt = f"{system_prompt}\n\n{edit_requirement(edit_paths)}"
        if receipts and receipts.stream_category == "coding":
            if "max_tool_rounds" in receipts.opened or "tool_limit_synthesis" in receipts.opened:
                admitted = receipts.admitted_tool_round_limit
                if max_tool_rounds is not None and max_tool_rounds != admitted:
                    raise UnsettledTurn("contract_changed", "The turn has a different recorded tool round limit")
                max_tool_rounds = admitted
            elif max_tool_rounds is None:
                max_tool_rounds = DEFAULT_TOOL_ROUNDS
        if max_tool_rounds is None:
            max_tool_rounds = self.max_tool_rounds
        ordinary_round_limit = max_tool_rounds
        findings_limit = receipts.opened.get("findings_repair_limit", 0) if receipts else 0
        if check_reminder_enabled and receipts.check_round_reserved:
            ordinary_round_limit -= 1
        reserves_check = ordinary_round_limit < max_tool_rounds
        synthesis_policy = (receipts.opened.get("tool_limit_synthesis") if receipts else
                            TOOL_LIMIT_SYNTHESIS_POLICY if self._tool_limit_synthesis else None)
        worker_signal = worker_synthesis_signal(synthesis_policy)
        limit_synthesis = self.coding_loop and (worker_signal is not None or synthesis_policy in TOOL_LIMIT_SYNTHESIS_POLICIES)
        repair_empty = limit_synthesis and response_schema is None and (
            worker_signal is not None or synthesis_policy == TOOL_LIMIT_SYNTHESIS_POLICY
        )
        limit_reached = receipts.tool_round_limit_reached if receipts and limit_synthesis else None
        output_limit = receipts.opened.get("max_output_tokens") if receipts else None
        route_options: dict[str, Any] = {}
        output_instance, output_model = None, None
        if output_limit is not None and receipts.stream_category == "swarm-turn":
            route = self._member_route
            if route is None or self._spend_guard or route.openrouter_quote:
                raise UnsettledTurn("contract_changed", "The recorded worker output limit requires a direct route")
            output_instance, output_model = route.instance or route.provider, route.model
        elif manual_route or output_limit is not None:
            from wairu.repl.route_picker import route_request

            if output_limit is not None and not manual_route:
                defaults = self._llmcore.config.get("llmcore", {})
                provider = provider or self._provider or defaults.get("default_provider")
                if provider:
                    instance = self._llmcore.get_provider(provider)
                    model = model or self._model or instance.default_model
            if not provider or not model or self._coding_pool or self._member_route or self._spend_guard:
                raise UnsettledTurn("contract_changed", "The selected model settings require a direct route")
            if not self._supports_chat_field("target") or (effort and not _accepts_kwarg(self._llmcore.chat, "effort")):
                raise UnsettledTurn("contract_changed", "This llmcore client cannot pin the selected model and effort")
            route_options = route_request(self._llmcore, provider, model, effort, listed_effort=listed_effort)
            output_instance, output_model = provider, model
        reasoning_limit = receipts.opened.get("reasoning_tokens", 0) if receipts else 0
        output_options = self.recorded_output_options(
            output_limit, output_instance, output_model, receipts.opened.get("response_token_reserve") if receipts else None,
            reasoning_tokens=reasoning_limit,
        )
        if reasoning_limit and receipts.stream_category == "coding" and (retry := receipts.opened.get("context_retry_target")):
            from llmcore.routing.models import Target

            target = Target.parse(retry)
            retry_options = direct_output_token_options(
                self._llmcore, target.instance or target.provider, target.model, output_limit, reasoning_tokens=reasoning_limit,
            )
            if any(output_options.get(key) != value for key, value in retry_options.items()):
                raise UnsettledTurn("reasoning_limit_unavailable", "The context retry route requires different output-limit parameters")
        route_options.update(output_options)
        if research_response_reserve is not None:
            route_options["response_token_reserve"] = research_response_reserve
        if worker_turn:
            from wairu.sessions.swarm_compaction import worker_context_reserves

            if reserves := worker_context_reserves(receipts.opened):
                if not self._supports_chat_field("context_reserves"):
                    raise UnsettledTurn("contract_changed", "This llmcore client cannot restore worker context reserves")
                from llmcore.context import ContextReserves

                route_options["context_reserves"] = ContextReserves(**reserves)
        if response_schema and not response_repair_instruction:
            raise ValueError("Structured output requires a correction instruction")
        if receipts and (
            (response_schema.record if response_schema else None)
            != (receipts.response_schema.record if receipts.response_schema else None)
        ):
            raise UnsettledTurn("contract_changed", "The recorded turn requires its admitted output contract")
        guarded_worker = worker_turn and worker_turn.worker.guarded
        # [wairu.protocol] tools_disabled_stream_rejection: a recorded,
        # direct, unguarded native worker turn shares the foreground
        # tools-disabled rejection receipt boundaries.  Its pinned
        # MemberRoute proves the route without a spend guard, so the
        # predicate admits the normal exact live route instead of
        # requiring no member route at all.
        direct_unguarded_worker = bool(
            worker_turn and worker_turn.worker.native_stream and not guarded_worker
            and self._spend_guard is None and self._coding_pool is None
            and self._member_route == worker_turn.worker.route
        )
        if guarded_worker and (
            not self.coding_loop or self._request_schedule is None or not self._spend_guard
            or self._spend_guard.owner != worker_turn.worker.owner(worker_turn.worker.generation)
            or (self._coding_pool or self._member_route) != worker_turn.worker.route
            or getattr(self._llmcore, "supports_saved_stream_tool_results", False) is not True
        ):
            raise UnsettledTurn("contract_changed", "The worker requires its admitted scheduled native stream")
        if worker_turn and not guarded_worker and (
            not self.coding_loop or self._spend_guard is not None or self._request_schedule is None
            or self._member_route != worker_turn.worker.route or not self._retains_tool_requests()
            or not self._supports_required_feedback()
        ):
            raise UnsettledTurn("contract_changed", "The worker requires its admitted native tool protocol")
        if receipts and receipts.budget_id and (
            self._spend_guard is None or self._spend_guard.budget != receipts.budget_id
            or (self._member_route is None and self._coding_pool is None) or attachments
            or receipts.pool != self._coding_pool
            or self._context_window is not None or not self.supports_native_tool_feedback()
            or not self._retains_tool_requests()
            or getattr(self._llmcore, "supports_saved_guarded_streams", False) is not True
        ):
            raise UnsettledTurn("contract_changed", "Budgeted coding requires an admitted native saved-stream route")
        handoff = history_handoff
        if handoff is not None:
            from wairu.sessions.coding_handoff import supports_handoff

            if receipts is not None or self._context_window is not None or not supports_handoff(self._llmcore):
                raise ValueError("The local handoff requires compatible Lite session preparation")
        if receipts and (receipts.active_handoff or receipts.opened.get("compaction")):
            from wairu.sessions.coding_handoff import attached_handoff

            if self._context_window is not None or (worker_inbox is not None and not worker_turn):
                raise UnsettledTurn("handoff_unavailable", "The recorded handoff requires native session preparation")
            if receipts.active_handoff:
                handoff = await attached_handoff(self._llmcore, receipts, self._session_id)
        instructions = receipts.opened.get("workspace_instructions") if receipts else None
        guidance = (instructions["text"] or None) if instructions else request_guidance
        prior_dialogue = request_guidance if receipts and receipts.opened.get("prior_dialogue") else None
        if prior_dialogue and instructions:
            from wairu.sessions.darwin_dialogue import lite_dialogue_guidance

            guidance = lite_dialogue_guidance(guidance, prior_dialogue)
        guidance = guidance or None
        if (guidance or instructions) and (
            self._context_window is not None or not supports_request_guidance(self._llmcore)
        ):
            raise UnsettledTurn("instructions_unavailable", "Workspace instructions require compatible llmcore preparation")

        saved_answer_only = bool(receipts and receipts.saved_answer_only)
        if saved_answer_only and (self._moderation is not None
                                  or (receipts.opened.get("compaction") and receipts.context_pressure is None)):
            raise SavedAnswerNeedsReview
        recovered = await self._lookup_saved_completion(receipts) if receipts else None
        # Remote recovery observes the same input moderation as a fresh model
        # call. A saved-answer-only view is a local read.
        checked_recovery = bool(receipts and recovered is None and not saved_answer_only and receipts.has_stored_response())
        if checked_recovery:
            blocked = await self._moderate_input(message)
            if blocked is not None:
                raise UnsettledTurn("policy_blocked", "Current moderation blocks the accepted OpenAI response")
            recovered = await self._lookup_saved_completion(receipts, allow_remote=True)
        if receipts:
            if recovered is None and receipts.inflight is not None:
                if saved_answer_only:
                    raise SavedAnswerNeedsReview
                await receipts.recover_unsent_provider_attempt()
            receipts.check_pending(allow_saved_completion=recovered is not None)

        # SF-1: pre-flight moderation on the turn input, BEFORE any LLM call.
        # A BLOCK stops the turn here with a typed, user-visible result and
        # zero cost — no chat(), no tools.  Disabled (the default) is a no-op.
        blocked = None if checked_recovery else await self._moderate_input(message)
        if blocked is not None:
            if receipts and (receipts.steps or recovered):
                raise UnsettledTurn("policy_blocked", "Current moderation blocks the saved turn")
            return ToolTurnResult(
                response_text=f"Blocked by moderation: {blocked.reason}",
                moderation=blocked,
                structured_output=response_schema.result(AnswerCheck("moderation_blocked"), False)
                if response_schema else None,
            )

        # F12: one run_turn == one usage turn (may span several LLM calls).
        self._usage_tally.begin_turn()

        # PR-1: aggregate the direct tool list with all tool sources.  Run
        # off the event loop: a source may lazily connect on first listing
        # (e.g. an MCP spawn + handshake, up to its connect timeout), and
        # blocking here would freeze the REPL and every other task sharing
        # the loop (fly/daemon heartbeats, monitors) for the whole connect.
        guarded_peers = bool(worker_turn and worker_turn.worker.peer_effects)
        planning = bool(receipts and receipts.planning)
        advice_turn = bool(receipts and receipts.opened.get("participant_guidance"))
        plan_tool = None
        if planning:
            from wairu.sessions.session_plans import plan_proposal_tool, trusted_plan_read

            if not self.supports_planning():
                raise UnsettledTurn("contract_changed", "Planning requires recorded native tool feedback")
            plan_tool = plan_proposal_tool(receipts.session_profile)
        tool_entries = await asyncio.to_thread(
            self._aggregate_tools, **({"guarded_peers": True} if guarded_peers else {}),
            **({"local_only": True} if planning or advice_turn else {}),
            **({"swarm_recovery": swarm_recovery} if swarm_recovery else {}),
        )
        if receipts and (lookup := receipts.opened.get("dialogue_lookup")):
            from wairu.sessions.dialogue_lookup import DIALOGUE_LOOKUP_TOOL, dialogue_lookup_definition

            if any(td.name == DIALOGUE_LOOKUP_TOOL for td, _ in tool_entries):
                raise UnsettledTurn("contract_changed", "A plugin conflicts with the admitted conversation reader.")
            tool_entries.append((dialogue_lookup_definition(
                receipts.journal, receipts.workspace, receipts.parent, before_turn=receipts.id,
                client=self._llmcore, admission=lookup,
                allow_file_read=self.dialogue_file_authority(receipts.workspace, tool_entries),
            ), None))
        if receipts and (scope := receipts.opened.get("private_council_scope")):
            live_council = next((source for _, source in tool_entries if type(source) is LocalCouncilConsult), None)
            if live_council is None or live_council.recorded_scope() != scope:
                tool_entries = [(td, source) for td, source in tool_entries if type(source) is not LocalCouncilConsult]
                if not any(td.name == COUNCIL_CONSULT_TOOL for td, _ in tool_entries):
                    replay_council = LocalCouncilConsult.recovery_catalog(scope)
                    tool_entries.extend((td, replay_council) for td in replay_council.get_tool_definitions())
        tool_entries = [
            (td, source) for td, source in tool_entries
            if td.name not in MANAGED_JOB_TOOLS or not _native_managed_plugin(td) or (
                source is None and self.coding_loop and _recorded_managed_scope(td, receipts)
            )
        ]
        tool_entries = [(td, source) for td, source in tool_entries
                        if td.name not in SWARM_JOB_APPROVAL_TOOLS or not _native_job_plugin(td, td.name)
                        or (source is None and self.coding_loop and _recorded_swarm_job_store(td, receipts, self._hooks))]
        if receipts:
            tool_entries = [(_recorded_swarm_result_definition(td, receipts), source) for td, source in tool_entries
                            if _swarm_review_admitted(td, receipts) and (
                                type(source) is not LocalCouncilConsult
                                or ((receipts.interactive or receipts.opened.get("private_council_scope"))
                                    and host_validation_policy in TOOL_POLICY_BINDING_POLICIES)
                            )]
        job_waits = [td for td, source in tool_entries if source is None and td.name in JOB_WAIT_TOOLS
                     and _native_job_plugin(td, td.name)]
        review_jobs = next((_recorded_job_store(td, receipts, WAIT_SWARM) for td in job_waits
                            if receipts and receipts.interactive and td.name == WAIT_SWARM), None)
        if planning:
            tool_entries = [(td, source) for td, source in tool_entries if trusted_plan_read(td)]
            tool_entries.append((plan_tool, None))
        expected_runtime = saved_mcp_attempt = None
        if receipts:
            previous_attempt = (recovered[0] if recovered else receipts.provider_attempt) or {}
            previous_completion = previous_attempt.get("completion") or {}
            expected_runtime = (receipts.steps[max(receipts.steps)]["runtime"] if receipts.steps else
                                previous_completion.get("runtime"))
            if expected_runtime and previous_attempt.get("tool_inventory", {}).get("runtime") == expected_runtime:
                saved_mcp_attempt = previous_attempt
                if receipts.stream_category == "coding":
                    self._restore_recorded_range_reader(tool_entries, previous_attempt)
        mcp_catalog_sha256 = None
        mcp_catalog_names = None
        mcp_catalog_blocked_names = None
        if receipts and receipts.stream_category == "coding":
            from wairu.sessions.mcp_recovery import project_recorded_mcp_catalog

            # Tools derived from MCP sources must use the recovered scope too.
            mcp_catalog, blocked_mcp, excluded = project_recorded_mcp_catalog(
                (td for td, _ in tool_entries), saved_mcp_attempt, self._tool_is_advertisable,
            )
            if excluded:
                tool_entries = [(td, source) for td, source in tool_entries if td.name not in excluded]
            mcp_catalog_sha256 = contract_digest(mcp_catalog)
            mcp_catalog_names = sorted(mcp_catalog)
            mcp_catalog_blocked_names = sorted(blocked_mcp)
        skills = None
        skilldocs = self._skilldocs if not receipts or receipts.opened.get("local_skills") == GRIMOIRE_SKILLDOC_PROFILE else None
        if self._local_skills and not planning and not worker_turn and (receipts is None or receipts.opened.get("local_skills")):
            skills = await asyncio.to_thread(
                self._local_skill_catalog, tool_entries, Path(receipts.workspace) if receipts else Path.cwd(), skilldocs,
            )
            if skills:
                tool_entries.append((skills.definition(), None))
        if worker_turn and worker_turn.worker.task_board:
            names = {tool.name for tool in BOARD_TOOLS}
            if (any(td.name in names for td, _ in tool_entries)
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("contract_changed", "The recorded task board requires native tools without tool hooks or name collisions")
            tool_entries.extend((tool, None) for tool in BOARD_TOOLS)
        if worker_turn and await asyncio.to_thread(allows_findings, worker_turn.worker):
            if (any(td.name in {FINDING_TOOL.name, FINDING_INBOX.name} for td, _ in tool_entries)
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("contract_changed", "Tower findings require the recorded native tool")
            tool_entries.extend(((FINDING_TOOL, None), (FINDING_INBOX, None)))
        if worker_turn and (definitions := survey_tools(worker_turn.worker)):
            if (any(td.name == tool.name for td, _ in tool_entries for tool in definitions)
                    or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("contract_changed", "Tower surveys require the recorded native tools")
            tool_entries.extend((tool, None) for tool in definitions)
        if worker_turn and (worker_turn.worker.tower_context or {}).get("findings"):
            if (any(td.name == PLAN_FINDINGS.name for td, _ in tool_entries)
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("contract_changed", "Tower plan findings require the recorded native tool")
            tool_entries.append((PLAN_FINDINGS, None))
        if receipts and receipts.interactive and (lead_version := receipts.opened.get("swarm_scope", {}).get("task_proposals")):
            definitions = lead_tools(lead_version)
            names = {tool.name for tool in definitions}
            if not self.supports_board_proposals() or any(td.name in names for td, _ in tool_entries):
                raise UnsettledTurn("contract_changed", "Restore the admitted coordinator task proposal tools")
            tool_entries.extend((tool, None) for tool in definitions)
        if isinstance(receipts, CodingReceipts) and (receipts.task_policy is not None or receipts.headless_task_profile):
            from wairu.sessions.session_tasks import TASK_READ, TASK_WRITE

            task_policy = (self.recorded_task_policy(tool_entries)
                           if max_tool_rounds or not receipts.headless_task_profile else None)
            if task_policy != receipts.task_policy:
                raise UnsettledTurn("contract_changed", "Restore the admitted built-in task tools and item limit")
            if task_policy is not None:
                tasks = {tool.name: tool for tool in (TASK_READ, TASK_WRITE)}
                tool_entries = [(tasks.get(td.name, td) if source is None else td, source) for td, source in tool_entries]
        if receipts and receipts.questions_enabled:
            question_tools = recorded_question_tools(receipts)
            names = {tool.name for tool in question_tools}
            if not self.supports_interactive_questions() or any(td.name in names for td, _ in tool_entries):
                raise UnsettledTurn("contract_changed", "The admitted question tool requires native feedback and no tool hooks or name collision")
            tool_entries.extend((tool, None) for tool in question_tools)
        if receipts and receipts.opened.get("editor_reader") == EDITOR_READER_VERSION:
            editor_reader = self._editor_line_reader(tool_entries, receipts.workspace)
            if editor_reader is None:
                state = "editor_handoff_pending" if receipts.opened.get("editor_edit_handoff") else "editor_buffer_unavailable"
                raise UnsettledTurn(state, "Resume this turn from an ACP editor with the admitted file reads")
            tool_entries.append((editor_reader.definition(), None))
        output_reader = None if planning else self._output_reader(receipts, tool_entries)
        if output_reader:
            tool_entries.append((output_reader.definition(), None))
        history_readers = []
        if worker_turn and (worker_turn.iteration or worker_turn.worker.forked):
            from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY
            from wairu.sessions.swarm_search_archive import READ_WORKER_SEARCH

            if "worker_read_archive_through" in worker_turn.opened:
                history_readers.append(self._saved_text_reader(worker_turn, tool_entries, archive=READ_WORKER_HISTORY))
            if (worker_turn.opened.get("compaction") or {}).get("recall_search_hits") is True:
                history_readers.append(self._saved_text_reader(worker_turn, tool_entries, archive=READ_WORKER_SEARCH))
        if saved_reader := self._saved_text_reader(receipts, tool_entries):
            tool_entries.append((saved_reader.definition(), None))
        tool_entries.extend((reader.definition(), None) for reader in history_readers if reader)
        if not planning and (command_reader := self._saved_command_reader(receipts, tool_entries)):
            tool_entries.append((command_reader.definition(), None))
        mcp_reader = None
        if receipts and not planning and receipts.opened.get("mcp_output") == MCP_OUTPUT_VERSION:
            mcp_sources = self._mcp_output_sources(tool_entries)
            if mcp_sources:
                owner = self._session_id

                def allowed_mcp_output(record):
                    name = record["tool"]
                    source = mcp_sources.get(name)
                    return (self._session_id == owner and source is not None and source in self._sources
                            and self._is_tool_allowed(name)
                            and self._is_tool_allowed(READ_MCP_OUTPUT)
                            and source.has_current_tool_contract(name, record["source_contract"]))

                mcp_reader = RecordedMCPOutputReader(receipts, allowed_mcp_output)
                tool_entries.append((mcp_reader.tool_definition(mcp_reader.read), None))
        if receipts and (profile := receipts.program_profile):
            from wairu.sessions.coding_program import (
                CodingProgram,
                enroll_program_profile,
                program_definition,
            )

            if receipts.program_editor_mode != getattr(self.program_editor, "program_editor_mode", None):
                raise UnsettledTurn("editor_handoff_pending", "Resume with the recorded program's editor mode and file access")
            host = await self._program_host(receipts.workspace, tool_entries)
            if host is None or await enroll_program_profile(host) != profile:
                raise UnsettledTurn("contract_changed", "The recorded program sandbox or native binding policy changed")
            tool_entries.append((program_definition(profile["bindings"]), CodingProgram(host, self.program_editor)))
        if receipts and receipts.step_scoped and receipts.stream_category == "coding" and not planning:
            editor_mode = self._recorded_patch_editor_mode(receipts)
            line_edits = receipts.opened.get("revisioned_line_patches") is True
            patch = None
            if editor_mode:
                patch = self._patch_tool(tool_entries, receipts.workspace, editor_mode=editor_mode, line_edits=line_edits)
                if patch is None:
                    raise UnsettledTurn("contract_changed", "Restore the admitted built-in editor patch tool")
            elif not receipts.opened.get("editor_buffer_guard"):
                patch = self._patch_tool(tool_entries, receipts.workspace, line_edits=line_edits)
            if patch is not None:
                tool_entries.append((patch, None))
        reader, reader_source = self._resolve_tool("read_file_lines", tool_entries)
        # New worker turns keep their numbered page eligibility even with annotation recovery disabled.
        scoped_worker_reader = worker_turn is not None and "compact_tool_annotations" in worker_turn.opened
        trusted_file_reader = (
            (reader_source is None and _is_builtin_file_reader(reader))
            or (scoped_worker_reader and _direct_numbered_reader(reader, reader_source, worker=True))
        )
        if self.coding_loop:
            tool_entries = [(_coding_builtin_defaults(td, source, host_validation_policy), source)
                            for td, source in tool_entries]
        tool_entries = [(spec_tool_definition(td) if source is None else td, source) for td, source in tool_entries]
        if isinstance(receipts, CodingReceipts) and receipts.revisioned_file_reads:
            tool_entries = [(_revisioned_file_tool(td, source), source) for td, source in tool_entries]
        verifier_opening = receipts.opened if receipts and receipts.opened.get("verifier_only_run_command") else None
        if verifier_opening is not None:
            shells = [(td, source) for td, source in tool_entries if td.name == "run_command"]
            if (len(shells) != 1 or shells[0][1] is not None or not _is_builtin_shell(shells[0][0])
                    or shells[0][0].execution_target == "remote"):
                raise UnsettledTurn("contract_changed", "Verifier-only run_command requires the built-in local shell")
            shell = shells[0][0]
            schema, description = scoped_verifier_schema(verifier_opening)
            scoped_shell = replace(shell, parameters=schema, description=description)
            tool_entries = [(scoped_shell if td is shell else td, source) for td, source in tool_entries]
        repair_focus = receipts.opened.get("headless_repair_focus") if receipts else None
        if repair_focus:
            from wairu.sessions.repair_focus import focus_tools, focused_definition, matches_repair_focus

            focused_names = focus_tools(repair_focus)
            focused = [(td, source) for td, source in tool_entries if td.name in focused_names]
            if (len(focused) != len(focused_names) or {td.name for td, _ in focused} != focused_names
                    or any(source is not None or not self._tool_is_advertisable(td) for td, source in focused)
                    or not _direct_numbered_reader(*self._resolve_tool("read_file_lines", focused), worker=False)
                    or not local_edit(self._resolve_tool(repair_focus["editor"], focused)[0])):
                raise UnsettledTurn("contract_changed", "Restore the built-in reader, editor and verifier for focused repair")
            tool_entries = [(focused_definition(td, repair_focus), source) for td, source in focused]
        # Keep blocked definitions available for diagnosis if a model invents a call.
        if advice_turn:
            from wairu.sessions.participant_guidance import participant_patch, participant_reader

            selection = receipts.opened["participant_guidance"]
            tool_entries = [(td, source) for td, source in tool_entries
                            if participant_reader(td, source) or participant_patch(td, source, selection)]
            if selection.get("patch_paths") and not any(bound_patch(td) for td, _ in tool_entries):
                raise UnsettledTurn("contract_changed", "Reviewed participant edits need the built-in workspace patch tool.")
            if selection.get("consult") and self._participant_check is not None:
                from wairu.sessions.participant_consult import ParticipantConsult

                tool_entries.extend((definition, None) for definition in ParticipantConsult(selection["consult"]).definitions())
            plan_tool = None
        focus_reads = worker_turn.focused_edit_read_rounds if worker_turn else None
        focused_read_recovery = worker_turn is not None and (
            worker_turn.opened.get("focused_anchor_read_retry") or worker_turn.opened.get("focused_revision_read_retry")
        )
        worker_editors = frozenset()
        if focus_reads is not None:
            from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

            worker_editors = WORKTREE_EDITS | {PATCH_FILES}
            focused_tools = worker_editors
            if focus_reads or focused_read_recovery:
                focused_tools |= {"read_file_lines"}
            if host_validation_policy in BATCH_PATCH_REVISION_POLICIES:
                focused_tools |= {"read_file_ranges"}
            tool_entries = [(td, source) for td, source in tool_entries if td.name in focused_tools]
        schema_budget = 0 if planning or advice_turn or repair_focus else (
            receipts.opened.get("tool_schema_budget", 0) if receipts else self.tool_schema_budget
        )
        schema_eager = receipts.opened.get("tool_schema_eager") if receipts else self.tool_schema_eager
        schema_eager = frozenset(schema_eager) if schema_budget and schema_eager is not None else None
        exact_names = bool(schema_budget) and (
            receipts.opened.get("tool_search_exact_names", False) if receipts else self.tool_search_exact_names
        )
        if schema_budget and schema_eager is None and worker_turn is None:
            # A pinned schema budget preserves the user's budgeted catalog:
            # only the implicitly added local range reader is dropped here.
            tool_entries = [(td, source) for td, source in tool_entries if not _implicit_builtin_range_reader(td)]
        advertised = [td for td, _src in tool_entries if self._tool_is_advertisable(td) or td is plan_tool]
        catalog_rounds = min(max_tool_rounds, 1) if schema_budget and focus_reads is not None else max_tool_rounds
        deferred, opening_budget_error = self._plan_deferred_catalog(
            tool_entries, catalog_rounds,
            schema_budget=schema_budget, schema_eager=schema_eager, exact_names=exact_names,
        )
        if opening_budget_error and not expected_runtime:
            raise opening_budget_error
        search = deferred.definition() if deferred else None
        resumed_worker = bool(worker_inbox and worker_inbox.checkpoint)
        if deferred:
            tool_entries.append((search, None))
            advertised.append(search)

        def replay_tool_selection():
            # The latest round is replayed by dispatch. Earlier choices only
            # apply after the matching catalog and its budget are known.
            if deferred and receipts:
                for step in range(max(receipts.steps, default=0)):
                    deferred.observe(
                        receipts.results[receipts.call_key(step, call["id"])]["result"]
                        for call in receipts.steps[step]["calls"]
                    )

        def active_catalog(definitions):
            if deferred:
                definitions = [td for td in definitions if td.name not in deferred.definitions]
                definitions.extend(deferred.active_definitions())
            return convert_tools_to_llmcore(definitions) or None

        if resumed_worker:
            replay_tool_selection()
        llmcore_tools = active_catalog(advertised) if max_tool_rounds > 0 and (not receipts or resumed_worker) else None

        # F12: an image/media attachment rides the FIRST chat of the turn as an
        # extra user message carrying inline_images metadata (None otherwise).
        recorded_images = attachment_references or bool(attachments and receipts and receipts.image_limits)
        required_images = require_attachments or recorded_images
        if required_images:
            from llmcore.routing.models import Target

            from wairu.sessions.coding_handoff import restore_offloaded_images
            from wairu.sessions.handoff_images import require_vision_route

            if recorded_images and (not receipts or not receipts.interactive):
                raise UnsettledTurn("image_unavailable", "Recorded images require an interactive Lite turn")
            try:
                self.require_attachment_route(provider or self._provider, model or self._model)
                if retry := receipts and receipts.opened.get("context_retry_target"):
                    target = Target.parse(retry)
                    require_vision_route(self._llmcore, target.instance or target.provider, target.model)
                if attachment_references:
                    pin = receipts.opened.get("history_handoff")
                    if not pin:
                        raise ValueError("The recorded attachment requires its original handoff")
                    refs = [image["saved_ref"] for image in attachments or () if "saved_ref" in image]
                    images = iter(await restore_offloaded_images(
                        self._llmcore, receipts.journal, receipts.workspace, receipts.parent, self._session_id, refs, pin=pin,
                    ))
                    attachments = [next(images) if "saved_ref" in image else image for image in attachments]
            except (OSError, ValueError) as exc:
                raise UnsettledTurn("image_unavailable", str(exc)) from exc
        attachment_messages = self._build_attachment_messages(attachments)
        if required_images and not attachment_messages:
            raise UnsettledTurn("image_unavailable", "Could not prepare the required image attachments")

        if resumed_worker:
            # Recovery may regrant a peer capability revoked before the saved request.
            # Re-advertise only the original schemas, in their original order.
            current = {t.name: t for t in llmcore_tools or []}
            saved = worker_inbox.checkpoint["tools"]
            saved_names = [t["name"] for t in saved]
            llmcore_tools = [current[name] for name in saved_names if name in current] or None
            if saved != [tool.model_dump(mode="json") for tool in llmcore_tools or []]:
                eligible = {td.name: td for td in advertised if td.name in current}
                ordered = [eligible[name] for name in saved_names if name in eligible]
                for definitions in _historical_local_tool_catalogs(ordered):
                    prior = convert_tools_to_llmcore(definitions)
                    if saved == [tool.model_dump(mode="json") for tool in prior]:
                        llmcore_tools = prior or None
                        tool_entries = _bind_recovered_tool_definitions(tool_entries, definitions)
                        break
        request_text = message
        request_options: dict[str, Any] = {"extra_messages": attachment_messages}
        if required_images:
            request_options["require_inline_images"] = True
        if (
            worker_inbox and worker_inbox.checkpoint and "required_feedback_start" in worker_inbox.checkpoint
            and not self._supports_required_feedback()
        ):
            raise SteeringError("The saved worker feedback requires a compatible llmcore")
        tools_executed: list[dict[str, Any]] = []
        pending_approvals: list[dict[str, Any]] = []
        call_owners: dict[str, set[str | None]] = {}
        verify_owner = (receipts.step_scoped if receipts else self._context_window is None) and self._retains_tool_requests()
        exclusive = {td.name for td, _ in tool_entries if getattr(td, "exclusive", False) is True}
        runtime_digest = ""
        native_read_advice_version = None
        literal_edit_feedback = False
        verifier_preflight = False
        repair_tools = (
            self.coding_loop and self._context_window is None and self._retains_tool_requests()
            and getattr(self._llmcore, "supports_tool_proposal_validation", False) is True
        )
        diagnose_proposals = host_validation_policy in TOOL_DIAGNOSIS_POLICIES
        sdk_proposal_issues = diagnose_proposals and getattr(self._llmcore, "supports_tool_proposal_issues", False) is True
        schema_limits = (host_validation_policy in TOOL_SCHEMA_POLICIES
                         and getattr(self._llmcore, "supports_tool_proposal_schema_limits", False) is True)
        schema_fields = (schema_limits and host_validation_policy in TOOL_SCHEMA_FIELD_POLICIES
                         and getattr(self._llmcore, "supports_tool_proposal_schema_fields", False) is True)
        argument_hints = bool(receipts and receipts.opened.get("native_argument_repair_hint"))
        foreground_hints = argument_hints and worker_turn is None
        if foreground_hints and getattr(self._llmcore, "supports_tool_proposal_string_constraints", False) is not True:
            raise UnsettledTurn("contract_changed", "The recorded argument diagnostics require a compatible llmcore")
        schema_strings = schema_fields and foreground_hints
        enum_repair_policy = receipts.opened.get("native_argument_enum_repair_hint") if receipts else None
        schema_enums = bool(enum_repair_policy)
        if schema_enums and (not schema_fields or getattr(self._llmcore, "supports_tool_proposal_enum_constraints", False) is not True):
            raise UnsettledTurn("contract_changed", "The recorded enum diagnostics require a compatible llmcore")
        include_error_code = host_validation_policy in (TYPED_HOST_TOOL_VALIDATION_POLICY, *FLAT_TOOL_REPAIR_POLICIES)
        repair_flat_proposal = (self.coding_loop and host_validation_policy in FLAT_TOOL_REPAIR_POLICIES
                                and not self.supports_native_tool_feedback())
        paired_flat_feedback = self._uses_paired_flat_feedback()
        start = 0
        output_redraft_policy = receipts.opened.get("output_limit_redraft") if receipts else None
        output_redraft = output_redraft_policy in OUTPUT_LIMIT_REDRAFT_POLICIES
        checked_summary_policy = bool(worker_turn and worker_turn.opened.get("checked_draft_summary_retry"))
        report_output_limit = bool(receipts and receipts.reports_output_limit)
        recognize_cutoff = bool(receipts and receipts.recognizes_empty_cutoff)
        if receipts:
            if receipts.compact_feedback and not self._supports_required_feedback():
                raise UnsettledTurn("contract_changed", "Saved compact feedback requires a compatible llmcore")
            if receipts.interactive and not receipts.steps and not recovered:
                history = await saved_history(self._llmcore, self._session_id, allow_empty=True)
                if history != receipts.opened["history"]:
                    raise UnsettledTurn("history_changed", "The saved llmcore history changed before dispatch")
            active_provider = None
            if not (self._coding_pool and (worker_turn or receipts.headless_pool_scope)):
                from llmcore.exceptions import ConfigError

                try:
                    active_provider = self._llmcore.get_provider(
                        self._member_route.instance if worker_turn and self._member_route else provider or self._provider,
                    )
                except ConfigError:
                    # Foreground pool records retain the old runtime identity
                    # when it resolves. Dispatch and spending use the pool.
                    if self._coding_pool is None:
                        raise
            runtime = {
                "provider": active_provider.get_name() if active_provider else None,
                "model": model or self._model or (active_provider.default_model if active_provider else None),
                "native_feedback": self.supports_native_tool_feedback(),
                "system": system_prompt,
                "continuation": self._continuation,
                "round_limit": max_tool_rounds,
                "exclusive": sorted(exclusive),
                "tools": _runtime_tool_contract(advertised, host_validation_policy=host_validation_policy),
            }
            from wairu.sessions.workspace_shell import WorkspaceShellError

            local_shell, source = self._resolve_tool("run_command", tool_entries)
            background, background_source = self._resolve_tool(START_JOB, tool_entries)
            owners = (
                ("workspace_shell", local_shell.handler.__self__ if source is None and _is_builtin_shell(local_shell) else None),
                ("workspace_background", _native_job_plugin(background, START_JOB) if background_source is None else None),
            )
            try:
                for name, owner in owners:
                    if owner is not None and owner.workspace_shell is not None:
                        runtime[name] = owner.workspace_shell.pin(Path(receipts.workspace))
            except (OSError, WorkspaceShellError) as exc:
                raise UnsettledTurn("shell_isolation_unavailable", str(exc)) from exc
            if self.coding_loop and receipts.step_scoped and receipts.stream_category == "coding" and (
                _shell_advises_native_reads(*self._resolve_tool("run_command", tool_entries))
            ):
                runtime["native_read_advice"] = SOURCE_READ_ADVICE_VERSION
            if receipts.opened.get("compact_numbered_feedback") is True:
                runtime["compact_numbered_feedback"] = True
            if self.coding_loop and receipts.step_scoped and receipts.stream_category == "coding" and any(
                td.name in {"edit_file", "patch_file"} and source is None and local_edit(td) for td, source in tool_entries
            ):
                runtime["literal_edit_feedback"] = 1
            if self.coding_loop and receipts.step_scoped and receipts.stream_category == "coding" and (
                "required_check" in receipts.opened
                and ("required_check_timeout" in receipts.opened or "required_check_tail_lines" in receipts.opened)
            ):
                runtime["verifier_preflight"] = 1
            if route_options:
                runtime["manual_route"] = route_options
            if deferred:
                runtime["deferred_tools"] = {
                    "version": 3 if exact_names else (2 if schema_budget else 1), "names": sorted(deferred.definitions),
                }
            if schema_budget:
                runtime["tool_schema_budget"] = schema_budget
            if schema_eager is not None:
                runtime["tool_schema_eager"] = sorted(schema_eager)
            if skills:
                runtime["local_skills"] = {
                    "version": GRIMOIRE_SKILLDOC_PROFILE if skilldocs else 1, "entries": skills.contract(),
                }
            if response_schema:
                runtime["response_repair_request"] = response_repair_instruction
            if policy := receipts.opened.get("repeated_tool_failure"):
                runtime["repeated_tool_failure"] = policy
            if limit_synthesis:
                runtime["tool_limit_synthesis"] = synthesis_policy
            if host_validation_policy:
                runtime["host_tool_validation"] = host_validation_policy
            if paired_flat_feedback:
                runtime["paired_flat_feedback"] = 1
            if worker_turn and worker_turn.opened.get("native_argument_repair_scope"):
                runtime["native_argument_repair_scope"] = worker_turn.opened["native_argument_repair_scope"]
            if worker_turn and worker_turn.opened.get("native_argument_nested_repair_hint"):
                runtime["native_argument_nested_repair_hint"] = True
            if foreground_hints:
                runtime["native_argument_repair_hint"] = True
                if receipts.opened.get("native_argument_nested_repair_hint"):
                    runtime["native_argument_nested_repair_hint"] = True
            if schema_enums:
                runtime["native_argument_enum_repair_hint"] = enum_repair_policy
            if receipts.opened.get("retry_argument_at_boundary") is True:
                runtime["retry_argument_at_boundary"] = True
            if receipts.opened.get("local_verifier_fallback") is True:
                runtime["local_verifier_fallback"] = True
            if worker_turn and worker_turn.opened.get("focused_revision_read_retry"):
                runtime["focused_revision_read_retry"] = True
            if worker_turn and worker_turn.opened.get("focused_batch_anchor_read_retry"):
                runtime["focused_batch_anchor_read_retry"] = True
            if worker_turn and worker_turn.opened.get("worker_retry_buffered_once"):
                from llmcore.providers.vllm_provider import VLLMProvider

                if not isinstance(active_provider, VLLMProvider):
                    raise UnsettledTurn("contract_changed", "The saved buffered retry requires its original vLLM adapter")
                runtime["worker_retry_buffered_once"] = True
            if worker_turn and worker_turn.opened.get("worker_retry_unsent_once"):
                if getattr(active_provider, "supports_buffered_request_not_sent", False) is not True:
                    raise UnsettledTurn("contract_changed", "Restore the direct transport admitted for unsent retries")
                runtime["worker_retry_unsent_once"] = True
            if required_read_choice and not self.supports_required_read_tool():
                raise UnsettledTurn("contract_changed", "Restore the original native route for the required read")
            if repair_tools:
                runtime["tool_proposal_repair"] = 4 if schema_strings else 3 if schema_fields else 2 if schema_limits else 1
            if output_redraft:
                runtime["output_limit_redraft"] = output_redraft_policy
            if self._retains_tool_requests():
                runtime["retain_tool_requests"] = True
            if receipts.budget_id:
                if self._coding_pool:
                    runtime["budgeted_pool"] = asdict(self._coding_pool)
                else:
                    runtime["budgeted_route"] = self._member_route.record()
            runtime_digest = contract_digest(runtime)
            if expected_runtime and repair_tools:
                prior_contract = {key: value for key, value in runtime.items() if key != "tool_proposal_repair"}
                if match := _match_coding_runtime(prior_contract, expected_runtime, budgeted=bool(receipts.budget_id)):
                    repair_tools = False
                    runtime, runtime_digest = match
            match = _match_coding_runtime(runtime, expected_runtime, budgeted=bool(receipts.budget_id)) if expected_runtime else None
            if (match is None and expected_runtime and PATCH_FILES in exclusive
                    and not any(td.name == PATCH_FILES for td in advertised)
                    and any((patch := bound_patch(td)) is not None and patch.worker_checkout is None
                            and not patch.workspace_only for td, _ in tool_entries)):
                # An unadvertised patch can still appear in the runtime's exclusive set.
                prior_contract = {**runtime, "exclusive": sorted(exclusive - {PATCH_FILES})}
                match = _match_coding_runtime(prior_contract, expected_runtime, budgeted=bool(receipts.budget_id))
                if match is not None:
                    exclusive.discard(PATCH_FILES)
            if match is not None:
                if opening_budget_error:
                    raise opening_budget_error
                runtime, runtime_digest = match
            elif expected_runtime:
                saved_mcp_catalog = (saved_mcp_attempt or {}).get("mcp_catalog_sha256")
                if saved_mcp_catalog is not None and saved_mcp_catalog != mcp_catalog_sha256:
                    raise UnsettledTurn(
                        "contract_changed",
                        "The recorded MCP tool catalog changed or is unavailable. Restore it to resume this turn.",
                    )
                offered_names = {td.name for td in advertised}
                seen: set[str] = set()
                policy_digests = {}
                for prior, prior_prompt in _historical_coding_catalogs(advertised, system_prompt, job_waits):
                    prior_names = {td.name for td in prior}
                    prior_contract = {**runtime, "system": prior_prompt}
                    hidden = set()
                    if deferred:
                        hidden = prior_names & deferred.definitions.keys()
                        if hidden:
                            prior_contract["deferred_tools"] = {**runtime["deferred_tools"], "names": sorted(hidden)}
                        else:
                            prior_contract.pop("deferred_tools")
                            prior = [td for td in prior if td is not search]
                            prior_names.discard(FIND_TOOLS)
                    prior_exclusive = exclusive - (offered_names - prior_names)
                    if any(bound_patch(td) for td in advertised) and not any(bound_patch(td) for td in prior):
                        prior_exclusive.discard(PATCH_FILES)
                    prior_contract["exclusive"] = sorted(prior_exclusive)
                    prior_contract["tools"] = _runtime_tool_contract(
                        prior, host_validation_policy=host_validation_policy, policy_digests=policy_digests,
                    )
                    if match := _match_coding_runtime(prior_contract, expected_runtime, budgeted=False, seen=seen):
                        system_prompt = prior_prompt
                        runtime, runtime_digest = match
                        exclusive = prior_exclusive
                        tool_entries = _bind_recovered_tool_definitions(tool_entries, prior)
                        if deferred or opening_budget_error:
                            sources = {td.name: source for td, source in tool_entries}
                            deferred = self._deferred_catalog(
                                [(td, sources[td.name]) for td in prior if td is not search],
                                catalog_rounds, schema_budget=schema_budget, schema_eager=schema_eager,
                                exact_names=exact_names,
                            )
                            actual_hidden = set(deferred.definitions) if deferred else set()
                            if actual_hidden != hidden:
                                raise UnsettledTurn("contract_changed", "The saved deferred tool catalog changed")
                            restored_search = deferred.definition() if deferred else None
                            tool_entries = [(td, source) for td, source in tool_entries if td is not search]
                            if restored_search:
                                tool_entries.append((restored_search, None))
                                prior = [restored_search if td is search else td for td in prior]
                            if resumed_worker:
                                replay_tool_selection()
                        advertised = prior
                        if resumed_worker and llmcore_tools:
                            llmcore_tools = active_catalog(prior)
                        previous_patch = next((td for td in prior if bound_patch(td)), None)
                        if previous_patch is not None:
                            tool_entries = [(previous_patch if bound_patch(td) else td, source)
                                            for td, source in tool_entries]
                        previous_managed = next((td for td in prior if td.name == START_MANAGED_JOB
                                                 and _native_managed_plugin(td)), None)
                        if previous_managed is not None:
                            tool_entries = [
                                (previous_managed if td.name == START_MANAGED_JOB and _native_managed_plugin(td)
                                 else td, source) for td, source in tool_entries
                            ]
                        break
                else:
                    raise UnsettledTurn(
                        "contract_changed", "The coding model, tool catalog, prompt or feedback protocol changed"
                    )
            if not resumed_worker:
                replay_tool_selection()
                llmcore_tools = active_catalog(advertised) if max_tool_rounds > 0 else None
            native_read_advice_version = runtime.get("native_read_advice")
            literal_edit_feedback = runtime.get("literal_edit_feedback") == 1
            verifier_preflight = runtime.get("verifier_preflight") == 1
            paired_flat_feedback = runtime.get("paired_flat_feedback") == 1
            if receipts.steps:
                start = max(receipts.steps)
                cached = receipts.steps[start]
                cut_off = output_redraft and output_limited_answer(cached)
                if (cached["calls"] or cached.get("tool_rejection") or worker_turn or follow_input
                        or (edit_paths and cached.get("history") is not None)
                        or (check_reminder_enabled and cached.get("history") is not None)
                        or (findings_limit and cached.get("history") is not None)
                        or cut_off or cached.get("retry_truncated_tool_stream")
                        or empty_tool_synthesis(cached, receipts.empty_synthesis_limit,
                                                         recognize_cutoff=recognize_cutoff)) and not recovered:
                    if await self._history_digest() != cached["history"]:
                        raise UnsettledTurn("history_changed", "The saved llmcore history changed")
                if worker_turn:
                    await self.restore_worker_usage(worker_turn)
                elif receipts.budget_id:
                    await self._require_coding_settlement(cached["spend"], receipts)
                self._system_message_sent = True
                for earlier in range(start):
                    for call in receipts.steps[earlier]["calls"]:
                        call_owners.setdefault(call["id"], set()).add(
                            receipts.steps[earlier].get("request_id")
                        )
                        settled = receipts.results[receipts.call_key(earlier, call["id"])]
                        if settled["executed"]:
                            tools_executed.append(settled["result"])
                        if settled["pending"]:
                            pending_approvals.append(settled["pending"])
            if recovered and recovered[0]["completion"]["runtime"] != runtime_digest:
                raise UnsettledTurn("contract_changed", "The runtime contract for the saved model reply changed")

        if receipts and receipts.opened.get("compaction") and receipts.context_pressure is None:
            from wairu.sessions.automatic_compaction import record_context_pressure
            from wairu.sessions.coding_handoff import attached_handoff

            old_pin = receipts.active_handoff
            try:
                pressure_prompt, pressure_guidance = request_text, guidance
                if worker_turn and (
                    (worker_turn.worker.wake_inputs and worker_turn.iteration == 0)
                    or (receipts.opened["compaction"].get("opening_tokenizer") == "provider"
                        and worker_turn.worker.steering and not worker_turn.worker.guarded)
                ):
                    _, pressure_prompt, wake_guidance = await self._assemble_worker_input(worker_turn, 0, request_text)
                    pressure_guidance = " ".join(wake_guidance)
                await record_context_pressure(
                    self._llmcore, receipts, handoff, provider=provider or self._provider,
                    model=model or self._model, tools=llmcore_tools, prompt=pressure_prompt,
                    guidance=pressure_guidance, attachments=attachment_messages, target=route_options.get("target"),
                )
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            if receipts.active_handoff != old_pin:
                handoff = await attached_handoff(self._llmcore, receipts, self._session_id)

        pressure = worker_turn.context_pressure if worker_turn else None
        if (pressure and pressure.get("opening_fit_probes") and pressure["outcome"] == "still_over_budget"
                and not worker_turn.steps and worker_turn.inflight is None and not worker_turn.rejections):
            from wairu.sessions.swarm_retry import WORKER_OPENING_OVER_BUDGET

            available = pressure["budget"]["prompt_tokens_available"]
            raise UnsettledTurn(
                WORKER_OPENING_OVER_BUDGET,
                f"The smallest measured worker opening needs {pressure['after_tokens']:,} prompt tokens "
                f"with {available:,} available. The provider request was not sent.",
            )

        pending_reads = {}
        observe_reads = set()
        if (worker_turn or isinstance(worker_inbox, WorkerInbox)) and verify_owner and _accepts_kwarg(
            getattr(self._llmcore, "chat_with_usage", None), "observe_tool_results"
        ):
            from wairu.plugins.builtin.files import FilesPlugin
            from wairu.subagents import ScopedToolSource

            for name in ("read_file_lines", "read_file_ranges"):
                reader, source = self._resolve_tool(name, tool_entries)
                handler = source.direct_handler(name) if type(source) is ScopedToolSource else (
                    getattr(reader, "handler", None) if source is None else None
                )
                if getattr(handler, "__func__", None) is getattr(FilesPlugin, name):
                    observe_reads.add(name)
        peers = worker_inbox.peers if worker_inbox else None
        if guarded_peers and peers is None:
            raise UnsettledTurn("contract_changed", "The guarded worker's peer scope is unavailable")
        steering_enabled = owner_inbox
        legacy_searches = _legacy_search_names(llmcore_tools) if receipts else set()
        saved_repair = receipts.response_repair if receipts else None
        repair_step = saved_repair["step"] if saved_repair else None
        repair_reason = saved_repair["reason"] if saved_repair else None
        repair_format = saved_repair.get("response_format") if saved_repair else None
        if receipts is not None:
            native_response_repair = receipts.opened.get("native_response_repair") is True
        stop_on_repeat = self.coding_loop and (receipts is None or
            receipts.opened.get("repeated_tool_failure") in REPEATED_TOOL_FAILURE_POLICIES)
        tool_stall = receipts.tool_stall if receipts else None
        previous_failure = None
        focused_reader = next(
            (tool for tool in llmcore_tools or () if tool.name == "read_file_lines"), None,
        ) if focused_read_recovery else None
        focused_range_reader = next(
            (tool for tool in llmcore_tools or () if tool.name == "read_file_ranges"), None,
        ) if focus_reads is not None and host_validation_policy in BATCH_PATCH_REVISION_POLICIES else None
        focused_patch = False
        if focused_reader is not None and host_validation_policy in FOCUSED_PATCH_REVISION_POLICIES:
            definition, source = self._resolve_tool(PATCH_FILES, tool_entries)
            patch = bound_patch(definition) if source is None else None
            focused_patch = (
                patch is not None and definition.requires_approval and patch.worker_checkout is worker_turn.worker.checkout
            )
        tool_inventory = (
            self._tool_inventory_rows(tool_entries, deferred.definitions if deferred else ())
            if receipts and (receipts.stream_category == "coding" or (worker_turn and schema_budget)) else None
        )
        if llmcore_tools:
            logger.debug("Passing %d native tools to LLMCore", len(llmcore_tools))

        previous_mixed_failure = None
        recent_reads = []
        recent_rounds = []
        read_context = None
        structured_output = None
        tool_rejection = None
        proposal_rejections = ({number: step["tool_rejection"] for number, step in receipts.steps.items()
                                if "tool_rejection" in step} if receipts else {})
        select_argument_repair_tool = bool(worker_turn and worker_turn.opened.get("native_argument_repair_scope"))
        single_file_group_repair = bool(receipts and receipts.opened.get("native_patch_group_repair_scope") == "single-file")
        if receipts and receipts.boundary_argument_repair_step is not None:
            max_tool_rounds = receipts.tool_round_limit
            ordinary_round_limit = receipts.ordinary_tool_round_limit
        round_limit = max(0, max_tool_rounds) + 1 + (MAX_STEERS_PER_TURN if steering_enabled else 0)
        if live_advice:
            round_limit += live_advice["max_replies"]
        if response_schema:
            round_limit += 1
        redraft_step = redraft_instruction = None
        if output_redraft or repair_empty or checked_summary_policy or (findings_limit and response_schema is None):
            round_limit += 1
            if receipts and (redraft := receipts.final_redraft) and redraft[0] <= start:
                redraft_step, redraft_instruction = redraft
        output_truncated = empty_synthesis = False
        saw_output_limit = report_output_limit and any(
            number < start and output_limited_answer(step) for number, step in receipts.steps.items()
        )
        check_tool = None
        if check_reminder_enabled:
            bound, source = self._resolve_tool("run_command", tool_entries)
            if source is None and _is_builtin_shell(bound) and bound.execution_target != "remote":
                check_tool = next((tool for tool in llmcore_tools or () if tool.name == "run_command"), None)
                if self._tool_catalog_permission is not None and not self._tool_catalog_permission(bound):
                    raise UnsettledTurn("verification_approval_unavailable", "The required check needs run_command approval")
        if reserves_check and check_tool is None:
            raise UnsettledTurn("contract_changed", "A reserved check requires the built-in local shell tool")
        if reserves_check and start == 0 and (checkpoint := await asyncio.to_thread(
            receipts.check_checkpoint_candidate, 0, observe_files=True,
        )):
            await receipts.add("check.checkpoint", "0", **checkpoint)
        initial_readiness = readiness_guidance(receipts.opened) if reserves_check else None
        check_step = receipts.check_reminder_step if check_reminder_enabled else None
        check_after_rejection = reserves_check and check_follows_rejected_proposal(receipts, check_step)
        check_finish_step = receipts.check_finish["step"] if reserves_check and receipts.check_finish else None
        recovery_editors = set()
        if receipts and (receipts.opened.get("focus_required_edit_after_repeated_reads")
                         or receipts.opened.get(LAST_EDIT_SOURCE_BYTES)):
            read_editor, editor_source = self._resolve_tool("patch_file", tool_entries)
            if editor_source is None and local_edit(read_editor):
                recovery_editors.add("patch_file")
            if receipts.opened.get(LAST_EDIT_GROUP_LIMIT):
                grouped_editor, grouped_source = self._resolve_tool(PATCH_FILES, tool_entries)
                if grouped_source is None and bound_patch(grouped_editor) is not None and grouped_editor.requires_approval:
                    recovery_editors.add(PATCH_FILES)
        check_summary_inputs = None
        saved_worker_step = max(receipts.steps, default=-1) if worker_turn else -1
        extra_repair = bool(receipts and receipts.allows_boundary_argument_extension
                            and receipts.boundary_argument_repair_step is None)
        for _round in range(start, round_limit + findings_limit + extra_repair):
            if _round >= round_limit + findings_limit:
                break
            boundary_correction = bool(receipts and receipts.boundary_argument_repair_step == _round)
            input_changed = False
            if focused_range_reader is not None and llmcore_tools:
                llmcore_tools = [tool for tool in llmcore_tools if tool.name != "read_file_ranges"]
            if focus_reads is not None and _round >= focus_reads and llmcore_tools:
                llmcore_tools = [tool for tool in llmcore_tools if tool.name != "read_file_lines"] or None
            checkpoint_round = check_reminder_enabled and _round in receipts.checkpoints
            verifier_round = checkpoint_round or _round == check_step
            allow_local_verifier = bool(receipts and receipts.local_verifier_command(_round))
            local_verifier = bool(allow_local_verifier and _round in receipts.local_verifier_fallbacks)
            if check_step is not None and _round >= check_step:
                llmcore_tools = None
            ordinary_tools, ordinary_exclusive = llmcore_tools, exclusive
            opening_repair_read = bool(repair_focus and repair_focus.get("read_first") and _round == 0)
            if opening_repair_read:
                llmcore_tools = [tool for tool in llmcore_tools or () if tool.name == "read_file_lines"]
            if verifier_round:
                command = receipts.checkpoint_command(_round) if checkpoint_round else receipts.opened["required_check"]
                if command is None or check_tool is None or not self._is_tool_allowed("run_command"):
                    raise UnsettledTurn("contract_changed", "The recorded verifier tool is no longer available")
                verifier_input = verifier_arguments(receipts.opened, command)
                llmcore_tools = [check_tool.model_copy(update={"parameters": verifier_input_schema(verifier_input)})]
                if _round > 0 and not receipts.steps[_round - 1]["calls"]:
                    request_text, request_options = CHECK_REMINDER_PROMPT, {}
                    if check_after_rejection:
                        request_text += f"\n\n{REJECTED_PROPOSAL_CHECK_GUIDANCE}"
                exclusive = {*exclusive, "run_command"}
            if check_finish_step is not None and _round >= check_finish_step:
                llmcore_tools = None
            if tool_stall and _round > tool_stall["step"] and not (
                _round == check_step and check_follows_tool_stall(receipts, _round)
            ):
                llmcore_tools = None
            if repair_step is not None and _round >= repair_step:
                llmcore_tools = None
                if _round == repair_step:
                    request_text, request_options = response_repair_instruction, {}
                    if repair_reason == OUTPUT_LIMIT_REASON:
                        request_text += f"\n\n{OUTPUT_LIMIT_REPAIR_GUIDANCE}"
            if findings_limit and (findings_repair := receipts.findings_repairs.get(_round)):
                llmcore_tools = None
                request_text, request_options = findings_repair["prompt"], {}
            if redraft_step is not None and _round >= redraft_step:
                llmcore_tools = None
                if _round == redraft_step:
                    request_text, request_options = redraft_instruction, {}
                    if worker_turn and worker_turn.checked_summary:
                        from wairu.sessions.swarm_draft_checks import (
                            checked_draft_for_summary, checked_summary_pin, require_draft_checkpoint,
                        )

                        draft = await asyncio.to_thread(checked_draft_for_summary, worker_turn)
                        if not draft or checked_summary_pin(draft) != worker_turn.checked_summary[1]:
                            raise UnsettledTurn("draft_check_changed", "The checked draft changed before summary recovery")
                        try:
                            await asyncio.to_thread(
                                require_draft_checkpoint, worker_turn.worker.checkout, draft["checkpoint"], draft["evidence"],
                            )
                        except (OSError, ValueError) as exc:
                            raise UnsettledTurn("draft_check_changed", str(exc)) from exc
            focused_read_paths = ()
            round_exclusive = {tool.name for tool in llmcore_tools or ()} if boundary_correction else exclusive
            patch_revision_preflight = False
            if (
                focused_reader is not None and llmcore_tools and not verifier_round and not tool_stall
                and self._focused_edit_reader(tool_entries, worker_turn)
            ):
                patch_revision_preflight = focused_patch and worker_turn.may_offer_focused_edit_read(
                    _round, reason=FOCUSED_REVISION_READ,
                )
                focused_read_paths = worker_turn.focused_edit_read_paths(_round)
                if len(focused_read_paths) == 1:
                    schema = focused_reader.parameters
                    path = {**schema["properties"]["path"], "enum": list(focused_read_paths)}
                    scoped = focused_reader.model_copy(update={"parameters": {
                        **schema, "properties": {**schema["properties"], "path": path},
                    }})
                    llmcore_tools = [*llmcore_tools, scoped]
                    round_exclusive = {*exclusive, "read_file_lines"}
                elif focused_read_paths:
                    if focused_range_reader is None or not self._focused_patch_range_reader(tool_entries, worker_turn):
                        raise UnsettledTurn("contract_changed", "Restore the admitted native reader for the rejected patch sources")
                    schema = deepcopy(focused_range_reader.parameters)
                    ranges = schema["properties"]["ranges"]
                    ranges["items"]["properties"]["path"]["enum"] = list(focused_read_paths)
                    ranges.update(minItems=len(focused_read_paths), maxItems=len(focused_read_paths))
                    llmcore_tools = [*llmcore_tools, focused_range_reader.model_copy(update={"parameters": schema})]
                    round_exclusive = {*exclusive, "read_file_ranges"}
            peer_input = worker_turn.peer_input(_round) if guarded_peers else None
            if peers and llmcore_tools:
                current = (
                    set(peer_input["tools"]) if peer_input is not None
                    else {tool.name for tool in await asyncio.to_thread(peers.get_tool_definitions)}
                )
                withdrawn = peers.tool_names - current
                llmcore_tools = [tool for tool in llmcore_tools if tool.name not in withdrawn] or None
            if llmcore_tools and receipts and (editor := focused_correction_editor(receipts, _round)):
                llmcore_tools = [tool for tool in llmcore_tools if tool.name == editor] or None
            repair_catalog = None
            edit_guidance = None
            cached = receipts.steps.get(_round) if receipts else None
            saved = recovered[1] if recovered and recovered[0]["step"] == _round else None
            read_edit = receipts.active_read_edit_reservation(_round) if receipts else None
            patch_repair = worker_turn.refreshed_patch_scope(_round) if worker_turn else None
            if read_edit:
                editor_name = read_recovery_editor(read_edit)
                selected = next((tool for tool in llmcore_tools or () if tool.name == editor_name), None)
                if selected is None or editor_name not in recovery_editors:
                    raise UnsettledTurn("contract_changed", "Restore the admitted local patch tool for read recovery")
                if cached is None and not saved:
                    def changed_sources():
                        return [row for row in read_recovery_targets(read_edit) if not matches_mutation_revision(
                            Path(receipts.workspace) / row["path"], row["revision"],
                        )]

                    changed = await asyncio.to_thread(changed_sources)
                    if (changed and can_refresh_reserved_edit(receipts, _round)
                            and (not steering_enabled or not await asyncio.to_thread(queued_steering, receipts))
                            and not await participant_pending()):
                        refresh = await asyncio.to_thread(
                            capture_reserved_edit_refresh, receipts, changed,
                            lambda root, name, path: self._reserved_edit_read_limit(receipts, tool_entries, root, name, path),
                        )
                        if refresh is not None:
                            await receipts.add(READ_EDIT_REFRESHED, str(_round), **refresh)
                            if self._recorder:
                                self._recorder.receipt(READ_EDIT_REFRESHED, receipts.tail)
                            read_edit = receipts.active_read_edit_reservation(_round)
                            changed = await asyncio.to_thread(changed_sources)
                    if changed:
                        path = changed[0]["path"]
                        raise UnsettledTurn("read_recovery_source_changed", f"The source changed after the recorded read of {path}.")
                refreshed = {row["path"]: row for row in (receipts.read_edit_refresh or {}).get("sources", ())}
                fresh_notice = ("\nA scoped source refresh supersedes older reads for the updated files." if refreshed else "")
                repair_catalog, llmcore_tools = llmcore_tools, [_read_recovery_editor(selected, read_edit)]
                round_exclusive = {*round_exclusive, editor_name}
                if read_edit.get("reason") == LAST_EDIT_GROUP_BEFORE_VERIFIER:
                    targets = read_edit["targets"]
                    group = last_edit_group_source(receipts, read_edit["step"], [target["path"] for target in targets],
                                                   receipts.opened[LAST_EDIT_SOURCE_BYTES], refreshed=refreshed)
                    if group is None or group[0] != targets:
                        raise UnsettledTurn("contract_changed", "The grouped edit source evidence no longer matches the reservation")
                    line_edits = receipts.opened.get("revisioned_line_patches") is True
                    edit_method = (
                        "Use literal `edits` with nonempty `old` text, or `line_edits` with inclusive "
                        "`start_line` and `end_line` from the numbered source and the new `lines` to insert. "
                        if line_edits else "Use literal `edits` with nonempty `old` text. "
                    )
                    group_instruction = (
                        "These named edits are still missing and this is the last edit round before the required verifier. "
                        "Use one `patch_files` call covering all listed files once. " + edit_method
                        + "Copy each path and its exact expected_revision from the corresponding JSON heading. "
                        "Treat the numbered rows under each heading as previously observed source data."
                        + fresh_notice + "\n"
                        + group[1]
                    )
                    if read_edit["step"] != _round:
                        group_instruction += (
                            "\nCorrect the rejected tool call with the same group. Pass `files` as a JSON array "
                            "of objects and each " + ("edit list" if line_edits else "`edits` value")
                            + " as an array of objects. Supply arrays directly."
                        )
                    if receipts.opened.get(LAST_EDIT_GROUP_REQUEST_LOCAL):
                        edit_guidance = group_instruction
                    else:
                        request_text += "\n\n" + group_instruction
                elif read_edit.get("reason") == LAST_EDIT_BEFORE_VERIFIER:
                    _, excerpt = last_edit_source(
                        receipts, _round, read_edit["path"], receipts.opened[LAST_EDIT_SOURCE_BYTES],
                        result_sequence=read_edit["result_sequence"],
                        refreshed=refreshed.get(read_edit["path"]),
                    )
                    request_text += (
                        "\n\nThe named edit is still missing and this is the last edit round before the required verifier. "
                        "Propose one exact literal replacement with `patch_file`. Copy the fixed `path` and "
                        "`expected_revision` from the tool schema and use a nonempty `old_string`. "
                        "The following JSON lines are previously observed source data for the fixed revision. "
                        "Copy source text literally only where it supports the change."
                        + fresh_notice + "\n"
                        + excerpt
                    )
                else:
                    request_text += (
                        "\n\nThe two preceding local reads returned the same source. The named edit is still missing. "
                        "Use the existing source results to propose one exact literal replacement with `patch_file`. "
                        "Copy the fixed `path` and `expected_revision` from the tool schema and use a nonempty `old_string`."
                    )
            elif patch_repair and llmcore_tools:
                selected = next((tool for tool in llmcore_tools if tool.name == PATCH_FILES), None)
                if patch_repair[1] is not None and selected is None:
                    raise UnsettledTurn("contract_changed", "Restore the admitted native patch for grouped recovery")
                repair_catalog, llmcore_tools = llmcore_tools, (
                    [_refreshed_patch_editor(selected, patch_repair)] if patch_repair[1] is not None else None
                )
            elif (select_argument_repair_tool or single_file_group_repair) and llmcore_tools and not verifier_round:
                # Rebuild the one-request catalog from the settled rejection on replay.
                rejection = proposal_rejections.get(_round - 1, {})
                issue = rejection.get("issue", {})
                violations = issue.get("violations", ())
                name = None
                if rejection.get("repair") and single_file_group_repair and _invalid_patch_group_array(issue):
                    name = "patch_file"
                elif rejection.get("repair") and select_argument_repair_tool and violations and all(
                    item["rule"] == "required" and len(item["path"]) == 1 for item in violations
                ):
                    name = issue["tool"]
                if name is not None:
                    selected = next((tool for tool in llmcore_tools if tool.name == name), None)
                    definition, _ = self._resolve_tool(name, tool_entries)
                    if selected is not None and local_edit(definition):
                        repair_catalog, llmcore_tools = llmcore_tools, [selected]
            if guarded_peers:
                names = [tool.name for tool in llmcore_tools or [] if tool.name in peers.tool_names]
                if peer_input is not None and peer_input["tools"] != names:
                    raise UnsettledTurn("contract_changed", "The saved peer tool catalog changed")
                if peer_input is None:
                    peer_input = {"tools": names, "generation": worker_turn.worker.generation}
            may_refocus_worker = bool(
                worker_editors and any(tool.name in worker_editors for tool in llmcore_tools or ())
                and worker_turn.may_remind_focused_edit(_round + 1)
            )
            if cached and "swarm_service" in cached:
                self.last_service = cached["swarm_service"]
            observation = None
            deferred_check_text = False
            if saved:
                response_text = self._activate_saved_reply(recovered)
            elif cached is None:
                if worker_turn and not await worker_turn.verify_workflow_review_before_dispatch():
                    return ToolTurnResult(
                        response_text=WORKFLOW_REVIEW_REVISION_NOTICE, tools_executed=tools_executed,
                        tool_stop=WORKFLOW_REVIEW_REVISION_CHANGED,
                    )
                if receipts and receipts.tracks_file_instructions:
                    guidance = await self._prepare_file_guidance(receipts, _round, tool_entries)
                    if prior_dialogue:
                        try:
                            guidance = lite_dialogue_guidance(guidance, prior_dialogue)
                        except ValueError as exc:
                            raise UnsettledTurn("context_instructions_overflow", str(exc)) from exc
                if checkpoint_round and _round == 0:
                    if not supports_request_guidance(self._llmcore):
                        raise UnsettledTurn("contract_changed", "A starting checkpoint requires native request guidance")
                    guidance = f"{guidance}\n\n{CHECKPOINT_PROMPT}" if guidance else CHECKPOINT_PROMPT
                if initial_readiness and _round == 0:
                    if not supports_request_guidance(self._llmcore):
                        raise UnsettledTurn("contract_changed", "Readiness checkpoints require native request guidance")
                    guidance = f"{guidance}\n\n{initial_readiness}" if guidance else initial_readiness
                round_guidance = guidance
                if edit_guidance:
                    if self._context_window is not None or not supports_request_guidance(self._llmcore):
                        raise UnsettledTurn("contract_changed", "Grouped edit source requires llmcore request guidance")
                    round_guidance = f"{guidance}\n\n{edit_guidance}" if guidance else edit_guidance
                    if len(round_guidance.encode("utf-8")) > MAX_GUIDANCE_BYTES:
                        raise UnsettledTurn("context_instructions_overflow", "Grouped edit source exceeds the available request guidance")
                steered = None
                while worker_inbox and not worker_turn:
                    try:
                        steered = await worker_inbox.prepare(
                            self._llmcore, self._session_id, system_prompt, request_text,
                            request_options.get("extra_messages"), self.last_service,
                            [t.model_dump(mode="json") for t in llmcore_tools or []],
                            max_tool_rounds - _round, iteration,
                            **({"required_tool_result_ids": request_options["required_tool_result_ids"]}
                               if "required_tool_result_ids" in request_options else {}),
                        )
                    except QueuedInstructionWithdrawn:
                        continue
                    except StopBeforeDispatch:
                        raise asyncio.CancelledError(MEMBER_STOP) from None
                    except Exception as exc:
                        raise SteeringError(f"Cannot deliver worker instruction: {exc}") from exc
                    break
                if steered:
                    request_text, self._member_route, self._session_id, required = steered
                    # The working fork already contains this round's complete tool group.
                    request_options.pop("extra_messages", None)
                    request_options.pop("window_record_text", None)
                    request_options.pop("required_tool_result_ids", None)
                    if required:
                        request_options["required_tool_result_ids"] = required
                guard = self._spend_guard if steered else None
                admissions = guard.admissions if guard else None
                self._observe_result_ids = tuple(pending_reads)
                provisional_check = (check_tool is not None and check_step is None and bool(llmcore_tools)
                                     and _round + 1 < max_tool_rounds and check_reminder_needed(receipts))
                provisional_edit = (edit_paths and bool(llmcore_tools) and not verifier_round and not tool_stall
                                    and _round + 1 < ordinary_round_limit and receipts.edit_reminder_step is None
                                    and required_edits_report(receipts)["status"] == "missing")
                hidden_preview = (tool_stall is not None or response_schema is not None or _round == redraft_step
                                  or findings_limit > 0)
                # A verifier can supersede early answers. Release tool text after the group settles.
                deferred_check_text = (
                    checkpoint_round or provisional_check or provisional_edit or allow_local_verifier or may_refocus_worker
                ) and not hidden_preview
                self._suppress_model_text = hidden_preview or deferred_check_text
                if repair_tools and llmcore_tools:
                    self._tool_proposal_validator = partial(
                        _valid_retained_proposal, catalog={tool.name: tool.parameters for tool in llmcore_tools},
                        exclusive=round_exclusive if boundary_correction or len(focused_read_paths) > 1 else exclusive,
                        typed=sdk_proposal_issues, schema_limits=schema_limits,
                        schema_fields=schema_fields, schema_strings=schema_strings, schema_enums=schema_enums,
                        verifier_opening=verifier_opening,
                        patch_revision_preflight=patch_revision_preflight,
                        patch_read_paths=focused_read_paths,
                        patch_repair=patch_repair,
                    )
                try:
                    if self._worker_spend is not None:
                        self._worker_spend.require_next_request()
                    step_route = ({**route_options, "response_format": repair_format}
                                  if _round == repair_step and repair_format is not None else route_options)
                    if _round == 0 and required_read_choice:
                        if required_read_choice not in observe_reads or not any(
                            tool.name == required_read_choice for tool in llmcore_tools or ()
                        ):
                            raise UnsettledTurn("contract_changed", "Restore the admitted numbered reader for the required read")
                        step_route = {**(step_route or {}), "tool_choice": {
                            "type": "function", "function": {"name": required_read_choice},
                        }}
                    chat_options = {
                        "tools": llmcore_tools, "provider": provider, "model": model, **request_options,
                        **({"route_options": step_route} if step_route else {}),
                        **({"single_attempt": True} if steered else {}),
                        **({"history_handoff": handoff} if handoff is not None else {}),
                        **({"request_guidance": round_guidance} if round_guidance is not None else {}),
                    }
                    if receipts:
                        verifier_cache = None
                        if (
                            not llmcore_tools and check_tool is not None and check_step is not None
                            and _round == check_step + 1 and receipts.opened.get("preserve_responses_tool_cache") is True
                            and not (receipts.headless_context or receipts.opened.get("headless_compaction"))
                        ):
                            model_name = model or self._model
                            supports_cache = getattr(active_provider, "supports_responses_tool_cache", None)
                            if (getattr(self._llmcore, "supports_disabled_tool_catalog", False) is True
                                    and model_name and callable(supports_cache) and supports_cache(model_name)):
                                from wairu.sessions.tool_inventory_receipts import requested_tool_definitions

                                inputs = verifier_arguments(receipts.opened, receipts.opened["required_check"])
                                candidate = [check_tool.model_copy(update={"parameters": verifier_input_schema(inputs)})]
                                digest = contract_digest({"tools": requested_tool_definitions(candidate)})
                                if receipts.settled_tool_catalogs.get(check_step) == digest:
                                    verifier_cache = (candidate, digest)
                        measure_context = receipts.step_scoped and (receipts.stream_category == "coding" or worker_turn)
                        previous_context = (
                            await read_live_context(self._llmcore, self._session_id) if measure_context else None
                        )
                        staged_feedback_verifier = chat_options.pop("verify_staged_worktree_feedback", None)
                        response, recovered = await self._chat_recorded(
                            receipts, _round, request_text, system_prompt, chat_options,
                            runtime_digest=runtime_digest, tool_inventory=tool_inventory, mcp_catalog_sha256=mcp_catalog_sha256,
                            mcp_catalog_names=mcp_catalog_names,
                            mcp_catalog_blocked_names=mcp_catalog_blocked_names,
                            verifier_cache=verifier_cache,
                            **({"check_summary_inputs": check_summary_inputs}
                               if check_summary_inputs and _round == receipts.check_summary_step else {}),
                            output_redraft=_round == redraft_step and not (worker_turn and worker_turn.checked_summary),
                            review_jobs=review_jobs if any(tool.name == WAIT_SWARM for tool in llmcore_tools or ()) else None,
                            **({"peer_input": peer_input} if peer_input is not None else {}),
                            output_reader=bool(output_reader and output_reader.allowed() and any(
                                tool.name == OUTPUT_READER_TOOL for tool in llmcore_tools or []
                            )),
                            file_reader=trusted_file_reader and self._is_tool_allowed("read_file_lines") and any(
                                tool.name == "read_file_lines" and "max_chars" in tool.parameters.get("properties", {})
                                for tool in llmcore_tools or []
                            ),
                            **({"text_reader": saved_reader} if saved_reader else {}),
                            mcp_reader=mcp_reader if any(tool.name == READ_MCP_OUTPUT for tool in llmcore_tools or ()) else None,
                            live_source_allowed=self._live_source_checker(receipts, tool_entries),
                            verify_staged_worktree_feedback=staged_feedback_verifier,
                        )
                        if recovered is not None:
                            saved = recovered[1]
                            response = self._activate_saved_reply(recovered)
                        if measure_context and recovered is None:
                            details = await read_live_context(self._llmcore, self._session_id)
                            if details is not previous_context:
                                observation = context_observation(details, self.last_service)
                    else:
                        response = await self._chat(request_text, system_prompt, **chat_options)
                except UnsettledTurn as exc:
                    if receipts is None or receipts.managed_budget_route is None or exc.state != "budget_unconfirmed":
                        raise
                    from wairu.sessions.managed_accounting import saved_reply_accounting_pending

                    accounting_pending = saved_reply_accounting_pending(exc)
                    if accounting_pending is None:
                        raise
                    recovered = await self._lookup_saved_completion(receipts, initial_pending=accounting_pending)
                    if recovered is None:
                        raise
                    saved = recovered[1]
                    response = self._activate_saved_reply(recovered)
                except WorkerSpendStopped as exc:
                    exc.tools = [entry["tool_name"] for entry in tools_executed if entry.get("tool_name")]
                    raise
                except Exception as exc:
                    if (research_response_reserve is not None and _round == 0
                            and isinstance(exc, RequiredContextOverflow) and getattr(exc, "request_not_sent", False)):
                        from wairu.sessions.research_context import ResearchContextLimit

                        raise ResearchContextLimit(exc.required_input, exc.available_input) from exc
                    if (guard and guard.failure_status(exc) == "budget_denied"
                            and guard.admissions == admissions):
                        await asyncio.to_thread(worker_inbox.budget_denied)
                    raise
                finally:
                    self._observe_result_ids = ()
                    self._suppress_model_text = False
                    self._tool_proposal_validator = None
                if pending_reads and not worker_turn:
                    await asyncio.to_thread(
                        confirm_reads, worker_inbox, pending_reads, self._observed_results,
                        self._assistant_message_id, self.last_service,
                    )
                pending_reads = {}
                if steered:
                    await asyncio.to_thread(worker_inbox.confirm)
                    input_changed = True
                response_text = str(response) if response else ""
            else:
                response_text = cached["text"]
            proposal_tools = llmcore_tools
            model_attempt = receipts.provider_attempt if receipts else None
            if (model_attempt and model_attempt["step"] == _round
                    and model_attempt.get("saved_text_tool_withheld")):
                proposal_tools = [tool for tool in llmcore_tools or () if tool.name != SAVED_TEXT_READ_TOOL] or None
            tool_calls = []
            request_id = None
            rejected_round = bool(cached and cached.get("tool_round_rejected") and not local_verifier)
            reply = saved or (self._stream_completion if not cached else None)
            trace_settlement = (
                receipts and not cached and self._recorder and self._recorder.captures_model_settlement
            )
            confirmation_started = time.monotonic_ns() if trace_settlement and reply else None
            # Verify the stored completion once. Use the same head to bind
            # the native call group and to record the settled history.
            saved_session = await self._confirmed_completion_session(reply) if receipts and not cached and reply else None
            confirmation = (confirmation_started, time.monotonic_ns()) if confirmation_started is not None else None
            stream_finish = cached.get("stream_finish_reason") if cached else getattr(reply, "stream_finish_reason", None)
            buffered_finish = None
            if cached is not None:
                buffered_finish = cached.get("buffered_finish_reason")
            elif (receipts and receipts.records_buffered_finish_reason and reply
                  and not stream_finish and not reply.assistant.tool_calls):
                reason = getattr(reply.usage, "finish_reason", None)
                buffered_finish = reason if reason in ("stop", "length") else None
            finish_reason = stream_finish or buffered_finish
            tool_rejection = cached.get("tool_rejection") if cached and not local_verifier else None
            # [wairu.protocol] tools_disabled_stream_rejection: consume a
            # verified llmcore rejection receipt on a tools-disabled round
            # (empty active catalog).  The step stays a rejected model step
            # with a plain host diagnostic: no approval, tool feedback, tool
            # effect, automatic resend, or hidden repair may result from the
            # unsolicited call, and the required-check outcome keeps its
            # precedence over the model output.  A tool_calls finish without
            # a rejection receipt stays unconfirmed.
            if (
                not cached and reply is not None
                and (not worker_turn or direct_unguarded_worker)
                and not proposal_tools
                and finish_reason == "tool_calls"
            ):
                rejection_metadata = reply.assistant.metadata
                tools_disabled_rejection = rejection_metadata.get(_TOOL_PROPOSAL_REJECTION)
                # The same decision applies to a completion that was already
                # saved before an interruption and is recovered by lookup:
                # zero assistant calls plus the exact rejection marker and a
                # valid issue reconcile to the plain diagnostic, whether the
                # reply arrived live or was already saved.
                disabled_issue = rejection_metadata.get(_TOOL_PROPOSAL_ISSUE)
                disabled_issue_ok = (
                    valid_tool_proposal_issue(disabled_issue)
                    and disabled_issue.get("code") == "unadvertised_tool"
                )
                # Accept the zero-call "rejected" receipt when the typed
                # issue is a valid unadvertised_tool, or on the existing
                # foreground (non-worker) path, which keeps its fallback for
                # an older invalid/absent receipt and only attaches a valid
                # issue.  Worker rounds without a valid issue stay
                # unconfirmed unless the reply still proposes tools or is a
                # direct unguarded worker call, which is an unknown provider
                # outcome.
                if (
                    tools_disabled_rejection == "rejected"
                    and not reply.assistant.tool_calls
                    and (disabled_issue_ok or not worker_turn)
                ):
                    tool_rejection = {"reason": tools_disabled_rejection, "repair": False}
                    if disabled_issue_ok:
                        tool_rejection["issue"] = disabled_issue
                    response_text = _TOOLS_DISABLED_REJECTION_DIAGNOSTIC
                    rejected_round = True
                    if self._recorder:
                        self._recorder.round_rejected(issue=tool_rejection.get("issue"))
                elif reply.assistant.tool_calls or direct_unguarded_worker:
                    raise UnsettledTurn(
                        "provider_outcome_unknown",
                        "The recorded model stream proposed unadvertised tools",
                    )
            extends_for_repair = False
            if repair_tools and not cached and _round < max_tool_rounds and proposal_tools:
                metadata = reply.assistant.metadata if reply else {}
                if not metadata.get(_TOOL_PROPOSAL_REJECTION) and receipts is None and self._assistant_message_id:
                    persistent = await self._llmcore.get_session(self._session_id)
                    newest = persistent.messages[-1] if persistent and persistent.messages else None
                    if newest and newest.id == self._assistant_message_id:
                        metadata = newest.metadata
                rejection = metadata.get(_TOOL_PROPOSAL_REJECTION)
                if rejection in ("malformed", "rejected"):
                    tool_rejection = {"reason": rejection, "repair": False}
                    response_text = "Tool round rejected before execution."
                    issue = metadata.get(_TOOL_PROPOSAL_ISSUE)
                    if diagnose_proposals and rejection == "rejected" and valid_tool_proposal_issue(issue):
                        tool_rejection["issue"] = issue
                        response_text += " " + format_tool_proposal_issue(issue)
                    if not verifier_round and allow_tool_proposal_repair(
                        host_validation_policy, proposal_rejections, _round, tool_rejection,
                    ):
                        extends_for_repair = bool(receipts and receipts.can_extend_argument_rejection(_round, tool_rejection))
                        tool_rejection["repair"] = _round + 1 < ordinary_round_limit or extends_for_repair
                    if self._recorder:
                        self._recorder.round_rejected(issue=tool_rejection.get("issue"))
                    rejected_round = True
            unexpected_response_call = False
            if _round == repair_step:
                if cached:
                    unexpected_response_call = cached.get("unexpected_response_tool_call", False)
                elif reply:
                    unexpected_response_call = bool(reply.assistant.tool_calls)
                elif not self._last_response_streamed:
                    try:
                        unexpected_response_call = bool(extract_tool_calls(await self._get_last_raw_response(), strict=True))
                    except ValueError:
                        unexpected_response_call = True
            review_only = (
                receipts is None and self._defer_pending_approvals and not llmcore_tools and bool(pending_approvals)
            )
            if (
                _round < max_tool_rounds
                and not tool_rejection
                and _round != repair_step
                and (cached is not None or not self._last_response_streamed or reply is not None)
                and (not self.coding_loop or proposal_tools)
                and not review_only
            ):
                strict = self.coding_loop or bool(exclusive) or peers is not None
                try:
                    raw_response = None
                    if reply:
                        raw_response = {"message": {"tool_calls": reply.assistant.tool_calls}}
                    elif not cached:
                        raw_response = await self._get_last_raw_response()
                    tool_calls = cached["calls"] if cached else extract_tool_calls(raw_response, strict=strict)
                    if strict and tool_calls:
                        ids = [call["id"] for call in tool_calls]
                        if len(set(ids)) != len(ids):
                            raise ValueError("duplicate tool call ID")
                        if verify_owner:
                            request_id = (cached.get("request_id") if cached
                                          else await self._native_request_id(tool_calls, raw_response, session=saved_session))
                        # Windowed requests replay only the current native group.
                        # Earlier results are text and cannot share its wire IDs.
                        if receipts is not None or self._context_window is None:
                            for wire_id in ids:
                                prior = call_owners.get(wire_id)
                                if prior and (not request_id or None in prior or request_id in prior):
                                    raise ValueError("duplicate tool call ID without a distinct assistant request")
                            for wire_id in ids:
                                call_owners.setdefault(wire_id, set()).add(request_id)
                    elif observe_reads and not cached and any(c["name"] in observe_reads for c in tool_calls):
                        # A native reader in the single-round profile can also prove its request.
                        request_id = await self._native_request_id(tool_calls, raw_response, session=saved_session)
                    _validate_exclusive_group(tool_calls, round_exclusive)
                    if read_edit:
                        for position, call in enumerate(tool_calls, 1):
                            if not matches_read_edit_recovery_call(
                                call, read_edit, line_edits=receipts.opened.get("revisioned_line_patches") is True,
                            ):
                                raise _ToolProposalError(
                                    "use the local patch and exact source revision bound for read recovery",
                                    "argument_schema", position,
                                )
                    if repair_focus:
                        for position, call in enumerate(tool_calls, 1):
                            if not matches_repair_focus(call, repair_focus, _round):
                                raise _ToolProposalError(
                                    "use the exact path and tools admitted for focused repair", "argument_schema", position,
                                )
                    if len(focused_read_paths) == 1:
                        for position, call in enumerate(tool_calls, 1):
                            if call["name"] == "read_file_lines" and call["arguments"].get("path") != focused_read_paths[0]:
                                raise _ToolProposalError(
                                    "the focused read requires the rejected edit's file", "argument_schema", position,
                                )
                    if strict and tool_calls:
                        _validate_coding_group(tool_calls, {t.name: t.parameters for t in proposal_tools or ()},
                                               schema_limits=schema_limits, schema_fields=schema_fields,
                                               schema_strings=schema_strings, schema_enums=schema_enums,
                                               verifier_opening=verifier_opening, patch_revision_preflight=patch_revision_preflight,
                                               patch_read_paths=focused_read_paths, patch_repair=patch_repair)
                except ValueError as exc:
                    if cached:
                        raise UnsettledTurn(
                            "contract_changed", "Saved tool group failed preflight"
                        ) from exc
                    response_text = f"Tool round rejected: {exc}."
                    tool_calls = []
                    rejected_round = True
                    if strict and host_validation_policy:
                        tool_rejection = {"reason": HOST_TOOL_REJECTION, "repair": False}
                        if diagnose_proposals and isinstance(exc, _ToolProposalError) and valid_tool_proposal_issue(exc.issue):
                            tool_rejection["issue"] = exc.issue
                            if "violations" in exc.issue:
                                response_text += " " + format_tool_proposal_issue(exc.issue)
                        tool_rejection["repair"] = (
                            not verifier_round and repair_flat_proposal and _round + 1 < ordinary_round_limit
                            and allow_tool_proposal_repair(host_validation_policy, proposal_rejections, _round, tool_rejection)
                        )
                    if self._recorder:
                        self._recorder.round_rejected(issue=(tool_rejection or {}).get("issue"))
            candidate = {"step": _round, "text": response_text, "calls": tool_calls, "stream_finish_reason": stream_finish,
                         "buffered_finish_reason": buffered_finish,
                         "tool_round_rejected": rejected_round, "tool_rejection": tool_rejection}
            retry_cutoff = cached.get("retry_truncated_tool_stream", False) if cached else bool(
                receipts and reply and proposal_tools and not rejected_round and not tool_calls
                and reply.assistant.metadata.get(_TRUNCATED_NATIVE_TOOL_STREAM) is True
                and receipts.can_retry_truncated_tool_proposal(_round)
            )
            if retry_cutoff:
                candidate["retry_truncated_tool_stream"] = True
            empty_limit = (check_finish_step or limit_reached) if repair_empty else None
            if findings_limit and response_schema is None and receipts.findings_repairs and empty_limit is None:
                empty_limit = min(receipts.findings_repairs)
            redraft = final_redraft_prompt(
                candidate, output_redraft_policy=output_redraft_policy, empty_limit=empty_limit, worker_signal=worker_signal,
                recognize_cutoff=recognize_cutoff, findings=bool(findings_limit and _round in receipts.findings_repairs),
            )
            checked_summary = cached.get("checked_draft_summary") if cached else None
            if (not cached and checked_summary_policy
                    and not tool_stall and redraft_step is None and redraft is None
                    and _round + 1 < round_limit and output_limited_answer(candidate)):
                from wairu.sessions.swarm_draft_checks import checked_draft_for_summary, checked_summary_pin

                draft = await asyncio.to_thread(checked_draft_for_summary, worker_turn)
                if draft:
                    checked_summary = checked_summary_pin(draft)
            if checked_summary is not None:
                from wairu.sessions.swarm_draft_checks import checked_summary_prompt

                redraft = checked_summary_prompt(checked_summary)
            missing_edits = required_edits_report(receipts)["missing"] if edit_paths else []
            edit_repair = edit_reminder_paths(receipts, _round + 1, candidate) if (
                missing_edits and llmcore_tools and not verifier_round and not redraft and not retry_cutoff
            ) else []
            refocus_worker = (may_refocus_worker and not redraft and not retry_cutoff
                              and worker_turn.may_remind_focused_edit(_round + 1, candidate))
            needs_check = (check_tool is not None and not checkpoint_round and not missing_edits
                           and check_step in (None, _round + 1) and not tool_calls
                           and not rejected_round and not tool_stall and not redraft and not tool_rejection and not retry_cutoff
                           and llmcore_tools and _round + 1 < max_tool_rounds and check_reminder_needed(receipts))
            if (needs_check and check_step is None and receipts.before_completion != _round + 1
                    and (response_text or "").strip() and not output_limited_answer(candidate)
                    and await check_still_needs_repair(receipts)):
                # The model already saw the mismatch with repair tools available.
                # Keep its answer and the unsuccessful verdict instead of forcing another shell pass.
                needs_check = False
            if saved_answer_only and (tool_calls or rejected_round or tool_rejection or redraft or retry_cutoff
                                      or edit_repair or refocus_worker or needs_check or checkpoint_round):
                raise SavedAnswerNeedsReview
            tool_route = None
            if tool_calls:
                if cached and "tool_route" in cached:
                    tool_route = ToolRoute.from_receipt(cached["tool_route"])
                else:
                    if not cached:
                        service = (
                            {key: getattr(reply.usage, key, None) for key in ("configured_instance", "model")}
                            if reply else self.last_service or {}
                        )
                        tool_route = ToolRoute.observed(service)
                    if manual_route:
                        pinned = ToolRoute.from_receipt({"instance": provider, "model": model})
                        tool_route = pinned if tool_route is None or tool_route == pinned else None
            if receipts and not cached:
                binding = {"boundary_argument_repair": True} if extends_for_repair else {}
                model_usage = None
                if packet := (receipts.provider_attempt or {}).get("review_notices"):
                    binding["review_notice_cursor"] = notice_tip(packet)
                if checked_summary is not None:
                    binding["checked_draft_summary"] = checked_summary
                if observation is not None:
                    field = "worker_context_observation" if worker_turn else (
                        "context_observation" if receipts.interactive else "headless_context_observation"
                    )
                    binding[field] = observation
                history = None
                usage_fields = {}
                if reply:
                    history = history_receipt(saved_session.messages)["digest"]
                    if guarded_worker and worker_turn.worker.engine is None:
                        binding["worker_output_session"] = {
                            "session": asdict(reply.output_pin),
                            "store": receipts.provider_attempt["completion"]["store"],
                        }
                    if receipts.stream_category == "coding" or worker_turn:
                        from wairu.sessions.turn_usage import capture_model_usage

                        model_usage = capture_model_usage(reply)
                        usage_fields = model_usage["fields"]
                        if receipts.stream_category == "coding" or model_usage["source"] == "provider-reported":
                            binding["model_usage"] = model_usage
                        if worker_turn:
                            route = UsageRoute.observed(
                                usage_fields.get("provider"), usage_fields.get("model"), usage_fields.get("configured_instance"),
                            )
                            binding["worker_estimated_cost_usd"] = (
                                estimate_usage_cost(self._llmcore, route, usage_fields) if route else None
                            )
                    if stream_finish is not None:
                        binding["stream_finish_reason"] = stream_finish
                    if buffered_finish is not None:
                        binding["buffered_finish_reason"] = buffered_finish
                    if reply.assistant.metadata.get(_TRUNCATED_NATIVE_TOOL_STREAM) is True:
                        binding["truncated_tool_stream"] = True
                    if retry_cutoff:
                        binding["retry_truncated_tool_stream"] = True
                elif receipts.stream_category == "coding" and self._pending_recorded_usage is not None:
                    # A buffered native response can return usage without a
                    # saved-reply lookup. Context-cache fallback is not tied
                    # to this call strongly enough for a per-attempt receipt.
                    meter, source = self._pending_recorded_usage
                    if source != "estimate":
                        from wairu.sessions.turn_usage import capture_live_model_usage

                        model_usage = capture_live_model_usage(meter)
                        binding["model_usage"] = model_usage
                if receipts.budget_id:
                    attempt = receipts.provider_attempt["completion"]["key"]
                    spend = self._recorded_spending(reply, attempt, receipts)
                    await self._require_coding_settlement(spend, receipts)
                    binding["spend"] = spend
                if receipts.opened.get("swarm_scope", {}).get("allow_fork") and any(
                    call["name"] == "agent_swarm" and call["arguments"].get("fork") is True for call in tool_calls
                ):
                    fields = ("provider", "model", "configured_instance")
                    if saved:
                        service = {key: getattr(saved.usage, key, None) for key in fields}
                    else:
                        service = self.last_service or {}
                    binding["swarm_service"] = {key: service[key] for key in fields if service.get(key)}
                if tool_calls:
                    binding["tool_route"] = tool_route.receipt() if tool_route else None
                if worker_turn and not guarded_worker:
                    binding["worker_usage"] = worker_turn.usage_record(reply.usage, binding.get("model_usage"))
                if saved:
                    binding.update(attempt_sequence=recovered[0]["sequence"], assistant_id=saved.assistant.id)
                elif (tool_calls or tool_rejection or follow_input or response_schema or redraft or edit_repair or needs_check
                      or findings_limit or checkpoint_round or allow_local_verifier) and reply is None:
                    history = await self._history_digest()
                if receipts.interactive and not tool_calls and not rejected_round and not checkpoint_round and not edit_repair:
                    from wairu.sessions.session_forks import capture_fork_boundary

                    boundary = await capture_fork_boundary(
                        self._llmcore, receipts.opened, self._session_id,
                        reply.assistant.id if reply else self._assistant_message_id, response_text, session=saved_session,
                    )
                    if boundary is not None:
                        binding["fork_boundary"] = boundary
                try:
                    with receipts.journal.measure_append() if trace_settlement else nullcontext() as marks:
                        receipt_started = time.monotonic_ns() if trace_settlement else None
                        await receipts.add(
                            "attempt.reconciled" if saved else "attempt.settled",
                            str(_round),
                            step=_round,
                            text=response_text,
                            calls=tool_calls,
                            **({"request_id": request_id} if receipts.step_scoped and request_id else {}),
                            **({"before_insert": worker_turn.delivery(
                                reply, binding.get("spend"), self._observed_results if not saved else (),
                                recovered=saved is not None, session=saved_session,
                            )} if worker_turn else {}),
                            runtime=runtime_digest,
                            history=history if (tool_calls or tool_rejection or worker_turn or follow_input or retry_cutoff or allow_local_verifier
                                                or response_schema or redraft or edit_repair or needs_check
                                                or findings_limit or checkpoint_round) else None,
                            **({"tool_round_rejected": True} if rejected_round and (steering_enabled or tool_rejection) else {}),
                            **({"tool_rejection": tool_rejection} if tool_rejection else {}),
                            **({"unexpected_response_tool_call": True} if unexpected_response_call else {}),
                            **binding,
                        )
                except UnsettledTurn:
                    raise
                except (OSError, ValueError, sqlite3.Error) as exc:
                    if not worker_turn:
                        raise
                    from wairu.sessions.journal import _is_contention
                    from wairu.sessions.swarm_retry import WORKER_REPLY_PENDING

                    if _is_contention(exc):
                        raise UnsettledTurn(WORKER_REPLY_PENDING, "The journal was busy settling the saved provider reply") from exc
                    state = "budget_unconfirmed" if guarded_worker else "worker_receipt_unavailable"
                    raise UnsettledTurn(state, "The worker could not commit its saved reply and read evidence") from exc
                if receipt_started is not None:
                    self._recorder.model_settlement(
                        _round, receipts.tail, recovered=saved is not None, confirmation=confirmation,
                        receipt=(receipt_started, time.monotonic_ns()), marks=marks,
                    )
                if extends_for_repair:
                    max_tool_rounds = receipts.tool_round_limit
                    ordinary_round_limit = receipts.ordinary_tool_round_limit
                    round_limit += 1
                pending_usage, self._pending_recorded_usage = self._pending_recorded_usage, None
                if reply and (saved or pending_usage is not None):
                    estimate = binding["worker_estimated_cost_usd"] if worker_turn else "current-card"
                    self._record_usage(reply.usage, sample=model_usage, trace_usage=not saved, estimated_cost=estimate)
                elif pending_usage is not None:
                    meter, source = pending_usage
                    self._record_usage(meter, source=source, sample=model_usage)
                elif usage_fields:
                    self._record_provider_usage_details(usage_fields)
                if saved and self._recorder:
                    self._recorder.receipt("attempt.reconciled", receipts.tail)
                if (saved or deferred_check_text) and tool_calls and finish_reason == "tool_calls" and response_text:
                    await self._emit_token(response_text)
            if allow_local_verifier and (fallback := receipts.local_verifier_candidate(_round)):
                if saved_answer_only:
                    raise SavedAnswerNeedsReview
                await receipts.add("check.local_fallback", str(_round), **fallback)
                if self._recorder:
                    self._recorder.receipt("check.local_fallback", receipts.tail)
                tool_calls = [fallback["call"]]
                local_verifier = True
            if local_verifier:
                response_text, tool_rejection = "", None
            if opening_repair_read:
                llmcore_tools = ordinary_tools
            if not tool_calls:
                if (worker_turn and worker_turn.finish_after_verified_cutoff and not tool_stall
                        and _round == max(worker_turn.steps) and output_limited_answer(candidate)
                        and getattr(self._llmcore, "supports_portable_session_imports", False)):
                    from wairu.sessions.swarm_draft_checks import verified_draft_stop, verified_draft_stop_response

                    try:
                        proof = await asyncio.to_thread(verified_draft_stop, worker_turn, confirm_checkout=True)
                    except (OSError, sqlite3.Error, ValueError):
                        proof = None
                    if proof is not None:
                        return ToolTurnResult(
                            response_text=verified_draft_stop_response(proof), tools_executed=tools_executed,
                            verified_draft_completion=proof, lite_verified_draft_cutoff=True,
                            tool_round_limit_reached=limit_reached,
                        )
                if repair_catalog is not None:
                    llmcore_tools = repair_catalog
                if tool_rejection:
                    proposal_rejections[_round] = tool_rejection
                recent_reads.clear()
                recent_rounds.clear()
                if retry_cutoff:
                    request_text, request_options = TRUNCATED_TOOL_RETRY_PROMPT, {}
                    continue
                if checkpoint_round and not rejected_round and not tool_rejection:
                    llmcore_tools = [tool for tool in ordinary_tools or () if self._is_tool_allowed(tool.name)] or None
                    exclusive = ordinary_exclusive
                    request_text, request_options = CHECKPOINT_NO_RESULT_PROMPT, {}
                    if repair_guidance := checkpoint_repair_prompt(receipts, _round + 1):
                        request_text += f"\n\n{repair_guidance}"
                    continue
                if edit_repair:
                    if receipts.edit_reminder_step is None:
                        await receipts.add("edit.reminder", str(_round + 1), step=_round + 1, paths=edit_repair)
                    request_text, request_options = edit_reminder(edit_repair), {}
                    continue
                if refocus_worker:
                    if receipts.edit_reminder_step is None:
                        await receipts.add(FOCUSED_EDIT_REMINDER, str(_round + 1), step=_round + 1,
                                           reply_sequence=receipts.step_sequences[_round])
                        if self._recorder:
                            self._recorder.receipt(FOCUSED_EDIT_REMINDER, receipts.tail)
                    request_text, request_options = FOCUSED_EDIT_REMINDER_PROMPT, {}
                    continue
                if needs_check:
                    if check_step is None:
                        before = await asyncio.to_thread(
                            receipts.check_checkpoint_candidate, _round + 1, observe_files=True)
                        if before is not None:
                            await receipts.add("check.checkpoint", str(_round + 1), **before)
                        elif receipts.before_completion != _round + 1:
                            check_step = _round + 1
                            await receipts.add("check.reminder", str(check_step), step=check_step)
                    continue
                if tool_rejection:
                    if tool_rejection["repair"]:
                        previous_failure = None
                        previous_mixed_failure = None
                        request_text, request_options = _TOOL_REPAIR_PROMPT, {}
                        if receipts and receipts.boundary_argument_repair_step == _round + 1:
                            if (tool_rejection.get("issue", {}).get("code") == "unadvertised_tool"
                                    and (guidance := checkpoint_repair_prompt(receipts, _round + 1))):
                                request_text += f"\n\n{guidance}"
                            else:
                                request_text += (
                                    " Send one corrected native tool call for the next necessary action. "
                                    "Use the settled evidence and keep completed effects in place."
                                )
                        elif host_validation_policy in EXCLUSIVE_TOOL_REPAIR_POLICIES:
                            available_exclusive = sorted(tool.name for tool in llmcore_tools or () if tool.name in exclusive)
                            if available_exclusive:
                                names = ", ".join(f"`{name}`" for name in available_exclusive)
                                request_text += (
                                    " Send exactly one native tool call in the correction. "
                                    f"The following tools require their own round. {names}. "
                                    "Wait for the result before calling another tool."
                                )
                        if tool_rejection["reason"] == HOST_TOOL_REJECTION:
                            request_text += f"\n{response_text}"
                        elif issue := tool_rejection.get("issue"):
                            request_text += "\n" + format_tool_proposal_issue(issue)
                        if (receipts and (reserved := receipts.active_read_edit_reservation(_round + 1))
                                and read_recovery_editor(reserved) == PATCH_FILES):
                            continue
                        issue = tool_rejection.get("issue", {})
                        if (single_file_group_repair and _invalid_patch_group_array(issue)
                                and any(tool.name == "patch_file" for tool in llmcore_tools or ())):
                            definition, _ = self._resolve_tool("patch_file", tool_entries)
                            if local_edit(definition):
                                request_text += (
                                    "\nThe next correction uses `patch_file` for one independent literal replacement. "
                                    "Provide `path`, `old_string`, and `new_string` as separate JSON strings. "
                                    "Use the saved file text to select a unique replacement."
                                )
                                continue
                        scoped_verifier_rejection = (
                            verifier_opening and issue.get("tool") == "run_command"
                            and any(item["path"] == ["command"] and item["rule"] == "enum"
                                    for item in issue.get("violations", ()))
                        )
                        if scoped_verifier_rejection and enum_repair_policy == BRIEF_ENUM_ARGUMENT_REPAIR:
                            request_text += "\n"
                            if any(tool.name == "read_file_lines" for tool in llmcore_tools or ()):
                                request_text += "If you were inspecting source, use `read_file_lines` instead. "
                            request_text += "For verification, copy the exact command from the advertised schema."
                            continue
                        if argument_hints and issue.get("violations"):
                            for tool in llmcore_tools or ():
                                if tool.name == issue["tool"]:
                                    if hint := format_tool_argument_contract(tool.parameters):
                                        request_text += "\n" + hint
                                    if receipts.opened.get("native_argument_nested_repair_hint"):
                                        if nested := format_nested_tool_argument_contract(tool.parameters, issue["violations"]):
                                            request_text += "\n" + nested
                                    if (receipts.opened.get("native_patch_group_repair_hint") and _invalid_patch_group_array(issue)
                                            and any(option.name == "patch_file" for option in llmcore_tools)):
                                        request_text += (
                                            "\nFor independent replacements, start with one `patch_file` call on the next file. "
                                            "Pass `path`, `old_string`, and `new_string` as separate JSON strings. "
                                            "Wait for the edit result before proposing another edit. "
                                            "If the changes need one atomic group, use `patch_files` with an actual "
                                            "JSON array for `files` and use the exact read revision for each file."
                                        )
                                    if (foreground_hints and tool.name == SAVED_TEXT_READ_TOOL
                                            and any(item["path"] == ["ref"] and item["rule"] in TOOL_SCHEMA_STRING_RULES
                                                    for item in issue["violations"])):
                                        request_text += (
                                            "\nCopy `ref` exactly from a `saved_text` selector in the delivered evidence. "
                                            "If no selector was delivered, answer from the original tool results or read the current source."
                                        )
                                    if scoped_verifier_rejection:
                                        request_text += (
                                            "\n`run_command` is reserved for the configured verification commands in its schema. "
                                            "Use the advertised file or search tools to inspect the workspace."
                                        )
                                    break
                        continue
                    if response_schema:
                        structured_output = response_schema.result(AnswerCheck("tool_proposal_rejected"), repair_step is not None)
                    if ((steering_enabled and await asyncio.to_thread(queued_steering, receipts))
                            or await participant_pending()):
                        raise UnsettledTurn("steering_boundary", "The preceding native tool group was rejected")
                    if (reserves_check and check_step in (None, _round + 1)
                            and check_follows_rejected_proposal(receipts, _round + 1)
                            and check_reminder_needed(receipts)):
                        if check_step is None:
                            check_step = _round + 1
                            await receipts.add("check.reminder", str(check_step), step=check_step)
                        check_after_rejection = True
                        continue
                    break
                if check_after_rejection and response_schema:
                    structured_output = response_schema.result(AnswerCheck("tool_proposal_rejected"), repair_step is not None)
                    break
                if response_schema:
                    if repair_step == _round + 1:
                        continue
                    reason = await self._moderate_model_output(response_text, [])
                    if reason is not None:
                        check = AnswerCheck("moderation_blocked")
                    elif unexpected_response_call:
                        check = AnswerCheck("unexpected_tool_call")
                    else:
                        check = (receipts.check_structured_answer(candidate) if receipts
                                 else response_schema.check(response_text))
                    if check.reason is not None and reason is None and repair_step is None:
                        repair_step = _round + 1
                        repair_reason = check.reason
                        if native_response_repair:
                            repair_format = self._native_response_repair_format(
                                response_schema, provider, model, receipts, pinned=bool(route_options.get("target")),
                            )
                        if receipts:
                            await receipts.add("response.repair_requested", str(repair_step),
                                               step=repair_step, reason=repair_reason,
                                               **({"response_format": repair_format} if repair_format is not None else {}))
                        continue
                    structured_output = response_schema.result(check, repair_step is not None)
                    output_truncated = check.reason == OUTPUT_LIMIT_REASON
                else:
                    saw_output_limit |= report_output_limit and output_limited_answer(candidate)
                    correction_rounds = len(receipts.findings_repairs) if findings_limit else 0
                    if redraft and not tool_stall and redraft_step is None and _round + 1 < round_limit + correction_rounds:
                        redraft_step, redraft_instruction = _round + 1, redraft
                        continue
                next_step = _round + 1
                steer_next = bool(steering_enabled and (
                    receipts.steering_steps[next_step] if next_step in receipts.steering_steps
                    else await asyncio.to_thread(queued_steering, receipts)
                ))
                advice_next = bool(live_advice and (
                    receipts.participant_steps[next_step] if next_step in receipts.participant_steps
                    else await participant_pending()
                ))
                if _round + 1 < round_limit and (steer_next or advice_next):
                    if rejected_round:
                        raise UnsettledTurn("steering_boundary", "The preceding native tool group was rejected")
                    if live_advice and live_advice.get("with_sources"):
                        # Either inbox can receive more input before this continuation binds both.
                        request_text = (
                            "Continue the owner's task using any newly delivered participant advice and operator steering."
                        )
                    else:
                        request_text = (CONTINUE_STEERED_TURN if steer_next else
                                        "Continue the owner's task with the newly delivered participant advice.")
                    request_options = {}
                    if _round + 1 >= ordinary_round_limit:
                        llmcore_tools = None
                    continue
                if (findings_limit and next_step < round_limit + findings_limit and not tool_stall
                        and not (saw_output_limit and finish_reason != "stop") and not output_truncated
                        and not (structured_output or {}).get("response_validation", {}).get("reason")):
                    if next_step in receipts.findings_repairs:
                        continue
                    if len(receipts.findings_repairs) < findings_limit:
                        from wairu.sessions.turn_findings import read_findings_repair

                        if draft := await asyncio.to_thread(read_findings_repair, receipts):
                            if saved_answer_only:
                                raise SavedAnswerNeedsReview
                            await receipts.add("findings.repair_requested", str(next_step), **draft)
                            continue
                if response_schema:
                    break
                empty_synthesis = not tool_stall and empty_tool_synthesis(
                    candidate, empty_limit, recognize_cutoff=recognize_cutoff,
                )
                output_truncated = saw_output_limit and not tool_stall and not empty_synthesis and finish_reason != "stop"
                break

            # SF-1: post-flight moderation on the model output, BEFORE any
            # tool of this round runs.  A BLOCK replaces every tool result of
            # the round with a moderation error and skips execution entirely;
            # the errors are still fed back so the model can correct.  Covers
            # the legacy and R-2 native tool-role paths identically.  Disabled
            # (the default) is a no-op.
            moderation_reason = await self._moderate_model_output(response_text, tool_calls)
            pending_before = len(pending_approvals)
            round_options = {
                "advertised_names": {tool.name for tool in proposal_tools or ()}
                if self.coding_loop or peers or self._tool_catalog_permission is not None
                else None,
                "tools_executed": tools_executed,
                "pending_approvals": pending_approvals,
            }
            # A settled successor already consumed this round's feedback.
            # Later recorded edits may legitimately replace its file image.
            historical_worktree_feedback = bool(
                worker_turn and worker_turn.worker.checkout and cached and _round < saved_worker_step
            )
            recover_worktree_calls = bool(worker_turn and cached and not recovered and not historical_worktree_feedback)
            with (
                provider_tool_scope(
                    tool_route, guarded=self._spend_guard is not None,
                    observe_usage=lambda name, usage: self._record_usage(usage, provider_tool=name),
                ),
                read_path_hint_scope(self.coding_loop and host_validation_policy in WORKSPACE_PATH_POLICIES),
                symbol_suggestion_scope(host_validation_policy in SYMBOL_SUGGESTION_POLICIES),
            ):
                round_results = await self._run_tool_step(
                    tool_calls, tool_entries, receipts=receipts, step=_round,
                    moderation_reason=moderation_reason, swarm_retry=swarm_retry,
                    question_prompt=question_prompt, native_read_advice_version=native_read_advice_version,
                    verifier_preflight=verifier_preflight, recover_worktree_calls=recover_worktree_calls,
                    **round_options,
                )
            if worker_turn and worker_turn.workflow_review_source_changed():
                return ToolTurnResult(
                    response_text=WORKFLOW_REVIEW_REVISION_NOTICE, tools_executed=tools_executed,
                    tool_stop=WORKFLOW_REVIEW_REVISION_CHANGED,
                )
            if legacy_searches:
                # Retain the saved schema's model-facing follow-up affordances.
                for index, result in enumerate(round_results):
                    payload = result.get("result")
                    if result.get("tool_name") in legacy_searches and isinstance(payload, dict) and "next_search" in payload:
                        round_results[index] = {**result, "result": {k: v for k, v in payload.items() if k != "next_search"}}

            # If every call this round was denied-pending and none executed,
            # optionally break without feeding denial errors back (fly mode) to
            # avoid poisoning the session history.
            any_succeeded = any(r.get("success") for r in round_results)
            review_pending = any(result.get("error_code") == TOOL_APPROVAL_PENDING for result in round_results)
            if self._defer_pending_approvals and not any_succeeded and pending_approvals:
                logger.info(
                    "All tool calls pending approval — skipping feedback to avoid "
                    "session-history poisoning"
                )
                break

            if stop_on_repeat and tool_stall is None and not review_pending:
                if receipts:
                    if tool_stall := receipts.tool_stall_evidence(_round):
                        await receipts.add("tools.stalled", str(_round), **tool_stall)
                        if self._recorder:
                            self._recorder.receipt("tools.stalled", receipts.tail)
                else:
                    failure = failed_tool_round(tool_calls, round_results)
                    if failure and failure == previous_failure and not input_changed:
                        tool_stall = {"step": _round, "sha256": failure}
                    previous_failure = failure
                    context = (tool_route, tuple(tool.name for tool in llmcore_tools or ()))
                    if input_changed or context != read_context:
                        recent_reads.clear()
                        recent_rounds.clear()
                        previous_mixed_failure = None
                    read_context = context
                    read_proofs = [self._local_read_eligible(*self._resolve_tool(call["name"], tool_entries))
                                   for call in tool_calls]
                    mixed = mixed_failed_tool_round(tool_calls, round_results, read_proofs)
                    if mixed and mixed == previous_mixed_failure:
                        tool_stall = {"step": _round, "sha256": mixed, "reason": TOOL_MIXED_STALLED}
                    previous_mixed_failure = mixed
                    if all(read_proofs):
                        read = local_read_round(tool_calls, round_results, order_independent=True)
                    else:
                        read = None
                    if read:
                        recent_reads = [*recent_reads[-5:], read]
                        tool_stall = repeated_local_reads(_round, recent_reads)
                    else:
                        recent_reads.clear()
                    candidate = (cycle_round(tool_calls, round_results, read=read, failure=failure, mixed=mixed)
                                 if len(pending_approvals) == pending_before else None)
                    if candidate is None:
                        recent_rounds.clear()
                    elif tool_stall is None:
                        recent_rounds = [*recent_rounds[-5:], candidate]
                        tool_stall = repeated_failure_cycle(_round, recent_rounds)

            if receipts and receipts.local_stall_at is not None and (
                not steering_enabled or not await asyncio.to_thread(queued_steering, receipts)
            ) and not await participant_pending():
                break

            if reserves_check and tool_stall is None and (checkpoint := await asyncio.to_thread(
                receipts.check_checkpoint_candidate, _round + 1, observe_files=True,
            )):
                await receipts.add("check.checkpoint", str(_round + 1), **checkpoint)
            next_step = _round + 1
            if (check_reminder_enabled and tool_stall is None
                    and any(tool.name in NATIVE_EDIT_TOOLS and self._is_tool_allowed(tool.name)
                            for tool in ordinary_tools or ())
                    and (check := receipts.check_repair_candidate(next_step))):
                inputs = await asyncio.to_thread(observe_final_check_edits, receipts, check)
                if any(row["state"] != "after" for row in inputs or ()):
                    await receipts.add("check.repair_needed", str(next_step), step=next_step,
                                       result_sequence=check["result_sequence"], inputs=inputs)
            if reserves_check and tool_stall is None and (finish := receipts.check_finish_candidate(next_step)):
                await receipts.add("check.finish", str(next_step), **finish)
                check_finish_step = next_step
            if reserves_check and check_step is None:
                after_stall = check_follows_tool_stall(receipts, next_step)
                if (after_stall or (tool_stall is None and next_step == ordinary_round_limit)) and check_reminder_needed(receipts):
                    check_step = next_step
                    linkage = {"tool_stall_at": receipts.tool_stall["sequence"]} if after_stall else {}
                    await receipts.add("check.reminder", str(check_step), step=check_step, **linkage)

            if (recovery_editors and not review_pending and tool_stall is None
                    and (target := receipts.read_edit_recovery_candidate(next_step))
                    and (editor_name := read_recovery_editor(target)) in recovery_editors
                    and any(tool.name == editor_name and self._is_tool_allowed(editor_name) for tool in ordinary_tools or ())
                    and (not steering_enabled or not await asyncio.to_thread(queued_steering, receipts))
                    and not await participant_pending()):
                await receipts.add(READ_EDIT_RECOVERY, str(next_step), **target)
                if self._recorder:
                    self._recorder.receipt(READ_EDIT_RECOVERY, receipts.tail)

            if repair_catalog is not None:
                llmcore_tools = repair_catalog
            if checkpoint_round:
                llmcore_tools, exclusive = ordinary_tools, ordinary_exclusive

            # The legacy profile reserves feedback for the answer. A coding
            # turn can take dependent steps until its last execution round.
            # Honor any allowlist revocation since the previous advertisement.
            if (self.coding_loop and tool_stall is None and check_finish_step is None and not review_pending
                    and _round + 1 < ordinary_round_limit and _round != check_step):
                if deferred and deferred.observe(round_results):
                    llmcore_tools = [
                        tool for tool in llmcore_tools or [] if tool.name not in deferred.definitions
                    ] + convert_tools_to_llmcore(deferred.active_definitions())
                llmcore_tools = [
                    tool for tool in llmcore_tools or [] if self._is_tool_allowed(tool.name)
                    and (tool.name != OUTPUT_READER_TOOL or output_reader is None or output_reader.allowed())
                ] or None
            else:
                llmcore_tools = None
            if limit_synthesis and _round + 1 == max_tool_rounds:
                limit_reached = max_tool_rounds
            if worker_turn and worker_turn.worker.draft_check:
                from wairu.sessions.swarm_draft_checks import with_draft_check

                try:
                    round_results = await asyncio.to_thread(
                        with_draft_check, worker_turn, _round, tool_calls, round_results,
                        historical=historical_worktree_feedback,
                    )
                except StopBeforeDispatch:
                    raise asyncio.CancelledError(MEMBER_STOP) from None
            if receipts and receipts.step_scoped:
                # The journal sorts object keys. Render the same arguments and
                # results before and after reopening a recorded step.
                tool_calls = json.loads(json.dumps(tool_calls, sort_keys=True))
                round_results = json.loads(json.dumps(round_results, sort_keys=True))
            feedback_results = round_results
            if literal_edit_feedback:
                calls_by_id = {call["id"]: call for call in tool_calls}
                feedback_results = [
                    _with_literal_edit_feedback(receipts, _round, calls_by_id[result["call_id"]], result)
                    for result in round_results
                ]
            reader_callable = bool(output_reader and any(tool.name == OUTPUT_READER_TOOL for tool in llmcore_tools or ()))
            feedback_messages = None if local_verifier else self._build_tool_feedback_messages(
                tool_calls, feedback_results, output_reader=reader_callable, include_error_code=include_error_code,
            )
            if feedback_messages is not None and self._context_window is not None:
                feedback_messages[0] = self._windowed_tool_request(feedback_messages[0], raw_response, response_text)
            verify_staged_worktree_feedback = None
            if worker_turn and cached and not recovered and not historical_worktree_feedback:
                if worker_turn.worker.checkout:
                    from wairu.sessions.swarm_compaction import WORKTREE_LIVE_STAGED
                    from wairu.sessions.swarm_worktrees import WORKTREE_NUMBERED_READS

                    verify_worktree = partial(
                        self._verify_recovered_worktree_feedback, worker_turn, _round, tool_entries,
                        tool_calls, round_results, guarded=guarded_worker,
                    )
                    if (feedback_messages and self._supports_required_feedback()
                            and (worker_turn.opened.get("compaction") or {}).get(WORKTREE_LIVE_STAGED)
                            and all(call["name"] in WORKTREE_NUMBERED_READS | {"grep"} for call in tool_calls)):
                        verify_staged_worktree_feedback = verify_worktree
                    else:
                        await verify_worktree()
                elif not worker_turn.worker.workflow_review_file:
                    await self._verify_worker_read_feedback(
                        worker_turn, _round, tool_entries, tool_calls, round_results, guarded=guarded_worker,
                    )
            if worker_turn and request_id and feedback_messages:
                feedback_messages, pending_reads = await asyncio.to_thread(
                    worker_turn.feedback, _round, request_id, round_results, feedback_messages, observe=observe_reads,
                )
            elif observe_reads and request_id and feedback_messages and not cached:
                pending_reads = await asyncio.to_thread(
                    prepare_reads, worker_inbox, self._session_id, request_id, round_results, feedback_messages[1:],
                    reader_tools=observe_reads,
                )
            continuation = self._continuation
            if review_pending:
                continuation = (
                    "Summarize the completed tool results. The operator will decide the pending approvals "
                    "before the next tool round."
                )
            elif _round + 1 == check_step:
                continuation = CHECK_REMINDER_PROMPT
                if tool_stall:
                    continuation += f"\n\n{STALL_CHECK_GUIDANCE}"
            elif tool_stall:
                continuation = TOOL_STALL_CONTINUATIONS[tool_stall.get("reason", TOOL_STALLED)]
            elif _round + 1 == check_finish_step:
                continuation = CHECK_FINISH_PROMPT
            elif check_reminder_enabled and _round + 1 in receipts.checkpoints:
                continuation = CHECKPOINT_PROMPT
            elif limit_reached:
                continuation = TOOL_LIMIT_SYNTHESIS
                if worker_signal:
                    continuation = f"{continuation} {worker_signal}"
            elif reserves_check and (repair_guidance := checkpoint_repair_prompt(receipts, _round + 1)):
                continuation = repair_guidance
            elif (reserves_check and llmcore_tools
                    and receipts.opened.get("reserved_check_guidance") is True
                    and (round_notice := reserved_round_notice(receipts, _round + 1))):
                continuation = f"{continuation}\n\n{round_notice}"
            if receipts and receipts.opened.get("headless_repair_progress"):
                from wairu.sessions.repair_progress import latest_repair_regression, regression_guidance

                if regression := latest_repair_regression(receipts, _round + 1):
                    continuation += "\n\n" + regression_guidance(regression, tools_allowed=bool(llmcore_tools))
            if (checkpoint_round and (smoke_command := receipts.checkpoint_command(_round))
                    and smoke_command != receipts.opened["required_check"]):
                continuation += f"\n\n{SMOKE_CHECK_FEEDBACK}"
                smoke = smoke_check_report(receipts, _round, smoke_command)
                if smoke["status"] == "inconsistent":
                    continuation += f" {check_conflict_detail(smoke)}. The early checkpoint is incomplete."
            if (
                check_reminder_enabled
                and (check := required_check_report(receipts, pending=True))
                and check.get("step") == _round
            ):
                if (not llmcore_tools and receipts.opened.get("observe_required_check_edits")
                        and _round + 1 == receipts.check_summary_step
                        and (check["status"] == "passed" or receipts.check_summary_inputs)):
                    continuation, check_summary_inputs = await check_summary_guidance(receipts, check, continuation)
                elif ((receipts.opened.get("observe_required_check_edits")
                     or receipts.opened.get("required_edit_version") == REQUIRED_EDIT_CHECK_GUIDANCE_VERSION)
                        and (paths := check.get("unconfirmed_edit_inputs"))):
                    continuation += (
                        f"\n\nThe shell exited with code 0 while approved edits were unconfirmed for {json.dumps(paths)}. "
                        "Verify the current file images before running the exact required check again. "
                        "If tools are unavailable, report the superseded check."
                    )
                elif check["status"] == "inconsistent":
                    continuation += f"\n\n{check_conflict_detail(check)}. The required check is incomplete."
                elif check.get("test_pipeline_runner"):
                    continuation += (
                        "\n\nThe required check is incomplete because its pipeline hid the test runner's exit. "
                        "Report that the required command needs a direct test invocation or a shell with pipefail."
                    )
                elif (receipts.opened.get("repeated_tool_failure", 0) >= PYTEST_COLLECTION_FAILURE_POLICY
                      and (check_hint := check_collection_guidance(receipts, check))):
                    continuation += f"\n\n{check_hint}"
            if check_after_rejection:
                continuation += f"\n\n{REJECTED_PROPOSAL_CHECK_GUIDANCE}"
            if local_verifier:
                local_note = LOCAL_VERIFIER_FEEDBACK
                if checkpoint_round and receipts.checkpoint_command(_round) != receipts.opened["required_check"]:
                    local_note = "The result below records Wairu's local smoke-check proposal."
                continuation = f"{local_note}\n\n{continuation}"
            if worker_turn and not tool_stall and not limit_reached:
                if worker_turn.settled_focused_patch_read(_round):
                    repair = worker_turn.refreshed_patch_scope(_round + 1)
                    if repair is not None and repair[1] is None:
                        continuation += (
                            "\n\nThe one-time read did not verify all requested revisions. "
                            "Report which sources could not be refreshed and leave the group unapplied."
                        )
                    else:
                        continuation += (
                            "\n\nThe one-time read is complete and its tool is no longer available. "
                            "Use the revisions in the read result to submit the complete corrected patch."
                        )
                        if repair is not None:
                            continuation += (
                                " Keep every file in the original group and copy the unrefreshed entries exactly. "
                                "Refreshed revisions by path: " + json.dumps(repair[1], separators=(",", ":"))
                            )
                elif (sources := worker_turn.settled_focused_patch_read(_round - 1)) and len(tool_calls) == 1:
                    call = tool_calls[0]
                    if (call["name"] == PATCH_FILES and tool_outcome_ok(PATCH_FILES, round_results[0])
                            and set(sources) <= {operand["path"] for operand in call["arguments"]["files"]}):
                        continuation += (
                            "\n\nThe corrected patch was applied to all refreshed sources. "
                            "Use the patch receipt as evidence for your report. The one-time read is no longer "
                            "available. If the original assignment is complete, answer now without another tool call."
                        )
            flat_output_references = paired_flat_feedback and reader_callable
            if paired_flat_feedback and len(tool_calls) > 1:
                results_text = _format_paired_flat_feedback(
                    tool_calls, feedback_results, continuation, include_error_code=include_error_code,
                    output_reader=flat_output_references,
                )
            else:
                results_text = format_tool_results_as_message(
                    feedback_results, continuation=continuation, include_error_code=include_error_code,
                    output_reader=flat_output_references,
                )
            if feedback_messages is not None:
                request_text = continuation
                request_options = {
                    "extra_messages": feedback_messages,
                    "window_record_text": results_text,
                }
                if self._supports_required_feedback():
                    request_options["required_tool_result_ids"] = tuple(
                        message.id for message in feedback_messages[1:]
                    )
                    if verify_staged_worktree_feedback is not None:
                        request_options["verify_staged_worktree_feedback"] = verify_staged_worktree_feedback
            else:
                if receipts and _round + 1 in receipts.compact_feedback:
                    raise UnsettledTurn("contract_changed", "Saved compact feedback requires native tool roles")
                request_text = results_text
                request_options = {}

        if tool_stall:
            stop = tool_stall.get("reason", TOOL_STALLED)
            expose = bool(receipts and not structured_output and verified_completion_evidence(receipts))
            saved_text = (receipts.steps[max(receipts.steps, default=-1)].get("text") or "") if receipts else ""
            response_text = stalled_tool_response(stop, saved_text if expose else response_text, expose_text=expose)
        elif check_after_rejection:
            stop = TOOL_REJECTED
            tool_rejection = receipts.steps[check_step - 1]["tool_rejection"]
            if empty_synthesis:
                response_text = EMPTY_SYNTHESIS_NOTICE
        elif empty_synthesis:
            response_text, stop = EMPTY_SYNTHESIS_NOTICE, TOOL_SYNTHESIS_EMPTY
        else:
            # The durable stop stays TOOL_REJECTED: the journal's turn.closed
            # validator derives it from the typed final rejected step.  The
            # required-check exit-code precedence is a CLI choice made where
            # the command emits its result.
            stop = TOOL_REJECTED if tool_rejection else None
        rejection_issue = (tool_rejection or {}).get("issue") if stop == TOOL_REJECTED else None
        return ToolTurnResult(
            response_text=response_text,
            tools_executed=tools_executed,
            pending_approvals=pending_approvals,
            structured_output=structured_output,
            tool_stop=stop,
            tool_rejection_code=(rejection_issue or {}).get("code"),
            tool_round_limit_reached=limit_reached,
            output_truncated=output_truncated or bool(receipts and receipts.truncated_tool_stream),
            checked_summary_finish=worker_turn.checked_summary_finish if worker_turn else None,
        )

    async def _prepare_file_guidance(self, receipts: CodingReceipts, step: int, tool_entries: list) -> str | None:
        from wairu.workspace_instructions import assemble_workspace_guidance, capture_file_instructions

        captures = receipts.instruction_captures
        previous = receipts.steps.get(step - 1, {})
        for call in previous.get("calls", ()):
            key = receipts.call_key(step - 1, call["id"])
            target = receipts.file_instruction_targets.get(key)
            if not target or key in receipts.instruction_activations:
                continue
            definition, source = self._resolve_tool(target["tool"], tool_entries)
            if not _instruction_file_tool(definition, source) or not self._is_tool_allowed(target["tool"]):
                continue
            roots = definition.handler.__self__.allowed_dirs
            try:
                captured = await asyncio.to_thread(capture_file_instructions, target["path"], roots, captures)
                if captured is not None:
                    assemble_workspace_guidance([*captures, captured])
            except (OSError, ValueError, RuntimeError) as exc:
                raise UnsettledTurn(
                    "instruction_scope_unavailable", "Could not capture instructions for a settled file operation. " + str(exc),
                ) from exc
            if captured is None:
                continue
            await receipts.add(
                "instructions.activated", key, step=target["step"], call_id=target["call_id"],
                result_sequence=target["sequence"], capture=captured,
            )
            captures.append(captured)
        return assemble_workspace_guidance(captures)

    async def _assemble_worker_input(
        self, receipts: RecordedWorkerTurn, step: int, request: str,
    ) -> tuple[dict, str, list[str]]:
        binding, instructions = await asyncio.to_thread(receipts.steering_input, step)
        guidance = []
        for instruction in instructions:
            if source := instruction.get("source"):
                from wairu.integrations.grimoire_runtime import bundled_runtime

                envelope = {**source, "observation": instruction["text"], "sequence": instruction["sequence"]}
                text = bundled_runtime().render(
                    "wairu/subagents/peer_observation", envelope=json.dumps(envelope, ensure_ascii=False),
                )
                guidance.append(PEER_GUIDANCE)
            else:
                text = "Operator instruction:\n" + json.dumps(instruction, ensure_ascii=False)
                guidance.append(STEERING_GUIDANCE)
            request = f"{request}\n\n{text}" if request else text
        return binding, request, list(dict.fromkeys(guidance))

    async def _chat_recorded(
        self, receipts: CodingReceipts, step: int, request_text: str, system_prompt: str, options: dict[str, Any],
        *, output_reader: bool, file_reader: bool, runtime_digest: str, peer_input: dict | None = None,
        tool_inventory: list[dict] | None = None, mcp_catalog_sha256: str | None = None,
        mcp_catalog_names: list[str] | None = None,
        mcp_catalog_blocked_names: list[str] | None = None,
        review_jobs=None, mcp_reader=None, text_reader=None, output_redraft=False, verifier_cache=None,
        live_source_allowed=None, check_summary_inputs: list[dict] | None = None, verify_staged_worktree_feedback=None,
    ) -> tuple[str | None, tuple[dict[str, Any], Any] | None]:
        """Return the live answer or the exact saved reply recovered after dispatch."""
        if receipts.saved_answer_only:
            raise SavedAnswerNeedsReview
        if "pool_retry_at_ms" in receipts.pool_cooldown_status():
            raise UnsettledTurn("pool_cooling_down", "All recorded pool members are in a verified rate-limit cooldown")
        disabled_tool_catalog_sha256 = verifier_cache[1] if verifier_cache else None
        admitted_attempt = receipts.provider_attempt or {}
        if (admitted_attempt.get("step") == step
                and admitted_attempt.get("disabled_tool_catalog_sha256") != disabled_tool_catalog_sha256):
            raise UnsettledTurn("contract_changed", "The recorded Responses tool cache declaration changed")
        if receipts.requires_guarded_context(step):
            if self._spend_guard is None or not self._supports_chat_field("require_guarded_context"):
                raise UnsettledTurn("contract_changed", "The recorded turn cannot enforce its guarded context")
            options = {**options, "route_options": {**(options.get("route_options") or {}), "require_guarded_context": True}}
        from wairu.sessions.provider_failure import (
            format_provider_failure, provider_failure_metadata, unconfirmed_buffered_failure,
        )
        from wairu.sessions.recorded_provider import record_provider_outcomes
        from wairu.sessions.recorded_throttle import ThrottleProbe, can_observe_direct_throttle, wait_for_throttle_retry
        from wairu.sessions.headless_compaction import (
            guide_saved_text_request,
            rolling_compaction_options,
            worker_assignment_guidance,
            worker_rolling_policy,
        )
        from wairu.sessions.participant_inbox import ParticipantInputAdvanced, bind_participant_input, pending_participant_attempt

        pinned_assignment = None
        if step and (receipts.guarded_feedback_context
                     or (isinstance(receipts, RecordedWorkerTurn) and receipts.direct_input_window)):
            task = receipts.opened.get("guarded_feedback_assignment", receipts.opened["prompt"])
            steered = not task or (isinstance(receipts, RecordedWorkerTurn) and receipts.pin_wake_assignment)
            if steered:
                from wairu.sessions.swarm_history_inputs import steered_opening_message

                session = await self._llmcore.get_session(receipts.opened["llmcore_session_id"])
                opening = await asyncio.to_thread(steered_opening_message, receipts, session.messages, required=True)
                task = opening.content
            pinned_assignment = worker_assignment_guidance(None, task, steered=steered)
        if isinstance(receipts, RecordedWorkerTurn) and (
            pinned_assignment is not None or receipts.opened.get("inherited_operator_instructions")
        ):
            prior_instructions = await asyncio.to_thread(receipts.prior_operator_instructions, step)
            if prior_instructions:
                precedence = (
                    "Apply them where relevant to the current assignment. Later operator instructions take precedence.\n"
                    if receipts.opened.get("inherited_operator_instructions") else
                    "Apply them unless a later operator instruction supersedes them. "
                    "Follow any operator instruction in the current request last.\n"
                )
                guidance = (
                    "Previously delivered operator instructions for this assignment, in delivery order. "
                    + precedence + json.dumps(prior_instructions, ensure_ascii=False)
                )
                pinned_assignment = f"{pinned_assignment}\n\n{guidance}" if pinned_assignment else guidance

        if receipts.headless_task_context:
            if not supports_request_guidance(self._llmcore):
                raise UnsettledTurn("context_recovery_unavailable", "Preserving the headless task requires llmcore request guidance")
            if step:
                original = receipts.opened["prompt"]
                if receipts.opened.get("headless_repair_guidance"):
                    from wairu.sessions.headless_repair import repair_continuation_guidance

                    original = repair_continuation_guidance(original)
                guidance = options.get("request_guidance")
                combined = f"{guidance}\n\n{original}" if guidance else original
                if len(combined.encode()) <= MAX_GUIDANCE_BYTES:
                    options = {**options, "request_guidance": combined}
                elif receipts.opened.get("pin_task"):
                    raise UnsettledTurn(
                        "context_instructions_overflow", "The pinned task and project guidance exceed the native guidance limit",
                    )
                else:
                    # Keep longer tasks in the required query when they cannot fit the guidance field.
                    request_text = f"{original}\n\n{request_text}"
                    if not guidance:
                        options = {**options, "request_guidance": "Continue the original task with the available evidence."}
        projection = receipts.compact_feedback.get(step)
        offloaded = receipts.offloaded_feedback.get(step)
        model_reader = output_reader and any(tool.name == OUTPUT_READER_TOOL for tool in options.get("tools") or ())
        owner_excerpt = not options.get("tools") and receipts.final_shell_offload_allowed(step)
        shell_offload = receipts.opened.get("offload_shell_feedback") and (model_reader or owner_excerpt)
        file_offload = receipts.opened.get("offload_file_feedback") and text_reader and any(
            tool.name == SAVED_TEXT_READ_TOOL for tool in options.get("tools") or ()
        )
        if (
            not offloaded and (shell_offload or file_offload)
            and options.get("required_tool_result_ids") and (receipts.provider_attempt or {}).get("step") != step
        ):
            if packet := await asyncio.to_thread(
                self._feedback_offload_packet, receipts, step, options, shell=shell_offload,
                model_reader=model_reader, text_reader=text_reader if file_offload else None, owner=owner_excerpt,
            ):
                await receipts.add("feedback.offloaded", str(step), step=step, **packet)
                offloaded = receipts.offloaded_feedback[step]
        if offloaded:
            options = self._project_feedback(options, offloaded["feedback"])
            if self._recorder:
                self._recorder.receipt("feedback.offloaded", offloaded["sequence"])
        staged_source_retirement = staged_revisions = None
        if (step and receipts.opened.get("staged_search_source_history") is True
                and options.get("required_tool_result_ids")
                and any(row["step"] == step - 1 and row["result"].get("workspace_search") is True
                        for row in receipts.results.values())):
            from wairu.sessions.search_source_retirement import staged_search_projections
            from wairu.sessions.swarm_source_retirement import coding_source_revisions

            staged_revisions = await asyncio.to_thread(coding_source_revisions, receipts, step)
            staged, staged_source_retirement = await asyncio.to_thread(
                staged_search_projections, receipts, step, options, staged_revisions, self._session_id,
            )
            if staged:
                if not self._supports_chat_field("required_staged_tool_result_projections"):
                    raise UnsettledTurn("contract_changed", "Staged search retirement requires llmcore support")
                options = {**options, "required_staged_tool_result_projections": staged}
        headless_rolling = receipts.opened.get("headless_compaction")
        if headless_rolling:
            from wairu.sessions.coding_handoff import supports_handoff

            if not self.supports_planning() or not supports_handoff(self._llmcore):
                raise UnsettledTurn("context_recovery_unavailable", "Headless compaction needs native tool feedback and handoffs")
            if not headless_rolling.get("native_tokenizer"):
                options = await rolling_compaction_options(self._llmcore, receipts, step, request_text, options,
                                                           headless_rolling, text_reader=text_reader)
                headless_rolling = None
        interactive_compaction = receipts.opened.get("interactive_compaction")
        if interactive_compaction and not self.supports_interactive_compaction():
            raise UnsettledTurn("context_recovery_unavailable", "Interactive compaction requires llmcore active history handoffs")
        worker_turn = receipts if isinstance(receipts, RecordedWorkerTurn) else None
        # [wairu.protocol] tools_disabled_stream_rejection: a recorded,
        # direct, unguarded native worker turn shares the foreground
        # tools-disabled rejection receipt boundaries.  Its pinned
        # MemberRoute proves the route without a spend guard, so the
        # predicate admits the normal exact live route instead of
        # requiring no member route at all.
        direct_unguarded_worker = bool(
            worker_turn and worker_turn.worker.native_stream and not worker_turn.worker.guarded
            and self._spend_guard is None and self._coding_pool is None
            and self._member_route == worker_turn.worker.route
        )
        worker_compaction = worker_rolling_policy(receipts.opened) if worker_turn else None
        adaptive_feedback = {}
        if (headless_rolling or interactive_compaction or worker_compaction or {}).get("tokenizer_offload_feedback"):
            adaptive_feedback = dict(prepare_feedback=partial(self._pressure_feedback_packet, receipts, step,
                                     output_reader=output_reader, text_reader=text_reader), project_feedback=self._project_feedback)
        refusal = None
        reactive = receipts.reactive_context
        pool_input_limit = receipts.opened.get("pool_input_limit")
        if pool_input_limit:
            from llmcore.context.recovery import ContextRecovery, LocalInputLimitRejection

            self._require_pool_input_policy(receipts.opened["pool_input_policy"], input_limit=pool_input_limit)
        if reactive or pool_input_limit:
            from llmcore.context import ContextRequestRejected, ContextRetryRefused

        if reactive:
            from wairu.sessions.reactive_compaction import (
                recovery_options, require_reactive_context, require_worker_context_recovery, stop_context_retry,
            )

            if worker_turn:
                require_worker_context_recovery(self._llmcore, worker_turn)
            else:
                require_reactive_context(
                    self._llmcore, targeted="context_retry_target" in receipts.opened, guarded=bool(receipts.budget_id),
                    pooled=bool(receipts.pool), input_window=receipts.direct_input_window,
                )
        while True:
            retry_at_ms = (receipts.pending_provider_retry or {}).get("retry_at_ms")
            if retry_at_ms is not None:
                await wait_for_throttle_retry(retry_at_ms, self._retry_policy, on_wait=self._on_provider_wait)
            if not projection and receipts.rejections.get(step) and options.get("required_tool_result_ids"):
                projection = await asyncio.to_thread(
                    self._compact_recorded_feedback, receipts, step, options,
                    output_reader=output_reader, file_reader=file_reader, mcp_reader=mcp_reader, text_reader=text_reader,
                )
                if projection:
                    await receipts.add("feedback.compacted", str(step), step=step, feedback=projection)
            if projection:
                options = self._project_feedback(options, projection)
                if self._recorder:
                    self._recorder.receipt("feedback.compacted", receipts.compact_sequences[step])
            elif refusal is not None:
                raise UnsettledTurn("context_feedback_overflow", str(refusal)) from refusal
            schema_recovery = receipts.tool_schema_recovery
            if schema_recovery and options.get("tools"):
                options = {**options, "tools": compact_tool_descriptions(options["tools"])}
                if self._recorder:
                    self._recorder.receipt(schema_recovery["kind"], schema_recovery["sequence"])
            prepared_options = options
            attempt_text = request_text
            feedback_guidance_bytes = 0
            guarded_input = None
            worker_guidance = []
            private_guidance = None
            if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.steering:
                guarded_input, attempt_text, worker_guidance = await self._assemble_worker_input(
                    receipts, step, request_text,
                )
            if peer_input and "send_peer_message" in peer_input["tools"]:
                worker_guidance.append(f"The addressable generation for same-batch messages is {peer_input['generation']}.")
            if worker_guidance:
                if options.get("request_guidance"):
                    raise UnsettledTurn("contract_changed", "Guarded steering requires its own request guidance")
                prepared_options = {**options, "request_guidance": " ".join(worker_guidance)}
            steering = None
            bind = None
            if receipts.steering_enabled:
                if not self.supports_attached_steering():
                    raise UnsettledTurn("contract_changed", "The admitted turn requires saved operator guidance")
                if step in receipts.steering_steps:
                    steering = receipts.steering_steps[step]
                else:
                    steering = await asyncio.to_thread(queued_steering, receipts)

                    def bind(db, selection=steering):
                        bind_steering(db, receipts, step, selection)

                delivered = [
                    row for earlier_step in range(step) if earlier_step in receipts.steps
                    for row in receipts.steering_steps.get(earlier_step, ())
                ] if interactive_compaction else []
                prepared_options = with_steering_guidance(prepared_options, [*delivered, *steering])
                if len((prepared_options.get("request_guidance") or "").encode()) > MAX_GUIDANCE_BYTES:
                    raise UnsettledTurn("context_instructions_overflow", "Required workspace and steering guidance exceeds the byte limit")
            owner_retry = receipts.pending_provider_retry
            result_reader = bool(receipts.opened.get("swarm_result_reader")) and any(
                tool.name == READ_SWARM_RESULT for tool in options.get("tools") or ()
            )
            reviews = await self._review_notice_input(receipts, step, review_jobs, prepared_options,
                                                      result_reader=result_reader)
            if reviews and reviews["records"]:
                guidance = review_notice_guidance(reviews["records"], result_reader=result_reader)
                if prior_guidance := prepared_options.get("request_guidance"):
                    guidance = f"{prior_guidance}\n\n{guidance}"
                prepared_options = {**prepared_options, "request_guidance": guidance}
            if worker_turn and (receipts.worker.owner_memory is not None or receipts.worker.memory_absence_notice):
                from wairu.sessions.swarm_memory import (
                    MEMORY_ABSENCE_NOTICE, MEMORY_ABSENCE_NOTICE_VERSION, worker_memory_guidance,
                )

                if not supports_request_guidance(self._llmcore):
                    raise UnsettledTurn("contract_changed", "Swarm persona memory requires llmcore request-local guidance.")
                if receipts.worker.owner_memory is not None:
                    try:
                        private_guidance = await asyncio.to_thread(
                            worker_memory_guidance, receipts.journal, receipts.workspace, receipts.worker.owner_memory,
                        )
                    except ValueError as exc:
                        raise UnsettledTurn("persona_memory_changed", str(exc)) from exc
                guidance = private_guidance
                if not guidance and receipts.worker.memory_absence_notice == MEMORY_ABSENCE_NOTICE_VERSION:
                    guidance = MEMORY_ABSENCE_NOTICE
                if guidance:
                    existing = prepared_options.get("request_guidance") or ""
                    combined = f"{existing}\n\n{guidance}" if existing else guidance
                    if len(combined.encode()) > MAX_GUIDANCE_BYTES:
                        raise UnsettledTurn("context_instructions_overflow", "Swarm memory exceeds the request guidance limit.")
                    prepared_options = {**prepared_options, "request_guidance": combined}
            if worker_turn and pinned_assignment is None and prepared_options.get("required_tool_result_ids"):
                task = receipts.opened["prompt"]
                allowance = receipts.opened.get("feedback_assignment_bytes", 0)
                if allowance and len(task.encode("utf-8")) <= allowance:
                    guidance = worker_assignment_guidance(prepared_options.get("request_guidance"), task)
                    if len(guidance.encode("utf-8")) <= MAX_GUIDANCE_BYTES:
                        prepared_options = {**prepared_options, "request_guidance": guidance}
            participant_inputs = {}
            if selection := receipts.opened.get("participant_guidance"):
                from wairu.sessions.participant_guidance import render_participant_guidance

                if not supports_request_guidance(self._llmcore):
                    raise UnsettledTurn("contract_changed", "Participant advice requires llmcore request-local guidance")
                if "live" in selection:
                    if step in receipts.participant_steps:
                        participant_inputs["participant_input"] = receipts.participant_steps[step]
                        if packets := receipts.participant_source_steps.get(step):
                            participant_inputs["participant_sources"] = packets
                    else:
                        participant_inputs = await asyncio.to_thread(pending_participant_attempt, receipts, step)

                        def bind(db, selected=participant_inputs, earlier=bind):
                            if earlier is not None:
                                earlier(db)
                            bind_participant_input(db, receipts, step, selected)

                    prior = [item for number, rows in receipts.participant_steps.items() if number < step for item in rows]
                    sources = receipts.participant_sources_before(step) | participant_inputs.get("participant_sources", {})
                    selection = {
                        **selection,
                        "replies": [*prior, *participant_inputs["participant_input"]],
                        "sources": sources,
                    }
                if selection["replies"] or selection.get("patch_paths"):
                    participant_text = render_participant_guidance(selection)
                    if prior_guidance := prepared_options.get("request_guidance"):
                        participant_text = f"{prior_guidance}\n\n{participant_text}"
                    if len(participant_text.encode()) > MAX_GUIDANCE_BYTES:
                        raise UnsettledTurn(
                            "context_instructions_overflow", "Participant advice and required guidance exceed the provider input allowance",
                        )
                    prepared_options = {**prepared_options, "request_guidance": participant_text}
            if (worker_turn and step and (threshold := receipts.opened.get("feedback_guidance_after_bytes"))
                    and prepared_options.get("required_tool_result_ids") and len(request_text.encode()) > threshold):
                # Only this host-generated suffix is transient. The ordinary
                # continuation and any delivered inbox text stay in the saved query.
                prefix = self._continuation + "\n\n"
                if request_text.startswith(prefix) and attempt_text.startswith(request_text):
                    suffix = request_text[len(prefix):]
                    prior_guidance = prepared_options.get("request_guidance")
                    guidance = f"{prior_guidance}\n\n{suffix}" if prior_guidance else suffix
                    if len(guidance.encode()) <= MAX_GUIDANCE_BYTES:
                        if not supports_request_guidance(self._llmcore):
                            raise UnsettledTurn(
                                "contract_changed", "The recorded worker requires native request guidance",
                            )
                        attempt_text = self._continuation + attempt_text[len(request_text):]
                        prepared_options = {**prepared_options, "request_guidance": guidance}
                        feedback_guidance_bytes = len(suffix.encode())
            if pinned_assignment is not None:
                prior = prepared_options.get("request_guidance")
                guidance = f"{prior}\n\n{pinned_assignment}" if prior else pinned_assignment
                if len(guidance.encode()) <= MAX_GUIDANCE_BYTES and supports_request_guidance(self._llmcore):
                    prepared_options = {**prepared_options, "request_guidance": guidance}
                else:
                    attempt_text = f"{pinned_assignment}\n\n{attempt_text}"
            worker_options = prepared_options if worker_turn and reactive else None
            if headless_rolling:
                prepared_options = await rolling_compaction_options(
                    self._llmcore, receipts, step, attempt_text, prepared_options, headless_rolling,
                    reserved_output_tokens=self._spend_guard.output_limit if self._spend_guard else 0, text_reader=text_reader,
                    **adaptive_feedback,
                )
            if worker_compaction:
                prepared_options = await rolling_compaction_options(
                    self._llmcore, receipts, step, attempt_text, prepared_options, worker_compaction, worker=True,
                    assignment_pinned=pinned_assignment is not None, text_reader=text_reader,
                    **adaptive_feedback,
                )
            if interactive_compaction:
                prepared_options = await rolling_compaction_options(
                    self._llmcore, receipts, step, attempt_text, prepared_options, interactive_compaction, interactive=True,
                    reserved_output_tokens=self._spend_guard.output_limit if self._spend_guard else 0, text_reader=text_reader,
                    **adaptive_feedback,
                )
            if self._recorder and not offloaded and (measured_offload := receipts.offloaded_feedback.get(step)):
                self._recorder.receipt("feedback.offloaded", measured_offload["sequence"])
                offloaded = measured_offload
            if reactive:
                input_options = (prepared_options if receipts.steering_enabled or reviews is not None or selection
                                 or headless_rolling or interactive_compaction or worker_turn else options)
                request = request_fingerprint(
                    attempt_text if pinned_assignment is not None else request_text, runtime_digest, input_options,
                )
                if worker_turn and (handoff := input_options.get("history_handoff")):
                    request = contract_digest({"request": request, "source_digest": handoff.source_digest,
                                               "text": handoff.text})
                compact_feedback = None
                worker_feedback = receipts.worker_local_feedback_retry
                if (receipts.feedback_context_retry or worker_feedback) and input_options.get("required_tool_result_ids"):
                    compact_feedback = partial(
                        self._compact_recorded_feedback, receipts, step, input_options,
                        output_reader=output_reader, file_reader=file_reader, mcp_reader=mcp_reader, text_reader=text_reader,
                        require_shell_reader=worker_feedback,
                    )
                prepared_options = await recovery_options(
                    self._llmcore, receipts, step, request, input_options, compact_feedback=compact_feedback,
                    worker_options=worker_options, request_text=attempt_text,
                    assignment_pinned=pinned_assignment is not None,
                )
            pool_walk = False
            if pool_input_limit:
                policy = prepared_options.get("context_recovery")
                if policy is None:
                    policy = ContextRecovery(**native_input_limit_options(pool_input_limit))
                    prepared_options = {**prepared_options, "context_recovery": policy}
                pool_walk = not (policy.retry_after or policy.target or policy.image_limits)
            retry = receipts.context_retry
            if retry and retry["step"] == step and (feedback := retry.get("feedback")):
                prepared_options = self._project_feedback(prepared_options, feedback)
            original_handoff = prepared_options.get("history_handoff")
            original_active_handoff = prepared_options.get("active_history_handoff")
            source_retirement = summary_retirement = summary_snapshot = None
            source_session = whole_files = searches = None
            source_revisions = staged_revisions
            retirement_key = None
            feedback_reuse = None
            if original_handoff and receipts.opened.get("summary_source_history") is True and receipts.active_handoff:
                from wairu.sessions.summary_source_retirement import refresh_attached_summary

                source_session = await self._saved_source_session()
                previous_summary = receipts.provider_attempt
                projected, summary_retirement, summary_snapshot = await asyncio.to_thread(
                    refresh_attached_summary, receipts, source_session, original_handoff,
                    allowed=live_source_allowed,
                    previous=previous_summary if previous_summary and previous_summary["step"] == step else None,
                )
                if summary_retirement:
                    prepared_options = {**prepared_options, "history_handoff": projected}
            if (worker_turn and step and worker_turn.worker.checkout
                    and (receipts.opened.get("compaction") or {}).get("worktree_retire_stale_sources")):
                retirement_key = "history_handoff"
            elif step and (receipts.coding_rolling_policy or {}).get("retire_stale_sources"):
                if interactive_compaction:
                    retirement_key = "active_history_handoff"
                elif receipts.opened.get("headless_compaction") and (receipts.rolling_cut or receipts.context_retry_handoff):
                    retirement_key = "history_handoff"
            if (step and (retirement_key or receipts.opened.get("retire_recent_sources") is True)
                    and (receipts.opened.get("whole_file_source_history") or receipts.opened.get("search_source_history"))):
                from wairu.sessions.swarm_source_retirement import (
                    coding_source_revisions,
                    whole_file_retirements,
                )

                earlier = [row["result"] for row in receipts.results.values() if row["step"] < step]
                scan_plain = receipts.opened.get("whole_file_source_history") is True and any(
                    result.get("local_text_observation") for result in earlier
                )
                scan_search = receipts.opened.get("search_source_history") is True and any(
                    result.get("workspace_search") is True for result in earlier
                )
                if scan_plain or scan_search:
                    if source_revisions is None:
                        source_revisions = await asyncio.to_thread(coding_source_revisions, receipts, step)
                    if source_revisions:
                        if source_session is None:
                            source_session = await self._saved_source_session()
                        if scan_plain:
                            whole_files = await asyncio.to_thread(
                                whole_file_retirements, receipts, source_session.messages, source_revisions,
                            )
                        if scan_search:
                            from wairu.sessions.search_source_retirement import search_retirements

                            searches = await asyncio.to_thread(
                                search_retirements, receipts, source_session.messages, source_revisions,
                            )
            if retirement_key and (handoff := prepared_options.get(retirement_key)):
                from wairu.sessions.swarm_source_retirement import retire_recorded_handoff_sources

                projected, source_retirement = await asyncio.to_thread(
                    retire_recorded_handoff_sources, handoff, receipts, step,
                    current=source_revisions, whole_files=whole_files, searches=searches,
                )
                if source_retirement:
                    prepared_options = {**prepared_options, retirement_key: projected}
            if (worker_turn and step and worker_turn.worker.checkout and original_handoff
                    and not receipts.offloaded_feedback.get(step, {}).get("serving")
                    and (receipts.opened.get("compaction") or {}).get("reuse_required_source_feedback")
                    and prepared_options.get("required_tool_result_ids")
                    and any(call["name"] in {"read_file_lines", "read_file_ranges"}
                            for call in receipts.steps.get(step - 1, {}).get("calls", ()))):
                from wairu.sessions.swarm_feedback_reuse import reuse_required_file_feedback

                projected, feedback_reuse = await asyncio.to_thread(
                    reuse_required_file_feedback, prepared_options["history_handoff"], receipts, step, prepared_options,
                )
                if feedback_reuse:
                    prepared_options = {**prepared_options, "history_handoff": projected}
            retry_sequence = retry["sequence"] if retry else None
            attempt = receipts.attempt_key(step)
            interactive_cut = receipts.interactive_cut(step, apply_retry=True) if interactive_compaction else None
            pressure_sequence = (receipts.pressure_sequence(step) if interactive_compaction or worker_turn else
                                 (receipts.rolling_cut or receipts.context_pressure or {}).get("sequence"))
            evidence_pins = {
                key: sequence for key, sequence in (
                    ("pressure_sequence", pressure_sequence),
                    ("rolling_cut_sequence", interactive_cut["sequence"] if interactive_cut else None),
                    ("context_retry_sequence", retry_sequence),
                    ("context_handoff_sequence", receipts.retained_context_handoff_sequence),
                ) if sequence is not None
            }
            # Serving tokenizers already measured this exact catalog during planning.
            tools = prepared_options.get("tools") or ()
            withhold_saved_text = (
                text_reader is not None and receipts.opened.get("saved_text_requires_selector") is True
                and not (receipts.coding_rolling_policy or {}).get("native_tokenizer")
                and any(tool.name == SAVED_TEXT_READ_TOOL for tool in tools)
                and not has_saved_text_selector(receipts, step, evidence_pins)
            )
            if withhold_saved_text:
                prepared_options = {**prepared_options, "tools": [tool for tool in tools
                                    if tool.name != SAVED_TEXT_READ_TOOL] or None}
            initial = await self._initial_provider_input(receipts) if step == 0 else None
            retired = (receipts.provider_attempt or {}).get("completion") if owner_retry else None
            previous = receipts.provider_attempt or {}
            recovery_transport = (
                previous.get("completion")
                if retry and retry["step"] == step == previous.get("step") and not retry.get("target")
                else None
            )
            completion = await self._bind_saved_completion(
                receipts, step, initial, prepared_options, runtime_digest, original=retired or recovery_transport,
                prefer_text_stream=output_redraft,
            )
            if completion is None:
                self._tool_proposal_validator = None
            if (receipts.budget_id or worker_turn) and completion is None:
                raise UnsettledTurn("contract_changed", "Recorded workers and budgeted coding require a saved input pin")
            if (receipts.headless_context or receipts.coding_rolling_policy) and completion is None:
                raise UnsettledTurn("contract_changed", "Recorded context compaction or recovery requires a saved input pin")
            if retired and (
                not completion or any(completion[field] != retired[field] for field in ("session", "store"))
            ):
                raise UnsettledTurn("history_changed", "The pinned session input for the authorized resend changed")
            if retired and any(completion.get(mode) != retired.get(mode) for mode in ("stream", "tool_stream", "spend")):
                raise UnsettledTurn("provider_retry_changed", "This route cannot reuse the original request transport")
            if initial is not None or completion is not None:
                from llmcore.sessions import SessionInputPin

                source = initial if initial is not None else completion
                prepared_options = {**prepared_options, "session_input_pin": SessionInputPin(**source["session"])}
            if initial is not None:
                self._system_message_sent = not initial["send_system"]
            recent_source_retirement = None
            if step and receipts.opened.get("retire_recent_sources") is True:
                from wairu.sessions.swarm_source_retirement import (
                    coding_source_revisions,
                    recent_source_projections,
                )

                if source_revisions is None:
                    source_revisions = await asyncio.to_thread(coding_source_revisions, receipts, step)
                if source_revisions:
                    if not self._supports_chat_field("tool_result_projections") or completion is None:
                        raise UnsettledTurn("contract_changed", "Recent source retirement requires pinned llmcore tool results")
                    if source_session is None:
                        source_session = await self._saved_source_session()
                    projections, recent_source_retirement = await asyncio.to_thread(
                        recent_source_projections, receipts, source_session.messages, prepared_options, source_revisions,
                        whole_files=whole_files, searches=searches,
                    )
                    if projections:
                        prepared_options = {**prepared_options, "tool_result_projections": projections}
            live_retirement = live_edge_retirement = live_handoff_retirement = None
            staged_worktree_revisions = {}
            prior_live_retirement = None
            prior_handoff_retirement = {}
            bounded_prior_observations = {}
            retry_cut = receipts.context_retry_active_handoff or {}
            preserve_retry_handoff_size = bool(
                (retirement_key == "active_history_handoff" and interactive_cut
                 and interactive_cut["sequence"] == retry_cut.get("sequence"))
                or (retirement_key == "history_handoff" and receipts.context_retry_handoff)
            )
            from wairu.sessions.live_native_sources import (
                WORKTREE_RETRY_SOURCES,
                LiveNativeSources,
                changed_worktree_retry_source,
                live_grep_enabled,
                live_native_source_limits,
                pins_worktree_retry_sources,
                require_current_worktree_sample,
            )
            from wairu.sessions.prior_live_sources import (
                admitted_prior_live_turn_limit,
                prior_worktree_source_samples,
            )
            from wairu.sessions.repair_focus import focused_correction_source
            from wairu.sessions.swarm_compaction import WORKTREE_LIVE_STAGED

            prior_live = admitted_prior_live_turn_limit(receipts.opened)
            check_staged_sources = not worker_turn or (receipts.opened.get("compaction") or {}).get(WORKTREE_LIVE_STAGED)
            worktree_retry_sources = None
            if worker_turn and pins_worktree_retry_sources(worker_turn):
                worktree_retry_sources = previous[WORKTREE_RETRY_SOURCES] if owner_retry else {}
                if owner_retry and (inherited := prior_worktree_source_samples(worktree_retry_sources)):
                    # Earlier-turn projections are rebuilt from current reads. Identify changed
                    # inherited files before their projection can invalidate the exact input pin.
                    await asyncio.to_thread(require_current_worktree_sample, changed_worktree_retry_source,
                                            worker_turn, inherited, live_source_allowed)
            if (step or prior_live) and live_source_allowed and live_native_source_limits(receipts.opened):
                # Reconstruct the exact verified summary the owner authorized. A changed
                # file still supersedes the verifier at close. Tool-bearing decisions
                # keep the foreground live checks and can refuse a changed resend.
                replay_summary = (owner_retry and not worker_turn and not prepared_options.get("tools")
                                  and receipts.summary_verifier(step) is not None)
                replay_revisions = (previous.get("live_source_retirement", {})
                                    if owner_retry and (worker_turn or replay_summary) else None)
                live = LiveNativeSources(
                    receipts, live_source_allowed, replay_revisions=replay_revisions,
                    correction_source=focused_correction_source(receipts, step),
                    sample_sources=worktree_retry_sources is not None and not owner_retry,
                )
                if check_staged_sources:
                    staged = await asyncio.to_thread(live.staged, step, prepared_options, self._session_id)
                    if staged:
                        if not self._supports_chat_field("required_staged_tool_result_projections"):
                            raise UnsettledTurn("contract_changed", "Live staged source checks require llmcore support")
                        prepared_options = {**prepared_options, "required_staged_tool_result_projections": staged}
                        if worker_turn:
                            staged_worktree_revisions = dict(live.retired)
                history_tools = {"read_file", "read_file_lines", "read_file_ranges"}
                if live_grep_enabled(receipts.opened):
                    history_tools.add("grep")
                if receipts.opened.get("live_search_source_history") is True:
                    history_tools.add("search_code")
                if any(row["step"] < step - 1 and row["result"]["tool_name"] in history_tools
                       for row in receipts.results.values()):
                    if source_session is None:
                        source_session = await self._saved_source_session()
                    if ((worker_turn or receipts.opened.get("live_rolling_source_history") is True) and retirement_key
                            and (handoff := prepared_options.get(retirement_key))):
                        base = original_active_handoff if retirement_key == "active_history_handoff" else original_handoff
                        handoff, live_handoff_retirement = await asyncio.to_thread(
                            live.handoff, source_session.messages, handoff, base,
                            preserve_retry_size=preserve_retry_handoff_size,
                        )
                        if live_handoff_retirement:
                            prepared_options = {**prepared_options, retirement_key: handoff}
                    projections = await asyncio.to_thread(live.history, source_session.messages, prepared_options)
                    if projections:
                        prepared_options = {**prepared_options, "tool_result_projections": projections}
                live_retirement = live.retired
                live_edge_retirement = live.retired_edges
                if prior_live:
                    from wairu.sessions.prior_live_sources import (
                        prior_handoff_projection,
                        prior_source_turns,
                        refresh_prior_native_sources,
                    )
                    from wairu.sessions.swarm_copied_sources import copied_exchanges

                    if origins := await asyncio.to_thread(prior_source_turns, receipts):
                        if source_session is None:
                            source_session = await self._saved_source_session()
                        copied = await copied_exchanges(self._llmcore, source_session, origins)
                        refreshed, prior_live_retirement, bounded_prior_observations = await asyncio.to_thread(
                            refresh_prior_native_sources, receipts, source_session, prepared_options, live, origins, copied,
                            bounded_handoff=retirement_key if preserve_retry_handoff_size else None,
                        )
                        if prior_live_retirement:
                            for key, base in (("history_handoff", original_handoff),
                                              ("active_history_handoff", original_active_handoff)):
                                if base and refreshed[key] != prepared_options[key]:
                                    prior_handoff_retirement[key] = prior_handoff_projection(base, refreshed[key])
                            prepared_options = refreshed
                if live.sampled is not None:
                    worktree_retry_sources = live.sampled
                if (live_retirement or live_edge_retirement or prior_live_retirement) and (
                    completion is None or not self._supports_chat_field("tool_result_projections")
                    or (not worker_turn and not self._supports_chat_field("required_staged_tool_result_projections"))
                ):
                    raise UnsettledTurn("contract_changed", "Live source retirement requires pinned llmcore tool results")
            if step and text_reader and supports_request_guidance(self._llmcore):
                prepared_options = await guide_saved_text_request(receipts, step, prepared_options, text_reader)
            if step and receipts.opened.get("numbered_read_guidance") and supports_request_guidance(self._llmcore):
                from wairu.sessions.numbered_read_guidance import guide_numbered_read_request

                prepared_options = guide_numbered_read_request(receipts, step, prepared_options)
            earlier_guidance = prepared_options.get("request_guidance") or ""
            if (step and receipts.opened.get("findings_synthesis_excerpt_bytes")
                    and supports_request_guidance(self._llmcore)):
                from wairu.sessions.turn_findings import guide_findings_synthesis

                prepared_options = await asyncio.to_thread(guide_findings_synthesis, receipts, step, prepared_options)
            if (worker_turn and step and worker_turn.worker.finding_policy
                    and worker_turn.worker.finding_policy.get("synthesis_excerpt_bytes")
                    and self._observe_result_ids and supports_request_guidance(self._llmcore)):
                from wairu.sessions.swarm_findings import guide_swarm_findings_synthesis

                prepared_options = await asyncio.to_thread(
                    guide_swarm_findings_synthesis, worker_turn.worker, prepared_options, self._observe_result_ids,
                )
            findings_guidance = prepared_options.get("request_guidance") or ""
            findings_guidance_bytes = (len(findings_guidance.encode()) - len(earlier_guidance.encode())
                                       if findings_guidance != earlier_guidance else 0)
            fingerprint_options = (
                {**prepared_options, "disabled_tool_catalog_sha256": disabled_tool_catalog_sha256}
                if verifier_cache else prepared_options
            )
            replay_basis = self._provider_replay_basis(
                receipts, step, attempt_text, runtime_digest, fingerprint_options, initial,
                has_live_advice=bool(participant_inputs.get("participant_input")),
            )
            if replay_basis is not None and feedback_reuse:
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "feedback_reuse": feedback_reuse})
            if replay_basis is not None and source_retirement:
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "source_retirement": source_retirement})
            if replay_basis is not None and live_handoff_retirement:
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "live_handoff": live_handoff_retirement})
                if preserve_retry_handoff_size:
                    replay_basis["input"] = contract_digest({
                        "input": replay_basis["input"], "live_revisions": live_retirement, "live_edges": live_edge_retirement,
                    })
            if replay_basis is not None and prior_handoff_retirement:
                replay_basis["input"] = contract_digest(
                    {"input": replay_basis["input"], "prior_handoffs": prior_handoff_retirement,
                     **({"prior_live_observations": bounded_prior_observations} if bounded_prior_observations else {})},
                )
            if replay_basis is not None and summary_retirement:
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "summary_retirement": summary_retirement})
            if replay_basis is not None and summary_snapshot:
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "summary_snapshot": summary_snapshot})
            if (live_retirement or live_edge_retirement or prior_live_retirement or recent_source_retirement
                    or staged_source_retirement or summary_retirement
                    or summary_snapshot) and replay_basis is None:
                raise UnsettledTurn("contract_changed", "Source retirement requires a replayable request")
            if pool_input_limit:
                if replay_basis is None:
                    raise UnsettledTurn("contract_changed", "Pool input fallback requires replayable native input")
                replay_basis["input"] = contract_digest({"input": replay_basis["input"], "pool_input_limit": pool_input_limit})
            replay_pin = contract_digest(replay_basis) if replay_basis is not None else None
            parts = replay_parts(replay_basis) if replay_basis is not None else None
            if owner_retry and (step != owner_retry["step"] or replay_pin != owner_retry["replay_pin"]):
                changes = differing_replay_parts(previous.get("replay_parts"), parts)
                detail = "The authorized model input or provider configuration changed"
                if changes:
                    detail = "The authorized resend differs in " + replay_change_labels(changes)
                raise UnsettledTurn("provider_retry_changed", detail, replay_changes=changes)
            check_worktree_sources = None
            if worktree_retry_sources:
                check_worktree_sources = partial(
                    require_current_worktree_sample, changed_worktree_retry_source, worker_turn,
                    worktree_retry_sources, live_source_allowed,
                )
                if owner_retry:
                    await asyncio.to_thread(check_worktree_sources)
            if verify_staged_worktree_feedback is not None:
                await verify_staged_worktree_feedback(staged_worktree_revisions)
            buffered_route = None
            if (receipts.opened.get("coding_retry_unsent_once") and completion and replay_pin and not completion.get("stream")
                    and (owner_retry is None or previous.get("buffered_retry_route"))):
                buffered_route = self._buffered_retry_destination(prepared_options)
                if owner_retry and (buffered_route.record() if buffered_route else None) != previous["buffered_retry_route"]:
                    raise UnsettledTurn("provider_retry_changed", "The saved buffered destination has changed")
            from wairu.sessions.stored_response import record_stored_response, stored_response_route

            stored_route = stored_response_route(
                self._llmcore, receipts, completion if replay_pin else None, prepared_options,
                provider=self._provider, model=self._model,
            )
            if owner_retry and (stored_route.record() if stored_route else None) != previous.get("stored_response_route"):
                raise UnsettledTurn("provider_retry_changed", "The saved OpenAI response destination has changed")
            read_timeout = (owner_retry or {}).get("http_read_timeout")
            timeout_route = None
            if read_timeout is not None:
                from wairu.sessions.recorded_provider import read_timeout_resend_route

                timeout_route = await asyncio.to_thread(
                    read_timeout_resend_route, receipts,
                    prepared_options.get("provider") or self._provider,
                    prepared_options.get("model") or self._model,
                )
                if not timeout_route or not supports_retry_read_timeout(self._llmcore, timeout_route["provider"]):
                    raise UnsettledTurn("provider_retry_refused", "The saved route cannot override its HTTP read timeout")
            capacity = self._recorded_capacity if completion and replay_pin else None
            worker_capacity = (
                self._request_schedule if worker_turn and replay_pin and (not receipts.budget_id or check_worktree_sources)
                else None
            )
            throttle = None
            if (
                receipts.category == "coding" and completion and replay_pin and not stored_route
                and self._retry_policy.max_attempts > 1 and owner_retry is None
                and not receipts.throttle_retry_used(step) and self._supports_chat_field("attempt_context")
            ):
                if receipts.managed_budget_route and completion.get("spend") and completion.get("stream"):
                    throttle = ThrottleProbe(completion["key"])
                elif not receipts.budget_id:
                    recovery = prepared_options.get("context_recovery")
                    reactive_opt_in = (
                        reactive and recovery is not None
                        and getattr(recovery, "retry_after", None) is None
                        and getattr(recovery, "target", None) is None
                    )
                    if recovery is None or reactive_opt_in:
                        # An ordinary attempt with no context policy keeps the
                        # direct one-shot cooldown proof on non-budgeted
                        # routes. Reactive compaction merely opts the request
                        # into context rejection handling; the direct
                        # one-shot cooldown proof still applies while the
                        # reactive replacement carries no prior rejection or
                        # target. An ordinary pinned handoff or rolling cut
                        # keeps it.
                        if (
                                self._can_seal_direct_stream(prepared_options)
                                or can_observe_direct_throttle(
                                    self._llmcore, prepared_options.get("provider") or self._provider,
                                    prepared_options.get("route_options") or {},
                                )):
                            throttle = ThrottleProbe()
            ancestry = None
            active_ancestry = None
            local_ancestry = None
            if self._recorder and self._recorder.captures_ancestry and original_handoff:
                local_cut = None
                if worker_turn or receipts.headless_context or receipts.opened.get("headless_compaction"):
                    local_cut = receipts.context_retry_handoff or receipts.rolling_cut
                if local_cut:
                    local_ancestry = await asyncio.to_thread(
                        self._recorder.capture_local_ancestry, receipts, local_cut, original_handoff,
                    )
                else:
                    ancestry = await asyncio.to_thread(self._recorder.capture_ancestry, receipts)
                retired_history = prior_handoff_retirement.get("history_handoff") or summary_retirement or (
                    (live_handoff_retirement or source_retirement) if retirement_key == "history_handoff" else None
                )
                if feedback_reuse or retired_history:
                    binding = self._recorder.bind_handoff_projection(
                        local_ancestry or ancestry, prepared_options["history_handoff"],
                        {"base_sha256": (retired_history or feedback_reuse)["base_sha256"],
                         "projection_sha256": (feedback_reuse or retired_history)["projection_sha256"]},
                    )
                    if local_cut:
                        local_ancestry = binding
                    else:
                        ancestry = binding
            if interactive_cut and self._recorder and self._recorder.captures_ancestry and original_active_handoff:
                active_ancestry = await asyncio.to_thread(
                    self._recorder.capture_local_ancestry, receipts, interactive_cut, original_active_handoff, active=True,
                )
                retired_active = prior_handoff_retirement.get("active_history_handoff")
                if retired_active is None and retirement_key == "active_history_handoff":
                    retired_active = live_handoff_retirement or source_retirement
                if retired_active:
                    active_ancestry = self._recorder.bind_handoff_projection(
                        active_ancestry, prepared_options["active_history_handoff"], retired_active,
                    )
            traced_inputs = None
            foreground_feedback = None
            require_findings = "required_findings" in receipts.opened
            trace_foreground = self._recorder and self._recorder.captures_foreground_inputs
            if worker_turn and self._recorder and self._recorder.captures_worker_inputs:
                from wairu.sessions.trace_worker_inputs import worker_input_probe

                memory = receipts.worker.owner_memory
                traced_inputs = worker_input_probe(
                    receipts, step, system_prompt, attempt_text, prepared_options,
                    private_memory_count=len(memory["pins"]) if memory is not None else None,
                    private_guidance=private_guidance,
                )
            elif require_findings or trace_foreground:
                from wairu.sessions.trace_feedback import foreground_feedback_probe

                foreground_feedback = foreground_feedback_probe(receipts, step, prepared_options)
            traced_system = None
            if self._recorder and self._recorder.captures_foreground_inputs and receipts.headless_prompt is not None:
                from wairu.sessions.headless_prompt import headless_prompt_text

                traced_system = (receipts.headless_prompt_sequence, headless_prompt_text(receipts.headless_prompt))
            inventory_receipt = None
            if tool_inventory is not None:
                from wairu.sessions.tool_inventory_receipts import capture_tool_inventory

                sources = None
                if self._tool_inventory_sources is not None:
                    try:
                        sources = await asyncio.to_thread(self._tool_inventory_sources, tool_inventory)
                    except Exception as exc:
                        logger.debug("Local tool readiness unavailable (%s)", type(exc).__name__)
                inventory_receipt = capture_tool_inventory(
                    runtime_digest, prepared_options.get("provider") or self._provider,
                    prepared_options.get("model") or self._model, prepared_options.get("tools"), tool_inventory, sources,
                )
            if receipts.exit_after_reply:
                raise UnsettledTurn("quit_before_next_reply", "Resume this recorded turn to request another model reply.")
            guarded_tool_cutoff = bool(
                self._spend_guard is not None and self._member_route is not None and receipts.guarded_tool_cutoff_scope
                and completion and completion.get("tool_stream") and prepared_options.get("tools")
                and _accepts_kwarg(self._llmcore.chat, "accept_truncated_tool_stream")
                and self._member_route.supports_guarded_tool_cutoff(self._llmcore)
            )
            try:
                await receipts.add(
                    "attempt.started", attempt, step=step,
                    **({"findings_guidance_bytes": findings_guidance_bytes} if findings_guidance_bytes else {}),
                    **({"check_summary_inputs": check_summary_inputs} if check_summary_inputs is not None else {}),
                    **({"findings_repair_sequence": receipts.findings_repairs[step]["sequence"]}
                       if step in receipts.findings_repairs else {}),
                    **({"tool_schema_sequence": schema_recovery["sequence"]} if schema_recovery else {}),
                    **({"read_edit_refresh_sequence": refresh_sequence}
                       if (refresh_sequence := receipts.read_edit_refresh_sequence(step)) is not None else {}),
                    **({"instruction_sequence": receipts.instruction_sequence} if receipts.tracks_file_instructions else {}),
                    **({"headless_prompt_sequence": receipts.headless_prompt_sequence}
                       if receipts.headless_prompt_sequence is not None else {}),
                    **evidence_pins,
                    **({"saved_text_tool_withheld": True} if withhold_saved_text else {}),
                    **({"handoff_feedback_reuse": feedback_reuse} if feedback_reuse else {}),
                    **({"handoff_source_retirement": source_retirement} if source_retirement else {}),
                    **({"summary_source_retirement": summary_retirement} if summary_retirement else {}),
                    **({"summary_source_snapshot": summary_snapshot} if summary_snapshot else {}),
                    **({"recent_source_retirement": recent_source_retirement} if recent_source_retirement else {}),
                    **({"staged_source_retirement": staged_source_retirement} if staged_source_retirement else {}),
                    **({"live_source_retirement": live_retirement} if live_retirement else {}),
                    **({WORKTREE_RETRY_SOURCES: worktree_retry_sources} if worktree_retry_sources is not None else {}),
                    **({"prior_live_source_retirement": prior_live_retirement} if prior_live_retirement else {}),
                    **({"live_search_edge_retirement": live_edge_retirement} if live_edge_retirement else {}),
                    **({"live_handoff_source_retirement": live_handoff_retirement} if live_handoff_retirement else {}),
                    **({"replay_pin": replay_pin, "replay_parts": parts} if replay_pin else {}),
                    **({"initial_input": initial} if initial is not None else {}),
                    **({"completion": completion} if completion is not None else {}),
                    **({"accept_truncated_tool_stream": True} if guarded_tool_cutoff else {}),
                    **({"buffered_retry_route": buffered_route.record()} if buffered_route else {}),
                    **({"stored_response_route": stored_route.record()} if stored_route else {}),
                    **({"capacity_queue": True} if capacity is not None or worker_capacity is not None else {}),
                    **({"tool_inventory": inventory_receipt} if inventory_receipt is not None else {}),
                    **({"mcp_catalog_sha256": mcp_catalog_sha256} if mcp_catalog_sha256 is not None else {}),
                    **({"mcp_catalog_names": mcp_catalog_names} if mcp_catalog_names is not None else {}),
                    **({"mcp_catalog_blocked_names": mcp_catalog_blocked_names}
                       if mcp_catalog_blocked_names is not None else {}),
                    **({"disabled_tool_catalog_sha256": disabled_tool_catalog_sha256} if verifier_cache else {}),
                    **({"observe_results": list(self._observe_result_ids)} if isinstance(receipts, RecordedWorkerTurn) else {}),
                    **({"guarded_input": guarded_input} if guarded_input is not None else {}),
                    **({"feedback_guidance_bytes": feedback_guidance_bytes} if feedback_guidance_bytes else {}),
                    **({"peer_input": peer_input} if peer_input is not None else {}),
                    **({"owner_retry_sequence": owner_retry["sequence"]} if owner_retry else {}),
                    **({"http_read_timeout": read_timeout} if read_timeout is not None else {}),
                    **({"steering": steering} if steering is not None else {}),
                    **participant_inputs,
                    **({"review_notices": reviews} if reviews is not None else {}),
                    **receipts.question_markers,
                    **({"before_insert": bind} if bind is not None else {}),
                )
            except (SteeringAdvanced, ParticipantInputAdvanced, QueuedInstructionWithdrawn):
                continue
            try:
                with (
                    self._recorder.bind_context_sequences(
                        receipts.instruction_sequence, pressure_sequence, retry_sequence,
                        ancestry=ancestry, active_ancestry=active_ancestry, local_ancestry=local_ancestry,
                        model_start=(step, receipts.tail),
                        **({"worker_input": traced_inputs} if traced_inputs is not None else {}),
                        **({"foreground_feedback": foreground_feedback} if trace_foreground and foreground_feedback else {}),
                        **({"headless_prompt": traced_system} if traced_system is not None else {}),
                    ) if self._recorder else nullcontext()
                ):
                    transport = None
                    if completion:
                        transport = "tools" if completion.get("tool_stream") else (
                            "text" if completion.get("stream") else "buffered"
                        )
                    streaming = transport in ("tools", "text")
                    # Native tool transport also delivers feedback on tool-free requests.
                    unguarded_tool_cutoff = (
                        transport == "tools" and prepared_options.get("tools") and self._spend_guard is None
                        and receipts.opened.get("max_output_tokens")
                        and receipts.opened.get("output_limit_redraft") in OUTPUT_LIMIT_REDRAFT_POLICIES
                        and _accepts_kwarg(self._llmcore.chat, "accept_truncated_tool_stream")
                    )
                    if guarded_tool_cutoff or unguarded_tool_cutoff:
                        prepared_options = {**prepared_options, "route_options": {
                            **prepared_options.get("route_options", {}), "accept_truncated_tool_stream": True,
                        }}
                    # [wairu.protocol] tools_disabled_stream_rejection: opt the
                    # ordinary recorded direct unguarded headless finalization
                    # with no available tools into llmcore's verified rejection
                    # receipt for a fully drained tool_calls finish.  A
                    # tool-free request on the configured native tool
                    # protocol rides the native tools transport, so the
                    # admitted empty catalog is recognized on both text and
                    # native tools transports.  Guarded,
                    # worker, interactive, recovery, and replayed resends keep
                    # the legacy boundaries; old llmcore without the keyword is
                    # never told about it.
                    if (
                        transport in ("text", "tools") and completion
                        and (not worker_turn or direct_unguarded_worker)
                        and not receipts.interactive
                        and not prepared_options.get("tools")
                        and self._spend_guard is None
                        and (self._member_route is None or direct_unguarded_worker)
                        and owner_retry is None and not retired
                        and prepared_options.get("context_recovery") is None
                        and _accepts_kwarg(self._llmcore.chat, "accept_tools_disabled_stream_rejection")
                    ):
                        prepared_options = {**prepared_options, "route_options": {
                            **prepared_options.get("route_options", {}),
                            "accept_tools_disabled_stream_rejection": True,
                        }}
                    live = (
                        publish_live_response(receipts.journal.path, receipts.id, receipts.tail)
                        if streaming and (receipts.category == "coding" or isinstance(receipts, RecordedWorkerTurn))
                        and not receipts.response_schema
                        and live_response_supported() else nullcontext()
                    )
                    tracked_capacity = nullcontext()
                    if capacity is not None:
                        tracked_capacity = self.recorded_capacity(replace(capacity, generation=receipts.tail, track_dispatch=True))
                    elif worker_capacity is not None:
                        tracked_capacity = self.recorded_capacity(worker_turn.schedule_provider_request(
                            worker_capacity, check_sources=check_worktree_sources,
                        ))
                    elif worker_turn and worker_turn.repair_input is not None and self._request_schedule is not None:
                        tracked_capacity = self.recorded_capacity(worker_turn.schedule_provider_request(self._request_schedule))
                    accounting = self._accounting_scope(
                        completion, step, receipts.tail, source="dispatch",
                        defer=self._supports_deferred_accounting() and receipts.managed_budget_route is not None,
                    )
                    cutoff = worker_turn.cutoff if worker_turn else None
                    with tracked_capacity, throttle.tracking() if throttle else nullcontext(), accounting:
                        async with live, record_provider_outcomes(
                            receipts, step, receipts.tail, on_stream_drain=cutoff.received if cutoff is not None else None,
                            feedback_probe=foreground_feedback if require_findings else None,
                            certify_buffered_no_send=receipts.buffered_unsent_retry_scope(),
                        ):
                            dispatch_options = prepared_options
                            if verifier_cache:
                                # The provider receives the exact preceding declarations
                                # for caching. The dispatcher still has no callable tools.
                                dispatch_options = {**prepared_options, "route_options": {
                                    **(prepared_options.get("route_options") or {}),
                                    "tools": verifier_cache[0], "tool_choice": "none",
                                }}
                            if timeout_route is not None:
                                dispatch_options = {**dispatch_options, **timeout_route, "route_options": {
                                    **(dispatch_options.get("route_options") or {}), "http_read_timeout": read_timeout,
                                }}
                            if buffered_route:
                                dispatch_options = {**dispatch_options, "route_options": {
                                    **(dispatch_options.get("route_options") or {}), "target": buffered_route.target,
                                    "expected_destinations": buffered_route.destination_bindings(),
                                }}
                            if stored_route:
                                dispatch_options = {**dispatch_options, "route_options": {
                                    **(dispatch_options.get("route_options") or {}), "target": stored_route.target,
                                    "expected_destinations": stored_route.destination_bindings(),
                                    "record_openai_response": partial(record_stored_response, receipts, receipts.provider_attempt),
                                }}
                            if pool_walk:
                                from wairu.sessions.pool_input import pool_input_recovery

                                dispatch_options = {**dispatch_options, "route_options": {
                                    **(dispatch_options.get("route_options") or {}),
                                    "guarded_pool_input_recovery": pool_input_recovery(
                                        receipts, receipts.provider_attempt, receipts.lite_pool_input_refusals,
                                        pool_input_limit, client=self._llmcore,
                                    ),
                                }}
                            if receipts.pool_cooldown_recovery and completion:
                                from wairu.sessions.coding_pool import pool_cooldown_recovery

                                cooldown = pool_cooldown_recovery(self._llmcore, receipts)
                                if cooldown is not None:
                                    dispatch_options = {**dispatch_options, "route_options": {
                                        **(dispatch_options.get("route_options") or {}),
                                        "guarded_pool_cooldown_recovery": cooldown,
                                    }}
                            validator = self._tool_proposal_validator
                            if withhold_saved_text and validator is not None:
                                self._tool_proposal_validator = partial(validator, catalog={
                                    tool.name: tool.parameters for tool in dispatch_options.get("tools") or ()
                                })
                            try:
                                answer = await self._chat(
                                    attempt_text, system_prompt,
                                    **dispatch_options,
                                    **({"completion_key": completion["key"]} if completion else {}),
                                    **({"recorded_transport": transport} if transport is not None else {}),
                                    **({"single_attempt": True} if (
                                        owner_retry or streaming or throttle or receipts.opened.get("worker_retry_buffered_once")
                                        or receipts.opened.get("worker_retry_unsent_once") or buffered_route
                                    ) else {}),
                                )
                            finally:
                                self._tool_proposal_validator = validator
                    metered_usage = self._pending_recorded_usage[0] if self._pending_recorded_usage else None
                    terminal_text = (
                        completion is not None and receipts.records_buffered_finish_reason
                        and getattr(metered_usage, "finish_reason", None) in ("stop", "length")
                    )
                    if not streaming and (worker_turn or self._tool_proposal_validator is not None or terminal_text):
                        saved = await self._lookup_saved_completion(receipts)
                        if not saved or saved[1].assistant.content != answer:
                            raise UnsettledTurn("provider_outcome_unknown", "The buffered reply lacks a matching receipt")
                        self._stream_completion = saved[1]
                    return answer, None
            except RequiredContextOverflow as exc:
                if not exc.request_not_sent:
                    raise UnsettledTurn("provider_outcome_unknown", str(exc)) from exc
                feedback = isinstance(exc, RequiredFeedbackOverflow) or exc.source == "tool_feedback"
                source = exc.source if exc.source in ("request_guidance", "inline_images", "chat_request") else "history_handoff"
                reserve = (prepared_options.get("route_options") or {}).get("response_token_reserve")
                # Shrinking the prompt cannot help if the pinned output reserve alone
                # consumes the whole window. Zero availability due to tools can still recover.
                reserve_fills_window = (
                    exc.available_input == 0 and reserve is not None and reserve >= exc.limit
                )
                defer_reviews = bool(
                    not reserve_fills_window and reviews and reviews["records"] and not owner_retry and not retry
                )
                refusal_details = {}
                proof = getattr(exc, "receipt", None)
                if pool_walk and proof is not None:
                    saved_refusal = receipts.lite_pool_input_refusals.get((proof.instance, proof.model))
                    if saved_refusal is None or saved_refusal["rejection"] != proof.record():
                        raise UnsettledTurn("contract_changed", "The stopped pool lacks its preparation refusal receipt") from exc
                    refusal_details["pool_refusal_sequence"] = saved_refusal["sequence"]
                if (proof is not None and reactive and (pool_input_limit or receipts.direct_input_window)
                        and not defer_reviews and receipts.image_limits is None
                        and getattr(self._llmcore, "supports_preparation_input_retry", False) is True):
                    await receipts.add(
                        "attempt.context_rejected", attempt, step=step, request=request, rejection=proof.record(),
                        attempt_sequence=receipts.provider_attempt["sequence"], request_not_sent=True, **refusal_details,
                    )
                    continue
                if defer_reviews:
                    refusal_details["deferred_review_notices"] = True
                elif not feedback:
                    refusal_details["context_source"] = source
                await receipts.add(
                    "attempt.not_sent", attempt, step=step,
                    required_input_tokens=exc.required_input, available_input_tokens=exc.available_input,
                    **refusal_details,
                )
                if defer_reviews:
                    continue
                if reactive and retry and retry["step"] == step:
                    from wairu.sessions.context_retry_evidence import MANDATORY_INPUT_OVERFLOW

                    await stop_context_retry(receipts, step, MANDATORY_INPUT_OVERFLOW, code="mandatory_input_overflow")
                if not reserve_fills_window and (projection or not feedback):
                    recovery_kind = FEEDBACK_TOOL_COMPACTION if feedback else REQUEST_TOOL_COMPACTION
                    tools = prepared_options.get("tools")
                    if (tools and receipts.can_compact_tool_annotations(step, recovery_kind)
                            and compact_tool_descriptions(tools) != tools):
                        await receipts.add(recovery_kind, str(step), step=step,
                                           preflight_sequence=receipts.last_preflight_sequence)
                        continue
                if not feedback or projection or reserve_fills_window:
                    state = "context_feedback_overflow" if feedback else {
                        "request_guidance": "context_instructions_overflow", "inline_images": "context_images_overflow",
                        "chat_request": "context_request_overflow",
                    }.get(source, "context_handoff_overflow")
                    if reserve_fills_window:
                        raise ResponseReserveOverflow(state, reserve, exc.limit) from exc
                    raise UnsettledTurn(state, str(exc)) from exc
                refusal = exc
            except Exception as exc:
                if worker_turn and (refusal := worker_dispatch_refusal(exc)):
                    raise refusal from None
                if (isinstance(exc, UnsettledTurn) and exc.state == BUDGET_ADMISSION_BUSY
                        and receipts.budget_id and not worker_turn and owner_retry is None
                        and self._retry_policy.max_attempts > 1):
                    from wairu.sessions.journal import _is_contention

                    try:
                        if await receipts.recover_unsent_provider_attempt():
                            continue
                    except sqlite3.OperationalError as journal_error:
                        if not _is_contention(journal_error):
                            raise
                if throttle and receipts.provider_retry_eligible and (retry_at_ms := throttle.retry_at(exc, self._retry_policy)):
                    proof = {}
                    if held := throttle.reservation:
                        proof = {"held_attempt": held,
                                 "before_insert": partial(check_coding_throttle_hold, turn=receipts, attempt=held)}
                    await receipts.add(
                        "attempt.throttled_retry", str(receipts.tail), step=step, attempt_sequence=receipts.provider_attempt["sequence"],
                        replay_pin=replay_pin, observed_sequence=receipts.tail, retry_at_ms=retry_at_ms,
                        **proof,
                    )
                    continue
                if isinstance(receipts, RecordedWorkerTurn) and isinstance(exc, UnsettledTurn) and exc.state == "budget_denied":
                    try:
                        await asyncio.to_thread(receipts.note_budget_denied)
                    except StopBeforeDispatch:
                        raise asyncio.CancelledError(MEMBER_STOP) from None
                if isinstance(receipts, RecordedWorkerTurn) and (waiting := await receipts.budget_wait_for(exc)):
                    raise waiting from exc
                if initial is not None or completion is not None:
                    from llmcore.exceptions import SessionInputChanged

                    if isinstance(exc, SessionInputChanged):
                        kind = "attempt.input_changed" if step == 0 else "attempt.feedback_input_changed"
                        await receipts.add(kind, attempt, step=step)
                        raise UnsettledTurn("history_changed", str(exc)) from exc
                saved_refusal = None
                if pool_input_limit and isinstance(exc, ContextRequestRejected) and isinstance(exc.receipt, LocalInputLimitRejection):
                    proof = exc.receipt
                    if pool_walk:
                        saved_refusal = receipts.lite_pool_input_refusals.get((proof.instance, proof.model))
                        if saved_refusal is None or saved_refusal["rejection"] != proof.record():
                            raise UnsettledTurn("contract_changed", "The stopped pool lacks its native refusal receipt") from exc
                    if not reactive:
                        await receipts.add(
                            "attempt.not_sent", attempt, step=step,
                            required_input_tokens=getattr(proof, "counted_input_tokens", None) or proof.input_tokens,
                            available_input_tokens=proof.input_limit,
                            **({"pool_refusal_sequence": saved_refusal["sequence"]} if saved_refusal else {}),
                        )
                        raise UnsettledTurn("context_request_overflow", str(exc)) from exc
                if reactive and isinstance(exc, ContextRequestRejected):
                    rejection = record_context_rejection(exc.receipt)
                    await receipts.add(
                        "attempt.context_rejected", attempt, step=step, request=request,
                        rejection=rejection,
                        **({"pool_refusal_sequence": saved_refusal["sequence"]} if saved_refusal else {}),
                        **({"attempt_sequence": receipts.provider_attempt["sequence"]} if "input_limit" in rejection else {}),
                        **({"request_not_sent": True} if getattr(exc, "request_not_sent", False) else {}),
                    )
                    continue
                if reactive and isinstance(exc, ContextRetryRefused):
                    await stop_context_retry(receipts, step, exc.detail, code="retry_refused", not_sent=True)
                if (
                    # [wairu.protocol] headless_retry_idle_once: admission of
                    # the one opt-in automatic resend happens inside the
                    # recorded dispatch loop, after ``_chat`` has fully closed
                    # the idle iterator, alongside the throttled-retry case.
                    # Only a typed watchdog expiry marker with no visible
                    # output may apply; EOF, unrelated timeouts, visible
                    # partial answers, saved replies, unknown storage and a
                    # second stall keep their normal boundaries.
                    getattr(exc, "stream_idle", False) is True
                    and not getattr(exc, "idle_text_chunks", 0)
                    and owner_retry is None
                    and attempt is not None
                    and (receipts.provider_attempt or {}).get("sequence") is not None
                    and receipts.idle_retry_scope(
                        step=step, attempt_sequence=receipts.provider_attempt["sequence"],
                        replay_pin=replay_pin, observed_sequence=receipts.tail, cursor=receipts.tail,
                    )
                ):
                    # Capture the observed cursor before the awaited lookup;
                    # the pre-insert check and replay predicate must stay in
                    # one shared path (authorize_idle_provider_retry).
                    cursor = receipts.tail
                    try:
                        recovered = await self._lookup_saved_completion(receipts)
                    except Exception:
                        raise exc from None  # unknown storage keeps its boundary
                    if recovered is None:
                        # We hold the live coordinator lease, so the attempt's
                        # own boundary is the observed sequence; the reducer
                        # re-validates the shared scope at admission.
                        await receipts.authorize_idle_provider_retry(cursor)
                        continue
                owner_retry_scope = receipts.interactive and receipts.allows_owner_retry_timeout
                if (completion and receipts.recoverable_provider_attempt and (
                    ((worker_turn or buffered_route) and not completion.get("stream"))
                    or (owner_retry_scope and not isinstance(exc, UnsettledTurn))
                )):
                    failure = provider_failure_metadata(exc) or {}
                    if failure.get("kind") in {"transport_timeout", "transport_connection"}:
                        if ((worker_turn or buffered_route) and not (completion.get("stream") or completion.get("spend"))
                                and unconfirmed_buffered_failure(failure)):
                            cursor = receipts.tail
                            try:
                                recovered = await self._lookup_saved_completion(receipts)
                            except Exception:
                                # Unknown storage leaves the original request unconfirmed.
                                pass
                            else:
                                if recovered is not None:
                                    return None, recovered
                                if await receipts.authorize_buffered_unsent_retry(cursor):
                                    continue
                                if worker_turn and receipts.buffered_retry_scope(failure):
                                    await receipts.authorize_buffered_retry(cursor, failure)
                                    continue
                        diagnostic = None
                        detail = (
                            "The buffered provider connection ended without a verified reply"
                            if worker_turn else f"Recorded reply unconfirmed. {format_provider_failure(failure)}"
                        )
                        if worker_turn and unconfirmed_buffered_failure(failure):
                            diagnostic = {
                                "provider_failure": failure, "step": step,
                                "attempt_sequence": receipts.recoverable_provider_attempt["sequence"],
                            }
                            detail = f"Buffered reply unconfirmed. {format_provider_failure(failure)}"
                        raise UnsettledTurn("provider_outcome_unknown", detail, buffered_failure=diagnostic) from exc
                raise

    async def _review_notice_input(self, receipts, step, jobs, options, *, result_reader=False):
        previous = receipts.provider_attempt or {}
        replay = previous.get("step") == step
        if replay:
            packet = previous.get("review_notices")
            if packet and step in receipts.deferred_review_notices:
                return {"after": packet["after"], "records": []}
        elif jobs is not None and jobs.session_journal.path == receipts.journal.path and self.supports_attached_steering():
            try:
                packet = await asyncio.to_thread(select_review_notices, receipts, jobs)
            except (ValueError, OSError, sqlite3.Error) as exc:
                logger.debug("Reviewer notices unavailable (%s)", type(exc).__name__)
                return None
        else:
            return None
        if packet and packet["records"]:
            if not self.supports_attached_steering():
                raise UnsettledTurn("contract_changed", "The admitted request requires reviewer notice support")
            config = getattr(self._llmcore, "config", None)
            order = (config.get("context_management", {}) or {}).get("inclusion_priority") if config is not None else None
            if not replay and isinstance(order, str):
                categories = [item.strip() for item in order.split(",")]
                if any(categories.count(key) != 1 for key in ("system_history", "final_user_query")):
                    return {"after": packet["after"], "records": []}
            text = review_notice_guidance(packet["records"], result_reader=result_reader)
            size = len((options.get("request_guidance") or "").encode()) + len(text.encode()) + 2
            if size > MAX_GUIDANCE_BYTES:
                if replay:
                    raise UnsettledTurn("context_instructions_overflow", "The recorded guidance exceeds the byte limit")
                return {"after": packet["after"], "records": []}
        return packet

    def _can_pin_provider_input(self, receipts):
        config = getattr(self._llmcore, "config", None)
        return (
            receipts.step_scoped and self._context_window is None
            and (self._spend_guard is None or self._spend_guard.budget == receipts.budget_id)
            and callable(getattr(config, "get", None))
        )

    def supports_attached_steering(self) -> bool:
        return (
            self._context_window is None and self._supports_chat_field("request_guidance")
            and self._supports_chat_field("session_input_pin") and self._supports_chat_field("completion_key")
            and self._retains_tool_requests()
            and callable(getattr(self._llmcore, "get_saved_chat_completion", None))
        )

    def supports_interactive_questions(self) -> bool:
        return (
            self._context_window is None and self._retains_tool_requests() and self._supports_required_feedback()
            and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
        )

    def supports_planning(self) -> bool:
        return self.coding_loop and self._retains_tool_requests() and self._supports_required_feedback()

    def supports_interactive_compaction(self) -> bool:
        return (self.supports_planning() and self.supports_attached_steering()
                and self._supports_chat_field("active_history_handoff"))

    def supports_managed_source(self) -> bool:
        return self.coding_loop and any(
            td.name == MANAGED_SOURCE_READ and _native_managed_plugin(td) for td in self._tools
        )

    def supports_board_proposals(self) -> bool:
        return self.supports_planning() and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))

    async def _require_coding_settlement(self, spend, receipts):
        try:
            if isinstance(receipts, RecordedWorkerTurn):
                await asyncio.to_thread(receipts.check_spend, self._spend_guard.ledger, spend)
            elif not self._coding_pool and spend["model"] != self._member_route.model:
                raise ValueError("The settled model differs from the recorded route")
            else:
                counters = {field: spend[field] for field in ("attempt", "model", "prompt_tokens", "completion_tokens")}
                await self._spend_guard.require_settled(**counters, **coding_charge_options(receipts, spend))
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise UnsettledTurn("budget_unconfirmed", "The model step has no matching within-budget settlement") from exc

    def _recorded_spending(self, reply, key, receipts):
        from wairu.sessions.coding_archive import saved_completion_spend

        return saved_completion_spend(reply, key, receipts, pool=self._coding_pool, route=self._member_route)

    async def restore_worker_usage(self, receipts: RecordedWorkerTurn):
        from llmcore.usage import ChatUsage

        if not receipts.worker.guarded:
            for saved in receipts.steps.values():
                self._record_usage(ChatUsage(**saved["worker_usage"]), sample=saved.get("model_usage"), trace_usage=False,
                                   estimated_cost=saved.get("worker_estimated_cost_usd", "current-card"))
            return
        route = receipts.worker.route
        for saved in receipts.steps.values():
            spend = saved["spend"]
            await self._require_coding_settlement(spend, receipts)
            instance = spend["instance"] if receipts.pool else route.instance
            adapter = spend["provider"] if receipts.pool else route.provider
            self._record_usage(ChatUsage(
                provider=instance, configured_instance=instance, model=spend["model"],
                adapter_provider=adapter, reported_model=spend["model"], prompt_tokens=spend["prompt_tokens"],
                completion_tokens=spend["completion_tokens"],
            ), sample=saved.get("model_usage"), trace_usage=False, source="ledger",
                estimated_cost=saved.get("worker_estimated_cost_usd", "current-card"))

    async def _lookup_saved_completion(self, receipts, *, initial_pending=None, session_id=None, allow_remote=False):
        from wairu.sessions.coding_archive import read_bound_saved_completion, recover_bound_card_completion

        attempt = receipts.recoverable_provider_attempt
        if attempt is None:
            return None
        receipts.check_pending(allow_saved_completion=True)
        binding = attempt["completion"]
        saved = await read_bound_saved_completion(self._llmcore, binding, session_id or self._session_id)
        if saved is None and allow_remote and attempt.get("stored_response_route"):
            from wairu.sessions.stored_response import recover_stored_response

            saved = await recover_stored_response(
                self._llmcore, receipts, attempt, self._tool_proposal_validator,
                schedule=self._request_schedule or self._recorded_capacity,
            )
        if saved is None and binding.get("spend"):
            if receipts.managed_budget_route is not None:
                saved = await self._recover_openrouter_native_reply(receipts, attempt, initial_pending=initial_pending)
            elif binding.get("stream") and self._spend_guard is not None:
                saved = await recover_bound_card_completion(
                    self._llmcore, receipts, binding, self._spend_guard, pool=self._coding_pool,
                    verify_reply=lambda reply: self._recorded_spending(reply, binding["key"], receipts),
                )
        if saved is not None:
            if binding.get("spend"):
                self._recorded_spending(saved, binding["key"], receipts)
            elif getattr(saved, "spend_attempt_id", None) is not None:
                raise UnsettledTurn("budget_unconfirmed", "The saved reply belongs to an unexpected spending attempt")
            if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.native_stream:
                self._verify_worker_reply(receipts.worker.route, saved.usage)
        return (attempt, saved) if saved else None

    def _activate_saved_reply(self, recovered):
        attempt, saved = recovered
        self._assistant_message_id = saved.assistant.id
        self._last_response_streamed = bool(attempt["completion"].get("stream"))
        self._system_message_sent = True
        return saved.assistant.content

    async def _saved_source_session(self):
        from llmcore.exceptions import LLMCoreError

        try:
            return await self._llmcore.get_session(self._session_id)
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "Could not reopen native tool history") from exc

    def _supports_deferred_accounting(self):
        return getattr(self._llmcore, "supports_deferred_openrouter_accounting", False) is True

    def _accounting_scope(self, binding, step, at, *, source, defer=False):
        if not binding or not binding.get("spend") or (self._recorder is None and not defer):
            return nullcontext()
        observer = (partial(self._recorder.accounting_lookup, step=step, journal_seq=at, source=source)
                    if self._recorder is not None else None)
        return openrouter_accounting_scope(binding["key"], observer, defer=defer)

    async def _recover_openrouter_native_reply(self, receipts, attempt, *, initial_pending=None):
        from llmcore.exceptions import LLMCoreError, SessionInputChanged
        from llmcore.providers.openrouter_spending import OpenRouterAccountingPending, OpenRouterTextQuote
        from llmcore.routing.reservations import SpendUnconfirmed
        from llmcore.sessions import SessionInputPin
        from wairu.sessions.managed_accounting import recover_with_accounting_wait
        from wairu.sessions.recorded_provider import observe_accounting_wait
        from wairu.sessions.swarm_retry import WORKER_ACCOUNTING_PENDING

        recover = getattr(self._llmcore, "recover_openrouter_native_completion", None)
        if not callable(recover) or self._spend_guard is None:
            return None
        binding = attempt["completion"]
        route = receipts.managed_budget_route
        guard = self._spend_guard
        if isinstance(receipts, RecordedWorkerTurn):
            # Selective recovery keeps the original request's generation and charge.
            guard = guard.ledger.bind(guard.budget, receipts.spend_owner(binding["key"]))

        def on_wait(message):
            observe_accounting_wait(receipts, attempt["step"], attempt["sequence"])
            if self._on_provider_wait is not None:
                self._on_provider_wait(message)

        try:
            deferred = self._supports_deferred_accounting()
            lookup = partial(
                recover, SessionInputPin(**binding["session"]), binding["key"], spend_guard=guard,
                quote=OpenRouterTextQuote.from_record(route.openrouter_quote), destination_revision=route.destination_revision,
                **({"wait_for_accounting": False} if deferred else {}),
            )
            with self._accounting_scope(binding, attempt["step"], attempt["sequence"], source="recovery"):
                if deferred:
                    return await recover_with_accounting_wait(
                        lookup, after_dispatch=initial_pending is not None, initial_pending=initial_pending, on_wait=on_wait,
                        wait_seconds=guard.accounting_wait_seconds,
                    )
                return await lookup()
        except SessionInputChanged as exc:
            raise UnsettledTurn("history_changed", "The pending reply no longer matches the saved session") from exc
        except OpenRouterAccountingPending as exc:
            state = WORKER_ACCOUNTING_PENDING if isinstance(receipts, RecordedWorkerTurn) else "budget_unconfirmed"
            raise UnsettledTurn(state, "The original OpenRouter reply is awaiting a verified settlement") from exc
        except (SpendUnconfirmed, OSError, ValueError, sqlite3.Error, LLMCoreError) as exc:
            raise UnsettledTurn("budget_unconfirmed", "The original OpenRouter reply is awaiting a verified settlement") from exc

    async def _confirmed_completion_session(self, saved):
        from wairu.sessions.coding_archive import confirm_saved_completion_session

        return await confirm_saved_completion_session(self._llmcore, self._session_id, saved)

    async def _bind_saved_completion(self, receipts, step, initial, options, runtime, *, original=None,
                                     prefer_text_stream=False):
        native_worker = isinstance(receipts, RecordedWorkerTurn) and receipts.worker.native_stream
        if native_worker:
            supports = getattr(self._llmcore, "can_observe_scheduled_stream_results", None)
            if (not self._member_route or not callable(supports)
                    or supports(self._member_route.target) is not True):
                raise UnsettledTurn("contract_changed", "The worker requires its admitted native stream")
        if original is None:
            tool_stream = native_worker or bool(receipts.budget_id) or self._can_stream_recorded_tools(options)
            streams = tool_stream or self._can_stream_recorded_text(options, prefer_text=prefer_text_stream)
        else:
            tool_stream = original.get("tool_stream") is True
            streams = original.get("stream") is True
            if streams and not (
                (native_worker or receipts.budget_id or self._can_stream_recorded_tools(options, use_preferences=False))
                if tool_stream else self._can_stream_recorded_text(options, use_preferences=False)
            ):
                raise UnsettledTurn("provider_retry_changed", "This route cannot reuse the original request transport")
        if (
            not self._can_pin_provider_input(receipts) or not self._supports_chat_field("completion_key")
            or not callable(getattr(self._llmcore, "get_saved_chat_completion", None))
            or (streams and getattr(self._llmcore, "supports_saved_text_streams", False) is not True)
            or (options.get("tools") and not self._retains_tool_requests())
        ):
            return None
        if step == 0:
            if initial is None:
                return None
            store, pin = initial["store"], initial["session"]
        else:
            from llmcore.exceptions import LLMCoreError
            from llmcore.sessions import SessionInputPin

            from wairu.sessions.coding_archive import storage_binding

            try:
                store = storage_binding(self._llmcore)
            except ValueError:
                return None
            binding = receipts.feedback_session_binding(step) if isinstance(receipts, RecordedWorkerTurn) else None
            if binding is not None:
                # llmcore compares this verified output pin with the session it loads for feedback.
                pin = binding["session"]
                if store != binding["store"] or self._session_id != pin["session_id"]:
                    raise UnsettledTurn("history_changed", "The saved worker reply belongs to a different session or store")
            else:
                try:
                    session = await self._llmcore.get_session(self._session_id)
                except LLMCoreError as exc:
                    raise UnsettledTurn("history_unavailable", "The prior saved tool request disappeared") from exc
                if history_receipt(session.messages)["digest"] != receipts.steps[step - 1]["history"]:
                    raise UnsettledTurn("history_changed", "The saved session changed before sending tool feedback")
                pin = asdict(SessionInputPin.from_session(self._session_id, session))
        return {
            "key": uuid.uuid4().hex, "session": pin, "store": store, "runtime": runtime,
            **({"stream": True} if streams else {}),
            **({"tool_stream": True} if tool_stream else {}),
            **({"spend": True} if receipts.budget_id else {}),
        }

    def _can_stream_recorded_tools(self, options: dict[str, Any], *, use_preferences: bool = True) -> bool:
        return (
            (not use_preferences or self._stream_tools)
            and self.coding_loop
            and self._member_route is None and self._request_schedule is None and self._spend_guard is None
            and (bool(options.get("tools")) or bool(options.get("required_tool_result_ids")))
            and self._retains_tool_requests()
            and self._can_seal_direct_stream(options)
        )

    def _can_stream_recorded_text(
        self, options: dict[str, Any], *, use_preferences: bool = True, prefer_text: bool = False,
    ) -> bool:
        preview = prefer_text or (self._stream_tools and self._on_stream_preview is not None)
        # llmcore prepares guidance and handoffs before opening a native stream.
        return ((not use_preferences or self._stream_text)
                and self._can_stream_chat(options, use_preferences=use_preferences and not preview, recorded=True)
                and self._can_seal_direct_stream(options))

    def _can_seal_direct_stream(self, options: dict[str, Any]) -> bool:
        # llmcore uses the same adapter predicate for terminal text and tool receipts.
        recovery = options.get("context_recovery")
        capability = "can_record_context_stream" if recovery is not None else "can_record_tool_stream"
        preview = getattr(self._llmcore, capability, None)
        route = options.get("route_options") or {}
        if not callable(preview) or any(
            route.get(key) is not None for key in ("pool", "lane", "profile", "complexity", "routing")
        ):
            return False
        if recovery is not None and (recovery.target is not None or recovery.image_limits is not None):
            return False
        provider = options.get("provider") or self._provider
        model = options.get("model") or self._model
        target = route.get("target")
        if target is not None and _accepts_kwarg(preview, "target") and _accepts_kwarg(preview, "model_name"):
            return preview(provider, target=target, model_name=model) is True
        model_option = {"model_name": model} if _accepts_kwarg(preview, "model_name") else {}
        return (
            route.get("effort") is None and route.get("reasoning_effort") is None
            and preview(provider, **model_option) is True
        )

    def _buffered_retry_destination(self, options):
        from llmcore.exceptions import ConfigError

        from wairu.sessions.swarm_routes import MemberRoute, worker_grant

        preview = getattr(self._llmcore, "preview_buffered_retry_destination", None)
        route = options.get("route_options") or {}
        if (not callable(preview) or getattr(options.get("context_recovery"), "target", None) is not None
                or any(route.get(key) is not None for key in ("pool", "lane", "profile", "complexity", "routing"))):
            return None
        try:
            selected = preview(options.get("provider") or self._provider, target=route.get("target"),
                               model_name=options.get("model") or self._model)
        except (ConfigError, ValueError):
            return None
        if selected:
            return MemberRoute(worker_grant(selected.instance, selected.model, None), selected.provider,
                               selected.instance, selected.revision)
        return None

    async def _initial_provider_input(self, receipts):
        recorded = receipts.initial_input
        inspect_input = getattr(self._llmcore, "get_session_input_pin", None)
        if (
            not self._can_pin_provider_input(receipts) or not callable(inspect_input)
            or not self._supports_chat_field("session_input_pin")
            or not callable(getattr(self._llmcore, "get_runtime_config", None))
        ):
            if recorded is not None:
                raise UnsettledTurn("contract_changed", "The recorded first request requires llmcore session input pins")
            return None

        from llmcore.exceptions import LLMCoreError

        from wairu.sessions.coding_archive import storage_binding

        try:
            store = storage_binding(self._llmcore)
            session = asdict(await inspect_input(self._session_id))
        except (ValueError, LLMCoreError) as exc:
            if recorded is not None:
                raise UnsettledTurn("history_unavailable", "The pinned initial session could not be checked") from exc
            return None
        if recorded is not None:
            if store != recorded["store"] or session != recorded["session"]:
                raise UnsettledTurn("history_changed", "The session store or input changed after the initial request")
            return recorded
        if isinstance(receipts, RecordedWorkerTurn):
            if {"session": session, "store": store} != receipts.opened["input_pin"]:
                raise UnsettledTurn("history_changed", "The admitted worker input changed before dispatch")
            return {"session": session, "store": store, "send_system": receipts.opened["send_system"]}
        return {"session": session, "store": store, "send_system": not self._system_message_sent}

    def _provider_replay_basis(self, receipts, step, request, runtime, options, initial, *, has_live_advice=False):
        previous = receipts.steps.get(step - 1)
        continuation = bool(previous and not previous["calls"] and (
            receipts.steering_enabled or has_live_advice or receipts.is_response_repair(step) or receipts.is_final_redraft(step)
            or step in receipts.findings_repairs
            or step == receipts.check_reminder_step
            or step == receipts.before_completion
            or step - 1 in receipts.checkpoints
            or previous.get("tool_rejection", {}).get("repair")
        ))
        continuation = continuation or bool(step - 1 in receipts.checkpoints and step - 1 in receipts.local_verifier_fallbacks)
        if not self._can_pin_provider_input(receipts) or (
            initial is None and (not previous or not previous.get("history")
                                 or not (continuation or options.get("required_tool_result_ids")))
        ):
            return None
        from wairu.sessions.provider_replay import coding_request_config

        config = coding_request_config(self._llmcore.config, receipts)
        pinned_context = set()
        if "response_token_reserve" in receipts.opened:
            pinned_context.add("reserved_response_tokens")
        if reserves := options.get("context_reserves"):
            pinned_context.update(reserves.to_record())
        if pinned_context:
            config["context_management"] = {
                key: value for key, value in config["context_management"].items()
                if key not in pinned_context
            }
        if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.scoped_replay:
            config = worker_replay_config(config, receipts.worker.route)
        return {
            "input": request_fingerprint(request, runtime, options),
            "history": initial if initial is not None else previous["history"],
            "tools": [tool.model_dump(mode="json") for tool in options.get("tools") or ()],
            "route": [options.get("provider"), options.get("model")],
            "config": config,
            "handoff": receipts.active_handoff,
            **({"rolling_cut": contract_digest(receipts.rolling_cut)}
               if isinstance(receipts, RecordedWorkerTurn) and receipts.rolling_cut else {}),
            "context_retry": (receipts.context_retry or {}).get("sequence"),
        }

    @staticmethod
    def _offload_file_results(receipts, step, options, reader, *, serving):
        projections = {}
        for message in options["extra_messages"][1:]:
            call_id = message.tool_call_id
            saved = receipts.results[receipts.call_key(step - 1, call_id)]["result"]
            candidate = offloaded_file_feedback(receipts, step, call_id, serving=serving)
            if candidate is None:
                continue
            original, excerpt, paths = candidate
            if original == message.content and all(reader.allowed(saved["tool_name"], path) for path in paths):
                projections[call_id] = excerpt
                if len(projections) == MAX_SAVED_TEXT_READS:
                    break
        return projections

    def _feedback_offload_packet(self, receipts, step, options, *, shell, model_reader, text_reader, owner=False, serving=False):
        feedback = self._compact_recorded_feedback(
            receipts, step, options, output_reader=model_reader, file_reader=False,
            complete_shell_only=True, shell_success_only=owner,
        ) if shell else {}
        files = self._offload_file_results(receipts, step, options, text_reader, serving=serving) if text_reader else {}
        feedback.update(files)
        if not feedback:
            return None
        return {
            "feedback": feedback,
            "original_bytes": sum(len(message.content.encode()) for message in options["extra_messages"][1:]
                                  if message.tool_call_id in feedback),
            "projected_bytes": sum(len(content.encode()) for content in feedback.values()),
            **({"saved_text_calls": list(files)} if files else {}),
            **({"reader": "owner"} if owner else {}),
        }

    def _pressure_feedback_packet(self, receipts, step, options, *, output_reader, text_reader):
        names = {tool.name for tool in options.get("tools") or ()}
        shell = output_reader and OUTPUT_READER_TOOL in names
        return self._feedback_offload_packet(
            receipts, step, options, shell=shell, model_reader=shell,
            text_reader=text_reader if SAVED_TEXT_READ_TOOL in names else None, serving=True,
        )

    def _compact_recorded_feedback(
        self, receipts: CodingReceipts, step: int, options: dict[str, Any],
        *, output_reader: bool, file_reader: bool, mcp_reader=None, text_reader=None, complete_shell_only=False,
        shell_success_only=False, require_shell_reader=False,
    ) -> dict[str, str]:
        from wairu.sessions.saved_search_reads import search_archive_refs

        search_reader = text_reader if any(tool.name == SAVED_TEXT_READ_TOOL for tool in options.get("tools") or ()) else None
        projected = {}
        retired = {item.message_id for item in options.get("required_staged_tool_result_projections") or ()}
        for message in options["extra_messages"][1:]:
            if message.id in retired:
                continue
            saved = receipts.results[receipts.call_key(step - 1, message.tool_call_id)]["result"]
            compact = None
            if saved.get("output_artifacts"):
                if require_shell_reader and not output_reader:
                    continue
                if shell_success_only and not successful_shell_feedback(saved):
                    continue
                compact = self._compact_shell_result(receipts, saved, output_reader=output_reader,
                                                     complete_only=complete_shell_only)
            elif mcp_reader and (record := saved.get("mcp_output") or saved.get("mcp_inline_output")):
                scope = {**record, "tool": saved["tool_name"]}
                if mcp_reader.allowed(scope):
                    try:
                        read_artifact(receipts.output_directory, record, 0, 1)
                    except (OSError, ValueError):
                        pass
                    else:
                        if mcp_reader.allowed(scope):
                            compact = compact_mcp_feedback(saved)
            elif file_reader and saved.get("file_page") is True:
                compact = compact_line_feedback(saved["result"])
            elif file_reader:
                refs = (search_archive_refs(receipts, step - 1, message.tool_call_id, search_reader.allowed)
                        if search_reader and saved.get("workspace_search") is True else None)
                compact = compact_search_feedback(saved, archived_refs=refs)
                if refs and compact and len(compact.encode("utf-8")) >= len(message.content.encode("utf-8")):
                    compact = compact_search_feedback(saved)
            if compact is not None and len(compact.encode("utf-8")) < len(message.content.encode("utf-8")):
                projected[message.tool_call_id] = compact
        return projected

    def _compact_shell_result(
        self, receipts: CodingReceipts, saved: dict, *, output_reader: bool, complete_only=False,
    ) -> str | None:
        command = dict(saved["result"])
        remaining = dict(saved["output_artifacts"])
        for name, record in saved["output_artifacts"].items():
            if "artifact_id" not in record:
                continue
            if complete_only and record["retained_bytes"] != record["observed_bytes"]:
                continue
            try:
                read_artifact(receipts.output_directory, record, 0, 1)
            except (OSError, ValueError):
                continue
            continuation = "Use read_tool_output with" if output_reader else "Owner can read"
            command[name] = (
                f"{record['head']}\n…\n{record['tail']}\n"
                f"[{continuation} artifact {record['artifact_id']}. "
                f"{_retained_output_label(record)}]"
            )
            del remaining[name]
        content = format_tool_result_content({**saved, "result": command})
        if complete_only:
            if len(remaining) == len(saved["output_artifacts"]) or remaining and not output_reader:
                return None
            content = _append_output_references(content, remaining)
        return content

    def _project_feedback(self, options: dict[str, Any], projection: dict[str, str]) -> dict[str, Any]:
        messages = options.get("extra_messages") or []
        if not options.get("required_tool_result_ids") or not projection.keys() <= {
            message.tool_call_id for message in messages[1:]
        }:
            raise UnsettledTurn("contract_changed", "Saved compact feedback cannot be paired with the active tool step")
        retired = {item.message_id for item in options.get("required_staged_tool_result_projections") or ()}
        if any(message.id in retired and message.tool_call_id in projection for message in messages[1:]):
            raise UnsettledTurn("contract_changed", "Saved compact feedback overlaps staged source retirement")
        messages = [messages[0], *(
            message.model_copy(update={"content": projection[message.tool_call_id]})
            if message.tool_call_id in projection else message for message in messages[1:]
        )]
        return {
            **options, "extra_messages": messages,
            "window_record_text": "\n\n".join([*(message.content for message in messages[1:]), self._continuation]),
        }

    async def _history_digest(self) -> str:
        """Bind recovery to the exact messages that will prefix the next model request."""
        return (await saved_history(self._llmcore, self._session_id))["digest"]

    async def _verify_recovered_worktree_feedback(self, turn, step, entries, calls, results, live_revisions=None,
                                                  *, guarded):
        from wairu.sessions.swarm_index import INDEX_READER
        from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY
        from wairu.sessions.swarm_search_archive import READ_WORKER_SEARCH
        from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_SEARCHES

        projected = {}
        if live_revisions:
            for call in calls:
                key = turn.call_key(step, call["id"])
                if current := live_revisions.get(str(turn.result_sequences.get(key))):
                    projected[call["id"]] = current
        await asyncio.to_thread(verify_resumed_worktree_feedback, turn, step, calls, results, read_revisions=projected)
        recheck = {SAVED_TEXT_READ_TOOL, READ_WORKER_HISTORY, READ_WORKER_SEARCH}
        if not any(call["name"] in WORKTREE_EDITS | {PATCH_FILES} for call in calls):
            recheck |= WORKTREE_SEARCHES | {INDEX_READER}
        # A projected grep result drops the stale continuation and asks for a new search.
        reads = [(call, result) for call, result in zip(calls, results, strict=True)
                 if call["name"] in recheck and call["id"] not in projected]
        if reads:
            read_calls, read_results = zip(*reads, strict=True)
            await self._verify_worker_read_feedback(
                turn, step, entries, read_calls, read_results, guarded=guarded, checkout=turn.worker.checkout,
            )

    async def _verify_worker_read_feedback(self, turn, step, entries, calls, results, *, guarded, checkout=None):
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.sessions.swarm_index import INDEX_READER, is_mounted_index_reader
        from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY, WorkerReadArchive
        from wairu.sessions.swarm_search_archive import READ_WORKER_SEARCH, WorkerSearchArchive
        from wairu.sessions.swarm_worktrees import WORKTREE_SEARCHES

        numbered_reads = []
        for call, result in zip(calls, results, strict=True):
            key = turn.call_key(step, call["id"])
            name = call["name"]
            if name == FIND_TOOLS and turn.results.get(key, {}).get("deferred_tool_search") is True:
                if (not is_deferred_tool_search(*self._resolve_tool(name, entries))
                        or not self._is_tool_allowed(name)):
                    raise UnsettledTurn("contract_changed", "The saved tool discovery catalog is no longer available")
                continue
            if ((name == SAVED_TEXT_READ_TOOL and worker_saved_text_enabled(turn))
                    or (name == READ_WORKER_HISTORY and "worker_read_archive_through" in turn.opened)
                    or (name == READ_WORKER_SEARCH and (turn.opened.get("compaction") or {}).get("recall_search_hits") is True)):
                if not result["success"]:
                    continue
                definition, source = self._resolve_tool(name, entries)
                reader = getattr(getattr(definition, "handler", None), "__self__", None)
                expected_reader = {READ_WORKER_HISTORY: WorkerReadArchive, READ_WORKER_SEARCH: WorkerSearchArchive,
                                   SAVED_TEXT_READ_TOOL: SavedTextReader}[name]
                if (source is not None or type(reader) is not expected_reader or reader.turn is not turn
                        or not self._is_tool_allowed(name)):
                    raise UnsettledTurn("contract_changed", "The historical worker reader grant changed")
                current = await execute_tool(definition, call["arguments"])
                if not current["success"] or current["result"] != result["result"]:
                    raise UnsettledTurn("worker_source_changed", "Historical worker read feedback cannot be revalidated")
                continue
            proof = turn.effects.get(key, {}).get("proof") or {}
            if "research_job" in proof:
                definition, source = self._resolve_tool(name, entries)
                bound = bind_research_job(definition, source, call)
                if bound is None or bound[1] != proof or not self._is_tool_allowed(name):
                    raise UnsettledTurn("contract_changed", "The saved research job's store or tool grant changed")
                progress = result.get("result")
                if result["success"] and isinstance(progress, dict) and progress.get("status") == "success":
                    if name == "research_claim":
                        saved = await bound[0].recorded_claim_feedback(call["arguments"])
                        if contract_digest(saved) != contract_digest(progress):
                            raise UnsettledTurn("worker_source_changed", "The saved research claim receipt differs")
                        continue
                    job_id = progress.get("job_id")
                    if name != "research_start" and job_id != call["arguments"].get("job_id"):
                        raise UnsettledTurn("worker_source_changed", "The saved progress identifies a different research job")
                    current = await bound[0].research_job_status(job_id)
                    if current["status"] != "success":
                        raise UnsettledTurn("worker_source_changed", "The saved research job is unavailable")
                continue
            if checkout is not None and name not in WORKTREE_SEARCHES | {INDEX_READER}:
                continue
            local = proof == {"local_read": True}
            if guarded and not local and name not in WORKER_RECHECKED_READS:
                continue
            page = result.get("result")
            if not result["success"] or (isinstance(page, dict) and page.get("error")):
                continue
            if name not in WORKER_REPEATABLE_READS:
                raise UnsettledTurn("worker_read_unverifiable", f"Restart the worker to refresh {name} evidence")
            definition, source = self._resolve_tool(name, entries)
            if checkout is not None and name == INDEX_READER:
                trusted = definition is not None and is_mounted_index_reader(definition, checkout)
            elif checkout is not None:
                handler = getattr(definition, "handler", None)
                owner = getattr(handler, "__self__", None)
                trusted = (type(owner) is FilesPlugin and getattr(owner, "worker_checkout", None) is checkout
                           and handler.__func__ is getattr(FilesPlugin, name) and not definition.requires_approval)
            else:
                trusted = self._local_read_eligible(definition, source, turn)
            if not self._is_tool_allowed(name) or not trusted:
                raise UnsettledTurn("contract_changed", f"Current policy blocks rechecking {name}")
            if name == "read_file_lines":
                numbered_reads.append((call, result))
                continue
            # Run the current scoped reader to check the retained observation.
            # This includes ignore rules, additions and configured output limits.
            current = await execute_tool(definition, _lexical_search_arguments(definition, call["arguments"]))
            if not current["success"] or current["result"] != page:
                detail = (f"{name} evidence changed. Restore the original source or start a new review."
                          if guarded else f"Restart the worker to refresh {name} evidence")
                raise UnsettledTurn("worker_source_changed", detail)
        if numbered_reads:
            read_calls, read_results = zip(*numbered_reads)
            await asyncio.to_thread(verify_buffered_feedback, turn.worker, read_calls, read_results)

    def _local_read_eligible(self, definition, source, receipts=None):
        from wairu.sessions.session_plans import trusted_plan_read
        from wairu.sessions.swarm_index import is_review_index_reader
        from wairu.sessions.swarm_source import is_review_file_reader

        worker = isinstance(receipts, RecordedWorkerTurn)
        mounted_range = False
        if worker:
            from wairu.subagents import ScopedToolSource

            if definition is None or not receipts.repeatable_local_read(definition.name):
                return False
            checkout = receipts.worker.checkout
            mounted_range = (
                checkout is not None and source is None and _is_builtin_range_reader(definition)
                and getattr(definition.handler.__self__, "worker_checkout", None) is checkout
                and not definition.requires_approval and definition.execution_target != "remote"
            )
            if (
                definition.name not in WORKER_REPEATABLE_READS
                or (not mounted_range and (type(source) is not ScopedToolSource
                    or source.direct_handler(definition.name) is not definition.handler))
            ):
                return False
        elif source is not None:
            return False
        return (
            definition is not None and definition.idempotent is True
            and definition.risk_level == "low" and getattr(definition, "exclusive", False) is not True
            and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
            and (mounted_range or trusted_plan_read(definition) or (worker and (
                is_review_index_reader(definition)
                or is_review_file_reader(definition)
                or (definition.name == "read_file" and _is_builtin_whole_file_reader(definition))
            )))
        )

    def _edit_rejection(self, preview, tool, arguments, entries, advertised_names, receipts):
        name = "read_file_lines"
        if (not preview.edit_locations or not self._is_tool_allowed(name)
                or (advertised_names is not None and name not in advertised_names)):
            return preview.error
        reader, source = self._resolve_tool(name, entries)
        if (not _is_builtin_file_reader(reader) or not self._local_read_eligible(reader, source, receipts)
                or reader.handler.__self__ is not tool.handler.__self__
                or not {"expected_revision", "column_offset", "max_chars"} <= reader.parameters.keys()):
            return preview.error
        return edit_rejection_feedback(preview, arguments["path"])

    def _lite_patch_anchor_feedback(self, entries, advertised, receipts, batch, error):
        if (not isinstance(receipts, CodingReceipts) or not batch.line_edits
                or not error.path.is_relative_to(batch.workspace) or "read_file_lines" not in (advertised or ())):
            return None
        reader, source = self._resolve_tool("read_file_lines", entries)
        if (not _direct_numbered_reader(reader, source, worker=False)
                or reader.handler.__self__ is not batch.files or not self._tool_is_advertisable(reader)
                or not self._local_read_eligible(reader, source, receipts)
                or not {"expected_revision", "column_offset", "max_chars"} <= reader.parameters.keys()):
            return None
        path = error.path.relative_to(batch.workspace).as_posix()
        message = (
            f"{error.detail}\nNo edits were applied. Repair {json.dumps(path)} at revision {error.revision}. "
            "Use the numbered source already seen at that revision, or request a small read_file_lines window. "
            "Supply either a unique literal anchor or line_edits with the intended inclusive row range. "
            "Keep the other files' edits and revisions when resubmitting the group."
        )
        if reads := edit_rejection_reads(path, error.revision, error.locations):
            message += "\nCandidate reads at the rejected revision:\n" + json.dumps(reads, separators=(",", ":"))
        return tool_failure(EDIT_ANCHOR_MISMATCH, message)

    def _focused_edit_reader(self, entries, receipts):
        reader, source = self._resolve_tool("read_file_lines", entries)
        return (
            self._is_tool_allowed("read_file_lines")
            and _direct_numbered_reader(reader, source, worker=True)
            and getattr(reader.handler.__self__, "worker_checkout", None) is receipts.worker.checkout
            and (self._tool_catalog_permission is None or self._tool_catalog_permission(reader))
        )

    def _focused_patch_range_reader(self, entries, receipts):
        reader, source = self._resolve_tool("read_file_ranges", entries)
        return (
            self._is_tool_allowed("read_file_ranges") and _is_builtin_range_reader(reader)
            and self._local_read_eligible(reader, source, receipts)
            and getattr(reader.handler.__self__, "worker_checkout", None) is receipts.worker.checkout
            and (self._tool_catalog_permission is None or self._tool_catalog_permission(reader))
        )

    def _darwin_anchor_feedback(self, entries, advertised, receipts, step, call, target, revision, locations, error):
        if not isinstance(receipts, RecordedWorkerTurn) or not (receipts.worker.engine or {}).get("anchor_repair_feedback"):
            return None
        checkout = receipts.worker.checkout
        key = receipts.call_key(step, call["id"])
        if (not checkout or not checkout.owns(target) or revision in (None, "absent")
                or key in receipts.requests or key in receipts.approvals or key in receipts.effects
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
                or "read_file_lines" not in (advertised or ()) or not self._focused_edit_reader(entries, receipts)):
            return None
        path = target.relative_to(checkout.root).as_posix()
        evidence = receipts.worker.engine.get("edit_correction_evidence", {})
        anchor_source = {}
        if evidence.get("anchor_windows") and locations and len(receipts.steps[step]["calls"]) == 1:
            from wairu.sessions.swarm_read_redirect import EDIT_ANCHOR_SOURCE

            anchor_source[EDIT_ANCHOR_SOURCE] = {
                "path": path, "revision": revision, "lines": sorted({item.line for item in locations}),
            }
        attempt = receipts.provider_attempt or {}
        if (receipts.worker.engine.get("anchor_repair_retries") and attempt.get("step") == step
                and attempt.get("darwin_reserved_edit_tools")):
            message = (
                f"{error}\nThis call applied no edits. Correct the rejected replacement in {json.dumps(path)} "
                "using the saved numbered rows at this revision. Use surrounding context to make the anchor unique. "
                "Keep the other files' edits and revisions when resubmitting an atomic patch. "
                "Report missing source if the saved rows do not cover the intended change."
            )
            if locations:
                coordinates = [{"edit": item.edit, "basis": item.basis, "line": item.line, "column": item.column}
                               for item in locations]
                message += "\nCandidate anchor locations at the rejected revision:\n" + json.dumps(
                    coordinates, separators=(",", ":"),
                )
            return {**tool_failure(EDIT_ANCHOR_MISMATCH, message), **anchor_source}
        message = (
            f"{error}\nThis call applied no edits. Refresh only {json.dumps(path)} at the intended replacement. "
            "Reuse any saved numbered window that covers it at the same revision. Otherwise use a small "
            "read_file_lines window. Copy enough surrounding context to make the replacement anchor unique. "
            "Keep the other files' edits and revisions when resubmitting an atomic patch."
        )
        if reads := edit_rejection_reads(path, revision, locations):
            message += "\nCandidate reads at the rejected revision:\n" + json.dumps(reads, separators=(",", ":"))
        return {**tool_failure(EDIT_ANCHOR_MISMATCH, message), **anchor_source}

    def _verify_worktree_remainder(self, turn, step, calls, saved, prefix, entries, advertised):
        from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

        checkout = turn.worker.checkout
        verify_worktree_feedback(
            checkout, calls[:prefix], saved, ordered=turn.worker.engine is not None, strict_read_revisions=True,
        )
        checked_targets = set()
        for call in calls[prefix:]:
            name, arguments = call["name"], call["arguments"]
            if (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)
                    or (advertised is not None and name not in advertised) or not self._is_tool_allowed(name)):
                raise UnsettledTurn("contract_changed", f"Current policy blocks resuming {name}")
            approval = turn.pending_worktree_write_approval(step, call)
            if name == PATCH_FILES:
                definition, source = self._resolve_tool(name, entries)
                batch = bound_patch(definition)
                if (not approval or source is not None or batch is None or batch.worker_checkout is not checkout
                        or (self._tool_catalog_permission is not None and not self._tool_catalog_permission(definition))):
                    raise UnsettledTurn("contract_changed", "Current policy blocks resuming the approved patch")
                try:
                    current = batch.confirm_scope(approval["files"]) and not batch.unconfirmed_preimages(approval["files"])
                except (OSError, ValueError):
                    current = False
                if not current:
                    raise UnsettledTurn("worker_source_changed", "The approved patch file images changed before dispatch")
                continue
            if name not in WORKTREE_EDITS:
                trusted = self._focused_edit_reader if name == "read_file_lines" else self._focused_patch_range_reader
                if not trusted(entries, turn):
                    raise UnsettledTurn("contract_changed", f"Current policy blocks resuming {name}")
                continue
            definition, _ = self._resolve_tool(name, entries)
            if (not local_edit(definition) or getattr(definition.handler.__self__, "worker_checkout", None) is not checkout
                    or (self._tool_catalog_permission is not None and not self._tool_catalog_permission(definition))):
                raise UnsettledTurn("contract_changed", f"Current policy blocks resuming {name}")
            try:
                target = mutation_target_path(name, arguments, definition=definition)
            except ValueError:
                target = None
            if target is None or not checkout.owns(Path(target)):
                raise UnsettledTurn("worker_source_changed", "A pending edit no longer resolves to its assigned file")
            if approval is not None and target != approval["file"]["path"]:
                raise UnsettledTurn("worker_source_changed", "An approved edit no longer resolves to its reviewed file")
            if target in checked_targets:
                continue
            revision = approval["file"]["before"] if approval else arguments["expected_revision"]
            if not matches_mutation_revision(Path(target), revision):
                raise UnsettledTurn("worker_source_changed", f"The pending edit source changed: {Path(target).name}")
            checked_targets.add(target)

    @staticmethod
    def _focused_anchor_message(message, locations):
        message += (
            "\nOne read_file_lines call is available next for exactly this edit's path. "
            "Read a small numbered window at the intended edit, then retry with the current anchor and revision."
        )
        if locations:
            lines = ", ".join(str(line) for line in sorted({location.line for location in locations}))
            message += f" Candidate lines at the rejected edit's revision include {lines}."
        return message

    def _focused_edit_feedback(self, entries, receipts, step, call, error, *, after_review=False):
        if not isinstance(receipts, RecordedWorkerTurn):
            return None
        if (isinstance(error, PatchRevisionRequired)
                and receipts.opened.get("host_tool_validation") not in FOCUSED_PATCH_REVISION_POLICIES):
            return None
        if isinstance(error, PatchSourceRevisions):
            if (not self._focused_patch_range_reader(entries, receipts) or not all(
                receipts.focused_edit_read_candidate(step, call, path, reason=FOCUSED_REVISION_READ,
                                                     after_review=after_review) for path in error.paths
            )):
                return None
            message = (
                "Several patch sources require their current revisions. No edit was applied. "
                f"Use one standalone read_file_ranges call with one range per source: {json.dumps(error.paths)}. "
                "Then submit the complete patch with the refreshed revisions."
            )
            return {**tool_failure(FOCUSED_REVISION_READ, message), "focused_read_paths": list(error.paths)}
        if isinstance(error, (StaleProposalRevision, PatchRevisionRequired)):
            reason = FOCUSED_REVISION_READ
        elif isinstance(error, PatchAnchorMismatch):
            reason = FOCUSED_ANCHOR_READ
        else:
            return None
        if (
            not receipts.focused_edit_read_candidate(step, call, error.read_path, reason=reason,
                                                     after_review=after_review)
            or not self._focused_edit_reader(entries, receipts)
        ):
            return None
        if reason == FOCUSED_ANCHOR_READ:
            message = self._focused_anchor_message(f"No edits were applied. {error}", error.locations)
            if call["name"] == PATCH_FILES:
                definition, source = self._resolve_tool(PATCH_FILES, entries)
                patch = bound_patch(definition) if source is None else None
                if patch is not None and patch.line_edits:
                    message += (
                        " For repeated text, use line_edits with the current revision and inclusive numbered range. "
                        "Keep the other patch operands and their revisions."
                    )
        else:
            if after_review:
                cause = "The reviewed file revision changed before dispatch."
            elif isinstance(error, PatchRevisionRequired):
                cause = "The existing patch source requires expected_revision."
            else:
                cause = "The file revision differs from the proposal."
            message = (
                f"{cause} No edit was applied. One read_file_lines call is available next for the rejected source. "
                "Read a small window at the intended edit, then use that file's current revision in a fresh proposal."
            )
        return {**tool_failure(reason, message), "focused_read_path": error.read_path}

    async def _focused_review_feedback(self, entries, receipts, step, call, definition, review, stale_targets):
        if (not isinstance(receipts, RecordedWorkerTurn) or not receipts.opened.get("focused_review_read_retry")
                or not receipts.may_offer_focused_edit_read(step, reason=FOCUSED_REVISION_READ)):
            return None
        from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

        checkout = receipts.worker.checkout
        sources = await asyncio.to_thread(_reviewed_stale_sources, definition, call, review, stale_targets, checkout)
        paths = tuple(sources)
        if not 1 <= len(paths) <= READ_FILE_RANGES_LIMIT:
            return None
        if len(paths) > 1 and receipts.opened.get("host_tool_validation") not in BATCH_PATCH_REVISION_POLICIES:
            return None
        error = StaleProposalRevision("Reviewed file changed", paths[0]) if len(paths) == 1 else PatchSourceRevisions(paths)
        feedback = self._focused_edit_feedback(entries, receipts, step, call, error, after_review=True)
        if feedback is None:
            return None
        revisions = {(checkout.root / path).relative_to(checkout.root).as_posix(): revision
                     for path, revision in sources.items()}
        try:
            checkpoint = await asyncio.to_thread(checkout.verify_review_drift, revisions)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            checkpoint = None
        return {**feedback, "focused_after_review": True,
                **({"focused_review_checkpoint": checkpoint} if checkpoint is not None else {})}

    def _advise_native_reads(self, call, definition, source, entries, receipts, step, advertised, version):
        if (version is None or not self.coding_loop or receipts is None or not receipts.step_scoped
                or receipts.stream_category != "coding" or advertised is None
                or not _shell_advises_native_reads(definition, source)):
            return None
        if version != SED_GREP_ADVICE_VERSION and step + 1 >= receipts.ordinary_tool_round_limit:
            return None
        command = call["arguments"].get("command")
        key = receipts.call_key(step, call["id"])
        if (command in (receipts.opened.get("required_check"), receipts.opened.get("check_checkpoint_command"))
                or any(command in (row["command"], row.get("ready_after")) for row in receipts.opened.get("checkpoints", ()))
                or key in receipts.requests
                or key in receipts.approvals or key in receipts.effects):
            return None
        available = {
            name for name in ("read_file_lines", "read_file_ranges", "grep", "list_dir")
            if name in advertised and self._is_tool_allowed(name)
            and self._local_read_eligible(*self._resolve_tool(name, entries), receipts=receipts)
        }
        calls = source_read_calls(command, available, version=version)
        if calls is None:
            return None
        for number, proposal in receipts.steps.items():
            for earlier in proposal["calls"]:
                if earlier["name"] != "run_command" or earlier["arguments"].get("command") != command:
                    continue
                saved = receipts.results.get(receipts.call_key(number, earlier["id"]), {}).get("result", {})
                if tool_error_summary(saved).get("error_code") == SOURCE_READ_SUGGESTED:
                    return None
        return tool_failure(
            SOURCE_READ_SUGGESTED,
            "The shell request has no execution result. Inspect the source with these native calls.\n"
            + json.dumps(calls, ensure_ascii=False)
            + "\nIf you need the original shell command, propose it again for ordinary approval.",
        )

    def remembered_shell_profile(self, definition=None, source=None):
        """Identify the current built-in shell for an exact owner grant."""
        if definition is None:
            definition, source = self._resolve_tool("run_command", [(tool, None) for tool in self._tools])
        if (source is not None or not _is_builtin_shell(definition) or definition.execution_target == "remote"
                or not definition.requires_approval or not self._is_tool_allowed("run_command")
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
            return None
        shell = definition.handler.__self__
        return contract_digest({
            "shell": 1, "platform": os.name, "timeout": shell.timeout, "pipefail": shell.pipefail,
            "foreground": shell.managed_foreground, "detach_after_seconds": shell.detach_after_seconds,
            "blocked_commands": shell.blocked_commands,
            **({"workspace_shell": shell.workspace_shell.pin(Path.cwd())} if shell.workspace_shell is not None else {}),
        })

    def _job_wait_eligible(self, definition, source, receipts):
        if (
            definition is None or definition.name not in JOB_WAIT_TOOLS or source is not None
            or definition.requires_approval or not definition.idempotent
            or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
        ):
            return False
        jobs = _recorded_job_store(definition, receipts, definition.name)
        recorded_store = receipts.journal.path.parent / "process-jobs" / receipts.journal.path.name
        return jobs is not None and jobs.journal.path == recorded_store

    async def _run_tool_step(
        self, calls, entries, *, receipts, step, moderation_reason, swarm_retry, question_prompt,
        advertised_names, tools_executed, pending_approvals, native_read_advice_version=None,
        verifier_preflight=False, recover_worktree_calls=False,
    ):
        async def invoke(group, executed, pending):
            options = {"advertised_names": advertised_names, "tools_executed": executed, "pending_approvals": pending}
            if receipts:
                return [
                    await self._recorded_call(
                        receipts, step, call, entries, moderation_reason,
                        swarm_retry=swarm_retry, question_prompt=question_prompt,
                        native_read_advice_version=native_read_advice_version, verifier_preflight=verifier_preflight,
                        **options,
                    )
                    for call in group
                ]
            if moderation_reason is not None:
                return await self._moderation_blocked_round(group, moderation_reason)
            return await self._execute_tool_round(group, entries, **options)

        prefix = receipts.worktree_edit_recovery_prefix(step, require_latest=False) if recover_worktree_calls else None
        if prefix is not None and prefix < len(calls):
            # Reconcile the last started edit before admitting any remaining calls.
            results = await invoke(calls[:prefix], tools_executed, pending_approvals)
            await asyncio.to_thread(
                self._verify_worktree_remainder, receipts, step, calls, results, prefix, entries, advertised_names,
            )
            results.extend(await invoke(calls[prefix:], tools_executed, pending_approvals))
            return results

        if (
            not self.coding_loop or len(calls) < 2 or moderation_reason is not None
            or (receipts and not receipts.repeatable_file_reads)
        ):
            return await invoke(calls, tools_executed, pending_approvals)

        def eligible(call):
            name = call["name"]
            # The batch reader already uses the four local read slots itself.
            if name == "read_file_ranges":
                return False
            if not self._is_tool_allowed(name) or (advertised_names is not None and name not in advertised_names):
                return False
            if receipts:
                key = receipts.call_key(step, call["id"])
                effect = receipts.effects.get(key)
                if effect and key not in receipts.results and not (effect.get("proof") or {}).get("local_read"):
                    return False
            return self._local_read_eligible(*self._resolve_tool(name, entries), receipts=receipts)

        results = []
        for parallel, group in groupby(calls, eligible):
            members = list(group)
            if parallel and len(members) > 1:
                completed = await self._run_parallel_reads(members, invoke)
                for rows, executed, pending in completed:
                    results.extend(rows)
                    tools_executed.extend(executed)
                    pending_approvals.extend(pending)
            else:
                results.extend(await invoke(members, tools_executed, pending_approvals))
        return results

    @staticmethod
    async def _run_parallel_reads(calls, invoke):
        """Commit each finished read promptly while returning feedback in proposal order."""
        work = iter(enumerate(calls))
        results = [None] * len(calls)
        pause = None

        async def read():
            nonlocal pause
            for index, call in work:
                if pause is not None:
                    return
                executed, pending = [], []
                try:
                    rows = await invoke([call], executed, pending)
                except HeadlessPauseQueued as exc:
                    pause = exc
                    return
                results[index] = rows, executed, pending

        tasks = [asyncio.create_task(read()) for _ in range(min(_PARALLEL_FILE_READ_LIMIT, len(calls)))]
        try:
            await asyncio.gather(*tasks)
            if pause is not None:
                raise pause
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return results

    async def _recorded_call(
        self,
        receipts: CodingReceipts,
        step: int,
        call: dict[str, Any],
        tool_entries: list,
        moderation_reason: str | None,
        *,
        advertised_names: set[str] | None,
        tools_executed: list,
        pending_approvals: list,
        swarm_retry: tuple[str, dict[str, Any]] | None = None,
        question_prompt=None,
        native_read_advice_version=None,
        verifier_preflight=False,
    ) -> dict[str, Any]:
        call_id = call["id"]
        key = receipts.call_key(step, call_id)
        if key in receipts.results:
            saved = receipts.results[key]
            if saved["executed"]:
                tools_executed.append(saved["result"])
            if saved["pending"]:
                pending_approvals.append(saved["pending"])
            if self._recorder and {"shell_completion", "mcp_owner_result", "shell_owner_result"} & saved.keys():
                self._recorder.receipt("effect.reconciled", receipts.result_sequences[key])
            if details := shell_activity_details(call["name"], saved["result"]):
                status = "success" if tool_outcome_ok(call["name"], saved["result"]) else "error"
                await self._emit_tool_activity(call["name"], details, status)
            return saved["result"]

        if receipts.opened.get("headless_pause") and key in receipts.effects:
            await asyncio.to_thread(require_effect_continuation, receipts)

        executed: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        provider_usage = []
        observed_activity: list[tuple[ObservedToolArguments, str]] = []
        post_tool = []
        staged_page_reads: list[str] = []
        paired_whole_file_reads: dict[str, dict] = {}
        recorder = self._recorder
        ref = None
        definition, source = self._resolve_tool(call["name"], tool_entries)
        recovered_council = (type(source) is LocalCouncilConsult and isinstance(receipts, CodingReceipts)
                             and (source.recovery_only or not receipts.interactive))
        if recorder:
            binding = {}
            if receipts.step_scoped and step in receipts.step_sequences:
                position = next((i for i, proposal in enumerate(receipts.steps[step]["calls"], 1)
                                 if proposal["id"] == call_id), None)
                if position is not None:
                    binding = {"step": step, "proposal_sequence": receipts.step_sequences[step], "invocation": position}
            catalog = self._trace_catalog(call["name"], definition, advertised_names)
            ref = recorder.propose(call["name"], catalog=catalog, **binding)
        from wairu.plugins.swarm import NestedReviewSource

        program = None
        if receipts.program_profile:
            from wairu.sessions.coding_program import CodingProgram

            if type(source) is CodingProgram:
                program = source
        edit_request = receipts.requests.get(key)
        edit_decision = receipts.approvals.get(key, {})
        edit_review = edit_request or (edit_decision if edit_decision.get("approved") is True else None)
        invalid_replacement = None
        stale_targets = None
        if (edit_review is not None and (edit_review.get("file") or edit_review.get("files"))
                and key not in receipts.effects and source is None):
            invalid_replacement = _ambiguous_reviewed_replacement(definition, call, edit_review)
            if invalid_replacement is None:
                stale_targets = await asyncio.to_thread(_stale_edit_targets, definition, call, edit_review)
        invalidated = invalid_replacement is not None or stale_targets is not None
        if invalid_replacement is not None:
            # The old offer showed an inferred deletion. Close it under the
            # original tool call so the model can propose a new, exact edit.
            result = {
                "tool_name": call["name"], "call_id": call_id,
                **(_reviewed_tool_denial(edit_decision) if edit_decision.get("approved") is False
                   else tool_failure("invalid_args", invalid_replacement)),
            }
        elif stale_targets is not None:
            feedback = await self._focused_review_feedback(
                tool_entries, receipts, step, call, definition, edit_review, stale_targets,
            )
            if stale_targets:
                from wairu.sessions.session_redaction import redact_known_secrets

                stale_targets = tuple(redact_known_secrets(path) for path in stale_targets)
                paths = json.dumps(stale_targets, ensure_ascii=True)
                message = (f"Could not confirm the reviewed versions for {paths}. The patch was blocked before dispatch. "
                           "Re-read those paths and propose a new edit.")
            else:
                message = "The reviewed file changed. Re-read the affected files and propose a new edit."
            result = {
                "tool_name": call["name"], "call_id": call_id,
                **(feedback or tool_failure("stale_target", message)),
            }
        elif program and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ()):
            if moderation_reason is not None:
                if key in receipts.effects:
                    raise UnsettledTurn("policy_blocked", "Current moderation blocks the recorded program")
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                from wairu.sessions.coding_program import execute_coding_program

                if receipts.budget_id:
                    await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)

                async def approve(tool, arguments, preview, approval_id):
                    return await self._request_approval(
                        tool, arguments,
                        ApprovalContext(tool.name, str(tool.risk_level), preview, workflow_approval=approval_id),
                    )

                ok, payload, error = await execute_coding_program(
                    receipts, step, call, program, definition,
                    None if receipts.headless_program else approve, self._is_tool_allowed,
                )
                result = {"tool_name": call["name"], "call_id": call_id, "success": ok, "result": payload}
                if error is not None:
                    result["error"] = error
                if payload is not None:
                    executed.append(result)
        elif (
            receipts.planning and call["name"] == "submit_plan" and call["name"] in (advertised_names or ())
            and moderation_reason is None
        ):
            from wairu.sessions.session_plans import plan_proposal_tool, record_plan_proposal

            if definition is not plan_proposal_tool(receipts.session_profile):
                raise UnsettledTurn("contract_changed", "The plan proposal handler changed")
            if receipts.budget_id:
                await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
            try:
                result = await record_plan_proposal(receipts, step, call)
            except JournalConflict as exc:
                raise UnsettledTurn("plan_changed", str(exc)) from exc
            except ValueError as exc:
                result = {"tool_name": call["name"], "call_id": call_id, "success": False, "result": None, "error": str(exc)}
            else:
                executed.append(result)
        elif (
            receipts.interactive and (lead_version := receipts.opened.get("swarm_scope", {}).get("task_proposals"))
            and source is None and any(definition is tool for tool in lead_tools(lead_version))
            and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ())
        ):
            if moderation_reason is not None:
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                if receipts.budget_id:
                    await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                try:
                    result = await record_lead_call(receipts, step, call, definition)
                except ValueError as exc:
                    result = {"tool_name": call["name"], "call_id": call_id, "success": False,
                              "result": None, "error": str(exc)}
                else:
                    executed.append(result)
        elif (isinstance(receipts, CodingReceipts) and receipts.task_policy is not None
              and call["name"] in {"todo_read", "todo_write"}
              and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ())):
            from wairu.sessions.session_tasks import TASK_READ, TASK_WRITE, record_task_call

            expected = TASK_READ if call["name"] == TASK_READ.name else TASK_WRITE
            if source is not None or definition is not expected:
                raise UnsettledTurn("contract_changed", "The admitted native task handler changed")
            if moderation_reason is not None:
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                if receipts.budget_id:
                    await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                try:
                    result = await record_task_call(receipts, step, call, definition)
                except (CancellationQueued, HeadlessPauseQueued):
                    raise
                except ValueError as exc:
                    result = {"tool_name": call["name"], "call_id": call_id, "success": False,
                              "result": None, "error": str(exc)}
                else:
                    executed.append(result)
        elif any(definition is tool for tool in (QUESTION_TOOL, QUESTION_FORM_TOOL, BACKGROUND_QUESTION_TOOL)) and (
            self._is_tool_allowed(call["name"])
        ) and (
            advertised_names is None or call["name"] in advertised_names
        ):
            if moderation_reason is not None:
                if key in receipts.questions:
                    raise UnsettledTurn("policy_blocked", "Current moderation blocks the recorded question")
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                result = {"tool_name": call["name"], "call_id": call_id}
                try:
                    spec = question_spec(call["arguments"], form=definition is QUESTION_FORM_TOOL,
                                         background=definition is BACKGROUND_QUESTION_TOOL)
                except ValueError as exc:
                    result.update(success=False, result=None, error=str(exc))
                else:
                    if receipts.budget_id:
                        await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                    payload = await wait_for_question(receipts, step, call, spec, question_prompt)
                    result.update(success=True, result=payload)
                    executed.append(result)
        elif isinstance(receipts, RecordedWorkerTurn) and type(source) is NestedReviewSource:
            if (
                not self._is_tool_allowed(call["name"]) or call["name"] not in (advertised_names or ())
                or moderation_reason is not None or definition.requires_approval
                or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
            ):
                raise UnsettledTurn("contract_changed", "Nested reviews require their admitted execution policy")
            await self._emit_tool_activity(call["name"], call["arguments"], "start")
            try:
                payload = await source.run_recorded(receipts, step, call)
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            except asyncio.CancelledError as exc:
                # A nested task group can lose the outer task's cancellation marker.
                if exc.args != (MEMBER_STOP,) and await asyncio.to_thread(receipts.worker.stop_requested):
                    raise asyncio.CancelledError(MEMBER_STOP) from None
                raise
            except UnsettledTurn:
                raise
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise UnsettledTurn("swarm_pending", "Could not verify the recorded nested review") from exc
            await self._emit_tool_activity(call["name"], call["arguments"], "success" if payload.get("ok") else "error")
            result = {"tool_name": call["name"], "call_id": call_id, "success": True, "result": payload}
            executed.append(result)
        elif (
            isinstance(receipts, RecordedWorkerTurn) and receipts.worker.task_board
            and source is None and any(definition is tool for tool in BOARD_TOOLS)
            and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ())
        ):
            if moderation_reason is not None:
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                try:
                    result = await record_board_call(receipts, step, call, definition)
                except StopBeforeDispatch:
                    raise asyncio.CancelledError(MEMBER_STOP) from None
                except ValueError as exc:
                    result = {"tool_name": call["name"], "call_id": call_id, "success": False,
                              "result": None, "error": str(exc)}
                else:
                    executed.append(result)
        elif (
            isinstance(receipts, RecordedWorkerTurn) and receipts.worker.peer_effects
            and isinstance(source, PeerMessenger) and moderation_reason is None
            and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ())
        ):
            if getattr(definition, "requires_approval", False) or (
                self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)
            ):
                raise UnsettledTurn("contract_changed", "Guarded peer tools require their admitted execution policy")
            result = await self._recorded_peer_call(receipts, step, call, source)
            executed.append(result)
        elif (
            isinstance(receipts, RecordedWorkerTurn) and source is None and (
                definition is FINDING_TOOL or definition is FINDING_INBOX or definition is PLAN_FINDINGS
                or any(definition is tool for tool in survey_tools(receipts.worker))
            )
            and self._is_tool_allowed(call["name"]) and call["name"] in (advertised_names or ())
        ):
            if moderation_reason is not None:
                (result,) = await self._moderation_blocked_round([call], moderation_reason)
            else:
                await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                try:
                    if definition is FINDING_TOOL:
                        result = await file_finding(receipts, step, call)
                    elif definition is FINDING_INBOX:
                        result = await read_inbox(receipts, step, call)
                    elif definition is PLAN_FINDINGS:
                        result = await read_plan_findings(receipts, step, call)
                    else:
                        result = await record_survey_call(receipts, step, call, definition)
                except StopBeforeDispatch:
                    raise asyncio.CancelledError(MEMBER_STOP) from None
                except ValueError as exc:
                    result = {"tool_name": call["name"], "call_id": call_id, "success": False,
                              "result": None, "error": str(exc)}
                else:
                    executed.append(result)
        elif (read_proof := (receipts.effects.get(key) or {}).get("proof") or {}) and (
            read_proof.get("local_read") is True
            or {"job_wait_until", "local_code_search", "local_whole_file_read"} & read_proof.keys()
        ):
            if "local_code_search" in read_proof:
                trusted_read = source is None and definition is not None and _is_builtin_code_tool(definition, "search_code")
            elif "local_whole_file_read" in read_proof:
                trusted_read = _is_repeatable_whole_file_reader(definition, source) and (
                    self._tool_catalog_permission is None or self._tool_catalog_permission(definition)
                )
            elif "job_wait_until" in read_proof:
                trusted_read = self._job_wait_eligible(definition, source, receipts)
            else:
                trusted_read = self._local_read_eligible(definition, source, receipts)
            if (
                moderation_reason is not None or not self._is_tool_allowed(call["name"])
                or call["name"] not in (advertised_names or ()) or not trusted_read
            ):
                raise UnsettledTurn("contract_changed", f"Current policy blocks repeating {call['name']}")
            if receipts.interactive or isinstance(receipts, RecordedWorkerTurn):
                from wairu.sessions.turn_cancellation import require_no_cancel

                def check_cancel():
                    with receipts.journal.transaction() as db:
                        if isinstance(receipts, RecordedWorkerTurn):
                            receipts.worker.require_current(db)
                        else:
                            require_no_cancel(db, receipts.workspace, receipts.id, "effect.started")

                try:
                    await asyncio.to_thread(check_cancel)
                except StopBeforeDispatch:
                    raise asyncio.CancelledError(MEMBER_STOP) from None
            (result,) = await self._execute_tool_round(
                [call], tool_entries, advertised_names=advertised_names, tools_executed=executed,
                pending_approvals=pending, receipts=receipts, step=step, trace_ref=ref, repeat_read=read_proof,
                post_tool=post_tool,
            )
        elif key in receipts.effects and "research_job" in (receipts.effects[key].get("proof") or {}):
            bound = bind_research_job(definition, source, call)
            if (bound is None or bound[1] != receipts.effects[key]["proof"] or moderation_reason is not None
                    or not self._is_tool_allowed(call["name"]) or call["name"] not in (advertised_names or ())
                    or (self._tool_catalog_permission is not None and not self._tool_catalog_permission(definition))
                    or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("outcome_unknown", "The saved research job's store or tool grant changed")
            web, _ = bound
            from wairu.sessions.turn_cancellation import require_no_cancel

            def check_research_cancel():
                with receipts.journal.transaction() as db:
                    if isinstance(receipts, RecordedWorkerTurn):
                        receipts.worker.require_current(db)
                    elif receipts.interactive:
                        require_no_cancel(db, receipts.workspace, receipts.id, "effect.started")

            try:
                await asyncio.to_thread(check_research_cancel)
            except StopBeforeDispatch:
                raise asyncio.CancelledError(MEMBER_STOP) from None
            progress = await web.recover_recorded_job(call["name"], call["arguments"])
            recovery = RESEARCH_CLAIM_RECOVERED if call["name"] == "research_claim" else RESEARCH_JOB_RECOVERED
            result = {"tool_name": call["name"], "call_id": call_id, "success": True, "result": progress,
                      "recovery": recovery}
            executed.append(result)
        elif key in receipts.effects:
            from wairu.plugins.swarm import LocalSwarm

            proof = receipts.effects[key].get("proof") or {}
            if "mcp_contract" in proof or isinstance(source, MCPToolSource):
                raise _unconfirmed_mcp_tool(call["name"])
            swarm = proof.get("swarm")
            private_council = proof.get("private_council")
            if (
                moderation_reason
                or (source is not None and not (swarm and type(source) is LocalSwarm)
                    and not (private_council and type(source) is LocalCouncilConsult))
                or not self._is_tool_allowed(call["name"])
                or call["name"] not in (advertised_names or set())
            ):
                raise UnsettledTurn("outcome_unknown", "Current policy blocks reconciliation")
            if participant := proof.get("participant_consult"):
                from wairu.sessions.participant_consult import bound_participant_consult, call_participant

                if not bound_participant_consult(definition, source) or self._participant_check is None:
                    raise UnsettledTurn("contract_changed", "The recorded participant consultation is unavailable here.")
                if receipts.budget_id:
                    await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                result = {"tool_name": call["name"], "call_id": call_id, **await call_participant(
                    receipts, self._llmcore, step, call, participant, self._participant_check,
                    on_discussion=self._on_provider_wait,
                )}
                if self._recorder:
                    self._recorder.receipt("effect.reconciled", receipts.effect_sequences[key])
            elif private_council:
                if type(source) is not LocalCouncilConsult or source.activation_id != private_council["activation"]:
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks private Council recovery")
                result = {"tool_name": call["name"], "call_id": call_id,
                          **await self._recorded_private_council_call(receipts, step, call, private_council)}
                if self._recorder:
                    self._recorder.receipt("effect.reconciled", receipts.effect_sequences[key])
            elif swarm and type(source) is LocalSwarm:
                options = swarm_retry[1] if swarm_retry and swarm_retry[0] == swarm["batch"] else None
                result = {"tool_name": call["name"], "call_id": call_id,
                          **await self._recorded_swarm_call(source, receipts, call, swarm, retry=options)}
                if self._recorder:
                    self._recorder.receipt("effect.reconciled", receipts.effect_sequences[key])
            elif "managed_job" in proof:
                scope = _recorded_managed_scope(definition, receipts)
                if scope is None or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)):
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks managed job recovery")
                operation = recorded_job_id(receipts.id, step, call_id)
                try:
                    admitted = await scope.launch(
                        operation, call["arguments"], receipts.approvals[key]["managed_job"], recover=True,
                    )
                except (ValueError, OSError) as exc:
                    raise UnsettledTurn("outcome_unknown", f"Could not verify the original Docker job {operation}") from exc
                result = {
                    "tool_name": call["name"], "call_id": call_id, "success": True,
                    "result": admitted, "recovery": MANAGED_ADOPTED,
                }
            elif "swarm_message" in proof:
                jobs = _recorded_swarm_job_store(definition, receipts, self._hooks)
                if jobs is None or call["name"] != STEER_SWARM:
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks reviewer instruction recovery")
                execution = await self._send_recorded_swarm_instruction(receipts, step, call, jobs)
                result = {"tool_name": call["name"], "call_id": call_id, **execution}
            elif job_id := proof.get("process_job"):
                jobs = _recorded_job_store(definition, receipts, call["name"])
                if jobs is None or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)):
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks background job reconciliation")
                try:
                    if call["name"] in SWARM_JOB_START_TOOLS:
                        from wairu.sessions.swarm_job_launch import read_review_launch

                        launch = read_review_launch(receipts, step, call, receipts.approvals[key].get("swarm_job"))
                        admitted = await asyncio.to_thread(launch.start, jobs, credential_check=self._detached_review_check)
                    else:
                        admitted = await asyncio.to_thread(
                            jobs.admission, job_id, command_digest=proof.get("command_sha256"),
                            terminal=call["name"] == START_TERMINAL,
                        )
                except DetachedReviewCredentialsError as exc:
                    raise UnsettledTurn("background_review_credentials", str(exc)) from None
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise UnsettledTurn("outcome_unknown", "Could not verify admission of the background command") from exc
                result = {"tool_name": call["name"], "call_id": call_id, "success": True, "result": admitted}
                if call["name"] == START_TERMINAL:
                    result["recovery"] = TERMINAL_ADOPTED
                elif call["name"] in SWARM_JOB_START_TOOLS:
                    result["recovery"] = SWARM_REVIEW_RECONCILED
                elif self._recorder:
                    self._recorder.receipt("effect.reconciled", receipts.effect_sequences[key])
            elif "terminal_control" in proof:
                jobs = _recorded_job_store(definition, receipts, call["name"])
                if jobs is None or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)):
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks terminal dispatch recovery")
                try:
                    acknowledged = await asyncio.to_thread(jobs.terminal_dispatch_acknowledged, proof)
                except (ValueError, OSError, sqlite3.Error):
                    acknowledged = False
                if not acknowledged:
                    raise UnsettledTurn("outcome_unknown", "Terminal input or signal may already have been delivered")
                result = {"tool_name": call["name"], "call_id": call_id, "success": True,
                          "result": terminal_control_result(call), "recovery": TERMINAL_CONTROL_ADOPTED}
            elif call["name"] in TERMINAL_CONTROL_TOOLS and _native_job_plugin(definition, call["name"]):
                raise UnsettledTurn("outcome_unknown", "Terminal input or signal may already have been delivered")
            elif job_id := proof.get("foreground_job"):
                foreground = self._foreground_binding(definition, receipts, step, call, recover=True)
                if foreground is None or foreground.job_id != job_id:
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks foreground job reconciliation")
                from wairu.sessions.turn_cancellation import require_no_cancel

                def check_cancel():
                    with receipts.journal.transaction() as db:
                        require_no_cancel(db, receipts.workspace, receipts.id, "effect.started")

                await asyncio.to_thread(check_cancel)
                command = call["arguments"]["command"]
                shell = definition.handler.__self__
                has_tool_hooks = self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)
                can_supervise = shell.managed_foreground or self._can_supervise_verifier(receipts, step, call, shell)
                try:
                    grant = receipts.approvals.get(key, {}).get("shell_grant")
                    await foreground.recover(
                        # An admitted job carries its earlier guard verdict. Starting a
                        # queued supervisor again is disabled under tool-hook policy.
                        command, allow_launch=not has_tool_hooks and can_supervise and not any(
                            pattern in command for pattern in shell.blocked_commands
                        ) and (grant is None or grant["profile"] == self.remembered_shell_profile(definition, source)),
                        before_launch=(partial(require_current_shell_grant, workspace=receipts.workspace,
                                               parent=receipts.parent, grant=grant) if grant else None),
                    )
                except (CancellationQueued, HeadlessPauseQueued):
                    raise
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise UnsettledTurn("outcome_unknown", f"Could not recover foreground job {job_id}. {exc}") from exc
                payload = await self._collect_foreground(foreground, step, call_id, receipts.effect_sequences[key])
                payload = await self._settled_shell_feedback(receipts, shell, call["arguments"], payload,
                                                              step=step, call_id=call_id)
                result = {"tool_name": call["name"], "call_id": call_id,
                          **self._with_shell_outputs({"success": True, "result": payload})}
                if self._recorder:
                    self._recorder.receipt("effect.reconciled", receipts.effect_sequences[key])
            elif offer := proof.get("editor_handoff"):
                if receipts.budget_id:
                    await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                result = await self._confirm_editor_handoff(receipts, step, call, definition, offer)
            elif patch_proof := proof.get("patch_files"):
                patch = bound_patch(definition)
                checkout = receipts.worker.checkout if isinstance(receipts, RecordedWorkerTurn) else None
                if patch is None or patch.worker_checkout is not checkout or not receipts.allows_patch_targets(patch_proof["files"]):
                    raise UnsettledTurn("outcome_unknown", "Current policy blocks patch recovery")
                try:
                    observed = await asyncio.to_thread(patch.recover, patch_proof, receipts.journal)
                except CoordinatorBusy as exc:
                    raise UnsettledTurn("outcome_unknown", "Retry when the workspace patch operation finishes") from exc
                except (OSError, ValueError, sqlite3.Error) as exc:
                    raise UnsettledTurn("outcome_unknown", f"Could not verify patch publication. {exc}") from exc
                result = {"tool_name": PATCH_FILES, "call_id": call_id, "success": True, "result": observed,
                          "recovery": PATCH_OBSERVED}
            else:
                publication = None
                if proof and proof.get("publication"):
                    from wairu.sessions.file_publication import FilePublication
                    from wairu.sessions.patch_undo import single_edit_undo_token

                    token = single_edit_undo_token(receipts.id, step, call_id)
                    publication = FilePublication(receipts.journal, receipts.workspace, receipts.id, token, proof)
                result = await asyncio.to_thread(
                    reconcile_edit, call, definition, proof, publication=publication,
                    require_confirmed_publication=isinstance(receipts, RecordedWorkerTurn),
                )
            executed.append(result)
        elif moderation_reason is not None:
            (result,) = await self._moderation_blocked_round([call], moderation_reason)
        elif recovered_council and (
            (approval_at := receipts.private_council_approval_cursor(step, call)) is not None
            or receipts.private_council_review_request(step, call) is not None
        ):
            scope = receipts.opened["private_council_scope"]
            if (source.activation_id != scope["activation"] or not self._is_tool_allowed(call["name"])
                    or call["name"] not in (advertised_names or ())
                    or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                raise UnsettledTurn("contract_changed", "Current policy blocks the saved private Council approval")
            if receipts.budget_id:
                await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
            result = await self._recover_private_council_approval(
                receipts, step, call, definition, source, ref, approval_at,
            )
            if result["success"] or key in receipts.effects:
                executed.append(result)
        else:
            with capture_provider_tool_usage(call["name"]) as provider_usage:
                (result,) = await self._execute_tool_round(
                    [call],
                    tool_entries,
                    advertised_names=advertised_names,
                    tools_executed=executed,
                    pending_approvals=pending,
                    receipts=receipts,
                    step=step,
                    trace_ref=ref,
                    observed_activity=observed_activity,
                    post_tool=post_tool,
                    native_read_advice_version=native_read_advice_version,
                    verifier_preflight=verifier_preflight,
                    staged_page_reads=staged_page_reads,
                    paired_whole_file_reads=paired_whole_file_reads,
                )
        instruction_target = {}
        if receipts.tracks_file_instructions and executed and tool_outcome_ok(call["name"], result):
            definition, source = self._resolve_tool(call["name"], tool_entries)
            if _instruction_file_tool(definition, source):
                payload = result["result"]
                if isinstance(payload, dict) and isinstance(path := payload.get("path"), str):
                    instruction_target = {"file_instruction_target": path}
        if key not in receipts.results:
            body = {
                "result": result,
                "executed": bool(executed),
                "pending": pending[0] if pending else None,
                **({"provider_tool_usage": {"version": 1, "calls": provider_usage}}
                   if provider_usage and receipts.step_scoped else {}),
                **instruction_target,
            }
            if (call["name"] == FIND_TOOLS and isinstance(receipts, RecordedWorkerTurn)
                    and receipts.opened.get("tool_schema_budget") and executed and result.get("success") is True):
                definition, source = self._resolve_tool(FIND_TOOLS, tool_entries)
                if is_deferred_tool_search(definition, source):
                    body["deferred_tool_search"] = True
            required = receipts.opened.get("required_check")
            if required is not None and step in receipts.checkpoints:
                required = receipts.checkpoint_command(step)
            recover_command = saved_commands_enabled(receipts.coding_rolling_policy)
            command = call["arguments"].get("command")
            readiness_probe = command is not None and any(
                row.get("ready_after") == command for row in receipts.opened.get("checkpoints", ())
            )
            proof = receipts.effects.get(key, {}).get("proof") or {}
            foreground_job = proof.get("foreground_job")
            if ((recover_command or readiness_probe or (required is not None and command == required))
                    and call["name"] == "run_command" and result.get("success") is True and foreground_job):
                from wairu.sessions.foreground_jobs import FOREGROUND_EXIT_STATES

                status = result["result"].get("status")
                if status in FOREGROUND_EXIT_STATES:
                    body["shell_completion"] = receipts.effect_sequences[key]
                    if recover_command and shell_receipt_allowed(self._llmcore, call["arguments"]["command"], result):
                        body["local_shell_workspace"] = receipts.workspace
                    jobs = ProcessJobs(receipts.journal, receipts.workspace, receipts.parent or f"headless-{receipts.id}")
                    edit_digest = proof.get("verifier_edit_plan_sha256")
                    spec_digest = proof.get("spec_verifier_item_sha256")
                    try:
                        settled_job = await asyncio.to_thread(
                            jobs.foreground, foreground_job, receipts.id, verifier_edit_plan_sha256=edit_digest,
                            spec_verifier_item_sha256=spec_digest,
                        )
                        if settled_job["state"] != status:
                            raise ValueError("The foreground job's terminal state differs from its saved result")
                    except (ValueError, OSError, sqlite3.Error) as exc:
                        if edit_digest is not None or spec_digest is not None:
                            raise UnsettledTurn("outcome_unknown", "Could not verify the original shell's input observations") from exc
                    else:
                        if (usage := settled_job.get("resource_usage")) is not None:
                            body["resource_usage"] = usage
                        if edit_digest is not None:
                            body["supervisor_edit_inputs"] = settled_job["verifier_edit_inputs"]
                        if spec_digest is not None:
                            from wairu.spec_verification import valid_supervised_spec_observations

                            observed = settled_job["spec_verifier_observations"]
                            if not valid_supervised_spec_observations(observed, spec_digest):
                                raise UnsettledTurn("outcome_unknown", "The spec verifier observations differ from its recorded scope")
                            body["spec_verifier_item_sha256"] = spec_digest
                            body["spec_check_inputs"] = observed["inputs"]
                            if observed["tasks_sha256"] is not None:
                                body["spec_tasks_sha256"] = observed["tasks_sha256"]
            if call_id in staged_page_reads or call_id in paired_whole_file_reads:
                if call_id in staged_page_reads:
                    await receipts.add_call("tool.result", step, call_id, paired_page_read=True, **body)
                else:
                    await receipts.settle_whole_file_read(step, call, paired_whole_file_reads[call_id], body)
                if recorder:
                    recorder.tool_event(
                        "effect.started", ref, journal_seq=receipts.effect_sequences[key], step=step,
                        tool=call["name"], proposal_sequence=receipts.step_sequences[step],
                    )
            else:
                try:
                    await receipts.add_call("tool.result", step, call_id, **body)
                except JournalConflict:
                    if not invalidated or edit_request is None or not await receipts.adopt_approval_decision(edit_request):
                        raise
                    if (decision := receipts.approvals[key])["approved"] is False:
                        result = {"tool_name": call["name"], "call_id": call_id, **_reviewed_tool_denial(decision)}
                        body["result"] = result
                    await receipts.add_call("tool.result", step, call_id, **body)
        if invalidated:
            if recorder:
                recorder.tool_event("call.blocked", ref)
            error_code = receipts.results[key]["result"].get("error_code")
            activity = {"error_code": error_code}
            if stale_targets is not None:
                activity["stale_targets"] = stale_targets
            await self._emit_tool_activity(call["name"], activity, "denied" if error_code == "denied" else "error")
        saved_result = receipts.results[key]
        if observed_activity:
            (activity, status), = observed_activity
            activity.result_sequence = receipts.result_sequences[key]
            activity.turn_id = receipts.id
            await self._emit_tool_activity(call["name"], activity, status)
        elif details := shell_activity_details(call["name"], saved_result["result"]):
            status = "success" if tool_outcome_ok(call["name"], saved_result["result"]) else "error"
            await self._emit_tool_activity(call["name"], details, status)
        from wairu.sessions.file_publication import PUBLICATION_FAILURES

        reconciled = saved_result["result"].get("recovery") in (
            "post_image_observed", *PUBLICATION_FAILURES, PATCH_OBSERVED, TERMINAL_ADOPTED, TERMINAL_CONTROL_ADOPTED,
            MANAGED_ADOPTED, SWARM_REVIEW_RECONCILED, RESEARCH_JOB_RECOVERED, RESEARCH_CLAIM_RECOVERED,
        )
        hook = await self._run_tool_hook(
            receipts, step, call_id, "post_tool", observe_post_tool_hook, *post_tool[0],
        ) if post_tool else None
        if recorder and ref is not None and saved_result["executed"] is True and saved_result["pending"] is None:
            link = {}
            if receipts.step_scoped and not reconciled:
                link = {
                    "journal_seq": receipts.result_sequences[key], "step": step, "tool": call["name"],
                    "proposal_sequence": receipts.step_sequences[step],
                    "effect_sequence": receipts.effect_sequences.get(key),
                    "approval_sequence": receipts.approval_sequences.get(key),
                }
            recorder.tool_event(
                "effect.succeeded" if tool_effect_ok(call["name"], saved_result["result"]) else "effect.failed", ref, **link,
                **({"hook": hook.trace_fields("post_tool")} if hook is not None else {}),
            )
        # A recovered result has one authoritative link to its journal row.
        if recorder and reconciled:
            recorder.receipt("effect.reconciled", receipts.result_sequences[key])
        tools_executed.extend(executed)
        pending_approvals.extend(pending)
        return result

    async def _send_recorded_swarm_instruction(self, receipts, step, call, jobs):
        from wairu.sessions.swarm_job_control import send_approved_steering

        decision = receipts.approvals[receipts.call_key(step, call["id"])]
        try:
            accepted = await asyncio.to_thread(
                send_approved_steering, receipts, step, call, decision["swarm_message"], jobs, self._llmcore,
            )
        except ValueError as exc:
            return tool_failure("stale_target", str(exc))
        except (OSError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", "Could not verify the reviewer inbox admission") from exc
        return {"success": True, "result": accepted}

    async def _recover_private_council_approval(self, receipts, step, call, definition, source, ref, approval_at):
        name, call_id = call["name"], call["id"]
        key = receipts.call_key(step, call_id)
        result = {"tool_name": name, "call_id": call_id}
        launch = None
        request = receipts.private_council_review_request(step, call)
        recorded_review = request.get("review_arguments") if request is not None else None
        if approval_at is None or recorded_review is not None:
            review = source.review_arguments(call["arguments"], saved=True)
            if recorded_review is not None and recorded_review != review:
                raise UnsettledTurn("approval_changed", "The saved private Council review changed")
        if approval_at is None:
            context = ApprovalContext(name, definition.risk_level, recorded_review=True, review_arguments=review)
            if self._recorder:
                self._recorder.tool_event("approval.requested", ref)
            approved = await receipts.interactive_approval(
                call, step, None, lambda: self._request_approval(definition, call["arguments"], context),
                context=context, review_arguments=recorded_review,
            )
            if self._recorder:
                self._recorder.tool_event(
                    "approval.granted" if approved else "approval.denied", ref,
                    journal_seq=receipts.approval_sequences[key], step=step, tool=name,
                    proposal_sequence=receipts.step_sequences[step],
                )
            if not approved:
                reason = receipts.approvals[key].get("denial_reason")
                await self._emit_tool_activity(name, call["arguments"], "denied")
                return {**result, **tool_failure("denied", OPERATOR_DENIED_ERROR),
                        **({"denial_reason": reason} if reason is not None else {})}
            approval_at = receipts.private_council_approval_cursor(step, call)
            if approval_at is None:
                raise UnsettledTurn("approval_changed", "The saved private Council approval could not be verified")
            launch = self._launch_recovered_council
        effect = council_effect(receipts, step, call)
        await receipts.add_call(
            "effect.started", step, call_id, call_id=call_id, proof={"private_council": effect},
            private_council_approval_at=approval_at,
        )
        if self._recorder:
            self._recorder.tool_event("effect.started", ref, journal_seq=receipts.effect_sequences[key], step=step,
                                      tool=name, proposal_sequence=receipts.step_sequences[step], approval_sequence=approval_at)
        return {**result, **await self._recorded_private_council_call(receipts, step, call, effect, launch=launch)}

    async def _recorded_private_council_call(self, receipts, step, call, effect, *, source=None, launch=None):
        async def observe():
            try:
                return await asyncio.to_thread(recorded_council_result, receipts, step, call, effect)
            except (ValueError, OSError, sqlite3.Error) as exc:
                raise UnsettledTurn("outcome_unknown", "Could not verify the recorded private Council") from exc

        state, payload = await observe()
        if state == "unopened" and source is not None:
            outcome = await _run_tool_invocation(
                lambda: source.execute(call["name"], call["arguments"], effect=effect), call["name"],
            )
            state, payload = await observe()
            if state == "unopened" and not outcome["success"]:
                return outcome
        elif state == "unopened" and launch is not None:
            name, arguments = call["name"], call["arguments"]
            await self._emit_tool_activity(name, arguments, "start")
            try:
                await _run_tool_invocation(lambda: launch(receipts, effect), name)
                state, payload = await observe()
            finally:
                await self._emit_tool_activity(name, arguments, "success" if state == "delivered" else "error")
        if state == "delivered":
            return {"success": True, "result": payload}
        if state == "withheld":
            return tool_failure("denied", "The private Council admission closed before delivery.")
        child = effect["child"]
        can_resume = state == "open" or "launch" in receipts.opened["private_council_scope"]
        if not receipts.interactive:
            continuation = (f" Run wairu council resume {child} --parent-turn {receipts.id},"
                            f" then wairu --resume-turn {receipts.id}." if can_resume else "")
        else:
            continuation = (f" Inspect with /council show {child}. Run /council resume {child}, then /resume-turn."
                            if can_resume else "")
        raise UnsettledTurn("outcome_unknown", f"Private Council {child} has no authorized sealed result.{continuation}")

    async def _recorded_swarm_call(self, source, receipts, call, effect, *, retry=None):
        if (source.recorded_scope() != receipts.opened["swarm_scope"] or source.journal.path != receipts.journal.path
            or str(Path.cwd().resolve()) != receipts.workspace or source.dispatcher.session_id != self._session_id):
            raise UnsettledTurn("contract_changed", "The recorded swarm grant or workspace changed")

        batch = effect["batch"]

        async def observe():
            try:
                return await asyncio.to_thread(
                    recorded_swarm_result, receipts.journal, receipts.workspace, self._session_id, effect,
                )
            except (ValueError, OSError, sqlite3.Error) as exc:
                raise UnsettledTurn("outcome_unknown", "Could not verify the recorded swarm batch") from exc

        reason = ""
        admitted, sealed = await observe()
        if admitted and sealed is None and (retry is None or (not retry.get("members") and not retry.get("restart"))):
            try:
                sealed = await source.reconcile_recorded_parent(effect, generation=(retry or {}).get("generation"))
            except (ValueError, OSError, sqlite3.Error) as exc:
                raise UnsettledTurn("outcome_unknown", "Could not settle the recorded swarm roster") from exc
        if admitted and sealed is None:
            options = retry if retry is not None else {"recover_effect": effect}
            if (options.get("restart_members") or options.get("retry_unknown_members")) and not options.get("retry_request"):
                options = {**options, "owner_recovery_effect": effect}
            outcome = await source.resume(batch, **options)
            if options.get("retry_request") and outcome.get("error") and not outcome.get("retry_pending"):
                from wairu.sessions.swarm_retry import decline_retry

                await asyncio.to_thread(decline_retry, receipts.journal, options["retry_request"], outcome["error"])
            admitted, sealed = await observe()
            if sealed is None and (error := outcome.get("error")):
                raise UnsettledTurn("swarm_pending", error)
            if sealed is None:
                blocked = next((row for row in outcome.get("members", ()) if row.get("recovery_state")), None)
                if blocked:
                    raise UnsettledTurn(
                        "swarm_pending", f"Member {blocked['ordinal']}: {blocked['error']}. Inspect with wairu swarm status {batch}.",
                    )
        elif not admitted:
            if retry is not None:
                raise UnsettledTurn("outcome_unknown", "The inspected swarm batch is no longer available")
            arguments = call["arguments"]
            if any(name.startswith("_") for name in arguments):
                return {"success": False, "result": None, "error": "Internal swarm arguments are unavailable to the model"}
            from wairu.sessions.swarm_history import parent_fork_dialogue

            dialogue = parent_fork_dialogue(receipts.opened) if arguments.get("fork") is True else None
            outcome = await _run_tool_invocation(
                lambda: source.run(
                    **arguments, _parent_effect=effect, _parent_tool_step=receipts.steps[effect["step"]],
                    _approved_routes=effect.get("reviewed_routes"),
                    **({"_parent_dialogue": dialogue} if dialogue else {}),
                ),
                call["name"],
            )
            admitted, sealed = await observe()
            if not admitted:
                return outcome
            if (report := outcome.get("result")) and report.get("timed_out") is True:
                reason = report["error"] + " "
        if sealed is None:
            recovery = (f"/swarm recover {batch} --generation G" if receipts.interactive else
                        f"wairu --resume-turn {receipts.id} --swarm-retry '{batch} --generation G'")
            raise UnsettledTurn(
                "swarm_pending", f"{reason}Inspect with wairu swarm status {batch}. Then use {recovery}.",
            )
        return {"success": True, "result": sealed}

    async def _recorded_peer_call(self, receipts, step, call, source):
        name, call_id, arguments = call["name"], call["id"], call["arguments"]
        if receipts.call_key(step, call_id) not in receipts.effects:
            await receipts.add_call("effect.started", step, call_id, call_id=call_id, proof=None)
        await self._emit_tool_activity(name, arguments, "start")
        try:
            payload = await source.send(
                self._llmcore, self._session_id, call_id, arguments,
                expected_request_id=receipts.steps[step]["request_id"], tool_name=name,
                guarded=receipts.peer_invocation(step),
            )
        except StopBeforeDispatch:
            raise asyncio.CancelledError(MEMBER_STOP) from None
        except UnsettledTurn:
            raise
        except ValueError as exc:
            result = {"success": False, "result": None, "error": str(exc)}
        except (OSError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", "Could not verify the guarded peer invocation") from exc
        else:
            result = {"success": True, "result": payload}
        await self._emit_tool_activity(name, arguments, "success" if result["success"] else "error")
        return {"tool_name": name, "call_id": call_id, **result}

    @staticmethod
    def _trace_catalog(name, definition, advertised_names):
        if definition is None:
            return "not_resolved"
        if advertised_names is None:
            return "resolved"
        return "advertised" if name in advertised_names else "not_advertised"

    async def _background_review_problem(self, call, ref, message):
        if self._on_provider_wait is not None:
            self._on_provider_wait(message)
        if self._recorder is not None:
            self._recorder.tool_event("call.blocked", ref)
        await self._emit_tool_activity(call["name"], call["arguments"], "error")
        return {"tool_name": call["name"], "call_id": call["id"], **tool_failure("unavailable", message)}

    async def _run_tool_hook(self, receipts, step, call_id, phase, invoke, *arguments):
        if receipts is None or receipts.stream_category != "coding" or not receipts.step_scoped or not isinstance(
            self._hooks, HookRunner
        ):
            return await invoke(self._hooks, *arguments)
        key = receipts.call_key(step, call_id)
        event_key = f"{step}/{phase}/{call_id}"
        binding = {"step": step, "call_id": call_id, "phase": phase}
        sources = receipts.effect_sequences if phase == "pre_tool" else receipts.result_sequences
        await receipts.add("tool_hook.started", event_key, source_sequence=sources[key], **binding)
        outcome = await invoke(self._hooks, *arguments)
        await receipts.add(
            "tool_hook.settled", event_key, started_sequence=receipts.tool_hooks[key, phase]["started_sequence"],
            outcome=outcome.receipt_fields(), **binding,
        )
        return outcome

    async def _execute_tool_round(
        self,
        tool_calls: list[dict[str, Any]],
        tool_entries: list[tuple[Any, Optional["ToolSource"]]],
        *,
        advertised_names: Optional[set[str]] = None,
        tools_executed: list[dict[str, Any]],
        pending_approvals: list[dict[str, Any]],
        receipts: CodingReceipts | None = None,
        step: int = 0,
        trace_ref: int | None = None,
        repeat_read: dict | None = None,
        observed_activity: list[tuple[ObservedToolArguments, str]] | None = None,
        post_tool: list | None = None,
        native_read_advice_version: int | None = None,
        verifier_preflight: bool = False,
        staged_page_reads: list[str] | None = None,
        paired_whole_file_reads: dict[str, dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve, approve, and execute one round of tool calls.

        Appends each executed tool's result dict to ``tools_executed`` and
        each denied-pending call to ``pending_approvals`` (both mutated in
        place), and returns the per-call result dicts for this round in call
        order (unknown-tool / denied / hook-blocked calls included as error
        entries).  Extracted verbatim from :meth:`run_turn` so the SF-1
        moderation seam can skip it wholesale on a BLOCK.
        """
        from llmcore.exceptions import ConfigError
        from wairu.plugins.swarm import LocalSwarm
        from wairu.sessions.swarm_darwin_archive import DarwinReadArchive

        round_results: list[dict[str, Any]] = []
        recorder = self._recorder
        for call in tool_calls:
            tool_def, tool_source = self._resolve_tool(call["name"], tool_entries)
            ref = trace_ref
            if recorder and ref is None:
                ref = recorder.propose(call["name"], catalog=self._trace_catalog(call["name"], tool_def, advertised_names))
            if tool_def is None:
                if recorder:
                    recorder.tool_event("call.unknown", ref)
                logger.warning("LLM requested an unknown tool")
                round_results.append(
                    {
                        "tool_name": call["name"],
                        "call_id": call["id"],
                        **tool_failure("unknown_tool", f"Unknown tool: {call['name']}"),
                    }
                )
                continue

            name = call["name"]
            advice = receipts.opened.get("participant_guidance") if receipts else None
            participant_read = bool(advice)
            consult = False
            if not self._is_tool_allowed(name):
                blocked = TOOL_NOT_ALLOWED_ERROR.format(name=name)
            elif self._tool_catalog_permission is not None and not self._tool_catalog_permission(tool_def):
                blocked = f"Tool {name!r} requires approval unavailable in this headless run"
            elif advertised_names is not None and name not in advertised_names:
                blocked = TOOL_NOT_ALLOWED_ERROR.format(name=name)
            elif advice:
                from wairu.sessions.participant_consult import bound_participant_consult
                from wairu.sessions.participant_guidance import participant_patch, participant_patch_error, participant_read_error

                consult = bool(advice.get("consult") and bound_participant_consult(tool_def, tool_source))
                participant_read = not consult and not participant_patch(tool_def, tool_source, advice)
                if consult:
                    blocked = None
                elif participant_read:
                    blocked = participant_read_error(tool_def, tool_source, call["arguments"], receipts.workspace)
                else:
                    blocked = participant_patch_error(call["arguments"], receipts.workspace, advice["patch_paths"])
            else:
                blocked = spec_call_error(
                    name, call["arguments"], workspace=receipts.workspace if receipts is not None else Path.cwd(),
                    local=tool_source is None, opening=receipts.opened if receipts is not None else None,
                )
            if blocked:
                logger.warning("%s", blocked)
                if recorder:
                    recorder.tool_event("call.denied", ref)
                await self._emit_tool_activity(call["name"], call["arguments"], "denied")
                round_results.append(
                    {
                        "tool_name": call["name"],
                        "call_id": call["id"],
                        **tool_failure("denied", blocked),
                    }
                )
                continue

            if consult:
                from wairu.sessions.participant_consult import call_participant, consultation_limit_reached, participant_consult_proof

                try:
                    proof = participant_consult_proof(receipts, step, call)
                    if consultation_limit_reached(receipts, advice["consult"]):
                        raise ValueError("This turn used its participant consultation allowance.")
                except ValueError as exc:
                    result = tool_failure("denied", str(exc))
                else:
                    if receipts.budget_id:
                        await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)
                    await receipts.add_call("effect.started", step, call["id"], call_id=call["id"],
                                            proof={"participant_consult": proof})
                    if recorder:
                        recorder.tool_event("effect.started", ref, step=step,
                                            journal_seq=receipts.effect_sequences[receipts.call_key(step, call["id"])])
                    await self._emit_tool_activity(name, call["arguments"], "start")
                    result = await call_participant(receipts, self._llmcore, step, call, proof, self._participant_check,
                                                    on_discussion=self._on_provider_wait)
                    tools_executed.append({"tool_name": name, "call_id": call["id"], **result})
                    await self._emit_tool_activity(name, call["arguments"], "success" if result["success"] else "error")
                round_results.append({"tool_name": name, "call_id": call["id"], **result})
                continue

            if receipts is not None and name == "agent_swarm" and type(tool_source) is LocalSwarm:
                if (usage := coding_swarm_batch_usage(receipts)) and usage["started"] >= usage["limit"]:
                    if recorder:
                        recorder.tool_event("call.denied", ref)
                    await self._emit_tool_activity(name, call["arguments"], "denied")
                    round_results.append({
                        "tool_name": name, "call_id": call["id"],
                        **tool_failure(SWARM_BATCH_LIMIT_CODE, SWARM_BATCH_LIMIT_MESSAGE),
                    })
                    continue

            if (verifier_preflight and tool_source is None and receipts is not None
                    and _is_builtin_shell(tool_def) and tool_def.execution_target != "remote"
                    and call["arguments"].get("command") == receipts.opened.get("required_check")):
                from wairu.sessions.required_check import matches_turn_verifier_call, verifier_arguments

                command = call["arguments"]["command"]
                if not matches_turn_verifier_call(receipts, step, call):
                    expected = verifier_arguments(receipts.opened, command)
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    await self._emit_tool_activity(call["name"], call["arguments"], "error")
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"],
                        **tool_failure(
                            "invalid_args",
                            "Verifier run_command requires the pinned arguments: "
                            f"{json.dumps(expected)}",
                        ),
                    })
                    continue

            if isinstance(tool_source, MCPToolSource):
                try:
                    await tool_source.require_current(tool_def)
                except MCPToolUnavailable as exc:
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    await self._emit_tool_activity(call["name"], call["arguments"], "error")
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], **tool_failure("unavailable", str(exc)),
                    })
                    continue
                if not self.coding_loop:
                    try:
                        validate_tool_arguments(call["arguments"], tool_argument_schema(tool_def), label=tool_def.name)
                    except ValueError as exc:
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        await self._emit_tool_activity(call["name"], call["arguments"], "error")
                        round_results.append({
                            "tool_name": call["name"], "call_id": call["id"],
                            **tool_failure("invalid_args", str(exc)),
                        })
                        continue

            proposed_arguments = _lexical_search_arguments(tool_def, call["arguments"])
            swarm_review = None
            reviewed_worker_routes = None
            if name == "agent_swarm" and type(tool_source) is LocalSwarm:
                try:
                    validate_tool_arguments(proposed_arguments, tool_argument_schema(tool_def), label=name,
                                            schema_limits=True, schema_fields=True)
                    if "member_tool_schema_eager" in proposed_arguments and not (
                            receipts and (receipts.opened.get("swarm_scope") or {}).get("worker_tool_schema")):
                        raise ValueError("Per-worker initial tool choices require a recorded Swarm tool policy")
                    if "board_tasks" in proposed_arguments and (
                            not receipts or not receipts.interactive or not receipts.step_scoped
                            or not receipts.opened.get("swarm_scope")
                            or (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))):
                        raise ValueError("Board-backed Swarm assignments require a recorded Lite conversation without tool hooks.")
                    swarm_review = await asyncio.to_thread(tool_source.review_proposal, proposed_arguments)
                    offer = receipts.requests.get(receipts.call_key(step, call["id"])) if receipts else None
                    if offer is None or "swarm_routes_sha256" in offer:
                        parent_step = receipts.steps.get(step) if receipts else None
                        route_review = await asyncio.to_thread(
                            tool_source.review_worker_routes, proposed_arguments, parent_step,
                            parent_turn=receipts.id if receipts else None,
                        )
                        if route_review is not None:
                            rows, reviewed_worker_routes = route_review
                            swarm_review = {**(swarm_review or proposed_arguments), "worker_routes": rows}
                except (ConfigError, ValueError, OSError, sqlite3.Error) as exc:
                    message = str(exc)
                    if isinstance(exc, _ArgumentSchemaError):
                        missing = [".".join(map(str, item["path"])) for item in exc.violations
                                   if item["rule"] == "required"]
                        if missing:
                            message += ". Supply " + ", ".join(missing) + "."
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    await self._emit_tool_activity(name, call["arguments"], "error")
                    round_results.append({"tool_name": name, "call_id": call["id"],
                                          **tool_failure("invalid_args", message)})
                    continue
            council_review = None
            if type(tool_source) is LocalCouncilConsult:
                try:
                    council_review = tool_source.review_arguments(proposed_arguments)
                except ValueError as exc:
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    round_results.append({"tool_name": name, "call_id": call["id"],
                                          **tool_failure("invalid_args", str(exc))})
                    continue
            if (tool_source is None and call["name"] == "edit_file" and local_edit(tool_def)
                    and tool_def.parameters.get("atomic", {}).get("default") is True):
                if proposed_arguments.get("atomic", True) is not True:
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"],
                        **tool_failure("invalid_args", "This edit_file requires an all-or-nothing batch."),
                    })
                    continue
                proposed_arguments = {**proposed_arguments, "atomic": True}
            execution_arguments = proposed_arguments
            if tool_source is None and not _accepts_arguments(tool_def.handler, execution_arguments):
                if recorder:
                    recorder.tool_event("call.blocked", ref)
                await self._emit_tool_activity(call["name"], call["arguments"], "error")
                round_results.append({
                    "tool_name": call["name"], "call_id": call["id"],
                    **_invalid_handler_arguments(tool_def, execution_arguments),
                })
                continue
            if (tool_source is None and tool_def.name in ("generate_image", "generate_speech")
                    and (problem := provider_tool_problem())):
                from wairu.plugins.builtin.media import MediaPlugin

                if type(getattr(tool_def.handler, "__self__", None)) is MediaPlugin:
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    await self._emit_tool_activity(call["name"], call["arguments"], "error")
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], **tool_failure("unavailable", problem),
                    })
                    continue
            if (
                tool_source is None and tool_def.name == "index_code"
                and provider_tool_budgeted() and execution_arguments.get("keyword_only") is not True
                and _is_builtin_code_tool(tool_def, "index_code")
            ):
                from wairu.plugins.builtin.semantiscan import KEYWORD_ONLY_REQUIRED

                if recorder:
                    recorder.tool_event("call.blocked", ref)
                await self._emit_tool_activity(call["name"], call["arguments"], "error")
                round_results.append({
                    "tool_name": call["name"], "call_id": call["id"], **tool_failure("denied", KEYWORD_ONLY_REQUIRED),
                })
                continue
            if advice := self._advise_native_reads(
                call, tool_def, tool_source, tool_entries, receipts, step, advertised_names, native_read_advice_version,
            ):
                if recorder:
                    recorder.tool_event("call.blocked", ref)
                await self._emit_tool_activity(call["name"], {"error_code": SOURCE_READ_SUGGESTED}, "error")
                round_results.append({"tool_name": call["name"], "call_id": call["id"], **advice})
                continue

            approved_arguments_sha256 = None
            policy_digest = None
            expected_post = None
            preview = None
            index_launch = None
            index_review = {}
            swarm_launch = None
            swarm_message = None
            swarm_jobs = _recorded_swarm_job_store(tool_def, receipts, self._hooks) if (
                tool_source is None and call["name"] in SWARM_JOB_APPROVAL_TOOLS
            ) else None
            managed_scope = _recorded_managed_scope(tool_def, receipts) if (
                tool_source is None and call["name"] in MANAGED_JOB_TOOLS
            ) else None
            managed_review = None
            if managed_scope and call["name"] == START_MANAGED_JOB:
                operation = recorded_job_id(receipts.id, step, call["id"])
                try:
                    if not tool_def.requires_approval:
                        raise ManagedJobError("Managed job launch requires the execution approval policy.")
                    if "git_ref" in execution_arguments and "git_ref" not in tool_def.parameters:
                        raise ManagedJobError("The admitted Docker tool does not have a staged source argument.")
                    managed_review = await managed_scope.prepare(operation, execution_arguments)
                except (ValueError, OSError) as exc:
                    key = receipts.call_key(step, call["id"])
                    if key in receipts.requests or key in receipts.approvals:
                        raise UnsettledTurn("approval_changed", "The reviewed Docker target is unavailable") from exc
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], "success": False, "result": None,
                        "error": str(exc),
                    })
                    continue
            if tool_source is None and call["name"] == START_CODE_INDEX:
                plugin = _native_job_plugin(tool_def, START_CODE_INDEX)
                if plugin is not None:
                    key = receipts.call_key(step, call["id"]) if receipts else None
                    expected_index = receipts.requests.get(key, {}).get("index_job") if receipts else None
                    try:
                        index_launch = await asyncio.to_thread(
                            plugin.prepare_index_launch, execution_arguments, expected_review=expected_index,
                        )
                    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                        if receipts and (key in receipts.requests or key in receipts.approvals):
                            raise UnsettledTurn("approval_changed", "The approved indexing profile changed") from exc
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        round_results.append({
                            "tool_name": call["name"], "call_id": call["id"], "success": False,
                            "result": None, "error": str(exc),
                        })
                        continue
                    index_review = {"index_job": index_launch.review}
            review_binding = {"managed_job": managed_review} if managed_review is not None else index_review
            if swarm_jobs and call["name"] in SWARM_JOB_START_TOOLS:
                from wairu.sessions.swarm_job_launch import prepare_review_launch

                key = receipts.call_key(step, call["id"])
                credential_check = None if key in receipts.requests else self._detached_review_check
                try:
                    readers = [td for td, source in tool_entries if source is None and self._is_tool_allowed(td.name)]
                    swarm_launch = await asyncio.to_thread(
                        prepare_review_launch, receipts, step, call, self._llmcore, self.last_service or {}, readers, swarm_jobs,
                        credential_check=credential_check,
                    )
                    await verify_worker_efforts(
                        self._llmcore, map(read_member_route, swarm_launch.arguments["routes"].values()),
                    )
                except DetachedReviewCredentialsError as exc:
                    round_results.append(await self._background_review_problem(call, ref, str(exc)))
                    continue
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                    if key in receipts.requests:
                        raise UnsettledTurn("approval_changed", "The approved background review profile changed") from exc
                    round_results.append({"tool_name": call["name"], "call_id": call["id"], "success": False,
                                          "result": None, "error": str(exc)})
                    continue
                review_binding = {"swarm_job": swarm_launch.approval}
            elif swarm_jobs and call["name"] == STEER_SWARM:
                from wairu.sessions.swarm_job_control import prepare_steering

                try:
                    swarm_message = await asyncio.to_thread(
                        prepare_steering, receipts, step, call, swarm_jobs, self._llmcore,
                    )
                except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                    if receipts.call_key(step, call["id"]) in receipts.requests:
                        raise UnsettledTurn("approval_changed", "The approved reviewer instruction changed") from exc
                    round_results.append({"tool_name": STEER_SWARM, "call_id": call["id"],
                                          **tool_failure("stale_target", str(exc))})
                    continue
                review_binding = {"swarm_message": swarm_message}
            batch = bound_patch(tool_def)
            plan = token = None
            editor_mode = self._recorded_patch_editor_mode(receipts) if batch is not None and receipts else None
            if batch is not None and editor_mode and editor_mode != self._editor_patch_mode():
                state = "editor_handoff_pending" if editor_mode == "handoff" else "editor_buffer_unavailable"
                raise UnsettledTurn(state, "Resume the recorded patch with an ACP editor that supports file reads")
            if getattr(tool_def, "requires_approval", False):
                # Capture the dispatched definition's policy binding before
                # any approval await so a policy change can be detected after
                # the operator decides and before any tool effect runs.
                if tool_source is None and receipts is not None and (
                    receipts.opened.get("host_tool_validation") in TOOL_POLICY_BINDING_POLICIES
                ):
                    policy_digest = _tool_policy_digest(tool_def)
                if batch is not None:
                    try:
                        checkout = receipts.worker.checkout if isinstance(receipts, RecordedWorkerTurn) else None
                        if not receipts or not receipts.step_scoped or batch.worker_checkout is not checkout:
                            raise ValueError("The patch requires its recorded workspace binding")
                        if (isinstance(receipts, RecordedWorkerTurn)
                                and receipts.opened.get("host_tool_validation") in BATCH_PATCH_REVISION_POLICIES
                                and receipts.may_offer_focused_edit_read(step, reason=FOCUSED_REVISION_READ)
                                and self._focused_edit_reader(tool_entries, receipts)
                                and self._focused_patch_range_reader(tool_entries, receipts)):
                            from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

                            plan, review = await asyncio.to_thread(batch.prepare, execution_arguments,
                                                                  revision_read_limit=READ_FILE_RANGES_LIMIT)
                        else:
                            plan, review = await asyncio.to_thread(batch.prepare, execution_arguments)
                        if not receipts.allows_patch_targets(review.files):
                            raise ValueError("Patch targets are outside the admitted workspace scope")
                    except (OSError, ValueError, RuntimeError) as exc:
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        feedback = self._focused_edit_feedback(
                            tool_entries, receipts, step, call, exc,
                        ) if tool_source is None else None
                        if feedback is None and tool_source is None and isinstance(exc, PatchAnchorMismatch):
                            feedback = self._darwin_anchor_feedback(
                                tool_entries, advertised_names, receipts, step, call, exc.path, exc.revision,
                                exc.locations, exc.detail,
                            )
                            if feedback is None and editor_mode is None:
                                feedback = self._lite_patch_anchor_feedback(
                                    tool_entries, advertised_names, receipts, batch, exc,
                                )
                        round_results.append({
                            "tool_name": PATCH_FILES, "call_id": call["id"],
                            **(feedback or {"success": False, "result": None, "error": str(exc)}),
                        })
                        continue
                    context = ApprovalContext(PATCH_FILES, "medium", review)
                else:
                    context = await self._build_approval_context(
                        tool_def, proposed_arguments, local=tool_source is None
                    )
                if council_review is not None:
                    context.review_arguments = council_review
                if swarm_review is not None:
                    context.review_arguments = swarm_review
                preview = context.preview
                repair_focus = receipts.opened.get("headless_repair_focus") if receipts else None
                if repair_focus and name == repair_focus["editor"] and (
                    preview is None or Path(preview.path) != Path(receipts.workspace) / repair_focus["path"]
                ):
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    round_results.append({
                        "tool_name": name, "call_id": call["id"],
                        **tool_failure("stale_target", "The focused repair path no longer resolves to its admitted file."),
                    })
                    continue
                if index_launch is not None:
                    context.review_arguments = index_review["index_job"]["arguments"]
                if swarm_launch is not None:
                    from wairu.sessions.swarm_job_launch import review_arguments as swarm_job_review_arguments

                    context.review_arguments = swarm_job_review_arguments(review_binding["swarm_job"])
                if swarm_message is not None:
                    from wairu.sessions.swarm_job_control import steering_preview

                    context.review_arguments = steering_preview(call["arguments"], swarm_message)
                if managed_review is not None:
                    context.review_arguments = review_arguments(managed_review)
                if (preview and preview.revision is not None and tool_source is None
                        and "expected_revision" in (getattr(tool_def, "parameters", {}) or {})):
                    try:
                        execution_arguments = bind_mutation_revision(execution_arguments, preview)
                    except ValueError as exc:
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        feedback = self._focused_edit_feedback(tool_entries, receipts, step, call, exc) if (
                            local_edit(tool_def) and isinstance(receipts, RecordedWorkerTurn)
                            and receipts.worker.checkout and receipts.worker.checkout.owns(Path(preview.path))
                        ) else None
                        round_results.append({
                            "tool_name": call["name"], "call_id": call["id"],
                            **(feedback or tool_failure("stale_target", str(exc))),
                        })
                        continue
                    expected_post = preview.proposed_revision
                unchanged_edit = (expected_post is not None and preview is not None
                                  and expected_post == preview.revision)
                if preview is not None and preview.rejected_anchor and tool_source is None and local_edit(tool_def):
                    feedback = self._darwin_anchor_feedback(
                        tool_entries, advertised_names, receipts, step, call, Path(preview.path), preview.revision,
                        preview.edit_locations, preview.error,
                    )
                    if feedback is not None:
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        await self._emit_tool_activity(name, call["arguments"], "error")
                        round_results.append({"tool_name": name, "call_id": call["id"], **feedback})
                        continue
                focused_anchor = (
                    preview is not None and preview.rejected_anchor and isinstance(receipts, RecordedWorkerTurn)
                    and receipts.focused_edit_read_candidate(
                        step, call, call["arguments"].get("path"), reason=FOCUSED_ANCHOR_READ,
                    )
                    and self._focused_edit_reader(tool_entries, receipts)
                )
                if (preview is not None and (preview.rejected_batch or unchanged_edit or focused_anchor)
                        and tool_source is None and local_edit(tool_def)):
                    key = receipts.call_key(step, call["id"]) if receipts else None
                    if not receipts or (key not in receipts.requests and key not in receipts.approvals):
                        if unchanged_edit and not preview.rejected_batch:
                            message = "The proposed edit produces identical file bytes. No change was made."
                        elif focused_anchor:
                            message = self._focused_anchor_message(preview.error, preview.edit_locations)
                        else:
                            message = self._edit_rejection(
                                preview, tool_def, call["arguments"], tool_entries, advertised_names, receipts,
                            )
                        if recorder:
                            recorder.tool_event("call.blocked", ref)
                        await self._emit_tool_activity(call["name"], call["arguments"], "error")
                        round_results.append({
                            "tool_name": call["name"], "call_id": call["id"],
                            **tool_failure(FOCUSED_ANCHOR_READ if focused_anchor else "invalid_args", message),
                        })
                        continue
                if recorder:
                    recorder.tool_event("approval.requested", ref)
                reviewed = False
                if receipts and receipts.interactive:
                    context.recorded_review = True
                    shell_profile = None
                    workspace_edits = (
                        not advice and self._workspace_edit_permission is not None
                        and tool_source is None and (batch is not None or (expected_post and local_edit(tool_def)))
                        and preview is not None and preview.error is None
                        and not (self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool))
                        and self._workspace_edit_permission(receipts.workspace, receipts.parent)
                    )
                    if (call["name"] == "run_command" and call["arguments"].keys() == {"command"}
                            and receipts.step_scoped and not receipts.planning and receipts.stream_category == "coding"
                            and str(Path.cwd().resolve()) == receipts.workspace):
                        shell_profile = self.remembered_shell_profile(tool_def, tool_source)
                    recorded_review = swarm_review if swarm_review is not None else council_review
                    if council_review is not None:
                        saved = receipts.requests.get(receipts.call_key(step, call["id"]))
                        if saved is not None and "review_arguments" not in saved:
                            recorded_review = None
                    approved = await receipts.interactive_approval(
                        call, step, preview,
                        lambda: self._request_approval(tool_def, call["arguments"], context),
                        workspace_edits=workspace_edits, shell_profile=shell_profile, context=context,
                        review_arguments=recorded_review,
                        swarm_routes_sha256=reviewed_worker_routes,
                        **review_binding,
                    )
                elif (receipts and receipts.step_scoped and tool_source is None
                      and (batch is not None or (expected_post and local_edit(tool_def)))
                      and (key := receipts.call_key(step, call["id"])) not in receipts.requests
                      and receipts.approvals.get(key, {}).get("approved") is True):
                    approved = True
                    await receipts.approval(call["id"], approved, preview, step=step, **review_binding)
                elif receipts and receipts.opened.get("headless_review"):
                    key = receipts.call_key(step, call["id"])
                    automatic = key not in receipts.requests and await self._request_approval(tool_def, call["arguments"], context)
                    if automatic:
                        approved = True
                        await receipts.approval(call["id"], approved, preview, step=step, **review_binding)
                    else:
                        if tool_source is None and local_edit(tool_def) and (
                            not preview or preview.error or preview.revision is None or preview.proposed_revision is None
                        ):
                            round_results.append({"tool_name": call["name"], "call_id": call["id"], **tool_failure(
                                "preview_unavailable", "A verified file preview is required for this review",
                            )})
                            continue
                        if preview and preview.diff and len(preview.diff.encode()) > SAVED_EDIT_DIFF_LIMIT:
                            round_results.append({"tool_name": call["name"], "call_id": call["id"], **tool_failure(
                                "preview_too_large", "Propose a smaller edit that can be fully reviewed",
                            )})
                            continue
                        reviewed = True
                        approved = await receipts.headless_approval(
                            call, step, preview, review_arguments=context.review_arguments, **review_binding,
                            swarm_routes_sha256=reviewed_worker_routes,
                        )
                        context.approved_arguments_sha256 = contract_digest(call["arguments"])
                else:
                    approved = await self._request_approval(tool_def, call["arguments"], context)
                    if receipts:
                        await receipts.approval(call["id"], approved, preview, step=step, **review_binding)
                approved_arguments_sha256 = context.approved_arguments_sha256
                deferred_review = (
                    not approved and receipts is None and self._defer_pending_approvals
                    and bool((context.pending_offer or {}).get("request_id"))
                )
                if recorder and not deferred_review:
                    link = {}
                    if not approved and receipts and receipts.step_scoped:
                        key = receipts.call_key(step, call["id"])
                        link = {
                            "journal_seq": receipts.approval_sequences[key], "step": step,
                            "tool": call["name"], "proposal_sequence": receipts.step_sequences[step],
                        }
                    recorder.tool_event("approval.granted" if approved else "approval.denied", ref, **link)
                if not approved:
                    if not deferred_review:
                        await self._emit_tool_activity(call["name"], call["arguments"], "denied")
                    denial = receipts.approvals.get(receipts.call_key(step, call["id"]), {}) if receipts else {}
                    reason = denial.get("denial_reason")
                    if reviewed or denial.get("participant_veto"):
                        round_results.append({"tool_name": call["name"], "call_id": call["id"],
                                              **_reviewed_tool_denial(denial)})
                        continue
                    if reason is not None:
                        # The wording stored for failure identity stays stable across noted and unnoted denials.
                        round_results.append({"tool_name": call["name"], "call_id": call["id"],
                                              **tool_failure("denied", APPROVAL_REQUIRED_ERROR), "denial_reason": reason})
                        continue
                    if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.checkout:
                        checkout = receipts.worker.checkout
                        error = "Worktree edit denied by the assigned path or revision policy"
                        if (isinstance(path := call["arguments"].get("path"), str)
                                and checkout.preserves_edit_at(checkout.root / path)):
                            error = "This continuation preserves the file edit delivered by the source worker"
                        elif preview and preview.revision and checkout.owns(Path(preview.path)):
                            if call["name"] in {"patch_file", "edit_file"} and preview.revision == "absent":
                                error = (
                                    'To create this assigned file, use patch_file with old_string="", '
                                    'the file contents in new_string, and expected_revision="absent".'
                                )
                            elif preview.error and local_edit(tool_def) and tool_source is None:
                                error = (
                                    f"{preview.error}. Re-read the assigned file with read_file_lines "
                                    "and use an exact, unique replacement anchor."
                                )
                        elif (
                            tool_source is None and local_edit(tool_def)
                            and isinstance(path := call["arguments"].get("path"), str)
                            and not checkout.owns(checkout.root / path)
                        ):
                            error = (
                                "The proposed file is outside your editable worktree scope. "
                                f"Use a worktree-relative path within {checkout.binding['owned_paths']!r}, "
                                "including the assigned directory prefix."
                            )
                        round_results.append({
                            "tool_name": call["name"], "call_id": call["id"],
                            **tool_failure("denied", error),
                        })
                        continue
                    pending = {
                        "tool_name": call["name"],
                        "risk_level": str(getattr(tool_def, "risk_level", "unknown")),
                        "arguments": call["arguments"],
                    }
                    # F3: carry the diff preview so a deferred approval UI
                    # (fly's escalation prompt) can render it later.
                    if context.preview is not None and context.preview.diff:
                        pending["diff"] = context.preview.diff
                        pending["diff_path"] = context.preview.path
                        pending["diff_is_creation"] = context.preview.is_creation
                    if context.pending_offer is None:
                        pending_approvals.append(pending)
                    elif context.pending_offer not in pending_approvals:
                        pending_approvals.append(context.pending_offer)
                    if deferred_review:
                        failure = tool_failure(TOOL_APPROVAL_PENDING, DEFERRED_APPROVAL_MESSAGE)
                    else:
                        failure = tool_failure("denied", APPROVAL_REQUIRED_ERROR)
                    round_results.append({"tool_name": call["name"], "call_id": call["id"], **failure})
                    continue

            if problem := spec_workflow_revision_error(name):
                if recorder:
                    recorder.tool_event("call.denied", ref)
                await self._emit_tool_activity(name, call["arguments"], "denied")
                round_results.append({"tool_name": name, "call_id": call["id"],
                                      **tool_failure("stale_target", problem)})
                continue

            handoff = receipts and receipts.opened.get("editor_edit_handoff") and (
                call["name"] in MUTATING_FILE_TOOLS or (batch is not None and editor_mode == "handoff")
            )
            if batch is not None and editor_mode == "buffer":
                if problem := await self.program_editor.check_editor_patch(preview.files, "before"):
                    round_results.append({"tool_name": PATCH_FILES, "call_id": call["id"], "success": False,
                                          "result": None, "error": problem})
                    continue
            if not handoff and receipts and receipts.interactive and call["name"] in MUTATING_FILE_TOOLS and (
                receipts.opened.get("editor_buffer_guard") or self.editor_buffer_check is not None
            ):
                if self.editor_buffer_check is None:
                    raise UnsettledTurn("editor_buffer_unavailable", "Resume this edit from its editor client")
                if not (tool_source is None and local_edit(tool_def) and preview and preview.proposed_revision):
                    problem = "Editor edit requires an exact preview for a supported local file tool"
                else:
                    problem = await self.editor_buffer_check(preview)
                if problem:
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], "success": False,
                        "result": None, "error": problem,
                    })
                    continue

            if swarm_launch is not None and self._detached_review_check is not None:
                try:
                    await asyncio.to_thread(swarm_launch.require_credentials, self._detached_review_check)
                except DetachedReviewCredentialsError as exc:
                    round_results.append(await self._background_review_problem(call, ref, str(exc)))
                    continue

            if receipts and receipts.budget_id and (
                receipts.interactive or (isinstance(receipts, CodingReceipts) and receipts.managed_budget_route)
                or (isinstance(receipts, RecordedWorkerTurn)
                                         and receipts.worker.checkout and preview)
            ):
                await self._require_coding_settlement(receipts.steps[step]["spend"], receipts)

            stale_review = None
            stale_targets = None
            if (batch is not None and isinstance(receipts, RecordedWorkerTurn)
                    and receipts.opened.get("focused_review_read_retry")):
                stale_review = {"files": preview.files}
                stale_targets = await asyncio.to_thread(_stale_edit_targets, tool_def, call, stale_review)
            elif ((receipts or approved_arguments_sha256) and tool_source is None and expected_post and local_edit(tool_def)
                  and not await asyncio.to_thread(
                      mutation_preview_is_current, call["name"], call["arguments"], tool_def, preview,
                  )):
                stale_review = {"file": {"path": preview.path, "before": preview.revision}}
                stale_targets = ()
            if stale_targets is not None:
                feedback = await self._focused_review_feedback(
                    tool_entries, receipts, step, call, tool_def, stale_review, stale_targets,
                )
                if recorder:
                    recorder.tool_event("call.blocked", ref)
                await self._emit_tool_activity(
                    call["name"], {"error_code": "stale_target", "stale_targets": stale_targets}, "error",
                )
                round_results.append({
                    "tool_name": call["name"], "call_id": call["id"],
                    **(feedback or tool_failure("stale_target", "Stale file revision: re-read the file and propose a new edit for review")),
                })
                continue

            if policy_digest is not None and _tool_policy_digest(tool_def) != policy_digest:
                if recorder:
                    recorder.tool_event("call.blocked", ref)
                raise UnsettledTurn(
                    "contract_changed",
                    "The approved tool policy changed. Start a new turn to review the current tool.",
                )

            # A configured hook can have external effects of its own.
            handler_owner = getattr(getattr(tool_def, "handler", None), "__self__", None)
            has_tool_hooks = self._hooks and (self._hooks.has_pre_tool or self._hooks.has_post_tool)
            if handoff:
                if (tool_source is not None or not preview or has_tool_hooks
                        or (batch is None and (not local_edit(tool_def) or not expected_post))):
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], "success": False, "result": None,
                        "error": "Editor handoff requires an exact local file preview and a profile without tool hooks",
                    })
                    continue
                if len(preview.diff.encode()) > EDITOR_HANDOFF_DIFF_LIMIT:
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], "success": False, "result": None,
                        "error": "Editor handoff diff exceeds 120 KiB. Propose a smaller edit.",
                    })
                    continue
                if self.editor_handoff is None:
                    raise UnsettledTurn("editor_handoff_pending", "Resume the reviewed edit from an ACP editor")
                key = receipts.call_key(step, call["id"])
                request = receipts.requests[key]
                offer = {"request_id": request["request_id"],
                         **({"files": preview.files} if batch is not None else {"failed_edits": preview.failed_edits or 0})}
                if getattr(self.program_editor, "versioned_edit", False) is True:
                    texts = ([file.after.decode() if file.after is not None else None for file in plan]
                             if batch is not None else [preview.proposed_text])
                    if operation := await asyncio.to_thread(prepare_editor_apply, texts):
                        offer["versioned"] = operation
                await receipts.add_call("effect.started", step, call["id"], call_id=call["id"],
                                        proof={"editor_handoff": offer})
                if recorder:
                    recorder.tool_event("effect.started", ref, journal_seq=receipts.effect_sequences[key],
                                        step=step, tool=call["name"], proposal_sequence=receipts.step_sequences[step],
                                        approval_sequence=receipts.approval_sequences[key])
                result = await self._confirm_editor_handoff(receipts, step, call, tool_def, offer)
                round_results.append(result)
                tools_executed.append(result)
                continue
            recorded_swarm = None
            if receipts and receipts.opened.get("swarm_scope") and not has_tool_hooks and call["name"] == "agent_swarm":
                if type(tool_source) is LocalSwarm:
                    if tool_source.recorded_scope() != receipts.opened["swarm_scope"]:
                        raise UnsettledTurn("contract_changed", "The recorded swarm grant changed before dispatch")
                    recorded_swarm = swarm_effect(receipts, step, call, reviewed_routes=reviewed_worker_routes)
            private_council = None
            if (receipts and receipts.opened.get("private_council_scope") and not has_tool_hooks
                    and type(tool_source) is LocalCouncilConsult):
                if tool_source.recorded_scope() != receipts.opened["private_council_scope"]:
                    raise UnsettledTurn("contract_changed", "The private Council grant changed before dispatch")
                private_council = council_effect(receipts, step, call)
            # A scoped read can restart before its result receipt if no external hook ran.
            pure_output_read = (
                tool_source is None and type(handler_owner) in (
                    RecordedOutputReader, RecordedMCPOutputReader, SavedTextReader, DarwinReadArchive,
                )
                and handler_owner.turn is receipts and not has_tool_hooks
            )
            pure_catalog_read = (
                tool_source is None and type(handler_owner) in (AgentSkills, DeferredTools) and not has_tool_hooks
            )
            pure_worker_read = False
            repeatable_file_read = (
                receipts and self.coding_loop and receipts.repeatable_local_read(tool_def.name)
                and self._local_read_eligible(tool_def, tool_source, receipts)
            )
            code_search = None
            if (
                receipts and receipts.stream_category == "coding" and receipts.repeatable_file_reads
                and tool_source is None and not has_tool_hooks and call["name"] == "search_code"
                and tool_def.execution_target != "remote" and not tool_def.requires_approval
                and execution_arguments == call["arguments"] and _is_builtin_code_tool(tool_def, "search_code")
            ):
                try:
                    code_search = await tool_def.handler.__self__.prepare_workspace_text_search(
                        receipts.workspace, **execution_arguments,
                    )
                except (TypeError, ValueError, OSError, sqlite3.Error):
                    pass  # Ordinary dispatch owns the tool's input and source diagnostics.
            code_search_proof = {"local_code_search": {
                "scope_sha256": code_search.digest, "arguments_sha256": contract_digest(execution_arguments),
            }} if code_search is not None else None
            if repeat_read and "local_code_search" in repeat_read and repeat_read != code_search_proof:
                raise UnsettledTurn("code_search_scope_changed", "Restore the recorded local search scope before resuming")
            whole_file, whole_file_proof = None, None
            revisioned_read = (isinstance(receipts, CodingReceipts) and receipts.revisioned_file_reads
                               and _is_repeatable_whole_file_reader(tool_def, tool_source))
            if (
                receipts and receipts.stream_category == "coding" and receipts.repeatable_file_reads and not has_tool_hooks
                and execution_arguments == call["arguments"] and _is_repeatable_whole_file_reader(tool_def, tool_source)
            ):
                whole_file, whole_file_proof = await asyncio.to_thread(
                    _prepare_whole_file_read, tool_def.handler.__self__, receipts.workspace, execution_arguments,
                    revisioned=revisioned_read,
                )
            if repeat_read and "local_whole_file_read" in repeat_read and repeat_read != whole_file_proof:
                raise UnsettledTurn("whole_file_scope_changed", "Restore the recorded whole-file read scope before resuming")
            pair_whole_file_read = (
                paired_whole_file_reads is not None and whole_file_proof is not None and repeat_read is None
                and getattr(handler_owner, "pair_whole_file_read_receipts", False)
                and receipts.can_pair_whole_file_read(receipts.call_key(step, call["id"]))
            )
            if (isinstance(receipts, RecordedWorkerTurn) and not receipts.worker.guarded
                    and not has_tool_hooks and not repeatable_file_read):
                from wairu.plugins.builtin.files import FilesPlugin
                from wairu.plugins.builtin.shell import ShellPlugin
                from wairu.subagents import ScopedToolSource

                if tool_def.idempotent and (
                    type(tool_source) is ScopedToolSource or (tool_source is None and receipts.worker.checkout)
                ):
                    handler = tool_source.direct_handler(call["name"]) if tool_source else tool_def.handler
                    pure_worker_read = type(getattr(handler, "__self__", None)) in (FilesPlugin, ShellPlugin)
            planning_read = participant_read or bool(receipts and receipts.planning)
            stage_page_read = (
                staged_page_reads is not None and repeatable_file_read and not repeat_read and not planning_read
                and isinstance(receipts, RecordedWorkerTurn) and not receipts.worker.guarded
                and receipts.worker.engine is None and receipts.worker.checkout is None
                and call["name"] == "read_file_lines" and _direct_numbered_reader(tool_def, tool_source, worker=True)
                and execution_arguments == call["arguments"]
                and receipts.call_key(step, call["id"]) not in receipts.requests
                and receipts.call_key(step, call["id"]) not in receipts.approvals
            )
            track_whole_file_revision = (
                receipts is not None and receipts.opened.get("whole_file_source_history") is True
                and not (has_tool_hooks or planning_read) and _is_repeatable_whole_file_reader(tool_def, tool_source)
            )
            whole_file_edit_path = None
            if revisioned_read and whole_file and receipts.opened.get(LAST_EDIT_WHOLE_FILE_READS) and not planning_read:
                target = whole_file[0]
                if target.is_relative_to(receipts.workspace):
                    relative = target.relative_to(receipts.workspace).as_posix()
                    if relative in receipts.opened.get("required_edit_paths", ()):
                        whole_file_edit_path = relative
            if planning_read:
                from wairu.sessions.session_plans import trusted_plan_read

                if tool_source is not None or not trusted_plan_read(tool_def):
                    raise UnsettledTurn("contract_changed", "The planning tool is not a verified local read")
            job_id = None
            foreground = None
            record_foreground_start = None
            terminal_control = None
            terminal_jobs = None
            if (receipts and tool_source is None and call["name"] in JOB_START_TOOLS
                    and _recorded_job_store(tool_def, receipts, call["name"])):
                job_id = recorded_job_id(receipts.id, step, call["id"])
            if receipts and tool_source is None and call["name"] == "run_command":
                foreground = self._foreground_binding(
                    tool_def, receipts, step, call, defer_supervisor=not has_tool_hooks,
                )
            job_wait_until = (repeat_read or {}).get("job_wait_until")
            pure_managed_read = managed_scope and call["name"] in MANAGED_JOB_READS and not has_tool_hooks
            pure_swarm_result_read = (
                receipts and tool_def.name in SWARM_ARCHIVE_READERS and tool_source is None and not has_tool_hooks
                and _recorded_job_store(tool_def, receipts, tool_def.name)
            )
            capture_edit = None
            publication = None
            file_effect = None
            if receipts and not (
                pure_output_read or pure_catalog_read or pure_worker_read or pure_managed_read or planning_read or repeat_read
                or pure_swarm_result_read or stage_page_read or pair_whole_file_read
            ):
                # A pre/post hook can have its own external effects. In that case
                # file bytes alone cannot establish the outcome of the invocation.
                proof = {"swarm": recorded_swarm} if recorded_swarm else None
                if private_council:
                    proof = {"private_council": private_council}
                if isinstance(tool_source, MCPToolSource) and receipts.opened.get("mcp_output") == MCP_OUTPUT_VERSION:
                    proof = {"mcp_contract": tool_def.handler.mcp_contract}
                if repeatable_file_read:
                    proof = {"local_read": True}
                elif call["name"] == "search_review_index" and isinstance(receipts, RecordedWorkerTurn) and not has_tool_hooks:
                    from wairu.sessions.swarm_index import MOUNTED_SEARCH_PROOF, is_mounted_index_reader

                    if is_mounted_index_reader(tool_def, receipts.worker.checkout):
                        proof = {MOUNTED_SEARCH_PROOF: True}
                if code_search_proof is not None:
                    proof = code_search_proof
                if whole_file_proof is not None:
                    proof = whole_file_proof
                if call["name"] in JOB_WAIT_TOOLS and self._job_wait_eligible(tool_def, tool_source, receipts):
                    wait_seconds = execution_arguments.get("wait_seconds", MAX_JOB_WAIT_SECONDS)
                    if valid_job_wait_seconds(wait_seconds):
                        job_wait_until = time.time() + wait_seconds
                        proof = {"job_wait_until": job_wait_until}
                if job_id and not has_tool_hooks and receipts.approvals.get(receipts.call_key(step, call["id"]), {}).get("approved"):
                    proof = {"process_job": job_id}
                    if index_launch is not None:
                        proof["command_sha256"] = index_review["index_job"]["command_sha256"]
                    if swarm_launch is not None:
                        proof["command_sha256"] = review_binding["swarm_job"]["command_sha256"]
                if (call["name"] in TERMINAL_CONTROL_TOOLS and tool_source is None and not has_tool_hooks
                        and execution_arguments == call["arguments"]
                        and receipts.approvals.get(receipts.call_key(step, call["id"]), {}).get("approved") is True
                        and (terminal_jobs := _recorded_job_store(tool_def, receipts, call["name"])) is not None
                        and (candidate := terminal_control_proof(receipts.id, step, call)) is not None):
                    from wairu.sessions.job_terminal import supports_terminal_dispatch_receipt

                    if await asyncio.to_thread(supports_terminal_dispatch_receipt, terminal_jobs, candidate["job_id"]):
                        proof = terminal_control = candidate
                if swarm_message is not None:
                    from wairu.sessions.swarm_job_control import steering_operation

                    proof = {"swarm_message": steering_operation(receipts.id, step, call["id"])}
                if (call["name"] in RESEARCH_RECOVERABLE_TOOLS and receipts.step_scoped and not has_tool_hooks
                        and execution_arguments == call["arguments"]
                        and (bound_research := bind_research_job(tool_def, tool_source, call)) is not None):
                    proof = bound_research[1]
                if managed_review is not None and not has_tool_hooks:
                    proof = {"managed_job": contract_digest(managed_review)}
                if foreground:
                    proof = {"foreground_job": foreground.job_id}
                    if foreground.verifier_edit_plan_sha256 is not None:
                        proof["verifier_edit_plan_sha256"] = foreground.verifier_edit_plan_sha256
                    if foreground.spec_verifier_item_sha256 is not None:
                        proof["spec_verifier_item_sha256"] = foreground.spec_verifier_item_sha256
                if (
                    foreground is None and tool_source is None and not has_tool_hooks and _is_builtin_shell(tool_def)
                    and getattr(tool_def, "execution_target", None) != "remote"
                    and receipts.stream_category == "coding" and receipts.step_scoped
                    and receipts.approvals.get(receipts.call_key(step, call["id"]), {}).get("approved") is True
                ):
                    from wairu.sessions.shell_recovery import local_shell_proof

                    proof = local_shell_proof(call)
                if (
                    tool_source is None
                    and expected_post
                    and local_edit(tool_def)
                    and not has_tool_hooks
                ):
                    proof = {
                        "path": execution_arguments["path"],
                        "before": execution_arguments["expected_revision"],
                        "after": expected_post,
                    }
                    if preview is not None and preview.failed_edits is not None:
                        proof["failed_edits"] = preview.failed_edits
                    if receipts.file_publication_enabled and proof["before"] != proof["after"]:
                        from wairu.sessions.file_publication import FilePublication
                        from wairu.sessions.patch_undo import single_edit_undo_token

                        proof["publication"] = True
                        publication = FilePublication(receipts.journal, receipts.workspace, receipts.id,
                                                      single_edit_undo_token(receipts.id, step, call["id"]), proof)
                    if (receipts.step_scoped and receipts.stream_category == "coding"
                            and proof["before"] != proof["after"] and preview is not None
                            and preview.image_bytes is not None and preview.image_bytes <= MAX_UNDO_IMAGE_BYTES):
                        from wairu.sessions.patch_undo import record_single_edit, single_edit_undo_token

                        proof["undo_token"] = single_edit_undo_token(receipts.id, step, call["id"])
                        capture_edit = partial(record_single_edit, receipts.journal, Path(receipts.workspace),
                                               call["name"], proof)
                if batch is not None:
                    token = uuid.uuid4().hex
                    proof = {"patch_files": patch_execution_proof(token, preview.files)}
                grant = receipts.approvals.get(receipts.call_key(step, call["id"]), {}).get("shell_grant")
                try:
                    if grant is not None and (
                        grant["profile"] != self.remembered_shell_profile(tool_def, tool_source)
                        or contract_digest(execution_arguments) != grant["arguments_sha256"]
                        or str(Path.cwd().resolve()) != receipts.workspace
                    ):
                        raise ShellGrantExpired("The shell policy or invocation changed. Request fresh approval.")
                    # The native writer admits these effects after locking and checking all pre-images.
                    if (receipts.step_scoped and tool_source is None and not has_tool_hooks
                            and not receipts.opened.get("editor_buffer_guard")
                            and (batch is not None or (expected_post and local_edit(tool_def)))
                            and proof and ("patch_files" in proof or "path" in proof)):
                        authorize = None
                        verify_draft = None
                        retain_postimages = False
                        if isinstance(receipts, RecordedWorkerTurn):
                            if receipts.cutoff is not None:
                                receipts.cutoff.admit()
                            authorize = receipts.worker.require_current
                            verify_draft = receipts.repair_edit_checkpoint(step)
                            retain_postimages = receipts.repair_input is not None
                        file_effect = FileEffectAdmission(receipts, step, call["id"], proof, authorize=authorize,
                                                          verify_draft=verify_draft, retain_postimages=retain_postimages)
                    else:
                        record_start = partial(
                            receipts.add_call, "effect.started", step, call["id"], call_id=call["id"], proof=proof,
                            before_insert=(partial(require_current_shell_grant, workspace=receipts.workspace,
                                                   parent=receipts.parent, grant=grant) if grant else None),
                        )
                        if foreground and foreground.defer_supervisor:
                            # Publish the effect after the job row exists and before its supervisor can start.
                            record_foreground_start = record_start
                        else:
                            await record_start()
                except ShellGrantExpired as exc:
                    if recorder:
                        recorder.tool_event("call.blocked", ref)
                    await self._emit_tool_activity(call["name"], {"error_code": "approval_expired"}, "error")
                    round_results.append({
                        "tool_name": call["name"], "call_id": call["id"], **tool_failure("approval_expired", str(exc)),
                    })
                    continue
            if job_wait_until is not None:
                remaining = min(execution_arguments.get("wait_seconds", MAX_JOB_WAIT_SECONDS), job_wait_until - time.time())
                execution_arguments = {**execution_arguments, "wait_seconds": max(0, remaining)}
            name = str(tool_def.name)
            risk = str(getattr(tool_def, "risk_level", "unknown"))
            guard = None
            if not planning_read and getattr(self._hooks, "has_pre_tool", False):
                guard = await self._run_tool_hook(
                    receipts, step, call["id"], "pre_tool", check_pre_tool_hook, name, risk, call["arguments"],
                )
            pre_trace = {"hook": guard.trace_fields("pre_tool")} if guard is not None else {}
            if guard is not None and not guard.allowed:
                if recorder:
                    recorder.tool_event("call.blocked", ref, **pre_trace)
                await self._emit_tool_activity(call["name"], call["arguments"], "error")
                round_results.append(
                    {
                        "tool_name": call["name"],
                        "call_id": call["id"],
                        **tool_failure("denied", guard.denial),
                    }
                )
                continue
            if approved_arguments_sha256 and contract_digest(call["arguments"]) != approved_arguments_sha256:
                if recorder:
                    recorder.tool_event("call.blocked", ref)
                await self._emit_tool_activity(call["name"], call["arguments"], "error")
                round_results.append({
                    "tool_name": call["name"], "call_id": call["id"],
                    **tool_failure("denied", "Tool arguments changed after approval. Request a new approval."),
                })
                continue

            if stage_page_read:
                try:
                    await receipts.check_local_page_read()
                except StopBeforeDispatch:
                    raise asyncio.CancelledError(MEMBER_STOP) from None
                staged_page_reads.append(call["id"])
            if pair_whole_file_read:
                await receipts.check_whole_file_read(step, call["id"])
                paired_whole_file_reads[call["id"]] = whole_file_proof

            def trace_effect_start(started_sequence=None):
                if recorder is None:
                    return
                link = {}
                if receipts and receipts.step_scoped:
                    key = receipts.call_key(step, call["id"])
                    if sequence := started_sequence or receipts.effect_sequences.get(key):
                        link = {
                            "journal_seq": sequence, "step": step, "tool": call["name"],
                            "proposal_sequence": receipts.step_sequences[step],
                            "approval_sequence": receipts.approval_sequences.get(key),
                        }
                recorder.tool_event("effect.started", ref, **link, **pre_trace)
            if file_effect is None and record_foreground_start is None and not (stage_page_read or pair_whole_file_read):
                trace_effect_start()
            file_stage = file_effect.stage(trace_effect_start) if file_effect is not None else nullcontext()
            install_guard = (
                receipts.worker.fence_file_install
                if isinstance(receipts, RecordedWorkerTurn) and receipts.worker.checkout else None
            )
            logger.info("Executing tool %s", tool_def.name)
            activity_started_ns = time.perf_counter_ns()
            activity_arguments = execution_arguments if tool_source is None else call["arguments"]
            await self._emit_tool_activity(call["name"], activity_arguments, "start")
            # R-1: only tools that declare themselves idempotent may be
            # retried on transient failures.  For everything else one
            # call (and one HITL approval) authorizes exactly one
            # execution — a handler that raised after side-effecting
            # (e.g. POST accepted, response timed out) must not be
            # silently re-executed.
            tool_retry = self._retry_policy if getattr(tool_def, "idempotent", False) else None
            # F3: snapshot the pre-image of mutating file tools so the
            # mutation can be reverted (/undo).  Best-effort — a failed
            # snapshot never blocks execution.
            undo_snapshot = (
                await self._record_undo_snapshot(tool_def, execution_arguments, expected_post,
                                                 publication_token=publication.token if publication is not None else None)
                if tool_source is None and capture_edit is None else None
            )
            if batch is not None:
                coding_turn = receipts.id if receipts.stream_category == "coding" else None
                with (
                    guard_directory_retry(partial(_can_retry_patch_directory, receipts)),
                    file_stage,
                    guard_file_install(install_guard),
                ):
                    payload = await batch.commit(plan, token, receipts.journal, coding_turn=coding_turn)
                exec_result = {"success": True, "result": payload}
            elif recorded_swarm:
                exec_result = await self._recorded_swarm_call(tool_source, receipts, call, recorded_swarm)
            elif reviewed_worker_routes is not None:
                exec_result = await _run_tool_invocation(
                    lambda: tool_source.execute(call["name"], proposed_arguments, approved_routes=reviewed_worker_routes),
                    call["name"],
                )
            elif private_council:
                exec_result = await self._recorded_private_council_call(receipts, step, call, private_council, source=tool_source)
            elif swarm_launch is not None:
                exec_result = await _run_tool_invocation(
                    lambda: asyncio.to_thread(swarm_launch.start, swarm_jobs), call["name"],
                )
            elif swarm_message is not None:
                exec_result = await self._send_recorded_swarm_instruction(receipts, step, call, swarm_jobs)
            elif terminal_control is not None:
                from wairu.sessions.job_terminal import dispatch_recorded_terminal_control

                try:
                    await asyncio.to_thread(dispatch_recorded_terminal_control, terminal_jobs, call, terminal_control)
                except (ValueError, OSError, sqlite3.Error):
                    raise UnsettledTurn("outcome_unknown", "Terminal input or signal may already have been delivered") from None
                exec_result = {"success": True, "result": terminal_control_result(call)}
            elif managed_review is not None:
                from llmcore.agents.sandbox.managed import ManagedStartUnknown

                try:
                    admitted = await managed_scope.launch(operation, execution_arguments, managed_review)
                except ManagedStartUnknown as exc:
                    raise UnsettledTurn("outcome_unknown", f"Docker could not confirm managed job {operation}") from exc
                except ManagedJobError as exc:
                    raise UnsettledTurn("approval_changed", str(exc)) from exc
                except (ValueError, OSError) as exc:
                    exec_result = {"success": False, "result": None, "error": str(exc)}
                else:
                    exec_result = {"success": True, "result": admitted}
            elif job_id or index_launch is not None:
                from wairu.plugins.builtin.jobs import job_binding
                from wairu.sessions.code_index_job import approved_index_launch

                token = job_binding.set(job_id)
                launch_token = approved_index_launch.set(index_launch)
                try:
                    exec_result = await execute_tool(tool_def, execution_arguments)
                finally:
                    approved_index_launch.reset(launch_token)
                    job_binding.reset(token)
            elif foreground:
                async def start_foreground():
                    await record_foreground_start()
                    trace_effect_start()
                    return receipts.effect_sequences[receipts.call_key(step, call["id"])]

                exec_result = await self._execute_foreground(
                    tool_def, execution_arguments, foreground, receipts, step, call["id"],
                    start_foreground=start_foreground if record_foreground_start is not None else None,
                )
            elif tool_source is None and receipts and call["name"] == "run_command":
                exec_result = await self._execute_recorded_shell(
                    tool_def, execution_arguments, receipts, tool_retry, step=step, call_id=call["id"],
                )
            elif job_wait_until is not None and (receipts.steering_enabled or receipts.opened.get("headless_pause")):
                from wairu.plugins.builtin.jobs import job_wait_steering

                def wait_checkpoint():
                    if receipts.opened.get("headless_pause"):
                        require_effect_continuation(receipts)
                    return receipts.steering_enabled and has_queued_steering(receipts)

                token = job_wait_steering.set(wait_checkpoint)
                try:
                    exec_result = await execute_tool(tool_def, execution_arguments)
                finally:
                    job_wait_steering.reset(token)
            elif tool_source is None and local_edit(tool_def):
                retry_guard = partial(_can_retry_patch_directory, receipts) if receipts else None
                images = observe_write_images(capture_edit) if capture_edit is not None else nullcontext()
                with (
                    guard_directory_retry(retry_guard),
                    images,
                    file_stage,
                    observe_file_publication(publication),
                    guard_file_install(install_guard),
                ):
                    exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
            elif self.reference_dirs and tool_source is None and (
                _foreground_file_read(tool_def) or _is_builtin_range_reader(tool_def)
            ):
                from wairu.plugins.workspace import file_reference_dirs

                token = file_reference_dirs.set(self.reference_dirs)
                try:
                    exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
                finally:
                    file_reference_dirs.reset(token)
            elif isinstance(tool_source, MCPToolSource):
                effect_at = receipts.effect_sequences.get(receipts.call_key(step, call["id"])) if receipts else None
                live = (
                    publish_mcp_progress(receipts.journal.path, receipts.id, effect_at, call["name"])
                    if effect_at is not None and receipts.category == "coding" and live_response_supported()
                    else nullcontext()
                )
                async with live as publish:
                    observer = partial(self._emit_mcp_progress, call["name"], step, call["id"], effect_at, publish)
                    with observe_mcp_progress(observer) if publish or self._on_tool_activity else nullcontext():
                        exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
            elif code_search is not None:
                from wairu.plugins.builtin.semantiscan import bound_workspace_text_search

                with bound_workspace_text_search(code_search):
                    exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
            elif revisioned_read or track_whole_file_revision or whole_file is not None or (tool_source is None and receipts and call["name"] == "read_file"
                    and retains_whole_file_source(receipts) and _is_builtin_whole_file_reader(tool_def)):
                from wairu.plugins.builtin.shell import bound_whole_file_read, track_text_read

                bound_token = bound_whole_file_read.set(whole_file)
                try:
                    with track_text_read(source=bool(whole_file_edit_path) or track_whole_file_revision
                                         or retains_whole_file_source(receipts),
                                         revision=track_whole_file_revision, return_revision=revisioned_read):
                        exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
                finally:
                    bound_whole_file_read.reset(bound_token)
            elif tool_source is None:
                exec_result = await execute_tool(tool_def, execution_arguments, retry_policy=tool_retry)
            elif isinstance(tool_source, PeerMessenger):
                # Bind the caller to the original provider message and wire call at dispatch.
                send_peer = partial(
                    tool_source.send, self._llmcore, self._session_id, call["id"], execution_arguments,
                    expected_request_id=self._assistant_message_id, tool_name=call["name"],
                )
                exec_result = await _run_tool_invocation(send_peer, call["name"])
            else:
                if (repeatable_file_read and isinstance(receipts, RecordedWorkerTurn)
                        and receipts.opened.get("required_read_page_defaults") is True
                        and call["name"] in {"read_file_lines", "read_file_ranges"}):
                    from wairu.sessions.swarm_evidence import assigned_read_page

                    apply_page_defaults = partial(assigned_read_page, receipts.workspace, receipts.worker.required_reads)
                    if call["name"] == "read_file_lines":
                        proposed_arguments = apply_page_defaults(proposed_arguments)
                    elif isinstance(ranges := proposed_arguments.get("ranges"), list):
                        proposed_arguments = {**proposed_arguments, "ranges": [
                            apply_page_defaults(item) if isinstance(item, dict) else item for item in ranges
                        ]}
                exec_result = await execute_source_tool(
                    tool_source,
                    call["name"],
                    proposed_arguments,
                    retry_policy=tool_retry,
                )
            if file_effect is not None and file_effect.sequence is None and tool_effect_ok(call["name"], exec_result):
                raise UnsettledTurn("file_admission_unavailable", "The native file write has no recorded start")
            if exec_result.get("error_code") == "outcome_unknown":
                await self._emit_tool_activity(call["name"], call["arguments"], "error")
                raise _unconfirmed_mcp_tool(call["name"])
            if (receipts and (receipts.opened.get("live_grep_source_history") is True or saved_grep_reads_enabled(receipts))
                    and tool_source is None
                    and not (has_tool_hooks or planning_read) and tool_def.execution_target != "remote"
                    and not tool_def.requires_approval and _is_builtin_grep(tool_def) and exec_result["success"]):
                from wairu.sessions.darwin_source_history import grep_source_cursors

                if (isinstance(grep_page := exec_result.get("result"), dict) and "error" not in grep_page
                        and grep_source_cursors(grep_page, Path(receipts.workspace))):
                    exec_result["local_grep_observation"] = True
            saved_worker_reads = receipts is not None and worker_saved_text_enabled(receipts)
            compact_worker_reads = (isinstance(receipts, RecordedWorkerTurn)
                                    and "compact_tool_annotations" in receipts.opened)
            numbered = call["name"] == "read_file_lines" and (
                (tool_source is None and _is_builtin_file_reader(tool_def))
                or ((saved_worker_reads or compact_worker_reads)
                    and _direct_numbered_reader(tool_def, tool_source, worker=True))
            )
            editor_page = tool_source is None and call["name"] == READ_EDITOR_TOOL and is_editor_line_reader(tool_def)
            if (
                receipts and (numbered or editor_page)
                and exec_result["success"] and exec_result["result"].get("revision")
            ):
                exec_result["file_page"] = True
                read_key = receipts.call_key(step, call["id"])
                if (numbered and receipts.opened.get("compact_numbered_feedback") is True
                        and self.supports_native_tool_feedback()
                        and (stage_page_read or receipts.effects.get(read_key, {}).get("proof") == {"local_read": True})):
                    exec_result["compact_line_json"] = True
                source_path = exec_result["result"].get("path")
                if (numbered and not (has_tool_hooks or planning_read) and receipts.step_scoped
                        and tool_def.execution_target != "remote" and isinstance(source_path, str)
                        and (saved_worker_reads or (
                            receipts.stream_category == "coding" and saved_numbered_reads_enabled(receipts.coding_rolling_policy)
                        ))):
                    workspace, path = Path(saved_text_root(receipts)), Path(source_path)
                    if path != workspace and path.is_relative_to(workspace):
                        exec_result["local_text_source"] = path.relative_to(workspace).as_posix()
            if (
                _is_builtin_range_reader(tool_def) and exec_result["success"]
                and (tool_source is None or isinstance(receipts, RecordedWorkerTurn))
                and isinstance(exec_result.get("result"), dict) and "results" in exec_result["result"]
            ):
                if receipts is None:
                    exec_result["classify_source_ranges"] = True
                elif (receipts.opened.get("host_tool_validation") in COMPACT_RANGE_FEEDBACK_POLICIES
                      and receipts.effects.get(receipts.call_key(step, call["id"]), {}).get("proof") == {"local_read": True}):
                    exec_result["compact_range_feedback"] = True
                    if receipts.opened["host_tool_validation"] in SOURCE_RANGE_OUTCOME_POLICIES:
                        exec_result["classify_source_ranges"] = True
            if (
                receipts and tool_source is None and call["name"] == "search_code"
                and _is_builtin_code_tool(tool_def, "search_code") and exec_result["success"]
            ):
                exec_result["workspace_search"] = True
            if (
                receipts and receipts.stream_category == "coding" and receipts.step_scoped
                and tool_source is None and not has_tool_hooks and call["name"] == "read_file"
                and _is_builtin_whole_file_reader(tool_def) and exec_result["success"]
                and valid_local_text_result(exec_result["result"])
            ):
                exec_result["local_text_read"] = True
                saved_text = retains_whole_file_source(receipts)
                if saved_text or track_whole_file_revision or whole_file_edit_path:
                    from wairu.plugins.builtin.shell import LocalTextRead

                    result = exec_result["result"]
                    if type(result) is LocalTextRead and result.source.is_relative_to(receipts.workspace):
                        relative_source = result.source.relative_to(receipts.workspace).as_posix()
                        if saved_text:
                            exec_result["local_text_source"] = relative_source
                        if track_whole_file_revision:
                            exec_result["local_text_observation"] = {"path": relative_source, "revision": result.revision}
                        if relative_source == whole_file_edit_path and result.get("revision_status") == "complete":
                            exec_result["local_text_edit_source"] = relative_source
            if undo_snapshot is not None and not _mutation_succeeded(exec_result):
                # The tool failed (or reported an error): usually nothing
                # was mutated and the snapshot would make /undo a no-op
                # that eats a real snapshot — but a handler can fail
                # AFTER partially writing (truncate + ENOSPC/EIO), so the
                # snapshot is dropped only when the target is verifiably
                # unchanged from its pre-image.
                await asyncio.to_thread(self._undo_manager.discard_if_unchanged, undo_snapshot)
            # F3: post_tool hook gets a result summary; exit ignored.
            if (receipts and isinstance(tool_source, MCPToolSource) and exec_result["success"]
                    and receipts.opened.get("mcp_output") == MCP_OUTPUT_VERSION):
                exec_result = await asyncio.to_thread(
                    retain_mcp_output, receipts, call["name"], tool_def.handler.mcp_contract, exec_result,
                    retain_inline=self._is_tool_allowed(READ_MCP_OUTPUT),
                )
            hook = None
            if not planning_read and self._hooks and self._hooks.has_post_tool:
                invocation = (name, risk, exec_result)
                if post_tool is None:
                    hook = await observe_post_tool_hook(self._hooks, *invocation)
                else:
                    post_tool.append(invocation)
            ok = tool_effect_ok(call["name"], exec_result)
            shell_exit = shell_activity_details(call["name"], exec_result)
            if recorder and receipts is None:
                recorder.tool_event("effect.succeeded" if ok else "effect.failed", ref,
                                    **({"hook": hook.trace_fields("post_tool")} if hook is not None else {}))
            result = {"tool_name": call["name"], "call_id": call["id"], **exec_result}
            activity = ObservedToolArguments(shell_exit or activity_arguments, time.perf_counter_ns() - activity_started_ns,
                                             exec_result.get("result"), **tool_error_summary(result))
            activity.update(source_range_summary(call["name"], exec_result))
            status = "detached" if shell_detached(call["name"], exec_result) else "success" if ok else "error"
            logger.log(logging.INFO if ok else logging.WARNING, "Tool %s %s", tool_def.name, status)
            if not (foreground and status == "detached"):
                if observed_activity is not None:
                    observed_activity.append((activity, status))
                elif not (shell_exit and receipts):
                    await self._emit_tool_activity(call["name"], activity, status)
            round_results.append(result)
            tools_executed.append(result)
        return round_results

    async def _confirm_editor_handoff(self, receipts, step, call, definition, offer):
        if self.editor_handoff is None:
            raise UnsettledTurn("editor_handoff_pending", "Resume the reviewed edit from an ACP editor")
        request = receipts.requests[receipts.call_key(step, call["id"])]
        patch = None
        if call["name"] == PATCH_FILES:
            patch = bound_patch(definition)
            try:
                scoped = patch is not None and await asyncio.to_thread(patch.confirm_scope, offer["files"])
            except (OSError, ValueError, RuntimeError):
                scoped = False
            if not scoped:
                raise UnsettledTurn("editor_handoff_changed", "The approved patch paths changed or left the editor workspace")
        else:
            target = mutation_target_path(call["name"], call["arguments"], definition=definition) if local_edit(definition) else None
            if target != request["file"]["path"]:
                raise UnsettledTurn("editor_handoff_changed", "The approved editor edit target is no longer in scope")
        confirmed = await self.editor_handoff(request, **({"versioned": offer["versioned"]} if "versioned" in offer else {}))
        if confirmed == EDITOR_EDIT_CONFLICT:
            return editor_handoff_result(call["id"], call["name"], request, offer, False, conflict=True)
        if confirmed and patch is not None and not await asyncio.to_thread(patch.confirm_saved, offer["files"]):
            raise UnsettledTurn("editor_handoff_unverified", "The saved patch paths or permissions differ from the reviewed images")
        return editor_handoff_result(call["id"], call["name"], request, offer, confirmed)

    @staticmethod
    def _can_supervise_verifier(receipts, step, call, shell) -> bool:
        from wairu.sessions.process_jobs import fits_supervised_shell
        from wairu.sessions.required_check import matches_turn_verifier_call

        if (receipts.opened.get("supervise_required_check") is not True
                or not matches_turn_verifier_call(receipts, step, call)):
            return False
        arguments = call["arguments"]
        return fits_supervised_shell(
            arguments["command"], timeout_seconds=arguments.get("timeout") or shell.timeout, pipefail=shell.pipefail,
        )

    def _foreground_binding(self, definition, receipts, step, call, *, recover=False, defer_supervisor=False):
        from wairu.sessions.foreground_jobs import ForegroundCommand, capture_foreground_output
        from wairu.sessions.local_process import valid_output_tail_lines
        from wairu.sessions.process_jobs import DEFAULT_FOREGROUND_START_RETRIES, START_GRACE
        from wairu.sessions.python_failure_sites import python_verifier_diagnostics
        from wairu.sessions.pytest_output import observes_pytest_verifier_cases

        tail_lines = call["arguments"].get("output_tail_lines", 0)
        key = receipts.call_key(step, call["id"])
        if (
            not receipts.step_scoped or receipts.stream_category != "coding" or not _is_builtin_shell(definition)
            or getattr(definition, "execution_target", None) == "remote"
            or receipts.approvals.get(key, {}).get("approved") is not True
            or str(Path.cwd().resolve()) != receipts.workspace
            or not valid_output_tail_lines(tail_lines)
        ):
            return None
        shell = definition.handler.__self__
        implicit_verifier = defer_supervisor and self._can_supervise_verifier(receipts, step, call, shell)
        require_attachment = implicit_verifier and receipts.opened.get("keep_verifier_attached") is True
        if not (recover or shell.managed_foreground or implicit_verifier):
            return None
        proof = receipts.effects.get(key, {}).get("proof") or {}
        spec_item = None
        verification = receipts.opened.get("spec_workflow_scope", {}).get("verification_item", {})
        if "inputs" in verification:
            from wairu.spec_verification import supervised_spec_item

            if recover:
                if "spec_verifier_item_sha256" not in proof:
                    raise UnsettledTurn("outcome_unknown", "The original job has no execution-time spec observations")
            elif not implicit_verifier:
                return None
            spec_item = supervised_spec_item(receipts.opened, call)
            if spec_item is None:
                return None
        edit_plan = None
        if observes_verifier_edits(receipts, "effect.started", {"step": step, "call_id": call["id"]}):
            if recover and "verifier_edit_plan_sha256" not in proof:
                raise UnsettledTurn("outcome_unknown", "The original job has no execution-time edit observations")
            if recover or defer_supervisor:
                edit_plan = verifier_edit_plan(receipts)
        jobs = ProcessJobs(
            receipts.journal, receipts.workspace, receipts.parent or f"headless-{receipts.id}",
            startup_timeout_seconds=shell.config.get("job_startup_timeout_seconds", START_GRACE),
            foreground_start_retries=shell.config.get("job_foreground_start_retries", DEFAULT_FOREGROUND_START_RETRIES),
        )
        policy = receipts.opened.get("host_tool_validation")
        capture = (
            partial(capture_foreground_output, receipts)
            if policy in FOREGROUND_OUTPUT_ARTIFACT_POLICIES else None
        )
        return ForegroundCommand(
            jobs, recorded_job_id(receipts.id, step, call["id"]), receipts.id, shell.max_output,
            detach_after_seconds=0 if require_attachment or spec_item is not None else shell.detach_after_seconds,
            env=shell.command_environment(), pipefail=shell.pipefail,
            tail_lines=tail_lines, capture_output=capture,
            spill_minimum=MODEL_SPILL_MINIMUM if receipts.output_reader_enabled else None,
            capture_test_counts=policy in CAPTURED_TEST_COUNTS_POLICIES,
            capture_pytest_failures=policy in PYTEST_FAILURE_DETAILS_POLICIES,
            test_policy=shell_test_summary_policy(policy),
            defer_supervisor=defer_supervisor,
            verifier_edit_plan=edit_plan,
            spec_verifier_item=spec_item,
            require_attachment=require_attachment,
            workspace_shell=shell.workspace_shell,
            python_verifier_diagnostics=python_verifier_diagnostics(receipts, step, call, shell.allowed_dirs),
            capture_pytest_cases=observes_pytest_verifier_cases(receipts, step, call),
        )

    @staticmethod
    async def _settled_shell_feedback(receipts, shell, arguments, payload, *, step, call_id, workspace_matches=True):
        policy = receipts.opened.get("host_tool_validation")
        if policy in SHELL_TEST_FEEDBACK_POLICIES:
            from wairu.sessions.test_output import annotate_shell_test_result

            payload = annotate_shell_test_result(
                payload, arguments=arguments if policy in SHELL_TEST_RETRY_POLICIES else None,
                test_policy=shell_test_summary_policy(policy),
            )
        if workspace_matches and policy in SHELL_WORKSPACE_FEEDBACK_POLICIES:
            payload = shell_workspace_feedback(arguments["command"], payload, Path(receipts.workspace), shell.allowed_dirs)
        if workspace_matches and policy in COMPILER_ERROR_LOCATIONS_POLICIES:
            from wairu.sessions.compiler_feedback import DEFAULT_COMPILER_PREFIX_BYTES, compiler_error_locations

            if (type(payload.get("returncode")) is int and payload["returncode"] > 0
                    and payload.get("timed_out") is False):
                artifacts = payload.get("output_artifacts")
                prefixes: dict[str, bytes] = {}
                for stream in ("stderr", "stdout"):
                    record = artifacts.get(stream) if isinstance(artifacts, dict) else None
                    if not isinstance(record, dict) or not record.get("artifact_id"):
                        continue
                    size, offset = record.get("retained_bytes"), record.get("source_offset", 0)
                    if (type(size) is not int or not 0 < size <= 262144
                            or type(offset) is not int or offset != 0):
                        continue
                    try:
                        prefix = read_artifact(receipts.output_directory, record, 0, min(size, DEFAULT_COMPILER_PREFIX_BYTES))
                    except (OSError, ValueError):
                        continue
                    if prefix:
                        prefixes[stream] = prefix
                locations = compiler_error_locations(
                    arguments["command"], payload, Path(receipts.workspace), shell.allowed_dirs,
                    retained_prefixes=prefixes,
                )
                if locations:
                    payload["compiler_locations"] = locations
        failure_policy = receipts.opened.get("repeated_tool_failure")
        if (failure_policy in (RETAINED_PYTEST_COLLECTION_FAILURE_POLICY, PYTEST_TARGET_FAILURE_POLICY)
                and payload.get("returncode") == 2 and payload.get("timed_out") is False and payload.get("output_artifacts")):
            from wairu.sessions.pytest_output import (
                PYTEST_COLLECTION_FINGERPRINTS,
                retained_pytest_collection_fingerprints,
            )

            fingerprints = await asyncio.to_thread(retained_pytest_collection_fingerprints, receipts.output_directory, payload)
            if fingerprints:
                payload = {**payload, PYTEST_COLLECTION_FINGERPRINTS: fingerprints}
        if (failure_policy == PYTEST_TARGET_FAILURE_POLICY
                and payload.get("returncode") == 4 and payload.get("timed_out") is False):
            from wairu.sessions.pytest_output import PYTEST_TARGET_FAILURE, recorded_pytest_target_failure

            target_failure = await asyncio.to_thread(recorded_pytest_target_failure, receipts.output_directory, payload)
            if target_failure:
                payload = {**payload, PYTEST_TARGET_FAILURE: target_failure}
        if workspace_matches and receipts.opened.get("headless_repair_progress"):
            from wairu.sessions.repair_progress import repair_regression

            if regression := repair_regression(receipts, step, {"name": "run_command", "id": call_id,
                                                                "arguments": arguments}, payload):
                payload = {**payload, "repair_regression": regression}
        return payload

    async def _execute_foreground(self, tool, arguments, foreground, receipts, step, call_id, *, start_foreground):
        from wairu.sessions.foreground_jobs import foreground_command

        token = foreground_command.set(foreground)
        try:
            admission = await execute_tool(tool, arguments)
        finally:
            foreground_command.reset(token)
        if admission["success"] and admission["result"].get("job_id") == foreground.job_id:
            if start_foreground is not None:
                try:
                    effect_at = await start_foreground()
                except ShellGrantExpired as exc:
                    await foreground.cancel()
                    return tool_failure("approval_expired", str(exc))
                grant = receipts.approvals.get(receipts.call_key(step, call_id), {}).get("shell_grant")
                try:
                    await foreground.recover(
                        arguments["command"], allow_launch=True,
                        before_launch=(partial(require_current_shell_grant, workspace=receipts.workspace,
                                               parent=receipts.parent, grant=grant) if grant else None),
                    )
                except (CancellationQueued, HeadlessPauseQueued):
                    raise
                except (ValueError, OSError, sqlite3.Error) as exc:
                    raise UnsettledTurn("outcome_unknown", f"Could not launch foreground job {foreground.job_id}. {exc}") from exc
            else:
                effect_at = receipts.effect_sequences[receipts.call_key(step, call_id)]
            result = await self._collect_foreground(foreground, step, call_id, effect_at)
            result = await self._settled_shell_feedback(receipts, tool.handler.__self__, arguments, result,
                                                        step=step, call_id=call_id)
            return self._with_shell_outputs({"success": True, "result": result})
        return admission

    async def _collect_foreground(self, foreground, step, call_id, effect_at):
        try:
            row = await asyncio.to_thread(foreground.inspect)
            activity = {"job_id": foreground.job_id, "step": step, "call_id": call_id}
            if row["attachment"] == "foreground" and row["state"] in ("queued", "running"):
                if row.get("attachment_required"):
                    activity["attachment_required"] = True
                await self._emit_tool_activity("run_command", activity, "foreground")
            observer = partial(self.observe_foreground_shell, step, call_id, effect_at) if self.observe_foreground_shell else None
            result = await foreground.collect(observer)
            if result["status"] == "detached":
                if reason := result.get("detach_reason"):
                    activity["detach_reason"] = reason
                await self._emit_tool_activity("run_command", activity, "detached")
            return result
        except asyncio.CancelledError:
            await foreground.cancel()
            raise
        except (CancellationQueued, HeadlessPauseQueued):
            raise
        except (ValueError, OSError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", f"Could not settle foreground job {foreground.job_id}. {exc}") from exc

    async def _execute_recorded_shell(
        self, tool, arguments, receipts: CodingReceipts, retry_policy: RetryPolicy | None,
        *, step: int, call_id: str,
    ) -> dict[str, Any]:
        from wairu.plugins.builtin.shell import (
            shell_execution_cwd, shell_exit_receipt, shell_output_excerpt, shell_output_sink, shell_process_sample,
            shell_resource_usage,
        )
        from wairu.sessions.shell_recovery import local_shell_proof
        from wairu.sessions.python_failure_sites import python_verifier_diagnostics
        from wairu.sessions.pytest_output import observes_pytest_verifier_cases
        from wairu.sessions.test_output import CapturedTestTails, retain_test_observations

        if not _is_builtin_shell(tool):
            return await execute_tool(tool, arguments, retry_policy=retry_policy)
        key = receipts.call_key(step, call_id)
        saw_exit = False
        preview = None
        resource_usage = None
        before_inputs = None

        def observe_output(fd, data):
            if preview is not None:
                preview.append(fd, data)
            if captured is not None:
                captured.append(fd, data)

        def observe_usage(usage):
            nonlocal resource_usage
            resource_usage = usage

        async def record_exit(payload: dict[str, Any]) -> None:
            nonlocal saw_exit
            saw_exit = True
            if preview is not None:
                preview.finish(resource_usage)
            if captured is not None:
                tails = captured.text()
                payload = retain_test_observations(
                    payload, tails, capture_pytest_failures=policy in PYTEST_FAILURE_DETAILS_POLICIES,
                    capture_pytest_cases=capture_pytest_cases,
                    test_policy=shell_test_summary_policy(policy),
                )
                if python_diagnostics:
                    payload = python_diagnostics(payload, prefixes=captured.prefixes(), tails=tails)
            payload = await self._settled_shell_feedback(
                receipts, tool.handler.__self__, arguments, payload, step=step, call_id=call_id,
                workspace_matches=workspace_matches,
            )
            result = self._with_shell_outputs({"success": True, "result": payload})
            result = {"tool_name": "run_command", "call_id": call_id, **result}
            recover_command = cwd is not None and shell_receipt_allowed(self._llmcore, arguments["command"], result)
            task_digest = None
            observed_inputs = None
            if item:
                from wairu.spec_verification import observe_verified_tasks

                root = Path(receipts.workspace)
                if inputs:
                    after_inputs = await asyncio.to_thread(observe_check_inputs, root, inputs, observed_paths)
                    observed_inputs = {"before": before_inputs, "after": after_inputs}
                task_digest = await asyncio.to_thread(observe_verified_tasks, root, item)
            await receipts.add_call(
                "tool.result", step, call_id,
                result=result, executed=True,
                pending=None, shell_completion=receipts.effect_sequences[key],
                **({"resource_usage": resource_usage} if resource_usage is not None else {}),
                **({"local_shell_workspace": str(cwd)} if recover_command else {}),
                **({"spec_tasks_sha256": task_digest} if task_digest is not None else {}),
                **({"spec_check_inputs": observed_inputs} if observed_inputs is not None else {}),
            )

        eligible = (
            receipts.step_scoped and getattr(tool, "execution_target", None) != "remote"
            and receipts.approvals.get(key, {}).get("approved") is True
        )
        workspace_matches = eligible and str(Path.cwd().resolve()) == receipts.workspace
        item = receipts.opened.get("spec_workflow_scope", {}).get("verification_item") if workspace_matches else None
        inputs = item.get("inputs") if item else None
        if inputs:
            from wairu.spec_check_inputs import observe_check_inputs
            from wairu.spec_verification import verification_inputs

            observed_paths = verification_inputs(item)
        policy = receipts.opened.get("host_tool_validation")
        call = {"name": "run_command", "id": call_id, "arguments": arguments}
        python_diagnostics = (python_verifier_diagnostics(receipts, step, call, tool.handler.__self__.allowed_dirs)
                              if workspace_matches else None)
        capture_pytest_cases = workspace_matches and observes_pytest_verifier_cases(receipts, step, call)
        captured = (CapturedTestTails(capture_prefix=bool(python_diagnostics))
                    if eligible and (policy in CAPTURED_TEST_COUNTS_POLICIES or python_diagnostics or capture_pytest_cases)
                    else None)
        cwd = None
        if (workspace_matches and saved_commands_enabled(receipts.coding_rolling_policy)
                and (proof := receipts.effects.get(key, {}).get("proof"))
                and proof == local_shell_proof({"name": "run_command", "id": call_id, "arguments": arguments})):
            cwd = Path(receipts.workspace)
        minimum = MODEL_SPILL_MINIMUM if receipts.output_reader_enabled else None
        quota = WorkspaceOutputQuota(receipts.journal, receipts.workspace)
        async with ShellOutputSpill(receipts.output_directory, minimum=minimum, quota=quota).open() as spill:
            if eligible and self.start_shell_output is not None and (sequence := receipts.effect_sequences.get(key)):
                preview = self.start_shell_output(receipts, step, sequence, call_id)
            if preview is not None or captured is not None:
                spill.observe = observe_output
            token = shell_output_sink.set(spill)
            cwd_token = shell_execution_cwd.set(cwd)
            exit_token = shell_exit_receipt.set(record_exit if eligible else None)
            excerpt_token = shell_output_excerpt.set(receipts.shell_output_excerpt)
            usage_token = shell_resource_usage.set(observe_usage if eligible else None)
            sample_token = shell_process_sample.set(getattr(preview, "observe_process_sample", None))
            try:
                if inputs:
                    before_inputs = await asyncio.to_thread(observe_check_inputs, Path(receipts.workspace), inputs, observed_paths)
                result = await execute_tool(tool, arguments, retry_policy=retry_policy if not eligible else None)
            finally:
                shell_process_sample.reset(sample_token)
                shell_resource_usage.reset(usage_token)
                shell_output_excerpt.reset(excerpt_token)
                shell_exit_receipt.reset(exit_token)
                shell_execution_cwd.reset(cwd_token)
                shell_output_sink.reset(token)
                if preview is not None:
                    preview.finish()
        if saw_exit:
            if key not in receipts.results:
                raise UnsettledTurn("outcome_unknown", "Could not commit the observed shell exit for this call")
            # Preserve the exact result committed at the shell boundary.
            return {field: value for field, value in receipts.results[key]["result"].items()
                    if field not in {"tool_name", "call_id"}}
        return self._with_shell_outputs(result)

    @staticmethod
    def _with_shell_outputs(result: dict[str, Any]) -> dict[str, Any]:
        if result["success"] and (outputs := result["result"].get("output_artifacts")):
            return {
                **result, "output_artifacts": outputs,
                "result": {field: value for field, value in result["result"].items() if field != "output_artifacts"},
            }
        return result

    async def _moderate_input(self, message: str) -> Optional[Any]:
        """Pre-flight moderation of the turn input (SF-1).

        Args:
            message: The user/goal message about to be sent to the model.

        Returns:
            The blocking ``ModerationDecision`` when moderation is enabled and
            the input is BLOCKED; ``None`` when moderation is disabled, the
            input is empty, or the decision allows it.  Fail-safe (gateway
            error while enabled ⇒ BLOCK) is preserved by the guard's
            ``moderate()`` delegate and is NOT swallowed here.
        """
        if self._moderation is None or not message or not message.strip():
            return None
        decision = await self._moderation.check(message, context="input")
        return None if decision.allowed else decision

    async def _moderate_model_output(
        self,
        response_text: str,
        tool_calls: list[dict[str, Any]],
    ) -> Optional[str]:
        """Post-flight moderation of the model output before tool execution (SF-1).

        Moderates a rendering of the model's output for this round — its
        visible text plus the tool calls it wants to make — so a harmful
        response is caught even when the assistant content is empty (a pure
        tool-call response).

        Args:
            response_text: The assistant's visible text for this round.
            tool_calls: The extracted tool calls about to be executed.

        Returns:
            The block reason string when moderation is enabled and the output
            is BLOCKED; ``None`` when disabled or allowed.  Fail-safe is
            preserved (a gateway error ⇒ a BLOCK reason).
        """
        if self._moderation is None:
            return None
        text = _render_model_output(response_text, tool_calls)
        if not text.strip():
            return None
        decision = await self._moderation.check(text, context="output")
        return None if decision.allowed else decision.reason

    async def _moderation_blocked_round(
        self,
        tool_calls: list[dict[str, Any]],
        reason: str,
    ) -> list[dict[str, Any]]:
        """Build the all-blocked result set for a moderation-blocked round (SF-1).

        Emits one ``"error"`` tool-activity per call and returns a result dict
        per call carrying ``{"error": "blocked by moderation: <reason>"}`` —
        no tool handler runs.  The results feed back through the normal path
        so the model sees the block.
        """
        round_results: list[dict[str, Any]] = []
        for call in tool_calls:
            logger.warning("Moderation blocked tool execution")
            await self._emit_tool_activity(call["name"], call["arguments"], "error")
            round_results.append(
                {
                    "tool_name": call["name"],
                    "call_id": call["id"],
                    **tool_failure("denied", f"blocked by moderation: {reason}"),
                }
            )
        return round_results

    async def _record_undo_snapshot(
        self,
        tool_def: Any,
        arguments: dict[str, Any],
        expected_post: str | None = None,
        *, publication_token: str | None = None,
    ) -> Optional[Any]:
        """Snapshot the pre-image of a mutating file tool call (F3 /undo).

        Runs off the event loop (file copy).  Returns the snapshot
        directory, or ``None`` when undo is disabled, the tool does not
        mutate a file, or snapshotting failed (never raises).
        """
        if self._undo_manager is None:
            return None
        tool_name = tool_def.name
        target = mutation_target_path(tool_name, arguments, definition=tool_def)
        if target is None:
            return None
        try:
            return await asyncio.to_thread(self._undo_manager.record, tool_name, target,
                                           expected_post=expected_post,
                                           **({"publication_token": publication_token} if publication_token is not None else {}))
        except Exception as e:
            logger.warning("Undo snapshot failed for %s: %s", tool_name, e)
            return None

    async def _build_approval_context(
        self,
        tool_def: Any,
        arguments: dict[str, Any],
        *,
        local: bool = True,
    ) -> ApprovalContext:
        """Assemble the :class:`ApprovalContext` for one gated tool call (F3).

        The preview reads the target file off the event loop. A read
        failure returns an unavailable preview to the caller.
        """
        preview: Optional[MutationPreview] = None
        try:
            if local:
                preview = await asyncio.to_thread(
                    compute_mutation_preview, str(tool_def.name), arguments, definition=tool_def
                )
        except Exception as e:
            logger.debug("Approval preview failed for %s: %s", tool_def.name, e)
        return ApprovalContext(
            tool_name=str(tool_def.name),
            risk_level=str(getattr(tool_def, "risk_level", "unknown")),
            preview=preview,
        )

    async def _request_approval(
        self,
        tool_def: Any,
        arguments: dict[str, Any],
        context: ApprovalContext,
    ) -> bool:
        """Invoke the approval callback with signature back-compat (F3).

        Callbacks declaring three or more positional parameters (or
        ``*args``) receive ``(tool_def, arguments, context)``; legacy
        two-parameter callbacks receive ``(tool_def, arguments)`` exactly as
        before.  No callback → denied.
        """
        callback = self._approval_callback
        if callback is None:
            return False
        if _callback_accepts_context(callback):
            return await callback(tool_def, arguments, context)
        return await callback(tool_def, arguments)

    def supports_native_tool_feedback(self) -> bool:
        """Whether the native tool-role feedback path may be used (R-2).

        ``False`` immediately when the config guard is ``"off"`` or ``"legacy"``. Otherwise
        the llmcore backend is probed once (result cached): support requires
        BOTH the ``Message`` model advertising the ``tool_call_id`` /
        ``tool_calls`` fields AND every chat entry the dispatcher uses
        (``chat``, plus ``chat_with_usage`` when present) explicitly
        declaring the additive ``extra_messages`` keyword — a bare
        ``**provider_kwargs`` catch-all does not count.  Any probe failure
        (old llmcore, uninspectable mock doubles) selects flattened feedback.
        """
        if self._tool_role_mode != "auto":
            return False
        if self._tool_role_support_cache is None:
            self._tool_role_support_cache = native_tool_feedback_supported(self._llmcore)
            logger.debug(
                "Tool-role protocol %s by llmcore backend",
                "supported" if self._tool_role_support_cache else "not supported",
            )
        return self._tool_role_support_cache

    def _retains_tool_requests(self) -> bool:
        return self.supports_native_tool_feedback() and self._supports_chat_field("retain_tool_requests")

    def _supports_required_feedback(self) -> bool:
        return self._supports_chat_field("required_tool_result_ids")

    def _supports_chat_field(self, field: str) -> bool:
        return _supports_chat_field(self._llmcore, field)

    def supports_required_read_tool(self) -> bool:
        if (self._member_route is None or not self._retains_tool_requests()
                or not self._supports_chat_field("tool_choice")
                or not _accepts_kwarg(getattr(self._llmcore, "chat_with_usage", None), "observe_tool_results")):
            return False
        from llmcore.providers.vllm_provider import VLLMProvider

        provider = self._llmcore.get_provider(self._member_route.instance)
        return isinstance(provider, VLLMProvider) and provider.supports_chat_http_observation

    def _native_response_repair_format(
        self, schema: ResponseSchema, provider: str | None, model: str | None, receipts: CodingReceipts | None,
        *, pinned: bool,
    ) -> dict | None:
        route = self._member_route
        if (self._coding_pool is not None or (route is not None and route.openrouter_quote)
                or (receipts is not None and receipts.opened.get("context_retry_target"))):
            return None
        response_format = schema.native_repair_format()
        if response_format is None:
            return None
        if route is None and not pinned:
            routing = self._llmcore.routing.settings()
            if routing.get("enabled") and any(
                routing.get(key) for key in ("default_pool", "default_lane", "classifier_chain")
            ):
                return None
        instance = (route.instance or route.provider) if route is not None else provider or self._provider
        adapter = self._llmcore.get_provider(instance)
        supports = getattr(adapter, "supports_chat_response_schema", None)
        model = route.model if route is not None else model or self._model or adapter.default_model
        return response_format if model and callable(supports) and supports(model) is True else None

    def recorded_output_options(self, output_limit, instance, model, reserve, *, reasoning_tokens=0) -> dict[str, Any]:
        """Restore the launch's output limit and context reserve for its pinned route."""
        options: dict[str, Any] = {}
        if output_limit is not None:
            options = direct_output_token_options(
                self._llmcore, instance, model, output_limit, reasoning_tokens=reasoning_tokens,
            )
        if reserve is not None:
            if not self._supports_chat_field("response_token_reserve"):
                raise UnsettledTurn("contract_changed", "The client cannot restore the recorded response-token reserve")
            options["response_token_reserve"] = reserve
        return options

    def _require_pool_input_policy(self, expected=None, *, input_limit=None) -> str:
        from wairu.sessions.pool_input import require_pool_input_policy

        pool = self._coding_pool
        if (pool is None or self._spend_guard is None or not pool.destination_bindings()
                or not _accepts_kwarg(self._llmcore.chat, "guarded_pool_input_recovery")
                or not self._supports_chat_field("require_guarded_context")):
            raise UnsettledTurn("contract_changed", "Pool input fallback requires pinned destinations and native recovery")
        return require_pool_input_policy(self._llmcore, expected, input_limit=input_limit)

    def worker_guarded_context_policy(self, protocol) -> dict[str, bool | int | str]:
        opening = protocol.get("require_guarded_opening_input", True)
        feedback = protocol.get("require_guarded_feedback_input", True)
        steering = protocol.get("retain_delivered_worker_steering", True)
        if type(opening) is not bool:
            raise ValueError("wairu.protocol.require_guarded_opening_input must be a boolean")
        if type(feedback) is not bool:
            raise ValueError("wairu.protocol.require_guarded_feedback_input must be a boolean")
        if type(steering) is not bool:
            raise ValueError("wairu.protocol.retain_delivered_worker_steering must be a boolean")
        cap = configured_pool_input_limit(protocol, "worker_pool_input_limit") if self._coding_pool is not None else 0
        if cap:
            if not opening:
                raise ValueError("A capped worker pool requires wairu.protocol.require_guarded_opening_input")
            policy = {"pool_input_limit": cap, "pool_input_policy": self._require_pool_input_policy(input_limit=cap)}
        else:
            policy = {}
        if opening and self._supports_chat_field("require_guarded_context"):
            return {"require_guarded_opening_input": True, "require_guarded_feedback_input": feedback,
                    "retain_delivered_worker_steering": steering, **policy}
        return {}

    def _extra_messages_supported(self) -> bool:
        """Whether image attachments can be carried this run (F12, cached).

        Attachments ride an ``extra_messages`` user message, so support only
        needs the ``Message`` model plus every chat entry the dispatcher uses
        explicitly declaring the additive ``extra_messages`` keyword (a bare
        ``**kwargs`` catch-all does not count).  Independent of the R-2 tool
        role guard: images work even when ``[wairu.protocol] tool_role=off``.
        """
        if self._extra_messages_support_cache is None:
            self._extra_messages_support_cache = self._detect_extra_messages_support()
        return self._extra_messages_support_cache

    def _detect_extra_messages_support(self) -> bool:
        """One-shot probe of the backend for ``extra_messages`` support."""
        try:
            from llmcore.models import Message  # noqa: F401
        except Exception:
            return False
        chat = getattr(self._llmcore, "chat", None)
        if chat is None or not _accepts_kwarg(chat, "extra_messages"):
            return False
        chat_with_usage = _usage_method(self._llmcore)
        if chat_with_usage is not None:
            return _accepts_kwarg(chat_with_usage, "extra_messages")
        return True

    def require_attachment_route(self, provider, model):
        from wairu.sessions.handoff_images import require_vision_route

        if (self._coding_pool or self._member_route or self._spend_guard
                or not self._extra_messages_supported()
                or not self._supports_chat_field("require_inline_images")):
            raise ValueError("Required images need a compatible direct Lite vision route")
        require_vision_route(self._llmcore, provider, model)

    def _build_attachment_messages(
        self, attachments: Optional[list[dict[str, Any]]]
    ) -> Optional[list[Any]]:
        """Build the inline-image feed message for a turn, or ``None`` (F12).

        Returns a single ``llmcore.models.Message`` (role USER, empty text)
        whose ``metadata["inline_images"]`` carries the attached images in the
        provider-agnostic convention, wrapped in a list for ``extra_messages``.
        ``None`` when there are no usable attachments, the backend cannot carry
        ``extra_messages``, or construction fails — the turn then proceeds
        text-only, byte-identically to an unattached turn.
        """
        if not attachments:
            return None
        images = [
            a for a in attachments if isinstance(a, dict) and ("data" in a or "url" in a)
        ]
        if not images:
            return None
        if not self._extra_messages_supported():
            logger.warning(
                "Image attachment(s) dropped: llmcore backend lacks extra_messages support"
            )
            return None
        try:
            from llmcore.models import Message, Role

            return [Message(role=Role.USER, content="", metadata={"inline_images": images})]
        except Exception as e:
            logger.warning("Attachment message construction failed (%s) — proceeding text-only", e)
            return None

    def _build_tool_feedback_messages(
        self,
        tool_calls: list[dict[str, Any]],
        round_results: list[dict[str, Any]],
        *, output_reader: bool = False, include_error_code: bool = False,
    ) -> Optional[list[Any]]:
        """Build the native tool-role feedback turn, or ``None`` (R-2).

        Returns ``llmcore.models.Message`` objects for ``extra_messages``:
        one assistant message carrying this round's tool calls in the
        OpenAI-normalized shape (``{"id", "type": "function", "function":
        {"name", "arguments"}}`` with JSON-string arguments), followed by
        one ``role="tool"`` message per result, paired via ``tool_call_id``.

        ``None`` when the protocol is off/unsupported or construction fails
        for any reason — the caller then falls back to the legacy
        :func:`format_tool_results_as_message` text block.
        """
        if not tool_calls or not self.supports_native_tool_feedback():
            return None
        try:
            from llmcore.models import Message, Role

            calls_payload = [
                {
                    "id": str(call["id"]),
                    "type": "function",
                    "function": {
                        "name": str(call["name"]),
                        "arguments": json.dumps(call["arguments"], default=str),
                    },
                }
                for call in tool_calls
            ]
            messages: list[Any] = [
                Message(role=Role.ASSISTANT, content="", tool_calls=calls_payload)
            ]
            for tr in round_results:
                content = format_tool_result_content(tr, include_error_code=include_error_code)
                if output_reader:
                    content = _append_output_references(content, tr.get("output_artifacts", {}))
                messages.append(
                    Message(
                        role=Role.TOOL,
                        content=content,
                        tool_call_id=str(tr.get("call_id", "")),
                    )
                )
            return messages
        except Exception as e:
            logger.warning(
                "Tool-role feedback construction failed (%s) — using legacy text path", e
            )
            return None

    async def _chat(
        self,
        message: str,
        system_prompt: str,
        *,
        tools: Optional[list[Any]],
        provider: Optional[str] = None,
        model: Optional[str] = None,
        route_options: dict[str, Any] | None = None,
        extra_messages: Optional[list[Any]] = None,
        window_record_text: Optional[str] = None,
        single_attempt: bool = False,
        required_tool_result_ids: tuple[str, ...] = (),
        require_inline_images: bool = False,
        history_handoff: Any = None,
        active_history_handoff: Any = None,
        tool_result_projections: tuple[Any, ...] = (),
        required_staged_tool_result_projections: tuple[Any, ...] = (),
        request_guidance: str | None = None,
        context_recovery: Any = None,
        session_input_pin: Any = None,
        completion_key: str | None = None,
        recorded_transport: Literal["buffered", "text", "tools"] | None = None,
    ) -> Any:
        """Call ``LLMCore.chat``, sending the system message only once (P5).

        Transient/rate-limit failures are retried with backoff per the
        dispatcher's retry policy (R-1); fatal errors propagate.

        With a ``context_window`` policy the windowed path is used instead:
        it bounds the replayed history per iteration (C-1).

        ``provider``/``model`` are per-call overrides (F5 smart router);
        ``None`` keeps the dispatcher defaults.

        ``extra_messages`` (R-2) are fully-formed ``llmcore.models.Message``
        objects submitted ahead of ``message`` (the native tool-role
        feedback turn); only passed to the backend when not ``None``, so
        every other call stays byte-identical.  ``window_record_text``
        replaces ``message`` in the bounded history of windowed mode (C-1)
        so tool output keeps counting toward the window.
        """
        if self._context_window is not None:
            return await self._windowed_chat(
                message,
                system_prompt,
                tools=tools,
                provider=provider,
                model=model,
                **({"route_options": route_options} if route_options else {}),
                extra_messages=extra_messages,
                window_record_text=window_record_text,
                **({"required_tool_result_ids": required_tool_result_ids} if required_tool_result_ids else {}),
            )

        system_message = None if self._system_message_sent else system_prompt

        async def _do_chat() -> Any:
            return await self._chat_once(
                message=message,
                system_message=system_message,
                tools=tools,
                save_session=True,
                provider=provider,
                model=model,
                **({"route_options": route_options} if route_options else {}),
                extra_messages=extra_messages,
                **({"required_tool_result_ids": required_tool_result_ids} if required_tool_result_ids else {}),
                **({"require_inline_images": True} if require_inline_images else {}),
                **({"history_handoff": history_handoff} if history_handoff is not None else {}),
                **({"active_history_handoff": active_history_handoff} if active_history_handoff is not None else {}),
                **({"tool_result_projections": tool_result_projections} if tool_result_projections else {}),
                **({"required_staged_tool_result_projections": required_staged_tool_result_projections}
                   if required_staged_tool_result_projections else {}),
                **({"request_guidance": request_guidance} if request_guidance is not None else {}),
                **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                **({"session_input_pin": session_input_pin} if session_input_pin is not None else {}),
                **({"completion_key": completion_key} if completion_key is not None else {}),
                **({"recorded_transport": recorded_transport} if recorded_transport is not None else {}),
            )

        if single_attempt or required_tool_result_ids or any(
            value is not None for value in (history_handoff, active_history_handoff, request_guidance, context_recovery)
        ):
            response = await _do_chat()
        else:
            schedule = self._recorded_capacity or self._request_schedule
            response = await retry_call(
                _do_chat, policy=self._retry_policy,
                delay_managed=schedule.handles_retry_delay if schedule else None,
            )
        self._system_message_sent = True
        return response

    async def _chat_once(
        self,
        *,
        message: str,
        system_message: Optional[str],
        tools: Optional[list[Any]],
        save_session: bool,
        staged: Any = None,
        pass_staged: bool = False,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        route_options: dict[str, Any] | None = None,
        extra_messages: Optional[list[Any]] = None,
        required_tool_result_ids: tuple[str, ...] = (),
        require_inline_images: bool = False,
        history_handoff: Any = None,
        active_history_handoff: Any = None,
        tool_result_projections: tuple[Any, ...] = (),
        required_staged_tool_result_projections: tuple[Any, ...] = (),
        request_guidance: str | None = None,
        context_recovery: Any = None,
        session_input_pin: Any = None,
        completion_key: str | None = None,
        recorded_transport: Literal["buffered", "text", "tools"] | None = None,
    ) -> str:
        """One ``LLMCore.chat`` call, streaming when possible (F2).

        An admitted native tool stream reads its complete reply from the
        persistent session. Other streamed calls are text-only.
        A legacy backend that raises
        ``TypeError`` on ``stream=`` (e.g. simple test doubles) permanently
        disables streaming for this dispatcher; a backend that ignores
        ``stream=True`` and returns a plain string is treated as
        non-streamed.

        Retries wrap this whole method: if a stream fails midway and is
        retried, tokens are re-emitted from the start of the response — the
        RETURNED text is always the final attempt's complete accumulation.

        Args:
            message: User-role message.
            system_message: System prompt for this call (or ``None``).
            tools: llmcore ``Tool`` list, or ``None``.
            save_session: Forwarded to ``LLMCore.chat``.
            staged: Value for ``explicitly_staged_items``.
            pass_staged: Whether to forward ``staged`` at all (the windowed
                path always passes the kwarg; the legacy path never does).
            provider: Per-call provider override (F5); ``None`` = default.
            model: Per-call model override (F5); ``None`` = default.
            extra_messages: Native tool-role feedback messages (R-2); the
                kwarg is only forwarded when not ``None`` — support was
                feature-detected before any caller builds these.

        Returns:
            The complete response text.
        """
        kwargs: dict[str, Any] = {
            "message": message,
            "session_id": self._session_id,
            "system_message": system_message,
            "provider_name": provider or self._provider,
            "model_name": model or self._model,
            "enable_rag": False,
            "save_session": save_session,
            "tools": tools,
            **(route_options or {}),
        }
        if pass_staged:
            kwargs["explicitly_staged_items"] = staged
        if extra_messages is not None:
            kwargs["extra_messages"] = extra_messages
        if required_tool_result_ids:
            kwargs["required_tool_result_ids"] = required_tool_result_ids
        if require_inline_images:
            kwargs["require_inline_images"] = True
        if history_handoff is not None:
            kwargs["history_handoff"] = history_handoff
        if active_history_handoff is not None:
            kwargs["active_history_handoff"] = active_history_handoff
        if tool_result_projections:
            kwargs["tool_result_projections"] = tool_result_projections
        if required_staged_tool_result_projections:
            kwargs["required_staged_tool_result_projections"] = required_staged_tool_result_projections
        if request_guidance is not None:
            kwargs["request_guidance"] = request_guidance
        if context_recovery is not None:
            kwargs["context_recovery"] = context_recovery
        if session_input_pin is not None:
            kwargs["session_input_pin"] = session_input_pin
        if completion_key is not None:
            kwargs["completion_key"] = completion_key
        if (tools or extra_messages) and self._retains_tool_requests():
            kwargs["retain_tool_requests"] = True
            if tools and self._tool_proposal_validator is not None:
                kwargs["validate_tool_proposal"] = self._tool_proposal_validator

        stream_options = {"recorded_transport": recorded_transport} if recorded_transport is not None else {}
        attempts = self._provider_attempts
        with self._provider_attempts.tracking() if attempts is not None else nullcontext():
            if attempts is not None:
                attempts.note_dispatch()
            if self._recorder is not None:
                with self._recorder.attempt(len(tools or []), len(extra_messages or []), len(staged or [])):
                    text = await self._send_chat_request(kwargs, **stream_options)
            else:
                text = await self._send_chat_request(kwargs, **stream_options)
            if attempts is not None:
                attempts.settle_first_text(streamed=self._last_response_streamed)
            return text

    async def _send_chat_request(
        self, kwargs: dict[str, Any], *, recorded_transport: Literal["buffered", "text", "tools"] | None = None,
    ) -> str:
        self._last_response_streamed = False
        self._stream_completion = None
        self._pending_recorded_usage = None
        self._observed_results = ()
        self.last_service = None
        self._assistant_message_id = None
        recorded_tool_stream = recorded_transport == "tools"
        if schedule := self._recorded_capacity or self._request_schedule:
            kwargs["request_schedule"] = schedule
        route = self._member_route
        verify_direct_destination = route is not None and route.destination_revision is not None and self._spend_guard is None
        if self._coding_pool:
            reactive = kwargs.get("context_recovery") is not None
            try:
                self._coding_pool.require_current(self._llmcore, self._spend_guard.output_limit, reactive=reactive)
            except ValueError as exc:
                raise UnsettledTurn("contract_changed", str(exc)) from exc
            kwargs.pop("provider_name", None)
            kwargs.pop("model_name", None)
            kwargs["pool"] = self._coding_pool.name
            if destinations := self._coding_pool.destination_bindings():
                kwargs["expected_destinations"] = destinations
        if route or self._request_schedule is not None or self._spend_guard is not None:
            if route:
                kwargs.update(route.request_options())
                if route.openrouter_quote:
                    kwargs["retain_tool_requests"] = True
                if destinations := route.destination_bindings():
                    if verify_direct_destination:
                        self._require_worker_destination(route)
                    if recorded_tool_stream or not verify_direct_destination:
                        if not self._supports_chat_field("expected_destinations"):
                            raise UnsettledTurn("contract_changed", "The worker requires native destination binding")
                        kwargs["expected_destinations"] = destinations
            if self._spend_guard is not None:
                kwargs["spend_guard"] = self._spend_guard
        if (route or self._request_schedule is not None or self._spend_guard is not None) and not recorded_tool_stream:
            result = await self._metered_chat(kwargs)
            if not isinstance(result, tuple) or len(result) != 2:
                if route:
                    raise RouteEvidenceError("Pinned route returned no usage envelope")
                from llmcore.routing.reservations import SpendUnconfirmed
                raise SpendUnconfirmed("Guarded transport returned no usage envelope")
            text, usage = result
            self._record_usage(usage, defer=bool(kwargs.get("completion_key")))
            if route:
                if verify_direct_destination:
                    self._require_worker_destination(route)
                service = self.last_service or {}
                if (
                    (service.get("adapter_provider", service.get("provider")), service.get("model"))
                    != (route.provider, route.model)
                    or (route.instance and service.get("configured_instance") != route.instance)
                ):
                    raise RouteEvidenceError("Completion did not confirm the pinned route")
            return text
        # Native feedback may stream when the turn selected a direct route.
        if (recorded_transport in ("tools", "text")
                or (recorded_transport is None and self._recorded_capacity is None and self._can_stream_chat(kwargs))):
            if recorded_tool_stream and self._observe_result_ids:
                kwargs["observe_tool_results"] = self._observe_result_ids
            chat = self._llmcore.chat
            keyed = "completion_key" in kwargs
            stream_args = {**kwargs, **self._provider_trace_options(chat, kwargs), "stream": True}
            # [wairu.protocol] stream_idle_seconds: a per-async-task monotonic
            # idle deadline around stream opening and draining for keyed
            # recorded direct streams. None keeps the legacy unbounded drain.
            from wairu.sessions.stream_idle import StreamIdleExpiry, attach_stream_idle_watchdog

            # An opted-in guarded stream starts its watchdog at adapter
            # entry, after it has waited for budget and route admission.
            guarded_idle = self._spend_guard is not None and self._guarded_stream_idle
            guard = (
                attach_stream_idle_watchdog(chat, stream_args, self._stream_idle_seconds, after_admission=guarded_idle)
                if keyed and (self._spend_guard is None or guarded_idle) else None
            )
            if _accepts_arguments(chat, stream_args):
                # [wairu.protocol] ONE idle deadline in the original task spans
                # stream opening and draining (aclosing inside), so the clock
                # is not reset between those steps. nullcontext keeps the
                # legacy unbounded behavior when the watchdog is off.
                try:
                    async with guard.guarded() if guard is not None else nullcontext():
                        try:
                            self._attempt_stream_text = 0
                            response = await chat(**stream_args)
                        except TypeError as exc:
                            if keyed:
                                raise UnsettledTurn("provider_outcome_unknown", "The recorded model stream could not be opened") from exc
                            raise
                        if hasattr(response, "__aiter__"):
                            try:
                                async with aclosing(response) if keyed else nullcontext():
                                    text = await self._consume_stream(response)
                            except UnsettledTurn:
                                raise
                            except RequiredContextOverflow:
                                raise
                            except Exception as exc:
                                if "context_recovery" in kwargs:
                                    from llmcore.context import ContextRequestRejected, ContextRetryRefused

                                    if isinstance(exc, (ContextRequestRejected, ContextRetryRefused)):
                                        raise
                                if keyed:
                                    if self._spend_guard and (status := self._spend_guard.failure_status(exc)):
                                        raise UnsettledTurn(status, str(exc)) from exc
                                    raise UnsettledTurn(
                                        "provider_outcome_unknown", "The recorded model stream did not finish",
                                    ) from exc
                                raise
                except StreamIdleExpiry as exc:
                    failure = UnsettledTurn(
                        "provider_outcome_unknown",
                        f"The recorded model stream made no model progress for {exc.idle_seconds:g} seconds",
                    )
                    # [wairu.protocol] headless_retry_idle_once: only a verified
                    # watchdog expiry may carry the automatic one-time resend
                    # marker; other timeouts and provider failures stay
                    # ordinary unsettled outcomes.
                    failure.stream_idle = True
                    failure.idle_text_chunks = max(exc.text_chunks, self._attempt_stream_text)
                    raise failure from exc
                except UnsettledTurn:
                    raise
                if not hasattr(response, "__aiter__"):
                    # Backend ignored stream=True → full non-streamed response.
                    if keyed:
                        raise UnsettledTurn("provider_outcome_unknown", "The recorded model request returned no stream")
                    await self._record_usage_from_context_info()
                    return response
                if keyed:
                    self._stream_completion = await self._read_stream_completion(kwargs, text)
                    if verify_direct_destination:
                        self._verify_worker_reply(route, self._stream_completion.usage)
                    self._record_usage(self._stream_completion.usage, defer=True)
                    return text
                await self._record_usage_from_context_info()
                return text
            if keyed:
                raise UnsettledTurn("contract_changed", "The client cannot open the recorded model stream")
        return await self._chat_nonstreaming(kwargs)

    def _require_worker_destination(self, route: MemberRoute) -> None:
        from llmcore.exceptions import ConfigError

        try:
            current = checked_destination(self._llmcore, route.target)
        except (ConfigError, ValueError) as exc:
            raise UnsettledTurn("contract_changed", "The admitted worker destination is unavailable") from exc
        if current != route.destination_revision:
            raise UnsettledTurn("contract_changed", "The admitted worker destination changed")

    def _verify_worker_reply(self, route: MemberRoute, usage) -> None:
        self._require_worker_destination(route)
        if (usage.adapter_provider, usage.configured_instance, usage.model) != (
            route.provider, route.instance, route.model,
        ) or getattr(usage, "destination_revision", None) != route.destination_revision:
            raise RouteEvidenceError("Completion did not confirm the pinned route")

    async def _read_stream_completion(self, kwargs, text):
        from llmcore.exceptions import LLMCoreError, SessionInputChanged

        try:
            saved = await self._llmcore.get_saved_chat_completion(kwargs["session_input_pin"], kwargs["completion_key"])
        except SessionInputChanged as exc:
            raise UnsettledTurn("history_changed", "The native stream no longer matches the saved session") from exc
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "The saved native stream could not be checked") from exc
        if saved is None or saved.stream_finish_reason is None or saved.assistant.content != text:
            raise UnsettledTurn("provider_outcome_unknown", "The native stream has no verified completed reply")
        return saved

    def _can_stream_chat(
        self, options: dict[str, Any], *, use_preferences: bool = True, recorded: bool = False,
    ) -> bool:
        return (
            (not use_preferences or (self._stream_text and self._on_token is not None))
            and options["tools"] is None
            and self._member_route is None and self._request_schedule is None and self._spend_guard is None
            and not options.get("required_tool_result_ids")
            and (recorded or "context_recovery" not in options)
            and (recorded or not any(key in options for key in ("history_handoff", "active_history_handoff", "request_guidance")))
        )

    async def _chat_nonstreaming(self, kwargs: dict[str, Any]) -> Any:
        """Non-streaming chat, preferring llmcore's usage-returning API (F12).

        ``chat_with_usage`` runs the exact same code path as ``chat()``
        (tools, session id, staged items, ``save_session`` all compose) but
        additionally returns the per-call :class:`llmcore.usage.ChatUsage`,
        which is folded into :attr:`usage_tally`.  Backends without it
        fall back to plain ``chat()`` when capability or argument binding
        rules out calling the usage API before dispatch.
        """
        required_context = kwargs.get("required_tool_result_ids") or (
            any(key in kwargs for key in (
                "history_handoff", "active_history_handoff", "tool_result_projections", "request_guidance", "context_recovery",
                "session_input_pin", "request_schedule",
            ))
        )
        metered = _usage_method(self._llmcore)
        if metered is not None and (required_context or _accepts_arguments(metered, kwargs)):
            result = await self._metered_chat(kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                text, usage = result
                self._record_usage(usage, defer=bool(kwargs.get("completion_key")))
                return text
            if required_context:
                raise ValueError("Required context returned no completion receipt")
            raise ValueError("The model call returned no usage result envelope")
        chat = self._llmcore.chat
        response = await chat(**kwargs, **self._provider_trace_options(chat, kwargs))
        await self._record_usage_from_context_info(defer=bool(kwargs.get("completion_key")))
        return response

    async def _metered_chat(self, kwargs):
        if self._observe_result_ids:
            kwargs = {**kwargs, "observe_tool_results": self._observe_result_ids}
        chat = self._llmcore.chat_with_usage
        result = await chat(**kwargs, **self._provider_trace_options(chat, kwargs))
        if self._observe_result_ids and isinstance(result, tuple) and len(result) == 2:
            self._observed_results = getattr(result[1], "tool_results", ())
        return result

    def _provider_trace_options(self, method, request):
        from wairu.sessions.recorded_provider import recorded_provider_options
        from wairu.sessions.recorded_throttle import throttle_observation_options

        options = self._recorder.provider_options(method, tool_catalog=request.get("tools") or ()) if self._recorder else {}
        options = throttle_observation_options(method, options)
        options = recorded_provider_options(method, options)
        if self._provider_attempts is not None:
            return self._provider_attempts.options(method, options)
        return options

    def _record_provider_usage_details(self, fields) -> None:
        route = UsageRoute.observed(fields.get("provider"), fields.get("model"), fields.get("configured_instance"))
        self._usage_tally.record_token_details(fields, route=route)
        self._usage_tally.record_reported_fee(fields.get("reported_cost_usd"), route=route)

    def _record_usage(self, usage: Any, *, trace_usage: bool = True, provider_tool: str | None = None,
                      defer: bool = False, sample: dict | None = None, source: str = "unclassified",
                      estimated_cost: float | Literal["current-card"] | None = "current-card") -> None:
        """Fold one ``ChatUsage``-shaped object into the tally (F12).

        Duck-typed (``prompt_tokens`` / ``completion_tokens`` / ``provider``
        / ``model`` attributes) so llmcore's ``ChatUsage`` and its
        ``ContextPreparationDetails`` both work.  All-``None`` counts record
        as an unmetered call. Provider tools share the tally while the main
        request retains ownership of conversation and trace state.
        """
        service = {
            key: value for key in ("provider", "model", "reported_model", "configured_instance")
            if isinstance(value := getattr(usage, key, None), str) and value
        }
        adapter = getattr(usage, "adapter_provider", None)
        provider = service.get("provider")
        if isinstance(adapter, str) and adapter:
            provider = adapter
            if self._coding_pool or self._member_route:
                service["adapter_provider"] = adapter
        if provider_tool is None:
            message_id = getattr(usage, "assistant_message_id", None)
            self._assistant_message_id = message_id if isinstance(message_id, str) and message_id else None
            self.last_service = service
            if defer:
                self._pending_recorded_usage = usage, source
                return
        else:
            self._usage_tally.record_provider_tool(provider_tool)
        route = UsageRoute.observed(provider, service.get("model"), service.get("configured_instance"))
        if sample is None and provider_tool is None:
            from wairu.sessions.provider_tool_usage import normalize_provider_usage

            if observed := normalize_provider_usage(getattr(usage, "provider_usage", None)):
                sample = {"source": "provider-reported", "fields": {**service, "provider": provider, **observed}}
        fields = {}
        if provider_tool is not None:
            from wairu.sessions.provider_tool_usage import provider_tool_sample

            fields, source = provider_tool_sample(usage)
            fee = fields.get("reported_cost_usd")
            self._usage_tally.record_token_details(fields, route=route)
            self._usage_tally.record_reported_fee(fee, route=route)
            prompt, completion = fields.get("prompt_tokens"), fields.get("completion_tokens")
        elif sample is not None:
            fields = sample["fields"]
            self._record_provider_usage_details(fields)
            prompt, completion = fields.get("prompt_tokens"), fields.get("completion_tokens")
            fee = fields.get("reported_cost_usd")
            source = "provider" if sample["source"] == "provider-reported" else "estimate"
        else:
            fee = getattr(usage, "reported_cost_usd", None)
            self._usage_tally.record_reported_fee(fee, route=route)
            prompt = getattr(usage, "prompt_tokens", None)
            completion = getattr(usage, "completion_tokens", None)
        if self._recorder is not None and trace_usage and provider_tool is None:
            self._recorder.usage(prompt, completion, source=source)
        has_prompt = type(prompt) is int and prompt >= 0
        has_completion = type(completion) is int and completion >= 0
        if not (has_prompt or has_completion):
            if self._worker_spend is not None:
                self._worker_spend.record(fee, None)
            self._usage_tally.record_unmetered(route=route)
            return
        complete = has_prompt and has_completion
        prompt_tokens = prompt if has_prompt else 0
        completion_tokens = completion if has_completion else 0
        cost = estimated_cost if estimated_cost != "current-card" else (
            estimate_usage_cost(self._llmcore, route, {
                **fields, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            }) if route and complete else None
        )
        if self._worker_spend is not None:
            self._worker_spend.record(fee, cost)
        self._usage_tally.record_call(
            prompt_tokens, completion_tokens, cost_usd=cost, route=route, complete=complete, source=source,
        )
        # S-3: best-effort per-correlation attribution.  No-op unless a
        # correlation scope is active (fly iteration / REPL turn) AND
        # llmcore ships the S-3-capable CostTracker; never raises.
        correlation.record_attribution(
            provider=service.get("configured_instance") or provider,
            model=service.get("model"),
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            session_id=self._session_id,
        )

    async def _record_usage_from_context_info(self, *, defer: bool = False) -> None:
        """Record usage from llmcore's per-session introspection cache (F12).

        Fallback for calls that bypass ``chat_with_usage`` (streamed
        responses, or llmcore versions without it).  Missing/broken details
        degrade to an unmetered call; never raises.
        """
        details: Any = None
        getter = getattr(self._llmcore, "get_last_interaction_context_info", None)
        if callable(getter):
            try:
                details = getter(self._session_id)
                if details is not None and inspect.isawaitable(details):
                    details = await details  # guard against mocks
            except Exception as e:
                logger.debug("Usage introspection failed: %s", e)
                details = None
        if details is None:
            if defer:
                from llmcore.usage import ChatUsage

                self._record_usage(ChatUsage(), defer=True)
                return
            self._usage_tally.record_unmetered()
            if self._worker_spend is not None:
                self._worker_spend.record(None, None)
            return
        self._record_usage(details, defer=defer, source="estimate")

    async def _consume_stream(self, chunks: Any) -> str:
        """Drain a streamed response, emitting each delta to ``on_token``."""
        from wairu.sessions.recorded_provider import record_first_stream_text

        parts: list[str] = []
        visible = False
        async for chunk in chunks:
            text = str(chunk) if chunk is not None else ""
            if not text:
                continue
            parts.append(text)
            # Immediate per-attempt visible-output marker: any nonempty
            # drained chunk counts, independent of batched sampling.
            self._attempt_stream_text = getattr(self, "_attempt_stream_text", 0) + 1
            if not self._suppress_model_text:
                if not visible and text.strip():
                    record_first_stream_text()
                    if self._recorder is not None:
                        self._recorder.first_stream_text()
                    if self._provider_attempts is not None:
                        self._provider_attempts.note_first_text()
                    visible = True
                record_live_text(text)
                if self._on_stream_preview is not None:
                    self._on_stream_preview(text)
                await self._emit_token(text)
        self._last_response_streamed = True
        return "".join(parts)

    async def _emit_token(self, text: str) -> None:
        """Invoke the ``on_token`` callback (sync or async); never raises."""
        if self._on_token is None:
            return
        try:
            result = self._on_token(text)
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            logger.debug("on_token callback failed: %s", e)

    async def _emit_mcp_progress(self, tool_name: str, step: int, call_id: str, effect_at: int | None,
                                 publish, progress: float, total: float | None) -> None:
        if publish is not None:
            publish(progress, total)
        fields = {"step": step, "call_id": call_id, "progress": progress, "total": total}
        if effect_at is not None:
            fields["effect_at"] = effect_at
        await self._emit_tool_activity(tool_name, fields, "progress")

    async def _emit_tool_activity(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
    ) -> None:
        """Invoke the ``on_tool_activity`` callback (sync or async); never raises."""
        if self._on_tool_activity is None:
            return
        try:
            result = self._on_tool_activity(tool_name, arguments, status)
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            logger.debug("on_tool_activity callback failed: %s", e)

    async def _windowed_chat(
        self,
        message: str,
        system_prompt: str,
        *,
        tools: Optional[list[Any]],
        provider: Optional[str] = None,
        model: Optional[str] = None,
        route_options: dict[str, Any] | None = None,
        extra_messages: Optional[list[Any]] = None,
        window_record_text: Optional[str] = None,
        required_tool_result_ids: tuple[str, ...] = (),
    ) -> Any:
        """Bounded-context ``LLMCore.chat`` call (C-1 sliding window).

        Instead of letting llmcore replay the full stored session history,
        the dispatcher keeps its own ``(role, content)`` history, selects
        the most recent turns within the policy caps, and sends them
        explicitly via ``explicitly_staged_items`` with
        ``save_session=False``.  The chat runs under the dispatcher's
        uniquely suffixed :attr:`session_id` (never the plain constructor
        id, which resumed sessions may have persisted history under via
        the legacy ``save_session=True`` path), so llmcore never has stored
        history to replay and the per-iteration system prompt is honored.
        The prompt payload is therefore provably bounded by
        ``max_history_turns`` / ``max_history_tokens`` /
        ``max_context_tokens`` (plus the constant-size system prompt and
        the current message).

        The system message is sent on **every** call — the llmcore-side
        session is stateless here, so the P5 send-once optimisation does
        not apply.  Retry semantics match the legacy path (R-1).

        Native tool-role feedback (R-2) composes with the window: the
        ``extra_messages`` are part of THIS prompt, so their content is
        folded into ``reserved_tokens`` (shrinking the replayed window
        accordingly), and the turn is recorded into the bounded history as
        ``window_record_text`` — the flattened legacy text form — so
        later windows replay tool output as plain user text (never orphan
        tool-role messages) with unchanged token accounting.
        """
        policy = self._context_window
        assert policy is not None  # caller guards
        effective_model = model or self._model
        reserved_tokens = count_text_tokens(
            system_prompt, model=effective_model
        ) + count_text_tokens(message, model=effective_model)
        for extra in extra_messages or []:
            reserved_tokens += count_text_tokens(
                str(getattr(extra, "content", "") or ""), model=effective_model
            )
            if metadata := getattr(extra, "metadata", None):
                reserved_tokens += count_text_tokens(json.dumps(metadata, default=str), model=effective_model)
        window, elided = build_history_window(
            self._history,
            policy,
            model=effective_model,
            reserved_tokens=reserved_tokens,
        )
        elided += self._dropped_turns
        staged = self._window_to_staged_messages(window, elided)

        async def _do_chat() -> Any:
            return await self._chat_once(
                message=message,
                system_message=system_prompt,
                tools=tools,
                save_session=False,
                staged=staged or None,
                pass_staged=True,
                provider=provider,
                model=model,
                **({"route_options": route_options} if route_options else {}),
                extra_messages=extra_messages,
                **({"required_tool_result_ids": required_tool_result_ids} if required_tool_result_ids else {}),
            )

        if required_tool_result_ids:
            response = await _do_chat()
        else:
            response = await retry_call(
                _do_chat, policy=self._retry_policy,
                delay_managed=self._request_schedule.handles_retry_delay if self._request_schedule else None,
            )
        self._record_turn(
            window_record_text if window_record_text is not None else message,
            str(response) if response else "",
        )
        return response

    def _windowed_tool_request(self, message, raw, text):
        """Echo provider-only metadata for the transient request owning this tool group."""
        service = self.last_service or {}
        instance = service.get("configured_instance") or service.get("provider")
        metadata = {}
        if raw and instance:
            try:
                adapter = self._llmcore.get_provider(instance)
                replay = getattr(adapter, "assistant_replay_metadata", None)
                if callable(replay):
                    value = replay(raw)
                    if isinstance(value, dict):
                        metadata = value
            except Exception as exc:
                logger.debug("Windowed tool request replay unavailable (%s)", type(exc).__name__)
        return message.model_copy(update={"content": text, "metadata": metadata})

    def _window_to_staged_messages(
        self,
        window: list[HistoryTurn],
        elided_count: int,
    ) -> list[Any]:
        """Convert a history window into ``llmcore.models.Message`` items.

        Prepends the single elision marker line when older turns were
        dropped, so the model knows the conversation has a truncated past.
        """
        from llmcore.models import Message, Role

        role_map = {"user": Role.USER, "assistant": Role.ASSISTANT, "system": Role.SYSTEM}
        staged: list[Any] = []
        if elided_count > 0:
            staged.append(Message(role=Role.SYSTEM, content=elision_marker(elided_count)))
        for role, content in window:
            staged.append(Message(role=role_map.get(role, Role.USER), content=content))
        return staged

    def _record_turn(self, user_message: str, assistant_text: str) -> None:
        """Append a completed exchange to the bounded in-memory history.

        Empty assistant turns (pure tool-call responses) are skipped — some
        providers reject empty message content, and they add no context.
        The stored history is eagerly trimmed to ``max_history_turns``
        (the window can never include more), with the dropped count folded
        into the elision marker.
        """
        policy = self._context_window
        assert policy is not None  # caller guards
        self._history.append(("user", user_message))
        if assistant_text.strip():
            self._history.append(("assistant", assistant_text))
        if policy.max_history_turns > 0 and len(self._history) > policy.max_history_turns:
            dropped = len(self._history) - policy.max_history_turns
            del self._history[:dropped]
            self._dropped_turns += dropped

    async def _native_request_id(self, tool_calls: list[dict[str, Any]], raw_response: dict | None, *, session=None) -> str | None:
        """Identify the persisted assistant that owns this complete native call group."""
        if not self._assistant_message_id:
            return None
        if session is None:
            try:
                session = await self._llmcore.get_session(self._session_id)
            except Exception as exc:
                raise ValueError("Cannot verify the saved native tool request") from exc
        message = session.messages[-1] if session.messages else None
        if not message or message.role != "assistant" or message.id != self._assistant_message_id:
            raise ValueError("Session no longer ends with the assistant message from this call")
        if not message.tool_calls:
            from llmcore.context.tool_feedback import response_tool_calls

            if response_tool_calls(raw_response):
                raise ValueError("The saved assistant did not request this native tool group")
            return None
        stored = extract_tool_calls({"message": {"tool_calls": message.tool_calls}}, strict=True)
        if contract_digest({"calls": stored}) != contract_digest({"calls": tool_calls}):
            raise ValueError("Tool group differs from the saved assistant request")
        return message.id

    async def _get_last_raw_response(self) -> Optional[dict[str, Any]]:
        """Fetch and normalise the provider's last raw response for this session."""
        if not hasattr(self._llmcore, "get_last_raw_response"):
            return None
        try:
            raw = self._llmcore.get_last_raw_response(self._session_id)
        except Exception:
            return None
        # Guard against mocks returning awaitables.
        if raw is not None and inspect.isawaitable(raw):
            try:
                raw = await raw
            except Exception:
                return None
        return raw if isinstance(raw, dict) else None


__all__ = [
    "ApprovalCallback",
    "ApprovalContext",
    "TokenCallback",
    "ToolActivityCallback",
    "ToolDispatcher",
    "ToolTurnResult",
    "coding_loop_from_config",
    "convert_tools_to_llmcore",
    "default_tool_results_continuation",
    "execute_source_tool",
    "execute_tool",
    "extract_tool_calls",
    "find_tool_handler",
    "format_tool_result_content",
    "format_tool_results_as_message",
    "tool_outcome_ok",
    "tool_role_mode_from_config",
]
